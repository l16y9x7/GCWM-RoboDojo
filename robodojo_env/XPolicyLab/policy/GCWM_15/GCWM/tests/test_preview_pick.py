"""Pick intent → physical entry preview → execution records, using real IK."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.hosts import robodojo_kinematics as kin
from GCWM.pick_planning import _orientations

from .test_transport_preview import _plan
from .test_transport_preview import station as _station
from .test_vision_geometry import _camera, _edge

station = _station


@pytest.fixture
def lite(station):
    robot, host, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = robot._ledger.preview_search.lite_mode = (
        True
    )
    return robot, host, env


def request(arm="right"):
    return dict(
        name="part",
        arm=arm,
        grasp_part="middle of shaft",
        approaching_direction="above",
        center_xyz=[0.23 if arm == "right" else -0.23, -0.14, 0.795],
        axis_deg=90,
        width_mm=40,
        error_mm=2,
    )


def rot(spec):
    return kin.orientation(spec["pitch"], spec["yaw"], spec["roll"])


@pytest.mark.parametrize("arm", ["left", "right"])
def test_pick_returns_replayable_entry_and_remembers_only_actual_closure(lite, arm):
    robot, host, env = lite
    plan = _plan(robot, arm)
    scene = deepcopy(host._scene)
    answer = robot.preview_pick(**request(arm))
    assert answer["candidates"], answer
    assert not env.step_count and host._scene == scene
    assert not robot._ledger.memory.pick_history("part")
    pre, entry = answer["candidates"][0]
    assert pre[arm]["entry_gap_mm"] == 52 and "pick" not in pre[arm]
    assert entry[arm]["pick"] == answer["intent"]
    assert entry["contact"]["obstacle"] == "part"
    assert np.allclose(rot(pre[arm]), rot(entry[arm]))
    assert abs(rot(entry[arm])[0, 1]) == pytest.approx(1)
    assert rot(entry[arm])[2, 0] < -0.98
    transport = robot.preview_transport(**dict(plan, approach=[pre, entry]))
    assert transport["feasible"] and transport["predicted_reached"], transport
    assert robot.solve_moves(answer["candidates"])["selected_index"] == 0
    assert not env.step_count
    for seg in (pre, entry):
        motion = robot.move_both(**seg)
        assert motion.reached and not motion.blocked, motion
    assert not robot._ledger.memory.pick_history("part")
    robot.set_gripper(arm, robot.CLOSE, contact=entry["contact"])
    history = robot.memory("part")["pick_history"]
    assert history[0]["grasp_part"] == "middle of shaft"
    assert history[0]["arm"] == arm
    assert history[0]["status"] != "motion_consistent"
    assert robot.preview_pick(**request(arm))["history"] == history


def test_named_part_does_not_inherit_whole_object_or_protection(lite):
    robot, _, env = lite
    _plan(robot)
    memory = robot._ledger.memory
    oid = memory.lookup("part")
    fact = dict(
        entity=oid,
        status="measured",
        center=[0.23, -0.14, 0.795],
        extent=[0.06, 0.04, 0.06],
        heading_mod_180=90,
    )
    memory._write("locate", {"position/" + oid: fact})
    args = dict(name="part", arm="right", grasp_part="handle", approaching_direction="above")
    out = robot.preview_pick(**args)
    assert not out["candidates"] and out["missing"] == ["center_xyz", "width_mm", "axis_deg"]
    out = robot.preview_pick(**dict(args, grasp_part="body"))
    assert out["candidates"] and out["entry_gap_mm"] == 48
    memory._write("invalidate", {"position/" + oid: dict(fact, status="stale")})
    assert robot.preview_pick(**dict(args, grasp_part="body"))["missing"]
    assert env.step_count == 0


@pytest.mark.parametrize(
    "direction,closing,point",
    [
        ("above", (1, 0, 0), (0, 0, -1)),
        ("bottom", (1, 0, 0), (0, 0, 1)),
        ("left", (0, 1, 0), (1, 0, 0)),
        ("right", (0, 0, 1), (-1, 0, 0)),
        ("front", (1, 0, 0), (0, 1, 0)),
        ("back", (1, 0, 0), (0, -1, 0)),
    ],
)
def test_direction_means_source_side_and_preserves_closing_axis(direction, closing, point):
    state = SimpleNamespace(pitch=40, yaw=-20, roll=10)
    frames = _orientations(direction, np.array(closing, float), state)
    assert np.allclose(frames[0][:, 0], point)
    for r in frames:
        assert abs(r[:, 1] @ closing) == pytest.approx(1)
        assert np.allclose(kin.orientation(*kin.angles(r)), r)


def test_preview_pick_keeps_other_obstacles_and_motion_authority(lite):
    robot, host, env = lite
    _plan(robot)
    robot.protect("other", [0.23, -0.14, 0.85], [0.1, 0.1, 0.06])
    scene = deepcopy(host._scene)
    out = robot.preview_pick(**request())
    assert not out["candidates"] and "other" in str(out["reason"]), out
    assert host._scene == scene and env.step_count == 0
    # No intent, label or extra permission is needed to reposition elsewhere.
    assert robot.move_to([0.32, -0.10, 0.96], pitch=90, yaw=0).reached


def test_preview_pick_cannot_claim_table_clearance_far_beyond_fingertips(lite):
    robot, _, env = lite
    args = request()
    out = robot.preview_pick(**dict(args, approaching_direction="bottom"))
    assert not out["candidates"] and "Table" in out["reason"]
    out = robot.preview_pick(**dict(args, closing_axis="z"))
    assert not out["candidates"] and "Closing" in out["reason"]
    assert not env.step_count


def test_flat_part_does_not_aim_along_its_long_axis(lite):
    robot, _, env = lite
    args = dict(
        request(),
        center_xyz=[0.23, -0.14, 0.773],
        axis_deg=-4,
        closing_axis="across shaft",
        width_mm=12,
    )
    out = robot.preview_pick(**args)
    assert out["candidates"] and out["previews"][0]["tip_only"]
    for _, entry in out["candidates"]:
        angle = np.deg2rad(args["axis_deg"])
        long_axis = np.array([np.cos(angle), np.sin(angle), 0])
        pose = entry["right"]
        assert abs(rot(pose)[:, 1] @ long_axis) < 1e-6
        assert pose["xyz"][2] > args["center_xyz"][2]
        assert "contact" not in entry
    assert not env.step_count


@pytest.mark.parametrize("invalidate", ["motion", "conflict", "unknown", "plane"])
def test_pick_reuses_only_current_selected_stereo_edges(lite, monkeypatch, invalidate):
    robot, _, env = lite
    robot.objects(["bar"], aliases={"rod": "bar"})
    robot.protect("O1", [0.23, -0.14, 0.795], [0.04, 0.06, 0.06])
    views = {"cam_head": _camera(0.18, -0.14), "cam_left_wrist": _camera(0.28, -0.14)}
    monkeypatch.setattr(robot, "_view", lambda camera, step: views[camera])
    pairs = []
    for i, (camera, view) in enumerate(views.items()):
        ids = [f"E{2 * i + j}" for j in (1, 2)]
        items = [
            dict(_edge(view, x, -0.17, -0.11, z=0.795), id=key)
            for x, key in zip([0.21, 0.25], ids, strict=True)
        ]
        robot._features._batches[camera] = dict(
            camera=camera, step=0, candidates=items, drawings={}
        )
        pairs.append(ids)
    key = ("rod", "flat strip")
    args = dict(name="bar", arm="right", grasp_part=key[1], approaching_direction="above")
    assert robot.measure(pairs)["status"] == "measured"
    assert robot.preview_pick(**args)["missing"]
    measurement = robot.measure(pairs, record=key)
    assert measurement["record"]["status"] == "selected" and "section_xyz" not in measurement
    result = robot.preview_pick(**args)
    assert result["candidates"], result
    entry = result["candidates"][0][1]
    assert entry["contact"]["obstacle"] == "O1"
    assert entry["right"]["xyz"] == pytest.approx([0.23, -0.14, 0.795])
    assert abs(rot(entry["right"])[0, 1]) == pytest.approx(1)
    assert result["entry_gap_mm"] == pytest.approx(48 + 2 * measurement["error_mm"])
    assert env.step_count == 0
    if invalidate == "motion":
        robot.wait(1)
    elif invalidate == "conflict":
        evidence = dict(measurement, distance_mm=10)
        assert robot._ledger.memory.record_feature(*key, evidence)["status"] == "conflict"
    elif invalidate == "unknown":
        assert robot.measure(("E1", "E1"), record=key)["status"] == "unknown"
    else:
        plane = dict(point=[0, 0, 0.795], normal=[0, 0, 1])
        assert robot.measure(pairs[:1], plane=plane, record=key)["status"] == "conditional"
    assert robot.preview_pick(**args)["missing"] == ["center_xyz", "width_mm", "axis_deg"]


def test_pick_does_not_grant_contact_on_a_sibling_box(lite):
    robot, _, _ = lite
    robot.objects(["part"])
    robot.protect("O1/base", [0.23, -0.14, 0.795], [0.08, 0.06, 0.06])
    out = robot.preview_pick(**dict(request(), name="part/end"))
    assert not out["candidates"] and "O1/base" in str(out["reason"])
