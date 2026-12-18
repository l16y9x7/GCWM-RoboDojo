"""Direct insertion alternatives share observations, never permissions."""

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired

from . import test_robodojo_colour as colour
from .test_insertion_preview import _register
from .test_lite_contact_guide import _setup
from .test_robodojo_colour import _measured_insert_case, _witness_insert

world = colour.world


def _tips(world, tmp_path):
    robot, _, _, tips, _, args = _measured_insert_case(
        world, tmp_path, paired=False, register=False)
    robot._lite_mode = robot._ledger.memory.lite_mode = True

    def views(d):
        return {cam: robot.project(tips["first"] + [d, 0, 0], cam)
                for cam in ("cam_head", "cam_right_wrist")}

    return robot, args["step"], views(0), views(.015)


def test_lite_named_tip_reselects_measurement_not_contact(world, tmp_path):
    robot, step, a, b = _tips(world, tmp_path)
    memory = robot._ledger.memory
    memory._holds["right"] = dict(entity="O1", cycle=1)
    first = robot.held_tip("right", a, step=step, feature="a")
    assert first["status"] == "measured"
    _witness_insert(robot, {"edge": first["xyz"]})
    assert ("right", "insert") in robot._contact_evidence
    other = robot.held_tip("right", b, step=step, feature="b")
    assert other["status"] == "measured"
    assert np.subtract(other["xyz"], first["xyz"]) == pytest.approx([.015, 0, 0])
    assert ("right", "insert") not in robot._contact_evidence
    assert robot.held_tip("right", feature="a")["xyz"] == pytest.approx(first["xyz"])
    assert robot.held_tip("right", feature="missing")["status"] == "unknown"
    assert robot.held_tip("right")["xyz"] == pytest.approx(first["xyz"])
    fact = memory._facts["tip_features/right"]
    assert fact["advisory"] and fact["selected"] == "a" and set(fact["points"]) == {"a", "b"}
    assert robot.held_tip("right", clear=True)["scope"] == "draft"
    assert memory._facts["tip_features/right"]["selected"] is None
    assert robot.held_tip("right", feature="b")["xyz"] == pytest.approx(other["xyz"])
    assert robot.state().step == step


@pytest.mark.parametrize("change", ["move", "conflict", "dispute", "cycle"])
def test_lite_feature_cache_independent_of_physical_grasp_guards(world, tmp_path, change):
    robot, step, a, b = _tips(world, tmp_path)
    robot._ledger.memory._holds["right"] = dict(entity="O1", cycle=1, status="held")
    assert robot.held_tip("right", a, step=step)["status"] == "measured"
    assert robot.held_tip("right", b, step=step, feature="second")["status"] == "measured"
    if change == "move":
        robot.wait(1)
        assert robot.state().step > step
        assert "tip_features/right" not in robot._ledger.memory._facts
    elif change == "conflict":
        assert robot.held_tip("right", a, step=step)["status"] == "unknown"
        assert robot.held_tip("right")["status"] == "unknown"
        assert "tip_features/right" not in robot._ledger.memory._facts
    elif change == "cycle":
        robot._ledger.memory._holds["right"] = dict(entity="O2", cycle=2)
    else:
        robot._disputed_holds.add("right")
    assert robot.held_tip("right", feature="tip")["status"] == "unknown"
    assert "scope" not in robot.held_tip("right", clear=True)
    assert "right" in robot._slipped_grasps


def test_same_name_after_motion_rechecks_the_original_point(world, tmp_path):
    robot, step, a, b = _tips(world, tmp_path)
    assert robot.held_tip("right", a, step=step, feature="end")["status"] == "measured"
    robot.wait(1)
    now = robot.state().step
    assert robot.held_tip("right", feature="end", step=step)["status"] == "unknown"
    assert robot.held_tip("right", feature="end")["status"] == "predicted"
    assert robot.held_tip("right", a, step=now, feature="end")["status"] == "measured"
    assert robot.held_tip("right", b, step=now, feature="end")["status"] == "unknown"


def test_lite_failed_candidate_does_not_replace_entry_or_consume_marks(world, tmp_path):
    robot, scene, _, entry = _register(world, tmp_path)
    robot._lite_mode = True
    start = scene.step_count
    _witness_insert(robot, {"edge": entry})
    original = robot._insert_corridors["right"]
    plan = dict(target=entry, direction=[0, 0, -1], tip_offset=[0, 0, -.01], depth=.012)
    other = dict(plan, target=entry + [0, 0, .001])
    result = robot.insert(**other, preview=True)
    assert result["geometry_feasible"] and not result["feasible"]
    with pytest.raises(ContactEvidenceRequired):
        robot.insert(**other)
    assert scene.step_count == start
    assert robot._insert_corridors["right"] is original
    assert robot.insert(**plan, preview=True)["feasible"]
    assert robot.insert(**plan)["reached"]


def test_lite_draft_clear_keeps_physical_guard_and_requires_new_entry(world, tmp_path):
    robot, step, a, _ = _tips(world, tmp_path)
    tip = robot.held_tip("right", a, step=step)
    entry = np.asarray(tip["xyz"]) - [0, 0, .01]
    _witness_insert(robot, {"edge": entry})
    plan = dict(target=entry, direction=[0, 0, -1], tip_offset=tip["tip_offset"], depth=.012)
    assert robot.insert(**plan, preview=True)["feasible"]
    original = robot._insert_corridors["right"]
    assert robot.held_tip("right", clear=True)["scope"] == "draft"
    assert robot._insert_corridors["right"] is original
    assert not robot.insert(**plan, preview=True)["feasible"]
    with pytest.raises(ContactEvidenceRequired):
        robot.insert(**plan)
    assert robot.state().step == step
    _witness_insert(robot, {"edge": entry})
    assert robot.insert(**plan, preview=True)["feasible"]


def test_repeated_insert_solve_rechecks_contact_and_collision(tmp_path, monkeypatch):
    from GCWM.hosts import robodojo_tools as host

    from .test_contact_guide import _cell

    tools, args, wrong = _setup(tmp_path, preview_first=False)
    robot = tools.robo
    first = robot.insert(**args, preview=True)
    assert not first["feasible"] and not first.get("kinematics_reused")
    bad = tools.execute_tool("python", {"code": wrong})
    assert "Same pixels" not in str(bad.result)
    again = tools.execute_tool("python", {"code": wrong.replace("stop", "rim")})
    assert "Same pixels" in str(again.result)
    assert not robot.insert(**args, preview=True)["feasible"]
    correct = _cell(robot, "right", "insert", args["target"])
    tools.execute_tool("python", {"code": correct})
    ok = robot.insert(**args, preview=True)
    assert ok["kinematics_reused"] and ok["feasible"]
    assert not robot.insert(**dict(args, depth=.04), preview=True).get("kinematics_reused")
    with monkeypatch.context() as patch:
        patch.setattr(host, "_path_issue", lambda *a, **kw: "new obstacle")
        blocked = robot.insert(**args, preview=True)
        assert not blocked["feasible"] and "new obstacle" in blocked["reason"]
    robot.wait(1)
    fresh = robot.insert(**args, preview=True)
    assert not fresh.get("kinematics_reused") and not fresh["feasible"]


def test_gap_new_error_bound_is_not_a_new_observation(world, tmp_path):
    from .test_visual_batch import _case

    robot, _, views, args = _case(world, tmp_path)
    points = views["first"]
    first = robot.approach_gap(points, args["direction"], step=args["step"])
    second = robot.approach_gap(dict(reversed(list(points.items()))), args["direction"],
                                step=args["step"], pixel_error_px=.2)
    assert second["same_pixels_as"] == first["evidence_id"]
    assert second["error_m"] < first["error_m"]
    assert first["measurement_id"] != second["measurement_id"]
    assert first["evidence_id"] != second["evidence_id"]
    assert robot._visual_marks.read(first, args["step"], None, "insert")[1] == 2.
    assert robot._visual_marks.read(second, args["step"], None, "insert")[1] == .2
