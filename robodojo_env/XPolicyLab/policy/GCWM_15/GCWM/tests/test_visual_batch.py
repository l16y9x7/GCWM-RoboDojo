"""Selected visual hypotheses must behave like the same raw marks, never like approval."""

from unittest.mock import patch

import numpy as np
import pytest

from GCWM.arms import ArmToolkit
from GCWM.lite_prompt import API_COMMENTS

from .test_robodojo_colour import _insertion_views, _measured_insert_case, sight, world  # noqa: F401


def _case(world, tmp_path, paired=False):
    robot, toolkit, scene, tips, entries, args = _measured_insert_case(
        world, tmp_path, paired=paired, register=False)
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    return robot, scene, _insertion_views(robot, tips, entries), args


def test_visual_batch_preserves_order_and_isolates_bad_points(world, tmp_path):
    robot, scene, views, args = _case(world, tmp_path)
    v = views["first"]
    step, start = args["step"], scene.step_count
    mixed = {cam: np.vstack((rc[0], [-7, 44], rc[1])) for cam, rc in v.items()}
    options = [dict(views=v), dict(views={"cam_head": [5, 5]}), dict(views=mixed),
               dict(views=v, direction=args["direction"]), dict(camera="cam_head", roi=(0, 0, 90, 70))]
    before = len(robot._show_requests)
    rows = robot.measure_candidates(options, step=step, overlay=True)
    assert [row["index"] for row in rows] == list(range(len(options)))
    assert [row["status"] for row in rows[:4]] == ["measured", "unknown", "unknown", "measured"]
    assert [p["status"] for p in rows[2]["points"]] == ["measured", "unknown", "measured"]
    assert rows[2]["evidence_id"] is None and rows[1]["evidence_id"] is None
    assert np.max(rows[0]["error_px"]) < 1e-6
    assert rows[3]["gap_m"] == pytest.approx(.024)
    assert rows[3]["evidence_id"] and "measurement_id" not in rows[3]
    assert rows[4]["candidates"] is not None
    assert len(robot._show_requests) == before + 1 + int(bool(rows[4]["candidates"]))
    assert rows[0]["overlay"]["cam_head"] == [0, 1]
    assert rows[3]["overlay"] == rows[0]["overlay"]
    assert not any(record.tool == "approach_gap" for record in robot._ledger.records)
    assert not robot._held_points and scene.step_count == start
    current = robot.approach_gap(v, args["direction"], step=step)
    assert current["gap_m"] == pytest.approx(rows[3]["gap_m"])
    assert type(current["measurement_id"]) is int and scene.step_count == start


def test_bad_correspondence_never_shifts_its_neighbors(world, tmp_path):
    robot, _, views, args = _case(world, tmp_path)
    partial = {cam: [pair[0], None, pair[1]] for cam, pair in views["first"].items()}
    a, b = robot.measure_candidates([dict(views=partial), dict(views=views["first"])], step=args["step"])
    assert a["status"] == "unknown" and not a["evidence_id"]
    assert a["points"][1]["status"] == "unknown"
    assert np.allclose([a["points"][i]["xyz"] for i in (0, 2)], b["xyz"])


def test_lite_batch_example_reuses_selected_pixels_across_python_calls(world, tmp_path):
    robot, scene, views, args = _case(world, tmp_path)
    start = scene.step_count
    tools = ArmToolkit(robot, workspace=tmp_path / "policy", images="none", feedback="pure")
    example = API_COMMENTS["measure_candidates"].split("`")[1]
    marks = {cam: pair.tolist() for cam, pair in views["first"].items()}
    body = f"""
V, axis, cam, roi = {marks}, [0, 0, -1], 'cam_head', (0, 0, 90, 70)
s = robo.state().step
row, edges = robo.measure_candidates({example})
print(row['status'], edges['index'])
"""
    first = tools.execute_tool("python", {"code": body}).result
    assert "measured 1" in first["stdout"], first
    second = tools.execute_tool("python", {"code": "print(robo.held_tip('right',row)['status'])"}).result
    assert "measured" in second["stdout"], second
    assert scene.step_count == start


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("source", ["batch", "gap", "tri"])
def test_selected_marks_reach_tip_and_insert_like_raw_pixels(world, tmp_path, paired, source):
    robot, scene, views, args = _case(world, tmp_path, paired)
    step, start = args.pop("step"), scene.step_count
    specs = [dict(views=v, direction=args["direction"], pixel_error_px=.1) for v in views.values()]
    if source == "gap":
        rows = [robot.approach_gap(**spec, step=step) for spec in specs]
    else:
        if source == "tri":
            specs = [dict(views=v) for v in views.values()]
        rows = robot.measure_candidates(specs, step=step)
    labels = list(views) if paired else None
    rows[0].update(views={}, tip_xyz=[0., 0., 0.], cameras=["garbage"])
    assert robot.held_tip("right", rows[0], required_pairs=labels)["status"] == "measured"
    selected = dict(paired_views=dict(zip(views, rows))) if paired else dict(views=rows[0])
    raw = dict(paired_views=views) if paired else dict(views=views["first"])
    matched = robot.insert(**args, **selected, preview=True)
    reference = robot.insert(**args, **raw, preview=True, step=step)
    assert matched["feasible"] and matched["phase"] == reference["phase"] == "advance"
    assert matched["measurement"]["gap_m"] == pytest.approx(reference["measurement"]["gap_m"])
    assert scene.step_count == start


def test_selected_marks_cannot_stamp_raw_or_old_pixels(world, tmp_path):
    robot, scene, views, args = _case(world, tmp_path, paired=True)
    step, start = args.pop("step"), scene.step_count
    row, = robot.measure_candidates([dict(views=views["first"])], step=step)
    for bad in (dict(row, evidence_id="missing"), dict(row, step=step-1)):
        assert robot.held_tip("right", bad)["status"] == "unknown"
    assert robot.held_tip("right", row, step=step-1)["status"] == "unknown"
    assert robot.held_tip("right", row, required_pairs=list(views))["status"] == "measured"
    mixed = dict(first=row, second=views["second"])
    assert not robot.insert(**args, paired_views=mixed, preview=True)["feasible"]
    assert robot.insert(**args, paired_views=mixed, preview=True, step=step)["feasible"]
    assert scene.step_count == start
    robot.wait(1)
    assert robot.held_tip("right", dict(row, step=robot.state().step))["status"] == "unknown"
    with pytest.raises(ValueError):
        robot.measure_candidates([dict(views=views["first"])], step=step)


def test_selected_marks_keep_uncertainty_and_projection_provenance(world, tmp_path):
    robot, scene, views, args = _case(world, tmp_path)
    step, start = args.pop("step"), scene.step_count
    v = views["first"]
    spec = dict(views=v, direction=args["direction"])
    row, = robot.measure_candidates([spec], step=step)
    assert robot.held_tip("right", row)["status"] == "measured"
    result = robot.insert(**args, views=dict(row, pixel_error_px=.01), preview=True)
    assert result["measurement"]["pixel_error_px"] == 2.
    for cam, rc in v.items():
        robot._projections.remember(cam, rc)
    rows = robot.measure_candidates([spec, dict(views=v)], step=step)
    assert all(row["status"] == "predicted" and row["evidence_id"] is None for row in rows)
    assert robot.held_tip("right", rows[0])["status"] == "unknown"
    assert scene.step_count == start


def test_named_marks_reuse_one_source_without_inferring_contact(world, tmp_path):
    robot, scene, views, args = _case(world, tmp_path)
    step, start = args["step"], scene.step_count
    camera = "cam_left_wrist"
    robot._backend.toolkit.state.on_delivery([dict(step=step, images={camera: None})])()
    with patch.object(robot, "_view", return_value=sight.head_view()):
        marks = dict(rim=robot.project(args["target"], camera))
        row, = robot.measure_candidates([dict(camera=camera, marks=marks)], step=step)
        assert row["status"] == "marked"
        assert not robot._contact_evidence.get(("right", "insert"))
        assert robot.contact_check("right", "insert", edges=row)["status"] == "ready"
        assert robot.contact_check("right", "insert", edges=row, camera="cam_head")["status"] != "ready"
    gap, = robot.measure_candidates([dict(views=views["first"])], step=step)
    assert robot.contact_check("right", "insert", edges=gap)["status"] != "ready"
    assert scene.step_count == start
