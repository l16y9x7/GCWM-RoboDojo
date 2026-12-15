"""Projected geometry is useful for planning but cannot re-observe itself."""

import numpy as np
import pytest

from GCWM import geometry, review_vision
from GCWM.distance_review import DistanceReview, distance_limits
from GCWM.execution_review import current_measurements

from .test_measurement_reuse import station  # noqa: F401
from .test_robodojo_colour import (
    _corner_image,
    _insert_marks,
    _measured_insert_case,
    sight,
    world,  # noqa: F401
)

POINTS = [[-.18, 0, .8], [-.12, .06, .8]]
AXIS = [1, 0, 0]


def test_projection_cannot_shrink_uncertainty_on_copy_or_retry(station):  # noqa: F811
    robot, images = station
    robot._ledger.set_context(cell=1)
    views = {cam: [robot.project(xyz, cam).tolist() for xyz in POINTS] for cam in images}
    robot._ledger.set_context(cell=2)
    first = robot.approach_gap(views, AXIS, step=0, tolerance=.03)
    copied = {k: np.asarray(v, dtype=np.float32) for k, v in views.items()}
    second = robot.approach_gap(copied, AXIS, step=0, pixel_error_px=1.25)
    for m in (first, second):
        assert m["status"] == "predicted" and m["provenance"] == "projection"
        assert not m["precision_ok"] and m["alignment"] == "unknown"
        assert m["pixel_error_px"] == 2. and "lateral_delta_xyz" not in m
        assert m["gap_m"] == pytest.approx(.06, abs=1e-6)
        assert robot._ledger.records[m["measurement_id"]].kwargs["source"] == "projection"
    assert current_measurements(robot._ledger.records, step=0) == []
    expected = robot.triangulate(list(views.items()))
    assert expected["provenance"] == "projection" and np.all(expected["consistent"])
    assert np.allclose(expected["xyz"], POINTS)
    assert geometry.landmark_travel(first, dict(second, step=1))["status"] == "unknown"


def test_two_independent_views_survive_an_extra_predicted_view(station):  # noqa: F811
    robot, images = station
    robot._ledger.set_context(cell=1)
    predicted = {cam: robot.check_projection(POINTS, cam)["rc"] for cam in robot.CAMERAS}
    # Very near predictions, yet independently picked. Do not threshold residuals.
    real = {cam: pixels + .0001 for cam, pixels in images.items()}
    mixed = {**real, "cam_right_wrist": predicted["cam_right_wrist"]}
    assert robot.approach_gap(mixed, AXIS, step=0)["status"] == "measured"
    m, = current_measurements(robot._ledger.records, step=0)
    assert set(m["marks_rc"]) == set(real) == set(m["cameras"])
    real["cam_head"][0] = predicted["cam_head"][0]
    assert robot.approach_gap(real, AXIS, step=0)["status"] == "predicted"
    assert current_measurements(robot._ledger.records, step=0) == [m]


def test_reviewer_projection_cannot_verify_or_invalidate_a_distance(station):  # noqa: F811
    robot, images = station
    target = distance_limits({"target": "X gap 20–100 mm"}, "")
    robot.approach_gap(images, AXIS, step=0)
    original = current_measurements(robot._ledger.records, step=0)
    review = DistanceReview(0, target, original)
    views = {}
    for cam in images:
        views[cam] = [review_vision.execute(robot, "project", dict(camera=cam, xyz=p), 0)[0]["rc"]
                      for p in POINTS]
    args = dict(views=views, direction=AXIS)
    out, _ = review_vision.execute(robot, "approach_gap", args, 0)
    review.observe(args, out)
    assert out["provenance"] == "projection"
    assert review.validate([out["ref"]])[0]
    assert review.validate([original[0]["ref"]])[0] is None


@pytest.mark.parametrize("paired", [False, True])
def test_projected_insert_cannot_verify_alignment(world, tmp_path, paired):  # noqa: F811
    robot, _, scene, tips, entries, args = _measured_insert_case(world, tmp_path, paired=paired)
    robot._ledger.set_context(cell=1)
    marks = _insert_marks(robot, tips, entries)
    b = marks["paired_views"]["second"] if paired else marks["views"]
    if paired:
        for rc in marks["paired_views"]["first"].values():
            rc += .001
    before = scene.step_count
    for preview in (True, False):
        result = robot.insert(**args, **marks, preview=preview)
        assert result["provenance"] == "projection" and result["alignment"] == "unknown"
        assert not result["feasible"] and result["steps_used"] == 0
        assert ("use_held_tip" in result["next_action"]) != paired
    assert scene.step_count == before
    robot._ledger.set_context(cell=2)
    for rc in b.values():
        rc += .001
    assert robot.insert(**args, **marks, preview=True)["feasible"]


def test_registered_tip_and_real_contact_can_advance(world, tmp_path, monkeypatch):  # noqa: F811
    robot, toolkit, _, tips, entries, args = _measured_insert_case(world, tmp_path, paired=False)
    robot._ledger.set_context(cell=1)
    step = args["step"]
    marks = _insert_marks(robot, tips, entries)["views"]
    copied = {k: rc[0] for k, rc in marks.items()}
    assert robot.held_tip("right", copied, step=step)["status"] == "unknown"
    assert robot.held_tip("right")["status"] == "predicted"
    assert not robot.insert(**args, views=marks, preview=True)["feasible"]
    assert robot.insert(**args, use_held_tip=True, preview=True)["predicted_reached"]
    cam = "cam_left_wrist"
    toolkit.state.on_delivery([dict(step=step, images={cam: None})])()
    monkeypatch.setattr(robot, "_view", lambda *args: sight.head_view())
    edge = robot.project(entries["first"], cam)
    with pytest.raises(ValueError, match="copied projection"):
        robot.contact_check("right", "insert", step=step, camera=cam, edges={"edge": edge})
    robot._ledger.set_context(cell=2)
    ready = robot.contact_check("right", "insert", step=step, camera=cam, edges={"edge": edge + .1})
    assert ready["status"] == "ready"
    assert robot.insert(**args, use_held_tip=True)["reached"]
    # The registered, single-contact route still permits a deeper hidden stroke
    # with a fresh visible entry, without inventing pixels for the buried tip.
    robot._ledger.set_context(cell=3)
    step = robot.state().step
    deeper = dict(args, step=step, depth=.016, use_held_tip=True)
    toolkit.state.on_delivery([dict(step=step, images={cam: None})])()
    assert robot.insert(**deeper, preview=True)["predicted_reached"]
    assert robot.contact_check("right", "insert", step=step, camera=cam,
                               edges={"edge": edge + .2})["status"] == "ready"
    assert robot.insert(**deeper)["reached"]


def test_projected_seeds_need_rgb_refinement(world, tmp_path, monkeypatch):  # noqa: F811
    robot, _, _, tips, _, args = _measured_insert_case(world, tmp_path, paired=False)
    robot._ledger.set_context(cell=1)
    tip = tips["first"]
    marks = {c: robot.project([tip, tip - [0., 0., .05]], c)
             for c in ("cam_head", "cam_right_wrist")}
    m = robot.approach_gap(marks, args["direction"], step=args["step"], refine=True)
    assert not m["refined"] and m["status"] == "predicted"
    monkeypatch.setattr(robot, "image", lambda name, *, step: _corner_image(marks[name]))
    fit = robot.approach_gap(marks, args["direction"], step=args["step"], refine=True)
    assert fit["refined"] and fit["status"] == "measured" and fit["pixel_error_px"] < 2
    row, = current_measurements(robot._ledger.records, step=args["step"])
    assert row["refined"] and set(row["marks_rc"]) == set(marks)
