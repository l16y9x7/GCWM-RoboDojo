"""Reuse only current standalone RGB measurements, keeping their uncertainty and source."""
import json

import numpy as np
import pytest

from GCWM import distance_review
from GCWM.arms import ArmResult
from GCWM.distance_review import DistanceReview, distance_limits
from GCWM.execution_review import current_measurements, review_messages
from GCWM.hosts import robodojo_native as native
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import (
    _corner_image,
    _insert_marks,
    _measured_insert_case,
    world,  # noqa: F401
)


@pytest.fixture
def station(world, tmp_path):  # noqa: F811
    scene, sam, _ = world
    backend = native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path))
    robot = RobodojoOfficialColourRobot(backend)
    points = [[-.18, 0, .8], [-.12, .06, .8]]
    marks = {cam: robot.project(points, cam) for cam in ("cam_head", "cam_left_wrist")}
    return robot, marks


def _review(robot, step=0):
    rows = robot._ledger.records
    messages = review_messages(ArmResult({}), step, None, None, "", {}, rows, [])
    return json.loads(messages[-1]["content"][0]["text"])


def test_gap_reuse_preserves_marks_and_metric_bounds_without_sharing_mutable_results(station):
    robot, marks = station
    raw = robot.approach_gap(marks, [2, 0, 0], step=0)
    expected = {name: rc.tolist() for name, rc in marks.items()}
    marks["cam_head"][0] = 0.
    raw["gap_m"], raw["error_m"] = .02, 0
    raw["direction"][0] = 0
    raw["cameras"].clear()
    rows = robot._ledger.records
    m, = current_measurements(rows, step=0)
    assert m["tool"] == "approach_gap" and m["status"] == "measured"
    assert m["measurement_id"] == raw["measurement_id"] and m["step"] == 0
    assert m["marks_rc"] == expected and m["cameras"] == list(expected)
    assert m["direction"] == [1., 0., 0.]
    assert m["gap_m"] == pytest.approx(.06) and 0 < m["error_m"] < .02
    assert m["pixel_error_px"] == m["requested_pixel_error_px"] == 2
    assert not m["refined"]
    m["marks_rc"].clear()
    assert current_measurements(rows, step=0)[0]["marks_rc"] == expected


def test_measurement_ends_at_motion_including_release(station):
    robot, marks = station
    robot.approach_gap(marks, [1, 0, 0], step=0)
    assert current_measurements(robot._ledger.records, step=1) == []
    robot.set_gripper("right", robot.OPEN)
    assert current_measurements(robot._ledger.records) == []
    assert robot.approach_gap(marks, [1, 0, 0], step=0)["status"] == "unknown"
    assert current_measurements(robot._ledger.records) == []


def test_duplicate_marks_keep_latest_id_without_claiming_a_second_observation(station):
    robot, marks = station
    for _ in range(4):
        repeat = robot.approach_gap(marks, [1, 0, 0], step=0)
    m, = current_measurements(robot._ledger.records)
    assert m["measurement_id"] == repeat["measurement_id"] and m["distinct"]


def test_disagreement_survives_later_localizations_and_cannot_suggest_a_correction(station):
    robot, marks = station
    robot.approach_gap(marks, [1, 0, 0], step=0, tolerance=.03)
    marks["cam_left_wrist"] += [30, 30]
    failed = robot.approach_gap(marks, [1, 0, 0], step=0, tolerance=.03)
    for _ in range(3):
        robot.locate("the cube")
    measurements = current_measurements(robot._ledger.records, step=0)
    assert sum("object" in m for m in measurements) == 3
    good, bad = _review(robot)["current_rgb_measurements"]
    assert good["status"] == "measured"
    assert good["invalidated_reason"] and "lateral_delta_xyz" not in good
    assert bad["status"] == "unknown" and bad["measurement_id"] == failed["measurement_id"]
    assert bad["reason"] == failed["reason"] and "lateral_delta_xyz" not in bad
    assert bad["direction"] == good["direction"]
    assert bad["max_reprojection_error_px"] > 5


def _extra_view(robot):
    start = [-.02, .13, .8]
    near = [.02, .19, .8]
    far = [.055, .19, .8]
    first = {cam: robot.project([start, near], cam) for cam in ("cam_head", "cam_left_wrist")}
    corrected = {cam: robot.project([start, far], cam) for cam in robot.CAMERAS}
    more = dict(first, cam_right_wrist=corrected["cam_right_wrist"])
    return first, more, corrected


def test_new_view_disagreement_revokes_both_approval_and_correction(station):
    robot, _ = station
    first, more, corrected = _extra_view(robot)
    axis = [1, 0, 0]
    initial = robot.approach_gap(first, axis, step=0, tolerance=.03)
    target = distance_limits({"target": "X gap 20–60 mm"}, "")
    ref = "a" + str(initial["measurement_id"])
    original = current_measurements(robot._ledger.records, step=0)
    assert DistanceReview(0, target, original).validate([ref])[0] is None
    assert "lateral_delta_xyz" in _review(robot)["current_rgb_measurements"][0]

    failed = robot.approach_gap(more, axis, step=0, tolerance=.03)
    assert failed["status"] == "unknown" and "max_reprojection_error_px" not in failed
    rows = current_measurements(robot._ledger.records, step=0)
    old, conflict = rows
    assert conflict["marks_rc"] == {c: rc.tolist() for c, rc in more.items()}
    assert conflict["direction"] == axis and old["invalidated_reason"]
    assert DistanceReview(0, target, rows).validate([ref])[0]
    assert all("lateral_delta_xyz" not in m for m in _review(robot)["current_rgb_measurements"])
    raw = robot._ledger.records[initial["measurement_id"]].summary
    assert "invalidated_reason" not in raw and "lateral_delta_xyz" in raw

    robot.approach_gap(corrected, axis, step=0, tolerance=.03)
    old, _, fresh = _review(robot)["current_rgb_measurements"]
    assert "lateral_delta_xyz" not in old and fresh["gap_m"] == pytest.approx(.075)
    assert fresh["lateral_delta_xyz"] == pytest.approx([0, .06, 0], abs=1e-9)
    assert fresh["marks_rc"] == {c: rc.tolist() for c, rc in corrected.items()}


@pytest.mark.parametrize("other_axis", [False, True])
def test_unknown_does_not_discard_an_unrelated_measurement(station, other_axis):
    robot, unrelated = station
    first, more, _ = _extra_view(robot)
    if other_axis:
        robot.approach_gap(first, [0, 1, 0], step=0)
    else:
        robot.approach_gap(unrelated, [1, 0, 0], step=0, tolerance=.03)
    robot.approach_gap(first, [1, 0, 0], step=0, tolerance=.03)
    robot.approach_gap(more, [1, 0, 0], step=0, tolerance=.03)
    unaffected, old, failed = current_measurements(robot._ledger.records, step=0)
    assert "invalidated_reason" not in unaffected and unaffected["status"] == "measured"
    assert old["invalidated_reason"] and failed["status"] == "unknown"


def test_unknown_keeps_legal_image_marks_without_serializing_invalid_coordinates(station):
    robot, marks = station
    marks["cam_left_wrist"][1, 0] = np.nan
    failed = robot.approach_gap(marks, [2, 0, 0], step=0)
    assert failed["status"] == "unknown"
    row, = current_measurements(robot._ledger.records, step=0)
    assert row["marks_rc"] == {"cam_head": marks["cam_head"].tolist()}
    assert row["direction"] == [1, 0, 0]
    json.dumps(row, allow_nan=False)


def test_reconcile_uses_unabridged_endpoint_before_display_limit(station, monkeypatch):
    robot, unrelated = station
    first, more, _ = _extra_view(robot)
    calls = []
    for marks, axis in [(first, [1, 0, 0]), (unrelated, [0, 1, 0]),
                        (unrelated, [1, 0, 0]), (more, [1, 0, 0])]:
        result = robot.approach_gap(marks, axis, step=0, tolerance=.03)
        calls.append(result["measurement_id"])
    seen = []
    reconcile = distance_review.reconcile_measurements

    def trace(measurements):
        seen.extend(m["measurement_id"] for m in measurements)
        reconcile(measurements)

    monkeypatch.setattr(distance_review, "reconcile_measurements", trace)
    rows = current_measurements(robot._ledger.records, step=0)
    assert seen == calls
    assert [m["measurement_id"] for m in rows] == calls[-3:]


def test_insert_probe_is_not_independent_milestone_evidence(world, tmp_path):  # noqa: F811
    robot, _, _, tips, entries, args = _measured_insert_case(world, tmp_path, paired=True)
    result = robot.insert(**args, **_insert_marks(robot, tips, entries), preview=True)
    assert "measurement" in result
    assert not current_measurements(robot._ledger.records, step=args["step"])


def test_review_does_not_offer_a_sideways_move_after_entry(station):
    robot, marks = station
    result = robot.approach_gap(marks, [-1, 0, 0], step=0, tolerance=.03)
    assert result["gap_m"] < 0 and result["precision_ok"] and result["alignment"] == "offset"
    m, = _review(robot)["current_rgb_measurements"]
    assert "lateral_delta_xyz" not in m


def test_refinement_keeps_request_and_actual_pixel_uncertainty(
    world, tmp_path, monkeypatch,  # noqa: F811
):
    robot, _, _, tips, _, args = _measured_insert_case(world, tmp_path, paired=False)
    tip = tips["first"]
    points = [tip, tip - [0., 0., .05]]
    truth = {c: robot.project(points, c) for c in ("cam_head", "cam_right_wrist")}
    marks = {c: np.rint(rc) for c, rc in truth.items()}
    monkeypatch.setattr(robot, "image", lambda name, *, step: _corner_image(truth[name]))
    robot.approach_gap(marks, args["direction"], step=args["step"], refine=True)
    m, = current_measurements(robot._ledger.records, step=args["step"])
    assert m["refined"] and m["requested_pixel_error_px"] == 2
    assert .5 <= m["pixel_error_px"] < 2


@pytest.mark.parametrize("pixels,tolerance,show", [
    (2, .03, True), (2, .01, False), (.1, .03, False),
])
def test_review_only_exposes_a_precise_offset_for_free_space_realignment(
    station, pixels, tolerance, show,
):
    robot, marks = station
    result = robot.approach_gap(
        marks, [1, 0, 0], step=0, pixel_error_px=pixels, tolerance=tolerance,
    )
    assert result["status"] == "measured" and result["alignment"] == "offset"
    m, = _review(robot)["current_rgb_measurements"]
    assert m["lateral_error_m"] > 0 and m["requested_pixel_error_px"] == pixels
    assert ("lateral_delta_xyz" in m) == show
    if show:
        assert m["lateral_delta_xyz"] == pytest.approx([0, .06, 0], abs=1e-9)
    assert "current_rgb_measurements" not in _review(robot, step=1)
