"""Distance decisions use measured, endpoint-local uncertainty, never the claimed estimate."""
import json

import pytest

from GCWM.distance_review import DistanceReview, distance_limits
from GCWM.execution_review import parse_milestone


def bounds(target, evidence="", task=""):
    values = distance_limits(dict(target=target, evidence=evidence), task)
    return [(m["min_m"], m["max_m"]) for m in values]


@pytest.mark.parametrize(("text", "expected"), [
    ("Keep 2–6 cm edge gap", [(.02, .06)]),
    ("clearance between 20 mm and 6 cm", [(.02, .06)]),
    ("apart by 0.02 to 0.06 metres", [(.02, .06)]),
    ("Gap .02-.06m", [(.02, .06)]),
    ("gap 4 cm ± 20 mm", [(.02, .06)]),
    ("separation at least 20 mm and at most 6 cm", [(.02, .06)]),
    ("Allow clearance ≥ 12 mm", [(.012, None)]),
    ("Leave within 1.4 cm of the center", [(None, .014)]),
    ("间距 20 至 60 毫米", [(.02, .06)]),
    ("Slide 2–6 cm from the edge", [(.02, .06)]),
    ("Place the object near the middle", []),
    ("Finish with both grippers 80% open for 0.3 seconds", []),
    ("Place a 2–6 cm wide object from the bin on the table", []),
    ("Move a 50 mm block behind the others", []),
    ("Set the 2–6 cm blocks on the tray", []),
])
def test_distance_limits_are_spatial_and_unit_aware(text, expected):
    assert bounds(text) == expected


def test_measurement_rule_is_scoped_to_the_outcome():
    task = ("Center the ring and rod beside the base with 1.5-5.5 cm gaps; "
            "center the cap behind it with a 2-6 cm gap.")
    assert bounds("Center cap behind base", task=task) == [(.02, .06)]
    assert bounds("Center cap behind base with 1-7 cm gap", task=task) == [(.02, .06)]
    assert bounds("Place the base at the center", task=task) == []
    assert bounds("Return hands home", task=task) == []
    assert bounds("Rod to the left of the base", task=task) == [(.015, .055)]
    assert bounds("Supported", evidence="Clearance 2-6 cm") == [(.02, .06)]
    assert bounds("gap 2-6 cm", evidence="gap 20-60 mm") == [(.02, .06)]


def gap(**updates):
    return {**dict(status="measured", step=7, cameras=["head", "wrist"], direction=[0, 1, 0],
                   gap_m=.03585, error_m=.00504, pixel_error_px=2, max_reprojection_error_px=1.49),
            **updates}


def review(actors=(), target="edge gap 2–6 cm"):
    return DistanceReview(7, distance_limits(dict(target=target), ""), actors)


@pytest.mark.parametrize("change", [
    {"gap_m": .05, "error_m": .01}, {"gap_m": .03, "error_m": .01},
    {"gap_m": .061}, {"gap_m": float("nan")}, {"error_m": 0}, {"error_m": -1},
    {"error_m": float("inf")}, {"error_m": True}, {"step": 6}, {"precision_ok": False},
    {"status": "unknown"}, {"distinct": False}, {"pixel_error_px": .1},
    {"max_reprojection_error_px": 14.68}, {"direction": [0, 0, 0]}, {"cameras": ["head", "head"]},
])
def test_unsupported_approval_is_held_for_fresh_measurement(change):
    r = review()
    r.observe({}, gap(**change))
    decision = json.dumps(dict(verdict="approved", reason="Estimated inside.",
                               maintain=["left_open"], distance_refs=["r1"]))
    _, detail = parse_milestone(decision, distances=r)
    assert detail["verdict"] == "insufficient_evidence" and detail["next_check"]
    assert "maintain" not in detail


def test_one_inconclusive_axis_does_not_discard_an_independent_valid_gap():
    r = review()
    r.observe({}, gap(status="unknown"))
    r.observe({}, gap())
    r.observe({}, gap(direction=[1, 0, 0], status="unknown"))
    issue, checks = r.validate(["r2"])
    assert not issue and checks[0]["gap_m"] == .03585 and checks[0]["step"] == 7
    assert r.validate(["r1"])[0]
    assert r.validate(["r9"])[0]


def test_later_conflicting_or_borderline_evidence_cannot_be_ignored():
    r = review()
    r.observe({}, gap())
    r.observe({}, gap(gap_m=.055, error_m=.003))
    assert all(r.validate([ref])[0] for ref in ["r1", "r2"])
    r = review()
    r.observe({}, gap())
    r.observe({}, gap(gap_m=.033, error_m=.014))
    assert r.validate(["r1"])[0]
    r.observe({}, gap())
    assert not r.validate(["r3"])[0]


def test_conflicting_actor_remark_is_not_independent_because_it_moved_one_pixel():
    def actor(i, x, value):
        return gap(tool="approach_gap", measurement_id=i, gap_m=value,
                   marks_rc={"head": [[x, 10], [x, 20]]})

    r = review([actor(0, 100, .03), actor(1, 101, .05)])
    assert r.validate(["a1"])[0] and r.validate(["a0"])[0]
    r = review([actor(0, 100, .03), actor(1, 141, .05)])
    assert not r.validate(["a1"])[0]


@pytest.mark.parametrize(("value", "allowed"), [(-.09, False), (-.018, False), (-.012, True)])
def test_one_sided_distance_cap_uses_the_whole_interval(value, allowed):
    r = review(target="Offset within 2 cm of center")
    r.observe({}, gap(gap_m=value, error_m=.002))
    issue, checks = r.validate(["r1"])
    assert bool(checks) == allowed and bool(issue) != allowed


def test_distinct_constraints_need_distinct_bound_measurements():
    r = review(target="first gap 2–6 cm; second gap 2–6 cm")
    r.observe({"views": {"head": [[1, 2], [3, 4]]}, "limit_index": 0}, gap())
    r.observe({"views": {"head": [[21, 2], [23, 4]]}, "limit_index": 1}, gap(gap_m=.05))
    assert not r.validate(["r1", "r2"])[0]
    for refs in (["r1", "r1"], ["r2", "r1"], ["r2"], None, ["r1", {}]):
        assert r.validate(refs)[0]


@pytest.mark.parametrize(("target", "expected"), [
    ("Gap no greater than 6 cm", [(None, .06)]),
    ("Gap not less than 20 mm", [(.02, None)]),
    ("2 cm ≤ gap ≤ 6 cm", [(.02, .06)]),
    ("60 mm >= gap >= 2 cm", [(.02, .06)]),
    ("Keep 2–6 cm between rims", [(.02, .06)]),
    ("Keep a 2-6 cm gap between the pin and the rim", [(.02, .06)]),
])
def test_distance_comparisons_keep_the_intended_bounds(target, expected):
    assert bounds(target) == expected


def test_parallel_outcomes_need_independent_edges_even_when_axis_is_reversed():
    task = "Center the ring and rod beside the base with 1.5-5.5 cm edge gaps"
    assert bounds(task, task=task) == [(.015, .055)] * 2
    assert bounds("Ring beside base", task=task) == [(.015, .055)]
    marks = [[25, 75], [100, 85]]
    r = review(target=task)
    r.observe(dict(views={"head": marks}, limit_index=0), gap())
    assert r.validate(["r1"])[0]
    r.observe(dict(views={"head": marks[::-1]}, limit_index=1), gap(direction=[0, -1, 0]))
    assert r.validate(["r1", "r2"])[0]
    # A shared reference edge alone is fine.
    r.observe(dict(views={"head": [marks[0], [150, 100]]}, limit_index=1), gap())
    assert not r.validate(["r1", "r3"])[0]


@pytest.mark.parametrize(("target", "updates", "expected"), [
    ("X offset within 5 mm of center", {}, True),
    ("X offset within ±5 mm", {"gap_m": -.000608}, True),
    ("X offset ±5 mm", {"gap_m": -.000608}, True),
    ("X offset within 5 mm", {"error_m": .004392}, False),
    ("X offset within 5 mm", {"max_reprojection_error_px": 14.68}, False),
    ("X offset within 5 mm", {"min_ray_angle_deg": 2.}, False),
    ("X offset within 5 mm", {"reason": "Camera marks disagree."}, False),
    ("X offset within 5 mm", {"distinct": False}, False),
    ("X gap no greater than 5 mm", {}, False),
])
def test_uncertain_sign_only_supports_a_confirmed_absolute_offset(target, updates, expected):
    m = gap(status="unknown", reason="Gap is within the estimated pixel error", distinct=True,
            gap_m=.000608, error_m=.002552, min_ray_angle_deg=57.8, direction=[1, 0, 0])
    r = review(target=target)
    r.observe({}, {**m, **updates})
    issue, _ = r.validate(["r1"])
    assert (issue is None) == expected


def test_replaying_reversed_marks_does_not_clear_inconsistent_third_view():
    points = [[30, 40], [90, 40]]
    r = review()
    r.observe(dict(views={"head": points}), gap())
    r.observe(dict(views={"head": points, "wrist": points}), gap(status="unknown"))
    r.observe(dict(views={"head": points[::-1]}), gap(direction=[0, -1, 0]))
    assert r.validate(["r1"])[0] and r.validate(["r3"])[0]
    r.observe(dict(views={"head": points, "wrist": [[30, 40], [97, 40]]}), gap())
    assert not r.validate(["r4"])[0]


def test_approval_does_not_override_release_in_progress_or_deliberate_negative():
    raw = dict(verdict="approved", reason="Looks good", maintain=["right_open"])
    _, decision = parse_milestone(json.dumps(raw), pending_release=["left"])
    assert decision["verdict"] == "insufficient_evidence" and "maintain" not in decision
    raw.update(verdict="not_met", next_check="See shifted part")
    _, decision = parse_milestone(json.dumps(raw), distances=review())
    assert decision["verdict"] == "not_met"
