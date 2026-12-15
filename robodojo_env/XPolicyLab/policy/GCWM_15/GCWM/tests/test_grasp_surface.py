"""Measured support on both pad faces and the allowable axial travel."""

from copy import deepcopy

import numpy as np
import pytest

from GCWM.grasp_geometry import (
    grasp_advance_mm,
    grasp_issue,
    grasp_required_gap_mm,
    normalize_grasp,
)
from GCWM.hosts import robodojo_kinematics as kin

from .test_robodojo_colour import _grasp_entry, precision_pick, world  # noqa: F401


def measured(x=6., error=.5, height=10., along=(14., 0, 0)):
    return dict(contacts=[[x / 1000, -.01, 0], [x / 1000, .01, 0]], width_mm=20,
                error_mm=error, surface_mm=dict(along=along, height=height))


@pytest.mark.parametrize("depth,interval", [(8., "[5, 16]"), (-11., "[-14, -3]")])
def test_depth_feedback_reports_only_a_jointly_feasible_interval(depth, interval):
    g = measured(depth, error=2)
    del g["surface_mm"]
    rot = np.eye(3)
    issue = grasp_issue(g, np.zeros(3), rot, 30.)
    assert f"TCP shift {interval} mm" in issue and "Recheck path" in issue
    low, high = grasp_advance_mm(g, np.zeros(3), rot)
    for x in (low, high):
        assert not grasp_issue(g, [x / 1000, 0, 0], rot, 30.)
    assert "shift" not in grasp_issue(g, [0, 0, .012], rot, 30.)
    assert "shift" not in grasp_issue(g, [0, 0, 0], rot, 20.)


@pytest.mark.parametrize("bad", [
    None, {}, dict(along=[5, 0], height=12), dict(along=[5, 0, True], height=12),
    dict(along=[0, 0, 0], height=12), dict(along=[5, np.inf, 0], height=12),
    dict(along=[5, 0, 0], height=-1), dict(along=[5, 0, 0], height=np.nan),
    dict(along=[5, 0, 0], height=12, assume=True),
])
def test_flat_support_must_be_finite_and_explicit(bad):
    with pytest.raises(ValueError, match="surface_mm"):
        normalize_grasp(dict(measured(), surface_mm=bad))


@pytest.mark.parametrize("angles", [(0, 0, 0), (90, 0, 180), (-31, 46, 28)])
def test_shallow_contact_uses_common_support_in_measured_world_frame(angles):
    tcp = np.array([.21, -.12, .913])
    rot = kin.orientation(*angles)
    g = measured()
    marks = tcp + np.asarray(g["contacts"]) @ rot.T
    for pair in (marks, marks[::-1]):
        vector = rot[:, 0] * 14.
        g["surface_mm"]["along"] = vector
        data = normalize_grasp(dict(g, contacts=pair))
        vector[:] = 0.
        assert grasp_required_gap_mm(data, tcp, rot) == pytest.approx(21.)
        assert grasp_issue(data, tcp, rot, 21.) is None
        assert "gap" in grasp_issue(data, tcp, rot, 20.99)
        # 3.5 x 9 mm remains after clipping at the tip and eroding both edges.
        assert grasp_advance_mm(data, tcp, rot) == pytest.approx((25 / 9 - 3.5, 15.5))
        del data["surface_mm"]
        assert "depth" in grasp_issue(data, tcp, rot, 21.)
        assert grasp_advance_mm(data, tcp, rot) == pytest.approx((1.5, 15.5))


@pytest.mark.parametrize("g", [
    measured(9., error=0., height=50.),  # even a tall sliver cannot carry the load
    measured(-9.51),  # overshooting the deep limit remains invalid
    measured(6., error=1.),  # uncertainty leaves only 3 x 8 mm
    measured(6., height=7.),  # too little projected area
    measured(6., along=(3., 0., 0.)),  # far edge runs out first
    measured(6., along=(-14., 0., 0.)),  # far edge behind near edge
    measured(6., along=(14., 2., 0.)),  # slope in the closing direction
    measured(6., along=(0., 14., 0.)),  # collinear with the marks
    measured(6., along=(14., 0., 6.)),  # tilt reduces the projected overlap
])
def test_shallow_patch_rejects_unstable_face_or_depth(g):
    assert grasp_issue(normalize_grasp(g), np.zeros(3), np.eye(3), 48.)


def test_axial_advice_needs_two_opposed_and_aligned_faces():
    tcp = np.zeros(3)
    rot = np.eye(3)
    g = normalize_grasp(measured())
    # An individually adequate mark on each side is insufficient without a common patch.
    g["contacts"][1][0] += .003
    assert "overlap" in grasp_issue(g, tcp, rot, 48.)
    assert grasp_advance_mm(g, tcp, rot)[0] > 2
    for key in ("surface_mm", None):
        if key:
            g.pop(key)
        assert grasp_advance_mm(g, [0, .012, 0], rot) is None
        assert grasp_advance_mm(g, [0, 0, .009], rot) is None
        assert grasp_advance_mm(dict(g, width_mm=90), tcp, rot) is None


def test_support_reprojects_when_the_wrist_turns_and_can_require_a_wider_opening():
    g = normalize_grasp(measured(along=[14, .2, 0]))
    tcp = np.zeros(3)
    assert grasp_required_gap_mm(g, tcp, np.eye(3)) == pytest.approx(21.4)
    assert grasp_issue(g, tcp, np.eye(3), 21.4) is None
    assert "gap" in grasp_issue(g, tcp, np.eye(3), 21.3)
    assert grasp_advance_mm(g, tcp, kin.orientation(0, -90, 8)) is None


@pytest.mark.parametrize("surface", [False, True])
def test_reported_advance_boundaries_match_actual_grasp_gate(surface):
    rng = np.random.default_rng(112)
    for _ in range(48):
        g = measured(x=rng.uniform(-18., 20.), error=rng.uniform(.15, .8))
        if not surface:
            del g["surface_mm"]
        tcp = np.zeros(3)
        rot = np.eye(3)
        lo, hi = grasp_advance_mm(g, tcp, rot)
        for delta in (lo, hi, (lo + hi) / 2):
            assert grasp_issue(g, tcp + delta * rot[:, 0] / 1000, rot, 30.) is None
        for delta in (lo - .01, hi + .01):
            assert "depth" in grasp_issue(g, tcp + delta * rot[:, 0] / 1000, rot, 30.)


def test_measured_shallow_preview_execution_and_recheck(precision_pick):  # noqa: F811
    robot, scene, evidence = precision_pick
    spec = _grasp_entry(.006)
    spec["grasp"].update(error_mm=.5, surface_mm=dict(along=[0, 0, -16], height=14.))
    hold = dict(hold=True)
    assert robot.preview_both(hold, spec)["predicted_reached"]
    assert robot.move_both(hold, spec).reached
    before = scene.step_count
    with pytest.raises(ValueError, match="before closing"):
        robot.set_gripper("right", robot.CLOSE)
    good = deepcopy(spec["grasp"])
    spec["grasp"]["surface_mm"]["height"] = 1.
    assert robot.grasp_check("right", **evidence("right"))["status"] == "ready"
    # A fresh measurement with insufficient support invalidates old approval.
    with pytest.raises(ValueError, match="support"):
        robot.grasp_check("right", grasp=spec["grasp"], **evidence("right"))
    with pytest.raises(ValueError):
        robot.set_gripper("right", robot.CLOSE)
    assert scene.step_count == before
    assert robot.grasp_check("right", grasp=good, **evidence("right"))["status"] == "ready"
    assert robot.set_gripper("right", robot.CLOSE).commanded == "closed"
