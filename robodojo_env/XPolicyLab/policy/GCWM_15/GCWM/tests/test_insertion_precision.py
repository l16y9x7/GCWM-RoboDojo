"""Lateral fit, depth resolution and per-contact evidence for measured insertion."""

import numpy as np
import pytest

from GCWM import geometry
from GCWM.contact import SLIPPED_TIP, alignment_action, alignment_diagnosis, pair_alignment
from GCWM.hosts import robodojo_sight as sight

AXIS = np.array([0., 0., -1.])
TOL = .003


def measurement(*, drift=.0005, lateral=.001, gap=.02, axial=.004, x=0.):
    return dict(
        step=2, tip_xyz=[x, 0., gap], surface_xyz=[x + drift, 0., 0.],
        lateral_offset_m=drift, lateral_error_m=lateral, gap_m=gap, error_m=axial,
        position_error_m=.005, position_errors_m=[.0025, .0025],
    )


def action(m, *, depth=.01, previous=None, **kwargs):
    return alignment_action(m, m["tip_xyz"], m["surface_xyz"], AXIS, TOL, previous,
                            depth=depth, **kwargs)


@pytest.mark.parametrize(("drift", "expected", "phase"), [
    (.002, "aligned", "advance"),  # upper bound touches the limit
    (.003, "uncertain", "stop"),
    (.004, "uncertain", "stop"),  # lower bound touches the limit
    (.005, "offset", "align"),
])
def test_lateral_bounds_control_correction(drift, expected, phase):
    m = measurement(drift=drift)
    diagnosis = alignment_diagnosis(m, TOL, depth=.01)
    assert diagnosis["alignment"] == expected
    assert action(m)[0] == phase
    if expected != "aligned":
        assert diagnosis["reason"] and diagnosis["next_action"]


@pytest.mark.parametrize("paired", [False, True])
def test_reference_depth_and_remaining_travel_must_both_be_resolved(paired):
    for gap, depth in [(.01, .004), (-.006, .01), (-.011, .01)]:
        m = measurement(gap=gap)
        assert alignment_diagnosis(m, TOL)["alignment"] == "aligned"
        check = alignment_diagnosis(m, TOL, depth=depth)
        assert check["alignment"] == "uncertain" and "depth" in check["reason"]
        assert action(m, depth=depth, paired=paired)[0] == "stop"
    # An unresolved sign at the entrance can still permit a resolved stroke.
    m = measurement(gap=0.)
    assert m["position_error_m"] > TOL
    assert action(m, paired=paired)[0] == "advance"


def test_single_tip_uses_axial_resolution_for_stroke_not_for_lateral_fit():
    points = [[0., 0., .81], [.0005, 0., .80]]
    observations = []
    for x in [-.065, .065]:
        pose = np.eye(4)
        pose[:3, 3] = [x, 0., 1.]
        view = sight.View(sight.intrinsic_matrix(sight.WRIST_FOCAL_PX), pose)
        observations.append((view, geometry.project(view, points)))
    m = geometry.approach_gap(observations, AXIS, pixel_error_px=1.)
    assert m["lateral_offset_m"] + m["lateral_error_m"] < TOL < m["position_error_m"]
    assert action(m, depth=.01)[0] == "advance"
    assert action(m, depth=m["error_m"])[0] == "stop"


def test_unresolved_landmarks_take_priority_over_an_offset():
    offset = measurement(drift=.005)
    ambiguous = measurement(drift=.003, x=.04)
    missing = {"status": "unknown", "reason": "Weak parallax"}
    check = pair_alignment([offset, ambiguous, missing], TOL)
    assert [p["alignment"] for p in check["pairs"]] == ["offset", "uncertain", "unknown"]
    assert check["alignment"] == "unknown" and "parallax" in check["reason"]
    assert pair_alignment([offset, ambiguous], TOL)["alignment"] == "uncertain"
    assert alignment_diagnosis(measurement(lateral=np.nan), TOL)["alignment"] == "unknown"
    assert alignment_diagnosis(measurement(axial=np.inf), TOL, depth=.01)["alignment"] == "unknown"


def test_duplicate_points_do_not_certify_independent_contacts():
    check = pair_alignment([measurement(), measurement(x=.003)], TOL)
    assert not check["aligned"] and "Indistinguishable" in check["reason"]
    assert all(p["alignment"] == "uncertain" and p["next_action"] for p in check["pairs"])


def test_motion_guards_survive_axis_separation():
    m = measurement(drift=.005)
    assert action(m, paired=True)[0] == "stop"
    assert action(m, previous=dict(phase="align", count=2, drift=.015))[0] == "stop"
    assert action(measurement(drift=.005, gap=.001))[0] == "retreat"
    assert action(measurement(drift=.003, gap=.001))[0] == "stop"
    assert alignment_action(m, [.02, 0., .02], m["surface_xyz"], AXIS, TOL, None,
                            depth=.01) == ("stop", SLIPPED_TIP)
    assert alignment_action(m, m["tip_xyz"], [.02, 0., 0.], AXIS, TOL, None,
                            depth=.01)[0] == "stop"


def test_staged_progress_must_exceed_both_uncertainties_at_every_contact():
    m = measurement(gap=-.01, axial=.001)
    previous = dict(phase="advance", reached=True, step=1, depth=.01,
                    gaps=((.02, .001), (.02, .001)))
    for second_gap, expected in [(.019, "stop"), (.017, "advance")]:
        phase, _ = action(m, previous=previous, paired=True, depth=.014,
                          gaps=((-0.01, .001), (second_gap, .001)))
        assert phase == expected
