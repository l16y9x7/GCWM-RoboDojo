import numpy as np
import pytest

from GCWM import geometry
from GCWM.contact import SLIPPED_TIP, alignment_action, pair_alignment
from GCWM.hosts import robodojo_sight as sight


def measure(tip_x, opening_x, gap=.02, pixel_error=.1):
    cameras = [sight.head_view(), sight.wrist_view([-.2995, -.3523, .9215, .7071, 0, 0, .7071])]
    points = [[tip_x, 0., .85], [opening_x, 0., .85 - gap]]
    observations = [(camera, geometry.project(camera, points)) for camera in cameras]
    return geometry.approach_gap(observations, [0, 0, -1], pixel_error)


def test_all_correspondences_must_fit_even_with_aligned_midpoint():
    left = measure(-.19, -.185)
    right = measure(-.17, -.175)
    result = pair_alignment([left, right], .003)
    assert not result["aligned"]
    assert [p["lateral_offset_m"] for p in result["pairs"]] == pytest.approx([.005, .005])
    assert not any(p["aligned"] for p in result["pairs"])
    assert pair_alignment([measure(x, x) for x in (-.19, -.18, -.17)], .003)["aligned"]


def test_contact_plane_axial_ambiguity_still_allows_resolved_lateral_match():
    touching = measure(-.18, -.18, gap=0.)
    assert touching["status"] == "unknown"
    assert pair_alignment([touching], .003)["aligned"]
    uncertain = measure(-.17, -.17, pixel_error=3.)
    result = pair_alignment([touching, uncertain], .003)
    assert not result["aligned"] and not result["pairs"][1]["aligned"]
    weak = dict(status="unknown", reason="Insufficient parallax")
    missing = pair_alignment([touching, weak], .003)
    assert not missing["aligned"] and "parallax" in missing["reason"]


def test_depth_uncertainty_does_not_mask_resolved_lateral_pair_alignment():
    intrinsics = [[600., 0., 320.], [0., 600., 240.], [0., 0., 1.]]
    cameras = []
    for camera_x in (-.06, .06):
        pose = np.eye(4)
        pose[0, 3] = camera_x
        cameras.append(sight.View(intrinsics, pose))
    axis = np.array([0., 0., -1.])
    measurements = []
    for x in (-.02, .02):
        points = [[x, 0., -.60], [x, 0., -.62]]
        observations = [(view, geometry.project(view, points)) for view in cameras]
        measurements.append(geometry.approach_gap(observations, axis, .5))
    tolerance = .003
    for measurement in measurements:
        assert measurement["lateral_error_m"] < tolerance < measurement["error_m"]
    assert pair_alignment(measurements, tolerance)["aligned"]
    m = measurements[0]
    args = m, np.array(m["tip_xyz"]), m["surface_xyz"], axis, tolerance, None
    assert alignment_action(*args, paired=True)[0] == "advance"
    assert alignment_action(*args)[0] == "stop"
    # Even coarse lateral geometry can decisively contradict the stored rigid grasp.
    predicted = args[1] + [.05, 0., 0.]
    assert alignment_action(m, predicted, *args[2:], paired=False) == ("stop", SLIPPED_TIP)
    noisy = dict(m, lateral_error_m=.01, position_error_m=.02)
    assert alignment_action(noisy, predicted, *args[2:], paired=True) == ("stop", SLIPPED_TIP)


@pytest.mark.parametrize(("second", "feature"), [
    ((-.18, -.178), "tips"), ((-.178, -.18), "entrances"),
])
def test_duplicate_landmark_cannot_certify_another_pair(second, feature):
    result = pair_alignment([measure(-.18, -.18), measure(*second)], .003)
    assert not result["aligned"]
    assert feature in result["reason"]
    assert not any(p["aligned"] for p in result["pairs"])
