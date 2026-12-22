"""Check local triangulation diagnostics against the original ray solver."""

import numpy as np
import pytest

from GCWM import geometry
from GCWM.hosts.robodojo_sight import View


def _view(x, rotation=0):
    c, s = np.cos(rotation), np.sin(rotation)
    pose = np.array([[c, -s, 0, x], [s, c, 0, .12 * x], [0, 0, 1, 0], [0, 0, 0, 1.]])
    return View([[510, 0, 320], [0, 460, 240], [0, 0, 1]], pose)


def _marks(views, xyz):
    return [(view, geometry.project(view, xyz)) for view in views]


@pytest.mark.parametrize("broken", [False, True])
def test_precision_matches_the_original_solve_under_pixel_perturbations(broken):
    observations = _marks([_view(-.2), _view(.15, .35), _view(.09, -.2)], [.04, -.1, -.85])
    if broken:
        observations[2][1][:] += [18., -3.]
    old = geometry.triangulate(observations)
    fit = geometry.triangulate(observations, precision=True)
    assert old.keys() == {"xyz", "error_px", "angle_deg", "consistent"}
    assert bool(fit["consistent"]) != broken
    for key, value in old.items():
        np.testing.assert_array_equal(fit[key], value)
    # Independently perturb each observed coordinate and re-solve. This tests
    # both row/column conventions and the derivative for off-ray residuals.
    step = 1e-3
    jac = np.zeros((len(observations), 3, 2))
    for i, (_, rc) in enumerate(observations):
        for j in range(2):
            rc[j] += step
            plus = geometry.triangulate(observations)["xyz"]
            rc[j] -= 2 * step
            minus = geometry.triangulate(observations)["xyz"]
            rc[j] += step
            jac[i, :, j] = (plus - minus) * 1000 / (2 * step)
    sensitivity = max(np.linalg.norm(m, ord=2) for m in jac)
    bounds = sum(np.abs(m).sum(axis=1) * (1 + e)
                 for m, e in zip(jac, old["error_px"], strict=True))
    assert fit["sensitivity_mm_per_px"] == pytest.approx(sensitivity, rel=1e-6)
    assert fit["position_error_mm"] == pytest.approx(np.linalg.norm(bounds), rel=1e-6)


def test_consistent_reprojection_does_not_imply_submillimetre_precision():
    def measure(separation):
        points = _marks([_view(0), _view(separation)], [0, 0, -1])
        fit = geometry.triangulate(points, precision=True)
        assert fit["consistent"] and fit["error_px"].max() < 1e-6
        points[0][1][1] += .5
        shift = 1000 * np.linalg.norm(geometry.triangulate(points)["xyz"] - fit["xyz"])
        assert .45 * fit["sensitivity_mm_per_px"] < shift < .55 * fit["sensitivity_mm_per_px"]
        return fit

    narrow, wide = measure(.10), measure(.45)
    assert narrow["sensitivity_mm_per_px"] > 3 * wide["sensitivity_mm_per_px"]
    assert narrow["position_error_mm"] > 3 * wide["position_error_mm"]


def test_batch_precision_keeps_frame_and_point_order_at_the_image_border():
    views = [_view(0), _view(-.2)]
    xyz = [[-.1, 0., -.65], [0., 0., -1.1]]
    points = _marks(views, xyz)
    # The ray solve permits marks at the left image edge. Computing a
    # diagnostic must not add any new pixel or motion preconditions.
    points[0][1][0] = [240., 0.]
    points[1][1][0] = geometry.project(views[1], [-320 / 510, 0, -1])
    batch = geometry.triangulate(points, precision=True)
    np.testing.assert_array_equal(batch["consistent"], [True, True])
    for i in range(2):
        one = geometry.triangulate([(v, rc[i]) for v, rc in reversed(points)], precision=True)
        for key in ("sensitivity_mm_per_px", "position_error_mm"):
            assert batch[key].shape == (2,)
            assert one[key] == pytest.approx(batch[key][i])
