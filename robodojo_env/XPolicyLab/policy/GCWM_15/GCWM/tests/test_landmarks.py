"""Synthetic original RGB images with known subpixel corner positions."""

import numpy as np
import pytest

from GCWM.landmarks import refine_marks

_TRUTH = np.array([[23.2, 26.4], [60.1, 66.8]])
_MARKS = np.rint(_TRUTH) + [[1, 0], [0, -1]]


def _corners(angle=0, noise=0):
    rows, cols = np.indices((90, 100))
    cos, sin = np.cos(angle), np.sin(angle)
    image = np.full((*rows.shape, 3), 30.)

    def edge(x):
        return np.clip(x + .5, 0, 1) * np.clip(16.5 - x, 0, 1)

    for (r, c), sign in zip(_TRUTH, (-1, 1), strict=True):
        u = sign * (cos * (rows - r) + sin * (cols - c))
        v = sign * (cos * (cols - c) - sin * (rows - r))
        image += (edge(u) * edge(v))[..., None] * [180, 180, 130]
    image += np.random.default_rng(14).normal(0, noise, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("angle", [0, 0.4, -0.9])
def test_subpixel_pair_in_original_row_col_order(angle):
    image = _corners(angle)
    result = refine_marks(image, _MARKS.tolist())
    assert result["refined"] and .5 <= result["pixel_error_px"] < 1
    np.testing.assert_allclose(result["rc"], _TRUTH, atol=.2)
    scaled = refine_marks(image.astype(float) / 255, _MARKS)
    np.testing.assert_allclose(result["rc"], scaled["rc"], atol=1.e-6)


def test_uncertainty_reflects_noisier_landmark():
    clean = _corners()
    mixed = clean.copy()
    mixed[45:] = _corners(noise=9)[45:]
    result = refine_marks(mixed, _MARKS)
    assert result["refined"]
    error = result["pixel_error_px"]
    assert refine_marks(clean, _MARKS)["pixel_error_px"] < error < 2
    assert (np.linalg.norm(result["rc"] - _TRUTH, axis=1) < error).all()
    reverse = refine_marks(mixed, _MARKS[::-1])
    assert reverse["pixel_error_px"] == pytest.approx(error)
    np.testing.assert_allclose(reverse["rc"], result["rc"][::-1])


def _unchanged(image, marks, uncertainty=2.0):
    result = refine_marks(image, marks, uncertainty)
    assert not result["refined"] and result["reason"]
    np.testing.assert_array_equal(result["rc"], marks)
    assert result["pixel_error_px"] == uncertainty


def test_one_unreliable_point_keeps_both_marks_and_original_error():
    image = _corners()
    image[45:] = 50
    _unchanged(image, _MARKS)
    image[45:, 66:] = 220
    _unchanged(image, _MARKS)
    _unchanged(_corners(noise=50), _MARKS)
    _unchanged(_corners(), [[1, 1], _MARKS[1]])
    _unchanged(_corners(), [_MARKS[0], _MARKS[0]])
    _unchanged(_corners(), _TRUTH + [3, 0], 5.0)
    _unchanged(_corners(), _TRUTH + [.1, .1], .2)


@pytest.mark.parametrize("period", [2, 5, 8, 12])
def test_repeating_edges_do_not_snap_to_an_ambiguous_crossing(period):
    grid = np.indices((90, 90))
    board = ((grid // period).sum(axis=0) % 2)[..., None] * [240, 110, 35]
    _unchanged(board, [[24, 24], [60, 60]])


@pytest.mark.parametrize("error", [None, -1, 0, np.inf, np.nan, [2]])
def test_pixel_error_must_be_positive_scalar(error):
    with pytest.raises(ValueError, match="pixel_error_px"):
        refine_marks(_corners(), _MARKS, error)


def test_malformed_marks_and_image_raise():
    image = _corners()
    for pixels in (_MARKS[0], [[np.nan, 0], [20, 23]]):
        with pytest.raises(ValueError, match="marks"):
            refine_marks(image, pixels)
    with pytest.raises(ValueError, match="RGB"):
        refine_marks(image[:, :, 0], _MARKS)
