"""A sharper image does not compensate for a poor stereo baseline."""

import numpy as np

from GCWM import geometry
from GCWM.hosts import robodojo_sight as sight
from GCWM.measurements import measure_gap


def _corners(points):
    rows, cols = np.indices(sight.IMAGE_SHAPE)
    side = np.where(points[0] < points[1], -1., 1.)
    image = np.full((*rows.shape, 3), 30.)
    for (r, c), (dr, dc) in zip(points, (side, -side), strict=True):
        y = np.clip((rows - r) * dr + .5, 0, 1)
        x = np.clip((cols - c) * dc + .5, 0, 1)
        image += (x * y)[..., None] * [180, 180, 130]
    return image.astype(np.uint8)


def _case(shift=0.):
    # At this observation pose the two wrists subtend 59 degrees. Head and left
    # wrist alone subtend 12 degrees and are sensitive to small marking errors.
    left = sight.wrist_view([.162891, -.318157, .949664, .858663, -.065209, .112944, .495670])
    right = sight.wrist_view([.25, -.15, 1.075, .5, -.5, .5, .5])
    cameras = {"head": sight.head_view(), "left": left, "right": right}
    pair = np.array([[.25, -.15, .89], [.25, -.15, .86]])
    marks = {name: (v, geometry.project(v, pair)) for name, v in cameras.items()}
    ray = pair[0] - left.pos
    corners = pair + shift * ray / np.linalg.norm(ray)
    images = {name: _corners(geometry.project(v, corners)) for name, v in cameras.items()}
    images["right"] = 127 + images["right"] // 64
    return marks, images


def _measure(marks, images=None):
    return measure_gap(marks, [0., 0., -1.], 2., tolerance=.003, axial_tolerance=.01,
                       image_for=images.get if images else None)


def test_refinement_preserves_more_precise_wrist_baseline():
    marks, images = _case()
    raw = _measure(marks)
    narrow = _measure({k: v for k, v in marks.items() if k != "right"}, images)
    assert narrow["refined"] and narrow["pixel_error_px"] < 1.
    assert raw["lateral_error_m"] < .003 < narrow["lateral_error_m"]
    selected = _measure(marks, images)
    assert not selected["refined"] and "precision" in selected["refinement_reason"]
    assert selected["cameras"] == ["left", "right"]
    assert selected["alignment"] == "aligned"
    assert selected["lateral_error_m"] == raw["lateral_error_m"]


def test_incompatible_reconstruction_requires_reobservation():
    marks, images = _case(shift=.002)
    assert _measure(marks)["alignment"] == "aligned"
    result = _measure(marks, images)
    assert result["alignment"] == result["status"] == "unknown"
    assert not result["precision_ok"] and "disagree" in result["reason"]
