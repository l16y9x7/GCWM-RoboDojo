"""Pinhole controls for comparing selected edges and contours across views."""

import json

import numpy as np
import pytest

from GCWM import geometry
from GCWM.hosts.robodojo_sight import View, intrinsic_matrix
from GCWM.vision_geometry import measure_features

PLANE = dict(point=[0., 0., 0.], normal=[0., 0., 1.])


def _camera(x=0., y=0.):
    pose = np.eye(4)
    pose[:3, 3] = [x, y, 1.]
    return View(intrinsic_matrix(500.), pose)


def _edge(v, x, start=-.12, end=.13, dx=0., z=0.):
    rc = geometry.project(v, [[x, start, z], [x + dx, end, z]])
    return dict(kind="edge", rc=rc.tolist(), support=100, residual_px=0.1)


def _pair(v):
    return v, _edge(v, -.07), _edge(v, .07)


def _centers(v):
    a, b = geometry.project(v, [[-.07, .01, 0], [.07, .01, 0]])
    return v, dict(kind="contour", center_rc=a.tolist()), dict(kind="contour", center_rc=b.tolist())


def _unknown(observations, **params):
    result = measure_features(observations, **params)
    assert result["status"] == "unknown" and result["reason"]
    assert "distance_mm" not in result
    json.dumps(result, allow_nan=False)


def test_stereo_edges_do_not_require_corresponding_segment_endpoints():
    a, b = _camera(-.2), _camera(.2)
    first = a, _edge(a, -.07), _edge(a, .07, .07, -.08)
    other = b, _edge(b, -.07, .09, -.04), _edge(b, .07, -.13, .12)
    result = measure_features([first, other])
    assert result["status"] == "measured" and result["advisory"]
    assert result["distance_mm"] == 140 and result["overlap_mm"] == 110
    assert 0 < result["error_mm"] < result["distance_mm"]
    json.dumps(result, allow_nan=False)


def test_slanted_plane_and_free_stereo_give_true_distance():
    # The height difference must contribute to spacing.
    observations = [(v, _edge(v, -.04), _edge(v, .04, z=.06))
                    for v in (_camera(-.2), _camera(.2))]
    plane = dict(point=[-.04, 0., 0.], normal=[-.06, 0., .08])
    assert measure_features(observations)["distance_mm"] == 100
    for selections in (observations[:1], observations):
        result = measure_features(selections, plane=plane)
        assert result["status"] == "conditional" and result["assumed_plane"]
        assert result["distance_mm"] == 100
    _unknown(observations, plane=PLANE)


@pytest.mark.parametrize("features", [_pair, _centers])
def test_plane_and_uncertainty(features):
    selected = [features(_camera())]
    _unknown(selected)
    _unknown(selected, plane=dict(point=[0., 0., 0.], normal=[0., 0., 0.]))
    _unknown(selected, plane=dict(point=[0., 0., 2.], normal=[0., 0., 1.]))
    coarse = measure_features(selected, plane=PLANE)
    fine = measure_features(selected, plane=PLANE, pixel_error_px=1.)
    assert coarse["status"] == "conditional" and coarse["advisory"]
    assert coarse["distance_mm"] == fine["distance_mm"] == 140
    assert coarse["error_mm"] > fine["error_mm"] > 0
    json.dumps(coarse, allow_nan=False)


@pytest.mark.parametrize("features", [_pair, _centers])
def test_degenerate_or_contradictory_views(features):
    a, b, c = features(_camera(-.2)), features(_camera(.2)), features(_camera())
    _unknown([a, a])
    _unknown([a, features(_camera(-.19))])
    _unknown([a, (b[0], b[2], b[1])])
    _unknown([a, (b[0], b[2], b[1]), c])
    _unknown([a, (b[0], b[2], b[1])], plane=PLANE)
    _unknown([(a[0], a[1], a[1])], plane=PLANE)
    _unknown([a, b], pixel_error_px=np.nan)


def test_transverse_uncertainty_is_retained_without_counting_it_as_width():
    # ±2 px on each projected edge at 500px focal length. A 400 mm
    # baseline yields >40 mm combined depth uncertainty for two points.
    data = [_pair(_camera(x)) for x in (-.2, .2)]
    result = measure_features(data)
    assert 8.4 < result["error_mm"] < 25
    for drift in (-2., 2.):
        # Move one end of the pair closer and the other farther in depth.
        observed = [_pair(_camera(x)) for x in (-.2, .2)]
        for sign, (_, a, b) in zip((-1, 1), observed, strict=True):
            for start, end in zip(a["rc"], b["rc"], strict=True):
                start[1] += drift * sign
                end[1] -= drift * sign
        noisy = measure_features(observed)
        assert abs(noisy["distance_mm"] - 140) < result["error_mm"]


def test_stereo_centers_require_same_landmarks_and_remain_conditional():
    a, b = _centers(_camera(-.2)), _centers(_camera(.2))
    result = measure_features([a, b])
    assert result["status"] == "conditional" and result["metric"] == "center_distance"
    assert result["distance_mm"] == 140 and result["error_mm"] > 0
    b[1]["center_rc"][0] += 20
    _unknown([a, b])


@pytest.mark.parametrize("features", [_pair, _centers])
def test_facing_cameras_can_reverse_pixel_order(features):
    pose = np.diag([-1., 1., -1., 1.])
    pose[:3, 3] = [.38, 0., -1.]
    a = features(_camera(-.02))
    b = features(View(intrinsic_matrix(500.), pose))
    good = measure_features([a, b])
    assert good["distance_mm"] == 140
    _unknown([a, (b[0], b[2], b[1])])


def test_disjoint_and_crossing_lines_or_baseline_along_an_edge_are_ambiguous():
    a, b = _camera(), _camera(.2)
    _unknown([_pair(a), _pair(_camera(y=.2))])
    _unknown([_pair(a), (b, _edge(b, -.07, .14, .24), _edge(b, .07))])
    _unknown([(a, _edge(a, -.07), _edge(a, .07, dx=-.20))], plane=PLANE)
    _unknown([(a, _edge(a, -.07), _edge(a, .07, .124, .26))], plane=PLANE)
    _unknown([(a, _edge(a, -.07), _edge(a, .07, .04, .05))], plane=PLANE)
    _unknown([(a, _edge(a, 0), _edge(a, .003))], plane=PLANE)
    _unknown([(a, _edge(a, .04), _edge(a, .06))],
             plane=dict(point=[.05, 0., 0.], normal=[1., 0., 0.]))


def test_crop_bounds_and_invalid_inputs_are_not_silently_clipped():
    v, a, b = _pair(_camera())
    _unknown([])
    _unknown([(v, a, _centers(v)[1])], plane=PLANE)
    for update in (dict(rc=[[2, -1], [110, 0]]), dict(residual_px=np.nan),
                   dict(rc=[[np.inf, 3], [8, 7]]), dict(support=2), dict(rc=[3, 4])):
        _unknown([(v, a, {**b, **update})], plane=PLANE)
