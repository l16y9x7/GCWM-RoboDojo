"""Full-boundary distance, projected separation and signed containment."""

import json

import numpy as np
import pytest

from GCWM import outline_geometry
from GCWM.outline_geometry import compare_outlines


def _box(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) / 1000.0


def test_outline_vertex_to_edge_gap_and_signed_axis_have_distinct_meanings():
    a = _box(0, 20, 30, 60)
    b = _box(45, 0, 80, 90)
    result = compare_outlines(a, b, error_mm=2, axis=[4, 0], limits_mm=(10, 20))
    assert result["spacing"] == "within"
    assert result["edge_gap_mm"] == pytest.approx(15)
    assert result["axis_gap_mm"] == pytest.approx(15)
    assert result["containment_margin_mm"] == pytest.approx(-45)
    assert result["containment"] == "outside"
    (x, y), (xx, yy) = result["closest_xy_m"]
    assert (x, xx) == pytest.approx((0.03, 0.045)) and y == pytest.approx(yy)
    json.dumps(result, allow_nan=False)
    reverse = compare_outlines(b, a, error_mm=1, axis=[1, 0], limits_mm=(0, None))
    assert reverse["axis_gap_mm"] == pytest.approx(-80)
    assert reverse["spacing"] == "outside"
    assert reverse["closest_xy_m"][0][0] == pytest.approx(0.045)


def test_outline_nested_reversed_and_closed_contours():
    a = _box(5, 10, 25, 20)
    b = _box(0, 0, 30, 30)
    result = compare_outlines(np.vstack((a, a[0])), b[::-1], error_mm=4.0)
    assert result["containment"] == "inside"
    assert result["containment_margin_mm"] == pytest.approx(5.0)
    assert result["edge_gap_mm"] == pytest.approx(5.0)
    assert "axis_gap_mm" not in result and "spacing" not in result
    assert compare_outlines(a, b, error_mm=5.0)["containment"] == "borderline"
    assert compare_outlines(a, a, error_mm=0.0)["containment"] == "borderline"


def test_centroid_is_only_a_diagnostic_and_ignores_vertex_density():
    b = _box(0, 0, 30, 30)
    a = _box(12, 5, 34, 25)
    # Extra samples along just one edge move a vertex average but not the centroid.
    dense = np.vstack([a[0], np.linspace(a[1], a[2], 25), a[3]])
    for shape in (a, dense, dense[::-1]):
        result = compare_outlines(shape, b, error_mm=1.0)
        assert result["center_margin_mm"] == pytest.approx(7)
        assert result["containment_margin_mm"] == pytest.approx(-4)
        assert result["containment"] == "outside"
        assert "Full outline" in result["containment_note"]
        ambiguous = compare_outlines(shape, b, error_mm=4.0)
        assert ambiguous["containment"] == "borderline"
        assert "unresolved" in ambiguous["containment_note"]
    on_edge = compare_outlines(_box(20, 5, 40, 25), b, error_mm=1.0)
    assert on_edge["center_margin_mm"] == 0.0
    assert "containment_note" not in on_edge


def test_outline_crossing_edges_with_no_vertex_inside_have_zero_gap():
    a = _box(-20, -3, 20, 3)
    b = _box(-4, -15, 4, 15)
    result = compare_outlines(a, b, error_mm=2.0)
    assert result["edge_gap_mm"] == 0.0
    assert result["closest_xy_m"][0] == result["closest_xy_m"][1]
    assert np.abs(result["closest_xy_m"][0]) == pytest.approx([0.004, 0.003])
    assert result["containment_margin_mm"] == pytest.approx(-16.0)
    assert result["containment"] == "outside"


def test_outline_concave_notch_catches_exit_between_vertices_off_midpoint():
    b = (
        np.array([[0, 0], [100, 0], [100, 70], [26, 70], [26, 34], [15, 34], [15, 70], [0, 70]])
        / 1000.0
    )
    a = _box(9, 15, 90, 60)
    for region in (b, b[::-1]):
        result = compare_outlines(a, region, error_mm=1.0)
        assert result["edge_gap_mm"] == 0.0
        assert result["containment_margin_mm"] == pytest.approx(-5.5)
        assert result["containment"] == "outside"
        assert compare_outlines(a, region, error_mm=6.0)["containment"] == "borderline"
        tangent = compare_outlines(_box(9, 15, 90, 34), region, error_mm=0.0)
        assert tangent["containment"] == "borderline"
        # The edge along y=70 only meets the notch at region vertices.
        flush = compare_outlines(_box(9, 15, 90, 70), region, error_mm=0.0)
        assert flush["containment_margin_mm"] == pytest.approx(-5.5)


def test_outline_deepest_exit_can_be_off_center_between_two_crossings():
    b = (
        np.array([[0, 0], [100, 0], [100, 80], [70, 80], [40, 20], [20, 20], [20, 80], [0, 80]])
        / 1000.0
    )
    out = compare_outlines(_box(10, 10, 90, 60), b, error_mm=18.0)
    # The vertical and oblique notch walls are equally distant here.
    expected = 40 / (1 + np.sqrt(1.25))
    assert out["containment"] == "outside"
    assert out["containment_margin_mm"] == pytest.approx(-expected, abs=1e-6)


def test_outline_oblique_clearance_uses_edge_not_nearest_vertex():
    triangle = [[0.0, 0.01], [0.01, 0.0], [0.02, 0.02]]
    other = _box(-15, -15, 0, 0)
    result = compare_outlines(triangle, other, error_mm=0.2, axis=[-1.0, -1.0])
    assert result["edge_gap_mm"] == pytest.approx(5 * np.sqrt(2))
    assert result["axis_gap_mm"] == pytest.approx(result["edge_gap_mm"])
    assert result["closest_xy_m"][0] == pytest.approx([0.005, 0.005])


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ([8, 13], "within"),
        ([9, 13], "borderline"),
        ([None, 11], "borderline"),
        ([None, 8], "outside"),
        ([12, None], "outside"),
        ([11, None], "borderline"),
    ],
)
def test_outline_spacing_includes_pixel_uncertainty(limits, expected):
    out = compare_outlines(_box(0, 0, 10, 10), _box(20, 0, 30, 10), error_mm=1, limits_mm=limits)
    assert out["spacing"] == expected


def test_outline_axis_error_is_separate_from_containment_error():
    out = compare_outlines(
        _box(0, 0, 10, 10),
        _box(20, 0, 30, 10),
        error_mm=21,
        axis=[1, 0],
        axis_error_mm=1,
        limits_mm=[8, 12],
    )
    assert out["containment"] == "borderline"
    assert out["spacing"] == "within"
    assert out["axis_error_mm"] == 1 and out["error_mm"] == 21


def test_outline_multiple_blocks_retain_deepest_notch(monkeypatch):
    monkeypatch.setattr(outline_geometry, "_BLOCK", 2)
    region = [[0, 0], [120, 0], [120, 90]]
    x = 110
    for width in (2, 5, 9, 4, 20, 7):
        region.extend([[x, 90], [x, 30], [x - width, 30], [x - width, 90]])
        x -= width + 5
    region.append([0, 90])
    out = compare_outlines(_box(4, 6, 116, 68), np.array(region) / 1000.0, error_mm=2.0)
    assert out["containment"] == "outside"
    assert out["containment_margin_mm"] == pytest.approx(-10.0)


def test_outline_dense_crossings_bound_intermediate_matrices(monkeypatch):
    # Each of two 256-point sawtooth boundaries crosses the other 64,516 times.
    a = np.array(
        [[(-1) ** (i + 1) * 0.07, -0.048 + 0.096 * i / 253] for i in range(254)]
        + [[-0.08, 0.048], [-0.08, -0.048]]
    )
    project = outline_geometry._project

    def bounded(points, polygon):
        assert len(points) <= 256
        return project(points, polygon)

    monkeypatch.setattr(outline_geometry, "_project", bounded)
    out = compare_outlines(a, a[:, ::-1], error_mm=0.1)
    assert out["edge_gap_mm"] == 0
    assert out["containment"] == "outside"
    assert -34 < out["containment_margin_mm"] < -32


@pytest.mark.parametrize(
    "invalid",
    [
        [[0, 0], [1, 1], [1, 0], [0, 1]],  # crossing
        [[0, 0], [1, 1], [2, 2]],  # collinear
        [[0, 0], [1, 0], [0.5, 0], [1, 1]],  # backtracking
        [[0, 0], [1, 0], [1, 1], [0, 0], [0, 1]],  # repeats
        [[0, 0], [1, 0], [0, np.nan]],
        [],
        [1, 2],
        [[0, 0], [1, 0]],
    ],
)
def test_outline_invalid_polygon_is_not_reported_as_a_measurement(invalid):
    with pytest.raises(ValueError):
        compare_outlines(_box(0, 0, 1, 1), invalid, error_mm=0)


@pytest.mark.parametrize(
    "options",
    [
        dict(axis=[0, 0]),
        dict(axis=[0, 1, 0]),
        dict(axis=[0.0, np.inf]),
        dict(error_mm=-0.1),
        dict(error_mm=np.nan),
        dict(error_mm=True),
        dict(limits_mm=[None, None]),
        dict(limits_mm=[15, 10]),
        dict(limits_mm=[0, np.inf]),
    ],
)
def test_outline_invalid_options_raise_value_error(options):
    with pytest.raises(ValueError):
        compare_outlines(_box(0, 0, 2, 1), _box(3, 0, 4, 2), **{"error_mm": 1.0, **options})
