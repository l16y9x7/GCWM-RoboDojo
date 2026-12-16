"""RGB-only candidate detection tests, independent of the agent and simulator."""

import json

import numpy as np
import pytest

from GCWM.vision_features import detect_contours, detect_edges

cv2 = pytest.importorskip("cv2")
ROI = (31, 22, 220, 160)


@pytest.fixture
def panel():
    frame = np.zeros((170, 260, 3), np.uint8)
    frame[40:112, 50:112] = 255
    return frame


@pytest.fixture
def shapes(panel):
    cv2.ellipse(panel, (169, 83), (38, 28), 30, 0, 360, (255,) * 3, -1)
    cv2.ellipse(panel, (169, 83), (25, 12), 30, 0, 360, (0,) * 3, -1)
    return panel


@pytest.mark.parametrize(
    ("direction", "axis", "coords"),
    [("vertical", 1, [49.5, 111.5]), ("horizontal", 0, [39.5, 111.5])],
)
def test_edge_pairs_use_full_frame_rc_and_signed_contrast(panel, direction, axis, coords):
    lines = detect_edges(panel, ROI, direction=direction)
    assert json.loads(json.dumps(lines, allow_nan=False)) == lines
    lines.sort(key=lambda e: e["rc"][0][axis])
    assert [e["polarity"] for e in lines] == ["dark_to_light", "light_to_dark"]
    for e, pos in zip(lines, coords, strict=True):
        assert np.allclose(np.array(e["rc"])[:, axis], pos, atol=0.25)
        assert e["rc"][0][1 - axis] < e["rc"][1][1 - axis]
        assert e["residual_px"] < 0.5
        assert e["length_px"] > 55
        assert e["support"] > 50


def test_distinct_inner_outer_edges_are_selectable(panel):
    panel[:] = 0
    panel[:, 61:66] = 255
    panel[:, 161:166] = 255
    lines = detect_edges(panel, ROI, direction="vertical")
    columns = sorted(e["rc"][0][1] for e in lines)
    assert columns == pytest.approx([60.5, 65.5, 160.5, 165.5], abs=0.25)


def test_separate_collinear_segments_do_not_bridge_occlusion(panel):
    panel[:] = 0
    panel[35:80, 140:] = 255
    panel[96:145, 140:] = 255
    lines = detect_edges(panel, ROI, direction="vertical")
    assert len(lines) == 2
    first, last = sorted(lines, key=lambda e: e["rc"][0][0])
    assert first["rc"][1][0] < 81
    assert last["rc"][0][0] > 95


def test_rgb_boundary_with_little_luminance_change(panel):
    panel[:, :120] = [255, 0, 0]
    panel[:, 120:] = [0, 130, 0]
    (edge,) = detect_edges(panel, ROI)
    assert edge["polarity"] == "color_change"
    assert np.allclose(np.array(edge["rc"])[:, 1], 119.5, atol=0.25)


def test_diagonal_segments_found_only_in_any_direction(panel):
    panel[:] = 0
    cv2.line(panel, (75, 40), (175, 140), (255,) * 3, 7)
    assert len(detect_edges(panel, ROI)) == 2
    assert not detect_edges(panel, ROI, direction="vertical")
    assert not detect_edges(panel, ROI, direction="horizontal")


def test_nested_boundaries_survive_canny_deduplication(shapes):
    outlines = detect_contours(shapes, ROI)
    assert json.loads(json.dumps(outlines, allow_nan=False)) == outlines
    assert [o["shape"] for o in outlines] == ["rectangle", "ellipse", "ellipse"]
    assert all(3 <= len(o["rc"]) <= 32 for o in outlines)
    outer, inner = detect_contours(shapes, ROI, shape="ellipse")
    assert outer["area_px"] > 2 * inner["area_px"]
    for ellipse in [outer, inner]:
        assert ellipse["center_rc"] == pytest.approx([83, 169], abs=1)
    (rect,) = detect_contours(shapes, ROI, shape="rectangle")
    assert rect["center_rc"] == pytest.approx([75.5, 80.5], abs=1)
    assert [min(p[k] for p in rect["rc"]) for k in [0, 1]] == pytest.approx([40, 50], abs=1)


def test_generic_closed_outlines_do_not_require_a_shape_fit(panel):
    panel[:] = 0
    cv2.fillConvexPoly(panel, np.array([[65, 80], [105, 120], [155, 70]]), (255,) * 3)
    (candidate,) = detect_contours(panel, ROI)
    assert candidate["shape"] == "contour"
    assert detect_contours(panel, ROI, shape="contour") == [candidate]
    assert not detect_contours(panel, ROI, shape="rectangle")
    assert not detect_contours(panel, ROI, shape="ellipse")


def test_roi_cut_is_not_a_physical_outline(panel):
    assert not detect_contours(panel, (80, 22, 220, 160))


def test_small_break_keeps_visible_contour_but_not_large_occlusion(monkeypatch, panel):
    mask = np.zeros((138, 189), np.uint8)
    cv2.rectangle(mask, (25, 20), (90, 90), 255)
    monkeypatch.setattr(cv2, "Canny", lambda *args, **kwargs: mask)
    mask[20, 52:54] = 0
    (result,) = detect_contours(panel, ROI)
    assert 0.9 <= result["edge_fraction"] < 1
    mask[20, 40:65] = 0
    assert not detect_contours(panel, ROI)


@pytest.mark.parametrize("detect", [detect_edges, detect_contours])
def test_proposals_are_bounded_repeatable_and_read_only(shapes, detect):
    prior = shapes.copy()
    shapes.flags.writeable = False
    candidates = detect(shapes, ROI, limit=2)
    assert len(candidates) == 2
    assert candidates == detect(shapes, ROI, limit=2)
    assert candidates == detect(shapes, ROI, limit=12)[:2]
    assert np.array_equal(prior, shapes)


@pytest.mark.parametrize("detect", [detect_edges, detect_contours])
def test_no_fabricated_geometry_from_empty_or_tiny_region(panel, detect):
    assert not detect(panel, (20, 70, 22, 90))
    assert not detect(panel, (125, 22, 210, 150))
