"""Offline checks for the numbered visual candidate layer."""

import io
from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from GCWM.vision_overlay import draw_candidates


def _render(*args, **kwargs):
    data, size = draw_candidates(*args, **kwargs)
    with Image.open(io.BytesIO(data)) as result:
        assert result.format == "PNG" and result.mode == "RGB"
        assert list(result.size) == size
        return np.asarray(result)


def test_empty_crop_preserves_original_pixel_blocks_and_excludes_outside():
    image = np.full((90, 120, 3), 255, dtype=np.uint8)
    crop = image[11:71, 33:113]
    crop[:] = np.arange(80, dtype=np.uint8)[None, :, None]
    crop[-1, -1] = (40, 90, 160)
    rendered = _render(image, (33, 11, 113, 71), [])
    y, x = (rendered.shape[0] - 480) // 2, (rendered.shape[1] - 640) // 2
    expected = crop.repeat(8, axis=0).repeat(8, axis=1)
    np.testing.assert_array_equal(rendered[y:y + 480, x:x + 640], expected)


def test_original_rc_edge_closed_contour_and_selected_stroke_leave_input_unchanged():
    image = np.full((80, 96, 3), 127, dtype=np.uint8)
    image.setflags(write=False)
    roi = (15, 7, 79, 55)  # 64 x 48, enlarged tenfold
    candidates = [
        dict(id="E1", kind="edge", rc=[[10, 20.5], [48, 20.5]]),
        dict(id="C2", kind="contour", center_rc=[27, 49],
             rc=[[17, 39], [17, 59], [37, 59], [37, 39]]),
    ]
    original = deepcopy(candidates)
    plain = _render(image, roi, candidates)
    active = _render(image, roi, candidates, selected=["E1"])
    assert original == candidates and (image == 127).all()
    y = (plain.shape[0] - 480) // 2 + 205  # row 27
    x = (plain.shape[1] - 640) // 2
    edge, closing = plain[y, x + 60], plain[y, x + 245]
    assert not np.array_equal(edge, closing)
    assert not (edge == 127).all() and not (closing == 127).all()
    assert (plain[y, x + 345] == 127).all()  # Unfilled contour.
    assert np.array_equal(plain[y, x + 445], closing)
    assert (active[y] == edge).all(axis=-1).sum() > (plain[y] == edge).all(axis=-1).sum()
    assert np.array_equal(active, _render(image, roi, candidates, selected=("E1",)))


@pytest.mark.parametrize("w,h", [(640, 480), (3, 12), (40, 1), (101, 103)])
def test_twelve_crowded_labels_stay_in_bounds_and_outside_crop(monkeypatch, w, h):
    calls = {}
    original = ImageDraw.ImageDraw.text

    def capture(draw, xy, text, *args, **kwargs):
        calls[text] = draw.textbbox(xy, text, font=kwargs["font"], anchor=kwargs["anchor"])
        return original(draw, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    candidates = [
        dict(id=f"E{9988 + i}", kind="edge", rc=[[0, x], [h - 1, x]])
        for i, x in enumerate(np.linspace(.45 * (w - 1), .55 * (w - 1), 12))
    ]
    image = np.zeros((h, w, 3), dtype=np.uint8)
    rendered = _render(image, (0, 0, w, h), candidates, selected=("E9999",))
    height, width = rendered.shape[:2]
    zoom = min(640 / w, 480 / h, 12)
    left, top = (width - round(w * zoom)) // 2, (height - round(h * zoom)) // 2
    assert set(calls) == {c["id"] for c in candidates}
    for a, b, c, d in calls.values():
        assert 0 <= a < c <= width and 0 <= b < d <= height
        assert c <= left or d <= top or a >= width - left or b >= height - top
    for (a, b, c, d), (e, f, g, k) in combinations(calls.values(), 2):
        assert c <= e or g <= a or d <= f or k <= b


def test_invalid_roi_and_excess_candidates_rejected():
    image = np.zeros((30, 80, 3), dtype=np.uint8)
    for roi in ((-1, 0, 20, 20), (0, 1, 80, 1), (0, 0, 80, 31)):
        with pytest.raises(ValueError, match="ROI"):
            draw_candidates(image, roi, [])
    with pytest.raises(ValueError, match="12"):
        draw_candidates(image, (0, 0, 80, 30), [{}] * 13)
