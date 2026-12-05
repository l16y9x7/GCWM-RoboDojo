"""Build previews only from the policy's RGB arrays or its archived RGB PNGs."""
from __future__ import annotations

import io
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont, ImageOps

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
BAR = 24
BG = (17, 18, 20)
INK = (255, 229, 52)
REVIEW_DUPLICATE_THRESHOLD = 1.0  # Mean absolute RGB difference, in 0–255 units.


def _rgb(data):
    if isinstance(data, (bytes, bytearray)):
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB")
    if isinstance(data, Image.Image):
        return data.convert("RGB")
    return Image.fromarray(data).convert("RGB")


@lru_cache(maxsize=1)
def _font():
    for name in ("DejaVuSansMono.ttf", "consola.ttf"):
        try:
            return ImageFont.truetype(name, 16)
        except OSError:
            pass
    return ImageFont.load_default()


def _label(canvas, x, y, text):
    draw = ImageDraw.Draw(canvas)
    draw.text((x + 7, y + 2), text, font=_font(), fill=INK)


def _panel(canvas, x, y, width, height, title, data):
    _label(canvas, x, y, title if data is not None else title + " | unavailable")
    if data is not None:
        image = ImageOps.contain(_rgb(data), (width, height), Image.Resampling.LANCZOS)
        canvas.paste(image, (x + (width - image.width) // 2, y + BAR + (height - image.height) // 2))


def _jpeg(canvas):
    out = io.BytesIO()
    canvas.save(out, "JPEG", quality=92, subsampling=0)
    return out.getvalue()


def overview(views, *, step, action, sim_step=None):
    """One observation per sheet. Missing panels never borrow a different frame."""
    canvas = Image.new("RGB", (960, 480 + 2 * BAR), BG)
    _panel(canvas, 0, 0, 640, 480, "HEAD", views.get("cam_head"))
    _panel(canvas, 640, 0, 320, 240, "LEFT WRIST", views.get("cam_left_wrist"))
    _panel(canvas, 640, 240 + BAR, 320, 240, "RIGHT WRIST", views.get("cam_right_wrist"))
    source = f"sim_step {sim_step}" if sim_step is not None else ("initial" if step == 0 else "final")
    _label(canvas, 0, 480 + BAR, f"step {step} | {action} | {source}")
    return _jpeg(canvas)


def _review_candidates(frames):
    """Keep the endpoints, prefer separated motion peaks, then fill time gaps."""
    n = len(frames)
    if n <= 6:
        return list(range(n))
    selected = {0, n - 1}
    try:
        import cv2
        import numpy as np
    except ImportError:
        cv2 = None
    if cv2 is not None:
        scores = [0.0]
        previous = None
        for frame in frames:
            gray = np.asarray(_rgb(frame["images"]["cam_head"]).convert("L").resize((160, 120)))
            if previous is not None:
                flow = cv2.calcOpticalFlowFarneback(previous, gray, None, .5, 3, 15, 3, 5, 1.2, 0)
                scores.append(float(np.hypot(flow[..., 0], flow[..., 1]).mean()))
            previous = gray
        peaks = [i for i in range(1, n - 1)
                 if scores[i] >= .05 and scores[i - 1] < scores[i] >= scores[i + 1]]
        for i in sorted(peaks, key=scores.__getitem__, reverse=True):
            if all(abs(i - j) >= 2 for j in selected):
                selected.add(i)
            if len(selected) == 6:
                break
    while len(selected) < 6:
        selected.add(max(range(n), key=lambda i: min(abs(i - j) for j in selected)))
    return sorted(selected)


def _review_indices(frames):
    """Compare unlabelled candidates with the last retained view, preserving both endpoints."""
    candidates = _review_candidates(frames)
    if len(candidates) <= 2:
        return candidates

    def thumbnail(index):
        image = _rgb(frames[index]["images"]["cam_head"])
        return image.resize((32, 32), Image.Resampling.BOX).tobytes()

    kept = [candidates[0]]
    previous = thumbnail(kept[0])
    for index in candidates[1:-1]:
        current = thumbnail(index)
        difference = sum(abs(a - b) for a, b in zip(previous, current)) / len(current)
        if difference >= REVIEW_DUPLICATE_THRESHOLD:
            kept.append(index)
            previous = current
    kept.append(candidates[-1])
    return kept


def review_frames(frames):
    """Select once so the sheet and the retained originals use identical frame numbers."""
    frames = [f for f in frames if f["images"].get("cam_head") is not None]
    if len(frames) < 2:
        return []
    return [{**frames[i], "images": {"cam_head": frames[i]["images"]["cam_head"]}}
            for i in _review_indices(frames)]


def review_sheet(frames, *, step):
    if not frames:
        return None
    cols = 2 if len(frames) == 4 else min(3, len(frames))
    rows = (len(frames) + cols - 1) // cols
    canvas = Image.new("RGB", (320 * cols, (240 + BAR) * rows), BG)
    for slot, frame in enumerate(frames):
        _panel(canvas, slot % cols * 320, slot // cols * (240 + BAR), 320, 240,
               f"HEAD | step {step} | sim_step {frame['sim_step']}", frame["images"]["cam_head"])
    return _jpeg(canvas)


def review(frames, *, step):
    """A chronological head-camera strip for a failed action, with lookup indices."""
    return review_sheet(review_frames(frames), step=step)
