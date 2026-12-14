"""Build labeled previews from live observations and separate reference images."""
from __future__ import annotations

import hashlib
import io
import math
import textwrap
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
    _label(canvas, x, y, title)
    if data is None:
        _label(canvas, x, y + BAR, "unavailable")
    if data is not None:
        image = ImageOps.contain(_rgb(data), (width, height), Image.Resampling.LANCZOS)
        canvas.paste(image, (x + (width - image.width) // 2, y + BAR + (height - image.height) // 2))


def _jpeg(canvas):
    out = io.BytesIO()
    canvas.save(out, "JPEG", quality=92, subsampling=0)
    return out.getvalue()


def contact_regions(robo, step, cameras, targets, anchors):
    """Prefer visible boundaries over widely separated projections onto a blank surface."""
    import numpy as np

    best, score = None, (0, 0., 0.)
    for camera in CAMERAS:
        if camera not in cameras:
            continue
        view = robo._view(camera, step)
        height, width = view.shape

        def pixel(point):
            y, x, depth = view.project(point)
            if math.isfinite(depth) and depth > 0 and 0 <= x < width and 0 <= y < height:
                return int(x), int(y)
            return None

        if not any(pixel(point) for point in anchors):
            continue
        marks = {}
        if entry := pixel(targets["entry"]):
            marks["E"] = entry
        spread = 0
        if "front" in targets:
            front, support = pixel(targets["front"]), pixel(targets["support"])
            if front and support:
                distance = max(abs(a - b) for a, b in zip(front, support))
                if distance > 4:  # Only offer a distinct pair in a single image.
                    marks.update(F=front, S=support)
                    spread = distance
        if not marks:
            continue
        try:
            rgb = robo.image(camera, step=step)
        except (ValueError, OSError):
            continue
        if rgb.shape[:2] != (height, width):
            continue
        # Contrast is only a view-ranking hint, never evidence of contact.
        contrast = min(np.ptp(rgb[max(0, y-6):y+7, max(0, x-6):x+7], axis=(0, 1)).max()
                       for x, y in marks.values())
        if (len(marks), contrast, spread) > score:
            score = len(marks), contrast, spread
            bins = tuple((key, x // 8 * 8 + 4, y // 8 * 8 + 4) for key, (x, y) in marks.items())
            best = camera, bins, rgb
    return best


def contact_guide(data, bins):
    """Bracket search regions on a copy. Keep predicted points and nearby edges clear."""
    canvas = _rgb(data)
    draw = ImageDraw.Draw(canvas)
    colors = {"E": (0, 235, 255), "F": (255, 210, 57), "S": (129, 255, 148)}
    # Join nearby features. Place their keys outside, in the same spatial order.
    groups = []
    for item in bins:
        group = [item]
        for other in groups.copy():
            if any(max(abs(x - item[1]), abs(y - item[2])) < 48 for _, x, y in other):
                group.extend(other)
                groups.remove(other)
        groups.append(group)
    for group in groups:
        xs, ys = [p[1] for p in group], [p[2] for p in group]
        left, right = max(1, min(xs) - 14), min(canvas.width - 2, max(xs) + 14)
        top, bottom = max(1, min(ys) - 14), min(canvas.height - 2, max(ys) + 14)
        color = colors[group[0][0]] if len(group) == 1 else (245, 245, 245)
        for x, dx in ((left, 7), (right, -7)):
            for y, dy in ((top, 7), (bottom, -7)):
                corner = [(x + dx, y), (x, y), (x, y + dy)]
                draw.line(corner, BG, width=4)
                draw.line(corner, color, width=2)
        vertical = max(ys) - min(ys) >= max(xs) - min(xs)
        group.sort(key=lambda p: p[2 if vertical else 1])
        for i, (key, _, _) in enumerate(group):
            offset = 22 * i - 11 * (len(group) - 1)
            if vertical:
                outside = left + right >= canvas.width and right + 27 < canvas.width
                x = right + 16 if outside or left < 27 else left - 16
                y = (top + bottom) // 2 + offset
            else:
                x = (left + right) // 2 + offset
                outside = top + bottom >= canvas.height and bottom + 27 < canvas.height
                y = bottom + 16 if outside or top < 27 else top - 16
            x = min(canvas.width - 11, max(11, x))
            y = min(canvas.height - 11, max(11, y))
            draw.rounded_rectangle((x - 10, y - 10, x + 10, y + 10), radius=4, fill=BG)
            draw.text((x, y), key, anchor="mm", font=_font(), fill=colors[key])
    out = io.BytesIO()
    canvas.save(out, "PNG")
    return out.getvalue()


def snapshot(robo, step):
    capture = getattr(getattr(robo, "_backend", None), "_capture", None)
    if capture is not None:
        return capture.snapshot(step)
    data = {}
    for camera in CAMERAS:
        try:
            image = robo.artifact(f"{camera}.png", step=step)
            if image is not None:
                data[camera] = image
        except (OSError, IndexError, ValueError, RuntimeError):
            continue
    return data


def frame_digest(images):
    """Match exact native RGB files before adding different action and milestone labels."""
    digest = hashlib.sha256()
    for camera in CAMERAS:
        if camera in images:
            data = images[camera]
            if not isinstance(data, (bytes, bytearray)):
                data = _rgb(data).tobytes()
            digest.update(camera.encode())
            digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


def _draw_views(canvas, x, y, images, footer, *, compact=False, openings=None):
    w, h = (320, 240) if compact else (640, 480)
    title = "HEAD" + "".join(f"   {arm[0].upper()} {value:.3f}" for arm, value in (openings or {}).items())
    _panel(canvas, x, y, w, h, title, images.get("cam_head"))
    _panel(canvas, x + w, y, w // 2, h // 2, "LEFT WRIST", images.get("cam_left_wrist"))
    _panel(canvas, x + w, y + h // 2 + BAR, w // 2, h // 2,
           "RIGHT WRIST", images.get("cam_right_wrist"))
    _label(canvas, x, y + h + BAR, footer)


def frame_label(step, sim_step=None):
    label = f"step {int(step)}"
    return label if sim_step is None else f"{label} | sim frame {int(sim_step)}"


def overview(views, *, step, sim_step=None):
    """One observation per sheet. Missing panels never borrow a different frame."""
    canvas = Image.new("RGB", (960, 480 + 2 * BAR), BG)
    _draw_views(canvas, 0, 0, views, frame_label(step, sim_step))
    return _jpeg(canvas)


def inspection_panel(data, camera, step, sim_step, bbox, marks):
    """Draw a requested crop and native-pixel markers without modifying the source."""
    import numpy as np

    image = _rgb(data)
    x0, y0, x1, y1 = 0, 0, image.width, image.height
    if bbox is not None:
        box = np.asarray(bbox, dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all() or box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("bbox must be (x0,y0,x1,y1) with increasing, finite original pixel coordinates")
        x0, y0 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
        x1, y1 = min(x1, int(np.ceil(box[2]))), min(y1, int(np.ceil(box[3])))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("bbox is outside the original image")
    w, h = 480, 360
    crop = ImageOps.contain(image.crop((x0, y0, x1, y1)), (w, h), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (w, h + 2 * BAR), BG)
    left, top = (w - crop.width) // 2, 2 * BAR + (h - crop.height) // 2
    tile.paste(crop, (left, top))
    _label(tile, 0, 0, f"{camera} | {frame_label(step, sim_step)}")
    _label(tile, 0, BAR, f"source xyxy  {x0}, {y0}, {x1}, {y1}")
    if marks is not None:
        points = np.atleast_2d(np.asarray(marks, dtype=float))
        if not points.size:
            return tile
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("marks must be a (row,col) point or an array of such points")
        draw = ImageDraw.Draw(tile)
        for i, (r, c) in enumerate(points):
            if x0 <= c < x1 and y0 <= r < y1:
                x = left + (c - x0 + .5) * crop.width / (x1 - x0)
                y = top + (r - y0 + .5) * crop.height / (y1 - y0)
                draw.line((x - 5, y, x + 5, y), fill="cyan", width=2)
                draw.line((x, y - 5, x, y + 5), fill="cyan", width=2)
                draw.text((x + 6, y), str(i), fill="cyan", stroke_width=1, stroke_fill="black")
    return tile


def inspection_sheet(tiles):
    w, h = tiles[0].size
    cols = min(2, len(tiles))
    canvas = Image.new("RGB", (cols * w, ((len(tiles) + cols - 1) // cols) * h), BG)
    for i, tile in enumerate(tiles):
        canvas.paste(tile, ((i % cols) * w, (i // cols) * h))
    return _jpeg(canvas)


def demo_overview(heads, example, frames, openings, events):
    """One chronological head-camera sheet. Event detection never affects sampling."""
    w, h = 384, 288
    cols = min(4, len(frames))
    rows = (len(frames) + cols - 1) // cols
    width = cols * w
    footer = []
    for arm in ("left", "right"):
        footer.extend(textwrap.wrap(f"{arm.title()} gripper (approx.)  {events[arm]}",
                                    width=(width - 16) // 10, subsequent_indent="    "))
    header = f"OFFICIAL DEMO {example}  |  REFERENCE ONLY"
    if cols >= 3:
        header += "  |  HEAD  |  25 fps  |  L / R opening from 0 (closed) to 1 (open)"
    bottom = BAR + rows * (h + BAR)
    canvas = Image.new("RGB", (width, bottom + BAR * len(footer)), BG)
    _label(canvas, 0, 0, header)
    for i, (data, frame, (left, right)) in enumerate(zip(heads, frames, openings, strict=True)):
        x, y = (i % cols) * w, BAR + (i // cols) * (h + BAR)
        _panel(canvas, x, y, w, h, f"frame {frame}  |  L {left:.3f}  R {right:.3f}", data)
    for i, line in enumerate(footer):
        _label(canvas, 0, bottom + i * BAR, line)
    return _jpeg(canvas)


def demo_detail(images, example, frame, left, right):
    """Keep the reference label inside every image, even after history pruning."""
    canvas = Image.new("RGB", (960, 480 + 3 * BAR), BG)
    _label(canvas, 7, 0, f"OFFICIAL DEMO {example}  |  REFERENCE ONLY  |  frame {frame}")
    _draw_views(canvas, 0, BAR, images, f"Demo frame {frame}   |   {frame / 25:.2f} s",
                openings={"left": left, "right": right})
    return _jpeg(canvas)


def _review_candidates(frames):
    """Keep the endpoints, prefer separated motion peaks, then fill time gaps."""
    n = len(frames)
    if n <= 6:
        return list(range(n))
    selected = {0, n - 1}
    for i, frame in enumerate(frames):
        if frame.get("keep"):
            selected.add(i)
            if len(selected) == 6:
                return sorted(selected)
    try:
        import cv2
        import numpy as np
    except ImportError:
        cv2 = None
    if cv2 is not None:
        scores = [0.0]
        previous = {}
        for frame in frames:
            current = {}
            motion = []
            for camera, data in frame["images"].items():
                gray = np.asarray(_rgb(data).convert("L").resize((160, 120)))
                current[camera] = gray
                if camera in previous:
                    flow = cv2.calcOpticalFlowFarneback(
                        previous[camera], gray, None, .5, 3, 15, 3, 5, 1.2, 0
                    )
                    motion.append(float(np.hypot(flow[..., 0], flow[..., 1]).mean()))
            if previous:
                scores.append(max(motion, default=0.0))
            previous = current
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
        return {
            camera: _rgb(data).resize((32, 32), Image.Resampling.BOX).tobytes()
            for camera, data in frames[index]["images"].items()
        }

    kept = [candidates[0]]
    previous = thumbnail(kept[0])
    for index in candidates[1:-1]:
        current = thumbnail(index)
        if frames[index].get("keep") or previous.keys() != current.keys() or any(
            sum(abs(a - b) for a, b in zip(previous[c], current[c])) / len(current[c])
            >= REVIEW_DUPLICATE_THRESHOLD for c in current
        ):
            kept.append(index)
            previous = current
    kept.append(candidates[-1])
    return kept


def review_frames(frames):
    """Select once so the sheet and the retained originals use identical frame numbers."""
    frames = [
        {**f, "images": {c: f["images"][c] for c in CAMERAS if f["images"].get(c) is not None}}
        for f in frames
    ]
    frames = [f for f in frames if f["images"]]
    if len(frames) < 2:
        return []
    return [frames[i] for i in _review_indices(frames)]


def review_sheet(frames, *, step):
    if not frames:
        return None
    cols = min(2, len(frames))
    rows = (len(frames) + cols - 1) // cols
    height = 240 + 2 * BAR
    canvas = Image.new("RGB", (480 * cols, height * rows), BG)
    for slot, frame in enumerate(frames):
        _draw_views(canvas, slot % cols * 480, slot // cols * height, frame["images"],
                    frame_label(frame.get("step", step), frame.get("sim_step")), compact=True,
                    openings=frame.get("openings"))
    return _jpeg(canvas)


def review(frames, *, step):
    """Chronological synchronized views of a failed action, with lookup indices."""
    return review_sheet(review_frames(frames), step=step)
