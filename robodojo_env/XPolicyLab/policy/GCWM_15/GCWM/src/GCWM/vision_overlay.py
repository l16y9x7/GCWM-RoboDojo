"""Numbered, display-only crops of edge and contour candidates."""

import io
import math

from PIL import Image, ImageDraw

from .views import BG, _font

_COLORS = {"edge": (42, 224, 255), "contour": (255, 181, 51)}


def _spread(group, extent, pitch):
    """Centre crowded labels by averaging the two possible packing directions."""
    def pack(positions):
        low = pitch // 2
        high = extent - len(group) * pitch + low
        for pos in positions:
            centre = min(high, max(pos, low))
            yield centre
            low, high = centre + pitch, high + pitch

    forward = pack(p for p, _, _ in group)
    reverse = list(pack(extent - p for p, _, _ in reversed(group)))
    return [(a + extent - b) // 2 for a, b in zip(forward, reversed(reverse), strict=True)]


def _labels(paths, width, height, spacing):
    """Route short leaders to the four margins, preserving order on each side."""
    size = width, height
    sides = {(axis, end): [] for axis in (0, 1) for end in (0, 1)}
    for name, points in paths.items():
        options = []
        for (axis, end), group in sides.items():
            # axis runs along the margin, e.g. x on the top and bottom.
            pitch = spacing[axis]
            if len(group) >= size[axis] // pitch:
                continue
            border = end * size[1 - axis]
            anchor = min(points, key=lambda p: abs(p[1 - axis] - border))
            position = anchor[axis]
            crowding = sum(max(0, pitch - abs(p - position)) for p, _, _ in group)
            # Prefer to lead away from a long edge along its direction.
            cross = abs(points[-1][axis] - points[0][axis])
            cost = abs(anchor[1 - axis] - border) + crowding + cross
            options.append((cost, axis, end, position, anchor))
        _, axis, end, position, anchor = min(options)
        sides[axis, end].append((position, name, anchor))

    for (axis, end), group in sides.items():
        offset = spacing[1 - axis] // 2
        outside = size[1 - axis] + offset if end else -offset
        group.sort()
        slots = _spread(group, size[axis], spacing[axis])
        for pos, (_, name, anchor) in zip(slots, group, strict=True):
            yield name, anchor, (pos, outside) if axis == 0 else (outside, pos)


def _leader(draw, start, end, color):
    """Dash the leader so it cannot be mistaken for an observed edge."""
    length = math.dist(start, end)
    dx, dy = ((b - a) / length for a, b in zip(start, end, strict=True))
    x, y = start
    for d in range(0, int(length), 9):
        segment = (x + dx * d, y + dy * d, x + dx * (d + 5), y + dy * (d + 5))
        draw.line(segment, (*BG, 160), width=3)
        draw.line(segment, color)
    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline=BG)


def draw_candidates(image, roi, candidates, *, selected=(), guide_rc=None):
    """Return PNG bytes and [width, height] for a half-open original xyxy crop.

    Paths are in original (row, col) pixels. Only the display copy is scaled
    and annotated. Labels stay outside the crop, including for dense scenes.
    """
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]):
        raise ValueError("Expected a nonempty ROI within the original image")
    if len(candidates) > 12:
        raise ValueError("At most 12 candidates fit on one overlay")
    w, h = x1 - x0, y1 - y0
    zoom = min(640 / w, 480 / h, 12)
    cw, ch = max(1, round(w * zoom)), max(1, round(h * zoom))
    # IDs increment across calls. Size the margins for the actual longest ID.
    font = _font()
    longest = max((font.getlength(c["id"]) for c in candidates), default=0)
    px, py = max(48, 2 * math.ceil(longest / 2) + 16), 30
    # Even an extremely thin crop needs enough margin for all twelve IDs.
    width, height = max(cw, 3 * px), max(ch, 3 * py)
    left, top = (width - cw) // 2, (height - ch) // 2
    canvas = Image.new("RGB", (width + 2 * px, height + 2 * py), BG)
    crop = Image.fromarray(image[y0:y1, x0:x1])
    resample = Image.Resampling.NEAREST if zoom >= 1 else Image.Resampling.LANCZOS
    crop = crop.resize((cw, ch), resample)
    if guide_rc is not None:
        # Clip a projected reference polygon to the display crop, never the source.
        guide = [((c - x0 + .5) * cw / w, (r - y0 + .5) * ch / h) for r, c in guide_rc]
        ImageDraw.Draw(crop).line(guide + guide[:1], _COLORS["edge"], width=3, joint="curve")
    canvas.paste(crop, (px + left, py + top))
    draw = ImageDraw.Draw(canvas, "RGBA")

    def pixel(rc):
        r, c = rc
        return left + int((c - x0 + .5) * cw / w), top + int((r - y0 + .5) * ch / h)

    def shift(point):
        return point[0] + px, point[1] + py

    paths, colors = {}, {}
    for candidate in candidates:
        name = candidate["id"]
        points = [pixel(rc) for rc in candidate["rc"]]
        if candidate["kind"] == "contour":
            points.append(points[0])
        paths[name] = points
        colors[name] = _COLORS[candidate["kind"]]

    labels = list(_labels(paths, width, height, (px, py)))
    for name, anchor, badge in labels:
        _leader(draw, shift(anchor), shift(badge), colors[name])
    # Keep selected geometry visible where candidates cross.
    for name in sorted(paths, key=lambda key: key in selected):
        path = [shift(p) for p in paths[name]]
        stroke = 4 if name in selected else 2
        draw.line(path, (*BG, 190), width=stroke + 2, joint="curve")
        draw.line(path, colors[name], width=stroke, joint="curve")
    for name, _, badge in labels:
        x, y = shift(badge)
        color = colors[name]
        fill, ink = (color, BG) if name in selected else (BG, color)
        dx = px // 2 - 3
        draw.rounded_rectangle((x - dx, y - 12, x + dx, y + 12), radius=5,
                               fill=fill, outline=color)
        draw.text((x, y), name, fill=ink, font=font, anchor="mm")

    out = io.BytesIO()
    canvas.save(out, "PNG")
    return out.getvalue(), list(canvas.size)
