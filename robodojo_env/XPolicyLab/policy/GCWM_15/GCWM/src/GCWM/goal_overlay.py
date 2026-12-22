"""Display an object goal and an IK estimate on an unmodified camera frame."""

from itertools import pairwise, product
from math import dist

import numpy as np
from PIL import Image, ImageDraw

from .geometry import project
from .hosts.robodojo_scene import box_axes, payload_axes
from .views import BG, _font

_GOAL = (42, 224, 255)
_IK = (255, 181, 51)
_REF = (245, 245, 245)
_CORNERS = np.array(list(product((-.5, .5), repeat=3)))


def _outline(view, box):
    """Use the silhouette of all eight corners, including for upright or tilted loads."""
    center, size = (np.asarray(box[key], dtype=float) for key in ("center", "size"))
    if center.shape != (3,) or size.shape != (3,) or not np.all(size > 0):
        raise ValueError("Invalid box dimensions")
    axes = payload_axes(box_axes(box))
    rc = project(view, center + (_CORNERS * size) @ axes.T)
    if rc.shape != (8, 2) or not np.all((rc >= 0) & (rc < view.shape)):
        raise ValueError("Cannot show complete projected bounds")

    # Monotone chain. Keep only the outside edges to avoid a web of hidden lines.
    if np.min(np.ptp(rc, axis=0)) < 1:
        raise ValueError("Subpixel outline")
    pixels = np.minimum(np.rint(rc), np.asarray(view.shape) - 1)
    xy = sorted({(int(c), int(r)) for r, c in pixels})

    def half(points):
        chain = []
        for x, y in points:
            while len(chain) >= 2:
                (a, b), (u, v) = chain[-2:]
                if (u - a) * (y - v) > (v - b) * (x - u):
                    break
                chain.pop()
            chain.append((x, y))
        return chain[:-1]

    hull = half(xy) + half(reversed(xy))
    if len(hull) < 3:
        raise ValueError("Projected box has no resolvable area")
    return hull + hull[:1]


def _stroke(draw, points, color, dash=0):
    def ink(path):
        draw.line(path, BG, width=4, joint="curve")
        draw.line(path, color, width=2, joint="curve")

    if not dash:
        ink(points)
        return
    for a, b in pairwise(points):
        length = dist(a, b)
        dx, dy = ((v - u) / length for u, v in zip(a, b, strict=True))
        for t in range(0, int(length), dash + 5):
            stop = min(t + dash, length)
            ink([(a[0] + dx * t, a[1] + dy * t), (a[0] + dx * stop, a[1] + dy * stop)])


def draw_goal_overlay(image, view, *, goal, estimate=None, reference=None, within=None):
    """RGB display copy of projected world boxes. Return None for an unusable view.

    Boxes use center and full size in metres with world axes as columns or yaw_deg.
    The IK estimate is a pose from the solver, even when it misses tolerances.
    """
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        return None
    try:
        if image.ndim != 3 or image.shape[2] != 3 or image.shape[:2] != tuple(view.shape):
            return None
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            planned = _outline(view, goal)
            ref = _outline(view, reference) if reference is not None else None
            ik = _outline(view, estimate) if estimate is not None else None
    except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError, RuntimeError):
        return None

    canvas = Image.fromarray(image).copy()
    draw = ImageDraw.Draw(canvas)
    labels = [("NOT OBSERVED", _REF), ("PLANNED", _GOAL)]
    if ref:
        _stroke(draw, ref, _REF, dash=2)
        labels.append(("reference", _REF))
    _stroke(draw, planned, _GOAL)
    if ik:
        _stroke(draw, ik, _IK, dash=7)
        status = "" if within is None else (" (in tol)" if within else " (miss)")
        labels.append(("IK estimate" + status, _IK))

    # Keep all camera coordinates unchanged and put the key away from the goal.
    font = _font()
    widths = [round(font.getlength(text)) + 16 for text, _ in labels]
    key = Image.new("RGB", (sum(widths), 24), BG)
    pen = ImageDraw.Draw(key)
    x = 8
    for (text, color), width in zip(labels, widths, strict=True):
        pen.text((x, 2), text, font=font, fill=color)
        x += width
    key.thumbnail((canvas.width, canvas.height), Image.Resampling.LANCZOS)
    rows = [y for outline in (planned, ik, ref) if outline for _, y in outline]
    top = canvas.height - key.height if min(rows) < canvas.height - max(rows) else 0
    canvas.paste(key, ((canvas.width - key.width) // 2, top))
    return np.array(canvas)


def clearance_profile(side, note, edge, direct, raised, margin):
    """Side projection of sampled payload envelopes. Never used for collision decisions."""
    old, new = (1000 * note[k] for k in ("registered_top_m", "observed_top_m"))
    xs, zs = zip(*direct, *raised, strict=True)
    x0, x1 = min(*xs, edge) - 10, max(*xs, edge) + 10
    z0, z1 = min(*zs, old) - 8, max(*zs, new + margin) + 9
    canvas = Image.new("RGB", (704, 338), (19, 27, 39))
    pen, font = ImageDraw.Draw(canvas), _font()

    def text(x, y, value, color=_REF, align="left"):
        if align == "right":
            x -= round(font.getlength(value))
        pen.text((x, y), value, font=font, fill=color)

    def px(v):
        return round(66 + (v - x0) * 604 / (x1 - x0))

    def py(v):
        return round(259 - (v - z0) * 181 / (z1 - z0))

    text(18, 10, f"FORECAST   /   {side.upper()} LOAD    ·    Z (mm)")
    text(684, 10, "NOT OBSERVED", (182, 196, 214), "right")
    for x, label, color in ((20, "Direct", _IK), (142, "Lift first", _GOAL)):
        pen.line((x, 52, x+28, 52), fill=color, width=3)
        text(x+36, 42, label, color)
    name = str(note["obstacle"])[:13]
    text(684, 42, f"{name}   top {old:.0f} -> {new:.0f} mm", align="right")
    pen.rectangle((px(edge), py(new), 670, 259), fill=(65, 43, 50))
    pen.rectangle((px(edge), py(old), 670, 259), fill=(52, 65, 80))
    for z, color in ((old, (181, 199, 216)), (new, (255, 140, 127))):
        text(53, py(z)-10, f"{z:.0f}", color, "right")
        for x in range(66, px(edge)-2, 9):
            pen.line((x, py(z), x+3, py(z)), fill=color)
        pen.line((px(edge), py(z), 670, py(z)), fill=color, width=2)
    pen.line((px(edge), py(new), px(edge), 259), fill=(255, 140, 127), width=2)
    for series, color in ((direct, _IK), (raised, _GOAL)):
        line = [(px(x), py(z)) for x, z in series]
        pen.line(line, fill=color, width=3)
        for x, y in line[::2] + [line[-1]]:
            pen.ellipse((x-3, y-3, x+3, y+3), fill=color)
    pen.line((66, 259, 670, 259), fill=(132, 150, 171))
    text(67, 266, "Start")
    text(670, 266, "Travel direction  ->", align="right")
    text(18, 303, "Padded load bottom vs leading edge   /   side projection", (182, 196, 214))
    return canvas
