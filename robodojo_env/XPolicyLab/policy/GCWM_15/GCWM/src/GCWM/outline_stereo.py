"""Local horizontal plane sweep, prioritizing synchronized RGB views."""

import numpy as np


def _sample(xy, slope):
    # Equal arc lengths avoid letting many vertices on a small textured arc
    # outweigh the rest of the boundary. Both quantities vary linearly per edge.
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.roll(xy, -1, 0) - xy, axis=1))]
    t = np.linspace(0, arc[-1], 96, endpoint=False)
    path = np.column_stack((xy, slope))
    return np.stack([np.interp(t, arc, np.r_[v, v[0]]) for v in path.T], axis=1)


def _project(view, xyz):
    r, c, depth = view.project(xyz)
    pixels = np.stack((r, c), axis=-1)
    visible = (depth > 0) & (pixels >= 5).all(-1) & (pixels < np.array(view.shape) - 5).all(-1)
    tangent = np.roll(pixels, -1, -2) - np.roll(pixels, 1, -2)
    normal = tangent[..., ::-1] * [-1, 1]
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    return pixels, normal, visible


def _contrast(image, pixels, normal):
    import cv2

    def read(offset):
        coords = (pixels + offset * normal)[..., ::-1].astype(np.float32)
        return cv2.remap(image, coords, None, cv2.INTER_LINEAR).astype(float)

    return read(1.5) - read(-1.5)


def _conflicting_arc(votes, k, uncertainty):
    """Test every continuous 1/6-perimeter arc, including across the seam.

    A visible side can move one long edge to another plane. An occluded arc
    has weak votes everywhere, whereas a mismatched arc strongly supports a
    different height and has no equivalent match within the uncertainty band.
    """
    window = max(1, votes.shape[1] // 6)
    padded = np.pad(votes, ((0, 0), (0, window - 1)), mode="wrap")
    sums = np.cumsum(np.pad(padded, ((0, 0), (1, 0))), axis=1)
    scores = (sums[:, window:] - sums[:, :-window]) / window
    peak = scores.max(axis=0)
    nearby = scores[abs(np.arange(len(scores)) - k) <= uncertainty].max(axis=0)
    return np.any((peak > 0.60) & (peak - nearby > 0.35))


def _match(view, fetch, sweep, heights, primary, first, pixel_error_px, *, obscured=False):
    pixels, normal, visible = _project(view, sweep)
    # The horizontal surface must be in front of both lenses and viewed
    # from the same side. Five pixels are reserved for the RGB samples.
    above = np.sign(primary.pos[2] - heights[len(heights) // 2])
    for eye in primary, view:
        visible &= ((eye.pos[2] - heights) * above > 0.001)[:, None]
    if visible.mean(axis=1).max() < 0.5:
        return None
    # A long line sliding along itself is not a depth cue. Measure the
    # component of stereo disparity normal to each local edge, in px/mm.
    velocity = (pixels[2:] - pixels[:-2]) * 0.5
    speed = abs((normal[1:-1] * velocity).sum(-1))
    if speed.max() < 0.05:
        return None
    rgb = fetch()
    source_px, _, _ = _project(primary, sweep[len(sweep) // 2])

    def length(p):
        return np.linalg.norm(np.roll(p, -1, -2) - p, axis=-1).sum(-1)

    # Compare a wider intensity step when the second view is magnified.
    ratio = np.clip(length(pixels[1:-1]) / max(length(source_px), 1e-6), 1, 3)
    contrast = _contrast(rgb, pixels[1:-1], normal[1:-1] * ratio[:, None, None])
    agree = (contrast * first).sum(axis=-1)
    # Prefer similar signed RGB changes. Allow lighting changes across cameras.
    denom = np.maximum(np.linalg.norm(contrast, axis=-1), 50) * np.maximum(
        np.linalg.norm(first, axis=-1), 50
    )
    signal = np.maximum(0, agree) / denom
    weights = np.minimum(1, speed / 0.18)
    votes = visible[1:-1] * weights * signal
    scores = votes.mean(axis=1)
    k = int(scores.argmax())
    if scores[k] < 0.32 or k < 2 or k >= len(scores) - 2:
        return None
    peak = scores[k]
    summit = np.flatnonzero(scores >= 0.94 * peak)
    if summit[0] == 0 or summit[-1] == len(scores) - 1 or np.max(np.diff(summit), initial=0) > 3:
        return None
    k = int(round(float(summit.mean())))
    support = votes[k] > 0.4
    # A single narrow arc can align with many unrelated edges.
    phase = np.exp(2j * np.pi * np.arange(len(support)) / len(support))
    if visible[k + 1].mean() < 0.5 or support.mean() < 0.25 or abs(phase[support].mean()) > 0.70:
        return None
    if obscured and (support.mean() < 0.6 or any(s.sum() < 3 for s in np.array_split(support, 6))):
        # With an occluded fixed camera there is no independent outline at
        # that endpoint. Require distributed wrist support around the face.
        return None
    xyz = sweep[k + 1]
    # Project one millimetre along each second-view ray back into the
    # original image for the source side's pixel-to-height uncertainty.
    rays = xyz - view.pos
    if np.any(abs(rays[:, 2]) < 1e-5):
        return None
    p, n, _ = _project(primary, xyz)
    r, c, _ = primary.project(xyz + 0.001 * rays / rays[:, 2:3])
    reverse = abs(((np.column_stack((r, c)) - p) * n).sum(-1))
    # At least two pixels per camera, no artificial precision gain from the number
    # of vertices. A broad or competing peak cannot establish a precise z.
    shifts = np.stack((speed[k], reverse))[:, support]
    uncertainty = np.median((pixel_error_px / np.maximum(shifts, 1e-6)).sum(axis=0))
    plateau = np.flatnonzero(scores >= 0.85 * peak)
    width = int(np.max(abs(plateau - k)))
    if (
        uncertainty > 22
        or width > max(4, uncertainty)
        or _conflicting_arc(votes, k, max(uncertainty, width) + 0.5)
    ):
        return None
    return dict(
        z=round(float(heights[k + 1]), 6),
        z_error_mm=round(float(max(uncertainty, width)) + 0.5, 2),
        coverage=round(float(support.mean()), 3),
    )


_UNAVAILABLE = (AttributeError, LookupError, TypeError, ValueError, RuntimeError, OSError)


def estimate_height(robot, step, source, images, *, pixel_error_px=2.0):
    """Estimate z on a 1 mm grid from delivered RGB only. No motion or scene writes.

    The second view can be absent or disagree with another view. In either
    case, leave the caller's single-view measurement intact. Bind the supplied
    image cache to one endpoint, as in measure_outlines.
    """
    xy, _, info, marks, _, slope = source
    if marks is None or slope is None or not np.isfinite(pixel_error_px):
        return None
    camera = marks[0]
    cameras = [name for name in getattr(robot, "CAMERAS", ()) if name != camera]
    if not cameras:
        return None

    def image(name, view):
        if name not in images:
            images[name] = robot.image(name, step=step)
        rgb = images[name]
        if rgb.shape != (*view.shape, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected the original RGB resolution")
        if name != camera and np.array_equal(rgb, images[camera]):
            raise ValueError("Duplicate RGB cannot establish stereo disparity")
        return rgb

    z = info["z"]
    # Local search around the projected face. A too-small declared height
    # error should not force the secondary observation to agree with it.
    extent = int(np.clip(3 * info["z_error_mm"], 45, 80))
    heights = z + np.arange(-extent, extent + 1) / 1000
    path = _sample(xy, slope)
    sweep = np.empty((len(heights), len(path), 3))
    sweep[:, :, :2] = path[None, :, :2] + (heights[:, None, None] - z) * path[None, :, 2:]
    sweep[:, :, 2] = heights[:, None]
    try:
        primary = robot._view(camera, step)
        pixels, normal, visible = _project(primary, sweep[extent : extent + 1])
        if visible.mean() < 0.8:
            return None
        first = _contrast(image(camera, primary), pixels, normal) * visible[..., None]
    except _UNAVAILABLE:
        return None
    estimates = []
    for other in cameras:
        try:
            view = robot._view(other, step)
            if np.linalg.norm(view.pos - primary.pos) < 1e-5:
                continue
            match = _match(
                view,
                lambda name=other, v=view: image(name, v),
                sweep,
                heights,
                primary,
                first,
                max(2.0, pixel_error_px),
            )
        except _UNAVAILABLE:
            continue
        if match:
            estimates.append(dict(camera=other, **match))
    if not estimates:
        from .outline_history import historical_height

        try:
            return historical_height(
                robot,
                step,
                source,
                images,
                primary,
                pixels,
                normal,
                sweep,
                heights,
                first,
                pixel_error_px,
            )
        except _UNAVAILABLE:
            return None
    best = min(estimates, key=lambda r: r["z_error_mm"])
    if any(
        abs(r["z"] - best["z"]) * 1000 > r["z_error_mm"] + best["z_error_mm"] for r in estimates
    ):
        return None
    return best
