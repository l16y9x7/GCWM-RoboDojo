"""Read-only planar registration of two closed boundaries. No object identity or grip claims."""

import numpy as np

from .outline_geometry import _polygon
from .outline_vision import _compact, _silhouette, _source
from .vision_candidates import _roi


def _sample(points, count=128):
    """Area centroid and equal arc samples independent of vertex density and winding."""
    p = _polygon(points)
    shift = p.mean(axis=0)
    p = p - shift
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
    if abs(cross.sum()) < 1e-6:
        raise ValueError("Need a closed boundary with positive area.")
    center = (cross @ (p + q)) / (3 * cross.sum())
    ring = p if cross.sum() > 0 else p[::-1]
    loop = np.vstack([ring, ring[0]])
    arc = np.r_[0., np.linalg.norm(np.diff(loop, axis=0), axis=1).cumsum()]
    grid = np.arange(count) * (arc[-1] / count)
    sampled = np.stack([np.interp(grid, arc, col) for col in loop.T], axis=1)
    return center + shift, sampled - center


def _matches(a, b):
    # Enumerate starting points rather than assuming matching corners or a principal axis.
    x = a[:, 0] + 1j * a[:, 1]
    y = b[:, 0] + 1j * b[:, 1]
    score = np.fft.ifft(np.conj(np.fft.fft(x)) * np.fft.fft(y))
    strength = np.abs(score)
    maxima = np.flatnonzero((strength >= np.roll(strength, 1)) & (strength >= np.roll(strength, -1)))
    ranked = maxima[np.argsort(-strength[maxima])]
    return np.angle(score[ranked[:8]])


def _fit(a, b, theta):
    """Refine a cyclic fit against continuous segments. Keep scale fixed, forbid reflections."""
    edges = np.roll(b, -1, axis=0) - b
    inv = 1 / np.sum(edges * edges, axis=1)
    for _ in range(12):
        c, s = np.cos(theta), np.sin(theta)
        p = a @ np.array([[c, s], [-s, c]])
        d = p[:, None] - b
        t = np.clip(np.einsum("ijk,jk->ij", d, edges) * inv, 0, 1)
        d -= t[:, :, None] * edges
        dist = np.einsum("ijk,ijk->ij", d, d)
        ids = dist.argmin(axis=1)
        residual = d[np.arange(len(p)), ids]
        tangent = edges[ids]
        normal = tangent[:, ::-1] * [-1, 1] * np.sqrt(inv[ids, None])
        jac = np.sum(p[:, ::-1] * [-1, 1] * normal, axis=1)
        delta = -float(jac @ np.sum(normal * residual, axis=1)) / max(1e-9, jac @ jac)
        if abs(delta) < 1e-6:
            break
        theta += np.clip(delta, -.05, .05)
    return theta


def _error(a, b):
    d = a[:, None] - b
    square = np.einsum("ijk,ijk->ij", d, d)
    # Two-sided coverage matters: a short fragment can fit a long edge perfectly.
    return np.sqrt(np.mean(np.r_[square.min(0), square.min(1)]))


def _degrees(radians):
    return float((np.rad2deg(radians) + 180) % 360 - 180)


def align_boundaries(current, target):
    """Fit A→B in world XY. Return correction about the current area centroid, in mm/deg."""
    origin, a = _sample(current)
    dest, b = _sample(target)
    size = np.sqrt(np.mean(np.sum(a*a, axis=1)))
    fits = []
    for theta in _matches(a, b):
        angle = _fit(a, b, theta)
        c, s = np.cos(angle), np.sin(angle)
        fits.append((_error(a @ np.array([[c, s], [-s, c]]), b), angle))
    error, best = min(fits)
    if error > size * .12:
        raise ValueError("Different outlines or occlusion. Check the visible faces and plane heights.")
    result = dict(status="estimated", pivot_xy_mm=origin.round(3).tolist(),
                  delta_xy_mm=(dest-origin).round(3).tolist(), fit_rms_mm=round(float(error), 3))
    if any(e <= error + size * .018 and abs(_degrees(a2-best)) > 12 for e, a2 in fits):
        result.update(yaw_delta_deg=None, reason="Ambiguous rotation. Use a separate orientation mark.")
    else:
        result.update(yaw_delta_deg=round(_degrees(best), 3))
    return result


def _face(image, roi):
    """Separate a uniform face from darker side walls within an isolated silhouette."""
    import cv2

    box = _roi(roi, image)
    x, y, right, bottom = box
    rc = _silhouette(image, box)
    # Keep pixels recovered by the tight-crop retry in _silhouette.
    lo_y, lo_x = np.floor(rc.min(axis=0)).astype(int)
    hi_y, hi_x = np.ceil(rc.max(axis=0)).astype(int)
    x, y = max(0, min(x, lo_x - 1)), max(0, min(y, lo_y - 1))
    right = min(image.shape[1], max(right, hi_x + 2))
    bottom = min(image.shape[0], max(bottom, hi_y + 2))
    tile = image[y:bottom, x:right].astype(float)
    mask = np.zeros(tile.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(rc[:, ::-1] - [x, y]).astype(np.int32)], 1)
    core = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
    if core.sum() < 16 or not (mask == 0).any():
        raise ValueError("Need a distinct flat face with background around it.")
    color = np.median(tile[core], axis=0)
    background = np.median(tile[mask == 0], axis=0)
    radius = np.clip(.3 * np.linalg.norm(color - background), 12, 50)
    keep = (np.linalg.norm(tile - color, axis=2) < radius) & (mask != 0)
    outlines, _ = cv2.findContours(keep.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not outlines:
        raise ValueError("No uniform visible face. Select a contour or ordered boundary.")
    face = max(outlines, key=cv2.contourArea)
    if cv2.contourArea(face) < .45 * mask.sum():
        raise ValueError("Fragmented face. Use shape='silhouette' or an ordered boundary.")
    points = face[:, 0, ::-1] + [y, x]
    return _compact(points)[0] if len(points) > 256 else points


def register(robot, step, pair, camera, pixels, images):
    """First outline is current, second is the desired footprint, possibly from an older frame."""
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError("Use register=[current, target].")
    sources, points = [], []
    for side, item in enumerate(pair):
        if not isinstance(item, dict):
            raise ValueError("Supply outline dictionaries.")
        args = dict(item)
        when = args.pop("step", step)
        if type(when) is not int or not 0 <= when <= step or not side and when != step:
            raise ValueError("Only the target outline can use an earlier numbered step.")
        cache = images if when == step else {}
        face = "roi" in args and args.get("shape", "face") == "face"
        if face:
            if args.keys() & {"xy", "rc", "id"}:
                raise ValueError("Choose one source per outline.")
            cam = args.get("camera") or camera or "cam_head"
            if cam not in cache:
                cache[cam] = robot.image(cam, step=when)
            args.pop("shape", None)
            args["rc"] = _face(cache[cam], args.pop("roi"))
        xy, _, info, *_ = _source(robot, when, args, camera, pixels, cache, None)
        if face:
            info.update(source="face")
        points.append(xy)
        sources.append(dict(info, step=when))
    return dict(align_boundaries(*points), sources=sources)


def revisit(robot, step, height, points, opening, compared):
    """Recheck a previously marked location in a fixed view. Never assume identity or intent."""
    low, high = np.min(points, axis=0), np.max(points, axis=0)
    extent = high - low
    if extent.min() < 8:
        return
    size = np.array(robot._view("cam_head", step).shape)
    pad = np.ceil(np.maximum(6., extent * .2))
    lo, hi = np.maximum(0, np.floor(low - pad)), np.minimum(size, np.ceil(high + pad + 1))
    nearby = np.asarray(opening)
    nearby = nearby[((nearby >= lo) & (nearby < hi)).all(axis=1)]
    if len(nearby) < 4 or (np.ptp(nearby, axis=0) < .5 * extent).any():
        return
    roi = np.r_[lo[::-1], hi[::-1]].astype(int).tolist()
    key = step, tuple(roi), height
    if key in compared:
        return
    if len(compared) > 64:
        compared.clear()
    compared.add(key)
    face = dict(roi=roi, z=height)
    match = register(robot, step, [face, dict(face, step=0)], "cam_head", 1., {})
    if match["yaw_delta_deg"] is None:
        return
    return dict(step=step, reference_step=0, camera="cam_head", roi=roi, assumed_z_m=height,
                **{k: match[k] for k in ("pivot_xy_mm", "delta_xy_mm", "yaw_delta_deg", "fit_rms_mm")},
                scope="Visible face to opening footprint if intended. Rotate about pivot, then translate. "
                      "Check identity and exposure. Refit via measure_candidates with register=[now,target].")
