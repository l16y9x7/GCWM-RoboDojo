"""Visual confirmation of one press/release using three same-camera RGB frames."""

from __future__ import annotations

import math

import numpy as np


def _result(status, reason, measurements=None):
    return {"status": status, "reason": reason, "measurements": measurements or {}}


def _box(roi, frame):
    values = np.asarray(roi)
    if values.shape != (4,) or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("ROI must be four integer xyxy coordinates")
    x0, y0, x1, y1 = map(int, values)
    h, w = frame.shape[:2]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("ROI outside image")
    if min(x1 - x0, y1 - y0) < 4:
        raise ValueError("ROI too small to identify a visible feature")
    return x0, y0, x1, y1


def _track(before, frame, box, centre, radius):
    """Match a textured patch by translation. Reject weak and non-unique matches."""
    x0, y0, x1, y1 = box
    h, w = frame.shape[:2]
    ys = np.linspace(y0, y1 - 1, min(16, y1 - y0), dtype=int)
    xs = np.linspace(x0, x1 - 1, min(16, x1 - x0), dtype=int)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    yy, xx = yy.ravel(), xx.ravel()
    patch = before[yy, xx].astype(np.int16)
    # A uniform patch can match an occluder or the background.
    if patch.std(axis=0).max() < 14:
        return None
    cx, cy = centre
    dx = np.arange(max(-x0, cx - radius), min(w - x1, cx + radius) + 1)
    dy = np.arange(max(-y0, cy - radius), min(h - y1, cy + radius) + 1)
    if len(dx) < 3 or len(dy) < 3:
        return None
    losses = []
    for offset in dy:
        candidates = frame[yy + offset, xx + dx[:, None]].astype(np.int16)
        # Weight the least consistent pixels as well as the overall patch.
        errors = np.abs(candidates - patch).mean(axis=2)
        n = max(1, errors.shape[1] // 5)
        worst = np.partition(errors, errors.shape[1] - n, axis=1)[:, -n:]
        losses.append((errors.mean(axis=1) + worst.mean(axis=1)) / 2)
    losses = np.asarray(losses)
    iy, ix = np.unravel_index(np.argmin(losses), losses.shape)
    best = float(losses[iy, ix])
    if best > 15 or abs(dx[ix] - cx) == radius or abs(dy[iy] - cy) == radius:
        return None
    # Reject aliases even one pixel away: a repeated texture cannot prove identity.
    losses[iy, ix] = np.inf
    if float(losses.min()) - best < 2.0:
        return None
    return int(dx[ix]), int(dy[iy])


def verify_press_frames(before, pressed, released, cap_roi, base_roi, direction,
                        min_travel_px, return_tolerance_px=1.5):
    """Verify a visible down/up cycle against an independently calibrated travel.

    Provide time-ordered, same-camera uint8 RGB frames from one attempted press.
    Select two separate textured features in the first frame (integer pixel
    xyxy, high edge exclusive): one on the cap moving with it, one on its
    stationary base. The direction is the calibrated image-plane downstroke,
    and min_travel_px is the minimum displacement for a full press in this view
    and resolution. A view without measurable projected travel is unsuitable.
    Three unlabeled frames do not establish a count over an entire trajectory.
    """
    try:
        frames = [np.asarray(f) for f in (before, pressed, released)]
        before, pressed, released = frames
        if any(f.shape != before.shape or f.ndim != 3 or f.shape[2] != 3
               or f.dtype != np.uint8 for f in frames):
            return _result("unknown", "missing or incompatible uint8 RGB frames")
        cap = _box(cap_roi, before)
        base = _box(base_roi, before)
        if max(cap[0], base[0]) < min(cap[2], base[2]) and max(cap[1], base[1]) < min(cap[3], base[3]):
            return _result("unknown", "cap and reference features overlap")
        axis = np.asarray(direction, dtype=float)
        if axis.shape != (2,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-8:
            return _result("unknown", "missing calibrated image-plane direction")
        axis = axis / np.linalg.norm(axis)
        travel, tolerance = float(min_travel_px), float(return_tolerance_px)
        if not (math.isfinite(travel) and math.isfinite(tolerance) and
                1 <= tolerance < travel / 2 and travel <= 40):
            return _result("unknown", "calibration outside measurable range")
    except (TypeError, ValueError, OverflowError):
        return _result("unknown", "invalid images, ROI, or calibration")

    radius = math.ceil(travel * 1.6) + 3
    measurements = {"min_travel_px": travel, "return_tolerance_px": tolerance}
    for phase, frame in (("pressed", pressed), ("released", released)):
        reference = _track(before, frame, base, (0, 0), 12)
        if reference is None:
            return _result("unknown", f"{phase}: base not reliably visible", measurements)
        location = _track(before, frame, cap, reference, radius)
        if location is None:
            return _result("unknown", f"{phase}: cap not reliably visible", measurements)
        relative = np.subtract(location, reference)
        along = float(relative @ axis)
        across = float(np.linalg.norm(relative - along * axis))
        measurements[phase] = {"reference_shift_xy": list(reference),
                               "relative_shift_xy": relative.tolist(),
                               "along_px": along, "across_px": across}
        if across > tolerance:
            return _result("unknown", f"{phase}: motion off calibrated axis", measurements)
    down = measurements["pressed"]["along_px"]
    up = measurements["released"]["relative_shift_xy"]
    if down >= travel and np.linalg.norm(up) <= tolerance:
        return _result("confirmed", "full downstroke and return visible", measurements)
    if down >= travel and measurements["released"]["along_px"] >= travel:
        return _result("contradicted", "cap still depressed at release observation", measurements)
    # Identical endpoints can miss a short cycle between exposures.
    return _result("unknown", "supplied frames do not resolve a complete cycle", measurements)
