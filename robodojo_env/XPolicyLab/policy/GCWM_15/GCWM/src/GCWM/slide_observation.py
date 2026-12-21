"""Estimate planar follow-through from two recorded head views. No motion or new images."""

import math

import numpy as np

from . import views
from .hosts import robodojo_sight as sight


def slide_outcome(status):
    """Translate the tracker's motion labels into the graph's evidence states."""
    if status in ("followed", "confirmed"):
        return "confirmed"
    if status in ("drift", "stalled", "contradicted"):
        return "contradicted"
    return "uncertain"


def _track(cv2, view, images, states, polygon, z):
    # Only track visible features of the original footprint. Do not count moving
    # fingers as evidence for an object that may have stayed on the table.
    mask = np.zeros(view.shape, np.uint8)
    cv2.fillConvexPoly(mask, polygon, 1)
    if states is not None:
        mask[sight.robot_pixels(view, states[0], pad_px=4, scale=1.)] = 0
    first, last = images
    p = cv2.goodFeaturesToTrack(first, 80, .04, 4, mask=mask)
    if p is None or len(p) < 4:
        return
    q, ok, err = cv2.calcOpticalFlowPyrLK(first, last, p, None, winSize=(13, 13))
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(last, first, q, None, winSize=(13, 13))
    keep = (ok.ravel() > 0) & (reverse.ravel() > 0) & (err.ravel() < 22)
    keep &= np.linalg.norm((p - back)[:, 0], axis=1) < 1.
    x, y = np.rint(q[:, 0]).astype(int).T
    inside = (x >= 0) & (x < view.shape[1]) & (y >= 0) & (y < view.shape[0])
    keep &= inside
    if states is not None:
        hidden = sight.robot_pixels(view, states[1], pad_px=4, scale=1.)
        keep[inside] &= ~hidden[y[inside], x[inside]]
    required = max(4, .75 * len(p))
    if keep.sum() < required:
        return
    src, dst = (view.on_plane(a[keep, 0, 1], a[keep, 0, 0], z)[0] for a in (p, q))
    # Estimate the object's motion independently of the commanded hand motion.
    fit, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=.003)
    if fit is None or not np.all(np.isfinite(fit)) or inliers.sum() < required:
        return
    selected = inliers.ravel() > 0
    return fit, src[selected], np.median(err[keep][selected])


def matches_stroke(travel, shift):
    """Use the same follow-through test for visual and manually remeasured positions."""
    length = np.linalg.norm(shift)
    return bool(length > 0 and travel @ shift > 0 and np.linalg.norm(travel) >= .5 * length
                and np.linalg.norm(travel - shift) <= max(.003, .2 * length)
                and abs(travel @ [-shift[1], shift[0]]) / length <= .003)


def observe_slide(before, after, box, delta_xy, *, states=None):
    """Estimate planar displacement in metres when the images support a reliable track."""
    uncertain = {"status": "uncertain"}
    try:
        import cv2
    except ImportError:
        return uncertain
    view = sight.head_view()
    center, size = (np.asarray(box[k], dtype=float) for k in ("center", "size"))
    shift = np.asarray(delta_xy, dtype=float)
    z = center[2] + size[2] / 2
    corners = center[:2] + size[:2] * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / 2
    row, col, depth = view.project(np.c_[corners, np.full(4, z)])
    length = np.linalg.norm(shift)
    if not np.isfinite(length) or np.any(depth <= 0) or length * view.fx / depth.max() < 3:
        return uncertain
    polygon = np.rint(np.c_[col, row]).astype(np.int32)
    try:
        images = [np.asarray(views._rgb(im).convert("L")) for im in (before, after)]
        if any(im.shape != view.shape for im in images):
            return uncertain
        tracked = _track(cv2, view, images, states, polygon, z)
    except (cv2.error, OSError, TypeError, ValueError, AttributeError):
        return uncertain
    if tracked is None:
        return uncertain
    fit, points, error = tracked
    # Reject a single patch moving under the arm or apparent scale change due to tipping.
    area = cv2.contourArea(cv2.convexHull(points.astype(np.float32)))
    if (np.any(np.ptp(points, axis=0) < .55 * size[:2])
            or area < .20 * np.prod(size[:2])
            or abs(np.linalg.norm(fit[:, 0]) - 1) > .05):
        return uncertain
    travel = fit @ np.r_[center[:2], 1.] - center[:2]
    yaw = math.degrees(math.atan2(fit[1, 0], fit[0, 0]))
    if abs(yaw) > 5:
        status = "drift"
    elif np.linalg.norm(travel) < .003:
        status = "stalled"
    elif not matches_stroke(travel, shift):
        status = "drift"
    elif error > 15:
        return uncertain
    else:
        status = "followed"
    return dict(status=status, measured_xy=travel.tolist(), yaw_deg=round(yaw, 2))
