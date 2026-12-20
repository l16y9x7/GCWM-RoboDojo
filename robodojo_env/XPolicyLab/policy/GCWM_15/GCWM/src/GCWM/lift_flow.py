"""Head-view evidence of a distal end lagging a trial lift. Advisory only."""

from __future__ import annotations

from itertools import product

import numpy as np

from . import views
from .hosts import robodojo_sight as sight


def _tracks(cv, before, after, hull, pinch):
    """Follow corners on connected edges inside the load, including the pickup anchor."""
    mask = np.zeros(before.shape, np.uint8)
    cv.fillConvexPoly(mask, cv.convexHull(hull.round().astype(np.int32)), 1)
    x, y = cv.Sobel(before, cv.CV_32F, 1, 0), cv.Sobel(before, cv.CV_32F, 0, 1)
    # Reject isolated background features in a loose box. Only edges reaching
    # the gripped region can provide evidence. A gap of a few pixels is allowed.
    edge = (cv.magnitude(x, y) > 75).astype(np.uint8)
    edge = cv.dilate(edge, np.ones((5, 5), np.uint8))
    labels = cv.connectedComponents(mask & edge)[1]
    ys, xs = np.ogrid[:mask.shape[0], :mask.shape[1]]
    core = (xs - pinch[0]) ** 2 + (ys - pinch[1]) ** 2 <= 16**2
    connected = np.unique(labels[core & (labels > 0)])
    if not len(connected):
        return None
    mask *= np.isin(labels, connected)
    pts = cv.goodFeaturesToTrack(before, 60, .012, 4, mask=mask)
    if pts is None or len(pts) < 5:
        return None
    opts = dict(winSize=(11, 11), maxLevel=1)
    goal, ok, err = cv.calcOpticalFlowPyrLK(before, after, pts, None, **opts)
    back, good, _ = cv.calcOpticalFlowPyrLK(after, before, goal, None, **opts)
    matched = (ok[:, 0] & good[:, 0]).astype(bool) & (err[:, 0] < 25)
    matched &= np.linalg.norm(back[:, 0] - pts[:, 0], axis=1) <= 1.2
    return pts[matched, 0], goal[matched, 0]


def _project(view, points):
    rows, cols, _ = view.project(points)
    return np.stack([cols, rows], axis=-1)


def _lag(cv, first, last, box, poses, assessment=None):
    origin, rotation, tcp, final = poses
    view = sight.head_view()
    center = origin + rotation @ np.asarray(box.get("offset", [0., 0., 0.]))
    axes = rotation @ np.asarray(box.get("axes", np.eye(3)))
    corners = np.array(list(product((-.5, .5), repeat=3))) * np.asarray(box["size"])
    xyz = center + corners @ axes.T
    # Compare at the estimated mid-plane only for flat loads. Parallax through
    # a thick object or vanishingly small projected motion is inconclusive.
    if np.ptp(xyz[:, 2]) > .35 * np.max(np.ptp(xyz[:, :2], axis=0)):
        return None
    if not np.isfinite(xyz).all() or np.max(xyz[:, 2]) >= view.pos[2] - .1:
        return None
    hull, pinch = _project(view, xyz), _project(view, origin)
    far_radius = max(26., .5 * np.linalg.norm(hull - pinch, axis=1).max())
    a, b = (np.asarray(views._rgb(im)) for im in (first, last))
    if a.shape != (*view.shape, 3) or b.shape != a.shape:
        return None
    tracks = _tracks(cv, cv.cvtColor(a, cv.COLOR_RGB2GRAY),
                     cv.cvtColor(b, cv.COLOR_RGB2GRAY), hull, pinch)
    if tracks is None:
        return None
    old, now = tracks
    xy, projected = view.on_plane(old[:, 1], old[:, 0], center[2])
    world = np.column_stack((xy, np.full(len(old), center[2])))
    target = _project(view, (world - origin) @ rotation @ final.T + tcp)
    expected, observed = target - old, now - old
    residual = expected - observed
    distance = np.linalg.norm(old - pinch, axis=1)
    signal = np.linalg.norm(expected, axis=1)
    valid = projected & (signal >= 5.) & np.isfinite(now).all(axis=1)
    anchor = valid & (distance <= 16.) & (np.linalg.norm(residual, axis=1) <= 3.)
    far = valid & (distance >= far_radius)
    if assessment is not None:
        assessment.update(near_tracks=int(anchor.sum()), far_tracks=int(far.sum()))
    if anchor.sum() < 2 or far.sum() < 3:
        return None
    if assessment is not None:
        # Positive evidence is deliberately narrower than absence of a lag.
        # Demand distributed tracks on both ends, not just the moving fingers.
        # This checks apparent motion only, never absolute pose or retention.
        agrees = far & (np.linalg.norm(residual, axis=1) <= np.minimum(2.5, .3 * signal))
        if (agrees.sum() >= max(3, .8 * far.sum())
                and np.max(np.ptp(old[agrees], axis=0)) >= 8):
            assessment["status"] = "motion_consistent"
    # Require a distributed majority to miss over half their projected travel
    # in the same direction. A static textured table is not a tracked load.
    along = np.sum(residual * expected, axis=1) / np.maximum(signal, 1.)
    consistent = np.linalg.norm(residual - np.median(residual[far], axis=0), axis=1)
    lag = far & (along > np.maximum(4., .5 * signal)) & (consistent <= 4.)
    if (lag.sum() < max(3, .7 * far.sum()) or np.max(np.ptp(old[lag], axis=0)) < 8
            or np.median(np.linalg.norm(observed[lag], axis=1)) < .75):
        return None
    # Give the actor one real correspondence to inspect. The centroid of
    # sparse features may lie in empty space, e.g. between two prongs.
    observed_xy = np.median(observed[lag], axis=0)
    visible = lag & ((now >= 0) & (now <= np.asarray(view.shape[::-1]) - 1)).all(axis=1)
    reference = None
    if visible.any():
        deviation = np.linalg.norm(observed[visible] - observed_xy, axis=1)
        index = np.flatnonzero(visible)[np.argmin(deviation)]
        reference = dict(close=old[index, ::-1].round().astype(int).tolist(),
                         lift=now[index, ::-1].astype(float).round(1).tolist())
    if assessment is not None:
        assessment["status"] = "possible_lag"
    return dict(
        camera="cam_head", lift_mm=round(float(tcp[2] - origin[2]) * 1000, 1),
        near_xy_px=np.median(observed[anchor], axis=0).astype(float).round(1).tolist(),
        expected_xy_px=np.median(expected[lag], axis=0).round(1).tolist(),
        observed_xy_px=observed_xy.astype(float).round(1).tolist(),
        lag_px=round(float(np.median(along[lag])), 1), tracks=int(lag.sum()),
        far_feature_rc=reference,
        note="Far end may be pivoting or dragging. Compare both ends in the two frames. "
             "Reference pixels are for inspection only.",
        recovery="If still held and unstable, prefer returning to known support over lifting higher. "
                 "Check clearance and confirm support before release. Regrasp nearer the balance point "
                 "to reduce overhang or support the far end with a free arm. "
                 "Try a short lift and verify both ends rise together before carrying.",
    )


def lift_observation(capture, records, actions, arm, start, step, *, assessment=None):
    """A fresh payload belongs to the current close. Never infer a release or pause."""
    from .lift_review import _straight_lift

    if arm not in (actions[step].kwargs.get("loaded_arms") or ()):
        return None
    poses = _straight_lift(capture, actions, arm, start, step)
    if poses is None:
        return None
    if assessment is not None:
        assessment.update(status="not_checked", close_step=start, lift_step=step, camera="cam_head")
    for record in reversed(records):
        if record is actions[start]:
            break
        if (record.tool != "scene" or record.kwargs.get("arm") != arm or not record.ok
                or record.kwargs.get("op") not in ("payload", "clear_payload")):
            continue
        if record.kwargs["op"] == "clear_payload":
            return None
        try:
            import cv2
        except ImportError:
            return None
        first, last = (capture.snapshot(i).get("cam_head") for i in (start, step))
        if first is None or last is None:
            return None
        try:
            if assessment is not None:
                assessment["status"] = "insufficient_evidence"
            advice = _lag(cv2, first, last, record.kwargs, poses, assessment)
        except cv2.error:
            return None
        return dict(close_step=start, lift_step=step, **advice) if advice else None
