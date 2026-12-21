"""Compare the visible trailing end to rigid-grasp motion during insertion."""

import numpy as np

from . import views
from .hosts import robodojo_sight as sight
from .lift_flow import _project, _tracks
from .placement import _corners, _robot_state


def _visible_end(image, tip, pinch, side, width):
    """Check for a distinct strip between the two flanks of the projected load."""
    line = tip + np.linspace(.1, .45, 7)[:, None] * (pinch - tip)
    samples = line[:, None] + np.array([-.7, 0., .7])[:, None] * width * side
    if np.any(samples < 0) or np.any(samples > np.array(image.shape[1::-1]) - 1):
        return False
    x, y = samples.round().astype(int).T
    left, middle, right = image[y, x].astype(float)
    # Both neighbours should differ from the interior in a consistent direction.
    contrast = np.sum((middle - left) * (middle - right), axis=1)
    return np.count_nonzero(contrast > 30**2) >= 4


def _matches_end(cv, before, after, tip, pinch, width, expected, delta):
    """Cross-check sparse flow against the whole cap, including its outer edge."""
    center = np.rint(.80 * tip + .20 * pinch).astype(int)
    radius = int(min(.27 * np.linalg.norm(tip - pinch), .65 * width))
    span = int(np.ceil(expected + 3))
    if np.any(center - span - radius < 0) or np.any(center + span + radius >= before.shape[1::-1]):
        return False
    x, y = center
    near = radius + span
    patch = before[y-radius:y+radius+1, x-radius:x+radius+1]
    area = after[y-near:y+near+1, x-near:x+near+1]
    score = cv.matchTemplate(area, patch, cv.TM_CCOEFF_NORMED)
    v, u = np.ogrid[-span:span+1, -span:span+1]
    agrees = (u - delta[0]) ** 2 + (v - delta[1]) ** 2 <= 2.5**2
    match = np.max(score[agrees], initial=-1.)
    return match > .8 and match > .025 + np.max(score[~agrees], initial=-1.)


def _lag(cv, images, states, arm, box, direction):
    view = sight.head_view()
    first, last = (state.arm(arm) for state in states)
    _, start = _corners(first, box)
    _, end = _corners(last, box)
    # Follow the same trailing face in both frames, away from the stationary
    # entrance. A broad or end-on silhouette cannot isolate that feature.
    z = start @ direction
    face = z <= z.min() + .2 * np.ptp(z)
    if face.sum() != 4 or np.any(view.project(np.vstack((start, end)))[2] <= .03):
        return
    hull = _project(view, start)
    tip = _project(view, start[face].mean(axis=0))
    travel = _project(view, end[face].mean(axis=0)) - tip
    expected = np.linalg.norm(travel)
    pinch = _project(view, first.tcp_pos)
    overhang = np.linalg.norm(pinch - tip)
    if expected < 6 or overhang < 24:
        return
    axis = (pinch - tip) / overhang
    side = np.array([-axis[1], axis[0]])
    width = np.ptp(hull[face] @ side)
    if width < 6 or width > overhang or travel @ axis < .9 * expected:
        return
    a, b = (np.asarray(views._rgb(image)) for image in images)
    if (a.shape != (*view.shape, 3) or b.shape != a.shape
            or not _visible_end(a, tip, pinch, side, width)):
        return
    tracks = _tracks(cv, cv.cvtColor(a, cv.COLOR_RGB2GRAY),
                     cv.cvtColor(b, cv.COLOR_RGB2GRAY), hull, pinch)
    if tracks is None:
        return
    old, new = tracks
    visible = ((new >= 0) & (new <= np.asarray(view.shape[::-1]) - 1)).all(axis=1)
    old, new = old[visible], new[visible]
    masked = []
    for state, points in zip(states, (old, new), strict=True):
        mask = sight.robot_pixels(view, _robot_state(state), pad_px=2)
        x, y = points.round().astype(int).T
        masked.append(mask[y, x])
    # Require observed hand motion as a control against stale or repeated images.
    flow = new - old
    hand = _project(view, last.tcp_pos) - pinch
    near = masked[0] & masked[1] & (np.linalg.norm(old - pinch, axis=1) <= 22)
    # Visible fingers and palm can be closer to the camera than the TCP.
    hand_motion = np.linalg.norm(hand)
    follows = np.linalg.norm(flow - hand, axis=1) <= max(2, .3 * hand_motion)
    if hand_motion < 4 or np.count_nonzero(near & follows) < 2:
        return
    far = ~(masked[0] | masked[1]) & ((old - tip) @ axis < .5 * overhang)
    if far.sum() < 3:
        return
    delta = np.median(flow[far], axis=0)
    inliers = far & (np.linalg.norm(flow - delta, axis=1) <= 2)
    if inliers.sum() < max(3, .6 * far.sum()) or np.ptp(old[inliers] @ side) < .3 * width:
        return
    delta = np.median(flow[inliers], axis=0)
    observed = delta @ travel / expected
    if (observed > .55 * expected or expected - observed < 4
            or not _matches_end(cv, a, b, tip, pinch, width, expected, delta)):
        return
    representative = np.argmin(np.linalg.norm(flow[inliers] - delta, axis=1))
    return dict(status="possible_lag", expected_px=round(float(expected), 1),
                observed_px=round(float(observed), 1), tracks=int(inliers.sum()),
                feature_rc=old[inliers][representative, ::-1].astype(int).tolist(),
                note="Trailing feature lagged along projected travel. Depth assumes a rigid grasp. "
                     "Check grip slip and tip against entrance before inferring seating.")


def observe_insert(robo, before, args):
    """Read only existing endpoint images. A match cannot prove seating or support."""
    try:
        arm, after = args["arm"], robo._last_state
        memory = robo._ledger.memory
        hold = memory._holds.get(arm, {})
        box = memory._facts.get("load/" + arm, {})
        capture = getattr(robo._backend, "_capture", None)
        if (capture is None or after is None or after.step <= before.step
                or hold.get("status") != "assumed" or box.get("status") != "estimated"
                or box.get("cycle") != hold["cycle"]):
            return
        import cv2

        states = before, after
        frames = [capture.snapshot(state.step)["cam_head"] for state in states]
        if hint := _lag(cv2, frames, states, arm, box, args["direction"]):
            return dict(arm=arm, camera="cam_head", from_step=before.step, step=after.step, **hint)
    except Exception:
        # Optional evidence cannot alter motion results, release permissions or recovery.
        return
