"""Endpoint evidence for Lite placement, using existing observations only."""

import math
import re

import numpy as np

from . import views
from .distance_review import DistanceReview, _interval, _within, distance_limits
from .execution_review import current_measurements
from .hosts import robodojo_kinematics as kin
from .hosts import robodojo_sight as sight
from .slide_observation import _track


# Keep travel lengths, part dimensions and insertion depths out of placement review.
_SPACING = re.compile(r"\b(?:gaps?|clearances?|spacing|distances?|separation|apart)\b|间距|间隙|净空|相隔", re.I)


def check_spacing(ledger, item, task, step):
    """Reuse the actor's latest independent pairs for this goal at this endpoint."""
    target = item.get("target") or item.get("name", "")
    if (re.search(r"\b(?:before release|pre-release|while (?:held|holding)|in transit)\b|松爪前|持物期间", target, re.I)
            and not re.search(r"\b(?:after release|post-release|released|final)\b|松爪后|最终", target, re.I)):
        return
    limits = [limit for limit in distance_limits(item, task) if _SPACING.search(limit["criterion"])]
    if not limits:
        return
    mid = item["id"]
    # The actor can change the active milestone between measuring and submitting.
    # Select by the goal at measurement time. Keep motion records as epoch barriers.
    records = [r for r in ledger.records if r.stateful or
               (r.tool == "approach_gap" and r.kwargs.get("goal_id") == mid)]
    gaps = current_measurements(records, step=step, max_gaps=max(3, len(limits)))
    review = DistanceReview(step, limits, gaps)
    if ledger.memory.pending_placement(mid):
        return dict(reason="A referenced load is still held. Check spacing after release.")
    warning, checks = review.validate(list(review.sources)[-len(limits):], evidence_only=True)
    for check, limit in zip(checks, limits):
        if "problem" in check:
            warning = check["problem"]
            continue
        # A height difference cannot establish a planar edge clearance.
        axis = check["direction"]
        if (re.search(r"\b(?:beside|behind|in front of|left of|right of)\b", limit["criterion"], re.I)
                and abs(axis[2]) > math.hypot(*axis[:2])):
            warning = "The measured axis does not establish a planar gap."
            continue
        if _within(check, limit):
            continue
        lo, hi = _interval(check)
        # As in _within, a distance cap alone applies to magnitude.
        lower = limit["min_m"] if limit["min_m"] is not None else -limit["max_m"]
        upper = limit["max_m"] if limit["max_m"] is not None else math.inf
        interval = f"Gap [{lo:.6g}, {hi:.6g}] m"
        if lower < upper and (hi < lower - 1e-12 or lo > upper + 1e-12):
            return dict(reason=f"{interval} is outside {limit['criterion']}.", distances=[check])
        warning = f"{interval} overlaps a limit."
    if warning:
        return dict(spacing_warning=warning)
    return dict(distances=checks)


def _robot_state(state):
    result = {}
    for arm in kin.ARMS:
        pose = state.arm(arm)
        if len(pose.joints) != 6:
            raise ValueError("Incomplete arm pose")
        result[arm + "_arm_joint_state"] = pose.joints
        result[arm + "_ee_joint_state"] = pose.gripper
        result[arm + "_ee_pose"] = (*pose.eef_pos, *pose.eef_quat)
    return result


def _corners(wrist, box):
    rot = kin.rot_from_quat(wrist.eef_quat)
    center = wrist.tcp_pos + rot @ np.asarray(box["offset"])
    axes = rot @ np.asarray(box.get("axes", np.eye(3)))
    signs = np.array([[x, y, t] for x in (-1, 1) for y in (-1, 1) for t in (-1, 1)])
    return center, center + (signs * np.asarray(box["size"]) / 2) @ axes.T


def _changed_wrist(images, states, arm, start, end, box):
    """Detect a large change of appearance on a stationary wrist, outside both finger masks."""
    if (math.dist(start.tcp_pos, end.tcp_pos) > .001 or
            kin.rotation_error(kin.rot_from_quat(start.eef_quat), kin.rot_from_quat(end.eef_quat)) > .5):
        return
    camera = f"cam_{arm}_wrist"
    if any(camera not in frame for frame in images):
        return
    try:
        import cv2
    except ImportError:
        return
    try:
        view = sight.wrist_view(states[0][arm + "_ee_pose"])
        row, col, depth = view.project(_corners(start, box)[1])
        if np.any(depth < .005):
            return
        mask = np.zeros(view.shape, np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(np.c_[col, row]).astype(np.int32)), 1)
        gray = []
        for frame, state in zip(images, states, strict=True):
            view = sight.wrist_view(state[arm + "_ee_pose"])
            body = sight.robot_pixels(view, state, own=arm, pad_px=5, scale=1.)
            mask[cv2.dilate(body.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0] = 0
            im = np.asarray(views._rgb(frame[camera]).convert("L"))
            if im.shape != view.shape:
                return
            gray.append(cv2.GaussianBlur(im, (5, 5), 0))
        # A disappearing edge alone can be occlusion. Require both departing and
        # arriving edges with intensity changes over the visible load region.
        edges = [cv2.Canny(g, 50, 120) > 0 for g in gray]
        changed = cv2.absdiff(*gray) > 25
        for src, dst in (edges, edges[::-1]):
            selected = src & (mask > 0)
            distance = cv2.distanceTransform((~dst).astype(np.uint8), cv2.DIST_L2, 3)
            if selected.sum() < 80 or (selected & changed & (distance > 12)).sum() < .5 * selected.sum():
                return
        return dict(status="contradicted", camera=camera,
                    reason="Visible contours changed during opening. Check for slide, rotation or tilt.")
    except (cv2.error, OSError, KeyError, TypeError, ValueError, AttributeError):
        return


def footprint_motion(images, states, wrist, box):
    """Check the visible footprint against its pre-open view, independent of the hand.

    Consistent motion is a cue to remeasure. The payload box is only a search
    region and does not establish identity, support or an absolute final gap.
    """
    unknown = dict(status="uncertain", reason="No reliable visible footprint across release.")
    try:
        import cv2
    except ImportError:
        return unknown
    try:
        view = sight.head_view()
        center, corners = _corners(wrist, box)
        xy, z = corners[:, :2], corners[:, 2].max()
        row, col, depth = view.project(np.c_[xy, np.full(8, z)])
        if np.any(depth <= 0) or not np.isfinite([row, col]).all():
            return unknown
        polygon = cv2.convexHull(np.rint(np.c_[col, row]).astype(np.int32))
        gray = [np.asarray(views._rgb(im).convert("L")) for im in images]
        if any(im.shape != view.shape for im in gray):
            return unknown
        tracked = _track(cv2, view, gray, states, polygon, z)
        if tracked is None:
            return unknown
        fit, points, error = tracked
        area = cv2.contourArea(cv2.convexHull(points.astype(np.float32)))
        footprint = cv2.contourArea(cv2.convexHull(xy.astype(np.float32)))
        if (error > 15 or area < .2 * footprint or abs(np.linalg.norm(fit[:, 0]) - 1) > .05
                or np.any(np.ptp(points, axis=0) < .55 * np.ptp(xy, axis=0))):
            return unknown
        shift = np.linalg.norm(fit @ np.r_[center[:2], 1.] - center[:2])
        yaw = abs(math.degrees(math.atan2(fit[1, 0], fit[0, 0])))
        pixel = depth.max() / view.fx
        if shift > max(.005, 3 * pixel) or yaw > 5:
            status = "contradicted"
        elif shift < .003 and yaw < 3:
            status = "confirmed"
        else:
            status = "uncertain"
        return dict(status=status, camera="cam_head", shift_mm=round(float(shift * 1000), 1),
                    yaw_deg=round(yaw, 1))
    except (cv2.error, OSError, KeyError, TypeError, ValueError, AttributeError):
        return unknown


def watch_release(robo, before, record, specs):
    """Compare partial openings and the first retreat to the same pre-release frame."""
    after = robo._last_state
    memory = robo._ledger.memory
    if before is None or after is None or before.step >= after.step:
        return
    for arm in kin.ARMS:
        spec = specs.get(arm, {})
        hold = memory._holds.get(arm, {})
        prior = robo._release_views.get(arm)
        if (spec.get("gripper") == robo.CLOSE or record.kwargs.get("handoff")
                or arm in (record.summary.get("grasp_alerts") or {})
                or (prior and hold and prior[0] != hold["cycle"])):
            robo._release_views.pop(arm, None)
            continue
        opening = spec.get("gripper") == robo.OPEN and after.arm(arm).gripper > before.arm(arm).gripper
        if prior is None and opening and hold.get("entity") and hold["status"] == "assumed":
            box = memory._facts.get("load/" + arm, {})
            if box.get("status") == "estimated" and box.get("cycle") == hold["cycle"]:
                prior = (hold["cycle"], hold["entity"], before, box)
                robo._release_views[arm] = prior
        if not prior:
            continue
        cycle, oid, start, box = prior
        retreat = math.dist(after.arm(arm).tcp_pos, start.arm(arm).tcp_pos) > .005
        if retreat:
            robo._release_views.pop(arm, None)
        if not (opening or retreat):
            continue
        try:
            frames = [views.snapshot(robo, s.step) for s in (start, after)]
            states = [_robot_state(s) for s in (start, after)]
            result = _changed_wrist(frames, states, arm, start.arm(arm), after.arm(arm), box)
            if not result:
                result = footprint_motion([frame["cam_head"] for frame in frames], states, start.arm(arm), box)
        except (KeyError, IndexError, OSError, ValueError, RuntimeError):
            result = dict(status="uncertain", reason="Release views unavailable.")
        record.summary.setdefault("release_observation", {})[arm] = dict(
            entity=oid, cycle=cycle, from_step=start.step, **result
        )
        if result["status"] == "contradicted":
            robo._ledger.pause_motion(
                record.tool, f"Visible change at {oid} during release. Inspect the current view before "
                "continuing. Check position and orientation after the hand clears.", after.step
            )
