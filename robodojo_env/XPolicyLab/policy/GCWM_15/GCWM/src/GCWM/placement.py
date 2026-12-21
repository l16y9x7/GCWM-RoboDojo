"""Endpoint evidence for Lite placement, using existing observations only."""

import math
import re

import numpy as np

from . import views
from .distance_review import DistanceReview, _finite, _interval, _problem, _within, distance_limits
from .execution_review import current_measurements
from .hosts import robodojo_kinematics as kin
from .hosts import robodojo_sight as sight
from .slide_observation import _track


# Keep travel lengths, part dimensions and insertion depths out of placement review.
_SPACING = re.compile(r"\b(?:gaps?|clearances?|spacing|distances?|separation|apart)\b|间距|间隙|净空|相隔", re.I)
_EDGE_GAP = re.compile(
    r"\b(?:edges?|rims?|boundaries|boundary|perimeters?|outlines?)\b|边缘|边界|外沿", re.I)
_OTHER_METRIC = re.compile(
    r"\b(?:vertical|height|depth|z[- ]axis|cent(?:er|re)[- ]"
    r"(?:to[- ]cent(?:er|re)|spacing|distance))\b"
    r"|高度|竖直|垂直|中心距", re.I)


def outline_advice(robot, item, task, step):
    """Extra evidence for Lite self-reports only. Never supplies a verification ID."""
    refs = item.get("refs") or ()
    from .outline_regions import containment_advice, containment_goal
    if containment_goal(item):
        try:
            if result := containment_advice(robot, item, step):
                return result
        except Exception:
            # Missing optional geometry cannot change a self-report verdict.
            pass
        return ("Inner boundary or unambiguous outline missing. Optional "
                "robo.measure_candidates([dict(camera=cam,outlines=[dict(roi=box,z=top),"
                "dict(xy=region,error_mm=err)])],step=" + str(step) + "). Use world XY metres.")
    limit = edge_requirement(item, task)
    if not limit:
        return
    try:
        from .outline_vision import round_face_spacing

        return round_face_spacing(robot, refs, step, limit)
    except Exception:
        # An optional decoder or detector failure must never change the verdict.
        return


def edge_requirement(item, task):
    """Single planar edge constraint for advisory comparisons, in millimetres."""
    refs = item.get("refs") or ()
    target = item.get("target") or item.get("name") or ""
    if (len(refs) != 2 or not all(isinstance(ref, str) for ref in refs)
            or refs[0] == refs[1] or _OTHER_METRIC.search(target)):
        return
    if not (_SPACING.search(target) or re.search(
            r"\b(?:behind|beyond|beside|apart|(?:left|right) of)\b|后方|旁边", target, re.I)):
        return
    limits = distance_limits(item, task)
    if not limits and _SPACING.search(task or ""):
        # Some shortened goals omit the gap. This lookup is advisory only and
        # cannot add a numeric requirement to the original acceptance check.
        limits = distance_limits(dict(item, target=target + " edge gap"), task)
    if len(limits) != 1:
        return
    criterion = limits[0]["criterion"]
    if (_OTHER_METRIC.search(criterion) or not _EDGE_GAP.search(criterion)
            or not _SPACING.search(criterion)):
        return
    return [None if v is None else 1000*v for v in (limits[0]["min_m"], limits[0]["max_m"])]


def _interval_status(measurement, limit):
    """Only a disjoint uncertainty interval establishes a miss."""
    if _within(measurement, limit):
        return "within"
    lo, hi = _interval(measurement)
    lower = limit["min_m"] if limit["min_m"] is not None else -limit["max_m"]
    upper = limit["max_m"] if limit["max_m"] is not None else math.inf
    if lower <= upper and (hi < lower - 1e-12 or lo > upper + 1e-12):
        return "outside"
    return "borderline"


def check_spacing(ledger, item, task, step, *, gaps=None):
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
    if gaps is None:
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
        status = _interval_status(check, limit)
        if status == "within":
            continue
        lo, hi = _interval(check)
        interval = f"Gap [{lo:.6g}, {hi:.6g}] m"
        if status == "outside":
            return dict(reason=f"{interval} is outside {limit['criterion']}.", distances=[check])
        warning = f"{interval} overlaps a limit."
    if warning:
        return dict(spacing_warning=warning)
    return dict(distances=checks)


_CHECK_KEYS = ("measurement_id", "field", "min_m", "max_m")


def _numeric_check(spec, current, records, mid, step):
    """Bind a requested condition to the host copy, never a caller-supplied value."""
    if not isinstance(spec, dict) or set(spec).difference(_CHECK_KEYS):
        return dict(status="unavailable", reason="Use measurement_id, optional field and min_m or max_m.")
    index = spec.get("measurement_id")
    field = spec.get("field", "gap_m")
    low, high = (v.item() if isinstance(v, np.generic) else v
                 for v in (spec.get("min_m"), spec.get("max_m")))
    if (not isinstance(field, str) or field not in ("gap_m", "lateral_offset_m") or
            any(v is not None and not _finite(v) for v in (low, high)) or
            (low is None and (high is None or high < 0)) or
            (low is not None and high is not None and low > high)):
        return dict(status="unavailable", reason="Use gap_m or lateral_offset_m and ordered finite metre limits.")
    if type(index) is not int or not 0 <= index < len(records) or records[index].tool != "approach_gap":
        return dict(status="unavailable", reason="Cite a current approach_gap measurement_id.")
    record = records[index]
    row = dict(measurement_id=index, field=field, min_m=low, max_m=high,
               step=record.summary.get("step"), source=record.kwargs.get("source") or "approach_gap")
    m = current.get(index)
    lateral = field == "lateral_offset_m"
    if row["source"] in ("projection", "insert"):
        problem = "Predictions and insert feedback cannot confirm an observed object outcome."
    elif record.kwargs.get("goal_id") != mid:
        problem = "Measurement belongs to a different goal."
    elif m is None:
        problem = "Measurement is stale or unavailable at this endpoint."
    elif lateral and m.get("lateral_problem"):
        problem = m["lateral_problem"]
    else:
        problem = _problem(m, step, magnitude=lateral or low is None)
    if problem:
        return dict(row, status="unavailable", reason=problem)
    if "error_scale" in m:
        row.update(error_scale=m["error_scale"], pixel_error_px=m["pixel_error_px"])
    value, error = m.get(field), m.get("lateral_error_m" if lateral else "error_m")
    if not _finite(value) or not _finite(error) or error <= 0:
        return dict(row, status="unavailable", reason="No valid measurement and uncertainty for this field.")
    status = _interval_status(dict(gap_m=value, error_m=error), row)
    return dict(row, status=status, value_m=value, error_m=error, direction=m["direction"], cameras=m["cameras"])


def check_outcome(ledger, item, task, step, checks=None):
    """Lite completion only. Motion, grasp and release permissions are unaffected."""
    previous = item.get("acceptance") or {}
    if checks is None and previous.get("step") == step:
        # An immediate unqualified retry cannot turn a measured miss into success.
        checks = [{k: row[k] for k in _CHECK_KEYS} for row in previous.get("checks", ())
                  if row.get("status") == "outside"] or None
    gaps = None
    if checks is not None:
        records = ledger.records
        current = {m["measurement_id"]: m for m in current_measurements(records, step=step, for_checks=True)}
        gaps = [m for i, m in current.items() if records[i].kwargs.get("goal_id") == item["id"]]
    spacing = check_spacing(ledger, item, task, step, gaps=gaps) or {}
    result = dict(verdict="not_met" if "reason" in spacing else "approved",
                  evidence_source="approach_gap" if spacing.get("distances") else "self_report", **spacing)
    if checks is None:
        return result
    if not isinstance(checks, (list, tuple)) or not checks:
        return dict(result, verdict="insufficient_evidence", reason="Supply a nonempty list of numeric checks.")
    rows = result["checks"] = [_numeric_check(c, current, records, item["id"], step) for c in checks]
    if any("value_m" in row for row in rows):
        result["evidence_source"] = "approach_gap"
    if result["verdict"] == "not_met":
        return result
    for row in rows:
        if row["status"] in ("outside", "borderline"):
            detail = (f"{row['field']} #{row['measurement_id']} = {row['value_m']:.6g} "
                      f"± {row['error_m']:.6g} m")
            if row["status"] == "outside":
                return dict(result, verdict="not_met", reason=f"{detail} is outside the requested limits.")
            result.setdefault("spacing_warning", f"{detail} overlaps a limit.")
    for row in rows:
        if row["status"] == "unavailable":
            return dict(result, verdict="insufficient_evidence", reason=row["reason"],
                        next_check="Use a current observed pair for this goal.")
    return result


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


def _color_mask(cv2, hsv, hue):
    h, s, v = cv2.split(hsv)
    # OpenCV encodes hue on a circle of 180 values. Ignore weak color and shadows.
    delta = abs((h.astype(np.int16) - int(hue) + 90) % 180 - 90)
    return (delta <= 6) & (s >= 55) & (v >= 70)


def _wrist_hue(cv2, frame, view, points):
    """Sample only the interior of the projected load, clear of finger edges."""
    rows, cols, depth = view.project(points)
    radius = int(min(np.ptp(rows), np.ptp(cols)) / 5)
    r, c = round(rows[0]), round(cols[0])
    image = np.asarray(views._rgb(frame))
    if (image.shape[:2] != view.shape or depth.min() < .005 or radius < 4
            or min(r, c, view.shape[0] - r, view.shape[1] - c) < radius):
        return
    patch = cv2.cvtColor(image[r-radius:r+radius, c-radius:c+radius], cv2.COLOR_RGB2HSV)
    hue = np.bincount(patch[..., 0].ravel()).argmax()
    if _color_mask(cv2, patch, hue).mean() >= .8:
        return hue


def _release_color_offset(frames, states, arm, wrist, box):
    """Look for a discrepancy when the hand hid the load in the original head view.

    The wrist supplies appearance. The expected head pixel comes from the load
    estimate, so the residual cannot establish identity, displacement or tilt.
    """
    try:
        import cv2
    except ImportError:
        return
    try:
        center, corners = _corners(wrist, box)
        points = np.vstack([center, corners])
        head = sight.head_view()
        rows, cols, depth = head.project(points)
        expected = np.array([rows[0], cols[0]])
        extent = np.array([np.ptp(rows), np.ptp(cols)])
        if (not np.isfinite(points).all() or depth.min() <= 0 or extent.min() < 8
                or (expected < extent).any() or (expected + extent >= head.shape).any()):
            return

        view = sight.wrist_view(states[0][arm + "_ee_pose"])
        hue = _wrist_hue(cv2, frames[0][f"cam_{arm}_wrist"], view, points)
        if hue is None:
            return
        # Search only nearby, rejecting pre-existing matches and ambiguity.
        span = extent.max()
        lower = np.maximum(0, np.floor(expected - 2.5 * span).astype(int))
        upper = np.minimum(head.shape, np.ceil(expected + 2.5 * span).astype(int))
        roi = np.s_[lower[0]:upper[0], lower[1]:upper[1]]
        masks = []
        for frame in frames:
            image = np.asarray(views._rgb(frame["cam_head"]))
            if image.shape[:2] != head.shape:
                return
            masks.append(_color_mask(cv2, cv2.cvtColor(image[roi], cv2.COLOR_RGB2HSV), hue))
        before, after = masks
        area = extent.prod()
        old = np.rint(expected - lower).astype(int)
        h, w = np.ceil(extent / 2).astype(int)
        footprint = np.s_[old[0]-h:old[0]+h, old[1]-w:old[1]+w]
        if after[footprint].sum() > .10 * area:
            return
        _, labels, stats, centers = cv2.connectedComponentsWithStats(after.astype(np.uint8))
        plausible = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= .20 * area) + 1
        if len(plausible) != 1:
            return
        i = plausible[0]
        x, y, w, h, pixels = stats[i]
        observed = centers[i][::-1] + lower
        residual = np.linalg.norm(observed - expected)
        if (not .35 * area <= pixels <= 1.5 * area or not .8 * span <= residual <= 2 * span
                or x <= 0 or y <= 0 or y + h >= after.shape[0] or x + w >= after.shape[1]
                or before[labels == i].mean() > .2):
            return
        robot = sight.robot_pixels(head, states[1], between=False)
        if robot[roi][labels == i].mean() > .2 or robot[roi][footprint].mean() > .3:
            return
        return dict(camera="cam_head", expected_rc=expected.round(1).tolist(),
                    observed_rc=observed.round(1).tolist(), residual_px=round(float(residual), 1),
                    next="Color match differs from expected placement. Check pose after retreat.")
    except (cv2.error, OSError, KeyError, TypeError, ValueError, IndexError, OverflowError,
            AttributeError):
        return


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
        else:
            if retreat and result["status"] == "uncertain" and "shift_mm" not in result:
                cue = _release_color_offset(frames, states, arm, start.arm(arm), box)
                if cue:
                    record.summary.setdefault("release_change", {})[arm] = dict(
                        entity=oid, from_step=start.step, step=after.step, **cue
                    )
        # A visual change can be normal settling. Preserve the evidence for
        # planning without interrupting the caller's next motion.
        record.summary.setdefault("release_observation", {})[arm] = dict(
            entity=oid, cycle=cycle, from_step=start.step, **result
        )
