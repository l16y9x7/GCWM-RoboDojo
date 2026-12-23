"""Translate a local Pick intention into replayable open-jaw approach previews."""

import math

import numpy as np

from .grasp_geometry import _FINGERTIP_X_MM, _PAD_X_MM, _number
from .grasp_recovery import recall
from .gripper import MAX_GAP_MM, opening_for_gap
from .hosts import robodojo_kinematics as kin
from .preview_search import preview_passed
from .robodojo import _floats

# Source side in the world frame -> direction of travel toward the part.
_DIRECTIONS = {
    "above": (0, 0, -1),
    "bottom": (0, 0, 1),
    "left": (1, 0, 0),
    "right": (-1, 0, 0),
    "front": (0, 1, 0),
    "back": (0, -1, 0),
}
_AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}


class _PickResult(dict):
    def __repr__(self):
        if not self["candidates"]:
            return super().__repr__()
        return repr({**self, "candidates": "Use candidates[i] as [pre,entry] for move_both."})


def normalize_pick(pick):
    """Keep only what the caller chose. The labels never supply contact evidence."""
    if not isinstance(pick, dict):
        raise ValueError("pick must be a preview_pick intent dict")
    fields = ("name", "grasp_part", "approaching_direction", "closing_axis")
    if any(not isinstance(pick.get(k), str) or not pick[k].strip() for k in fields):
        raise ValueError("pick needs " + ", ".join(fields))
    return {k: pick[k].strip() for k in fields}


def _orientations(direction, jaw, state):
    # Keep closure exactly on the requested line. For a side approach the
    # incoming direction can turn to enter normal to a slightly skewed part.
    pointing = np.array(_DIRECTIONS[direction], float)
    pointing -= (pointing @ jaw) * jaw
    norm = np.linalg.norm(pointing)
    if norm < math.cos(math.radians(45)) - 1e-8:
        return []
    pointing /= norm
    current = kin.orientation(state.pitch, state.yaw, state.roll)
    transverse = np.cross(pointing, jaw)
    frames = []
    for tilt in (0, 10, -10):
        a = math.radians(tilt)
        p = pointing * math.cos(a) + transverse * math.sin(a)
        for j in (jaw, -jaw):
            rot = np.column_stack((p, j, np.cross(p, j)))
            frames.append((abs(tilt), -np.trace(current.T @ rot), rot))
    # Try both wrist equivalents before spending the remaining slots on tilt.
    return [r for _, _, r in sorted(frames, key=lambda x: x[:2])]


def _target(memory, name):
    """Resolve aliases without granting contact on another part of the same object."""
    if name in memory.boxes:
        return name
    if memory.catalog is None:
        return None
    parent, _, suffix = name.partition("/")
    oid = memory.lookup(parent)
    matches = [
        key
        for key in memory.boxes
        if oid and key.partition("/")[2] == suffix and memory.lookup(key, part=True) == oid
    ]
    return matches[0] if len(matches) == 1 else None


def _route(arm, intent, center, rotation, gap, target, box):
    point = rotation[:, 0]
    opening = opening_for_gap(gap)
    centres, half = kin._hand_boxes((opening, opening), joint_feedback=True)
    low = min((centres - [kin.TCP_OFFSET, 0, 0]) @ rotation[2] - half @ abs(rotation[2]))
    # Back off along the entry line to clear the table, never slide the
    # requested feature sideways or claim contact beyond the physical tip.
    deficit = kin.TABLE_Z + 0.002 - low - center[2]
    if deficit > 0 and point[2] >= -1e-6:
        return None
    backoff = deficit / -point[2] if deficit > 0 else 0.0
    if backoff * 1000 > _FINGERTIP_X_MM:
        return None
    entry = center - point * backoff
    pitch, yaw, roll = map(float, kin.angles(rotation))
    pose = dict(pitch=pitch, yaw=yaw, roll=roll, position_tol_mm=4.0)
    approach = 0.065
    if box:
        depth = (center - box["center"]) @ point + np.dot(box["size"], abs(point)) / 2
        approach = max(approach, depth + 0.035)
    other = "left" if arm == "right" else "right"
    pre = {
        other: dict(hold=True),
        arm: dict(pose, xyz=(entry - point * approach).tolist(), gripper=-1, entry_gap_mm=gap),
    }
    final = {
        other: dict(hold=True),
        arm: dict(pose, xyz=entry.tolist(), path="line", pick=intent.copy()),
    }
    if box:
        # Only the explicitly named pickup target on final approach.
        final["contact"] = dict(arm=arm, body="gripper", obstacle=target, start=0.0)
    return [pre, final], float(backoff * 1000)


def _section(memory, oid, part, step):
    """Reuse only the selected pair at the current step, at its common visible midpoint."""
    fact = memory._facts.get(f"feature/{oid}/{part}")
    if not fact or fact["status"] != "selected" or fact["step"] != step:
        return
    evidence = fact["evidence"]
    if (
        evidence.get("status") != "measured"
        or evidence.get("metric") != "edge_spacing"
        or "section_xyz" not in evidence
    ):
        return
    pair = np.array(evidence["section_xyz"])
    dx, dy, dz = pair[1] - pair[0]
    # The 'across' convention describes horizontal closure only.
    if abs(dz) * 1000 > evidence["error_mm"] or math.hypot(dx, dy) < 1e-6:
        return
    memory._reads.add((memory.version, fact["relation_id"]))
    return (
        pair.mean(axis=0),
        evidence["distance_mm"],
        math.degrees(math.atan2(dy, dx)) - 90,
        evidence["error_mm"],
    )


def preview_pick(robot, name, arm, part, direction, closing, center, width, axis, error):
    intent = normalize_pick(
        dict(name=name, grasp_part=part, approaching_direction=direction, closing_axis=closing)
    )
    name = intent["name"]
    direction = intent["approaching_direction"].lower()
    closing = intent["closing_axis"].lower()
    across = closing.split()[0] == "across"
    memory = robot._ledger.memory
    result = _PickResult(intent=intent, arm=arm, candidates=[])
    if prior := memory.pick_history(name):
        result["history"] = prior
    if recovery := recall(memory, memory.lookup(name, part=True)):
        result["previous_attempt"] = recovery
    if direction not in _DIRECTIONS or (not across and closing not in _AXES):
        result["reason"] = "Enter from above/left/right/front/back/bottom. Close across, x, y or z."
        return result

    # A full mask describes the body only. A handle, lip or other local site
    # cannot inherit the centroid or thickness of the whole object.
    oid = memory.lookup(name, part=True)
    fact = memory._facts.get("position/" + oid, {}) if oid else {}
    if (
        oid
        and "/" not in name
        and across
        and center is None
        and width is None
        and axis is None
        and (section := _section(memory, oid, intent["grasp_part"], robot._latest_state().step))
    ):
        center, width, axis, measured_error = section
        error = measured_error if error is None else max(measured_error, _number(error, "error_mm"))
        result["source"] = "selected edges at common midpoint. Check pad depth."
    elif (
        "/" not in name
        and intent["grasp_part"].lower() in ("body", "whole", "center")
        and fact.get("status") == "measured"
    ):
        if center is None:
            center = fact.get("center")
        if axis is None:
            axis = fact.get("heading_mod_180")
        if width is None and fact.get("extent"):
            if closing == "z":
                width = fact["extent"][2] * 1000
            elif across and axis is not None and fact.get("heading_mod_180") is not None:
                if (
                    abs(math.remainder(_number(axis, "axis_deg") - fact["heading_mod_180"], 180))
                    < 1e-6
                ):
                    width = fact["extent"][1] * 1000
        if error is None:
            error = fact.get("error_mm")
    missing = [
        key
        for key, value in (
            ("center_xyz", center),
            ("width_mm", width),
            ("axis_deg", axis if across else 0),
        )
        if value is None
    ]
    if missing:
        result.update(missing=missing, reason="Measure the chosen part. Width is along closure.")
        return result
    center = np.array(_floats(center, 3, "center_xyz"))
    width = _number(width, "width_mm")
    error = 0.0 if error is None else _number(error, "error_mm")
    if width <= 0 or error < 0:
        raise ValueError("Use positive width_mm and nonnegative error_mm.")
    if width + 2 * error >= MAX_GAP_MM:
        result["reason"] = "No opening margin within jaw stroke for this span and error."
        return result
    # Nominal entry reserve of 4 mm per side in addition to reported uncertainty.
    gap = min(MAX_GAP_MM, width + 2 * error + 8.0)
    if across:
        a = math.radians(_number(axis, "axis_deg"))
        jaw = np.array([-math.sin(a), math.cos(a), 0.0])
    else:
        jaw = np.array(_AXES[closing], float)
    rotations = _orientations(direction, jaw, robot._latest_state().arm(arm))
    if not rotations:
        result["reason"] = "Closing line conflicts with approach. Change side or axis."
        return result
    budget = robot._ledger.preview_search
    limit = min(4, budget.remaining()) if budget else 4
    if limit < 1:
        result["reason"] = "No preview budget left in this cell."
        return result
    target = _target(memory, name)
    options = [
        plan
        for r in rotations
        if (plan := _route(arm, intent, center, r, gap, target, memory.boxes.get(target)))
    ]
    if not options:
        result["reason"] = "Table clearance puts the part beyond the fingertips."
        return result
    options = options[:limit]
    report = robot.preview_routes([route for route, _ in options])
    passed = [
        (row, route, shift)
        for row, (route, shift) in zip(report["routes"], options, strict=True)
        if preview_passed(row)
    ]
    if not passed:
        result["reason"] = list(
            dict.fromkeys(row.get("reason") or "Outside pose tolerance" for row in report["routes"])
        )
        return result
    result["entry_gap_mm"] = round(gap, 2)
    result["previews"] = []
    for row, route, shift in passed:
        pose = route[-1][arm]
        summary = dict(
            angles_deg=[round(pose[k], 1) for k in ("pitch", "yaw", "roll")],
            steps=row.get("paired_targets"),
        )
        if shift:
            summary["backoff_mm"] = round(shift, 2)
            if shift > _PAD_X_MM[1]:
                summary["tip_only"] = True
        result["candidates"].append(route)
        result["previews"].append(summary)
    return result
