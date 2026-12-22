"""Optional, read-only alternative grasps for single-hand transport previews."""

import time
from copy import deepcopy

import numpy as np

from .gripper import joint_gap_mm
from .hosts import robodojo_kinematics as kin
from .hosts.robodojo_scene import box_axes, solids
from .robodojo import MOVE_TOL_DEG, MOVE_TOL_MM

_ANGLES = ("pitch", "yaw", "roll")
_PHASES = ("approach", "close", "carry", "release", "retreat")


def _rotation(cmd, start=None):
    angles = [cmd.get(k) for k in _ANGLES]
    if start is None:
        return kin.orientation(*angles)
    return kin.requested_orientation(start, *angles)[0]


def _solo(segments, arm):
    other = "left" if arm == "right" else "right"
    return all(s[other].get("hold") and "xyz" in s[arm] for s in segments)


def _stroke(ledger, arm, anchor, normal, radius):
    """A recent unloaded out-and-back path is a hypothesis, never a target grant."""
    strokes = []
    for record in reversed(ledger.records[-64:]):
        if record.stateful:
            break
        if record.tool != "preview_routes" or not record.ok or record.kwargs.get("layout"):
            continue
        for path in record.kwargs["candidates"]:
            if (len(path) not in (2, 3) or not _solo(path, arm)
                    or any(p.get("contact") or p[arm].get("gripper") or p[arm].get("grasp")
                           or p[arm]["path"] != "line" for p in path)):
                continue
            first, end, *back = [np.asarray(s[arm]["xyz"]) for s in path]
            delta = end - first
            if (np.linalg.norm(first - anchor) > radius or np.linalg.norm(delta) < 2 * radius
                    or abs(delta @ normal) > kin.IK_POS_TOL_M):
                continue
            if back:
                tail = back[0] - end
                if tail @ delta >= 0 or np.linalg.norm(np.cross(delta, tail)) > (
                        kin.IK_POS_TOL_M * np.linalg.norm(delta)):
                    continue
            strokes.append(delta - normal * (delta @ normal))
    if strokes and all(np.linalg.norm(v - strokes[0]) <= kin.IK_POS_TOL_M for v in strokes):
        return strokes[0]


def _extension(ledger, request, source, boxes, turn):
    """Continue on the same support, bounded by the hinted stroke and static geometry."""
    arm, carry = request["arm"], request["carry"]
    final = carry[-1]
    contact = final.get("contact") or {}
    support = contact.get("obstacle")
    if (len(carry) not in (2, 3) or contact.get("body") != "payload"
            or contact.get("arm") != arm or support not in boxes):
        return
    base = boxes[support]
    if base.get("parts"):
        return
    axes = box_axes(base)
    normal = axes[:, 2]
    land = np.asarray(final[arm]["xyz"])
    withdraw = np.subtract(carry[-2][arm]["xyz"], land)
    if (withdraw @ normal <= 0
            or np.linalg.norm(np.cross(withdraw, normal)) > kin.IK_POS_TOL_M):
        return
    delta = _stroke(ledger, arm, land, normal, min(source["size"]) / 2)
    if delta is None:
        return
    obj = dict(source, axes=turn @ box_axes(source),
               center=land + turn @ np.subtract(source["center"],
                                                request["approach"][-1][arm]["xyz"]))
    distance = np.linalg.norm(delta)
    direction = delta / distance
    reserve = final[arm].get("position_tol_mm", MOVE_TOL_MM) / 1000
    # Do not extend the path past the registered support. A contact instruction
    # alone need not imply a support plane (e.g. a vertical mating surface).
    offset = axes.T @ (obj["center"] - base["center"])
    half = np.abs(axes.T @ obj["axes"]) @ np.asarray(obj["size"]) / 2
    edge = np.asarray(base["size"]) / 2
    if abs(offset[2] - half[2] - edge[2]) > reserve + kin.IK_POS_TOL_M:
        return
    for i, rate in enumerate((axes.T @ direction)[:2]):
        if abs(rate) > 1e-8:
            limit = edge[i] - half[i] - np.sign(rate) * offset[i]
            distance = min(distance, limit / abs(rate))
    # Only cap a provisional continuation. A submitted object goal never moves.
    for name, obstacle in boxes.items():
        if name in (request["object_name"], support):
            continue
        for _, pose, raw in solids(obj):
            for _, fixed, box in solids(obstacle):
                enter, leave = kin.translation_interval(pose, raw, fixed, box, direction)
                if leave.item() >= 0:
                    distance = min(distance, enter.item() - reserve)
    if distance <= min(source["size"]):
        return
    # No contact permission is copied from a shorter stroke or a past preview.
    plan = deepcopy(request)
    extra = deepcopy(final)
    extra.pop("contact")
    extra[arm].update(xyz=(land + distance * direction).tolist(), path="line")
    plan["carry"].append(extra)
    exit_pose = deepcopy(extra)
    exit_pose[arm]["xyz"] = (np.asarray(extra[arm]["xyz"]) + withdraw).tolist()
    plan["retreat"] = [exit_pose]
    return plan


def _sites(req, source, initial):
    """Try existing contacts first. A matched local part can supply a second axis."""
    arm = req["arm"]
    pre, grasp = (p[arm] for p in req["approach"])
    yield initial, np.zeros(3), req["gap_mm"], "submitted"
    marks = grasp.get("grasp")
    if (not marks or "parts" not in source or marks.get("fingertip") or "surface_mm" in marks
            or pre.get("gripper") != -1):
        return
    # A coarse outer guard cannot justify a different contact pair. Look for
    # two observed marks on opposing faces of one and only one local solid.
    xyz = np.asarray(grasp["xyz"])
    error = marks["error_mm"] / 1000
    matches = []
    for _, frame, (_, extent) in solids(source, padded=False):
        half = extent[0]
        axes = frame[:3, :3]
        local = (marks["contacts"] - frame[:3, 3]) @ axes
        jaw = np.argmax(abs(axes.T @ initial[:, 1]))
        if (np.any(abs(local) > half + error)
                or not np.allclose(sorted(local[:, jaw]), [-half[jaw], half[jaw]], atol=error)
                or abs(axes[:, jaw] @ initial[:, 1]) < .98):
            continue
        # Only change faces where the approach direction is also a box axis.
        depth = np.argmax(abs(axes.T @ initial[:, 0]))
        if abs(axes[:, depth] @ initial[:, 0]) < .999:
            continue
        cross = axes[:, 3 - jaw - depth]
        width = 2000 * half[3 - jaw - depth]
        if cross @ initial[:, 2] < 0:
            cross = -cross
        shift = -initial[:, 0] * kin.IK_POS_TOL_M
        local_pick = axes.T @ (xyz + shift - frame[:3, 3])
        if (np.any(abs(local_pick) + error > half)
                or abs((xyz - frame[:3, 3]) @ cross) > kin.IK_POS_TOL_M
                or width + 2 * marks["error_mm"] > joint_gap_mm(pre.get("opening", 1.))):
            continue
        axis = initial[:, 0]
        matches.append((np.column_stack((axis, cross, np.cross(axis, cross))), shift, width))
    if len(matches) == 1:
        yield (*matches[0], "part_faces_hypothesis")


def _pose(cmd, rot):
    cmd.update(zip(_ANGLES, kin.angles(rot), strict=True))
    if not np.allclose(_rotation(cmd), rot, atol=1e-7):
        raise ValueError("Ambiguous near-vertical orientation")


def _variant(request, initial, grip, shift, width, source):
    """Keep R_object and center unchanged at each loaded waypoint."""
    arm = request["arm"]
    plan = deepcopy(request)
    plan["gap_mm"] = width
    pose = initial
    for step in plan["approach"]:
        cmd = step[arm]
        cmd.pop("_approach_grasp", None)
        if source != "submitted":
            cmd.pop("grasp", None)  # Never present guessed marks as observations.
        _pose(cmd, grip)
        cmd["xyz"] = (np.asarray(cmd["xyz"]) + shift).tolist()
    for step in plan["carry"] + plan["retreat"]:
        cmd = step[arm]
        pose = _rotation(cmd, pose)
        change = pose @ initial.T
        _pose(cmd, change @ grip)
        cmd["xyz"] = (np.asarray(cmd["xyz"]) + change @ shift).tolist()
    return plan


def _screen(plan, joints, boxes):
    """Cheap endpoint rejection for speculative samples only, never certify a route."""
    arm = plan["arm"]
    # An unchanged, unreachable intermediate waypoint need not spend a full
    # route trial. Use an upper bound from the robot's actual link lengths.
    reach = sum(np.linalg.norm(x) for x, _, _ in kin._CHAIN) + kin.TCP_OFFSET
    for leg in plan["approach"] + plan["carry"] + plan["retreat"]:
        tcp = np.asarray(leg[arm]["xyz"])
        if np.linalg.norm(tcp - kin.BASES[arm][0]) > reach + kin.IK_POS_TOL_M:
            return False
    end, leave = plan["carry"][-1][arm], plan["retreat"][0][arm]
    seed = joints
    for cmd in (end, leave, plan["approach"][-1][arm]):
        target = np.eye(4)
        target[:3, :3], target[:3, 3] = _rotation(cmd), cmd["xyz"]
        ik = kin.solve(arm, target, seed, iterations=24)
        if not ik.ok or ik.collides:
            return False
        seed = ik.q if cmd is end else joints
        if cmd is end:
            # Open fingers need clearance too, even when the carried part fits.
            frame = kin.fk(arm, ik.q)
            hand = kin._hand_boxes((0., 1.))
            for name, obstacle in boxes.items():
                if name != plan["object_name"]:
                    for _, fixed, solid in solids(obstacle):
                        if kin._box_gaps(frame, hand, fixed, solid).min() < -kin._HAND_MARGIN:
                            return False
    return True


class _Option(dict):
    """Printing the parent result keeps the plan addressable without dumping all legs."""

    def __repr__(self):
        return repr({k: v for k, v in self.items() if k != "plan"})


def _compare(robot, req, boxes, probe, partial):
    name, arm = req["object_name"], req["arm"]
    source = boxes[name]
    first, pickup = (s[arm] for s in req["approach"])
    initial = _rotation(first)
    if not np.allclose(initial, _rotation(pickup, initial), atol=1e-7):
        return
    end = initial
    for s in req["carry"]:
        end = _rotation(s[arm], end)
    turn = end @ initial.T
    if partial:
        req = _extension(robot._ledger, req, source, boxes, turn)
        if not req:
            return
    last = req["carry"][-1][arm]
    goal = np.asarray(last["xyz"]) + turn @ np.subtract(source["center"], pickup["xyz"])
    expected = turn @ box_axes(source)
    robot._ledger.preview_search.wrist_probed = True
    attempts = 0
    start = time.monotonic()
    for basis, shift, span, kind in _sites(req, source, initial):
        # Rotate about the jaw closing line. The other hand, signed contact
        # windows, Cartesian paths and carried-object rotations do not change.
        for angle in (0, -30, -45, -60, -15, 15, 30, 45, 60):
            if angle == 0 and kind == "submitted" and not partial:
                continue
            if attempts >= 2 or time.monotonic() - start >= 2:
                return
            grip = basis @ kin._rot_y(np.deg2rad(angle))
            plan = _variant(req, initial, grip, shift, span, kind)
            if not _screen(plan, probe.joints[arm], boxes):
                continue
            attempts += 1
            report = probe(plan)
            if (not report.get("feasible") or not report.get("predicted_reached")
                    or tuple(s["stage"] for s in report["stages"]) != _PHASES):
                continue
            predicted = report["predicted_box"]
            error = np.linalg.norm(np.subtract(predicted["center"], goal)) * 1000
            if (error > last.get("position_tol_mm", MOVE_TOL_MM)
                    or kin.rotation_error(box_axes(predicted), expected)
                    > last.get("angle_tol_deg", MOVE_TOL_DEG)):
                continue
            public = dict(name=name, arm=arm, held_span_mm=span,
                          **{key: plan[key] for key in ("approach", "carry", "retreat")})
            note = ("Confirm inferred destination first. " if partial else "")
            if kind != "submitted":
                note += "Check the proposed faces and span visually. "
            angles = dict(zip(_ANGLES, np.round(kin.angles(grip), 2).tolist(), strict=True))
            option = _Option(plan=public, geometry_only=True, object=name, arm=arm,
                             goal_source="prior_stroke_hypothesis" if partial else "submitted",
                             grip_source=kind, goal_center_xyz=goal.round(5).tolist(),
                             pick_angles_deg=angles,
                             held_span_mm=round(span, 2), paired_targets=report["paired_targets"],
                             next=note + "Through release and retreat. See wrist_option['plan'].")
            if report.get("grasp_warnings"):
                option["grasp_warnings"] = report["grasp_warnings"]
            return option


def advise_transport(robot, request, result):
    """One comparison per Python cell, outside the actor's search quota and history."""
    from .route_options import transport_probe

    search, memory = robot._ledger.preview_search, robot._ledger.memory
    partial = not request.get("retreat")
    passed = result.get("feasible") and result.get("predicted_reached")
    name, arm = request["object_name"], request["arm"]
    if search and not partial and passed and not request.get("next_approach"):
        note = search.wrist_option
        if note and (note["object"], note["arm"]) == (name, arm):
            search.wrist_option = None
    if (not search or search.explicit_grasp_search or memory._transport_trial == "compare"
            or memory._transport_trial == "first" and not search.single_transport
            or request.get("next_approach") or partial != bool(passed)
            or len(request["approach"]) != 2 or name not in memory.boxes
            or memory.guards or not search.remaining(layout=True)):
        return result
    if partial and (request["carry"][-1].get("contact") or {}).get("body") != "payload":
        return result
    try:
        segments = request["approach"] + request["carry"] + (request.get("retreat") or [])
        if (not _solo(segments, arm)
                or any("recheck_offset" in b for b in memory.boxes.values())):
            return result
        if partial:
            result = dict(result, wrist_scope="Carry only. Include final carry and retreat "
                          "to compare approaches through release.")
        if search.wrist_probed:
            return result
        probe = transport_probe(robot)
        if probe is None:
            return result
        boxes = {name: {**box, **box.get("shape", {})} for name, box in memory.boxes.items()}
        option = _compare(robot, request, boxes, probe, partial)
        if option:
            search.wrist_option = deepcopy({k: v for k, v in option.items() if k != "plan"})
            return dict(result, wrist_option=option)
    except (ArithmeticError, AttributeError, LookupError, RuntimeError, TypeError, ValueError):
        pass
    return result
