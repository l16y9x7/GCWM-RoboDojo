"""Optional placement alternatives. The unmodified transport preflight is authoritative."""

from copy import deepcopy
from itertools import product

import numpy as np

from .gripper import held_width_mm, opening_for_gap
from .hosts import robodojo_kinematics as kin
from .hosts.layout_geometry import attach_pickup


def receiver_plan(robot, name, giver, follow):
    """Pass ordinary approach routes through unchanged. Opt in with a second transport."""
    if follow is None:
        return
    if not isinstance(follow, dict) or "approach" not in follow:
        return robot._parse_route(follow)[0]
    receiver = "right" if giver == "left" else "left"
    args = dict(follow)
    if args.pop("name", name) != name or args.pop("arm", receiver) != receiver:
        raise ValueError("Use the same object and the other arm for a second transport")
    mode = args.pop("mode", "stage")
    if mode not in ("stage", "transfer"):
        raise ValueError("Use mode='transfer' for a direct exchange or 'stage' for a set-down")
    gap = held_width_mm(held_span_mm=args.pop("held_span_mm", None),
                        gap_mm=args.pop("gap_mm", None))
    if args.pop("next_approach", None) is not None or set(args) != {"approach", "carry", "retreat"}:
        raise ValueError("Second transport needs approach, carry and retreat for the receiving arm")
    routes = {key: robot._parse_route(value) for key, value in args.items()}
    if mode == "transfer":
        # Transfer defaults to a straight final approach, unlike move_both.
        parsed, original = routes["approach"]
        if "path" not in original[-1][receiver]:
            parsed[-1][receiver]["path"] = "line"
    return dict(mode=mode, gap_mm=gap, **{key: pair[0] for key, pair in routes.items()})


def suggest_exchange(robot, request, result, search):
    """Once per object, at an unlinked move into the shared region. No extra IK calls."""
    if request["next_approach"] is not None or request["retreat"] is None:
        return
    giver, name = request["arm"], request["object_name"]
    receiver = "right" if giver == "left" else "left"
    if name in robot._exchange_notices or receiver in robot._loaded_arms():
        return
    box = result.get("predicted_box")
    if not box or not result.get("predicted_reached"):
        return
    base, peer = (np.asarray(kin.BASES[a][0]) for a in (giver, receiver))
    vector = peer - base
    entry = request["approach"][-1][giver]["xyz"]
    far_edge = (np.subtract(box["center"], (base + peer) / 2) @ vector
                + np.asarray(box["size"]) @ abs(vector) / 2)
    if far_edge < 0 or np.subtract(box["center"], entry) @ vector <= 0:
        return
    if search and search.handoff_hint:
        return
    hint = (
        f"Changing hands? Compare direct robo.transfer for {name} ({giver} to {receiver}) "
        "first if grips are separate and secure. "
        "Preview both legs with next_approach=dict(mode='transfer', held_span_mm=..., "
        "approach=..., carry=..., retreat=...) for receiver. End giver carry in air. "
        f"Approach {giver}_payload, withdraw from {receiver}_payload. "
        "Otherwise use mode='stage' after set-down and retreat. Check full pad sweep."
    )
    result["handoff_hint"] = hint
    if search:
        # The caller may discard the candidate or print a prefix only.
        # Suppress repeats within this cell, not across requests until delivery.
        search.handoff_object = name
        search.handoff_hint = hint


def _single_arm_carry(route, arm):
    other = "right" if arm == "left" else "left"
    return all(s.get(other, {}).get("hold") and not s.get("handoff") and
               "xyz" in s[arm] and not s[arm].get("gripper") for s in route)


def placement_target(request, source):
    """A prior vertical set-down supplies an intended object base, never a valid path."""
    arm, carry = request["arm"], request["carry"]
    if (not source or not request.get("retreat") or request.get("next_approach")
            or len(carry) < 2 or not _single_arm_carry(carry + request["retreat"], arm)
            or any(s.get("contact") for s in carry[-2:] + request["retreat"])):
        return
    pickup = request["approach"][-1][arm]
    if "xyz" not in pickup or not all(k in pickup for k in ("pitch", "yaw", "roll")):
        return
    start = current = kin.orientation(pickup["pitch"], pickup["yaw"], pickup["roll"])
    for segment in carry:
        pose = segment[arm]
        current, _ = kin.requested_orientation(current, *(pose.get(k) for k in ("pitch", "yaw", "roll")))
    if not np.allclose(current, start, atol=1e-6):
        return
    hover, release = (s[arm] for s in carry[-2:])
    descent = np.subtract(hover["xyz"], release["xyz"])
    if descent[2] <= 0 or np.linalg.norm(descent[:2]) > kin.IK_POS_TOL_M:
        return
    base = np.add(source["center"], np.subtract(release["xyz"], pickup["xyz"]))
    base[2] -= source["size"][2] / 2
    return dict(base=base.tolist(), descent=float(descent[2]), size=list(source["size"]))


def _support(plan, hit, boxes, error_mm):
    """Suggest only a separating, vertical first lift from a single underlying surface."""
    arm = plan["arm"]
    first = plan["carry"][0]
    pose = plan["approach"][-1][arm]
    if (first.get("contact") or first[arm].get("path") != "line" or hit.get("arm") != arm
            or hit.get("body") != "payload" or hit.get("path_progress") != 0):
        return
    delta = np.subtract(first[arm]["xyz"], pose["xyz"])
    if np.linalg.norm(delta[:2]) > 1e-6 or delta[2] <= 0:
        return
    start = kin.orientation(*(pose[k] for k in ("pitch", "yaw", "roll")))
    end, _ = kin.requested_orientation(start, *(first[arm].get(k) for k in ("pitch", "yaw", "roll")))
    if not np.allclose(end, start, atol=1e-6):
        return
    obstacle = hit.get("obstacle")
    source = boxes[plan["name"]]
    center, half = np.array(source["center"]), np.array(source["size"]) / 2
    padding = source.get("margin", 0.)
    top = kin.TABLE_Z
    if obstacle != "table":
        lower = boxes.get(obstacle)
        if not lower or "recheck_offset" in lower:
            return
        pos, extent = np.array(lower["center"]), np.array(lower["size"]) / 2
        if (abs(center[:2] - pos[:2]) + half[:2] > extent[:2]).any():
            return
        top = pos[2] + extent[2]
        padding += lower.get("margin", 0.)
    depth = top - (center[2] - half[2])
    if (depth < -padding - kin.IK_POS_TOL_M or depth > padding + kin.IK_POS_TOL_M + error_mm / 1000
            or depth >= half[2] or delta[2] <= depth + padding):
        return
    return dict(obstacle=obstacle, overlap_mm=round(float(depth * 1000), 2))


def _centers(target, half, guards):
    """Sample within surrounding bounds only. A free point is not permission to relocate."""
    yield target
    low, high = np.full(2, -np.inf), np.full(2, np.inf)
    for box in guards.values():
        c, h = np.asarray(box["center"]), np.asarray(box["size"]) / 2 + box.get("margin", 0.)
        if abs(c[2] - target[2]) >= h[2] + half[2]:
            continue
        for axis in range(2):
            j = 1 - axis
            if abs(c[j] - target[j]) > h[j]:
                continue
            if c[axis] - h[axis] >= target[axis]:
                high[axis] = min(high[axis], c[axis] - h[axis])
            elif c[axis] + h[axis] <= target[axis]:
                low[axis] = max(low[axis], c[axis] + h[axis])
    if not np.all(np.isfinite([low, high])):
        return
    # The circular section may turn, but the full collision box must still fit.
    room = (high - low) / 2 - half[:2] - kin.IK_POS_TOL_M
    if np.min(room) <= 0:
        return
    middle = (low + high) / 2
    points = [middle + room * f for f in product((0., -1/3, 1/3), repeat=2)]
    for xy in sorted(points, key=lambda p: np.linalg.norm(p - target[:2])):
        if kin.IK_POS_TOL_M < np.linalg.norm(xy - target[:2]) <= 4 * max(half[:2]):
            yield np.r_[xy, target[2]]


def _screen(state, scene, arm, span, goal, rotation, height):
    """Cheap endpoint filter before spending one full path preview. Never certifies a route."""
    q = {side: state.arm(side).joints for side in kin.ARMS}
    target = np.eye(4)
    target[:3, :3], target[:3, 3] = rotation, goal
    end = kin.solve(arm, target, q[arm], iterations=32)
    if not end.ok or end.collides:
        return False
    q[arm] = end.q
    spans = {side: (state.arm(side).gripper,) * 2 for side in kin.ARMS}
    spans[arm] = (opening_for_gap(span), 1.)
    if kin.pair_path_issue(q, q, spans, scene=scene):
        return False
    target[2, 3] += height
    above = kin.solve(arm, target, end.q, iterations=32)
    return above.ok and not above.collides


def alternatives(robot, plan, check, profile):
    """Preserve grasp, exit, vertical set-down height, speed and precision settings."""
    memory = robot._ledger.memory
    name, arm = plan["name"], plan["arm"]
    carry = plan["carry"]
    reference = memory.boxes.get(name)
    if (not reference or "recheck_offset" in reference or plan.get("next_approach")
            or not _single_arm_carry(carry, arm) or check.get("failed_stage") not in ("carry", "release", "retreat")):
        return
    staged = plan["retreat"] is None
    if staged:
        intent = memory.transport_target(name, arm)
        prefix = carry
    else:
        intent = placement_target(plan, reference)
        prefix = carry[:-2]
    if (not intent or not 1 <= len(prefix) <= 2
            or not np.allclose(reference["size"], intent["size"], rtol=.05, atol=kin.IK_POS_TOL_M)):
        return
    pickup = plan["approach"][-1][arm]
    if any(k not in pickup for k in ("pitch", "yaw", "roll")):
        return
    start = kin.orientation(pickup["pitch"], pickup["yaw"], pickup["roll"])
    needs_support = check.get("failed_stage") == "carry" and check.get("failed_segment") == 0
    support = None
    if needs_support:
        support = _support(plan, check.get("collision") or {}, memory.boxes, profile["error_mm"])
        if not support:
            return
    trial = dict(obstacles=memory.boxes.copy(), payloads={})
    attach_pickup(trial, dict(arm=arm, name=name, xyz=pickup["xyz"]), start)
    state = robot._latest_state()
    half = np.array(reference["size"]) / 2
    fixed = np.add(intent["base"], [0., 0., half[2]])
    offset = np.subtract(reference["center"], pickup["xyz"])
    allow_turn = "radius_mm" in profile and abs(start[2, 2]) > .9999
    angles = (0., 10., -10., 20., -20.) if allow_turn else (0.,)
    for center in _centers(fixed, half + reference.get("margin", 0.), trial["obstacles"]):
        for angle in angles:
            yaw = pickup["yaw"] + angle
            rot = kin.orientation(pickup["pitch"], yaw, pickup["roll"])
            xyz = center - rot @ start.T @ offset
            if not _screen(state, trial, arm, plan["held_span_mm"], xyz, rot, intent["descent"]):
                continue
            option = deepcopy(plan)
            if staged:
                # The old request contributes only an object goal and hover height.
                # Never copy a stale path or any contact permission from history.
                if prefix[-1].get("contact"):
                    return
                option["carry"].extend(deepcopy(prefix[-1]) for _ in range(2))
                option["retreat"] = [deepcopy(prefix[-1])]
            if support:
                option["carry"][0]["contact"] = dict(
                    arm=arm, body="payload", obstacle=support["obstacle"], start=0.)
            above = xyz + [0., 0., intent["descent"]]
            for segment, point in zip(option["carry"][-2:], (above, xyz), strict=True):
                segment[arm].update(xyz=point.tolist(), pitch=pickup["pitch"], yaw=yaw, roll=pickup["roll"])
            retreat = option["retreat"][0][arm]
            retreat.update(xyz=above.tolist(), pitch=pickup["pitch"], yaw=yaw, roll=pickup["roll"], path="line")
            conditions = dict(target_source="earlier_preflight" if staged else "submitted",
                              proposed_center_m=center.tolist(), delta_xy_mm=((center-fixed)[:2]*1000).round(2).tolist(),
                              yaw_change_deg=angle)
            if support:
                conditions["first_lift_contact"] = support
            yield option, conditions
