"""Optional placement alternatives. The unmodified transport preflight is authoritative."""

import time
from copy import deepcopy
from itertools import product

import numpy as np

from .gripper import held_width_mm, opening_for_gap
from .hosts import robodojo_kinematics as kin
from .hosts.layout_geometry import attach_pickup
from .hosts.robodojo_scene import box_axes, solids, world_size
from .preview_diagnosis import checked, common_failure


def hold_advice(sides):
    """Offer an independent alternative before the actor builds its next batch."""
    arms = set(sides)
    if len(arms) == 1 and arms <= {"left", "right"}:
        side = arms.pop()
        peer = "right" if side == "left" else "left"
        return (
            f"If {peer} can work independently, preview {side}=dict(hold=True) "
            f"with that {peer} move first. Don't move a shared load this way."
        )
    return ""


def stationary_draft(pair, holds, summary, frame):
    """Keep only a proposed independent peer motion at the actual warning endpoint."""
    if (not pair or pair.get("contact") or pair.get("handoff") or summary.get("step") != frame
            or summary.get("blocked") or summary.get("truncated")):
        return
    arms = ("left", "right")
    if any("xyz" not in pair[a] or pair[a].get("gripper") or pair[a].get("grasp") for a in arms):
        return
    suspect = set(summary.get("grasp_changes") or ())
    suspect.update(a for a, lag in (summary.get("lift_observation") or {}).items()
                   if lag.get("lift_step") == frame)
    if len(suspect) != 1 or not suspect.issubset(arms):
        return
    side = suspect.pop()
    other = "left" if side == "right" else "right"
    hold, peer = holds.get(side), holds.get(other)
    evidence = (summary.get("arms") or {}).get(side, {})
    if (not hold or hold.get("status") not in ("assumed", "needs_review")
            or not hold.get("closure_stop") or (evidence.get("gap_mm") or 0) <= 0
            or evidence.get("holding") is False or summary.get("grasp_alerts")):
        return
    # Unlabelled or shared loads could require a coordinated two-arm motion.
    if peer and (hold.get("identity_uncertain") or not peer.get("closure_stop")
                 or peer.get("status") != "assumed" or peer.get("lift_observation")
                 or peer.get("identity_uncertain") or not peer.get("entity")
                 or not hold.get("entity") or peer["entity"] == hold["entity"]):
        return
    return {side: {"hold": True}, other: deepcopy(pair[other])}


def stationary_option(robot, search):
    """One optional preview after the actor finished, never in the dispatch loop."""
    pair = search.feasible_route[0] if search.feasible_route else search.pair_draft
    if (not pair or search.feasible_skill or search.remaining() <= 0
            or getattr(robot, "_stop_reason", None) is not None
            or robot._ledger.cell_endpoint is not None or robot._ledger.motion_pause):
        return
    memory = robot._ledger.memory
    if (not memory._holds or robot._handoff_active(memory.step)
            or robot._loaded_arms().difference(memory._holds)):
        return
    last = next((r for r in reversed(robot._ledger.records) if r.stateful), None)
    if not last or not last.ok:
        return
    draft = stationary_draft(pair, memory._holds, last.summary, memory.step)
    if not draft:
        return
    # The actor's chosen command, observed contacts and preview history are
    # preserved. A failed extra check contributes no fallback motion.
    search.before(1)
    start = time.monotonic()
    try:
        row = robot._checked_preview("preview_both", deepcopy(draft))
    except (RuntimeError, TypeError, ValueError, KeyError, OSError, np.linalg.LinAlgError):
        return
    finally:
        search.seconds += time.monotonic() - start
    if (row.get("feasible") is True and row.get("predicted_reached") is True
            and not row.get("interrupted") and row.get("code") != "tool_cancelled"
            and not row.get("blocked") and not row.get("truncated")
            and row.get("action_allowed") is not False):
        return dict(frame_step=memory.step, geometry_only=True, next_move=draft,
                    paired_targets=row.get("paired_targets"),
                    next="Only for independent work. Check both loads first. No motion sent.")


def _coverage(request):
    follow = request.get("next_approach")
    if isinstance(follow, dict) and "segments" not in follow:
        return "direct_transfer" if follow.get("mode") == "transfer" else "staged_transfer"
    if follow:
        return "through_next_approach"
    return "through_retreat" if request.get("retreat") else "through_carry"


_RELAYS = {"direct_transfer", "staged_transfer"}


def placement_rank(error_mm, targets):
    """Within the normal IK precision prefer a shorter route. Never reject a candidate."""
    if error_mm is None:
        return (float("inf"), targets, float("inf"))
    return (max(error_mm, kin.IK_POS_TOL_M * 1000), targets, error_mm)


def _goal(request, source, state):
    """Immutable nominal object pose, not the predicted result and not a measured position."""
    arm, follow = request["arm"], request.get("next_approach")
    if not request.get("carry"):
        return None, None
    legs = [(request, arm)]
    if isinstance(follow, dict):
        legs.append((follow, "right" if arm == "left" else "left"))
    final, side = legs[-1]
    last = final["carry"][-1]
    end = last[side]
    contact = last["contact"] if isinstance(last.get("contact"), dict) else {}
    target = (end.get("position_tol_mm"), end.get("angle_tol_deg"),
              contact.get("body"), contact.get("obstacle"))
    if isinstance(follow, list):
        # Reaching a different follow-up pickup is a different objective.
        target += (tuple((a, tuple(p.get("xyz", ())), p.get("pitch"), p.get("yaw"),
                          p.get("roll")) for a, p in follow[-1].items() if a in kin.ARMS),)
    angles = ("pitch", "yaw", "roll")
    center = np.asarray(source["center"]) if source and "recheck_offset" not in source else None
    turn = np.eye(3)
    fallback = []
    for plan, side in legs:
        pickup = plan["approach"][-1][side]
        terminal = plan["carry"][-1][side]
        # A hand with an unspecified initial angle must not inherit a guessed
        # wrist pose. Compare like-for-like requests without claiming an offset.
        poses = [s[side] for s in (*plan["approach"], *plan["carry"])]
        fallback.append((tuple(pickup.get("xyz", ())), tuple(terminal.get("xyz", ())),
                         tuple(tuple(p.get(k) for k in angles) for p in poses)))
        if (center is None or "xyz" not in pickup or "xyz" not in terminal
                or state is None and any(pickup.get(k) is None for k in angles)):
            center = None
            continue
        wrist = np.eye(3) if state is None else kin.orientation(
            *(getattr(state.arm(side), k) for k in angles))
        for i, p in enumerate(poses):
            wrist = kin.requested_orientation(wrist, *(p.get(k) for k in angles))[0]
            if i + 1 == len(plan["approach"]):
                initial = wrist
        rotation = wrist @ initial.T
        center = np.asarray(terminal["xyz"]) + rotation @ (center - pickup["xyz"])
        turn = rotation @ turn
    if center is None:
        return (tuple(fallback), target), None
    xyz = tuple(map(float, center.round(8)))
    return (xyz, tuple(turn.round(8).flat), target), xyz


def _passed(report, relay):
    return (report.get("feasible") is True and report.get("predicted_reached") is True
            and (not relay or (report.get("receiver_transport_checked") is True
                               and report.get("next_approach_checked") is not False)))


def _remember_check(robot, search, request, result):
    """Separate a passed pickup prefix from a route through release and withdrawal."""
    name, arm = request["object_name"], request["arm"]
    memory = robot._ledger.memory
    scope = _coverage(request)
    goal, center = _goal(request, memory.boxes.get(name), robot._last_state)
    focus = robot._ledger._current_preview_scope()
    identity = (focus, name, arm, goal, scope)
    check = dict(object_name=name, arm=arm, scope=scope, identity=identity)
    report = {k: result[k] for k in ("feasible", "predicted_reached", "paired_targets",
                                      "failed_stage", "failed_segment", "next_approach_checked",
                                      "receiver_transport_checked") if k in result}
    if result.get("grasp_constraints") or result.get("grasp_warnings"):
        report["grasp_advice"] = True
    if center is not None and scope != "through_carry":
        check["goal_center_xyz"] = center
        if predicted := result.get("predicted_box"):
            report["center_error_mm"] = round(float(np.linalg.norm(center - np.asarray(predicted["center"])) * 1000), 3)
    if hit := result.get("collision"):
        report["obstacle"] = hit.get("obstacle")
        if hit.get("path_progress") == 0:
            report["collision"] = {k: hit.get(k) for k in ("arm", "body", "obstacle", "path_progress")}
    search.transport_checks.append((search.checked, check, report))
    if search.grasp_attempts:
        # Use the identity of the actual failed plan, even if the actor
        # subsequently passed a different object, target, or short lift.
        attempt = search.transport_failure[0] if search.transport_failure else search.grasp_attempts[-1]
        target = attempt["object_name"]
        intent, _ = _goal(attempt, memory.boxes.get(target), robot._last_state)
        required = (identity[0], target, attempt["arm"], intent, _coverage(attempt))
        search.transport_passed = any(
            p.get("identity") == required and _passed(r, p["scope"] in _RELAYS) and not r.get("grasp_advice")
            for _, p, r in search.transport_checks
        )
    if request.get("carry") and search.scope == focus:
        memory.note_delivery(request, identity, scope, report, _passed(report, scope in _RELAYS))


def transport_comparison(rows, *, handoff=False):
    """Compare only actual checks at this endpoint. Never rank a prefix against a relay."""
    groups = {}
    for index, request, report in rows:
        scope = request.get("scope") or _coverage(request)
        obj, arm = request["object_name"], request["arm"]
        key = obj, arm, request.get("identity"), scope
        relay = scope in _RELAYS
        row = groups.setdefault(key, dict(object=obj, giver=arm, scope=scope, checked=0, passed=0))
        row["checked"] += 1
        if request.get("goal_center_xyz"):
            row["goal_center_xyz"] = tuple(round(v, 5) for v in request["goal_center_xyz"])
        if relay:
            # The host sets next_approach_checked before trying the receiver.
            # A failure of the giver's pickup says nothing about the receiver.
            if report.get("next_approach_checked") is False:
                row.setdefault("receiver_transport", "untested")
            elif not row["passed"]:
                row["receiver_transport"] = "incomplete"
        if _passed(report, relay):
            row["passed"] += 1
            if relay:
                row["receiver_transport"] = "passed"
            row.setdefault("preview_no", index)
            count = report.get("paired_targets")
            err = report.get("center_error_mm")
            if type(count) is int and placement_rank(err, count) < placement_rank(
                    row.get("center_error_mm"), row.get("paired_targets", float("inf"))):
                row.update(preview_no=index, paired_targets=count)
                if err is not None:
                    row["center_error_mm"] = err
        elif stage := report.get("failed_stage"):
            row.update(last_failure=stage, last_failure_preview_no=index)
            for field in ("failed_segment", "obstacle"):
                row.pop(field, None)
                if report.get(field) is not None:
                    row[field] = report[field]
    if not groups:
        return
    scopes = {key[-1] for key in groups}
    has_relay = bool(scopes & _RELAYS)
    failed_delivery = any(not g["passed"] and g["scope"] != "through_carry"
                          and g.get("last_failure") in ("carry", "release", "retreat")
                          for g in groups.values())
    compared = any(g["passed"] > 1 and g.get("goal_center_xyz") for g in groups.values())
    if not handoff and len(scopes) == 1 and not has_relay and not failed_delivery and not compared:
        return
    # Do not hide a passing relay behind four failed groups. Keep the original
    # cell-wide preview numbers even when other tools used slots between calls.
    variants = sorted(groups.values(), key=lambda g: (g["scope"] not in _RELAYS, not g["passed"]))
    if failed_delivery and not has_relay and not any(g["passed"] for g in variants):
        # After a failed sweep the next decision needs the destination and
        # blocker, not a catalogue of every rejected waypoint.
        # This comparison replaces the cell's generic preview advice. Don't
        # send the planner to the destination if the initial lift is blocked.
        advice = common_failure([checked("transport", report) for _, _, report in rows])
        result = dict(geometry_only=True, variants=variants[-2:],
                      next=advice or "A pickup alone cannot verify delivery. Compare final reach and exit before lifting.")
        if len(variants) > 2:
            result["more_groups"] = len(variants) - 2
        return result
    result = dict(geometry_only=True, variants=variants[:4])
    if len(variants) > 4:
        result["more_groups"] = len(variants) - 4
    if any("preview_no" in g or "last_failure_preview_no" in g for g in result["variants"]):
        result["cost"] = "preview_no counts all preview candidates in this cell from 1."
        if any("paired_targets" in g for g in result["variants"]):
            result["cost"] += " Prefer predicted center accuracy, then fewer targets within IK precision."
    if failed_delivery and not has_relay:
        result["next"] = ("A pickup or lift alone cannot verify this delivery. Compare final reach, "
                          "release and retreat before pickup. Try a different grasp, layout or hand.")
    elif compared and not handoff and not has_relay:
        result["next"] = "Compare matching placement goals only. Object centers are geometric predictions."
    elif not has_relay:
        result["next"] = (
            "Receiver transport untested. Keep a direct route if it reaches the goal. "
            "For a relay compare both legs before occupying the receiver."
        )
    else:
        for group in result["variants"]:
            if group["scope"] not in _RELAYS:
                group["receiver_transport"] = "untested"
        if any(g["receiver_transport"] == "passed" for g in result["variants"]):
            result["next"] = (
                "Only receiver_transport='passed' covers a full relay for that object, giver and scope. "
                "Grip, support and placement remain unverified."
            )
        else:
            result["next"] = "No complete relay verified. Check the failed stage or missing receiver leg."
    return result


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
    giver, name = request["arm"], request["object_name"]
    if search:
        # Keep immutable scalar values only. Returned dicts are writable by the actor.
        _remember_check(robot, search, request, result)
        # A comparison supersedes the first leg's "receiver route untested"
        # notice, even if the linked route failed. Keep the first leg intact.
        if any(p["object_name"] == name and p["arm"] == giver and p["scope"] in _RELAYS
               for _, p, _ in search.transport_checks):
            search.clear_handoff_hint(name, giver)
            return
    if request["next_approach"] is not None or request["retreat"] is None:
        return
    receiver = "right" if giver == "left" else "left"
    if name in robot._exchange_notices or receiver in robot._loaded_arms():
        return
    box = result.get("predicted_box")
    if not box or not result.get("predicted_reached"):
        # A failed cross-workspace delivery is precisely when a comparison
        # helps. This is only a hint; the failed pose is never a placement.
        route = request["carry"]
        if (result.get("failed_stage") != "carry" or len(route) < 2
                or not all(step[receiver].get("hold") for step in route)
                or "xyz" not in route[-1][giver]):
            return
        box = dict(center=route[-1][giver]["xyz"], size=(0., 0., 0.))
    base, peer = (np.asarray(kin.BASES[a][0]) for a in (giver, receiver))
    vector = peer - base
    entry = request["approach"][-1][giver]["xyz"]
    far_edge = (np.subtract(box["center"], (base + peer) / 2) @ vector
                + np.asarray(box["size"]) @ abs(box_axes(box).T @ vector) / 2)
    if far_edge < 0 or np.subtract(box["center"], entry) @ vector <= 0:
        return
    if search and search.handoff_hint:
        return
    hint = exchange_hint(name, giver, receiver)
    result["handoff_hint"] = hint
    if search:
        # The caller may discard the candidate or print a prefix only.
        # Suppress repeats within this cell, not across requests until delivery.
        search.handoff_object = name
        search.handoff_giver = giver
        search.handoff_hint = hint


def exchange_hint(name, giver, receiver):
    from .transport_solver import INVITE

    return (
        f"Optional, receiver route untested for {name} ({giver} to {receiver}). "
        f"{INVITE} For transfer use robo.transfer and verify support. Check full pad sweep."
    )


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
    size = world_size(source)
    base[2] -= size[2] / 2
    return dict(base=base.tolist(), descent=float(descent[2]), size=size.tolist())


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
    center, half = np.array(source["center"]), world_size(source) / 2
    padding = source.get("margin", 0.)
    top = kin.TABLE_Z
    if obstacle != "table":
        lower = boxes.get(obstacle)
        if not lower or "recheck_offset" in lower or lower.get("parts"):
            return
        # A rotated support's AABB contains empty corners. Test in its own
        # axes. A multipart guard alone does not certify a supporting face.
        pos, extent = np.array(lower["center"]), np.array(lower["size"]) / 2
        axes = box_axes(lower)
        local = axes.T @ (center - pos)
        reach = np.abs(axes.T @ box_axes(source)) @ source["size"] / 2
        if axes[2, 2] < .99999 or (abs(local[:2]) + reach[:2] > extent[:2]).any():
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
    for _, pose, (_, extents) in (part for box in guards.values() for part in solids(box)):
        c, h = pose[:3, 3], np.abs(pose[:3, :3]) @ extents[0]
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
    # Include the nearest admissible point before trying coarse interior offsets.
    nearest = np.clip(target[:2], middle-room, middle+room)
    points = [nearest] + [middle + room * f for f in product((0., -1/3, 1/3), repeat=2)]
    seen = set()
    for xy in sorted(points, key=lambda p: np.linalg.norm(p - target[:2])):
        key = tuple(xy.round(8))
        if key not in seen and kin.IK_POS_TOL_M < np.linalg.norm(xy - target[:2]) <= 4 * max(half[:2]):
            seen.add(key)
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
            or not np.allclose(world_size(reference), intent["size"], rtol=.05, atol=kin.IK_POS_TOL_M)):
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
    half = world_size(reference) / 2
    fixed = np.add(intent["base"], [0., 0., half[2]])
    offset = np.subtract(reference["center"], pickup["xyz"])
    allow_turn = "radius_mm" in profile and abs(start[2, 2]) > .9999
    angles = (0., 10., -10., 20., -20.) if allow_turn else (0.,)
    padded = np.abs(box_axes(reference)) @ (np.asarray(reference["size"]) / 2 + reference.get("margin", 0.))
    for center in _centers(fixed, padded, trial["obstacles"]):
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
