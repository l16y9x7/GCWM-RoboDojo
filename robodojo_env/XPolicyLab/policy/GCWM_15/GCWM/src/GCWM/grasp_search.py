"""Optional bounded search in the pad frame, using the normal transport preflight."""

import math
import time
from copy import deepcopy

import numpy as np

from .grasp_geometry import _PAD_X_MM, _number
from .gripper import MAX_GAP_MM, joint_gap_mm
from .hosts import robodojo_kinematics as kin
from .robodojo import _floats


def _profile(data):
    if not isinstance(data, dict) or set(data) not in (
        {"center_xyz", "error_mm", "radius_mm"}, {"center_xyz", "error_mm", "size_mm"}
    ):
        raise ValueError("Use measured center_xyz, error_mm and either radius_mm or size_mm")
    center = np.array(_floats(data["center_xyz"], 3, "center_xyz"))
    error = _number(data["error_mm"], "error_mm")
    circular = "radius_mm" in data
    if circular:
        half = _number(data["radius_mm"], "radius_mm")
        width = 2 * half
    else:
        depth, width = _floats(data["size_mm"], 2, "size_mm")
        half = depth / 2
    if min(half, width) <= 0 or error < 0:
        raise ValueError("Use positive dimensions and nonnegative per-side error")
    return center, error, half, width, circular


def _rotation(pose, previous=None):
    angles = [pose.get(key) for key in ("pitch", "yaw", "roll")]
    if previous is not None and all(v is None for v in angles):
        return previous
    if None in angles:
        raise ValueError("Specify pitch, yaw and roll together for grasp search")
    return kin.orientation(*angles)


def _chord(radius, x):
    return 2 * math.sqrt(max(0., radius**2 - x**2))


def _sweep(radius, tcp_x):
    # A straight approach encounters its widest chord at the fingertip or
    # the centerline, whichever comes first.
    tip = (kin.TIP_OFFSET - kin.TCP_OFFSET) * 1000
    return _chord(radius, min(0., tcp_x + tip))


def _plans(robot, name, arm, profile, approach, carry, retreat, next_approach,
           *, fractions=(1., .25, .5, .125, .75, .375, .1875, .0625)):
    center, error, half, width, circular = _profile(profile)
    approach = robot._parse_route(approach)[0]
    carry = robot._parse_route(carry)[0]
    retreat = None if retreat is None else robot._parse_route(retreat)[0]
    if (len(approach) != 2 or approach[0].get("contact")
            or any("xyz" not in s[arm] for s in approach)):
        raise ValueError("Use a free pregrasp pose followed by a straight entry pose")
    if next_approach is not None and retreat is None:
        raise ValueError("A next approach requires a retreat")
    entry, goal = (s[arm] for s in approach[-2:])
    if entry.get("gripper") == robot.CLOSE:
        raise ValueError("Do not close on the pregrasp waypoint")
    rotation = _rotation(entry)
    if not np.allclose(rotation, _rotation(goal, rotation), atol=1e-8):
        raise ValueError("Keep orientation fixed through entry")
    forward, closing, _ = rotation.T
    # Recenter the approach line at the measured section. The other arm, the
    # protected scene and every caller-specified contact stay unchanged.
    start = float((entry["xyz"] - center) @ forward * 1000)
    tip = (kin.TIP_OFFSET - kin.TCP_OFFSET) * 1000
    if start + tip + error > -half:
        raise ValueError("Start before the measured near edge with the fingertips clear")
    entry.pop("opening", None)
    entry.pop("grasp", None)
    entry.update(gripper=robot.OPEN, xyz=(center + start * forward / 1000).tolist())
    if goal.get("gripper"):
        raise ValueError("Use KEEP for the final entry")
    pad_front = _PAD_X_MM[1] - error - .25
    if pad_front < _PAD_X_MM[0] + error:
        return
    for fraction in fractions:
        contact_x = -half * (1 - fraction)
        if contact_x + half < error:
            continue
        tcp_x = contact_x - (pad_front if fraction < 1 else min(0., pad_front))
        held = _chord(half, contact_x) if circular else width
        swept = _sweep(half, tcp_x) if circular else width
        # Round up with a centering reserve. Never trade width or stated
        # uncertainty for collision clearance.
        gap = min(MAX_GAP_MM, math.ceil((swept + 2 * error + 1.5) * 10) / 10)
        if gap < swept + 2 * error or held <= 2 * error:
            continue
        contact = center + forward * contact_x / 1000
        tcp = center + forward * tcp_x / 1000
        grasp = dict(contacts=[(contact + sign * closing * held / 2000).tolist() for sign in (-1, 1)],
                     width_mm=swept, error_mm=error)
        plan = deepcopy(dict(name=name, arm=arm, held_span_mm=held, approach=approach,
                             carry=carry, retreat=retreat, next_approach=next_approach))
        plan["approach"][-2][arm]["entry_gap_mm"] = gap
        plan["approach"][-1][arm].update(xyz=tcp.tolist(), path="line", grasp=grasp)
        # Keep the nominal object trajectory, including during wrist rotation.
        local = rotation.T @ (tcp - goal["xyz"])
        current = rotation
        for step in plan["carry"] + (plan["retreat"] or []):
            pose = step[arm]
            if "xyz" in pose:
                current = _rotation(pose, current)
                pose["xyz"] = (pose["xyz"] + current @ local).tolist()
        yield plan


def _blocker_summary(failures):
    """Prefer later stages and waypoints, then show distinct failure stages first."""
    stages = ("approach", "close", "carry", "release", "retreat", "next_approach")

    def progress(item):
        report = item[1]
        stage = report.get("failed_stage")
        return (stages.index(stage) if stage in stages else -1, report.get("failed_segment") or 0)

    ordered = sorted(failures, key=progress, reverse=True)
    primary, others, seen = [], [], set()
    for _, report in ordered:
        detail = {key: report[key] for key in ("failed_stage", "failed_segment", "reason", "grasp_constraints")
                  if key in report}
        if detail in primary or detail in others:
            continue
        stage = detail.get("failed_stage")
        (others if stage in seen else primary).append(detail)
        seen.add(stage)
    summary = (primary + others)[:3]
    if summary:
        plan, report = ordered[0]
        if (summary[0].get("failed_stage") in stages[2:]
                and [s["stage"] for s in report.get("stages", [])][:2] == ["approach", "close"]):
            arm = plan["arm"]
            pre, entry = plan["approach"]
            summary[0]["simulated_close"] = dict(
                tcp_xyz=entry[arm]["xyz"], entry_gap_mm=pre[arm]["entry_gap_mm"],
                held_span_mm=round(plan["held_span_mm"], 3))
    return summary


def search_grasps(robot, name, arm, profile, approach, carry, retreat, next_approach):
    plans = list(_plans(robot, name, arm, profile, approach, carry, retreat, next_approach))
    if robot._lite_mode and plans:
        robot._ledger.memory.remember_section(name, profile, _rotation(plans[0]["approach"][0][arm]))
    result = dict(geometry_only=True, grasp_verified=False, candidates=[], checked=0,
                  scope="through_carry" if retreat is None else "through_retreat")
    failures = []
    blocked_transfer = None
    if not plans:
        result["reason"] = "No sampled contact fits the measured profile, uncertainty and jaw travel."
    budget = robot._ledger.preview_search
    for plan in plans:
        if budget and (not budget.remaining()
                       or max(budget.layout_blockers.values(), default=0) >= budget.MAX_SAME_BLOCKER):
            result["budget_limited"] = True
            break
        with robot._ledger.memory.transport_trials():
            report = robot.preview_transport(**plan)
        result["checked"] += 1
        if report["feasible"] and report["predicted_reached"]:
            if report.get("grasp_warnings"):
                result.setdefault("grasp_warnings", {})[len(result["candidates"])] = report["grasp_warnings"]
            result["candidates"].append(plan)
            if len(result["candidates"]) == 3:
                break
        else:
            if (not blocked_transfer and report.get("failed_stage") in ("carry", "release", "retreat")
                    and [s["stage"] for s in report.get("stages", [])][:2] == ["approach", "close"]):
                blocked_transfer = plan, report
            failures.append((plan, report))
    # Keep failures in the individual preview records. Show them in the
    # aggregate only when the actor needs a different plan.
    if not result["candidates"]:
        result["blockers"] = _blocker_summary(failures)
        if (robot._lite_mode and blocked_transfer and budget and budget.remaining()
                and not robot._loaded_arms() and not robot._pending_open
                and not robot._insert_corridors and not robot._precision_release_arms):
            before = budget.checked
            option = _complete(robot, *blocked_transfer, profile, budget)
            result["transport_checked"] = budget.checked - before
            if option:
                # Keep changed placements and support assumptions separate from direct matches.
                result["transport_options"] = [option]
    result["untested"] = len(plans) - result["checked"]
    return result


def _template(attempts):
    """Use one submitted two-stage approach, preserving the other hand and contact scope."""
    last = attempts[-1]
    name, arm = last["object_name"], last["arm"]
    eligible = []
    for request in attempts:
        if request["object_name"] != name or request["arm"] != arm:
            continue
        route = request["approach"]
        if len(route) != 2 or route[0].get("contact"):
            continue
        goal = route[1][arm]
        contact = route[1].get("contact") or {}
        if (not goal.get("grasp") or "surface_mm" in goal["grasp"]
                or contact.get("obstacle") != name or contact.get("arm") != arm
                or contact.get("body") != "gripper" or "xyz" not in route[0][arm]):
            continue
        try:
            rotation = _rotation(route[0][arm])
            if not np.allclose(rotation, _rotation(goal, rotation), atol=1e-8):
                continue
        except ValueError:
            continue
        # Prefer a principal entry axis. Do not synthesize a different wrist pose.
        eligible.append((abs(rotation).max(axis=0).sum(), request, rotation))
    if eligible:
        _, request, rotation = max(eligible, key=lambda row: row[0])
        return request, rotation


def sweep_warning(request, section):
    """Conditional width check for a hand-written approach. Never infer shape from a guard."""
    template = _template([request])
    if not template:
        return
    arm = request["arm"]
    pre, goal = (s[arm] for s in request["approach"])
    if (goal.get("path") != "line" or goal.get("gripper") != 0
            or "opening" not in pre or "xyz" not in goal):
        return
    rotation = template[1]
    basis, radius, width = section
    if abs(rotation[:, 2] @ basis[:, 2]) < .9999:
        return
    delta = np.subtract(goal["xyz"], pre["xyz"]) @ rotation
    if delta[0] <= 0 or np.linalg.norm(delta[1:]) > kin.IK_POS_TOL_M:
        return
    grasp = goal["grasp"]
    marks = np.subtract(grasp["contacts"], goal["xyz"]) @ rotation * 1000
    if np.ptp(marks[:, [0, 2]], axis=0).max() > kin.IK_POS_TOL_M * 1000:
        return
    if radius:
        # Recover depth from this request's opposing marks, never a center
        # from before a possible move. Assume the marks form a near chord.
        half_chord = np.ptp(marks[:, 1]) / 2
        if half_chord <= grasp["error_mm"] or half_chord >= radius:
            return
        depth = math.sqrt(radius**2 - half_chord**2) + marks[:, 0].mean()
        width = _sweep(radius, -depth)
        assumption = f"prior {radius:g} mm radius still applies and marks form a near chord"
    else:
        if abs(rotation[:, 1] @ basis[:, 1]) < .9999:
            return
        assumption = "prior aligned rectangular section still applies"
    if width <= grasp["width_mm"] + 1e-6:
        return
    gap = joint_gap_mm(pre["opening"])
    return dict(declared_mm=round(grasp["width_mm"], 2), swept_mm=round(width, 2),
                entry_gap_mm=round(gap, 2), short_by_mm=round(max(0., width - gap), 2),
                note=f"If {assumption}, compare fingertip sweep before centering/error margins. "
                     "Recheck the section and available clearance.")


def _trial(robot, plan, search):
    """Share the actor's remaining preview budget, but never issue entry permissions."""
    if (not search.remaining() or
            max(search.layout_blockers.values(), default=0) >= search.MAX_SAME_BLOCKER):
        return
    search.before(1, layout=True)
    start = time.monotonic()
    prior = len(robot._preapproaches)
    try:
        check = robot._checked_preview("preview_transport", dict(
            object_name=plan["name"], arm=plan["arm"], gap_mm=plan["held_span_mm"],
            **{k: robot._parse_route(plan[k])[0] if plan[k] is not None else None
               for k in ("approach", "carry", "retreat", "next_approach")}))
    finally:
        del robot._preapproaches[prior:]
        search.seconds += time.monotonic() - start
    search.count_collisions([check], layout=True)
    return check


def _complete(robot, plan, check, profile, search):
    from .transport_search import alternatives, placement_rank

    if not search.remaining():
        return
    proposals = alternatives(robot, plan, check, profile)
    best = best_rank = None
    for _ in range(3):
        if not search.remaining():
            break
        start = time.monotonic()
        proposal = next(proposals, None)
        search.seconds += time.monotonic() - start
        if not proposal:
            break
        option, conditions = proposal
        result = _trial(robot, option, search)
        if result is None:
            break
        if (result["feasible"] and result["predicted_reached"]
                and [s["stage"] for s in result["stages"]] ==
                ["approach", "close", "carry", "release", "retreat"]):
            # Compare projected centers against the original goal. A shifted
            # waypoint that tracks perfectly may still miss that goal.
            goal = np.array(conditions["proposed_center_m"], dtype=float)
            goal[:2] -= np.asarray(conditions["delta_xy_mm"]) / 1000
            error = round(math.dist(goal, result["predicted_box"]["center"]) * 1000, 2)
            rank = placement_rank(error, result["paired_targets"])
            if best_rank is not None and rank >= best_rank:
                continue
            best_rank = rank
            info = dict(requires=conditions, paired_targets=result["paired_targets"],
                        predicted_box=result["predicted_box"], center_error_mm=error, support_verified=False)
            if result.get("grasp_warnings"):
                info["warnings"] = result["grasp_warnings"]
            best = dict(plan=option, **info)
            if error <= kin.IK_POS_TOL_M * 1000 and not any(conditions["delta_xy_mm"]):
                break
    return best


def _publish(memory, report, paths, option):
    name, arm = report["object"], report["arm"]
    if option:
        report = dict(conditional_route={k: v for k, v in option.items() if k != "plan"}, **report)
        report["reuse"] = f"p = robo.memory({name!r})['transport_options'][0]['plan']"
        report["next"] = (
            "Alternative passed approach, simulated close, carry, release and retreat. "
            "Only use if the task allows the proposed placement and heading and you confirm any "
            "first-lift support. Check robo.preview_transport(**p) before p['approach']. "
            "Verify grip on test lift and support before release.")
    memory.offer_grasps(name, arm, list(paths), report, [option] if option else [])
    return report


def _suggest(robot, search):
    from .grasp_evidence import observed_section

    memory = robot._ledger.memory
    direct = search.transport_failure
    template = _template([direct[0]] if direct else search.grasp_attempts)
    if not template:
        return
    request, rotation = template
    name, arm = request["object_name"], request["arm"]
    box = memory.boxes.get(name)
    if (not box or not search.remaining() or search.grasp_context != memory.grasp_offer_key(name, arm)
            or memory.offered_grasps(name, arm) or robot._insert_corridors
            or robot._pending_open or robot._precision_release_arms or robot._loaded_arms()):
        return
    approach = deepcopy(request["approach"])
    for segment in approach:
        for side in robot.ARMS:
            segment[side].pop("_approach_grasp", None)
    capture = getattr(robot._backend, "_capture", None)
    cameras = tuple(sorted(capture.delivered_endpoint_cameras(memory.step))) if capture else ()
    trial = (search.grasp_context, cameras, request)
    if robot._last_grasp_trial == trial:
        return
    observed = observed_section(robot, box, approach[-1][arm], rotation)
    if not observed:
        robot._last_grasp_trial = trial
        return
    profile, evidence = observed
    memory.remember_section(name, profile, rotation)
    if direct:
        # Reuse the actor's verified entry unchanged, including the exact aperture.
        plan = dict(name=name, arm=arm, approach=approach, held_span_mm=request["gap_mm"],
                    carry=request["carry"], retreat=request["retreat"], next_approach=None)
        option = _complete(robot, plan, direct[1], profile, search)
        if option:
            report = dict(object=name, arm=arm, geometry_only=True, evidence=evidence, profile=profile)
            return _publish(memory, report, [plan], option)
        if search.remaining():
            robot._last_grasp_trial = trial
        return
    fractions = (1., .5, .25, .125)
    if "radius_mm" in profile:
        near = (profile["error_mm"] + .5) / profile["radius_mm"]
        fractions = (.125, .25, near, .5) if near < .125 else fractions
    plans = _plans(robot, name, arm, profile, approach, request["carry"],
                   request["retreat"], request.get("next_approach"), fractions=fractions)
    # Spread a small remaining budget over distinct depths. Automatic trials
    # happen after the submitted Python cell, never displacing its own previews.
    results = []
    for plan in plans:
        check = _trial(robot, plan, search)
        if check is None:
            break
        passed = check["feasible"] and check["predicted_reached"]
        stages = [s["stage"] for s in check.get("stages", [])]
        if not passed and stages[:2] != ["approach", "close"]:
            continue
        pose = plan["approach"][-1][arm]
        row = dict(tcp_xyz=pose["xyz"], entry_gap_mm=plan["approach"][0][arm]["entry_gap_mm"],
                   width_mm=round(pose["grasp"]["width_mm"], 3),
                   held_span_mm=round(plan["held_span_mm"], 3), transport_feasible=passed)
        if passed:
            row["scope"] = check.get("scope", "through_carry" if plan["retreat"] is None else "full")
            row["release_checked"] = "release" in stages
            row["retreat_checked"] = "retreat" in stages
        else:
            row["blocked"] = dict(stage=check.get("failed_stage"), segment=check.get("failed_segment"),
                                  reason=check.get("reason", "")[:240])
        if check.get("grasp_warnings"):
            row["warnings"] = check["grasp_warnings"]
        hit = check.get("collision") or {}
        lift = plan["carry"][0][arm].get("xyz")
        initial_overlap = (check.get("failed_stage") == "carry" and check.get("failed_segment") == 0
                           and hit.get("path_progress") == 0 and hit.get("arm") == arm
                           and hit.get("body") == "payload" and lift is not None
                           and lift[2] > pose["xyz"][2])
        results.append((row, plan, initial_overlap, check))
        if len(results) >= 2 and (passed or all(r[2] for r in results)):
            break
    if not results:
        if search.remaining():
            robot._last_grasp_trial = trial
        return
    results.sort(key=lambda x: not x[0]["transport_feasible"])
    rows, paths, overlaps, checks = zip(*results[:2], strict=True)
    advice = "Resolve any blocker first. " if not rows[0]["transport_feasible"] else ""
    if overlaps[0]:
        advice = ("Recheck overlapping bounds. Only if confirmed as source support, "
                  "scope payload contact to the initial lift. Test carry to a clear pose with retreat=None. ")
    report = dict(object=name, arm=arm, geometry_only=True, evidence=evidence, profile=profile,
                  through_simulated_close=list(rows),
                  reuse=f"p = robo.memory({name!r})['grasp_candidates'][0]",
                  next=advice + "Check robo.preview_transport(**p) before using p['approach']. "
                       "Verify actual grip and test lift.")
    option = None
    if not rows[0]["transport_feasible"]:
        option = _complete(robot, paths[0], checks[0], profile, search)
    return _publish(memory, report, paths, option)


def suggest_grasps(robot, search):
    """Best effort. Missing views, stale observations and budget stops leave the result alone."""
    from ._backend import ToolError
    from .preview_search import PreviewSearchStopped

    try:
        return _suggest(robot, search)
    except (ImportError, IndexError, KeyError, ValueError, TypeError, OSError, ToolError, PreviewSearchStopped):
        return
