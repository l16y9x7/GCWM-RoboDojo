"""Ordered alternatives at one live endpoint. No plan or permission survives the call."""

import json
import re
import time
from copy import deepcopy

from .hosts.robodojo_tools import batch_ik
from .move_sequence import public_segments, run_moves
from .preview_diagnosis import checked, summarize
from .preview_search import transfer_giver


def _key(value):
    # Normalized commands have plain numeric values. A non-JSON extension is
    # still allowed through the public validator, but cannot be memoized.
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return None


def _candidate(robot, candidate):
    """Read coordinates once. The tested and dispatched targets must match."""
    if isinstance(candidate, dict) and "approach" in candidate:
        kind, source = "transport", candidate["approach"]
    elif isinstance(candidate, dict) and "segments" not in candidate:
        kind, source = "move", [candidate]
    else:
        kind, source = "route", candidate
    route, raw = robot._parse_route(source)
    public = public_segments(robot, raw, route)
    if kind == "move":
        return kind, route, public, public[0], _key(route)
    path = dict(source, segments=public) if isinstance(source, dict) else public
    if kind == "transport":
        request = dict(candidate, approach=path)
        return kind, route, public, request, _key({"retreat": None, **request})
    return kind, route, public, path, _key(route)


def _preview(robot, kind, candidate, *, single):
    if kind == "transport":
        # This search stops at the first passing route. A rejected alternative
        # is diagnostic only, even when it is the sole candidate.
        with robot._ledger.memory.transport_trials(first_pass=True):
            search = robot._ledger.preview_search
            if not search or not single:
                return robot.preview_transport(**candidate)
            previous = search.single_transport
            search.single_transport = True
            try:
                return robot.preview_transport(**candidate)
            finally:
                search.single_transport = previous
    if kind == "route":
        return robot.preview_routes([candidate])["routes"][0]
    return robot.preview_both(**candidate)


def _entry_problem(robot, route):
    # Re-evaluate the real guard, including a following KEEP grasp and any
    # current waypoint reference. Never infer a missing grasp from jaw width.
    if any("opening" in seg[a] for seg in route for a in robot.ARMS):
        for i, segment in enumerate(robot._guard_entry_route(route, preview=True)):
            for arm in robot.ARMS:
                if reason := segment[arm].get("_entry_refusal"):
                    return arm, i, reason
    return None


def _failure(index, outcome, arm):
    detail = {k: outcome[k] for k in (
        "reason", "failed_stage", "failed_segment", "collision", "grasp_constraints",
        "withdrawal_option", "release_ready", "insert_ready",
        "route_option", "height_check", "wrist_option", "wrist_scope",
        "scope", "release_checked", "retreat_checked", "receiver",
        "receiver_transport_checked", "receiver_grip",
    ) if k in outcome}
    if arm:
        detail.update(failed_arm=arm, change=f"Revise {arm} path or target first.")
    if outcome.get("feasible") and not outcome.get("predicted_reached"):
        detail.setdefault("reason", "Arrival within tolerance was not confirmed.")
    return dict(index=index, **detail)


def _failure_groups(failures):
    """Summarize checked candidates only. Never reuse this grouping for pruning."""
    groups = {}
    for item in failures:
        # Preserve the stage, hand and any independent entry prerequisite. Varying
        # geometric measurements are evidence for one example, not the whole group.
        shared = {k: item[k] for k in (
            "failed_stage", "failed_segment", "failed_arm", "entry_requirement",
            "scope", "release_checked", "retreat_checked", "release_ready", "insert_ready",
        ) if k in item}
        reason = str(item.get("reason") or "Preview failed.")
        step = re.fullmatch(r"planned step (\d+): (.+)", reason, re.DOTALL)
        if step:
            reason = step[2]
        collision = item.get("collision") or {}
        grasp = item.get("grasp_constraints") or {}
        example = {}
        contact = collision.get("contact_candidate")
        if collision:
            reason = re.sub(r" \(padded clearance_mm=[-\d.]+, path_progress=[\d.]+\)", "", reason)
            shared["collision"] = {k: collision[k] for k in (
                "arm", "body", "obstacle", "hand_section",
            ) if k in collision}
            if contact:
                example["contact_candidate"] = contact
                if "contact_note" in collision:
                    example["contact_note"] = collision["contact_note"]
        if grasp.get("code"):
            if not collision:
                reason = f"{grasp.get('arm', '')} grasp: {grasp['code']}".strip()
            if "also" in grasp:
                shared["also"] = grasp["also"]
            example["grasp_constraints"] = grasp
        elif match := re.fullmatch(
            r"((?:left|right): out of reach): the closest pose the arm can take is "
            r"[\d.]+ m and \d+ deg away", reason,
        ):
            reason = match[1]
            example["reason"] = item["reason"]
        shared["reason"] = reason
        # Initial contact and later contact have distinct prerequisites.
        key = (_key(shared) or object(), bool(step), bool(contact), example.get("contact_note"),
               bool(grasp.get("fingertip_trial")))
        if key not in groups:
            group = groups[key] = dict(indices=[], **shared)
            if step:
                group["planned_steps"] = []
            if example:
                group["example"] = dict(index=item["index"], **example)
        group = groups[key]
        group["indices"].append(item["index"])
        if step:
            group["planned_steps"].append(int(step[1]))
    return list(groups.values())


def validate_execution(execute):
    if type(execute) is not bool and not (type(execute) is str and execute == "route"):
        raise ValueError("execute must be True or False, or 'route' for all explicit segments")


def dispatch(robot, segments, *, execute, milestones):
    """Dispatch only the chosen public commands, never the simulated transport stages."""
    if execute == "route":
        return run_moves(robot, segments, milestones=milestones)
    if execute:
        return {"motion": robot.move_both(**segments[0], milestones=milestones)}
    return {"next_move": deepcopy(segments[0])}


def solve_moves(robot, candidates, *, execute, milestones):
    """Check preferred options in order and dispatch only on explicit request."""
    if not isinstance(candidates, tuple | list) or not candidates:
        raise ValueError("Supply ordered move dicts, routes or preview_transport kwargs.")
    validate_execution(execute)
    search = robot._ledger.preview_search
    failed_arms = set()
    seen = set()
    entry_problems = set()
    failures = []
    checks = []
    skipped = {}
    result = dict(selected_index=None, next_move=None, motion=None,
                  checked=0, skipped=skipped, failure=None)
    with batch_ik() as ik:
        for index, candidate in enumerate(candidates):
            kind, route, public, request, key = _candidate(robot, candidate)
            skip = None
            if key is not None and (kind, key) in seen:
                skip = "duplicate"
            elif kind == "move":
                # Only host-proven, single-arm path failures are separable.
                # Contact, grasp, payload and coupled collisions are not.
                for arm in robot.ARMS:
                    if (arm, _key(route[0][arm])) in failed_arms:
                        skip = f"unchanged_{arm}_path"
                        break
            problem = None if skip else _entry_problem(robot, route)
            if problem in entry_problems:
                skip = "unchanged_entry_requirement"
            if skip:
                skipped[skip] = skipped.get(skip, 0) + 1
                continue
            if search and not search.remaining(layout=kind == "transport"):
                result.update(stop="preview_budget", untested_from=index)
                if not result["failure"]:
                    result["failure"] = dict(reason="No preview budget left in this cell.")
                break
            outcome = _preview(robot, kind, request, single=len(candidates) == 1)
            result["checked"] += 1
            if outcome.get("feasible") is True and outcome.get("predicted_reached") is True:
                result.update(selected_index=index, preview=outcome)
                break
            if key is not None:
                seen.add((kind, key))
            arm = outcome.get("_batch_failed_arm") if kind == "move" else None
            if outcome.get("release_ready") is False or outcome.get("insert_ready") is False:
                arm = None
            if arm in robot.ARMS:
                path = _key(route[0][arm])
                if path is not None:
                    failed_arms.add((arm, path))
            result["failure"] = _failure(index, outcome, arm)
            if problem:
                # An earlier IK or collision failure can hide a second, independent
                # prerequisite. Report both so correcting that path isn't a dead end.
                entry_problems.add(problem)
                side, leg, reason = problem
                if outcome.get("reason") != reason:
                    result["failure"]["entry_requirement"] = dict(arm=side, segment=leg,
                                                                   reason=reason)
            failures.append(result["failure"])
            if getattr(robot, "_lite_mode", False):
                checks.append(checked(kind, outcome, problem=problem))

    if result["selected_index"] is None:
        if len(failures) > 1:
            # Many callers print just failure. Keep its previous last-candidate
            # fields intact and avoid growing successful responses.
            result["failure"]["groups"] = _failure_groups(failures)
            if summary := summarize(checks):
                result["failure"]["summary"] = summary
        if not search or search.seconds < search.MAX_SECONDS:
            start = time.monotonic()
            try:
                if advice := ik.advice():
                    result["ik_advice"] = advice
            finally:
                if search:
                    search.seconds += time.monotonic() - start
        return result

    # A rejected move ends execution. Never try a different candidate from
    # the changed state. For transport, public contains only the approach.
    result["failure"] = None
    if search and "wrist_option" not in outcome:
        search.wrist_option = None
    result.update(dispatch(robot, public, execute=execute, milestones=milestones))
    if execute is True:
        # The first segment consumed the old preview state. If the selected
        # route still has a receiving endpoint, keep its *forecast* visible
        # in this reply only. A later move or scene change clears it again.
        if (search and kind == "route" and len(route) > 1 and result["motion"].reached
                and "transfer_check" in outcome and (giver := transfer_giver(route[-1]))):
            search.note_receiver(giver, outcome, source=f"candidate {index} before first move")
    if "transfer_check" in outcome:
        # Keep the check ahead of long motion diagnostics and next_move inputs.
        return {"selected_index": index, "preview": outcome, **result}
    return result
