"""Ordered alternatives at one live endpoint. No plan or permission survives the call."""

import json
import time
from copy import deepcopy

from .hosts.robodojo_tools import batch_ik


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
    # Preserve the public units and omitted defaults (e.g. entry_gap_mm).
    # xyz can be a generator. Snapshot its validated values, never reread it.
    public = []
    for leg, parsed in zip(raw, route, strict=True):
        spec = dict(leg)
        for arm in robot.ARMS:
            spec[arm] = {k: parsed[arm].get(k, v) for k, v in leg[arm].items()}
        public.append(deepcopy(spec))
    first = public[0]
    if kind == "move":
        return kind, route, first, first, _key(route)
    path = dict(source, segments=public) if isinstance(source, dict) else public
    if kind == "transport":
        request = dict(candidate, approach=path)
        return kind, route, first, request, _key(request)
    return kind, route, first, path, _key(route)


def _preview(robot, kind, candidate):
    if kind == "transport":
        return robot.preview_transport(**candidate)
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
    ) if k in outcome}
    if arm:
        detail.update(failed_arm=arm, change=f"Revise {arm} path or target first.")
    if outcome.get("feasible") and not outcome.get("predicted_reached"):
        detail.setdefault("reason", "Arrival within tolerance was not confirmed.")
    return dict(index=index, **detail)


def solve_moves(robot, candidates, *, execute, milestones):
    """Check preferred options in order and dispatch at most one public move."""
    if not isinstance(candidates, tuple | list) or not candidates:
        raise ValueError("Supply ordered move dicts, routes or preview_transport kwargs.")
    if type(execute) is not bool:
        raise ValueError("execute must be True or False")
    search = robot._ledger.preview_search
    failed_arms = set()
    seen = set()
    entry_problems = set()
    skipped = {}
    result = dict(selected_index=None, next_move=None, motion=None,
                  checked=0, skipped=skipped, failure=None)
    with batch_ik() as ik:
        for index, candidate in enumerate(candidates):
            kind, route, first, request, key = _candidate(robot, candidate)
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
            outcome = _preview(robot, kind, request)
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

    if result["selected_index"] is None:
        if not search or search.seconds < search.MAX_SECONDS:
            start = time.monotonic()
            try:
                if advice := ik.advice():
                    result["ik_advice"] = advice
            finally:
                if search:
                    search.seconds += time.monotonic() - start
        return result

    # The solver never dispatches projected waypoints, automatic alternatives,
    # a second choice after a rejected move, or a later release/closure.
    result["failure"] = None
    if execute:
        result["motion"] = robot.move_both(**first, milestones=milestones)
    else:
        result["next_move"] = deepcopy(first)
    return result
