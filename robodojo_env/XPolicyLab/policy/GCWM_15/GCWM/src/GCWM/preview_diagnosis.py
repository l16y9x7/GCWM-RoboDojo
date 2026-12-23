"""Advisory feedback for the actual alternatives checked in a Lite Python cell."""

import json
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite


@dataclass(frozen=True)
class Check:
    outcome: str
    prerequisites: frozenset
    tool: str
    fingertip: dict | None = field(default=None, hash=False)
    sample: tuple | None = field(default=None, hash=False)
    leg: tuple | None = None
    start_overlap: tuple | None = None


def _sample(pair, row):
    """Only a single moving wrist with an unchanged partner can form a sweep."""
    for arm, peer in (("left", "right"), ("right", "left")):
        cmd = pair.get(arm) or {}
        xyz = cmd.get("xyz")
        if xyz is None or not (pair.get(peer) or {}).get("hold"):
            continue
        try:
            if len(xyz) != 3 or not all(isfinite(x) for x in xyz):
                return
            fixed = dict(pair, **{arm: {k: v for k, v in cmd.items() if k != "xyz"}})
            signature = json.dumps(fixed, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError):
            return
        return arm, signature, tuple(xyz), str(row.get("reason") or "")


def _sweep_boundary(checks, passed):
    """Report adjacent samples, never interpolate an IK limit or infer a task goal."""
    if len(checks) < 3 or not all(c.sample and c.outcome != "arrival_unknown" for c in checks):
        return
    arm, fixed, start, _ = checks[0].sample
    if any(c.sample[:2] != (arm, fixed) or (c.outcome == "passed") != (i < passed)
           for i, c in enumerate(checks)):
        return
    points = [c.sample[2] for c in checks]
    axes = [i for i in range(3) if any(p[i] != start[i] for p in points)]
    if len(axes) != 1:
        return
    axis = axes[0]
    values = [p[axis] for p in points]
    if not (all(a < b for a, b in pairwise(values))
            or all(a > b for a, b in pairwise(values))):
        return
    reason = checks[passed].sample[3].split(" (padded clearance_mm=")[0][:110]
    if not reason:
        return
    good, bad = (f"{v:.6f}" for v in values[passed-1:passed+1])
    if good != bad:
        return (f"Last passing {arm} TCP {'xyz'[axis]} sample {good} m. "
                f"Next sample {bad} m failed ({reason}). "
                "Earlier passes do not verify the endpoint.")


def _category(row):
    if row.get("feasible") is True and row.get("predicted_reached") is True:
        return "passed"
    if row.get("feasible") is True and row.get("predicted_reached") is None:
        return "arrival_unknown"
    reason = str(row.get("reason") or "")
    # Only the primary result counts here. Entry prerequisites are independent
    # and often present even when the host stopped at the first collision.
    reason = reason.split(" Also blocked for ")[0].lower()
    if row.get("collision") or any(word in reason for word in (
            "may intersect", "too close", "into the table", "collid")):
        return "collision"
    if (row.get("insert_ready") is False or "contact evidence" in reason
            or "mark the original entrance" in reason):
        return "entry_marks"
    if row.get("release_ready") is False or "partially open" in reason:
        return "release"
    if "out of reach" in reason or "leaves the arm's reach" in reason:
        return "unreachable"
    if "singular pose" in reason or "would rotate" in reason:
        return "wrist_path"
    if ("predicted position" in reason or "predicted angle" in reason
            or row.get("feasible") is True and row.get("predicted_reached") is False):
        return "arrival_error"
    if "grasp:" in reason or row.get("grasp_constraints") or "pad contacts" in reason:
        grasp = row.get("grasp_constraints")
        code = grasp.get("code") if isinstance(grasp, dict) else None
        return {
            "pad_depth": "grasp_depth", "transverse": "grasp_transverse",
            "insufficient_gap": "grasp_width", "invalid_gap": "grasp_width",
            "collision": "collision", "blocked_before_contact": "approach_blocked",
        }.get(code, "grasp_geometry")
    if "supply grasp" in reason or "check both pads" in reason:
        return "grasp_entry"
    if reason.startswith("slide"):
        return "slide"
    return "other"


def checked(tool, row, route=(), problem=None):
    requirements = set()
    for index, segment in enumerate(route):
        for arm in ("left", "right"):
            reason = (segment.get(arm) or {}).get("_entry_refusal")
            if reason:
                requirements.add((arm, index, str(reason)))
    if problem:
        requirements.add(problem)
    outcome = _category(row)
    info = row.get("grasp_constraints") or {}
    trial = None
    if (not requirements and outcome in ("grasp_depth", "passed") and info.get("fingertip_trial")
            and row.get("release_ready") is not False and row.get("insert_ready") is not False):
        trial = {k: info[k] for k in ("arm", "checked_tcp_xyz", "axis", "entry_gap_mm",
                                      "tip_margin_mm", "error_mm") if k in info}
    sample = _sample(route[0], row) if tool == "preview_both" and route else None
    # Path progress is local to a leg, not necessarily the live robot pose.
    index = row.get("failed_segment")
    leg = (row.get("failed_stage", "route"), index) if isinstance(index, int) else None
    hit = row.get("collision") or {}
    overlap = None
    if (isinstance(hit, dict) and hit.get("path_progress") == 0
            and (leg or tool in ("move", "preview_both"))
            and all(hit.get(k) for k in ("arm", "body", "obstacle"))):
        overlap = hit["arm"], hit["body"], hit["obstacle"]
    return Check(outcome, frozenset(requirements), tool, trial, sample, leg, overlap)


def common_failure(checks):
    """Locate the repeated bottleneck without claiming later segments were tested."""
    if len(checks) < 2:
        return
    leg = checks[0].leg
    if any(c.leg != leg for c in checks):
        if all(c.leg for c in checks):
            (phase, index), n = Counter(c.leg for c in checks).most_common(1)[0]
            if n > len(checks) / 2:
                return f"{n}/{len(checks)} stop at {phase}[{index}]. Compare that leg first."
        return
    location = f"{leg[0]}[{leg[1]}]" if leg else "path"
    hit = checks[0].start_overlap
    if hit and all(c.start_overlap == hit for c in checks):
        return (f"Predicted {hit[0]} {hit[1]} overlap with {hit[2]} at {location} start. "
                "Check starting clearance or intended contact before varying endpoints.")
    if leg:
        return f"All stop at {location}. Check that leg before changing later targets."


def collect(tool, args, results):
    if tool == "preview_routes":
        routes = args.get("candidates", ())
    elif tool == "preview_transport":
        routes = [args.get("approach", ())]
    elif tool == "preview_both":
        routes = [[args]]
    else:
        routes = [()]
    return [checked(tool, item, route) for item, route in zip(results, routes, strict=False)]


def summarize(checks):
    """Count alternatives, not wrist samples, skipped items or projected segments."""
    if not checks or (len(checks) < 2 and not checks[0].fingertip):
        return None
    counts = Counter(c.outcome for c in checks)
    passed = counts.pop("passed", 0)
    if passed and all(c.fingertip for c in checks if c.outcome == "passed"):
        trial = max((c.fingertip for c in checks if c.outcome == "passed"),
                    key=lambda t: t["tip_margin_mm"] - t["error_mm"])
        return dict(checked=len(checks), passed=passed, failure_counts=dict(counts),
                    fingertip_trial=trial,
                    next="Entry and closing sweep clear. Only fingertip contact predicted. Check lift stability.")
    if not counts:
        return None
    report = dict(checked=len(checks), passed=passed, failure_counts=dict(counts))
    route_only = all(c.tool == "preview_routes" for c in checks)
    if route_only:
        report["read"] = "routes[i].get('reason'), routes[i].get('failed_segment')"
    if passed:
        # Counts are for the whole cell. Never reinterpret a candidate index
        # from another call as the selected route in the caller's current one.
        report["next"] = ("Check selected_index and next_move on each result."
                          if route_only else _sweep_boundary(checks, passed)
                          or "Compare passing previews before another sweep.")
        return report
    # The agent may print only reasons from a sweep. Surface a single checked
    # alternative when no regular route passed, never select or run it.
    trial = max((c.fingertip for c in checks if c.fingertip), default=None,
                key=lambda t: t["tip_margin_mm"] - t["error_mm"])
    if trial:
        report["fingertip_trial"] = trial
        report["next"] = ("If stable entry is blocked, re-preview this grasp with fingertip=True. "
                          "Only entry and closing sweep checked. Visually confirm both pads via "
                          "grasp_check before closing, then test lift.")
        return report
    common = checks[0].prerequisites.intersection(*(c.prerequisites for c in checks[1:]))
    if common:
        report["common_entry"] = [
            dict(arm=arm, segment=i, reason=reason.split(". ")[0][:150])
            for arm, i, reason in sorted(common)[:2]]
        first = sorted(common)[0][2].lower()
        if "check both pads" in first:
            advice = "If already open enough, try KEEP on entry. "
            if "collision" in counts and any(k in counts for k in (
                    "grasp_depth", "grasp_transverse", "grasp_width")):
                advice += "Opening alone cannot fix pad fit and path clearance."
            else:
                advice += "Confirm pad contact before closing in place."
        elif "partially open" in first:
            advice = "Check support and separation before changing the opening or retreat."
        elif "supply grasp" in first:
            advice = "Check measured contacts, width and entry opening before changing angles."
        else:
            advice = "Review the shared entry condition before changing poses."
    elif all(name.startswith("grasp_") for name in counts):
        advice = "Check pad depth, centering and span against measured contacts."
    elif len(counts) == 1:
        advice = common_failure(checks) or {
            "collision": "Check the first obstruction and clearance along the path.",
            "unreachable": "Compare another approach, staging position or arm.",
            "arrival_error": "Compare predicted errors against the requested tolerances.",
            "entry_marks": "Review the visible entry and reference point before changing pose.",
        }.get(next(iter(counts)))
    else:
        advice = common_failure(checks)
    if advice:
        report["next"] = advice
    return report
