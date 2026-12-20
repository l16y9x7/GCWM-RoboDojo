"""Review a grasp across primitive boundaries, using only observed RGB and jaw state."""

from __future__ import annotations

import math

from . import views
from ._backend import GraspChange
from .gripper import STROKE_MM, closure_width_m, joint_gap_mm


def openings(state):
    """Raw feedback. Missing measurements must stay unknown."""
    result = {}
    for arm in ("left", "right"):
        value = state.get(f"{arm}_ee_joint_state")
        try:
            for _ in range(4):
                if isinstance(value, (str, bytes)):
                    break
                try:
                    value = next(iter(value))
                except TypeError:
                    break
            value = float(value)
        except (TypeError, ValueError, StopIteration):
            continue
        if math.isfinite(value):
            result[arm] = round(value, 5)
    return result


def _moved(record):
    return record.summary.get("steps_used", getattr(record, "env_steps", None)) != 0


def cleared_after_collapse(records, arm, hold, step, *, measured, visible_separation=False):
    """Return the fresh whole-object proxy name, or None if recovery lacks evidence.

    The limited command is not a physical gap. Require a retained load on an earlier
    motion, a separate KEEP alarm for that pickup, then an explicit payload removal.
    A failed milestone additionally requires a new proxy at this camera endpoint.
    """
    cleared = False
    proxies = set()
    actions = (r for r in reversed(records) if r.stateful or (r.ok and r.tool == "scene"))
    for motion in actions:
        if motion.stateful:
            break
        args = motion.kwargs
        if args.get("arm") == arm:
            if args.get("op") == "payload":
                return None
            cleared |= args.get("op") == "clear_payload"
        if args.get("op") == "protect":
            proxies.add(args["name"])
    else:
        return None
    args, summary = motion.kwargs, motion.summary
    side = (args.get(arm) or {}) if motion.tool == "move_both" else (
        args if args.get("arm") == arm else {})
    jaw = summary.get("arms", {}).get(arm, {})
    if (not cleared or not motion.ok or not motion.env_steps or summary.get("step") != step
            or summary.get("truncated") or summary.get("collision") or args.get("handoff")
            or side.get("gripper") or "opening" in side or jaw.get("holding")
            or arm not in (args.get("loaded_arms") or ())
            or (summary.get("grasp_changes") or {}).get(arm) != hold["start"]):
        return None
    if measured:
        # A measured collapse itself interrupts the motion and marks it blocked.
        alert = (summary.get("grasp_alerts") or {}).get(arm, {})
        if jaw.get("gap_mm") != 0 or alert.get("kind") != "gap_collapse":
            return None
    elif summary.get("blocked") or jaw.get("opening") != 0 or "gap_mm" in jaw:
        return None
    proxy = None
    retained = False
    loaded = False
    for record in actions:
        if not record.stateful:
            if record.kwargs.get("arm") == arm:
                if record.kwargs.get("op") == "clear_payload":
                    return None
                loaded |= record.kwargs.get("op") == "payload"
            continue
        s = record.summary
        if s.get("step") == hold["start"]:
            contact = record.kwargs.get("contact")
            if not isinstance(contact, dict) or contact.get("arm") != arm or contact.get("body") != "gripper":
                return None
            proxy = contact.get("obstacle")
            break
        if not _moved(record):
            continue
        if (not record.ok or s.get("truncated") or record.kwargs.get("handoff")
                or arm in (s.get("grasp_changes") or {})
                or arm in (s.get("grasp_alerts") or {})):
            return None
        opening = s.get("arms", {}).get(arm, {}).get("opening")
        if opening is None or closure_width_m(opening, measured=measured) is None:
            return None
        retained = True
    if loaded and retained and (visible_separation or proxy in proxies):
        return proxy
    return None


def _active_grasps(actions):
    # CLOSE on a carry move maintains the existing grasp. A new explicit
    # pinch starts a new attempt. A rejected zero-step command changes neither.
    starts = {}
    for step, record in actions.items():
        if not _moved(record):
            continue
        kw = getattr(record, "kwargs", {})
        commands = kw if record.tool == "move_both" else {kw.get("arm"): kw}
        for arm in ("left", "right"):
            spec = commands.get(arm) or {}
            command = spec.get("gripper")
            if command == -1:
                starts.pop(arm, None)
            elif command == 1:
                if arm not in starts or record.tool == "grip" or (
                    record.tool == "move_both" and "xyz" not in spec
                ):
                    starts[arm] = step
    return starts


def _warning(initial, current, joint_feedback=False):
    # These are reasons to inspect the images, never a physical failure verdict.
    if current is None:
        return None
    if closure_width_m(current, measured=joint_feedback) is None:
        return "nearly closed"
    if joint_feedback and initial is not None:
        initial, current = joint_gap_mm(initial) / STROKE_MM, joint_gap_mm(current) / STROKE_MM
    if initial is not None and initial - current >= max(0.005, initial * 0.25):
        return "opening narrowed"
    return None


def _select(capture, frames, starts):
    """Protect closure and the largest subsequent narrowing before motion sampling."""
    if not frames:
        return []
    required = [0, len(frames) - 1]
    changes = []
    for arm, start in starts.items():
        close = [i for i, f in enumerate(frames) if f["step"] == start]
        if not close:
            continue
        required.append(close[-1])
        for i in range(close[-1] + 1, len(frames)):
            a, b = (f["openings"].get(arm) for f in frames[i - 1:i + 1])
            if a is not None and b is not None and a > b:
                changes.append((a - b, i))
    if changes:
        _, index = max(changes)
        required.extend([index - 1, index])
    for start in starts.values():
        following = next((i for i, f in enumerate(frames) if f["step"] > start), None)
        if following is not None:
            required.append(following)
    keep = set(list(dict.fromkeys(required))[:6])
    # Bound PNG reads on long carries. Jaw changes were measured over every frame.
    pool = sorted(keep | {round(i * (len(frames) - 1) / 23) for i in range(24)})
    wanted = {}
    for i in pool:
        f = frames[i]
        wanted.setdefault(f["step"], set()).add(f["sim_step"])
    loaded = {}
    for step, numbers in wanted.items():
        if None in numbers:
            loaded[step, None] = dict(images=capture.snapshot(step), endpoint=True)
        else:
            for f in capture.candidates(step, numbers=numbers):
                loaded[step, f["sim_step"]] = f
    candidates = []
    for i in pool:
        f = frames[i]
        source = loaded.get((f["step"], f["sim_step"]))
        if source and source["images"]:
            candidates.append({**source, **f, "keep": i in keep})
    if len(candidates) <= 1:
        return candidates
    return views.review_frames(candidates)


def _grasp_state(records, step):
    actions = {r.summary["step"]: r for r in records
               if r.stateful and r.summary.get("step") is not None and r.summary["step"] <= step}
    return actions, _active_grasps(actions)


def measured_stop_after_grasp(arm, close, motion):
    """Only measured gaps can distinguish a mechanical stop from a thin grasp."""
    if motion.summary.get("arms", {}).get(arm, {}).get("gap_mm") != 0:
        return False
    jaw = close.summary.get("arms", {}).get(arm, {})
    grip = jaw if close.tool == "move_both" else close.summary
    return motion.ok and close.ok and grip.get("holding") is True and jaw.get("gap_mm", 0) > 3.


def _prior_review(reviewed, actions, arm, start, end):
    old = reviewed.get((arm, start))
    # A narrow gap and the subsequent stop both read "nearly closed". Only
    # the latter can request visual loss confirmation. Review it once.
    if (old and old[0] < end and measured_stop_after_grasp(arm, actions[start], actions[end])
            and not measured_stop_after_grasp(arm, actions[start], actions[old[0]])):
        return None
    return old


def changed_grasp(capture, records, step, reviewed):
    """Track narrowing jaws and visible load rotation, including during paired motion."""
    actions, starts = _grasp_state(records, step)
    if not starts or not _moved(actions[step]):
        return None
    current = openings(capture.records[step].get("state") or {})
    changed = {}
    reasons = []
    for arm, start in starts.items():
        if start >= step:
            continue
        # Head-view lag is a measurement hint only. It must never append a
        # GraspChange, suppress a jaw warning or invalidate a previous check.
        from .lift_flow import lift_observation

        assessment = {}
        try:
            hint = lift_observation(
                capture, records, actions, arm, start, step, assessment=assessment
            )
        except (ValueError, TypeError, OSError, IndexError, KeyError, AttributeError):
            hint = None
        if assessment:
            actions[step].summary.setdefault("lift_follow", {})[arm] = assessment
        if hint:
            actions[step].summary.setdefault("lift_observation", {})[arm] = hint
        if arm in (actions[step].summary.get("grasp_alerts") or {}):
            changed[arm] = start
            reasons.append(f"{arm} retention alert during motion, verify the held object")
            continue
        initial = openings(capture.records[start].get("state") or {}).get(arm)
        if initial is None:
            continue
        joint_feedback = capture.records[start].get("joint_feedback", False)
        warning = _warning(initial, current.get(arm), joint_feedback)
        last = _prior_review(reviewed, actions, arm, start, step)
        last_warning = last and last[1]
        if warning and warning not in (_warning(initial, initial, joint_feedback), last_warning):
            changed[arm] = start
            reasons.append(f"{arm} gripper {warning} after closure; verify object retention")
        elif not warning and not last_warning:
            from .lift_review import lift_warning

            try:
                issue = lift_warning(capture, actions, arm, start, step, initial, current.get(arm))
            except (ValueError, TypeError, OSError, IndexError, AttributeError):
                # Optional imagery must never mask the outcome of a completed command.
                continue
            if issue:
                actions[step].summary.setdefault("lift_warnings", {})[arm] = issue
                changed[arm] = start
                reasons.append(issue)
    return GraspChange(". ".join(reasons), changed) if changed else None


def grasp_review(capture, records, step, failed, reviewed):
    """Return None for ordinary motion, () for an already reviewed grasp, or evidence."""
    actions, starts = _grasp_state(records, step)
    if not starts:
        return None

    def measured(index):
        return openings(capture.records[index].get("state") or {})

    end = max(i for i, r in actions.items() if _moved(r))
    current = measured(end)
    joint_feedback = capture.records[end].get("joint_feedback", False)
    warnings = {arm: _warning(measured(start).get(arm), current.get(arm), joint_feedback)
                for arm, start in starts.items()}
    warnings.update(actions[end].summary.get("lift_warnings", {}))
    for arm in actions[end].summary.get("grasp_alerts") or {}:
        if arm in starts:
            warnings[arm] = warnings[arm] or "retention alert during motion"
    if not failed:
        starts = {arm: start for arm, start in starts.items() if warnings[arm]}
        if not starts:
            return None
    # A failed IK call can arrive after the slip. Do not replay an identical
    # interval, or keep warning about the same unchanged narrow grip.
    if all((old := _prior_review(reviewed, actions, arm, start, end)) and
           (old[0] == end or (not failed and old[1] == warnings[arm]))
           for arm, start in starts.items()):
        return ()

    first = min(starts.values())
    frames, outcomes = [], []
    for index, record in actions.items():
        if index < first:
            continue
        summary = record.summary
        reason = summary.get("ik_error") or summary.get("reason") or summary.get("blocked")
        if not _moved(record):
            outcome = "no motion"
        elif summary.get("blocked"):
            outcome = "blocked within pose tolerance" if summary.get("reached") is True else "blocked"
        elif summary.get("reached") is not None:
            outcome = "target reached" if summary["reached"] else "target missed"
        else:
            outcome = "executed"
        if reason and reason is not True:
            outcome += f" ({str(reason)[:110]})"
        if index in starts.values() or index in (end, step) or reason or summary.get("reached") is False:
            outcomes.append(f"step {index} {record.tool} {outcome}")
        if not _moved(record):
            continue
        info = capture.frame_info(index)
        for number, frame in enumerate(info, 1):
            frames.append(dict(step=index, sim_step=number, openings=dict(frame.get("openings") or {})))
        if not info:
            frames.append(dict(step=index, sim_step=None, openings=measured(index)))

    source = ("joint feedback, about 0.185 at closure" if joint_feedback
              else "rate-limited command feedback, near zero at closure")
    lines = [f"Grasp review. Measured opening is raw {source}. Verify retention visually."]
    for arm, start in starts.items():
        trail = []
        for index in [start - 1] + [i for i, r in actions.items() if i >= start and _moved(r)]:
            value = measured(index).get(arm)
            if value is not None:
                trail.append(f"step {index} {value:.3f}")
        if len(trail) > 7:
            trail = trail[:2] + ["..."] + trail[-4:]
        note = f" ({warnings[arm]} at step {end})" if warnings[arm] else ""
        trend = " -> ".join(trail) or "Opening unavailable"
        lines.append(f"{arm.capitalize()} close command at step {start}. {trend}{note}.")
    if len(outcomes) > 5:
        outcomes = outcomes[:3] + ["..."] + outcomes[-2:]
    lines.append(". ".join(outcomes))
    selected = _select(capture, frames, starts)
    sheet = views.review_sheet(selected, step=step)
    for arm, start in starts.items():
        reviewed[arm, start] = (end, warnings[arm])
    return first, end, selected, sheet, "\n".join(lines)
