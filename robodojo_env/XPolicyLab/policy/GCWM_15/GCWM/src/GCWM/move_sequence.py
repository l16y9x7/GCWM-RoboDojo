"""Dispatch the exact paired moves selected by the caller, without a second planner."""

from copy import deepcopy

from .hosts.robodojo_scene import contact_fields, contact_start


def public_segments(robot, raw, route):
    """Snapshot validated coordinates, retaining public units, names and defaults."""
    public = []
    for leg, parsed in zip(raw, route, strict=True):
        spec = dict(leg)
        for arm in robot.ARMS:
            spec[arm] = {k: parsed[arm].get(k, v) for k, v in leg[arm].items()}
        public.append(deepcopy(spec))
    return public


def sequence(robot, segments, *, milestones, stop_if):
    """Validate command shapes up front. Route-preview limits do not apply here."""
    if not isinstance(segments, list | tuple) or not segments:
        raise ValueError("Supply a nonempty list of move_both commands.")
    if stop_if is not None and not callable(stop_if):
        raise ValueError("stop_if must be callable as stop_if(index, motion).")
    public = []
    for leg in segments:
        parsed, raw = robot._parse_route([leg])
        if leg.get("contact") is not None:
            contact_fields(leg["contact"])
            contact_start(leg["contact"])
        public.extend(public_segments(robot, raw, parsed))
    return run_moves(robot, public, milestones=milestones, stop_if=stop_if)


def run_moves(robot, segments, *, milestones=None, stop_if=None):
    """Run prepared public kwargs. Exceptions, including drop and terminal, propagate."""
    motions = []
    completed = 0
    stop = None
    for i, segment in enumerate(segments):
        r = robot.move_both(**segment, milestones=milestones)
        motions.append(r)
        if r.reached and not r.blocked:
            completed += 1
        if r.truncated:
            stop = "truncated"
        elif r.blocked or not r.reached:
            stop = r.reason or ("blocked" if r.blocked else "not reached")
        elif i + 1 < len(segments) and stop_if is not None and stop_if(i, r):
            stop = "stop_if"
        if stop is not None:
            break
    return dict(motion=motions[-1], motions=motions, completed_segments=completed,
                steps_used=sum(r.steps_used for r in motions), stop=stop)
