"""Reuse deterministic IK for read-only Lite previews, never a clearance verdict."""

from contextlib import contextmanager
from contextvars import ContextVar

from . import robodojo_kinematics as kin

_active = ContextVar("preview_ik", default=None)


@contextmanager
def solving(primitives, tool):
    memory = getattr(primitives, "_scene_memory", None)
    cache = None
    if (tool in ("preview_both", "preview_routes", "preview_transport")
            and getattr(memory, "lite_mode", False) is True):
        stamp = (memory.physical_epoch, memory.step)
        previous = getattr(primitives, "_preview_ik_cache", None)
        if not previous or previous[0] != stamp:
            previous = primitives._preview_ik_cache = (stamp, {})
        cache = previous[1]
    token = _active.set(cache)
    try:
        yield
    finally:
        _active.reset(token)


def _save(cache, key, value):
    if len(cache) >= 512:
        cache.pop(next(iter(cache)))
    cache[key] = value


def best(arm, target, current, seed, candidates=None):
    cache = _active.get()
    if cache is None:
        return kin.best_solution(arm, target, current, extra_seeds=[seed], candidates=candidates)
    # Collecting all loaded-arm branches may change the solver's stopping point.
    key = ("best", arm, tuple(current), target.tobytes(), tuple(seed), candidates is not None)
    if key not in cache:
        branches = [] if candidates is not None else None
        result = kin.best_solution(arm, target, current, extra_seeds=[seed], candidates=branches)
        _save(cache, key, (result, tuple(branches or ())))
    result, branches = cache[key]
    if candidates is not None:
        candidates.extend(branches)  # Frozen IKResult objects, caller-owned list.
    return result


def line(arm, start, goal):
    cache = _active.get()
    if cache is None:
        return kin.line_path(arm, start, goal)
    key = ("line", arm, tuple(start), goal.tobytes())
    if key not in cache:
        ways, issue = kin.line_path(arm, start, goal)
        _save(cache, key, (tuple(map(tuple, ways)), issue))
    ways, issue = cache[key]
    return list(ways), issue
