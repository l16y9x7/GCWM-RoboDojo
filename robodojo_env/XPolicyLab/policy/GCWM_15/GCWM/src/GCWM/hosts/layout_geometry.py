"""Static support translations and calibrated head-camera scale for layout previews."""

from copy import deepcopy

import numpy as np

from . import robodojo_kinematics as kin
from . import robodojo_sight as sight
from .robodojo_scene import box_axes, solids, uses_local_geometry, world_size

_EPS_M = 1e-12  # Keep touching padded boxes in contact after floating-point translation.


def _half(box):
    return np.asarray(box["size"], dtype=float) / 2 + box["margin"]


def _intersects(start, delta, half, obstacle):
    """Clip the centre segment to the other box expanded by the moving half extents."""
    relative = np.subtract(start, obstacle["center"])
    bounds = half + _half(obstacle) + _EPS_M
    first, last = 0., 1.
    for distance, travel, limit in zip(relative, delta, bounds, strict=True):
        if abs(travel) <= _EPS_M:
            if abs(distance) > limit:
                return False
            continue
        t0, t1 = (-limit - distance) / travel, (limit - distance) / travel
        first, last = max(first, min(t0, t1)), min(last, max(t0, t1))
        if first > last:
            return False
    return True


def _swept_overlap(box, delta, obstacle, *, allow_departure=False):
    if not uses_local_geometry(box) and not uses_local_geometry(obstacle):
        if not _intersects(box["center"], delta, _half(box), obstacle):
            return False
        if not allow_departure:
            return True
    fixed = solids(obstacle)
    for _, pose, body in solids(box):
        for _, target, shape in fixed:
            enter, leave = kin.translation_interval(pose, body, target, shape, delta, epsilon=_EPS_M)
            if enter[0, 0] <= 1. and leave[0, 0] >= 0.:
                if allow_departure and enter[0, 0] <= 0.:
                    end = pose.copy()
                    end[:3, 3] += delta
                    if kin.clears_padding(pose, body, box["margin"], target, shape,
                                          obstacle["margin"], end=end):
                        continue
                return True
    return False


def support_envelope(scene, support):
    """Approximate view scale and center only. Never fill the gaps in a collision scene."""
    if isinstance(support, str):
        return scene["obstacles"][support]
    boxes = [scene["obstacles"][name] for name in support]
    half = np.array([world_size(b) for b in boxes]) / 2
    centers = np.array([b["center"] for b in boxes])
    low, high = (centers - half).min(axis=0), (centers + half).max(axis=0)
    return dict(center=((low + high) / 2).tolist(), size=(high - low).tolist())


def shifted_scene(scene, support, delta_xy, *, allow_departure=False):
    """Copy the scene, translate a rigid set of registered boxes and check its straight sweep.

    Only registered static obstacles and table edges are checked. The baseline also
    reports initial overlaps. Neither this sweep nor a clear layout proves a robot
    can move the support, maintain contact or avoid unmodelled objects.
    """
    names = support if isinstance(support, list) else [support]
    if not names or any(not isinstance(n, str) or n not in scene.get("obstacles", {}) for n in names):
        raise ValueError(f"unknown protected support {support!r}")
    trial = deepcopy(scene)
    obstacles = trial["obstacles"]
    dx, dy = delta_xy
    delta = np.array([dx, dy, 0.], dtype=float)
    moving = {name: obstacles[name] for name in names}
    blockers = []
    for box in moving.values():
        if _leaves_table(box, delta, allow_departure) and "table_edge" not in blockers:
            blockers.append("table_edge")
    for name, other in obstacles.items():
        if name not in moving and any(_swept_overlap(box, delta, other, allow_departure=allow_departure)
                                      for box in moving.values()):
            blockers.append(name)
    for name, box in moving.items():
        obstacles[name] = dict(box, center=np.add(box["center"], delta).tolist())
    return trial, dict(clear=not blockers, blockers=blockers)


def _leaves_table(box, delta, allow_departure=False):
    # A convex tabletop contains the entire translation if it contains both footprints.
    for _, pose, (_, half) in solids(box):
        origin = pose[:3, 3]
        tip = origin + delta
        projection = np.abs(pose[:3, :3])
        span = projection @ half[0]
        raw = projection @ (half[0] - box["margin"])
        for i, (low, high) in enumerate((kin.TABLE_X, kin.TABLE_Y)):
            if min(origin[i], tip[i]) - span[i] < low - _EPS_M:
                if not (allow_departure and delta[i] >= 0. and origin[i] - raw[i] >= low - _EPS_M):
                    return True
            if max(origin[i], tip[i]) + span[i] > high + _EPS_M:
                if not (allow_departure and delta[i] <= 0. and origin[i] + raw[i] <= high + _EPS_M):
                    return True
    return False


def world_payload(center, size, margin, tcp, rotation, *, source=None):
    """Transform the object frame once. Components stay in that frame on every handoff."""
    source = source or {}
    axes = rotation.T @ box_axes(source)
    payload = dict(offset=(rotation.T @ np.subtract(center, tcp)).tolist(),
                   axes=axes.tolist(), size=list(size), margin=margin)
    if "parts" in source:
        payload["parts"] = deepcopy(source["parts"])
    return payload


def attach_pickup(trial, pickup, rotation):
    """Attach the world box on the trial copy only, before the hand turns."""
    arm = pickup["arm"]
    if arm in trial["payloads"]:
        raise ValueError("The pickup arm already has a payload")
    source = trial["obstacles"].pop(pickup["name"])
    trial["payloads"][arm] = world_payload(
        source["center"], source["size"], source["margin"], pickup["xyz"], rotation, source=source,
    )


def head_resolution(box):
    """Project centred 1 cm spans along world X and Y at the unpadded top centre.

    In frame refers only to the centre, without testing occlusion or the whole box.
    """
    view = sight.head_view()
    top = np.asarray(box["center"], dtype=float).copy()
    top[2] += world_size(box)[2] / 2
    dx, dy = np.eye(3)[:2] * .005
    unavailable = dict(in_frame=False, px_per_cm=[None, None])
    if not np.isfinite(top).all() or top[2] >= view.pos[2]:
        return unavailable
    rows, cols, depth = view.project([top, top - dx, top + dx, top - dy, top + dy])
    if (not np.isfinite([rows, cols, depth]).all() or np.any(depth <= 1e-9)
            or not (0 <= rows[0] < view.shape[0] and 0 <= cols[0] < view.shape[1])):
        return unavailable
    spans = np.hypot(rows[2::2] - rows[1::2], cols[2::2] - cols[1::2])
    return dict(in_frame=True, px_per_cm=np.round(spans, 2).tolist())
