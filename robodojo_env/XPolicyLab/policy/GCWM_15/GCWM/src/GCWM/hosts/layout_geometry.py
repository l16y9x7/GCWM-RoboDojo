"""Static support translations and calibrated head-camera scale for layout previews."""

from copy import deepcopy

import numpy as np

from . import robodojo_kinematics as kin
from . import robodojo_sight as sight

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


def shifted_scene(scene, support, delta_xy):
    """Copy the scene, translate one registered box in metres and check its straight sweep.

    Only registered static obstacles and table edges are checked. The baseline also
    reports initial overlaps. Neither this sweep nor a clear layout proves a robot
    can move the support, maintain contact or avoid unmodelled objects.
    """
    if not isinstance(support, str) or support not in scene.get("obstacles", {}):
        raise ValueError(f"unknown protected support {support!r}")
    trial = deepcopy(scene)
    obstacles = trial["obstacles"]
    box = obstacles[support]
    dx, dy = delta_xy
    delta = np.array([dx, dy, 0.], dtype=float)
    start = np.asarray(box["center"], dtype=float)
    end = start + delta
    half = _half(box)
    obstacles[support] = dict(box, center=end.tolist())
    # A convex tabletop contains the entire translation if it contains both footprints.
    blockers = []
    for axis, (low, high) in enumerate((kin.TABLE_X, kin.TABLE_Y)):
        if (min(start[axis], end[axis]) - half[axis] < low - _EPS_M
                or max(start[axis], end[axis]) + half[axis] > high + _EPS_M):
            blockers.append("table_edge")
            break
    for name, other in obstacles.items():
        if name != support and _intersects(start, delta, half, other):
            blockers.append(name)
    return trial, dict(clear=not blockers, blockers=blockers)


def world_payload(center, size, margin, tcp, rotation):
    """Fix all eight world-box corners in the gripper frame at this pose."""
    axes = rotation.T
    return dict(offset=(axes @ np.subtract(center, tcp)).tolist(),
                axes=axes.tolist(), size=list(size), margin=margin)


def attach_pickup(trial, pickup, rotation):
    """Attach the world box on the trial copy only, before the hand turns."""
    arm = pickup["arm"]
    if arm in trial["payloads"]:
        raise ValueError("The pickup arm already has a payload")
    source = trial["obstacles"].pop(pickup["name"])
    trial["payloads"][arm] = world_payload(
        source["center"], source["size"], source["margin"], pickup["xyz"], rotation,
    )


def head_resolution(box):
    """Project centred 1 cm spans along world X and Y at the unpadded top centre.

    In frame refers only to the centre, without testing occlusion or the whole box.
    """
    view = sight.head_view()
    top = np.asarray(box["center"], dtype=float).copy()
    top[2] += box["size"][2] / 2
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
