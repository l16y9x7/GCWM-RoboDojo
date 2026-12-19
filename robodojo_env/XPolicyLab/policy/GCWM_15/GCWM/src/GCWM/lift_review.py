"""One visual retention check at the first lift. No motion or release authorization."""

from __future__ import annotations

import math

import numpy as np

from . import views
from .gripper import closure_width_m
from .hosts import robodojo_kinematics as kin
from .hosts import robodojo_sight as sight


def _outline(rgb, radius, gap):
    # Compare the connected area at the pinch in a wrist-fixed image. Removing
    # the intensity shift tolerates moderate shading changes during a lift.
    patch = rgb[radius < max(4., gap * .18)]
    if not patch.size:
        return None
    colour = np.median(patch, axis=0)
    if colour.mean() < 35:
        return None
    delta = rgb - colour
    delta -= delta.mean(axis=2, keepdims=True)
    mask = (np.max(np.abs(delta), axis=2) < 24) & (rgb.mean(axis=2) > colour.mean() * .55)
    if mask.mean() > .45:
        return None  # Ambiguous foreground or similar background.
    mask = sight.largest_part(mask, gap_px=0)
    near = mask & (radius < gap * .55)
    far = mask & (radius > gap)
    if near.sum() < .4 * gap**2 or far.sum() < max(35, .02 * gap**2):
        return None
    return near, far


def _shift(before, after, width):
    # The pinching point and jaw span are fixed in the wrist camera frame.
    view = sight.wrist_view([0., 0., 0., 1., 0., 0., 0.])
    rows, cols, _ = view.project([[kin.TCP_OFFSET, dy, 0.] for dy in (0, width / 2)])
    half_span = abs(cols[1] - cols[0]) / 2
    if half_span < 10:
        return None
    yy, xx = np.indices(tuple(s // 2 for s in view.shape))
    radius = np.hypot(yy - rows[0] / 2, xx - cols[0] / 2)
    near, far, vectors = [], [], []
    for image in (before, after):
        rgb = np.asarray(views._rgb(image))
        if rgb.shape != (*view.shape, 3):
            return None
        outlines = _outline(rgb[::2, ::2].astype(np.float32), radius, half_span)
        if outlines is None:
            return None
        core, end = outlines
        near.append(core)
        far.append(end)
        vector = np.array([grid[end].mean() - grid[core].mean() for grid in (xx, yy)])
        if np.linalg.norm(vector) < .9 * half_span:
            return None  # No distinct far end, e.g. a compact or symmetric silhouette.
        vectors.append(vector)
    if (near[0] & near[1]).sum() < .70 * max(m.sum() for m in near):
        return None
    if (far[0] & far[1]).sum() > .35 * min(m.sum() for m in far):
        return None
    distance = 2 * float(np.linalg.norm(vectors[0] - vectors[1]))
    if distance >= max(12., .28 * half_span):
        return round(distance, 1)


def _straight_lift(capture, actions, arm, start, step):
    """First near-vertical lift in one grasp, from measured end-effector poses."""
    origin = None
    dz = 0.
    for index in actions:
        if index < start:
            continue
        pose = (capture.records[index].get("state") or {}).get(f"{arm}_ee_pose")
        if pose is None:
            return None
        pose = np.asarray(pose, dtype=float).reshape(-1)
        if pose.size != 7 or not np.isfinite(pose).all() or not math.isclose(
                np.linalg.norm(pose[3:]), 1., abs_tol=.01):
            return None
        rotation = kin.rot_from_quat(pose[3:])
        tcp = pose[:3] + rotation[:, 0] * kin.TCP_OFFSET
        if origin is None:
            origin, orientation = tcp, rotation
            continue
        dx, dy, dz = tcp - origin
        if (kin.rotation_error(orientation, rotation) > 5 or dz < -.005
                or math.hypot(dx, dy) > max(.012, dz) or (index < step and dz >= .012)):
            return None
    if dz < .012:
        return None
    return origin, orientation, tcp, rotation


def lift_warning(capture, actions, arm, start, step, initial, current):
    """Check a straight test lift once, using recorded poses and two existing RGBs."""
    if current is None or abs(initial - current) > .03:
        return None
    width = closure_width_m(initial, measured=capture.records[start].get("joint_feedback", False))
    if not width:
        return None
    poses = _straight_lift(capture, actions, arm, start, step)
    if poses is None:
        return None
    dz = poses[2][2] - poses[0][2]
    camera = f"cam_{arm}_wrist"
    first, last = (capture.snapshot(i).get(camera) for i in (start, step))
    if first is None or last is None:
        return None
    pixels = _shift(first, last, width)
    if pixels is not None:
        return (f"{arm} lift {dz * 1000:.1f} mm: far end shifted ~{pixels} px relative to the grip "
                "in the wrist image. Check for pivot or slip before carrying farther.")
