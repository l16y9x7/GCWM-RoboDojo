"""Identify separation from the contacted edge, independently of the TCP side."""

import numpy as np

from ..gripper import joint_gap_mm
from . import robodojo_kinematics as kin


def _poses(arm, start, targets):
    q = np.asarray(start[arm])
    for target in targets:
        end = np.asarray(target[arm])
        yield kin.fk(arm, (q + end) / 2)
        yield kin.fk(arm, end)
        q = end


def _retracing(pose, poses, prior, tips, radius):
    """An inside contact may backtrack, but must not pass the original entry."""
    distance = np.linalg.norm(prior.delta)
    if distance <= kin.IK_POS_TOL_M:
        return False
    direction = np.r_[prior.delta / distance, 0.]
    start = kin.tcp(pose) - prior.origin
    initial = previous = start @ direction
    if (initial > distance + kin.IK_POS_TOL_M
            or np.linalg.norm(start - initial * direction) > kin.IK_POS_TOL_M):
        return False
    for t in poses:
        offset = kin.tcp(t) - prior.origin
        progress = offset @ direction
        if (progress > previous + 1e-6 or progress < -kin.IK_POS_TOL_M
                or np.linalg.norm(offset - progress * direction) > kin.IK_POS_TOL_M
                or kin.rotation_error(pose[:3, :3], t[:3, :3]) > kin.IK_ROT_TOL_DEG):
            return False
        # If the object did follow, a long reversal can hit the opposite wall.
        if np.any(np.abs(tips + (progress - distance) * direction) >= radius - kin.IK_POS_TOL_M):
            return False
        previous = progress
    return bool(previous < initial - 1e-6)


def withdrawing(arm, start, targets, span, box, *, joint_feedback, prior):
    """Follow the original outward face of each contacting finger throughout the path.

    A finger can push from *inside* the open jaws. An increasing TCP distance or a
    positive gap at the far end alone can therefore describe a pass through the box.
    """
    pose = kin.fk(arm, start[arm])
    centers, half = (v[4:] for v in kin._hand_boxes(span, joint_feedback=joint_feedback))
    center = np.array(box["center"], dtype=float)
    radius = np.asarray(box["size"]) / 2
    # Reconstruct the contact side at the start of the trial. Before remeasurement
    # the finger can be well inside (or even beyond) the old stationary box.
    reference = center.copy()
    if prior is not None:
        reference[:2] = prior.center + kin.tcp(pose)[:2] - prior.origin[:2]

    def sections(t):
        rotation = t[:3, :3].T
        return centers @ rotation + t[:3, 3], half @ np.abs(rotation)

    points, extent = sections(pose)
    offset = points - reference
    poses = _poses(arm, start, targets)
    # Inside a hollow object a closed fingertip moving *outward* can pull an
    # inner wall. The proxy cannot prove separation. Treat this as a trial
    # unless retracing that trial. Use distal centers, not padded overlap.
    tips = offset.reshape(2, -1, 3)[:, -1]
    if (joint_gap_mm(max(span)) <= 1000 * kin.IK_POS_TOL_M
            and np.all(np.abs(tips) < radius - kin.IK_POS_TOL_M)):
        return prior is not None and _retracing(pose, poses, prior, tips, radius)

    gaps = np.abs(offset) - extent - radius
    # Find the nearest horizontal face for each section at the object's height.
    distances = gaps.max(axis=1)
    active = distances <= kin.IK_POS_TOL_M
    if not active.any():
        # Retaining the contact flag after separation must not block another
        # outward step. A move back towards the edge still needs a new entry.
        active[distances.argmin()] = True
    rows = np.flatnonzero(active)
    axes = gaps[rows, :2].argmax(axis=1)
    sign = np.sign(offset[rows, axes])
    initial = previous = gaps[rows, axes]
    # A withdrawal cannot drive the opposite, previously clear finger into the part.
    free = np.repeat(~active.reshape(2, -1).any(axis=1), len(active) // 2)
    for t in poses:
        if kin.rotation_error(pose[:3, :3], t[:3, :3]) > kin.IK_ROT_TOL_DEG:
            return False
        points, extent = sections(t)
        separation = (sign * (points[rows, axes] - reference[axes])
                      - extent[rows, axes] - radius[axes])
        if np.any(separation < previous - 1e-6):
            return False
        if np.any(np.all(np.abs(points[free] - center) <= extent[free] + radius, axis=1)):
            return False
        previous = separation
    return bool(np.all(previous > initial + 1e-6))
