"""Identify separation from the contacted edge, independently of the TCP side."""

import numpy as np

from . import robodojo_kinematics as kin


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
    q = np.asarray(start[arm])
    for target in targets:
        end = np.asarray(target[arm])
        for joint in ((q + end) / 2, end):
            t = kin.fk(arm, joint)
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
        q = end
    return bool(np.all(previous > initial + 1e-6))
