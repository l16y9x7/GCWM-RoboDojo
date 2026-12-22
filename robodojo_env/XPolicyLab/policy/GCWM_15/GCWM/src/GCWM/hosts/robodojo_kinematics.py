# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Kinematics of RoboDojo's two ARX-X5 arms, computed in the host: full pose, no RPC.

The simulator's own full-pose action path (``<arm>_ee_pose``) swings the arm when its IK
diverges, so the host solves IK itself.  The chain is the benchmark's URDF
(``Assets/Robots/x5/X5A.urdf``, joints ``joint1`` .. ``joint6``, ending at ``link6``), and each
arm's base pose was fitted to (joint angles, reported end-effector pose) pairs recorded in a
self-built simulation test scene: the
reported ``<arm>_ee_pose`` is exactly the pose of ``link6`` in the world (0.00 mm and 0.000
degrees of residual), with the bases on the table edge at x = -0.30 / +0.30, y = -0.45,
z = 0.765, turned 90 degrees about z.  The solution is commanded as joint angles.

Frames.  ``link6``'s x axis is the gripper's pointing direction (wrist to fingertips) and the
two fingers close along its y axis.  At the start both grippers point away from the robot
(+y in the world) with the fingers side by side (closing along world x).  :data:`TCP_OFFSET`
places the grasp point, between the fingertips, on the pointing axis.

Orientation for people: ``pitch`` is how far the pointing direction is below the horizontal
(0 level, 90 straight down), ``yaw`` its heading on the table (0 away from the robot, +90 to
the robot's left, i.e. world -x), ``roll`` the turn of the fingers about the pointing direction
(0 as at the start).  The rotation is ``Rz(90 + yaw) @ Ry(pitch) @ Rx(roll)``; pointing straight
down, ``yaw`` and ``roll`` both turn about the vertical, and :func:`angles` reports roll 0.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from ..gripper import MAX_GAP_MM, OFFICIAL_CLOSED_OFFSET_MM, OFFICIAL_CLOSED_SCALE_MM, joint_gap_mm
from ..robodojo import TCP_OFFSET as _TCP_OFFSET
from .robodojo_scene import payload_axes, solids, uses_local_geometry, validate_contact, world_size
from .robodojo_scene import update_scene as update_scene

ARMS = ("left", "right")

#: Joint origins (xyz, rpy) and axes of joint1 .. joint6 of X5A.urdf.
_CHAIN = (
    ((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
)
#: Joint limits the simulator enforces, measured (each joint alone driven to +-3 rad from the
#: start, examples/robodojo_joint_limits.py), with a small margin; X5A.urdf says +-10 (joint6
#: +-3.14), and an IK solution with joint5 at -pi stopped at -1.55.  joint5 stops at +-1.56,
#: joint3 at -0.04 and joint2 at -0.23 below the start (0); joint1, joint3 (up) and joint6 turned
#: the full 3 rad; joint2 and joint4 were stopped by the table / the arm itself before a limit
#: (joint4 reached -1.68 and +1.78 in other runs).
JOINT_LIMITS = (
    (-3.1, 3.1),
    (-0.2, 3.1),
    (0.0, 3.1),
    (-1.75, 1.75),
    (-1.52, 1.52),
    (-3.1, 3.1),
)
#: Fitted base of each arm: (x, y, z) and yaw about the world z axis.
BASES = {
    "left": ((-0.3, -0.45, 0.765), 1.5710982518),
    "right": ((0.3, -0.45, 0.765), 1.5710982518),
}
#: Table surface height (the arm bases stand on it).
TABLE_Z = 0.765
#: The table top's extent [x], [y] (RoboDojo's ``env_cfg/scene/default.yml``: a 1.4 x 1.1 m slab
#: centred at y = -0.05).  The arms stand on it at y = -0.45; an elbow folded back past its
#: near edge (y = -0.60) may go lower than the top.
TABLE_X = (-0.70, 0.70)
TABLE_Y = (-0.60, 0.50)
_EDGE_MARGIN = 0.03
#: The grasp point on link6's x axis, metres: the middle of the finger pads, which span 0.13 to
#: 0.155 (finger meshes); RoboDojo's own robot config calls it ``gripper_bias``.
TCP_OFFSET = _TCP_OFFSET
WRIST_RADIUS_M = .080
#: The fingertips, for the table check.
TIP_OFFSET = 0.158


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
    )


def _homogeneous(rot: np.ndarray, pos: Sequence[float]) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = pos
    return out


def urdf_origin(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    """URDF joint origin in metres and fixed-axis roll, pitch, yaw in radians."""
    roll, pitch, yaw = rpy
    return _homogeneous(_rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll), xyz)


def camera_transform(pos: Sequence[float], ori: Sequence[float]) -> np.ndarray:
    """RoboDojo camera config uses intrinsic XYZ in degrees (utils/rotations.py)."""
    x, y, z = map(math.radians, ori)
    return _homogeneous(_rot_x(x) @ _rot_y(y) @ _rot_z(z), pos)


_ORIGINS = tuple(urdf_origin(xyz, rpy) for xyz, rpy, _ in _CHAIN)
_AXES = tuple(np.asarray(axis) for _, _, axis in _CHAIN)
_BASE_T = {arm: _homogeneous(_rot_z(yaw), xyz) for arm, (xyz, yaw) in BASES.items()}


def _check_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")


def frames(arm: str, q: Sequence[float]) -> list[np.ndarray]:
    """World poses of each joint frame (after its rotation) and of link6, in chain order."""

    _check_arm(arm)
    if len(q) != 6:
        raise ValueError("an X5 arm has 6 joints")
    t = _BASE_T[arm]
    out = []
    for origin, axis, angle in zip(_ORIGINS, _AXES, q, strict=True):
        t = t @ origin @ _homogeneous(_axis_angle(axis, float(angle)), (0.0, 0.0, 0.0))
        out.append(t)
    return out


def fk(arm: str, q: Sequence[float]) -> np.ndarray:
    """World pose (4x4) of link6, the frame RoboDojo reports as ``<arm>_ee_pose``."""

    return frames(arm, q)[-1]


def tcp(pose: np.ndarray, offset: float = TCP_OFFSET) -> np.ndarray:
    """The grasp point of a link6 pose."""

    return pose[:3, 3] + pose[:3, 0] * offset


def quat_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
    """A rotation matrix as a unit quaternion [w, x, y, z] (w >= 0)."""

    m = rot
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    n = math.sqrt(sum(v * v for v in q))
    q = tuple(v / n for v in q)
    return q if q[0] >= 0 else tuple(-v for v in q)  # type: ignore[return-value]


def rot_from_quat(q: Sequence[float]) -> np.ndarray:
    """[w, x, y, z] to a rotation matrix."""

    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def orientation(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """The gripper rotation for (pitch, yaw, roll) in degrees (module docstring)."""

    return (
        _rot_z(math.radians(90.0 + yaw)) @ _rot_y(math.radians(pitch)) @ _rot_x(math.radians(roll))
    )


_VERTICAL = math.sin(math.radians(1.0))


def angles(rot: np.ndarray) -> tuple[float, float, float]:
    """(pitch, yaw, roll) in degrees of a gripper rotation; roll 0 when pointing straight down."""

    point = rot[:, 0]
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -point[2]))))
    horizontal = math.hypot(point[0], point[1])
    # within a degree of straight up or down, heading and roll turn about (almost) the same
    # axis and only their difference is well defined: report it as the heading, roll 0
    if horizontal < _VERTICAL:
        jaw = rot[:, 1]
        # with roll 0 the jaw axis is Rz(90 + yaw) applied to +y, i.e. (-cos yaw, -sin yaw, 0)
        yaw = math.degrees(math.atan2(-jaw[1], -jaw[0]))
        return pitch, _wrap(yaw), 0.0
    yaw = math.degrees(math.atan2(point[1], point[0])) - 90.0
    base = orientation(pitch, yaw, 0.0)
    rest = base.T @ rot  # a rotation about x by roll
    roll = math.degrees(math.atan2(rest[2, 1], rest[1, 1]))
    return pitch, _wrap(yaw), _wrap(roll)


def requested_orientation(current: np.ndarray, pitch, yaw, roll) -> tuple[np.ndarray, tuple]:
    """Resolve omitted angles against the starting wrist, preserving an exact KEEP."""
    requested = (pitch, yaw, roll)
    want = tuple(float(v) if v is not None else c for v, c in zip(requested, angles(current), strict=True))
    return (current if requested == (None, None, None) else orientation(*want)), want


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def rotation_error(a: np.ndarray, b: np.ndarray) -> float:
    """Angle in degrees between two rotations."""

    c = (np.trace(a.T @ b) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _rotvec(rot: np.ndarray) -> np.ndarray:
    c = (np.trace(rot) - 1.0) / 2.0
    angle = math.acos(max(-1.0, min(1.0, c)))
    if angle < 1e-9:
        return np.zeros(3)
    w = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    s = math.sin(angle)
    if s < 1e-6:  # angle near pi: take the axis from the symmetric part
        axis = np.sqrt(np.maximum(np.diag(rot) + 1.0, 0.0) / 2.0)
        axis = axis * np.sign(w + (w == 0))
        return axis / np.linalg.norm(axis) * angle
    return w / (2 * s) * angle


def jacobian(arm: str, q: Sequence[float], offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(6x6 world-frame geometric Jacobian of the point ``offset`` along link6's x, its pose)."""

    fr = frames(arm, q)
    end = fr[-1]
    point = end[:3, 3] + end[:3, 0] * offset
    jac = np.zeros((6, 6))
    for i, (t, axis) in enumerate(zip(fr, _AXES, strict=True)):
        a = t[:3, :3] @ axis
        jac[:3, i] = np.cross(a, point - t[:3, 3])
        jac[3:, i] = a
    return jac, end


@dataclass(frozen=True)
class IKResult:
    q: tuple[float, ...]
    pos_err_m: float
    rot_err_deg: float
    ok: bool
    collides: bool


def clearance_violations(arm: str, q: Sequence[float], offset: float = TCP_OFFSET) -> list[str]:
    """Parts of the arm below the table top and over its extent."""
    return _table_violations(frames(arm, q), offset)


def _table_violations(fr, offset):

    def over(p: np.ndarray) -> bool:
        return (
            TABLE_X[0] - _EDGE_MARGIN <= p[0] <= TABLE_X[1] + _EDGE_MARGIN
            and TABLE_Y[0] - _EDGE_MARGIN <= p[1] <= TABLE_Y[1] + _EDGE_MARGIN
        )

    bad = []
    for i, t in enumerate(fr[1:], start=2):  # joint1's frame is at the base
        if t[2, 3] < TABLE_Z + 0.015 and over(t[:3, 3]):
            bad.append(f"joint{i}")
    tip = fr[-1][:3, 3] + fr[-1][:3, 0] * max(offset, TIP_OFFSET)
    if tip[2] < TABLE_Z + 0.002 and over(tip):
        bad.append("fingertips")
    return bad


# X5A dimensions in the link6 frame (metres). The rail, camera and the
# tapered fingers move very differently. Enclose each section separately.
_HAND_MARGIN = 0.0015
_HAND_SECTIONS = ("wrist", "palm", "mount", "camera") + (
    "finger_base", "finger_middle", "finger_middle", "finger_tip", "finger_tip", "finger_tip",
) * 2


def _hand_boxes(span, *, joint_feedback=False):
    """Bound the entire observed-to-commanded stroke, including a stalled close."""
    low, high = sorted(span)
    if not 0. <= low <= high <= 1.:
        low, high = 0., 1.
    inside = joint_gap_mm(low) / 2000
    # Measured articulation and target both use the joint scale. A rate-limited
    # command can underreport a blocked jaw, so retain the fitted outer bound
    # unless the observation explicitly identifies joint feedback.
    outside = (joint_gap_mm(high) if joint_feedback else
               min(MAX_GAP_MM, OFFICIAL_CLOSED_OFFSET_MM + OFFICIAL_CLOSED_SCALE_MM * high)) / 2000
    boxes = [
        ((-.002, -.032, -.032), (.060, .032, .032)),  # wrist
        ((.058, -.088, -.032), (.085, .088, .032)),   # palm and rail
        ((.047, -.034, 0.), (.066, .034, .073)),      # mount
        ((.058, -.046, .040), (.089, .046, .070)),   # camera
    ]
    # Outward-rounded bounds of successive cross sections of the X5A
    # collision mesh. The last few millimetres matter when tips meet.
    for side in (-1, 1):
        for x0, x1, y0, y1, z in (
            (.071, .103, .006, .038, .031),
            (.103, .123, .003, .023, .026),
            (.123, .132, .002, .014, .018),
            (.132, .143, 0., .011, .015),
            (.143, .152, 0., .007, .011),
            (.152, .158, 0., .004, .008),
        ):
            a, b = sorted((side * (inside + y0), side * (outside + y1)))
            boxes.append(((x0, a, -z), (x1, b, z)))
    lo, hi = np.asarray(boxes).transpose(1, 0, 2)
    return (lo + hi) / 2, (hi - lo) / 2 + _HAND_MARGIN


def _arm_envelope(arm, chain):
    """Retain the original arm and wrist joint spheres up to link6."""
    points = [np.asarray(BASES[arm][0]), *(t[:3, 3] for t in chain)]
    centers, radii = [], []
    for i, (a, b) in enumerate(zip(points, points[1:])):
        radius = WRIST_RADIUS_M if i >= len(points) - 2 else 0.050
        n = max(1, math.ceil(float(np.linalg.norm(b - a)) / 0.025))
        centers.extend(np.linspace(a, b, n + 1))
        radii.extend([radius] * (n + 1))
    return np.asarray(centers), np.asarray(radii)


def _arm_hits_hand(arm, pose, boxes):
    points, radii = arm
    centers, half = boxes
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    gap = np.maximum(np.abs(local[:, None] - centers) - half, 0)
    return np.any(np.sum(gap * gap, axis=2) <= radii[:, None] ** 2)


def _hands_overlap(left, lb, right, rb):
    """Separating axis test. All boxes on a hand share its axes."""
    a, b = left[:3, :3].T, right[:3, :3].T
    axes = np.vstack((a, b, np.cross(a[:, None], b).reshape(-1, 3)))
    lc, lh = lb
    rc, rh = rb
    pa = (lc @ a + left[:3, 3]) @ axes.T
    pb = (rc @ b + right[:3, 3]) @ axes.T
    ra = lh @ np.abs(a @ axes.T)
    rb_proj = rh @ np.abs(b @ axes.T)
    return np.any(np.all(np.abs(pa[:, None] - pb) <= ra[:, None] + rb_proj + 1e-10, axis=2))


def _hand_hits_table(pose, boxes):
    centers, half = boxes
    world = centers @ pose[:3, :3].T + pose[:3, 3]
    extent = half @ np.abs(pose[:3, :3].T)
    lo, hi = world - extent, world + extent
    return np.any((lo[:, 2] <= TABLE_Z)
                  & (hi[:, 0] >= TABLE_X[0]) & (lo[:, 0] <= TABLE_X[1])
                  & (hi[:, 1] >= TABLE_Y[0]) & (lo[:, 1] <= TABLE_Y[1]))


def _clears_table_padding(pose, boxes, margin, end, curvature):
    """Keep every raw corner above the plane while stationary or lifting out."""
    centers, half = boxes
    raw = half - margin
    lowest = centers @ pose[2, :3] + pose[2, 3] - raw @ np.abs(pose[2, :3])
    if lowest.min() <= TABLE_Z + 1e-10:
        return False
    dz = end[2] - pose[2]
    rise = centers @ dz[:3] + dz[3] - raw @ np.abs(dz[:3])
    return bool(rise.min() >= curvature - 1e-12)


# Upper bound on distance from each joint axis to a point on the hand.
# Sum downstream link lengths plus the furthest padded hand corner.
_REACH = .19 + np.cumsum([0., *(np.linalg.norm(t[:3, 3]) for t in _ORIGINS[:0:-1])])[::-1]
SWEEP_RESOLUTION_M = .0005


def same_hold_sample(anchor, current):
    """Bound the whole empty hand's drift by one collision refinement interval."""
    return _REACH @ np.abs(np.subtract(anchor, current)) <= SWEEP_RESOLUTION_M
_CORNERS = np.array(list(product((-1., 1.), repeat=3)))


def _rising_from_table(arm, pose, q, step, boxes, travel):
    """Prove a near-vertical lift increases clearance over the first joint interval."""
    if not travel or pose[2, 3] > TABLE_Z + _REACH[-1]:
        return False  # Stationary or the entire hand is already clear.
    # A low finger just outside the table can sweep across its edge before
    # clearing it. Require the entire stroke above the infinite plane.
    centers, half = boxes
    low = centers @ pose[2, :3] + pose[2, 3] - half @ np.abs(pose[2, :3])
    if np.min(low) <= TABLE_Z:
        return False
    end = fk(arm, q + step)
    shift = tcp(end) - tcp(pose)
    if (shift[2] <= 0 or np.linalg.norm(shift[:2]) > min(IK_POS_TOL_M, shift[2])
            or rotation_error(pose[:3, :3], end[:3, :3]) > IK_ROT_TOL_DEG):
        return False
    # Along q + u*step each downstream link contributes at most its length
    # times the squared sum of upstream angular speeds to acceleration.
    # Hence |z''| <= travel * sum(|step|), and the minimum z' is at least
    # the mean rise minus half that bound. Test every corner of the full
    # padded jaw stroke, not just the TCP or the two endpoint heights.
    dz = end[2] - pose[2]
    rise = centers @ dz[:3] + dz[3] - half @ np.abs(dz[:3])
    return np.min(rise) > .5 * travel * np.abs(step).sum()


def _hand_path_issue(poses, boxes, q, delta, travel, protected=None, rising=()):
    # Bound all motion from the start of this interval. Subdivide only
    # where a swept box might hit, down to sub-millimetre uncertainty.
    padded = {a: (boxes[a][0], boxes[a][1] + travel[a]) for a in ARMS}
    reason = None
    for a in ARMS:
        if protected is not None and _hands_overlap(poses[a], padded[a], np.eye(4), protected):
            reason = f"{a} hand may intersect a protected object"
            if _hands_overlap(poses[a], boxes[a], np.eye(4), protected):
                return reason
        # For a proven lift the initial padded hand is the lowest envelope.
        # Still use the full travel bound against every other obstacle.
        if a not in rising and _hand_hits_table(poses[a], padded[a]):
            reason = f"{a} hand may intersect the table"
            if _hand_hits_table(poses[a], boxes[a]):
                return reason
    left, right = poses["left"], poses["right"]
    if _hands_overlap(left, padded["left"], right, padded["right"]):
        reason = "arms may come too close at the hands. Change the approach or expose more of the object"
        if _hands_overlap(left, boxes["left"], right, boxes["right"]):
            return reason
    if not reason or max(travel.values()) <= SWEEP_RESOLUTION_M:
        return reason
    half = {a: travel[a] / 2 for a in ARMS}
    step = {a: delta[a] / 2 for a in ARMS}
    issue = _hand_path_issue(poses, boxes, q, step, half, protected, rising)
    if issue:
        return issue
    mid = {a: q[a] + step[a] for a in ARMS}
    return _hand_path_issue({a: fk(a, mid[a]) for a in ARMS}, boxes, mid, step, half, protected, rising)


def _box_projections(left, lb, right, rb):
    """Separating axes, signed centre differences and projected half extents."""
    a, b = left[:3, :3].T, right[:3, :3].T
    axes = np.vstack((a, b, np.cross(a[:, None], b).reshape(-1, 3)))
    lengths = np.linalg.norm(axes, axis=1)
    valid = lengths > 1e-10
    axes = (axes[valid] / lengths[valid, None]).T
    lc, lh = lb
    rc, rh = rb
    delta = ((lc @ a + left[:3, 3]) @ axes)[:, None] - (rc @ b + right[:3, 3]) @ axes
    return axes, delta, (lh @ np.abs(a @ axes))[:, None], rh @ np.abs(b @ axes)


def _box_gaps(left, lb, right, rb):
    """Signed separating-axis gaps in metres, one per box pair (negative overlaps)."""
    _, delta, lh, rh = _box_projections(left, lb, right, rb)
    return np.max(np.abs(delta) - lh - rh, axis=2)


def clears_padding(pose, boxes, margin, obstacle, fixed, padding, *, end, curvature=0.):
    """Prove separation for every section already inside a padded envelope.

    Use a fixed separating axis of the *unexpanded* bodies. Every moving
    corner must stay outside or move away along it. Curvature bounds the
    difference between average and instantaneous speed on a joint step.
    """
    raw = boxes[0], boxes[1] - margin
    other = fixed[0], fixed[1] - padding
    axes, delta, lh, rh = _box_projections(pose, raw, obstacle, other)
    separation = np.abs(delta[:, 0]) - lh[:, 0] - rh[0]
    if np.any(separation.max(axis=1) <= 1e-10):
        return False
    change = end - pose
    projected = change[:3, :3].T @ axes
    drift = raw[0] @ projected + change[:3, 3] @ axes
    outward = np.sign(delta[:, 0]) * drift - raw[1] @ np.abs(projected)
    nearest = separation >= separation.max(axis=1, keepdims=True) - 1e-12
    return bool(np.all(np.any(nearest & (outward >= curvature - 1e-12), axis=1)))


def translation_interval(left, lb, right, rb, axis, *, epsilon=0.):
    """First and last overlap along left + t * axis for every fixed-orientation pair."""
    axes, delta, lh, rh = _box_projections(left, lb, right, rb)
    rate = axis @ axes
    fixed = np.abs(rate) < 1e-12
    radius = lh + rh + epsilon
    moving = np.where(fixed, 1., rate)
    first, last = (-radius - delta) / moving, (radius - delta) / moving
    enter = np.where(fixed, -np.inf, np.minimum(first, last)).max(axis=2)
    leave = np.where(fixed, np.inf, np.maximum(first, last)).min(axis=2)
    separate = (fixed & (np.abs(delta) > radius)).any(axis=2)
    return np.where(separate | (enter > leave), np.inf, enter), leave


def deeper_finger_overlap(arm, q, span, scene, axis, initial_depth, depth, tip_lead, *, joint_feedback):
    """Advisory only. Translate the padded fingers to the entry plane at fixed orientation.

    Stop the projection when the TCP reaches that plane. No seating depth is
    inferred and no contact permission is transferred to a longer stroke.
    """
    if (initial_depth >= 0 or depth >= tip_lead or not scene or not scene.get("obstacles")
            or arm not in scene.get("payloads", {})):
        return None
    sweep = _SceneSweep({"obstacles": scene["obstacles"]}, None, None, {})
    fingers = tuple(box[4:] for box in _hand_boxes(span, joint_feedback=joint_feedback))
    hand = fk(arm, q)

    def projection(pose, boxes):
        enter, _ = translation_interval(hand, fingers, pose, boxes, axis)
        hit = initial_depth + enter
        return np.where(hit <= depth, np.inf, hit)

    hit = projection(np.eye(4), sweep.fixed)
    for j, pieces in sweep.precise.items():
        hit[:, j] = np.min([projection(pose, boxes)[:, 0] for _, pose, boxes in pieces], axis=0)
    i, j = np.unravel_index(hit.argmin(), hit.shape)
    if hit[i, j] <= tip_lead:
        return dict(obstacle=sweep.names[j], projected_finger_overlap_depth_mm=round(float(hit[i, j]) * 1000, 2),
                    next_action="Only the requested depth was checked. If seating needs a deeper stroke, "
                                "preview its measured final depth before entry. Reconsider the grasp if blocked.")
    return None


def _link_gaps(envelope, pose, boxes):
    points, radii = envelope
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    centers, half = boxes
    delta = np.abs(local[:, None] - centers) - half
    gap = np.linalg.norm(np.maximum(delta, 0), axis=2) + np.minimum(delta.max(axis=2), 0)
    return (gap - radii[:, None]).min(axis=0)


def _links_clear_padding(arm, envelope, frame, solid, padding, q, step, travel):
    """Keep physical link radii. Only the obstacle's optional margin can be exited."""
    points, radii = envelope
    local = (points - frame[:3, 3]) @ frame[:3, :3] - solid[0][0]
    half = solid[1][0] - padding
    offsets = local - np.clip(local, -half, half)
    distances = np.linalg.norm(offsets, axis=1)
    if np.any(distances <= radii + 1e-10):
        return False
    if not travel:
        return True
    next_points, _ = _arm_envelope(arm, frames(arm, q + step))
    if len(next_points) != len(points):
        return False
    near = distances <= radii + travel + math.sqrt(3) * padding
    normal = offsets[near] / distances[near, None]
    shift = (next_points[near] - points[near]) @ frame[:3, :3]
    curvature = .5 * travel * np.abs(step).sum()
    return bool(np.all((normal * shift).sum(axis=1) >= curvature - 1e-12))


class SceneConflict(str):
    """Keep existing text errors usable and expose details to structured previews."""

    details: dict
    contact_candidate: dict | None = None


@dataclass(frozen=True)
class _SceneHit:
    arm: str
    body: str
    obstacle: str
    gap: float
    hand_index: int | None = None
    alternate: bool = False
    # API contact pair, which may differ from the displayed collision direction.
    contact: tuple[str, str, str] | None = None
    part: int | None = None


def _face_patch(pieces, anchor, normal):
    """Connected tiles on one exposed plane. Padding cannot bridge holes or steps."""
    _, frame, (_, half) = pieces[anchor]
    plane = normal @ frame[:3, 3] + half[0] @ np.abs(normal @ frame[:3, :3])
    remaining = set()
    for i, pose, (_, size) in pieces:
        axis = np.abs(normal @ pose[:3, :3])
        if axis.max() >= 1 - 1e-12 and abs(normal @ pose[:3, 3] + size[0] @ axis - plane) < 1e-9:
            remaining.add(i)
    remaining.discard(anchor)
    connected = {anchor}
    queue = [anchor]
    while queue and remaining:
        _, pose, box = pieces[queue.pop()]
        neighbors = {i for i in remaining if _box_gaps(pose, box, *pieces[i][1:])[0, 0] <= 1e-9}
        remaining.difference_update(neighbors)
        connected.update(neighbors)
        queue.extend(neighbors)
    return connected


class _SceneSweep:
    """Conservative joint sweep of registered boxes, including rotation about the TCP."""

    def __init__(self, scene, protected, contact, hands, *, lite_spans=None):
        self.scene = scene
        self.contact = contact
        self.contact_part = (contact or {}).get("part")
        self.closing_in_place = False
        self._patches = {}
        self.hands = hands
        self.lite_spans = lite_spans
        # Static obstacles already carry the caller's chosen margin. Use the
        # outward-rounded mesh bounds here, keeping travel, self and table guards.
        self.scene_hands = hands if lite_spans is None else {
            arm: (center, half - _HAND_MARGIN) for arm, (center, half) in hands.items()
        }
        obstacles = scene.get("obstacles", {})
        self.names = list(obstacles)
        self.registered = len(self.names)
        self.fixed = None
        self.precise = {}
        if obstacles:
            # Check both centre hypotheses against the very same joint sweep.
            # One physical object retains one name and the same contact window.
            boxes = list(obstacles.values())
            for name, box in obstacles.items():
                if "recheck_offset" in box:
                    center = np.add(box["center"], box["recheck_offset"])
                    boxes.append(dict(box, center=center))
                    self.names.append(name)
            half = []
            for j, obj in enumerate(boxes):
                if uses_local_geometry(obj):
                    # A local padding cube projects by at most sqrt(3) * margin
                    # along any world axis. Only use this envelope for culling.
                    half.append(world_size(obj) / 2 + math.sqrt(3) * obj["margin"] + 1e-9)
                    self.precise[j] = solids(obj)
                else:
                    half.append(np.asarray(obj["size"]) / 2 + obj["margin"])
            self.fixed = np.array([o["center"] for o in boxes]), np.array(half)
        self.protected = protected
        self.stationary = {}
        self.loads = {}
        self.load_frames = {}
        self.load_parts = {}
        self.reach = dict.fromkeys(ARMS, _REACH)
        for arm, obj in scene.get("payloads", {}).items():
            center = np.asarray(obj["offset"]) + [TCP_OFFSET, 0, 0]
            half = np.asarray(obj["size"]) / 2 + obj["margin"]
            if "parts" in obj:
                self.load_parts[arm] = solids(dict(obj, center=center))
                half = np.asarray(obj["size"]) / 2 + math.sqrt(3) * obj["margin"] + 1e-9
            if "axes" in obj:
                # Rotate about the load centre, never about the wrist or the TCP.
                axes = payload_axes(obj["axes"])
                frame = np.eye(4)
                frame[:3, :3], frame[:3, 3] = axes, center
                self.load_frames[arm] = frame
                self.loads[arm] = (np.zeros((1, 3)), half[None])
                radius = np.linalg.norm(center + (_CORNERS * half) @ axes.T, axis=1).max()
            else:
                self.loads[arm] = (center[None], half[None])
                radius = np.linalg.norm(np.abs(center) + half)
            self.reach[arm] = _REACH + max(0., radius - .19)

    def load_pose(self, arm, pose):
        """Map the corresponding self.loads box into world coordinates."""
        return pose @ self.load_frames[arm] if arm in self.load_frames else pose

    def load_solids(self, arm, pose):
        if arm in self.load_parts:
            return tuple((i, pose @ local, boxes) for i, local, boxes in self.load_parts[arm])
        return ((None, self.load_pose(arm, pose), self.loads[arm]),)

    def retain_load(self, anchor, start, end):
        """One inactive arm, one unchanged command, never an advancing waypoint."""
        arm, joints, grip = anchor
        if (arm not in self.loads or self.lite_spans[arm][1] != grip
                or not (np.array_equal(end[arm], joints) or np.array_equal(end[arm], start[arm]))):
            return
        # Keep the original reference through all live rechecks. Opposing
        # joint errors can cancel at the load. Refine the coarse travel bound
        # with corner displacement and the same curvature bound as a sweep.
        delta = np.abs(np.subtract(start[arm], joints))
        travel = self.reach[arm] @ delta
        held = self.load_solids(arm, fk(arm, joints))
        if travel > SWEEP_RESOLUTION_M:
            curvature = .5 * travel * delta.sum()
            actual = self.load_solids(arm, fk(arm, start[arm]))
            for (_, pose, (center, half)), (_, current, _) in zip(held, actual, strict=True):
                change = current - pose
                shift = (center + _CORNERS * half) @ change[:3, :3].T + change[:3, 3]
                if np.linalg.norm(shift, axis=1).max() + curvature > SWEEP_RESOLUTION_M:
                    return
        self.stationary[arm] = held

    def _existing_support(self, arm, piece, index, part):
        """Only this payload solid against the very same fixed solid at the anchor."""
        if arm not in self.stationary:
            return False
        name = self.names[index]
        obstacle = self.scene["obstacles"][name]
        if obstacle.get("memory_guard") or "recheck_offset" in obstacle:
            return False
        if self.contact and (self.contact["arm"] == arm or self.contact["obstacle"] == name):
            return False
        _, pose, boxes = self.stationary[arm][piece or 0]
        if index in self.precise:
            _, frame, solid = self.precise[index][part or 0]
        else:
            frame, solid = np.eye(4), tuple(v[index:index+1] for v in self.fixed)
        return _box_gaps(pose, boxes, frame, solid)[0, 0] <= 0

    def _same_patch(self, j, part, pose, boxes, gaps):
        """Extend an implicit Lite contact only at the original contact surface."""
        if (self.contact_part is None or "part" in self.contact or self.lite_spans is None
                or j >= self.registered):
            return False
        obstacle = self.scene["obstacles"][self.names[j]]
        if "recheck_offset" in obstacle or obstacle.get("memory_guard"):
            return False
        arm = self.contact["arm"]
        _, frame, solid = self.precise[j][self.contact_part]
        if gaps is not None:
            # An in-place squeeze can straddle a seam. Require a common tip
            # section on directly adjoining solids, never a chain of neighbors.
            if not self.closing_in_place:
                return False
            tips = np.flatnonzero(gaps <= 0)
            if any(_HAND_SECTIONS[i] != "finger_tip" for i in tips):
                return False
            raw = solids(obstacle, padded=False)
            return (_box_gaps(pose, boxes, frame, solid)[tips, 0].min() <= 0
                    and _box_gaps(*raw[self.contact_part][1:], *raw[part][1:])[0, 0] <= 1e-9)

        # A load can meet a support across multiple tiles. Require a separating
        # face for this load piece over the full swept interval, including
        # travel but excluding optional margins. Never permit deeper crossing.
        if _box_gaps(pose, boxes, frame, solid)[0, 0] > 0:
            return False
        axes = frame[:3, :3]
        delta = (pose[:3, 3] + pose[:3, :3] @ boxes[0][0] - frame[:3, 3]) @ axes
        half = boxes[1][0] - self.scene["payloads"][arm]["margin"]
        separation = np.abs(delta) - half @ np.abs(pose[:3, :3].T @ axes) - solid[1][0] + obstacle["margin"]
        axis = int(np.argmax(separation))
        if separation[axis] < -1e-9:
            return False
        face = (axis, np.sign(delta[axis]))
        if face not in self._patches:
            self._patches[face] = _face_patch(solids(obstacle, padded=False), self.contact_part,
                                              axes[:, axis] * face[1])
        return part in self._patches[face]

    def _hit(self, chain, links, travel, t, q=None, step=None):
        identity = np.eye(4)
        poses = {a: chain[a][-1] for a in ARMS}
        permit = self.contact if self.contact and t >= self.contact["start"] else None

        def allowed(a, body, name, part=None, *, index=None, pose=None, boxes=None, gaps=None):
            if not (permit and permit["arm"] == a and permit["body"] == body and permit["obstacle"] == name):
                return False
            if part is None:
                return True
            # Bind an unqualified declaration at the first *refined* contact.
            # Coarse swept envelopes may cover unrelated parts before arrival.
            if self.contact_part is None and max(travel.values()) <= SWEEP_RESOLUTION_M:
                self.contact_part = part
            return self.contact_part == part or (
                index is not None and self._same_patch(index, part, pose, boxes, gaps))

        def padded(a, boxes):
            return boxes[0], boxes[1] + travel[a]

        def end_pose(a, pose):
            if not travel[a]:
                return pose
            final = fk(a, q[a] + step[a])
            if pose is poses[a]:
                return final
            rotation = final[:3, :3] @ poses[a][:3, :3].T
            final[:3, 3] += rotation @ (pose[:3, 3] - poses[a][:3, 3])
            final[:3, :3] = rotation @ pose[:3, :3]
            return final

        def backing_off(a, j, idx, *, pose=None, boxes=None, margin=0., blocked=None):
            # Static objects only. No relaxation of bimanual/self-collision,
            # changing finger spans, or a new entry into a safety margin.
            if self.lite_spans is None:
                return False
            padding = self.scene["obstacles"][self.names[j]]["margin"]
            if not margin and not padding:
                return False
            if j in self.precise:
                _, frame, solid = self.precise[j][idx or 0]
            else:
                frame = identity
                solid = tuple(v[j:j+1] for v in self.fixed)
            if boxes is None:
                return _links_clear_padding(a, links[a], frame, solid, padding, q[a], step[a], travel[a])
            curvature = .5 * travel[a] * np.abs(step[a]).sum()
            moving = boxes if blocked is None else tuple(v[:len(blocked)][blocked] for v in boxes)
            return clears_padding(pose, moving, margin, frame, solid, padding,
                                  end=end_pose(a, pose), curvature=curvature)

        # The first four hand boxes cover the wrist, palm and camera. A finger
        # contact exception must never disable those, even at the endpoint.
        for a in ARMS:
            if self.fixed is None:
                continue
            arms = _link_gaps(links[a], identity, self.fixed) - travel[a]
            hand = padded(a, self.scene_hands[a])
            hands = _box_gaps(poses[a], hand, identity, self.fixed)
            indices = np.flatnonzero((arms <= 0) | (hands.min(axis=0) <= 0))
            for j in indices.tolist():
                name = self.names[j]
                if j in self.precise:
                    checks = ((idx, _link_gaps(links[a], frame, shape)[0] - travel[a],
                               _box_gaps(poses[a], hand, frame, shape)[:, 0])
                              for idx, frame, shape in self.precise[j])
                else:
                    checks = ((None, arms[j], hands[:, j]),)
                for idx, arm_gap, gaps in checks:
                    if arm_gap <= 0 and not backing_off(a, j, idx):
                        return _SceneHit(a, "arm", name, arm_gap, alternate=j >= self.registered, part=idx)
                    gap = gaps.min()
                    if gap <= 0:
                        pair = (a, "gripper", name) if gaps[:4].min() > 0 else None
                        if allowed(a, "gripper", name, idx, index=j, pose=poses[a], boxes=hand, gaps=gaps):
                            gaps = gaps[:4]
                            gap = gaps.min()
                            if gap > 0:
                                continue
                        if (self.lite_spans is not None and self.lite_spans[a][0] == self.lite_spans[a][1]
                                and backing_off(a, j, idx, pose=poses[a], boxes=self.scene_hands[a],
                                                blocked=gaps <= 0)):
                            continue
                        return _SceneHit(a, "gripper", name, gap, int(gaps.argmin()),
                                         alternate=j >= self.registered, contact=pair, part=idx)

        loads = {side: self.load_solids(side, poses[side]) for side in self.loads}
        for a, load_part, pose, boxes in (
                (side, *piece) for side in loads for piece in loads[side]):
            b = "right" if a == "left" else "left"
            load = padded(a, boxes)
            if not allowed(a, "payload", "table") and _hand_hits_table(pose, load):
                margin = self.scene["payloads"][a]["margin"]
                if not (self.lite_spans is not None and margin and
                        _clears_table_padding(pose, boxes, margin, end_pose(a, pose),
                                              .5 * travel[a] * np.abs(step[a]).sum())):
                    z = pose[2, 3] + pose[2, :3] @ load[0][0] - np.abs(pose[2, :3]) @ load[1][0]
                    return _SceneHit(a, "payload", "table", z - TABLE_Z,
                                     contact=(a, "payload", "table"))
            if self.fixed is not None:
                gaps = _box_gaps(pose, load, identity, self.fixed)[0]
                for j, (name, gap) in enumerate(zip(self.names, gaps, strict=True)):
                    if gap > 0:
                        continue
                    if j in self.precise:
                        checks = ((idx, _box_gaps(pose, load, frame, shape)[0, 0])
                                  for idx, frame, shape in self.precise[j])
                    else:
                        checks = ((None, gap),)
                    for idx, part_gap in checks:
                        if part_gap <= 0 and not allowed(a, "payload", name, idx, index=j, pose=pose, boxes=load):
                            if self._existing_support(a, load_part, j, idx):
                                continue
                            if backing_off(a, j, idx, pose=pose, boxes=boxes,
                                           margin=self.scene["payloads"][a]["margin"]):
                                continue
                            return _SceneHit(a, "payload", name, part_gap, alternate=j >= self.registered,
                                             contact=(a, "payload", name), part=idx)
            if self.protected is not None:
                gap = _box_gaps(pose, load, identity, self.protected).min()
                if gap <= 0:
                    return _SceneHit(a, "payload", "home avoid box", gap)
            gap = _link_gaps(links[b], pose, load)[0] - travel[b]
            if gap <= 0:
                return _SceneHit(a, "payload", b + " arm", gap)
            gaps = _box_gaps(pose, load, poses[b], padded(b, self.hands[b]))[0]
            gap = gaps.min()
            if gap <= 0:
                # Only the receiving fingers can touch a load. Derive the API
                # pair here, never by parsing a potentially user-defined name.
                fingers_only = gaps[:4].min() > 0
                pair = (b, "gripper", a + "_payload")
                if not fingers_only or not allowed(*pair, part=load_part):
                    return _SceneHit(a, "payload", b + " gripper", gap,
                                     contact=pair if fingers_only and b not in self.loads else None,
                                     part=load_part)
            if a == "left" and b in self.loads:
                for _, other_pose, other_load in loads[b]:
                    gap = _box_gaps(pose, load, other_pose, padded(b, other_load)).min()
                    if gap <= 0:
                        return _SceneHit(a, "payload", b + " payload", gap)
        return None

    def issue(self, chain, links, q, step, t0, t1):
        # Pad by an upper bound on each point's travel. Refine only suspect
        # intervals, so a narrow object cannot fall between sampled poses.
        travel = {a: float(self.reach[a] @ np.abs(step[a])) for a in ARMS}
        hit = self._hit(chain, links, travel, t0, q, step)
        if hit is None:
            return None
        if max(travel.values()) <= SWEEP_RESOLUTION_M:
            arm, body, name, gap = hit.arm, hit.body, hit.obstacle, hit.gap
            alternate = hit.alternate
            advice = " Recheck the measured boundary before moving." if alternate else ""
            reason = SceneConflict(f"{arm} {body} may intersect {name!r} "
                                   f"(padded clearance_mm={gap * 1000:.2f}, path_progress={t0:.4f}){advice}")
            reason.details = dict(arm=arm, body=body, obstacle=name,
                                  clearance_mm=round(float(gap * 1000), 3),
                                  path_progress=round(float(t0), 5))
            if hit.part is not None:
                reason.details["part"] = hit.part
            if alternate:
                reason.details["requires_remeasurement"] = True
            elif hit.contact and self.contact is None:
                # t0 is the conservative beginning of this blocked interval.
                # Keep its precision so the same preview can use the boundary.
                side, part, obstacle = hit.contact
                box = self.scene.get("obstacles", {}).get(obstacle, {})
                if "recheck_offset" not in box and not box.get("memory_guard"):
                    try:
                        candidate = dict(arm=side, body=part, obstacle=obstacle, start=float(t0))
                        if hit.part is not None:
                            candidate["part"] = hit.part
                        reason.contact_candidate = validate_contact(self.scene, candidate)
                    except ValueError:
                        # A synthetic scene may contain a box without a public contact name.
                        pass
            if body == "gripper":
                index = hit.hand_index
                pose = chain[arm][-1]
                centers, half = self.scene_hands[arm]
                # Full local span across this section, as tested. The
                # extra bound for motion within this interval is per side.
                width = 2 * (abs(centers[index, 1]) + half[index, 1])
                reason.details.update(
                    hand_section=_HAND_SECTIONS[index],
                    hand_section_width_mm=round(float(width * 1000), 3),
                    sweep_margin_mm=round(travel[arm] * 1000, 3),
                    tcp_xyz=tcp(pose).round(6).tolist(),
                    approach_axis=pose[:3, 0].round(6).tolist(),
                )
            return reason
        half = {a: step[a] / 2 for a in ARMS}
        tm = (t0 + t1) / 2
        issue = self.issue(chain, links, q, half, t0, tm)
        if issue:
            return issue
        mid = {a: q[a] + half[a] for a in ARMS}
        chain = {a: frames(a, mid[a]) for a in ARMS}
        links = {a: _arm_envelope(a, chain[a]) for a in ARMS}
        return self.issue(chain, links, mid, half, tm, t1)


def pair_path_issue(start: dict, end: dict, spans=None, *, avoid=(), scene=None,
                    contact=None, progress=(0., 1.), joint_feedback=False, retained=(),
                    contact_binding=None, lite_mode=False, stationary_load=None) -> str | None:
    """Check both arms along a joint segment, including the swept jaw openings."""
    protected = None
    if avoid:
        lo, hi = np.asarray(avoid, dtype=float).transpose(1, 0, 2)
        protected = ((lo + hi) / 2, (hi - lo) / 2)
    boxes = {a: _hand_boxes(spans[a] if spans is not None else (0., 1.),
                            joint_feedback=joint_feedback) for a in ARMS}
    # A planned command can span many waypoint sweeps and live rechecks.
    # Only this private, per-route dict persists. Never edit the request.
    contact = validate_contact(scene, contact)
    t0, t1 = progress
    if not 0 <= t0 <= t1 <= 1:
        raise ValueError("progress must be an ordered interval in [0, 1]")
    sweep = (_SceneSweep(scene, protected, contact, boxes, lite_spans=spans if lite_mode else None)
             if scene and (scene.get("obstacles") or scene.get("payloads")) else None)
    if sweep and contact and "part" not in contact:
        if contact_binding:
            # Keep the first implicit anchor distinct from a caller-selected part.
            sweep.contact_part = validate_contact(scene, {**contact, **contact_binding})["part"]
        if sweep.lite_spans is not None and contact["body"] == "gripper":
            arm = contact["arm"]
            before, after = spans[arm]
            # Include the final stationary sample after the jaws reach zero.
            closing = after < before or (after == 0 and bool(contact_binding))
            sweep.closing_in_place = closing and same_hold_sample(start[arm], end[arm])
    if sweep and sweep.lite_spans is not None and stationary_load is not None:
        sweep.retain_load(stationary_load, start, end)
    delta = {a: np.subtract(end[a], start[a]) for a in ARMS}
    n = max(1, math.ceil(max(float(np.max(np.abs(d))) for d in delta.values()) / 0.04))
    step = {a: delta[a] / n for a in ARMS}
    travel = {a: float(_REACH @ np.abs(step[a])) for a in ARMS}
    for i, t in enumerate(np.linspace(0., 1., n + 1)):
        q = {a: start[a] + t * delta[a] for a in ARMS}
        chain = {a: frames(a, q[a]) for a in ARMS}
        rising = []
        for a in ARMS:
            bad = _table_violations(chain[a], TCP_OFFSET)
            if (lite_mode and spans and spans[a][0] == spans[a][1] and (not bad or bad == ["fingertips"])
                    and (not travel[a] or i < n and a in retained)
                    and chain[a][-1][2, 3] <= TABLE_Z + _REACH[-1]
                    and _clears_table_padding(chain[a][-1], boxes[a], _HAND_MARGIN,
                                              fk(a, q[a] + step[a]) if travel[a] else chain[a][-1],
                                              .5 * travel[a] * np.abs(step[a]).sum())):
                rising.append(a)
                continue
            # A tilted pad may need the same proof even a little above
            # the tip-centre threshold, due to the swept-box resolution.
            if i == 0 and t0 == 0 and (not bad or bad == ["fingertips"]):
                if a in retained and _rising_from_table(a, chain[a][-1], q[a], step[a], boxes[a], travel[a]):
                    rising.append(a)
                    continue
                if bad:
                    return f"{a} arm may intersect the table. Preview a straight lift with KEEP before other moves."
            if bad:
                return f"{a} arm may intersect the table"
        left, right = (chain[a][-1] for a in ARMS)
        la, ra = (_arm_envelope(a, chain[a]) for a in ARMS)
        if protected is not None:
            for a, envelope in zip(ARMS, (la, ra), strict=True):
                if _arm_hits_hand(envelope, np.eye(4), protected):
                    return f"{a} arm may intersect a protected object"
        diff = la[0][:, None] - ra[0]
        if np.any(np.sum(diff * diff, axis=2) <= (la[1][:, None] + ra[1]) ** 2):
            return "arms may come too close at the links or wrists"
        if _arm_hits_hand(la, right, boxes["right"]) or _arm_hits_hand(ra, left, boxes["left"]):
            return "arms may come too close between a link and the other hand"
        if i < n:
            if sweep:
                issue = sweep.issue(chain, dict(left=la, right=ra), q, step,
                                    t0 + t * (t1 - t0), t0 + (i + 1) / n * (t1 - t0))
                if issue:
                    return issue
            issue = _hand_path_issue(dict(left=left, right=right), boxes, q, step, travel, protected, rising)
            if issue:
                return issue
    if sweep and contact_binding is not None and sweep.contact_part is not None:
        contact_binding["part"] = sweep.contact_part
    return None


IK_POS_TOL_M = 0.002
IK_ROT_TOL_DEG = 1.0


def solve(
    arm: str,
    target: np.ndarray,
    seed: Sequence[float],
    *,
    offset: float = TCP_OFFSET,
    rot_weight: float = 0.2,
    pos_tol: float = IK_POS_TOL_M,
    rot_tol_deg: float = IK_ROT_TOL_DEG,
    iterations: int = 150,
) -> IKResult:
    """Damped least squares from ``seed`` for a 4x4 target of the point ``offset`` along link6's x.

    ``rot_weight`` is metres per radian in the error: it only sets how the solver trades the two
    while it converges, and what it settles on when the pose is out of reach.
    """

    q = np.array(seed, dtype=float)
    lo = np.array([lim[0] for lim in JOINT_LIMITS])
    hi = np.array([lim[1] for lim in JOINT_LIMITS])
    damping = 0.02
    pos_err = rot_err = math.inf
    for _ in range(iterations):
        jac, end = jacobian(arm, q, offset)
        point = end[:3, 3] + end[:3, 0] * offset
        dp = target[:3, 3] - point
        dr = _rotvec(target[:3, :3] @ end[:3, :3].T)
        pos_err, rot_err = float(np.linalg.norm(dp)), math.degrees(float(np.linalg.norm(dr)))
        if pos_err < pos_tol * 0.25 and rot_err < rot_tol_deg * 0.25:
            break
        err = np.concatenate([dp, rot_weight * dr])
        j = jac.copy()
        j[3:] *= rot_weight
        step = j.T @ np.linalg.solve(j @ j.T + damping**2 * np.eye(6), err)
        norm = float(np.linalg.norm(step))
        if norm > 0.25:
            step *= 0.25 / norm
        q = np.clip(q + step, lo, hi)
    end = fk(arm, q)
    point = end[:3, 3] + end[:3, 0] * offset
    pos_err = float(np.linalg.norm(target[:3, 3] - point))
    rot_err = rotation_error(target[:3, :3], end[:3, :3])
    ok = pos_err <= pos_tol and rot_err <= rot_tol_deg
    return IKResult(
        tuple(float(v) for v in q), pos_err, rot_err, ok, bool(clearance_violations(arm, q, offset))
    )


def best_solution(
    arm: str,
    target: np.ndarray,
    current: Sequence[float],
    *,
    offset: float = TCP_OFFSET,
    extra_seeds: Sequence[Sequence[float]] = (),
    candidates: list[IKResult] | None = None,
    **kwargs,
) -> IKResult:
    """The solution nearest ``current`` that reaches the target and clears the table.

    Seeds: the current joints, the same with the wrist turned half a turn either way, the extra
    seeds given (the starting joints), and a few fixed perturbations of the current joints.  When
    no seed reaches the target, the closest miss is returned (``ok`` False).
    A motion planner can collect the already computed candidates to compare
    distinct paths to the same requested pose, without another search.
    """

    cur = np.array(current, dtype=float)
    seeds = [cur]
    for d in (math.pi, -math.pi):
        s = cur.copy()
        s[5] = s[5] + d
        if JOINT_LIMITS[5][0] <= s[5] <= JOINT_LIMITS[5][1]:
            seeds.append(s)
    seeds.extend(np.array(s, dtype=float) for s in extra_seeds)
    rng = np.random.default_rng(0)
    seeds.extend(cur + rng.normal(0.0, 0.6, size=6) for _ in range(6))
    good, misses = [], []
    for s in seeds:
        res = solve(arm, target, s, offset=offset, **kwargs)
        (good if res.ok and not res.collides else misses).append(res)
    if candidates is not None:
        candidates.extend(good)
        candidates.extend(misses)
    if good:
        weights = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.5])
        return min(good, key=lambda r: float(np.sum(weights * np.abs(np.array(r.q) - cur))))
    return min(misses, key=lambda r: (r.collides, r.pos_err_m + 0.1 * math.radians(r.rot_err_deg)))


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Rotation a fraction ``t`` of the way from ``a`` to ``b``."""

    rv = _rotvec(a.T @ b)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-9:
        return a.copy()
    return a @ _axis_angle(rv / angle, angle * t)


def line_path(
    arm: str,
    start_q: Sequence[float],
    target: np.ndarray,
    *,
    offset: float = TCP_OFFSET,
    step_m: float = 0.02,
    step_deg: float = 8.0,
) -> tuple[list[tuple[float, ...]], str | None]:
    """Joint waypoints that move the grasp point along a straight line to ``target``.

    Every waypoint is solved from the previous one, so the arm cannot jump between IK branches
    on the way; returns the waypoints and, when the line cannot be followed, why not.
    """

    start = fk(arm, start_q)
    p0 = start[:3, 3] + start[:3, 0] * offset
    dist = float(np.linalg.norm(target[:3, 3] - p0))
    turn = rotation_error(start[:3, :3], target[:3, :3])
    n = max(1, math.ceil(dist / step_m), math.ceil(turn / step_deg))
    q = tuple(float(v) for v in start_q)
    out = []
    for k in range(1, n + 1):
        t = k / n
        way = np.eye(4)
        way[:3, :3] = slerp(start[:3, :3], target[:3, :3], t)
        way[:3, 3] = p0 + (target[:3, 3] - p0) * t
        res = solve(arm, way, q, offset=offset)
        if not res.ok:
            return out, f"the line leaves the arm's reach {t * dist:.3f} m along it"
        if res.collides:
            return out, f"the line takes the arm into the table {t * dist:.3f} m along it"
        if max(abs(a - b) for a, b in zip(res.q, q, strict=True)) > 0.6:
            return out, "the line passes a singular pose (the wrist would flip)"
        q = res.q
        out.append(q)
    return out, None


__all__ = [
    "ARMS",
    "BASES",
    "IKResult",
    "JOINT_LIMITS",
    "TABLE_X",
    "TABLE_Y",
    "TABLE_Z",
    "TCP_OFFSET",
    "TIP_OFFSET",
    "angles",
    "best_solution",
    "camera_transform",
    "clearance_violations",
    "fk",
    "frames",
    "jacobian",
    "line_path",
    "pair_path_issue",
    "orientation",
    "quat_wxyz",
    "rot_from_quat",
    "rotation_error",
    "slerp",
    "solve",
    "tcp",
    "urdf_origin",
]
