# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboDojo robot API for code policies.

Motion and grasping are this library's own (``hosts/robodojo_tools.py``): ``move_to`` solves a
full-pose IK in the host (``hosts/robodojo_kinematics.py``, the benchmark's URDF fitted to the
reported poses exactly) and moves the grasp point along a straight line, so a program can
orient the fingers for a grasp and bring an arm back to its starting pose. The robot can
also coordinate both arms, adjust its grip and hold still while physics advances. Perception is
``segment``, ``back_project`` and ``locate`` (an object's 3D extent from its mask).  Only what
a program cannot compose from the others is a primitive: pushing down on a point is a ``move_to`` past
the surface, a twist is a ``move_to`` with another ``roll``.  The calling convention is the
library's: a policy is an ordinary Python program that calls these methods and branches on
their typed return values.

RoboDojo reports no task success while the episode runs: its evaluation client judges the
scene when the episode is over.  So the robot has no ``done`` (``ABSENT_MEMBERS``; the
attribute raises rather than answering a constant False that a ``while not robo.done`` loop
would spin on), its ``State`` has no ``terminated`` and no result has a success-of-the-task
field.  The host reads the verdict from the backend when the episode is over.

:class:`RobodojoRobot` is the station's motion, gripper and state;
:class:`GCWM.robodojo_xpl_rgb.RobodojoOfficialColourRobot` builds on it with the
perception that RoboDojo's evaluation client allows (colour images only) and is the robot
the agent drives.  The docstrings are the model-facing documentation: the prompt is generated
from them (see :mod:`GCWM.prompt`), so keep them accurate.
"""

from __future__ import annotations

import math
import operator
import time
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Real
from types import SimpleNamespace
from typing import Any, ClassVar

from ._robot import RobotBase, motion_command
from .gripper import closure_width_m, joint_gap_mm, opening_for_gap
from .preview_search import receiver_clear, transfer_plan_hint

#: ``move_to`` has arrived when the grasp point is this close (metres) ...
MOVE_TOL_M = 0.01
MOVE_TOL_MM = 1000 * MOVE_TOL_M
#: ... and the gripper is turned less than this from the asked orientation (degrees).
MOVE_TOL_DEG = 5.0
#: The grasp point, between the finger pads, on the pointing axis: metres from the
#: end-effector link (RoboDojo's ``gripper_bias``).
TCP_OFFSET = 0.145
#: Minimum default action allowance for ``home``. Longer plans include settling time.
HOME_MAX_ACTIONS = 25
#: ``home`` stops once every joint is this close to its starting angle (radians).
HOME_TOL_RAD = 0.01


# ---------------------------------------------------------------------------
# Result types (returned to the policy; all fields are plain Python values)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmState:
    """One arm at a recorded step.

    tcp_pos: the grasp point [x, y, z] in the world frame, metres: the middle of
        the finger pads, 0.145 m out along the pointing direction from the
        end-effector link.  ``move_to`` drives this point.
    pitch / yaw / roll: the gripper's orientation, degrees (see the class
        docstring): ``pitch`` 0 points level and 90 straight down, ``yaw`` is
        the heading of the pointing direction on the table (0 away from the
        robot, +90 towards the robot's left), ``roll`` the turn of the fingers
        about the pointing direction (0 as at the start).  Pointing straight
        down, ``yaw`` alone says how the fingers lie and ``roll`` reads 0.
    eef_pos: position of the end-effector link (the wrist flange), metres.
    eef_quat: end-effector orientation as a unit quaternion [w, x, y, z].
    gripper: raw opening feedback (0..1). Its zero depends on the backend.
        Use gap_mm to request clearance and Gripper.width_m after closure.
        (Gripper COMMANDS use the opposite sign convention: see ``set_gripper``.)
    joints: the six arm joint angles, radians (the last turns the fingers about
        the pointing direction).
    """

    tcp_pos: tuple[float, float, float]
    pitch: float
    yaw: float
    roll: float
    eef_pos: tuple[float, float, float]
    eef_quat: tuple[float, float, float, float]
    gripper: float
    joints: tuple[float, ...]


@dataclass(frozen=True)
class State:
    """Snapshot of both arms at one recorded step.

    step: index of the recorded step (0 = initial scene).  A new step is
        recorded after every motion call.
    task: the task instruction given by the benchmark (authoritative).
    left / right: the two arms (``state.arm("left")`` picks one by name).
    truncated: the episode has ended and no further motion is possible.
    """

    step: int
    task: str
    left: ArmState
    right: ArmState
    truncated: bool

    @property
    def frame_step(self) -> int:
        """Index to pass as step= to camera and measurement calls."""
        return self.step

    def arm(self, name: str) -> ArmState:
        if name == "left":
            return self.left
        if name == "right":
            return self.right
        raise ValueError("arm must be 'left' or 'right'")


@dataclass(frozen=True)
class Move:
    """Outcome of ``move_to``.

    target_xyz: the requested grasp-point position.
    start_xyz / final_xyz: where the grasp point was before and after.
    dist_to_target_m: distance from ``final_xyz`` to ``target_xyz``.
    orientation_error_deg: how far the final orientation is from the one asked
        (the angles passed, the others as they were).
    pitch / yaw / roll: the orientation the gripper ended with, degrees.
    reached: measured pose within both requested tolerances (default 10 mm and 5 degrees).
    path: ``"line"`` (the grasp point moved along a straight line),
        ``"joint"`` (the joints swung straight to the solution) or None
        (nothing moved).
    ik_error: why the requested pose could not be planned, or None.
    note: describes a nearby IK solution when used.
    blocked / reason: a rejected or stalled motion and the reason for stopping.
        A predicted miss beyond either tolerance costs zero actions.
    steps_used: native actions consumed.
    truncated: the episode has ended.
    """

    arm: str
    target_xyz: tuple[float, float, float]
    start_xyz: tuple[float, float, float]
    final_xyz: tuple[float, float, float]
    dist_to_target_m: float
    orientation_error_deg: float
    pitch: float
    yaw: float
    roll: float
    reached: bool
    path: str | None
    ik_error: str | None
    note: str | None
    blocked: bool
    steps_used: int
    truncated: bool
    reason: str | None = None
    collision: dict | None = None

    @property
    def tcp_reached(self) -> bool:
        """Pad midpoint and wrist pose reached. This says nothing about the object."""
        return self.reached


@dataclass(frozen=True)
class Home:
    """Outcome of ``home``.

    arm: ``"left"``, ``"right"`` or ``"both"``, as requested.
    reached: every joint of the returned arm(s) ended within 0.01 rad of the
        angle it had when the episode started.
    max_joint_error_rad: the largest difference that remains.
    steps_used: native actions consumed.
    truncated: the episode has ended.
    blocked / reason: a rejected or stalled return and the reason for stopping.
    """

    arm: str
    reached: bool
    max_joint_error_rad: float
    steps_used: int
    truncated: bool
    blocked: bool = False
    reason: str | None = None
    collision: dict | None = None


@dataclass(frozen=True)
class Gripper:
    """Outcome of ``set_gripper``.

    commanded: ``"closed"`` or ``"open"``.
    opening: raw opening feedback (0..1).
    holding: True suggests contact after closing. None means uncertain.
        False denotes an opening command.
    width_m: estimated contact span when measurable, otherwise None.
    steps_used: native actions consumed.
    step: native actions executed so far, if reported.
    truncated: the episode has ended.
    blocked: execution reported an obstruction or interruption of this command
        (the whole pair for a synchronized command). Independent of holding.
    """

    arm: str
    commanded: str
    opening: float
    holding: bool | None
    width_m: float | None
    steps_used: int
    step: int | None
    truncated: bool
    blocked: bool = False

    @property
    def total_sim_steps(self) -> int | None:
        """Cumulative native actions. The legacy step attribute has the same value."""
        return self.step

    def __repr__(self) -> str:
        # Also applies inside a DualMove. This number cannot index a camera frame.
        return (f"Gripper(arm={self.arm!r}, commanded={self.commanded!r}, opening={self.opening!r}, "
                f"holding={self.holding!r}, width_m={self.width_m!r}, steps_used={self.steps_used!r}, "
                f"total_sim_steps={self.total_sim_steps!r}, truncated={self.truncated!r}"
                f"{', blocked=True' if self.blocked else ''})")


@dataclass(frozen=True)
class DualMove:
    """One paired action. Both sides share the same steps_used, counted once.

    A refused plan has zero steps, a reason and no side results. After motion,
    inspect both sides even if one stopped early. Reached describes execution.
    Check actual grasp, release and clearance in the returned views.
    """

    left: Move | Gripper | None
    right: Move | Gripper | None
    reached: bool
    blocked: bool
    steps_used: int
    truncated: bool
    reason: str | None
    collision: dict | None = None

    @property
    def tcp_reached(self) -> bool | None:
        """Check only requested arm poses. None when there are no pose results."""
        poses = [side for side in (self.left, self.right) if isinstance(side, Move)]
        return all(side.tcp_reached for side in poses) if poses else None


class _PreviewResult(dict):
    """Keep joint vectors available for calculations and JSON, out of routine prints."""

    def __repr__(self) -> str:
        return repr({key: value for key, value in self.items() if key != "final_joints"})


@dataclass(frozen=True)
class Segment:
    """Outcome of ``segment``.

    found: SAM3 produced a mask scoring at least ``min_score``.
    centroid: (row, col) of the mask centroid (mean of the mask pixels, floored),
        or None.  Pass exactly this pixel, with the same camera, to
        ``back_project``.
    area_px: number of mask pixels (0 when not found).
    score: SAM3 confidence in [0, 1], None when not found.
    box: mask bounding box as reported by SAM3, or None.
    """

    found: bool
    centroid: tuple[int, int] | None
    area_px: int
    score: float | None
    box: Any
    camera: str


@dataclass(frozen=True)
class WorldPoint:
    """Outcome of ``back_project``: the surface point seen at one pixel.

    xyz: world [x, y, z], metres.  It is a visible SURFACE point (the top of
        an object as the camera sees it), not the object's centre.
    depth_m: distance of that point along the camera's optical axis.
    """

    pixel: tuple[int, int]
    xyz: tuple[float, float, float]
    depth_m: float
    camera: str


@dataclass(frozen=True)
class ObjectPose:
    """Outcome of ``locate``: an object measured from its mask.

    found: SAM3 produced a mask scoring at least ``min_score``.
    center_xyz: [x, y, z] of the middle of the smallest rectangle around the
        object's footprint, at half its height above the table, metres.  A
        handle, a spout or a tail is part of the footprint and moves the
        middle away from the body's.  None when no 3D measurement was
        possible (see ``note``).
    top_z: height of the object's top surface (the highest points seen).
    height_m: ``top_z`` above the table surface (0.765 m).
    length_m / width_m: the long and the short side of the smallest rectangle
        around the footprint.
    long_axis_deg: direction of the long side on the table, degrees from +x
        (-90 .. 90); of a square, one of its sides.
    score: SAM3 confidence.
    centroid: (row, col) of the mask in the image, as ``Segment.centroid``.
    bbox: visible mask bounds (x0, y0, x1, y1) in original camera pixels,
        usable as image[y0:y1, x0:x1], or None without a mask.
    area_px: mask pixels.
    camera: the camera measured from.
    note: why there is no 3D measurement (a flat object), else None.

    The camera sees the top and the near side.  The far side of an object that
    is round about an upright axis (a cylinder) is filled in from the arc
    that is seen; the far side of anything else, and what other things or the
    robot's own gripper hide, is not measured, so such a footprint can be
    shorter than the object.  A held object is usually not found from the head
    camera.
    """

    found: bool
    center_xyz: tuple[float, float, float] | None
    top_z: float | None
    height_m: float | None
    length_m: float | None
    width_m: float | None
    long_axis_deg: float | None
    score: float | None
    centroid: tuple[int, int] | None
    area_px: int
    camera: str
    note: str | None
    bbox: tuple[int, int, int, int] | None = field(default=None, kw_only=True)


STATEFUL_TOOLS = frozenset({"move_pose", "move_both", "grip", "home", "wait", "insert"})


def _floats(value: Any, n: int, name: str) -> tuple[float, ...]:
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be {n} numbers, got {value!r}") from exc
    if len(vals) != n or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} must be {n} finite numbers, got {value!r}")
    return vals


def _tuple3(value: Any) -> tuple[float, float, float]:
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        vals = ()
    if len(vals) != 3:
        return (math.nan, math.nan, math.nan)
    return vals  # type: ignore[return-value]


def _arm(name: Any) -> str:
    if name not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {name!r}")
    return str(name)


def _camera(name: Any, cameras: tuple[str, ...]) -> str:
    if name not in cameras:
        raise ValueError(f"camera must be one of {cameras}, got {name!r}")
    return str(name)


def _command(value: Any, *, allow_keep: bool) -> int:
    """A gripper command: 1 closes, -1 opens, 0 keeps during a move."""
    allowed = (-1, 0, 1) if allow_keep else (-1, 1)
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if number not in allowed:
        words = "1 (close), -1 (open) or 0 (keep)" if allow_keep else "1 (close) or -1 (open)"
        raise ValueError(f"gripper must be {words}, got {value!r}")
    return int(number)


def _speed(value) -> float:
    try:
        speed = float(value)
    except (TypeError, ValueError):
        speed = math.nan
    if isinstance(value, bool) or not 0.05 <= speed <= 1:
        raise ValueError("speed must be a fraction from 0.05 to 1")
    return speed


def _wait_steps(value) -> int:
    try:
        n = operator.index(value)
    except TypeError:
        n = 0
    if isinstance(value, bool) or n < 1:
        raise ValueError("steps must be a positive integer")
    return n


def _move_tolerances(
    position_tol_mm=MOVE_TOL_MM, angle_tol_deg=MOVE_TOL_DEG,
) -> tuple[float, float]:
    """Validate per-pose arrival limits for both the public API and the host."""

    def checked(name, value, maximum):
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= maximum:
            raise ValueError(f"{name} must be a number in (0, {maximum:g}]")
        return float(value)

    return (
        checked("position_tol_mm", position_tol_mm, MOVE_TOL_MM),
        checked("angle_tol_deg", angle_tol_deg, MOVE_TOL_DEG),
    )


def _move_args(xyz, gripper=0, pitch=None, yaw=None, roll=None, path="auto", *,
               speed=1.0, opening=None, entry_gap_mm=None, gap_mm=None, grasp=None, pick=None,
               position_tol_mm=MOVE_TOL_MM, angle_tol_deg=MOVE_TOL_DEG, _lite=False) -> dict:
    if path not in ("auto", "line", "joint"):
        raise ValueError(f"path must be 'auto', 'line' or 'joint', got {path!r}")
    spec = {"xyz": list(_floats(xyz, 3, "xyz")), "path": path,
            "gripper": _command(gripper, allow_keep=True)}
    if grasp is not None:
        from .grasp_geometry import normalize_grasp

        if spec["gripper"] == 1 and not _lite:
            raise ValueError("Enter with the jaws open. Check the grasp before closing in place.")
        spec["grasp"] = normalize_grasp(grasp)
    if pick is not None:
        from .pick_planning import normalize_pick

        spec["pick"] = normalize_pick(pick)
    # Only ordinary moves have phase-aware timing. Insert keeps its own
    # numeric speed and contact corridor.
    if not (isinstance(speed, str) and speed == "auto"):
        speed = _speed(speed)
    if speed != 1.0:
        spec["speed"] = speed
    position_tol_mm, angle_tol_deg = _move_tolerances(position_tol_mm, angle_tol_deg)
    if position_tol_mm != MOVE_TOL_MM:
        spec["position_tol_mm"] = position_tol_mm
    if angle_tol_deg != MOVE_TOL_DEG:
        spec["angle_tol_deg"] = angle_tol_deg
    if opening is not None or entry_gap_mm is not None or gap_mm is not None:
        spec.update(_grip_args(gripper, opening, entry_gap_mm=entry_gap_mm, gap_mm=gap_mm))
    for name, value in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
        angle = _angle(value, name)
        if angle is not None:
            spec[name] = angle
    return spec


def _grip_args(gripper, opening=None, *, entry_gap_mm=None, gap_mm=None) -> dict:
    if entry_gap_mm is not None and gap_mm is not None:
        raise ValueError("Specify entry_gap_mm or legacy gap_mm, not both")
    command = _command(gripper, allow_keep=False)
    spec = {"gripper": command}
    if entry_gap_mm is not None or gap_mm is not None:
        field = "entry_gap_mm" if entry_gap_mm is not None else "gap_mm"
        if opening is not None or command != -1:
            raise ValueError(f"Use {field} with robo.OPEN and omit opening")
        opening = opening_for_gap(entry_gap_mm if entry_gap_mm is not None else gap_mm, field=field)
    if opening is not None:
        try:
            fraction = float(opening)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"opening must be a number in (0, 1], got {opening!r}") from exc
        if isinstance(opening, bool) or command != -1 or not 0.0 < fraction <= 1.0:
            raise ValueError("opening goes with robo.OPEN and must be in (0, 1]")
        spec["opening"] = fraction
    return spec


def _home_args(arm, avoid):
    if arm not in ("left", "right", "both"):
        raise ValueError(f"arm must be 'left', 'right' or 'both', got {arm!r}")
    boxes = []
    for box in (() if avoid is None else avoid):
        try:
            lo, hi = (_floats(point, 3, "box corner") for point in box)
        except (TypeError, ValueError) as exc:
            raise ValueError("avoid must contain (min_xyz, max_xyz) pairs") from exc
        if any(a >= b for a, b in zip(lo, hi)):
            raise ValueError("each lower box coordinate must be below its upper coordinate")
        boxes.append([list(lo), list(hi)])
    return {"arm": arm, **({"avoid": boxes} if boxes else {})}


def _side_args(arm, spec, *, lite=False) -> dict:
    if not isinstance(spec, dict):
        raise ValueError(f"{arm} must be a dict with xyz or gripper")
    if set(spec) == {"hold"} and spec["hold"] is True:
        return {"hold": True}
    if set(spec) == {"gripper"} and isinstance(spec["gripper"], Real) and spec["gripper"] == 0:
        from .scene_catalog import SceneInputError

        raise SceneInputError(f"Use {arm}=dict(hold=True) for a stationary arm. KEEP needs xyz.")
    try:
        return _move_args(_lite=lite, **spec) if "xyz" in spec else _grip_args(**spec)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {arm} command: {exc}") from exc


def _scalar(value: Any, default: float = 0.0) -> float:
    """First element of a possibly nested one-value sequence (``[0.97]``, a numpy array)."""
    for _ in range(4):
        if value is None or isinstance(value, (int, float)):
            break
        try:
            value = next(iter(value))
        except (TypeError, StopIteration):
            break
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _sequence(value: Any) -> tuple[float, ...]:
    """A list or numpy array as a tuple of floats; ``()`` when it is neither."""
    if value is None:
        return ()
    try:
        return tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return ()


def _rotation(quat: Sequence[float]) -> list[list[float]]:
    """[w, x, y, z] to a 3x3 rotation (rows)."""
    w, x, y, z = (float(v) for v in quat)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def gripper_angles(quat: Sequence[float]) -> tuple[float, float, float]:
    """(pitch, yaw, roll) in degrees of an end-effector quaternion [w, x, y, z].

    The end-effector link's x axis is the pointing direction and its y axis the
    line the fingers close along; the orientation is ``Rz(90 + yaw) Ry(pitch)
    Rx(roll)`` (the starting pose is 0, 0, 0: pointing away from the robot,
    level, fingers side by side).  Within a degree of straight down, yaw and
    roll turn about the same axis: yaw carries their difference, roll reads 0.
    """
    r = _rotation(quat)
    point = (r[0][0], r[1][0], r[2][0])
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -point[2]))))
    if math.hypot(point[0], point[1]) < math.sin(math.radians(1.0)):  # within 1 degree
        jaw = (r[0][1], r[1][1])
        return pitch, _wrap(math.degrees(math.atan2(-jaw[1], -jaw[0]))), 0.0
    yaw = math.degrees(math.atan2(point[1], point[0])) - 90.0
    a, p = math.radians(90.0 + yaw), math.radians(pitch)
    ca, sa, cp, sp = math.cos(a), math.sin(a), math.cos(p), math.sin(p)
    base = [[ca * cp, -sa, ca * sp], [sa * cp, ca, sa * sp], [-sp, 0.0, cp]]  # Rz(a) Ry(p)
    # rest = base^T r is a rotation about x by roll: read it off its (2,1) and (1,1) entries
    r21 = sum(base[k][2] * r[k][1] for k in range(3))
    r11 = sum(base[k][1] * r[k][1] for k in range(3))
    return pitch, _wrap(yaw), _wrap(math.degrees(math.atan2(r21, r11)))


def _arm_state(raw: dict[str, Any], name: str) -> ArmState:
    pose = _sequence(raw.get(f"{name}_ee_pose"))
    if len(pose) != 7:
        pose = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    r = _rotation(pose[3:])
    tcp = tuple(pose[i] + r[i][0] * TCP_OFFSET for i in range(3))
    pitch, yaw, roll = gripper_angles(pose[3:])
    return ArmState(
        tcp_pos=tcp,  # type: ignore[arg-type]
        pitch=round(pitch, 2),
        yaw=round(yaw, 2),
        roll=round(roll, 2),
        eef_pos=pose[:3],  # type: ignore[arg-type]
        eef_quat=pose[3:],  # type: ignore[arg-type]
        gripper=_scalar(raw.get(f"{name}_ee_joint_state")),
        joints=_sequence(raw.get(f"{name}_arm_joint_state")),
    )


def _angle(value: Any, name: str) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number of degrees or None, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


# ---------------------------------------------------------------------------
# The robot
# ---------------------------------------------------------------------------


class RobodojoRobot(RobotBase):
    """The RoboDojo dual-arm station: two 6-DoF ARX-X5 arms with parallel grippers at a table.

    World frame: x runs across the table (the LEFT arm is at negative x and
    appears on the LEFT of the head image), y points away from the robot
    towards the far edge of the table, z is up; metres.  Orientations are unit
    quaternions ordered [w, x, y, z].  The arms are ``"left"`` and ``"right"``
    (``robo.LEFT`` / ``robo.RIGHT``). Use ``move_both`` for simultaneous actions.

    ``move_to`` drives an arm's GRASP POINT, the middle of the finger pads
    (``state().left.tcp_pos``), to a world position, with an orientation given
    in degrees: ``pitch`` is how far the gripper points below the horizontal
    (0 level, 90 straight down), ``yaw`` the heading of the pointing direction
    on the table (0 away from the robot, +90 towards the robot's left, -90
    towards its right) and ``roll`` the turn of the fingers about the pointing
    direction (0: side by side, as at the start).  Pointing straight down, the
    fingers close along the line at ``yaw`` degrees from +x (counter-clockwise
    seen from above).  The table surface is at z = 0.765.
    The arms stand on it at x = -0.30 and +0.30,
    y = -0.45.

    Two gripper conventions, do not mix them up.  COMMANDS are signed:
    ``robo.CLOSE`` (1) closes, ``robo.OPEN`` (-1) opens, ``robo.KEEP`` (0)
    leaves the gripper as it is. Request clearance with ``gap_mm``.
    ``state().left.gripper`` and ``Gripper.opening`` are raw feedback.

    Motion calls block until the primitive finishes and return a typed result.
    Once the state reports ``truncated``, further motion raises ``EpisodeFinished``.

    Perception is camera based: a fixed head camera (``cam_head``, the whole
    table) and one wrist camera per arm (``cam_left_wrist``,
    ``cam_right_wrist``), 640x480 each.  ``locate`` finds an object by a text
    prompt and measures it in 3D (centre, top, footprint, heading);
    ``segment`` / ``back_project`` give a mask centroid and the world point at
    one pixel.  Object poses are never given.
    """

    _lite_mode = False
    ARMS: tuple[str, str] = ("left", "right")
    LEFT: str = "left"
    RIGHT: str = "right"
    CLOSE: int = 1
    OPEN: int = -1
    KEEP: int = 0

    #: Rendered as the result-type section of the API reference (not a constant).
    RESULT_TYPES: ClassVar[tuple[type, ...]] = (
        State,
        ArmState,
        Move,
        DualMove,
        Gripper,
        Home,
        ObjectPose,
        Segment,
        WorldPoint,
    )
    NAME: ClassVar[str] = "GCWM"
    #: No success flag while the episode runs and no recorded world maps: neither member
    #: is in the reference.
    ABSENT_MEMBERS: ClassVar[frozenset[str]] = frozenset({"done", "world_map"})
    CAMERAS: ClassVar[tuple[str, ...]] = ("cam_head", "cam_left_wrist", "cam_right_wrist")
    IMAGE_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {
        ("cam_head", "high"): "cam_head.png",
        ("cam_left_wrist", "high"): "cam_left_wrist.png",
        ("cam_right_wrist", "high"): "cam_right_wrist.png",
    }
    # RoboDojo records no world-map artifacts: a pixel's world point is reachable through
    # ``back_project`` on the current observation.
    WORLD_MAP_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {}
    # Every ``view_env_state`` carries all three views.
    ON_MOTION_IMAGES: ClassVar[tuple[str, ...]] = (
        "cam_head.png",
        "cam_left_wrist.png",
        "cam_right_wrist.png",
    )
    STATEFUL_TOOLS: ClassVar[frozenset[str]] = STATEFUL_TOOLS
    SUMMARY_KEYS: ClassVar[tuple[str, ...]] = (
        "success",
        "reached",
        "dist_to_target_m",
        "estimated_depth",
        "lateral_error",
        "feasible",
        "predicted_reached",
        "approximate",
        "orientation_error_deg",
        "final_xyz",
        "path",
        "blocked",
        "steps_used",
        "max_joint_error_rad",
        "holding",
        "opening_before",
        "opening",
        "width_m",
        "ik_error",
        "reason",
        "collision",
        "slide",
        "grasp_alerts",
        "grasp_warnings",
        "grasp_constraints",
        "found",
        "score",
        "centroid_rc",
        "bbox",
        "center_xyz",
        "top_z",
        "long_axis_deg",
        "world_xyz",
        "truncated",
        "step",
    )

    # -- observation --------------------------------------------------------

    @property
    def task(self) -> str:
        """The task instruction the benchmark generated for this layout (authoritative).

        Read it before planning.
        """
        return super().task

    @property
    def done(self) -> bool:
        """Absent (not in the API reference): there is no success flag to read.

        It raises instead of returning False, which a ``while not robo.done``
        loop carried over from another robot would spin on until the budget
        is gone.  ``AttributeError`` also makes ``hasattr(robo, "done")`` false.
        """
        raise AttributeError(
            "RoboDojo reports no task success while the episode runs: there is no robo.done; "
            "judge progress from the images and the robot state"
        )

    def _reported_success(self) -> bool:
        return False

    def state(self, step: int = -1) -> State:
        """Read the recorded state of both arms.

        Args:
            step: recorded step to read; ``-1`` is the latest, ``0`` the
                initial scene.  A new step is recorded after every motion call.
        Returns:
            State with ``left`` / ``right`` end-effector poses, measured
            gripper openings and joint angles, and the ``truncated`` flag.
        """
        return super().state(step)

    def image(self, camera: str = "cam_head", *, resolution: str = "high", step: int = -1) -> Any:
        """Load a previously shown endpoint as a ``numpy`` uint8 array (480, 640, 3), RGB.

        Args:
            camera: ``"cam_head"`` (fixed view of the whole table: identify
                objects, destinations and the global layout),
                ``"cam_left_wrist"`` or ``"cam_right_wrist"`` (on the gripper:
                what that arm is about to grasp or is holding).
            resolution: there is one resolution per camera, ``"high"``.  Pixel
                coordinates are (row, col) with row 0 at the top and col 0 at
                the left.
            step: action step. The default -1 selects the latest recorded step,
                even when its image is still pending. End the motion call first.
                Once its overview arrives, read the original in a later call.
                For an earlier view pass its displayed step explicitly.
        """
        return super().image(camera, resolution=resolution, step=step)

    def world_map(
        self, camera: str = "cam_head", *, resolution: str = "high", step: int = -1
    ) -> Any:
        """Absent (not in the API reference): no per-pixel world maps are recorded."""
        raise ValueError(
            "RoboDojo records no world maps; use back_project(row, col, camera) per pixel"
        )

    def camera_meta(self, camera: str = "cam_head", *, step: int = -1) -> dict[str, Any]:
        """Return the calibration of one camera at a recorded step as a dict.

        Keys: ``shape`` (image shape), ``intrinsic_matrix`` (3x3) and
        ``extrinsic_matrix`` (4x4 camera-to-world; the camera looks down its
        own -z axis with +y up), as the observation of that step has them.  The
        wrist cameras move with their arm.
        """
        camera = _camera(camera, self.CAMERAS)
        payload = self._readonly(self.STATE_TOOL, {"step": int(step)})
        cameras = (payload.get("state") or {}).get("cameras") or {}
        return dict(cameras.get(camera) or {})

    def show(self, camera: str = "cam_head", *, step: int = -1, sim_step: int | None = None) -> None:
        """Attach an original camera view at full 640x480 resolution.

        Choose cam_head, cam_left_wrist or cam_right_wrist. Default is the latest
        step. Step 0 is the opening view. Omit sim_step for a shown endpoint or
        use the original one-based frame number printed on a preview. Only cameras
        shown for that exact frame are available. With automatic feedback, call
        show(camera) after the last move to receive its original with the overview.
        This queues output only. Read arrays with robo.image() after delivery.
        """
        endpoint = self._ledger.cell_endpoint
        if (endpoint is not None and sim_step is None and step in (-1, endpoint)
                and camera in self.CAMERAS and getattr(self._backend, "_capture", None) is not None):
            if camera not in self._ledger.endpoint_views:
                self._ledger.endpoint_views.append(camera)
            return
        super().show(camera, step=step, sim_step=sim_step)

    def demo(
        self, example: int = 1, frames: list[int] | None = None, *,
        start: int | None = None, end: int | None = None, count: int | None = None,
    ) -> dict:
        """Inspect an official example. Default to a head overview, then request three-view details.

        Examples start at 1 and demo frames at 0. The overview evenly samples
        up to 16 frames and lists approximate gripper events. For details,
        pass up to 8 frames or an inclusive start/end range (default count 6,
        maximum 8). Keep the same example number when following up. Images
        arrive after this call. Use the live scene for all measurements.
        """
        args = dict(example=example, frames=frames, start=start, end=end, count=count)
        record = self._ledger.open("demo", args, stateful=False)
        started = time.perf_counter()
        try:
            source = getattr(self, "_demonstrations", None)
            if source is None:
                info, images = {"available": False}, []
            else:
                info, images = source.query(**args)
            queued = {name for name, _, _ in self._show_requests}
            self._show_requests.extend(item for item in images if item[0] not in queued)
            record.summary = dict(info)
            record.ok = True
            return {k: v for k, v in info.items() if k not in ("revision", "episode")}
        except ValueError as exc:
            record.error = str(exc)
            raise
        finally:
            record.elapsed_s = time.perf_counter() - started
            self._ledger.commit(record)

    def artifact(self, name: str, *, step: int = -1) -> bytes:
        """Return the PNG of a previously shown endpoint (advanced).

        Names are ``cam_head.png``, ``cam_left_wrist.png`` and
        ``cam_right_wrist.png``.
        """
        return super().artifact(name, step=step)

    # -- perception ---------------------------------------------------------

    def segment(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> Segment:
        """Segment an object in the current image of ``camera`` by a text prompt (SAM3).

        Args:
            text_prompt: describe visible color and shape, e.g. ``"small red box"``.
                Omit position words. Check the match in the image.
            camera: ``"cam_head"`` (default), ``"cam_left_wrist"`` or
                ``"cam_right_wrist"``.
            min_score: masks scoring below this are reported as not found.
        Returns:
            Segment; when ``found``, pass ``centroid`` (row, col) to
            ``back_project`` with the same camera to get a world point.  The
            mask is the best match for the text, not a guarantee of identity:
            check where it is against the image.
        Raises:
            ToolError: the camera image or the SAM3 service is unavailable.
        """
        camera = _camera(camera, self.CAMERAS)
        prompt = str(text_prompt)
        if not prompt.strip():
            raise ValueError("text_prompt must not be empty")
        kwargs: dict[str, Any] = {
            "text_prompt": prompt,
            "camera": camera,
            "min_score": float(min_score),
        }
        p = self._readonly("segment", kwargs)
        if not p.get("found"):
            return Segment(False, None, 0, None, None, str(p.get("camera", camera)))
        centroid = p.get("centroid_rc") or ()
        moments = p.get("mask_moments") or ()
        return Segment(
            found=True,
            centroid=(int(centroid[0]), int(centroid[1])) if len(centroid) == 2 else None,
            area_px=int(moments[0]) if moments else 0,
            score=float(p["score"]) if p.get("score") is not None else None,
            box=p.get("box_px"),
            camera=str(p.get("camera", camera)),
        )

    def back_project(self, row: int, col: int, camera: str = "cam_head") -> WorldPoint:
        """Return the world point seen at one pixel of the current image of ``camera``.

        Args:
            row / col: pixel, row 0 at the top, col 0 at the left (images are
                480 rows x 640 cols).
            camera: the camera the pixel was read from (default ``"cam_head"``).
        Returns:
            WorldPoint; ``xyz`` is where the camera ray meets the first
            surface.  A pixel on an object's edge or a thin part can land on
            the table or the background behind it: prefer ``Segment.centroid``.
        Raises:
            ToolError: pixel out of range, or nothing to say where the ray ends.
        """
        camera = _camera(camera, self.CAMERAS)
        kwargs: dict[str, Any] = {"row": int(row), "col": int(col), "camera": camera}
        p = self._readonly("back_project", kwargs)
        pixel = p.get("pixel") or (int(row), int(col))
        return WorldPoint(
            pixel=(int(pixel[0]), int(pixel[1])),
            xyz=_tuple3(p.get("world_xyz")),
            depth_m=float(p.get("depth_m", math.nan)),
            camera=str(p.get("camera", camera)),
        )

    def locate(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> ObjectPose:
        """Find an object by a text prompt and measure it in 3D.

        SAM3 segments the current image of ``camera`` (as ``segment``); the
        mask's pixels are then measured in the world, and the points above the
        table give the object's centre, top, footprint and heading.  Nothing
        moves.

        Args:
            text_prompt: describe visible color and shape, e.g. ``"small red cube"``.
                Omit position words.
            camera: ``"cam_head"`` (default; the whole table),
                ``"cam_left_wrist"`` or ``"cam_right_wrist"`` (close up, from
                the gripper: re-measure before a precise grasp).
            min_score: masks scoring below this are reported as not found.
        Returns:
            ObjectPose with the measured geometry. Check the mask against
            the image to confirm the object's identity.
        Raises:
            ToolError: the camera image or the SAM3 service is unavailable.
        """
        camera = _camera(camera, self.CAMERAS)
        prompt = str(text_prompt)
        if not prompt.strip():
            raise ValueError("text_prompt must not be empty")
        kwargs: dict[str, Any] = {
            "text_prompt": prompt,
            "camera": camera,
            "min_score": float(min_score),
        }
        p = self._readonly("locate", kwargs)
        centroid = p.get("centroid_rc") or ()

        def num(key: str) -> float | None:
            return float(p[key]) if p.get(key) is not None else None

        center = p.get("center_xyz")
        return ObjectPose(
            found=bool(p.get("found")),
            center_xyz=_tuple3(center) if center is not None else None,
            top_z=num("top_z"),
            height_m=num("height_m"),
            length_m=num("length_m"),
            width_m=num("width_m"),
            long_axis_deg=num("long_axis_deg"),
            score=num("score"),
            centroid=(int(centroid[0]), int(centroid[1])) if len(centroid) == 2 else None,
            area_px=int(p.get("area_px") or 0),
            camera=str(p.get("camera", camera)),
            note=str(p["geometry_error"]) if p.get("geometry_error") else None,
            bbox=tuple(p["bbox"]) if p.get("bbox") is not None else None,
        )

    # -- motion -------------------------------------------------------------

    def scene(self) -> dict:
        """Return this episode's registered obstacle and load estimates in metres.

        Update boxes from observed geometry. Checks sample the commanded path
        and assume rigid loads. Verify clearance for unseen parts and slip.
        For intentional contact, pass the same top-level contact dict to preview
        and execution, e.g. dict(arm="left", obstacle="support", body="payload",
        start=.9). Only that pair may touch from the given path fraction onward.
        body="gripper" covers fingers only. obstacle="table" is for loads only.
        For handover, the receiving fingers can touch "left_payload" or
        "right_payload" on the opposite arm. Repeat the exception for each
        stage that needs it, including opening the giver while contact persists.
        Use start=0 only on a short segment already in contact, e.g. withdrawal.
        For a compound guard, part=i identifies one component (zero-based).
        Without part, Lite can span adjoining pieces under one closing tip or
        contact padding across a continuous support face.
        Home has no contact exception.
        On a scene conflict, collision gives the arm, body, obstacle, estimated
        padded clearance_mm and path_progress at the flagged segment.
        """
        return self._readonly("scene", {"op": "scene"})

    def protect(self, name: str, center, size, margin: float = .01, *, yaw_deg=0., parts=None) -> dict:
        """Set a box or a rigid group at a world center, full local lengths and padding (m).

        yaw_deg rotates the box about +Z from world X towards Y. For hollow or
        irregular shapes use parts=[dict(center=local_xyz, size=lengths, yaw_deg=0), ...].
        Only parts are solid. Their centers and angles are relative to the parent.
        Reuse the local parts to update the entire shape in one call.
        """
        shape = {}
        if yaw_deg != 0.:
            shape["yaw_deg"] = yaw_deg
        if parts is not None:
            shape["parts"] = parts
        return self._readonly("scene", dict(op="protect", name=name,
                                            center=list(_floats(center, 3, "center")),
                                            size=list(_floats(size, 3, "size")), margin=margin, **shape))

    def unprotect(self, name: str) -> dict:
        """Remove a stale world box, e.g. when switching to a carried box."""
        return self._readonly("scene", dict(op="unprotect", name=name))

    def payload(self, arm: str, size, offset=(0., 0., 0.), margin: float = 0., *, parts=None) -> dict:
        """Track a rigid box with the hand. Full lengths and TCP-to-centre offset are TCP-local metres.

        Local x points along the fingers, y across the gap. Transform a world
        offset by the transpose of the current end-effector rotation. Update
        after slip or handover. Optional parts use protect's local format
        relative to the load center. The estimate persists until explicitly cleared.
        """
        return self._readonly("scene", dict(op="payload", arm=_arm(arm),
                                            size=list(_floats(size, 3, "size")),
                                            offset=list(_floats(offset, 3, "offset")), margin=margin,
                                            **({} if parts is None else {"parts": parts})))

    def clear_payload(self, arm: str) -> dict:
        """Forget the load after release. Protect its observed position before withdrawing."""
        return self._readonly("scene", dict(op="clear_payload", arm=_arm(arm)))

    @motion_command
    def move_to(
        self,
        xyz: Sequence[float],
        arm: str = "right",
        gripper: int = 0,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        path: str = "auto",
        *,
        speed: float = 1.0,
        opening: float | None = None,
        entry_gap_mm: float | None = None,
        gap_mm: float | None = None,
        contact: dict | None = None,
        position_tol_mm: float = MOVE_TOL_MM,
        angle_tol_deg: float = MOVE_TOL_DEG,
        grasp: dict | None = None,
        pick: dict | None = None,
    ) -> Move:
        """Move one arm's grasp point to a world position, with an orientation.

        The grasp point is the middle of the finger pads (``tcp_pos``).  The
        library solves the arm's inverse kinematics for the full pose and,
        with ``path="auto"``, moves the grasp point along a straight line to
        it, up to about 2 cm or 8 degrees per native action. When the line leaves
        the arm's reach it swings the joints straight to the solution instead.
        A predicted miss beyond either tolerance stops the command before motion.

        Args:
            xyz: target grasp-point position [x, y, z], metres.
            arm: ``"left"`` or ``"right"``.  The other arm holds its joints.
            gripper: ``robo.CLOSE`` (1) or ``robo.OPEN`` (-1) to command the
                moving arm's gripper on every action of the motion,
                ``robo.KEEP`` (0) to keep commanding what it was last told (a
                held object stays squeezed).  Keep it closed (1) while
                carrying an object.
            pitch / yaw / roll: the orientation to arrive with, degrees (the
                class docstring defines them).  An angle left None keeps its
                current value, so a plain position move does not turn the
                gripper. An explicit roll is part of the required pose,
                including with an empty gripper.
            path: ``"auto"`` (default), ``"line"`` (straight line or nothing)
                or ``"joint"`` (swing the joints: fewer actions, but the grasp
                point does not follow a line: not near objects).
            speed: 0.05 to 1 (normal). Half speed uses about twice as many
                motion steps along the same path. Gripper timing is unchanged.
            entry_gap_mm: total jaw clearance on entry in (0, 88] mm with gripper=robo.OPEN.
            gap_mm: legacy alias for entry_gap_mm. Use only one name.
            opening: alternative raw command fraction in (0, 1].
            contact: one intentional contact pair for this path. See scene().
            grasp: on final entry, two opposing load-bearing contacts in world metres,
                upper width and position uncertainty. See grasp_check.
            pick: optional final-entry intent from preview_pick. Records the chosen
                part and directions without changing motion or certifying contact.
            position_tol_mm / angle_tol_deg: positive arrival limits, at most
                10 mm and 5 degrees (the defaults). Tighten for precise contact.
        Returns:
            Move. Check ``reached`` for actual arrival and ``reason`` or
            ``ik_error`` if refused.
        Raises:
            ValueError: a malformed argument (nothing is sent).
        """
        arm = _arm(arm)
        kwargs = dict(arm=arm, **_move_args(
            xyz, gripper, pitch, yaw, roll, path, speed=speed, opening=opening,
            entry_gap_mm=entry_gap_mm, gap_mm=gap_mm,
            position_tol_mm=position_tol_mm, angle_tol_deg=angle_tol_deg,
            grasp=grasp, pick=pick, _lite=self._lite_mode,
        ))
        if contact is not None:
            kwargs["contact"] = contact
        target = tuple(kwargs["xyz"])
        return self._stateful("move_pose", kwargs, lambda p: self._move(arm, target, p))

    @motion_command
    def hold(self, arm: str, *, active: bool = True) -> dict:
        """Support an object at rest or in motion alongside the working hand. Call once.
        For coordinated motion give both arms targets in move_both and use KEEP
        on the support arm. It carries or turns the load throughout the motion.
        Its grasp command persists across calls. Check relative contact and slip.
        active=False ends support in place. Commanding a wider opening also ends it.
        Starting or ending support takes no simulation steps.
        """
        if type(active) is not bool:
            raise ValueError("active must be a bool")
        return self._readonly("hold", {"arm": _arm(arm), "active": active})

    def preview_both(self, left: dict, right: dict, *, contact: dict | None = None) -> dict:
        """Check a move_both command without stepping or assigning milestones.
        Require both feasible (path checks pass) and predicted_reached (every
        planned pose meets its tolerances). approximate flags a nearby IK solution.
        For each xyz target, read position_error_mm and angle_error_deg under
        left or right. Set position_tol_mm and angle_tol_deg on that same target.
        Check reason on refusal. joint_targets and paired_targets exclude settling
        and retries. Read result["final_joints"] explicitly for the joint vectors.
        A feasible opening checks hand motion only. Optional placement_check
        describes current proxy geometry, not actual support after release.
        """
        return self._preview_pair(left, right, contact=contact)

    def _preview_pair(self, left, right, *, contact=None, check_endpoint=None):
        specs = {"left": _side_args("left", left, lite=self._lite_mode),
                 "right": _side_args("right", right, lite=self._lite_mode)}
        if contact is not None:
            specs["contact"] = contact
        return self._preview_paths("preview_both", specs, [[{"left": left, "right": right}]],
                                   check_endpoint=check_endpoint)

    def preview_focus(self, target: str, purpose: str) -> None:
        """Label subsequent previews within the current milestone, e.g. object and intended contact."""
        self._ledger.set_preview_focus(target, purpose)

    def preview_history(self, target: str | None = None, purpose: str | None = None) -> list[dict]:
        """Recall predicted route outcomes for this focus, or look up a named object and optional purpose."""
        return self._ledger.recall_previews(target, purpose)

    def preview_layouts(self, support: str | list[str], route: list, shifts_xy=None, *, last_n: int = 1,
                        arm: str | None = None, pickup: dict | None = None) -> dict:
        """Compare a protected support at layouts[0] and up to 3 table shifts.
        A list of existing support names shifts them together in a private scene.
        Their gaps stay open. A group comparison does not verify a push.
        Supply one original preview_routes route. shifts_xy=[(dx,dy),...] uses
        world m. [] or () checks baseline only. Default tries 10 cm nearer and
        centred options (5 and 15 cm nearer if centred). Only xyz and grasp
        contacts in the last_n segments shift. For two moving hands set
        arm='left', 'right' or 'both'.

        For loaded travel, protect the part separately. Use
        pickup=dict(name=part, xyz=grasp_tcp, held_span_mm=held_width)
        (legacy gap_mm). Sweep assumes stationary part. Transport assumes a
        TCP-local box from a fixed first post-lift exit pose at grasp pitch/yaw
        (roll defaults to 0), other hand held. Pickup and travel to exit unchecked.

        passing_indices require feasible and predicted_reached plus clear straight
        sweep past obstacles/table edges for shifts. coverage lists obstacles,
        loads and fixed prefix. head.px_per_cm estimates top-centre XY scale.
        No occlusion, relocation grasp or stability check. No motion, scene or
        executable history changes.
        """
        from .layout import layout_pickup, layout_report, layout_routes, layout_shifts

        from .hosts.layout_geometry import support_envelope

        names = support if isinstance(support, list) else [support]
        if not names or not all(isinstance(n, str) and n.strip() for n in names) or len(set(names)) != len(names):
            raise ValueError("Use the name of a movable support registered with protect")
        support = names[0] if len(names) == 1 else list(names)
        steps, _ = self._parse_route(route)
        scene = self.scene()
        if any(n not in scene["obstacles"] for n in names):
            raise ValueError(f"Register the movable support {support!r} with protect first")
        box = support_envelope(scene, support)
        offsets = layout_shifts(box["center"], shifts_xy)
        candidates = layout_routes(steps, offsets, last_n, arm)
        layout = dict(support=support, shifts_xy=offsets)
        if pickup is not None:
            pickup = layout_pickup(pickup, support, scene, steps, last_n, arm)
            layout["pickup"] = pickup
        result = self._preview_paths("preview_routes", dict(candidates=candidates, layout=layout))
        return layout_report(support, result, scene, len(steps) - last_n, pickup)

    def _parse_route(self, candidate):
        if isinstance(candidate, dict):
            if "segments" not in candidate or candidate.keys() - {"name", "segments"}:
                raise ValueError("a route dict requires segments and accepts an optional name")
            if "name" in candidate and not isinstance(candidate["name"], str):
                raise ValueError("route name must be a string")
            candidate = candidate["segments"]
        if not isinstance(candidate, (list, tuple)) or not 1 <= len(candidate) <= 4:
            raise ValueError("each route must contain 1 to 4 segments")
        route = []
        for segment in candidate:
            if not isinstance(segment, dict) or set(segment) not in (
                {"left", "right"}, {"left", "right", "contact"}
            ):
                raise ValueError("each segment requires left, right and optional contact")
            route.append({**segment, **{arm: _side_args(arm, segment[arm], lite=self._lite_mode)
                                         for arm in ("left", "right")}})
        return route, candidate

    def preview_routes(self, candidates: list) -> dict:
        """Preview 1–4 interchangeable routes from current pose in preference order.
        Each is a list of 1–4 segments or {"name": label, "segments": list}. Segments take
        left, right and optional contact. Use {"hold": True} to stay still.
        Predicted joints/opening carry forward. Use move_to tolerances per xyz.
        End at support changes.

        routes preserves input order, preview_both flags and max errors per arm.
        Check reason and 0-based failed_segment. selected_index and next_move give
        the first pass and its first move_both segment, else None. No motion.
        Check observed results before continuing.
        """
        if not isinstance(candidates, (list, tuple)) or not 1 <= len(candidates) <= 4:
            raise ValueError("candidates must contain 1 to 4 routes")
        routes, submitted = [], []
        for candidate in candidates:
            route, candidate = self._parse_route(candidate)
            submitted.append(candidate)
            routes.append(route)
        report = self._preview_paths("preview_routes", {"candidates": routes}, submitted)
        # Only public arguments can be replayed. Never return a normalized host
        # command, a hypothetical layout or a later segment as an immediate move.
        selected = next((i for i, row in enumerate(report["routes"])
                         if row.get("feasible") is True and row.get("predicted_reached") is True), None)
        if len(routes) > 1 and any("transfer_check" in row for row in report["routes"]):
            report["transfer_check"] = {"passing_indices": [
                i for i, row in enumerate(report["routes"])
                if "transfer_check" in row and receiver_clear(row["transfer_check"])
            ]}
        return {**report, "selected_index": selected,
                "next_move": deepcopy(submitted[selected][0]) if selected is not None else None}

    def _audit_preview(self, tool, result, start=None):
        if self._ledger.audit:
            # RGB guards may read another endpoint after the geometry call. A
            # local refusal has no host call and must never inherit its neighbour.
            record = None if start is None else next(
                (r for r in self._ledger.records[start:] if r.tool == tool), None)
            self._ledger.audit.preview(
                self._ledger, record or SimpleNamespace(tool=tool, index=None), result)
        return result

    def _checked_preview(self, tool, kwargs, check_endpoint=None):
        # The host's geometric result can still be vetoed by the RGB layer.
        start = len(self._ledger) if self._ledger.audit else None
        try:
            result = self._readonly(tool, kwargs)
            # Record one consistent verdict in the journal, search and history.
            if check_endpoint and result.get("feasible") and result.get("predicted_reached"):
                result = check_endpoint(result)
        except Exception as exc:
            self._audit_preview(tool, dict(feasible=False, predicted_reached=False, reason=str(exc)), start)
            raise
        return self._audit_preview(tool, result, start)

    def _preview_paths(self, tool, kwargs, submitted=None, *, skill=None, search_candidates=True,
                       check_endpoint=None):
        search = self._ledger.preview_search if search_candidates else None
        since = len(self._ledger) if search is not None else None
        layout = "layout" in kwargs or tool == "preview_transport"
        routes = kwargs["candidates"] if tool == "preview_routes" else [[kwargs]]
        if search is None:
            result = self._checked_preview(tool, kwargs, check_endpoint)
        else:
            search.before(len(routes), layout=layout)
            started = time.monotonic()
            try:
                result = self._checked_preview(tool, kwargs, check_endpoint)
            finally:
                search.seconds += time.monotonic() - started
        if layout:
            # Charge every hypothetical route to the search budget, but never
            # recommend it as an executable route from the current scene.
            if search is not None:
                reports = [result] if tool == "preview_transport" else result["routes"]
                search.count_collisions(reports, layout=True)
                if tool == "preview_transport":
                    self._ledger.note_preview_checks(tool, since, reports)
                    if "giver_withdraw" in kwargs:
                        search.transfer_check = None
            return result
        results = result["routes"] if tool == "preview_routes" else [result]
        for row in results:
            if not (row.get("feasible") and row.get("predicted_reached")):
                row.pop("transfer_check", None)
        if skill == "slide_setup":
            # Already charged and journaled. A private probe must not replace
            # the submitted failure, reset a streak or become an actor route.
            return result
        if search is not None:
            search.record(results, routes, submitted, skill)
            if skill != "withdrawal" and tool in (
                    "preview_both", "preview_routes", "preview_insert"):
                self._ledger.note_preview_checks(tool, since, results)
        self._ledger.record_previews(results, routes, starts=self._ledger.preview_starts, skill=skill)
        return _PreviewResult(result) if tool == "preview_both" else result

    @motion_command
    def move_both(self, left: dict, right: dict, *, contact: dict | None = None,
                  milestones: dict[str, int] | None = None) -> DualMove:
        """Run two commands together. Each side takes move_to arguments (including
        its own speed, position_tol_mm and angle_tol_deg, omit arm),
        a gripper command with optional entry_gap_mm (legacy gap_mm),
        or dict(hold=True) to preserve joints and squeeze
        (that side returns None).
        Both start together. A gripper command on a move applies from the
        first frame. Omit it to keep the previous command. The shorter path holds.

        For independent outcomes pass milestones=dict(left=left_id, right=right_id).
        The mapping applies only to this call. A shared outcome is recorded once.
        Both paths check reach, table, arm separation and registered boxes.
        A predicted miss on either side prevents both commands from starting.
        Pass contact once for the pair, as described in scene(). On refusal revise
        the paths. After partial motion inspect both hands before continuing.
        """
        specs = {"left": _side_args("left", left, lite=self._lite_mode),
                 "right": _side_args("right", right, lite=self._lite_mode)}
        if contact is not None:
            specs["contact"] = contact
        return self._run_pair(specs, milestones=milestones)

    def _run_pair(self, specs: dict, *, milestones=None) -> DualMove:
        def build(p):
            def side(arm):
                if p.get(arm) is None:
                    return None
                if "xyz" in specs[arm]:
                    return self._move(arm, tuple(specs[arm]["xyz"]), p[arm])
                return self._gripper(arm, p[arm], specs[arm]["gripper"], pair_blocked=p["blocked"])

            return DualMove(
                left=side("left"), right=side("right"), reached=bool(p["reached"]),
                blocked=bool(p["blocked"]), steps_used=int(p["steps_used"]),
                truncated=self._latest_state().truncated, reason=p.get("reason"),
                collision=p.get("collision"),
            )

        return self._stateful("move_both", specs, build, milestones=milestones)

    def _preview_held_transfer(self, giver, plan):
        """Check a proposed exchange from the registered load, never a new pickup."""
        from .transport_search import receiver_plan

        routes = {"approach", "withdraw", "carry", "retreat"}
        if not isinstance(plan, dict) or not routes <= plan.keys():
            raise ValueError("Plan requires approach, held_span_mm, withdraw, carry and retreat")
        args = dict(plan)
        name = args.pop("name", "released_load")
        if args.pop("mode", "transfer") != "transfer":
            raise ValueError("A held transfer requires mode='transfer'")
        withdraw, raw = self._parse_route(args.pop("withdraw"))
        if "path" not in raw[0][giver]:
            withdraw[0][giver]["path"] = "line"
        follow = receiver_plan(self, name, giver, dict(args, mode="transfer"))
        return self._preview_paths("preview_transport", dict(
            object_name=name, arm=giver, giver_withdraw=withdraw,
            gap_mm=follow["gap_mm"], approach=follow["approach"],
            carry=follow["carry"], retreat=follow["retreat"],
        ))

    @motion_command
    def transfer(
        self, giver: str, stage: str, pose: dict | None = None, *,
        opening: float | None = None, gap_mm: float | None = None,
        evidence: str = "", confirmed: bool = False,
        preview: bool = False, contact: dict | None = None,
    ) -> DualMove | dict:
        """Transfer support one stage at a time. Inspect the views between stages.

        The receiver is the other arm. 'open' sets its gap, 'approach' moves
        it to a move_to pose. 'close' squeezes, 'release' opens the giver
        and 'withdraw' moves the giver clear. Leave
        gap_mm and opening unset for full release when clear. With a partial release,
        confirm the giver's pads have disengaged before withdrawal.
        Poses preserve grip and accept move_to tolerances. preview=True checks
        geometry. reached reports motion only. Lite lets you decide support,
        release and retreat. Standard mode requires a fresh receiver close,
        evidence and confirmed=True when holding is uncertain.
        After release verify retention before withdrawing or lifting.
        See scene() for intentional contact. Update the payload arm and offset
        after handover. Check clearance visually too.

        For a registered giver payload, preview the full handoff before moving:
        robo.transfer(giver, 'plan', dict(name=obj, approach=a, held_span_mm=w,
            withdraw=b, carry=c, retreat=r), preview=True).
        Use preview_routes segments with explicit contacts. Supply the receiver's
        approach and expected closed width w, the giver's withdrawal b, then
        receiver carry and retreat. Include the desired orientation, any insertion
        waypoints and the final destination in carry. The optional name identifies
        the released box during retreat (default 'released_load'). The preview
        projects both releases. receiver_transport_checked covers the supplied
        geometry only. Verify actual grip, fit and seating separately.
        """
        if giver not in self.ARMS:
            raise ValueError("giver must be left or right")
        receiver = "right" if giver == "left" else "left"
        if type(preview) is not bool:
            raise ValueError("preview must be a bool")
        if stage == "plan":
            if not preview or opening is not None or gap_mm is not None or contact is not None:
                raise ValueError("Use preview=True and put widths and contacts in the plan")
            return self._preview_held_transfer(giver, pose)
        moving = stage in ("approach", "withdraw")
        if moving != (pose is not None) or (
            (opening is not None or gap_mm is not None) and stage not in ("open", "release")
        ):
            raise ValueError("pose is required only for approach/withdraw, gap_mm or opening only for open/release")
        if moving:
            if not isinstance(pose, dict) or "xyz" not in pose or pose.get("gripper", 0) != 0:
                raise ValueError("supply a pose with xyz and leave the grip unchanged")
            action = {"path": "line", **pose}
        elif stage in ("open", "release"):
            action = _grip_args(self.OPEN, opening, gap_mm=gap_mm)
        elif stage == "close":
            action = {"gripper": self.CLOSE}
        else:
            raise ValueError("stage must be open, approach, close, release or withdraw")
        prerequisite = issue = None
        if stage == "release" and not self._lite_mode:
            if not preview and (not isinstance(evidence, str) or not evidence.strip()):
                raise ValueError("inspect the receiver and describe its secure contact in evidence")
            grasp = getattr(self, "_handoff_contact", None)
            if preview and grasp is None:
                prerequisite = "Close the receiver and inspect contact before release."
            else:
                state = self.state()
                if grasp is None or grasp[:2] != (giver, state.step):
                    issue = (f"Release requires a fresh transfer close for giver {giver}. "
                             "Check alignment, close the receiver and inspect both arms in place.")
                else:
                    _, _, cell, uncertain = grasp
                    if not preview and cell is not None and cell == self._ledger.current_cell:
                        raise ValueError("end this call and inspect the receiver before release")
                    if not preview and uncertain and confirmed is not True:
                        raise ValueError("opening is inconclusive. Verify contact visually "
                                         "before using confirmed=True")
                    raw = state.arm(giver).gripper
                    width = closure_width_m(raw, measured=getattr(self, "_joint_feedback", False))
                    target = action.get("opening", 1.)
                    if target <= raw or joint_gap_mm(target) <= 1000 * (width or 0):
                        issue = "release must widen the giver's grip"
        if stage == "withdraw" and not self._lite_mode:
            release = getattr(self, "_handoff_release", None)
            if preview and release is None:
                prerequisite = "Release the giver and inspect retention before withdrawal."
            elif release != (giver, self.state().step):
                issue = ("release the giver and inspect retention before withdrawal, "
                         "without intervening motion")
        if issue and not preview:
            raise ValueError(issue)
        acting = giver if stage in ("release", "withdraw") else receiver
        specs = {a: _side_args(a, action) if a == acting else {"hold": True} for a in self.ARMS}
        specs["handoff"] = {"stage": stage, "receiver": receiver}
        if contact is not None:
            specs["contact"] = contact
        if stage == "release" and not preview and not self._lite_mode:
            specs["handoff"]["evidence"] = evidence.strip()
            specs["handoff"]["confirmed"] = confirmed is True
        if preview:
            if issue:
                # Reject before geometry can record a passing skill in the search history.
                result = _PreviewResult(feasible=False, predicted_reached=False,
                                        approximate=False, reason=issue)
                routes = [[specs]]
                search = self._ledger.preview_search
                if search is not None:
                    search.before(1)
                    search.record([result], routes, None, "transfer")
                self._ledger.record_previews([result], routes, starts=self._ledger.preview_starts,
                                             skill="transfer")
                return self._audit_preview("preview_transfer", result)
            result = self._preview_paths("preview_both", specs, skill="transfer")
            if prerequisite:
                result["prerequisite"] = prerequisite
            if stage == "approach" and result.get("predicted_reached"):
                result["scope"] = "approach_only" if self._lite_mode else "approach_and_closure_clearance"
                result["next"] = transfer_plan_hint(giver)
            return result
        result = self._run_pair(specs)
        # A rejected path may still create a ledger step. Keep permission
        # to retry this stage only if the simulator did not advance.
        if not result.reached and not result.steps_used and stage in ("release", "withdraw"):
            if self._lite_mode:
                return result
            marker = (giver, self._latest_state().step)
            if stage == "release":
                self._handoff_contact = (*marker, *grasp[2:])
            else:
                self._handoff_release = marker
            return result
        self._handoff_contact = self._handoff_release = None
        if stage == "close" and result.reached:
            closed = getattr(result, receiver)
            if isinstance(closed, Gripper) and closed.commanded == "closed":
                self._handoff_contact = (
                    giver, self._latest_state().step, self._ledger.current_cell, closed.holding is not True,
                )
        elif stage == "release" and result.reached:
            self._handoff_release = (giver, self._latest_state().step)
        return result

    # Keep saved Python cells working without advertising a second skill.
    handoff = transfer

    @motion_command
    def set_gripper(self, arm: str, gripper: int, opening: float | None = None, *,
                    gap_mm: float | None = None, contact: dict | None = None) -> Gripper:
        """Close or open one gripper, without moving the arms.

        The command is repeated until the fingers stop (2 to 10 native
        actions). After a close, check contact and object motion in the
        views to assess the grasp. Later motions with
        ``robo.KEEP`` keep commanding what was commanded last, so a held
        object stays squeezed and a partial opening stays as it is.

        Args:
            arm: ``"left"`` or ``"right"``.
            gripper: ``robo.CLOSE`` (1) or ``robo.OPEN`` (-1).
            gap_mm: total requested finger separation in (0, 88] mm with OPEN.
                Include clearance on both sides. Check that the pads actually clear.
            opening: alternative raw OPEN command in (0, 1].
            contact: one intentional contact pair for this stroke. See scene().
        Returns:
            Gripper.  ``holding`` is not proof that the INTENDED object is
            held: confirm it moves with the arm (wrist camera, or ``locate``
            it again after a lift).
        """
        arm = _arm(arm)
        kwargs = dict(arm=arm, **_grip_args(gripper, opening, gap_mm=gap_mm))
        if contact is not None:
            kwargs["contact"] = contact
        return self._stateful("grip", kwargs, lambda p: self._gripper(arm, p, kwargs["gripper"]))

    def _gripper(self, arm: str, p: dict[str, Any], command: int, *, pair_blocked=False) -> Gripper:
        status = p.get("status") or {}
        state = self._latest_state()
        width = p.get("width_m")
        return Gripper(
            arm=arm,
            commanded=str(p.get("gripper") or ("closed" if command > 0 else "open")),
            opening=float(p.get("opening", state.arm(arm).gripper)),
            holding=p.get("holding"),
            width_m=float(width) if width is not None else None,
            steps_used=int(p.get("steps_used", 0)),
            step=int(status["step"]) if status.get("step") is not None else None,
            truncated=state.truncated,
            blocked=bool(pair_blocked or p.get("blocked")),
        )

    @motion_command
    def wait(self, steps: int = 1) -> dict:
        """Hold both arms and their grip commands for positive integer simulation
        steps. Use briefly to observe settling. Returns steps_used and truncated.
        """
        def build(p):
            result = dict(steps_used=p["steps_used"],
                          truncated=bool(p.get("truncated") or self._latest_state().truncated))
            if p.get("grasp_alerts"):
                result.update(blocked=p["blocked"], reason=p["reason"], grasp_alerts=p["grasp_alerts"])
            return result

        return self._stateful("wait", {"steps": _wait_steps(steps)}, build)

    def preview_home(self, arm: str = "both", *, avoid=None) -> dict:
        """Check the return path without moving. Same inputs as home.

        Returns feasible, reason, planned_steps and sampled TCP positions in
        world metres. Check nearby objects and loads visually as well.
        """
        return self.home(arm, avoid=avoid, preview=True)

    @motion_command
    def home(self, arm: str = "both", *, avoid=None, preview: bool = False) -> Home | dict:
        """Return left, right or both arms to initial joints while retaining grip commands.

        With preview=True check the path without moving. The returned dict
        gives feasible, reason, planned_steps and sampled TCP positions.
        A low hand may lift up to 6 cm before the joint swing. The path is checked
        against the table, both arms, registered boxes and optional avoid=[(min_xyz, max_xyz), ...]
        world boxes in metres. Include uncertainty in each box. Other objects and
        carried loads are unmodelled. On refusal, inspect reason and clear the path.
        """
        args = _home_args(arm, avoid)
        if type(preview) is not bool:
            raise ValueError("preview must be a bool")
        if preview:
            return self._preview_paths("preview_home", args, skill="home")

        def build(p: dict[str, Any]) -> Home:
            return Home(
                arm=str(p.get("arm", arm)),
                reached=bool(p.get("reached")),
                max_joint_error_rad=float(p.get("max_joint_error_rad", math.inf)),
                steps_used=int(p.get("steps_used", 0)),
                truncated=self._latest_state().truncated,
                blocked=bool(p.get("blocked")),
                reason=p.get("reason"),
                collision=p.get("collision"),
            )

        return self._stateful("home", args, build)

    # -- internals ----------------------------------------------------------

    def _latest_state(self) -> State:
        if self._last_state is None:
            return self.state()
        return self._last_state

    def _move(self, arm: str, target: tuple[float, ...], p: dict[str, Any]) -> Move:
        commanded = p.get("target_xyz")
        angles = p.get("final_angles") or {}
        return Move(
            arm=str(p.get("arm", arm)),
            target_xyz=_tuple3(commanded if commanded is not None else target),
            start_xyz=_tuple3(p.get("start_xyz")),
            final_xyz=_tuple3(p.get("final_xyz")),
            dist_to_target_m=float(p.get("dist_to_target_m", math.inf)),
            orientation_error_deg=float(p.get("orientation_error_deg", math.nan)),
            pitch=float(angles.get("pitch", math.nan)),
            yaw=float(angles.get("yaw", math.nan)),
            roll=float(angles.get("roll", math.nan)),
            reached=bool(p.get("reached")),
            path=str(p["path"]) if p.get("path") else None,
            ik_error=str(p["ik_error"]) if p.get("ik_error") else None,
            note=str(p["note"]) if p.get("note") else None,
            reason=p.get("reason"),
            collision=p.get("collision"),
            blocked=bool(p.get("blocked")),
            steps_used=int(p.get("steps_used", 0)),
            truncated=self._latest_state().truncated,
        )

    def _state_from_envelope(self, envelope: dict[str, Any]) -> State:
        summary = envelope.get("state") or {}
        raw = summary.get("state") or {}
        state = State(
            step=int(envelope.get("step", -1)),
            task=str(envelope.get("task_language") or summary.get("instruction") or ""),
            left=_arm_state(raw, "left"),
            right=_arm_state(raw, "right"),
            truncated=bool(envelope.get("truncated")),
        )
        self._ledger.observe_preview_starts({
            arm: state.arm(arm).tcp_pos for arm in self.ARMS
            if len(_sequence(raw.get(f"{arm}_ee_pose"))) == 7
        })
        return state

    def _absorb(self, envelope: dict[str, Any] | None) -> None:
        """Latch ``truncated`` only.

        RoboDojo's verdict is the evaluation client's, given when the episode is
        over; nothing an envelope says may end this episode as a success.
        """
        if envelope is None:
            return
        state = self._state_from_envelope(envelope)
        self._joint_feedback = bool((envelope.get("state") or {}).get("joint_feedback"))
        self._last_state = state
        if state.truncated:
            self._truncated = True

    def _motion_summary(self, tool, payload, envelope) -> dict[str, Any]:
        summary = super()._motion_summary(tool, payload, envelope)
        record = (envelope or {}).get("state") or {}
        raw = record.get("state") or {}
        arms = {}
        for side in self.ARMS:
            measured = {}
            pose = _sequence(raw.get(f"{side}_ee_pose"))
            if len(pose) == 7 and all(math.isfinite(v) for v in pose) and any(pose[3:]):
                measured["tcp_xyz"] = [round(v, 4) for v in self._last_state.arm(side).tcp_pos]
            opening = _scalar(raw.get(f"{side}_ee_joint_state"), math.nan)
            if math.isfinite(opening):
                measured["opening"] = round(opening, 3)
                if record.get("joint_feedback"):
                    measured["gap_mm"] = round(joint_gap_mm(opening), 1)
            if tool == "move_both" and isinstance(payload.get(side), dict):
                measured.update({k: payload[side][k] for k in (
                    "reached", "blocked", "dist_to_target_m", "ik_error", "opening_before", "width_m"
                ) if payload[side].get(k) is not None})
                # An explicit None means closure stopped without a measurable
                # span. A passive hand or a pose-only result has no report.
                if "holding" in payload[side]:
                    measured["holding"] = payload[side]["holding"]
            if measured:
                arms[side] = measured
        if arms:
            summary["arms"] = arms
        return summary

    def _summary_dict(self) -> dict[str, Any]:
        """Compact state for the per-turn tool feedback (host-facing)."""
        state = self.state()
        out: dict[str, Any] = {"step": state.step}
        for name in self.ARMS:
            arm = state.arm(name)
            out[f"{name}_tcp"] = [round(v, 4) for v in arm.tcp_pos]
            out[f"{name}_pitch_yaw_roll"] = [
                round(arm.pitch, 1),
                round(arm.yaw, 1),
                round(arm.roll, 1),
            ]
            out[f"{name}_gripper"] = round(arm.gripper, 3)
        out["truncated"] = state.truncated
        return out


__all__ = [
    "ArmState",
    "Gripper",
    "HOME_MAX_ACTIONS",
    "HOME_TOL_RAD",
    "Home",
    "MOVE_TOL_DEG",
    "MOVE_TOL_M",
    "MOVE_TOL_MM",
    "Move",
    "DualMove",
    "ObjectPose",
    "RobodojoRobot",
    "STATEFUL_TOOLS",
    "Segment",
    "State",
    "TCP_OFFSET",
    "WorldPoint",
    "gripper_angles",
]
