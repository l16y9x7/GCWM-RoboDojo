# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The robot's tools, computed in the host from RoboDojo's observations.

``move_pose``    the grasp point to a position AND an orientation, along a straight line,
                 with the host's own IK (:mod:`.robodojo_kinematics`);
``grip``         a gripper stroke with the available feedback and grasp evidence;
``locate``       an object's 3D extent, heading and top from its masks in the colour cameras
                 (:mod:`.robodojo_sight`);
``back_project`` the world point a pixel shows;
``home``         the joints the episode started with.

Each native action is one ``env.step`` and counts against the episode's budget; a tool stops
at the step limit.  :class:`.robodojo_native.NativeToolkit` binds them to an environment.
"""

from __future__ import annotations

import hashlib
import math
import zlib
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import numpy as np

from ..robodojo import HOME_MAX_ACTIONS, HOME_TOL_RAD, _scalar
from . import robodojo_kinematics as kin
from . import robodojo_sight as sight

ARMS = kin.ARMS
#: Extra native actions at the end of a motion while the joints settle on the target.
SETTLE_ACTIONS = 8
#: The motion has arrived when the grasp point is this close (metres) and turned this little.
ARRIVE_M = 0.01
ARRIVE_DEG = 5.0
#: A gripper stroke stops when the opening changes less than this in one action.
GRIP_STILL = 0.004
GRIP_MAX_ACTIONS = 10
#: Largest joint change commanded in one action of a joint-space swing (radians).
JOINT_STEP_RAD = 0.15
#: A pose the IK misses by no more than this is taken (the closest one), with a note: in the
#: self-built test scene most refused targets were within 2 cm and 7 degrees of a reachable pose.
NEAR_M = 0.02
NEAR_DEG = 8.0
#: ``home`` first lifts a grasp point lower than this straight up (by up to HOME_LIFT_M) so the
#: swing back does not sweep across the table and knock objects over.
HOME_LIFT_BELOW = 1.0
HOME_LIFT_M = 0.06
#: ``locate`` measures a footprint on a grid this fine (metres), one point per occupied cell:
#: an oblique camera sees an object's sides edge-on, and counted pixel by pixel they outweigh
#: its top (a cube's sides pulled its long axis onto the diagonal).
FOOTPRINT_CELL_M = 0.002
#: A footprint spread at least this many times further along its principal axis than across it
#: (variances) is measured along its principal axes; one nearer to a square or a circle has no
#: axis of its own and takes the sides of the smallest rectangle around it.
LONG_FOOTPRINT = 1.4
#: The extents of a footprint leave this percentage of its cells outside at either end: a few
#: stray cells at the mask's edge do not stretch it, and a thin end stays in.
FOOTPRINT_TRIM = 0.5
#: The lowest points of a mask are as often what the object stands on as the object (a pad
#: under a cube, 5 mm high, added 1.5 cm to its footprint): for an object taller than
#: FOOT_MIN_HEIGHT_M the footprint is taken from the points more than FOOT_M above its lowest.
FOOT_M = 0.003
FOOT_MIN_HEIGHT_M = 0.012
#: ``locate`` completes a round object's hidden far side: a slice this thick (metres) whose
#: points lie on an arc of a circle of a graspable size, within this fraction of the radius
#: (the two sides of a box corner miss their best circle by a tenth of it) and over at least
#: this much of the circle, counts as round.
SLICE_M = 0.01
ROUND_MIN_RADIUS_M = 0.008
ROUND_MAX_RADIUS_M = 0.12
ROUND_FIT = 0.04
ROUND_MIN_ARC_DEG = 100.0
#: ... and, of three or more such slices, one whose centre is further than this (metres) from
#: the median of their centres is dropped: a sparse slice can fit a circle far
#: too large.  More than half of them have to be that close, or none is used.
ROUND_AXIS_M = 0.006
#: The gripper beyond the arm's links, in the end-effector link's frame (x the pointing
#: direction, y the closing axis; metres), as the head camera saw it at five openings: the rail
#: the fingers run on, 9 cm to either side at 7.5 cm out, and the two fingers from 9 cm out to
#: the tips, 1.3 cm off the axis closed and 5.8 cm open.  ``locate`` drops mask pixels on them.
RAIL_AT_M = 0.075
RAIL_HALF_M = 0.09
RAIL_RADIUS_M = 0.04
FINGER_FROM_M = 0.09
FINGER_CLOSED_M = 0.013
FINGER_TRAVEL_M = 0.045
FINGER_RADIUS_M = 0.035
#: Without a depth image an object is looked for in the other cameras at pixels at least this
#: far apart (pixels), and a pixel asked about lies on a measured object when one of that
#: object's measured pixels is this near.  A mask over more than PROBE_TABLE_SHARE of the image
#: is the table.
SEED_APART_PX = 6
#: Without depth, a mask is the robot's own arm when the segmenter was this unsure of it and
#: this share of it lies on the robot's outline in the picture (a block under an open gripper
#: lies on that outline too, but is found with a high score).
ROBOT_MASK_SCORE = 0.5
ROBOT_MASK_SHARE = 0.5
#: ... and a measured centre this far outside the table top is not an object on the table.
OFF_TABLE_M = 0.02
#: The robot is in front of part of an object when this share of the rim just outside its mask
#: (RIM_PX wide) lies on the robot's outline.
HIDDEN_RIM_SHARE = 0.15
RIM_PX = 3
#: Two cameras whose masks fit the measured solid less well than this (F1) agree only roughly:
#: over 260 objects the height was then off by 7 mm at the median and 35 mm at the worst tenth,
#: against 3 and 15 above it.
ROUGH_MATCH = 0.9
PROBE_REACH_PX = 2.5
PROBE_TABLE_SHARE = 0.25
#: ``move_pose`` may take the half-turned pose (fingers swapped) only with a gripper this open.
OPEN_FOR_HALF_TURN = 0.9
#: A gripper closed on nothing reads an opening of 0.0 (in the self-built test scene almost
#: every empty close read under 0.0025, all under 0.01); after a close, an opening above this
#: means the fingers stopped on something.  A higher threshold misses thin parts, which stop
#: the fingers between 0.01 and 0.05.
HOLD_MIN_OPENING = 0.01
#: The width of what is held at a measured opening, metres: GRIP_ZERO_M + GRIP_SPAN_M x
#: opening.  Fitted in a self-built simulation test scene to cubes of 3.0 and 3.5 cm held
#: across two faces (openings 0.254 and 0.300) and across the diagonal (0.368 and 0.433) and
#: to an 8 cm cylinder (0.711): all five within 0.5 mm.  The fingers' travel in the URDF, 0.088 m, is not the
#: span: with it a 3.5 cm cube read 2.6 cm.
GRIP_ZERO_M = 0.0023
GRIP_SPAN_M = 0.1091


@dataclass(frozen=True)
class MotionSafety:
    """Opt-in line planning and bounded waypoint tracking, per native toolkit.

    Feedback is the observed arm joints (and their FK TCP), never gripper/holding
    inference. Thresholds tolerate normal dynamics; a failure is not a collision
    diagnosis. Settle retries hold the current waypoint rather than advancing.
    """

    enabled: bool = False
    joint_tolerance_rad: float = 0.08
    position_tolerance_m: float = 0.015
    settle_actions: int = 3
    min_progress_rad: float = 0.005
    min_progress_m: float = 0.001

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("motion safety enabled must be a boolean")
        if (
            isinstance(self.settle_actions, bool)
            or not isinstance(self.settle_actions, int)
            or not 1 <= self.settle_actions <= SETTLE_ACTIONS
        ):
            raise ValueError(f"settle_actions must be an integer from 1 to {SETTLE_ACTIONS}")
        for name in (
            "joint_tolerance_rad", "position_tolerance_m", "min_progress_rad", "min_progress_m"
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")


# ---------------------------------------------------------------------------
# observation and action plumbing
# ---------------------------------------------------------------------------


def _obs(primitives: Any) -> dict[str, Any]:
    obs = primitives.env.get_obs()
    primitives._last_obs = obs
    return obs


def _demo_event(primitives: Any, call: str, detail: str, status: str = "info") -> None:
    """Forward optional live trace records to the standalone web demo."""

    callback = getattr(primitives, "demo_event", None)
    if callable(callback):
        try:
            callback({"call": call, "detail": detail, "status": status})
        except Exception:  # tracing must never change the robot tool's result
            pass


def _joints(state: dict[str, Any], arm: str) -> list[float]:
    return [float(v) for v in state[f"{arm}_arm_joint_state"]]


def _opening(state: dict[str, Any], arm: str) -> float:
    value = state.get(f"{arm}_ee_joint_state")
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
        return 0.0


def _command(gripper: Any) -> float | None:
    """1 (close) -> 0.0, -1 (open) -> 1.0, 0 / None (keep) -> None."""

    if gripper is None:
        return None
    g = float(gripper)
    if g > 0:
        return 0.0
    if g < 0:
        return 1.0
    return None


def _act(
    primitives: Any,
    state: dict[str, Any],
    joints: dict[str, Sequence[float]],
    grips: dict[str, float | None],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One native action: the arms named in ``joints`` to those angles, the others held."""

    action: dict[str, list[float]] = {}
    for arm in ARMS:
        q = joints.get(arm)
        action[f"{arm}_arm_joint_state"] = [
            float(v) for v in (q if q is not None else _joints(state, arm))
        ]
        g = grips.get(arm)
        if g is None:
            g = _keep(primitives, state, arm)
        _remember(primitives, arm, g)
        action[f"{arm}_ee_joint_state"] = [float(g)]
    _obs_step, _reward, _done, info = primitives.env.step(action)
    obs = _obs(primitives)
    return obs["state"], (info.get("status") or {}) if isinstance(info, dict) else {}


def _remember(primitives: Any, arm: str, command: float) -> None:
    commands = getattr(primitives, "_grip_commands", None)
    if commands is None:
        commands = {}
        try:
            primitives._grip_commands = commands
        except AttributeError:  # an object that takes no attributes: KEEP measures, as before
            return
    commands[arm] = float(command)


def _keep(primitives: Any, state: dict[str, Any], arm: str) -> float:
    """The opening to command for a gripper that keeps what it has.

    The last command again, not the measured opening: commanding the opening a held object
    leaves takes the squeeze off (a held object was lost after the OTHER arm's motions 9.6 % of
    the time, after its own 6.1 %).  Unless the gripper is no longer where that command put it
    (the VLA moved it in between): closed further than commanded -> keep it closed; opened
    further -> follow it.
    """

    measured = _opening(state, arm)
    last = (getattr(primitives, "_grip_commands", None) or {}).get(arm)
    if last is None:
        return measured
    if last <= 0.05:  # last told to close
        return 0.0 if measured < 0.95 else measured
    if abs(measured - last) <= 0.08:
        return last
    return 0.0 if measured < last else measured


def _spent(status: dict[str, Any]) -> bool:
    if status.get("over"):
        return True
    try:
        return int(status.get("step", 0)) >= int(status.get("step_limit", 1 << 30))
    except (TypeError, ValueError):
        return False


def _tcp(arm: str, q: Sequence[float]) -> list[float]:
    return [round(float(v), 4) for v in kin.tcp(kin.fk(arm, q))]


def _pose_summary(arm: str, q: Sequence[float]) -> dict[str, Any]:
    pose = kin.fk(arm, q)
    pitch, yaw, roll = kin.angles(pose[:3, :3])
    return {
        "xyz": [round(float(v), 4) for v in kin.tcp(pose)],
        "pitch": round(pitch, 1),
        "yaw": round(yaw, 1),
        "roll": round(roll, 1),
    }


# ---------------------------------------------------------------------------
# motion
# ---------------------------------------------------------------------------


def _target(arm: str, q: Sequence[float], xyz, pitch, yaw, roll) -> tuple[np.ndarray, tuple]:
    cur = kin.angles(kin.fk(arm, q)[:3, :3])
    want = tuple(
        float(v) if v is not None else c for v, c in zip((pitch, yaw, roll), cur, strict=True)
    )
    t = np.eye(4)
    t[:3, :3] = kin.orientation(*want)
    t[:3, 3] = [float(v) for v in xyz]
    return t, want


def _joint_path_clear(arm: str, q0: Sequence[float], q1: Sequence[float]) -> bool:
    a, b = np.asarray(q0, float), np.asarray(q1, float)
    return all(
        not kin.clearance_violations(arm, a + (b - a) * t) for t in np.linspace(0, 1, 11)[1:]
    )


def _pose_of(arm: str, q: Sequence[float]) -> np.ndarray:
    """The grasp-point pose (rotation of link6, position of the grasp point) of joints ``q``."""

    t = kin.fk(arm, q)
    out = np.eye(4)
    out[:3, :3] = t[:3, :3]
    out[:3, 3] = kin.tcp(t)
    return out


def _plan(
    arm: str, q: Sequence[float], target: np.ndarray, path: str, start_joints,
    *, auto_joint_fallback: bool = True, allow_near_target: bool = True,
) -> tuple[list, str | None, str | None, str | None]:
    """(joint waypoints, the path taken, why nothing can be done, a note) for one target pose.

    The pose itself is solved first, so a refusal says whether the TARGET is out of reach or
    only the straight line to it.  A target missed by at most NEAR_M / NEAR_DEG is replaced by
    the closest reachable pose, and the note says so.
    """

    res = kin.best_solution(arm, target, q, extra_seeds=[start_joints[arm]])
    near = res.pos_err_m <= NEAR_M and res.rot_err_deg <= NEAR_DEG
    if not res.ok and (not near or not allow_near_target):
        if near and not allow_near_target:
            return [], None, (
                _unreachable(res) + "; near-pose substitution disabled by motion safety"
            ), None
        return [], None, _unreachable(res), None
    if res.collides:
        return [], None, "every solution puts part of the arm into the table", None
    note = None
    goal = target
    if not res.ok:
        goal = _pose_of(arm, res.q)
        note = (
            f"the exact pose is out of reach; went to the closest one, {res.pos_err_m:.3f} m "
            f"and {res.rot_err_deg:.0f} deg from it"
        )
    if path in ("line", "auto"):
        ways, why = kin.line_path(arm, q, goal)
        if why is None:
            return _followable(q, ways), "line", None, note
        if not auto_joint_fallback:
            return [], "line", (
                why + "; automatic joint swing disabled by motion safety; "
                "re-observe and choose a new line target"
            ), None
        if path == "line":
            return [], "line", why + " (the target itself is reachable: path='auto' swings)", None
    if not _joint_path_clear(arm, q, res.q):
        return [], "joint", "the joint-space swing to this pose passes through the table", None
    return _followable(q, [res.q]), "joint", None, note


def _unreachable(res: kin.IKResult) -> str:
    return (
        f"out of reach: the closest pose the arm can take is {res.pos_err_m:.3f} m and "
        f"{res.rot_err_deg:.0f} deg away"
    )


def _alternatives(
    arm: str, q: Sequence[float], xyz: Sequence[float], want: tuple, start_joints
) -> list[str]:
    """Nearby poses that ARE reachable: a less steep pitch here, or this pose higher / lower."""

    def ok(p: tuple[float, float, float], angles: tuple[float, float, float]) -> bool:
        t = np.eye(4)
        t[:3, :3] = kin.orientation(*angles)
        t[:3, 3] = p
        res = kin.best_solution(arm, t, q, extra_seeds=[start_joints[arm]])
        return res.ok and not res.collides

    out = []
    pitch, yaw, roll = want
    for p in (60.0, 45.0, 30.0, 0.0):
        if p < pitch - 5.0 and ok(tuple(xyz), (p, yaw, roll)):
            out.append(f"pitch={p:.0f} at this position")
            break
    for dz in (-0.03, -0.06, -0.10, 0.03, 0.06):
        z = xyz[2] + dz
        if z > kin.TABLE_Z + 0.015 and ok((xyz[0], xyz[1], z), want):
            out.append(f"z={z:.3f} with this orientation")
            break
    return out


def _followable(q: Sequence[float], ways: Sequence[Sequence[float]]) -> list[list[float]]:
    """Waypoints split into steps the simulator can follow in one action each.

    Nominal joint travel is about 0.2 rad per action. Dynamic lag or a constraint can
    still prevent tracking; a lag alone does not identify the physical cause.
    """

    out: list[list[float]] = []
    a = np.asarray(q, float)
    for way in ways:
        b = np.asarray(way, float)
        n = max(1, math.ceil(float(np.max(np.abs(b - a))) / JOINT_STEP_RAD))
        out.extend(list(a + (b - a) * (i / n)) for i in range(1, n + 1))
        a = b
    return out


def _tracking_error(
    state: dict[str, Any], arm: str, waypoint: Sequence[float]
) -> tuple[float, float]:
    """Max joint and TCP errors against the last command, from joint feedback."""
    try:
        actual = np.asarray(_joints(state, arm), float)
        target = np.asarray(waypoint, float)
        if actual.shape != target.shape or not np.all(np.isfinite(actual)):
            return math.inf, math.inf
        joint = float(np.max(np.abs(actual - target)))
        position = float(np.linalg.norm(
            kin.tcp(kin.fk(arm, actual)) - kin.tcp(kin.fk(arm, target))
        ))
        return joint, position
    except (KeyError, TypeError, ValueError):
        return math.inf, math.inf


def _tracking_lag(error: tuple[float, float], safety: MotionSafety) -> bool:
    return error[0] > safety.joint_tolerance_rad or error[1] > safety.position_tolerance_m


def _tracking_stop_reason(
    initial: tuple[float, float], error: tuple[float, float], safety: MotionSafety
) -> str:
    if not all(math.isfinite(v) for v in error):
        return "tracking_feedback_unavailable"
    progressed = (
        initial[0] - error[0] >= safety.min_progress_rad
        or initial[1] - error[1] >= safety.min_progress_m
    )
    return "tracking_not_settled" if progressed else "tracking_stalled"


def move_pose(
    primitives: Any,
    start_joints: dict[str, list[float]],
    xyz: Sequence[float],
    arm: str = "right",
    gripper: float = 0,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    path: str = "auto",
    max_controls: int | None = None,
) -> dict[str, Any]:
    """Move one arm's grasp point to ``xyz`` and an orientation: the tool behind ``move_to``.

    ``pitch`` / ``yaw`` / ``roll`` in degrees (:mod:`.robodojo_kinematics`); an angle left None
    keeps its current value, so a plain position move no longer turns the wrist.  The two
    fingers are interchangeable, so the target turned half a turn about the pointing axis is
    tried too and the one needing less joint travel is taken.  ``path``: ``"line"`` moves the
    grasp point along a straight line (waypoints every 2.5 cm or 8 degrees, each solved from the
    last), ``"joint"`` swings the joints straight to the solution, ``"auto"`` takes the line and
    falls back to the swing when the line cannot be followed. With motion safety enabled,
    ``auto`` refuses that fallback regardless of any inferred grasp; explicit ``joint`` is
    still allowed. Safety also refuses near-pose replacement and implicit half-turns, so the
    requested pose is preserved within normal IK tolerances. Each waypoint is checked
    against observed joints/FK. Sustained lag after
    bounded retries stops the remaining path without identifying a collision or opening a
    gripper. Nothing moves when the target is
    out of reach or the motion would take the arm into the table: the result says why.

    ``max_controls`` caps how many native actions this call may spend (waypoints and settle).
    When the cap cuts the motion short, ``partial`` is true and the remaining planned controls
    are discarded so the agent can re-observe before continuing.
    """

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    if max_controls is not None:
        try:
            max_controls = int(max_controls)
        except (TypeError, ValueError):
            return {"error": "max_controls must be a positive integer or None"}
        if max_controls < 1:
            return {"error": "max_controls must be a positive integer or None"}
    try:
        xyz = [float(v) for v in xyz]
    except (TypeError, ValueError):
        return {"error": "xyz must be three numbers"}
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        return {"error": "xyz must be three finite numbers"}
    grip = _command(gripper)
    safety = getattr(primitives, "motion_safety", MotionSafety())
    state = _obs(primitives)["state"]
    q = _joints(state, arm)
    start = _tcp(arm, q)
    target, want = _target(arm, q, xyz, pitch, yaw, roll)
    flipped, _ = _target(arm, q, xyz, want[0], want[1], want[2] + 180.0)
    # The fingers are interchangeable only while they hold nothing: with an object in the hand
    # the half-turned pose turns the object (172 of 3373 moves made holding something arrived
    # turned 180 degrees: pours tipped the wrong way, a laptop stood up upside down).
    empty = _opening(state, arm) >= OPEN_FOR_HALF_TURN and grip != 0.0
    options = []
    first_why: str | None = None
    for t in (target, flipped) if empty and not safety.enabled else (target,):
        ways, taken, why, note = _plan(
            arm, q, t, path, start_joints, auto_joint_fallback=not safety.enabled,
            allow_near_target=not safety.enabled,
        )
        if why is None:
            travel = float(np.sum(np.abs(np.asarray(ways[-1]) - np.asarray(q))))
            # an exact solution beats a near miss
            options.append((note is not None, travel, ways, taken, t, note))
        elif first_why is None or first_why.startswith("out of reach"):
            first_why = why
    result: dict[str, Any] = {
        "arm": arm,
        "target_xyz": [round(v, 4) for v in xyz],
        "target_angles": {
            "pitch": round(want[0], 1),
            "yaw": round(want[1], 1),
            "roll": round(want[2], 1),
        },
        "start_xyz": start,
        "steps_used": 0,
        "path": None,
        "partial": False,
        "controls_planned": 0,
        "controls_cap": max_controls,
        "motion_safety": safety.enabled,
        "stop_reason": None,
        "tracking_feedback_source": "joint_state_fk" if safety.enabled else None,
        "tracking_joint_error_rad": None,
        "tracking_position_error_m": None,
        "tracking_settle_actions": 0,
    }
    if not options:
        if (
            safety.enabled and path == "auto" and first_why
            and "automatic joint swing disabled by motion safety" in first_why
        ):
            result["stop_reason"] = "auto_joint_fallback_disabled"
            result["note"] = "motion safety allows only a line for auto; no joint swing was sent"
        if first_why and first_why.startswith("out of reach"):
            alts = _alternatives(arm, q, xyz, want, start_joints)
            first_why += (
                "; reachable instead: " + ", or ".join(alts)
                if alts
                else "; nothing close is reachable either: use the other arm or move the object"
            )
        now = _pose_summary(arm, q)
        result.update(
            final_xyz=now["xyz"],
            final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
            dist_to_target_m=round(float(np.linalg.norm(np.asarray(now["xyz"]) - xyz)), 4),
            orientation_error_deg=round(
                kin.rotation_error(kin.fk(arm, q)[:3, :3], target[:3, :3]), 1
            ),
            reached=False,
            ik_error=first_why,
        )
        return result
    _near, _travel, ways, taken, goal, note = min(options, key=lambda o: (o[0], o[1]))
    result["path"] = taken
    if goal is flipped:
        half = (
            "took the pose turned half a turn about the pointing direction (the empty "
            "fingers are interchangeable): yaw / roll read 180 off"
        )
        note = f"{note}; {half}" if note else half
    if note:
        result["note"] = note
    controls_planned = len(ways)
    result["controls_planned"] = controls_planned
    steps = 0
    status: dict[str, Any] = {}
    partial = False
    tracking_stopped = False
    final_q = q
    for index, way in enumerate(ways):
        if max_controls is not None and steps >= max_controls:
            partial = True
            left = controls_planned - index
            cap_note = (
                f"sent {index} of {controls_planned} planned waypoints using {steps} actions "
                f"(max_controls={max_controls}); {left} remaining controls were discarded"
            )
            result["note"] = f"{result['note']}; {cap_note}" if result.get("note") else cap_note
            break
        primitives._check_cancelled()
        state, status = _act(primitives, state, {arm: way}, {arm: grip})
        final_q = way
        steps += 1
        if _spent(status):
            break
        if safety.enabled:
            initial_error = _tracking_error(state, arm, way)
            error = initial_error
            # Freeze this waypoint while ordinary dynamic lag has a chance to settle.
            # Both arms and grippers use the same hold/KEEP plumbing as normal motion.
            for _ in range(safety.settle_actions):
                if not all(math.isfinite(v) for v in error) or not _tracking_lag(error, safety):
                    break
                if max_controls is not None and steps >= max_controls:
                    partial = True
                    result["note"] = "max_controls reached during waypoint tracking; re-observe"
                    break
                if _spent(status):
                    break
                primitives._check_cancelled()
                state, status = _act(primitives, state, {arm: way}, {arm: grip})
                steps += 1
                result["tracking_settle_actions"] += 1
                error = _tracking_error(state, arm, way)
            result["tracking_joint_error_rad"] = error[0] if math.isfinite(error[0]) else None
            result["tracking_position_error_m"] = error[1] if math.isfinite(error[1]) else None
            if partial or _spent(status):
                break
            if _tracking_lag(error, safety):
                result["stop_reason"] = _tracking_stop_reason(initial_error, error, safety)
                result["blocked"] = (
                    "joint feedback did not track the last waypoint within the bounded "
                    "settle allowance; remaining controls were discarded. The cause is unknown"
                )
                tracking_stopped = True
                break
    if not partial and not tracking_stopped:
        final_lag_start: tuple[float, float] | None = None
        final_lag_retries = 0
        for _ in range(SETTLE_ACTIONS):
            if max_controls is not None and steps >= max_controls:
                partial = True
                cap_note = (
                    f"executed {steps} controls then hit max_controls={max_controls} "
                    "during settle; re-observe before continuing"
                )
                result["note"] = f"{result['note']}; {cap_note}" if result.get("note") else cap_note
                break
            if _spent(status):
                break
            err = max(abs(a - b) for a, b in zip(_joints(state, arm), final_q, strict=True))
            if err < 0.01:
                break
            primitives._check_cancelled()
            state, status = _act(primitives, state, {arm: final_q}, {arm: grip})
            steps += 1
            if safety.enabled:
                error = _tracking_error(state, arm, final_q)
                if final_lag_start is not None:
                    final_lag_retries += 1
                    result["tracking_settle_actions"] += 1
                invalid_feedback = not all(math.isfinite(v) for v in error)
                if invalid_feedback or (
                    _tracking_lag(error, safety)
                    and final_lag_retries >= safety.settle_actions
                    and not _spent(status)
                ):
                    result["stop_reason"] = _tracking_stop_reason(
                        final_lag_start or error, error, safety,
                    )
                    result["tracking_joint_error_rad"] = (
                        error[0] if math.isfinite(error[0]) else None
                    )
                    result["tracking_position_error_m"] = (
                        error[1] if math.isfinite(error[1]) else None
                    )
                    result["blocked"] = (
                        "joint feedback failed to track the last waypoint during final "
                        "settle; motion stopped. The cause is unknown"
                    )
                    tracking_stopped = True
                    break
                if _tracking_lag(error, safety):
                    if final_lag_start is None:
                        final_lag_start = error
                else:
                    final_lag_start = None
                    final_lag_retries = 0
    if safety.enabled and not all(math.isfinite(v) for v in _tracking_error(state, arm, final_q)):
        # A cap or episode end can precede the normal tracking branch. Still do
        # not parse missing/invalid feedback as a valid final pose.
        result["stop_reason"] = "tracking_feedback_unavailable"
        result["blocked"] = "arm joint feedback is unavailable; final pose cannot be verified"
        result["tracking_joint_error_rad"] = None
        result["tracking_position_error_m"] = None
    if result["stop_reason"] == "tracking_feedback_unavailable":
        result.update(
            final_xyz=None,
            final_angles={},
            dist_to_target_m=None,
            orientation_error_deg=None,
            reached=False,
            steps_used=steps,
            ik_error=None,
            partial=partial,
        )
        return result
    q_now = _joints(state, arm)
    now = _pose_summary(arm, q_now)
    if safety.enabled:
        joint_error, position_error = _tracking_error(state, arm, final_q)
        result["tracking_joint_error_rad"] = joint_error
        result["tracking_position_error_m"] = position_error
    dist = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - np.asarray(xyz)))
    turn = kin.rotation_error(kin.fk(arm, q_now)[:3, :3], goal[:3, :3])
    result.update(
        final_xyz=now["xyz"],
        final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
        dist_to_target_m=round(dist, 4),
        orientation_error_deg=round(turn, 1),
        reached=(
            bool(dist <= ARRIVE_M and turn <= ARRIVE_DEG) and not partial and not tracking_stopped
        ),
        steps_used=steps,
        ik_error=None,
        partial=partial,
    )
    # behind the planned pose by more than a few mm: a joint lag of 0.03 rad is already ~1 cm
    # at the grasp point (a press stalled 1.5 cm short read as no lag at all)
    planned = kin.tcp(kin.fk(arm, final_q))
    lag_m = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - planned))
    if lag_m > 0.005 and not _spent(status) and not partial and not tracking_stopped:
        if safety.enabled:
            result["blocked"] = "the arm stopped short of the last commanded pose; cause unknown"
            result["stop_reason"] = "tracking_not_settled"
            result["reached"] = False
        else:
            result["blocked"] = "the arm stopped short of the planned pose: something is in the way"
    return result


def grip(
    primitives: Any, arm: str = "right", gripper: float = 1, opening: float | None = None
) -> dict[str, Any]:
    """Close (1) or open (-1): repeat until the reported opening stops changing.

    A command-target report is not a measurement of finger motion or contact.
    In that mode the same actions are sent, but no grasp or width is inferred.

    ``opening`` (0..1, with an open command only) opens to that reading instead of all the
    way, e.g. to reach between close neighbours.
    """

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    command = _command(gripper)
    if command is None:
        return {"error": "gripper must be 1 (close) or -1 (open)"}
    if opening is not None:
        try:
            opening = float(opening)
        except (TypeError, ValueError):
            return {"error": "opening must be a number between 0 and 1"}
        if command < 0.5 or not 0.0 < opening <= 1.0:
            return {"error": "opening is for an open command, between 0 (excluded) and 1"}
        command = opening
    state = _obs(primitives)["state"]
    hold = {a: _joints(state, a) for a in ARMS}  # both arms keep the joints they had
    before = _opening(state, arm)
    steps = 0
    status: dict[str, Any] = {}
    last = before
    for _ in range(GRIP_MAX_ACTIONS):
        primitives._check_cancelled()
        state, status = _act(primitives, state, hold, {arm: command})
        steps += 1
        now = _opening(state, arm)
        if steps >= 2 and abs(now - last) < GRIP_STILL:
            break
        last = now
        if _spent(status):
            break
    measured = _opening(state, arm)
    closing = command == 0.0
    feedback_source = getattr(primitives, "gripper_feedback_source", "measured")
    if not math.isfinite(_scalar(state.get(f"{arm}_ee_joint_state"), math.nan)):
        feedback_source = "unavailable"
    holding = (
        bool(closing and measured > HOLD_MIN_OPENING)
        if feedback_source == "measured" else None
    )
    width = (
        (GRIP_ZERO_M + GRIP_SPAN_M * measured if holding else 0.0)
        if holding is not None and closing else None
    )
    return {
        "arm": arm,
        "gripper": "closed" if closing else "open",
        "opening": round(measured, 3),
        "opening_before": round(before, 3),
        "holding": holding,
        "width_m": round(width, 4) if width is not None else None,
        "feedback_source": feedback_source,
        "grasp_status": "unknown" if holding is None else (
            "likely_holding" if holding else "not_detected"
        ),
        "steps_used": steps,
        "status": {"step": status["step"]} if "step" in status else {},
    }


def home(
    primitives: Any,
    start_joints: dict[str, list[float]],
    arm: str = "both",
    tol: float = HOME_TOL_RAD,
    max_steps: int = HOME_MAX_ACTIONS,
    lift: bool = True,
) -> dict[str, Any]:
    """Drive one arm or both back to ``start_joints``: the tool behind ``robo.home``.

    With ``lift``, an arm away from its start whose grasp point is below HOME_LIFT_BELOW first
    goes straight up by HOME_LIFT_M (or less, where the line ends sooner), orientation kept.

    The same joint action as ``move_pose``, the other arm held where it is and each gripper
    commanded its measured opening, with the joint target given instead of solved for.  The
    simulator moves a joint about 0.2 rad in one action: a return from a short reach took 5,
    and of 135 returns in one sweep half were still under way after 10 (the limit then).
    """

    if arm not in (*ARMS, "both"):
        return {"error": "arm must be 'left', 'right' or 'both'"}
    arms = ARMS if arm == "both" else (arm,)

    def error_of(state: dict[str, Any]) -> float:
        gaps = [0.0]
        for name in arms:
            gaps += [
                abs(a - b) for a, b in zip(_joints(state, name), start_joints[name], strict=True)
            ]
        return max(gaps)

    state = _obs(primitives)["state"]
    error = error_of(state)
    steps_used = 0
    status: dict[str, Any] = {}
    lifted: dict[str, float] = {}
    for name in arms if lift and error > tol else ():
        q = _joints(state, name)
        if max(abs(a - b) for a, b in zip(q, start_joints[name], strict=True)) <= tol:
            continue
        pose = _pose_of(name, q)
        if pose[2, 3] >= HOME_LIFT_BELOW:
            continue
        for dz in (HOME_LIFT_M, HOME_LIFT_M * 2 / 3, HOME_LIFT_M / 3):
            up = pose.copy()
            up[2, 3] += dz
            ways, why = kin.line_path(name, q, up)
            if why is None:
                for way in _followable(q, ways):
                    primitives._check_cancelled()
                    state, status = _act(primitives, state, {name: way}, {})
                    steps_used += 1
                    if _spent(status):
                        break
                lifted[name] = round(dz, 3)
                break
        if _spent(status):
            break
    error = error_of(state)
    swing = 0
    while error > tol and swing < max_steps and not _spent(status):
        primitives._check_cancelled()
        state, status = _act(primitives, state, {name: start_joints[name] for name in arms}, {})
        steps_used += 1
        swing += 1
        error = error_of(state)
    out = {
        "arm": arm,
        "reached": error <= tol,
        "max_joint_error_rad": round(error, 4),
        "steps_used": steps_used,
    }
    if lifted:
        out["lifted_m"] = lifted
    return out


# ---------------------------------------------------------------------------
# perception
# ---------------------------------------------------------------------------


def _camera(obs: dict[str, Any], camera: str) -> dict[str, Any] | None:
    return (obs.get("vision") or {}).get(camera)


def extrinsic_of(cam: dict[str, Any]) -> Any:
    """A camera's pose in the world (4 x 4): RoboDojo names it ``extrinsic_matrix``,
    XPolicyLab's observation format ``extrinsics_matrix``."""

    pose = cam.get("extrinsic_matrix")
    return cam.get("extrinsics_matrix") if pose is None else pose


def _cells(xy: np.ndarray, cell: float = FOOTPRINT_CELL_M) -> np.ndarray:
    """One point per occupied grid cell (the mean of the points in it): the footprint with
    the same weight everywhere."""

    _, cell_of, count = np.unique(
        np.floor(xy / cell).astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    cell_of = cell_of.reshape(-1)
    sums = np.stack([np.bincount(cell_of, weights=xy[:, i]) for i in (0, 1)], axis=1)
    return sums / count[:, None]


def _footprint(xy: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """A footprint's rectangle: the heading of its long side (degrees from +x, -90 .. 90), its
    length and width, and its centre.

    Every occupied cell counts once, so the answer does not depend on how densely each part
    of the object was seen.  A footprint clearly longer one way lies along its principal
    axes (a T, a hammer, a shoe: their smallest rectangle can sit askew).  A square or a
    circle has no principal axis: there the rectangle of least area over all headings is
    taken, which finds the sides of a square.
    """

    cells = _cells(xy)
    trim = [FOOTPRINT_TRIM, 100.0 - FOOTPRINT_TRIM]

    def extents(deg: float) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray]:
        a = math.radians(deg)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        (ul, uh), (vl, vh) = np.percentile(cells @ u, trim), np.percentile(cells @ v, trim)
        return float((uh - ul) * (vh - vl)), ul, uh, vl, vh, u, v

    spread, axes = np.linalg.eigh(np.cov((cells - cells.mean(axis=0)).T))
    if spread[1] >= LONG_FOOTPRINT * max(float(spread[0]), 1e-12):
        heading = math.degrees(math.atan2(axes[1, 1], axes[0, 1]))
    else:
        coarse = min(np.arange(0.0, 90.0, 2.0), key=lambda d: extents(d)[0])
        heading = min(np.arange(coarse - 2.0, coarse + 2.01, 0.25), key=lambda d: extents(d)[0])
    _, ul, uh, vl, vh, u, v = extents(heading)
    centre = u * (ul + uh) / 2 + v * (vl + vh) / 2
    length, width = uh - ul, vh - vl
    if width > length:
        length, width, heading = width, length, heading + 90.0
    return (heading + 90.0) % 180.0 - 90.0, float(length), float(width), centre


def _far_side(pts: np.ndarray) -> np.ndarray:
    """Footprint points (N x 2) of what the camera cannot see of a round object.

    A camera sees the near half of an upright round object, so its visible points end
    at the middle and their footprint sits towards the camera: in the self-built test scene
    the centre of an upright cylinder was 6 to 14 mm off and its far edge up to 2 cm short.
    Each horizontal slice whose visible points lie on a circular arc is completed to the full
    circle, provided the circles of the object share one upright axis.  Flat-sided objects are
    left alone: their slices are not arcs, and their tops, which the camera does see, cover
    them.  So is a rounded body that is not round about an upright axis.
    """

    circles = []
    for low in np.arange(kin.TABLE_Z + 0.004, float(pts[:, 2].max()), SLICE_M):
        xy = pts[(pts[:, 2] >= low) & (pts[:, 2] < low + SLICE_M), :2]
        if len(xy) < 15:
            continue
        # algebraic circle fit: |p|^2 = 2 c.p + (r^2 - |c|^2)
        sol, *_ = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy**2).sum(axis=1), rcond=None)
        centre = sol[:2]
        radius = math.sqrt(max(float(sol[2] + centre @ centre), 0.0))
        if not ROUND_MIN_RADIUS_M <= radius <= ROUND_MAX_RADIUS_M:
            continue
        rms = float(np.sqrt(((np.linalg.norm(xy - centre, axis=1) - radius) ** 2).mean()))
        angles = np.sort(np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0]))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * math.pi])
        arc = 360.0 - math.degrees(float(gaps.max()))  # what the points cover of the circle
        if rms <= ROUND_FIT * radius and arc >= ROUND_MIN_ARC_DEG:
            circles.append((centre, radius))
    if len(circles) >= 3:
        # The slices of a round object share an axis: a circle off it is a misfit.  And when no
        # more than half of them share one, the object is not round about an upright axis, and
        # fitting the few alike circles would overstate its width.
        axis = np.median(np.array([c for c, _ in circles]), axis=0)
        alike = [(c, r) for c, r in circles if np.linalg.norm(c - axis) <= ROUND_AXIS_M]
        circles = alike if 2 * len(alike) > len(circles) else []
    turn = np.linspace(0.0, 2 * math.pi, 90, endpoint=False)
    ring = np.c_[np.cos(turn), np.sin(turn)]
    return np.vstack([c + r * ring for c, r in circles]) if circles else np.zeros((0, 2))


def object_geometry(points: np.ndarray) -> dict[str, Any] | None:
    """Extent, heading and heights of an object from its visible surface points (N x 3)."""

    pts = points[points[:, 2] > kin.TABLE_Z + 0.004]  # the table seen through gaps in the mask
    if len(pts) < 12:
        return None
    med = np.median(pts[:, :2], axis=0)
    spread = np.median(np.linalg.norm(pts[:, :2] - med, axis=1))
    keep = np.linalg.norm(pts[:, :2] - med, axis=1) <= max(4.0 * spread, 0.03)
    pts = pts[keep]  # pixels of other things at the mask's edge
    top = float(np.percentile(pts[:, 2], 97))
    low = float(pts[:, 2].min())
    standing = pts[pts[:, 2] > low + FOOT_M] if top - low > FOOT_MIN_HEIGHT_M else pts
    heading, length, width, mid = _footprint(np.vstack([standing[:, :2], _far_side(pts)]))
    across_heading = (heading + 180.0) % 180.0 - 90.0
    return {
        "center_xyz": [
            round(float(mid[0]), 4),
            round(float(mid[1]), 4),
            round((top + kin.TABLE_Z) / 2, 4),
        ],
        "top_z": round(top, 4),
        "height_m": round(top - kin.TABLE_Z, 4),
        "length_m": round(length, 4),
        "width_m": round(width, 4),
        "long_axis_deg": round(heading, 1),
        # pointing straight down, this yaw closes the fingers across the narrow side
        "grasp_yaw": round(across_heading, 1),
        "points": int(len(pts)),
    }


# ---------------------------------------------------------------------------
# perception without a depth image (RoboDojo's evaluation client sends none by default)
# ---------------------------------------------------------------------------

_WRISTS = {"cam_left_wrist": "left", "cam_right_wrist": "right"}


def _shown(obs: dict[str, Any]) -> dict[str, Any]:
    """The robot state an observation's pictures show: its own, since RoboDojo's evaluation
    client renders the current state before it captures."""

    return obs.get("state") or {}


def _view(camera: str, state: dict[str, Any]) -> sight.View | None:
    """A camera's pose from the state alone: the head camera is fixed, a wrist camera rides on
    its arm's end-effector link."""

    if camera == "cam_head":
        return sight.head_view()
    arm = _WRISTS.get(camera)
    pose = state.get(f"{arm}_ee_pose") if arm else None
    if pose is None:
        return None
    return sight.wrist_view([float(v) for v in np.ravel(pose)[:7]])


def _scene(primitives: Any, obs: dict[str, Any]) -> dict[str, Any]:
    """What has been measured in the images of this observation (kept until they change)."""

    marks = []
    for name in sorted(obs.get("vision") or {}):
        color = (obs["vision"][name] or {}).get("color")
        if color is not None:
            marks.append(zlib.crc32(np.ascontiguousarray(np.asarray(color)[::8, ::8]).tobytes()))
    key = tuple(marks)
    scene = getattr(primitives, "_scene", None)
    if not isinstance(scene, dict) or scene.get("key") != key:
        scene = {"key": key, "regions": []}
        try:
            primitives._scene = scene
        except AttributeError:
            pass
    return scene


def _heights(primitives: Any) -> dict[str, Any]:
    known = getattr(primitives, "_measured_heights", None)
    if known is None:
        known = {}
        try:
            primitives._measured_heights = known
        except AttributeError:
            pass
    return known


def _geometry_quality(reason: str = "geometry_unavailable") -> dict[str, Any]:
    """Machine-readable geometry quality; SAM segmentation scores are separate."""

    return {
        "source": "unavailable", "views": 0, "match": None,
        "shape_model": None, "remembered": False, "outgrown": False,
        "warnings": [reason], "occluded_cameras": [], "height_usable": False,
    }


def _geometry_warning(quality: dict[str, Any], reason: str) -> None:
    if reason not in quality["warnings"]:
        quality["warnings"].append(reason)
    quality["height_usable"] = False


def _geometry_source(primitives: Any, obs: dict[str, Any], camera: str) -> dict[str, Any]:
    """Freeze provenance from the observation being measured, before SAM calls."""

    info = (obs.get("additional_info") or {}).get("robodojo") or {}
    def step(value: Any) -> int | None:
        return int(value) if isinstance(value, (int, np.integer)) and not isinstance(value, bool) else None
    return {
        "measurement_id": f"measurement_{uuid4().hex}",
        "native_step": step(getattr(primitives, "_geometry_native_step", None)),
        "observation_step": step(info.get("step")) if isinstance(info, dict) else None,
        "primary_camera": camera, "used_cameras": [],
        "geometry_reference": "table_supported", "height_source": None,
    }


def _height_identity(obs: dict[str, Any], camera: str, mask: np.ndarray, view: sight.View) -> str | None:
    """Conservative reuse: identical primary pixels, mask and calibrated pose.

    A text query is not an object ID. Changed observations must be remeasured;
    legacy height-only caches cannot establish identity and are not reused.
    """

    color = ((obs.get("vision") or {}).get(camera) or {}).get("color")
    if color is None:
        return None
    digest = hashlib.sha256(camera.encode("utf-8"))
    for value in (color, mask, view.pose):
        array = np.ascontiguousarray(value)
        digest.update(str((array.shape, array.dtype.str)).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _behind_robot(mask: np.ndarray, outline: np.ndarray) -> bool:
    """Whether the robot's outline runs along the mask's edge: it then hides part of the object."""

    return sight.mask_has_occluded_rim(
        mask, outline, rim_px=RIM_PX, min_share=HIDDEN_RIM_SHARE,
    )


def _measure_in_colour(
    primitives: Any,
    obs: dict[str, Any],
    camera: str,
    mask: np.ndarray,
    text_prompt: str | None,
    min_score: float,
    *,
    source: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """An object's geometry from its mask in ``camera`` and whatever the other cameras show of it.

    The other cameras are asked for the object twice: by the same words, and by the pixels
    where points of the first mask's rays fall in their image (:func:`.robodojo_sight.seeds`);
    :func:`.robodojo_sight.measure` takes of those masks the one that is the same object.
    Returns the geometry (``object_geometry`` of the surface points) and what was seen.
    """

    state = _shown(obs)
    vision = obs.get("vision") or {}
    source = deepcopy(source) if source is not None else _geometry_source(primitives, obs, camera)
    quality = _geometry_quality()
    seen: dict[str, Any] = {"views": 1, "geometry_quality": quality, "source": source}
    view = _view(camera, state)
    if view is None:
        quality["warnings"] = ["camera_pose_unavailable"]
        return None, seen
    first = sight.Sight(view, mask, camera=camera)
    sam3 = getattr(primitives, "sam3_client", None)
    others = []
    spots = sight.seeds(first)
    for name in vision:
        if name == camera or sam3 is None:
            continue
        other = _view(name, state)
        color = (vision[name] or {}).get("color")
        if other is None or color is None:
            continue
        robot = sight.robot_pixels(other, state, own=_WRISTS.get(name))
        masks = []
        if text_prompt:
            res = sam3.segment(color, text_prompt=text_prompt, min_score=min_score)
            if res.found:
                masks.append(np.asarray(res.mask, dtype=bool))
        tried: list[tuple[int, int]] = []
        if len(spots):
            r, c, depth = other.project(spots)
            for ri, ci, di in zip(r, c, depth, strict=True):
                at = (int(round(float(ri))), int(round(float(ci))))
                inside = 0 <= at[0] < other.shape[0] and 0 <= at[1] < other.shape[1]
                if di <= 0.02 or not inside or robot[at]:
                    continue
                if any(abs(at[0] - a) + abs(at[1] - b) < SEED_APART_PX for a, b in tried):
                    continue
                if any(m[at] for m in masks):
                    continue  # the mask there is already a candidate
                tried.append(at)
                res = sam3.segment(color, point=[at[0], at[1]], min_score=min_score)
                if res.found:
                    masks.append(np.asarray(res.mask, dtype=bool))
        if masks:
            others.append([sight.Sight(other, m, robot, camera=name) for m in masks])
    key = " ".join(str(text_prompt or "").lower().split())
    cached = _heights(primitives).get(key) if key else None
    identity = _height_identity(obs, camera, mask, view)
    cache_matches = (
        isinstance(cached, dict) and identity is not None
        and cached.get("identity") == identity and isinstance(cached.get("source"), dict)
    )
    known = cached.get("height") if cache_matches else None
    if cached is not None and not cache_matches:
        source["cache_rejected"] = "object_identity_unmatched"
        _heights(primitives).pop(key, None)
    _demo_event(
        primitives,
        "robodojo_sight.measure",
        f"由 {camera} 掩码和 {len(others)} 个其他相机视角建立射线候选",
        "running",
    )
    res = sight.measure(first, others, known=known)
    if res is None:
        _demo_event(primitives, "robodojo_sight.measure", "没有得到足够的桌面候选", "error")
        return None, seen
    seen["views"] = int(res["views"])
    remembered = bool(res.get("remembered"))
    match = res.get("match")
    match = float(match) if match is not None and math.isfinite(float(match)) else None
    rough = seen["views"] >= 2 and (match is None or match < ROUGH_MATCH)
    quality.update(
        source=("cached_height" if remembered else
                "rough_multiview" if rough else
                "fresh_multiview" if seen["views"] >= 2 else "single_view"),
        views=seen["views"], match=match, shape_model=res.get("kind"),
        remembered=remembered, outgrown=bool(res.get("outgrown")), warnings=[],
        occluded_cameras=list(res.get("occluded_cameras") or []),
        height_usable=False,
    )
    source["used_cameras"] = list(res.get("used_cameras") or [])
    source["height_source"] = (
        deepcopy(cached["source"]["height_source"])
        if remembered and cache_matches and cached["source"].get("height_source")
        else {key: deepcopy(source[key]) for key in
              ("measurement_id", "native_step", "observation_step", "used_cameras")}
    )
    if remembered:
        _geometry_warning(quality, "cached_height")
    elif seen["views"] < 2:
        _geometry_warning(quality, "single_view_height_estimate")
    elif rough:
        _geometry_warning(quality, "rough_multiview_match")
    if res.get("outgrown"):
        _geometry_warning(quality, "previous_height_no_longer_fits")
    if res.get("search_boundary"):
        _geometry_warning(quality, "height_search_boundary")
    if res.get("clipped_view"):
        _geometry_warning(quality, "view_clipped_at_image_edge")
    if res.get("robot_overlap"):
        _geometry_warning(quality, "measured_mask_overlaps_robot")
    if res.get("occluded_view"):
        _geometry_warning(quality, "contributing_view_occluded")
    if len(source["used_cameras"]) != seen["views"]:
        _geometry_warning(quality, "camera_provenance_incomplete")
    outline = sight.robot_pixels(view, state, own=_WRISTS.get(camera), scale=1.0, between=False)
    if _behind_robot(np.asarray(mask, dtype=bool), outline):
        _geometry_warning(quality, "primary_view_occluded")
        if camera not in quality["occluded_cameras"]:
            quality["occluded_cameras"].append(camera)
    quality["height_usable"] = quality["source"] == "fresh_multiview" and not quality["warnings"]
    _demo_event(
        primitives,
        "robodojo_sight.measure",
        f"候选测量完成：{res['kind']}，高度 {res['height_m']:.3f} m，{res['views']} 个视角",
        "done",
    )
    if res["views"] == 1 and not res.get("remembered"):
        # one camera, nothing to check it against: has the robot got in front of the object?
        outline = sight.robot_pixels(view, state, own=_WRISTS.get(camera), scale=1.0, between=False)
        if _behind_robot(np.asarray(mask, dtype=bool), outline):
            if res.get("outgrown"):
                # two cameras measured it taller than what shows now: the rest is behind the arm
                seen["hidden"] = (
                    "the robot's arm hides part of it now (move the arm away and locate again)"
                )
                _geometry_warning(quality, "geometry_hidden")
                quality["source"] = "unavailable"
                return None, seen
            seen["guess"] = (
                "one camera sees it and the robot's arm is in front of part of it: its size and "
                "place may be off (move the arm away and locate again)"
            )
            points = np.asarray(res["points"], dtype=np.float64)
            return object_geometry(points), seen
    if res["views"] >= 2:
        if rough:
            seen["guess"] = (
                "the cameras agree only roughly: its height may be centimetres off "
                "(locate it again from above before a grasp)"
            )
    elif res.get("remembered"):
        seen["guess"] = "its height as measured before"
    else:
        seen["guess"] = (
            "one camera sees it: its height is a guess (locate it again from above before a grasp)"
        )
    points = np.asarray(res["points"], dtype=np.float64)
    _demo_event(
        primitives,
        "object_geometry",
        f"从 {len(points)} 个表面点计算中心、顶部和抓取朝向",
        "running",
    )
    geometry = object_geometry(points)
    if geometry is not None:
        values = [*geometry.get("center_xyz", []), *(geometry.get(key) for key in
                  ("top_z", "height_m", "length_m", "width_m"))]
        if (len(values) != 7 or any(value is None or not math.isfinite(float(value)) for value in values)
                or any(float(geometry[key]) <= 0 for key in ("height_m", "length_m", "width_m"))):
            geometry = None
    if geometry is None:
        _geometry_warning(quality, "geometry_unavailable")
        quality["source"] = "unavailable"
    elif key and identity is not None and quality["height_usable"]:
        _heights(primitives)[key] = {
            "height": (float(res["height_m"]), str(res["kind"]), res["match"]),
            "identity": identity, "source": deepcopy(source),
        }
    if geometry is not None:
        _demo_event(
            primitives,
            "object_geometry",
            (
                f"center_xyz={geometry['center_xyz']}，top_z={geometry['top_z']:.3f} m，"
                f"grasp_yaw={geometry['grasp_yaw']:.1f}°"
            ),
            "done",
        )
    _scene(primitives, obs)["regions"].append(
        {"camera": camera, "rows": res["rows"], "cols": res["cols"], "points": points}
    )
    return geometry, seen


def probe(primitives: Any, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows, without a depth image.

    The object under the pixel is segmented from that pixel and measured as ``locate`` measures
    one; the answer is where the pixel's ray meets it.  A pixel on nothing that stands out
    (the table, or something too flat to measure) is where its ray meets the table.
    """

    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    state = _shown(obs)
    view = _view(camera, state)
    if view is None:
        return {"error": f"no pose for camera {camera!r} in the state"}
    row, col = int(row), int(col)
    if not (0 <= row < view.shape[0] and 0 <= col < view.shape[1]):
        return {
            "error": f"pixel [{row}, {col}] is outside the {view.shape[0]} x {view.shape[1]} image"
        }

    def answer(xyz: np.ndarray, surface: str) -> dict[str, Any]:
        depth = float(-((xyz - view.pos) @ view.rot)[2])
        return {
            "camera": camera,
            "pixel": [row, col],
            "world_xyz": [round(float(v), 4) for v in xyz],
            "depth_m": round(depth, 4),
            "surface": surface,
        }

    def on_table() -> dict[str, Any]:
        xy, ok = view.on_plane(np.array([row]), np.array([col]), kin.TABLE_Z)
        x, y = float(xy[0, 0]), float(xy[0, 1])
        on = kin.TABLE_X[0] - 0.01 <= x <= kin.TABLE_X[1] + 0.01
        on = on and kin.TABLE_Y[0] - 0.01 <= y <= kin.TABLE_Y[1] + 0.01
        if not ok[0] or not on:
            return {"error": "the pixel looks past the table: there is no depth image to say where"}
        return answer(np.array([x, y, kin.TABLE_Z]), "table")

    def in_region(region: dict[str, Any]) -> dict[str, Any] | None:
        if region["camera"] != camera or len(region["rows"]) == 0:
            return None
        gap = (region["rows"] - row) ** 2 + (region["cols"] - col) ** 2
        i = int(np.argmin(gap))
        if gap[i] > PROBE_REACH_PX**2:
            return None
        if gap[i] == 0:
            return answer(region["points"][i], "object")
        # between measured pixels: this pixel's own ray, as far out as its neighbour's point
        d = view.rays(np.array([row]), np.array([col]))[0]
        depth = float(-((region["points"][i] - view.pos) @ view.rot)[2])
        return answer(view.pos + d * depth, "object")

    scene = _scene(primitives, obs)
    for region in scene["regions"]:
        hit = in_region(region)
        if hit is not None:
            return hit
    for flat in scene.get("flat", ()):
        if flat["camera"] == camera and flat["mask"][row, col]:
            return on_table()
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return on_table()
    res = sam3.segment(color, point=[row, col], min_score=0.0)
    mask = np.asarray(res.mask, dtype=bool) if res.found else None
    if mask is None or not mask[row, col] or mask.sum() > PROBE_TABLE_SHARE * mask.size:
        if mask is not None and mask[row, col]:
            scene.setdefault("flat", []).append({"camera": camera, "mask": mask})
        return on_table()
    geo, _seen = _measure_in_colour(primitives, obs, camera, mask, None, 0.0)
    if geo is not None:
        hit = in_region(scene["regions"][-1])
        if hit is not None:
            return hit
    scene.setdefault("flat", []).append({"camera": camera, "mask": mask})
    return on_table()




def back_project(primitives: Any, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows, from the colour images alone (:func:`probe`)."""

    if _camera(_obs(primitives), camera) is None:
        return {"error": f"camera {camera!r} not in observation"}
    return probe(primitives, row, col, camera)




def locate(
    primitives: Any,
    text_prompt: str,
    camera: str = "cam_head",
    min_score: float = 0.2,
) -> dict[str, Any]:
    """Segment an object by text and measure it in 3D from its masks in the colour cameras."""

    source = _geometry_source(primitives, {}, camera)
    def unavailable(reason: str, error: str | None = None) -> dict[str, Any]:
        result = {
            "camera": camera, "found": False, "text_prompt": text_prompt,
            "geometry_quality": _geometry_quality(reason), "source": deepcopy(source),
        }
        if error:
            result["error"] = error
        return result

    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return unavailable("invalid_query", "text_prompt must be a non-empty string")
    _demo_event(
        primitives,
        "robo.locate",
        f"目标提示词：{text_prompt.strip()}；主视角：{camera}",
        "running",
    )
    try:
        obs = _obs(primitives)
    except Exception as exc:  # read-only failure still carries unknown provenance
        return unavailable("observation_unavailable", f"{type(exc).__name__}: {exc}")
    source = _geometry_source(primitives, obs, camera)
    cam = _camera(obs, camera)
    if cam is None:
        return unavailable("camera_unavailable", f"camera {camera!r} not in observation")
    color = cam.get("color")
    if color is None:
        return unavailable("image_unavailable", "camera color image missing")
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return unavailable("sam3_unavailable", "sam3_client not configured")
    _demo_event(
        primitives,
        "sam3_local.LocalSam3.segment",
        f"SAM3 文本分割：{text_prompt.strip()}（{camera}）",
        "running",
    )
    try:
        res = sam3.segment(color, text_prompt=text_prompt, min_score=float(min_score))
    except Exception as exc:
        return unavailable("segmentation_failed", f"{type(exc).__name__}: {exc}")
    _demo_event(
        primitives,
        "sam3_local.LocalSam3.segment",
        (
            f"主视角分割 {'命中' if res.found else '未命中'}，"
            f"置信度 {res.score if res.score is not None else 0:.3f}"
        ),
        "done" if res.found else "error",
    )
    if not res.found:
        return unavailable("object_not_found")
    mask = np.asarray(res.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    out: dict[str, Any] = {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3),
        "area_px": int(mask.sum()),
        "centroid_rc": [int(rows.mean()), int(cols.mean())] if len(rows) else None,
        "geometry_quality": _geometry_quality(), "source": source,
    }
    view = _view(camera, _shown(obs))
    if view is not None:
        outline = sight.robot_pixels(
            view, _shown(obs), own=_WRISTS.get(camera), scale=1.0, between=False
        )
        share = float(outline[mask].mean()) if mask.any() else 0.0
        if share > 0:
            out["robot_px_fraction"] = round(share, 3)
        if share >= ROBOT_MASK_SHARE and float(res.score) < ROBOT_MASK_SCORE:
            out["views"] = 1
            out["geometry_error"] = "the mask lies on the robot's own arm or gripper"
            out["geometry_quality"] = _geometry_quality("mask_on_robot")
            return out
    try:
        geo, seen = _measure_in_colour(
            primitives, obs, camera, mask, text_prompt, float(min_score), source=source,
        )
    except Exception as exc:
        out["geometry_error"] = f"{type(exc).__name__}: {exc}"
        out["geometry_quality"] = _geometry_quality("measurement_failed")
        return out
    out["views"] = seen["views"]
    out["geometry_quality"] = seen["geometry_quality"]
    out["source"] = seen["source"]
    if seen.get("guess"):
        out["height_guess"] = seen["guess"]
    if geo is None:
        out["geometry_error"] = (
            seen.get("hidden") or "too little of it above the table (flat, far or hidden)"
        )
        _geometry_warning(out["geometry_quality"], "geometry_unavailable")
        out["geometry_quality"]["source"] = "unavailable"
        return out
    x, y = float(geo["center_xyz"][0]), float(geo["center_xyz"][1])
    if not (
        kin.TABLE_X[0] - OFF_TABLE_M <= x <= kin.TABLE_X[1] + OFF_TABLE_M
        and kin.TABLE_Y[0] - OFF_TABLE_M <= y <= kin.TABLE_Y[1] + OFF_TABLE_M
    ):
        out["geometry_error"] = "what the mask shows is not on the table"
        _geometry_warning(out["geometry_quality"], "outside_table_reference")
        out["geometry_quality"]["source"] = "unavailable"
        _heights(primitives).pop(" ".join(text_prompt.lower().split()), None)
        return out
    out.update(geo)
    _demo_event(primitives, "robo.locate", "无深度多视角测量完成", "done")
    return out


__all__ = [
    "GRIP_SPAN_M",
    "GRIP_ZERO_M",
    "HOLD_MIN_OPENING",
    "HOME_MAX_ACTIONS",
    "HOME_TOL_RAD",
    "back_project",
    "extrinsic_of",
    "grip",
    "home",
    "locate",
    "move_pose",
    "object_geometry",
    "probe",
]
