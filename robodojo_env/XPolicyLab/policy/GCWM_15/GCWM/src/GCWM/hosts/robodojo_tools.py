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
``grip``         a full gripper stroke, repeated until the fingers stop, with what they hold;
``locate``       an object's 3D extent, heading and top from its masks in the colour cameras
                 (:mod:`.robodojo_sight`);
``back_project`` the world point a pixel shows;
``home``         the joints the episode started with.

Each native action is one ``env.step`` and counts against the episode's budget; a tool stops
at the step limit.  :class:`.robodojo_native.NativeToolkit` binds them to an environment.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import combinations, product
from typing import Any

import numpy as np

from ..grasp_geometry import assess_grasp, grasp_bounds
from ..gripper import MAX_GAP_MM, closure_width_m, joint_gap_mm, measured_joints
from ..preview_search import transfer_giver
from ..robodojo import (
    HOME_MAX_ACTIONS, HOME_TOL_RAD, MOVE_TOL_DEG, MOVE_TOL_M, MOVE_TOL_MM,
    _grip_args, _move_tolerances, _speed, _wait_steps,
)
from . import motion_pace, preview_ik
from . import robodojo_kinematics as kin
from . import robodojo_sight as sight
from . import slide_guard
from .dispatch_audit import DispatchRejected
from .failed_prefix import FailedPrefixes
from .retention_watch import RetentionWatch

ARMS = kin.ARMS
#: Extra native actions at the end of a motion while the joints settle on the target.
SETTLE_ACTIONS = 8
# Only for recognizing a retry already past contact onset. The total
# endpoint overshoot budget is 0.1 mrad (at most 0.1 mm at 1 m radius).
SETTLE_OVERRUN_RAD = 1e-4
#: The motion has arrived when the grasp point is this close (metres) and turned this little.
ARRIVE_M = MOVE_TOL_M
ARRIVE_DEG = MOVE_TOL_DEG
# Do not allow a load-bearing wrist to make a large swing while both hands are occupied.
DUAL_LOAD_TURN_DEG = 45.0
#: A gripper stroke stops when the opening changes less than this in one action.
GRIP_STILL = 0.004
GRIP_MAX_ACTIONS = 10
#: Largest joint change commanded in one action of a joint-space swing (radians).
JOINT_STEP_RAD = 0.15
#: Search bounds for an approximate IK candidate. Execution still requires arrival accuracy.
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
#: Only suggest a half-turn for an empty jaw this open, and only during preview.
OPEN_FOR_HALF_TURN = 0.9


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


def _opening(state: dict[str, Any], arm: str, *, default=0.0) -> float:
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
        return default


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
    *,
    acting: Sequence[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Send a native action, retaining each support arm's established setpoint."""

    action: dict[str, list[float]] = {}
    active_arms = joints.keys() if acting is None else acting
    held = getattr(primitives, "_holds", {})
    for arm in ARMS:
        q = joints.get(arm)
        g = grips.get(arm)
        if arm in held and arm not in active_arms:
            q, g = held[arm]
        action[f"{arm}_arm_joint_state"] = [
            float(v) for v in (q if q is not None else _joints(state, arm))
        ]
        if g is None:
            g = _keep(primitives, state, arm)
        action[f"{arm}_ee_joint_state"] = [float(g)]
    was_pending = getattr(primitives, "endpoint_pending", None)
    if was_pending is not None:
        primitives.endpoint_pending = True
    try:
        _obs_step, _reward, done, info = primitives.env.step(action)
        obs = _obs(primitives)
    except DispatchRejected:
        # This command never left the queue. Keep the last measured grip and endpoint.
        if was_pending is not None:
            primitives.endpoint_pending = was_pending
        raise
    except Exception:
        # The simulator may have acted even when its reply was lost. A changed
        # setpoint is unknown; a hand commanded to keep squeezing still owns it.
        getattr(primitives, "_carry_references", {}).clear()
        commands = getattr(primitives, "_grip_commands", {}).copy()
        readback = getattr(primitives, "_grip_readback", {}).copy()
        uncertain = getattr(primitives, "_uncertain_grips", {}).copy()
        for arm in ARMS:
            before = _opening(state, arm)
            previous = held[arm][1] if arm in held else commands.get(arm, before)
            sent = action[f"{arm}_ee_joint_state"][0]
            if arm not in uncertain and previous == sent:
                commands[arm], readback[arm] = sent, None
            else:
                commands.pop(arm, None)
                readback.pop(arm, None)
                held.pop(arm, None)
                uncertain[arm] = before
        try:
            primitives._grip_commands, primitives._grip_readback = commands, readback
            primitives._uncertain_grips = uncertain
        except AttributeError:
            pass  # Preserve the original transport error on stateless adapters.
        raise
    try:
        primitives._grip_commands = {arm: action[f"{arm}_ee_joint_state"][0] for arm in ARMS}
        primitives._grip_readback = {arm: _opening(obs["state"], arm) for arm in ARMS}
        if getattr(primitives, "_uncertain_grips", None):
            primitives._uncertain_grips.clear()
    except AttributeError:  # An adapter without writable attributes can still use measured KEEP.
        pass
    for arm in active_arms:
        if arm not in held:
            continue
        opening = action[f"{arm}_ee_joint_state"][0]
        if opening > held[arm][1]:
            del held[arm]
        else:
            # Keep the pose actually reached, including a partially completed carry.
            held[arm] = _joints(obs["state"], arm), opening
    status = (info.get("status") or {}) if isinstance(info, dict) else {}
    return obs["state"], {**status, "over": True} if done else status


def _observed_grip(primitives, state, arm):
    measured = _opening(state, arm)
    before = getattr(primitives, "_uncertain_grips", {}).get(arm)
    if before is not None and abs(measured - before) <= GRIP_STILL:
        raise RuntimeError(f"Unconfirmed {arm} gripper command: unchanged feedback. "
                           "Inspect the hand and explicitly choose its gripper target before continuing.")
    return measured


def _keep(primitives: Any, state: dict[str, Any], arm: str) -> float:
    """Retain the native setpoint while opening or squeezing a load."""

    held = getattr(primitives, "_holds", {})
    if arm in held:
        return held[arm][1]
    measured = _observed_grip(primitives, state, arm)
    last = (getattr(primitives, "_grip_commands", None) or {}).get(arm)
    if last is None:
        return measured
    readbacks = getattr(primitives, "_grip_readback", None) or {}
    # A short arm motion can finish mid-stroke. Its own feedback is still native-owned.
    if arm in readbacks and (readbacks[arm] is None or abs(measured - readbacks[arm]) <= GRIP_STILL):
        return last
    # A different opening between native actions can come from an external controller.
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
    current_rotation = kin.fk(arm, q)[:3, :3]
    t = np.eye(4)
    t[:3, :3], want = kin.requested_orientation(current_rotation, pitch, yaw, roll)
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


def _branch_path(arm, q, target, path, res, *, alternate=False):
    """Keep the requested path type and the original table and line checks."""
    near = res.pos_err_m <= NEAR_M and res.rot_err_deg <= NEAR_DEG
    if not res.ok and not near:
        return [], None, _unreachable(res), None
    if res.collides:
        return [], None, "every solution puts part of the arm into the table", None
    note = None
    goal = target
    if not res.ok:
        goal = _pose_of(arm, res.q)
        if alternate:
            note = ("alternate wrist path within tolerance "
                    f"({res.pos_err_m * 1000:.2f} mm, {res.rot_err_deg:.2f} deg at IK target)")
        else:
            note = (
                f"the exact pose is out of reach; the closest one is {res.pos_err_m:.3f} m "
                f"and {res.rot_err_deg:.0f} deg from it"
            )
    if path in ("line", "auto"):
        ways, why = preview_ik.line(arm, q, goal)
        if why is None:
            return _followable(q, ways), "line", None, note
        if path == "line":
            return [], "line", why + " (the target itself is reachable: path='auto' swings)", None
    if not _joint_path_clear(arm, q, res.q):
        return [], "joint", "the joint-space swing to this pose passes through the table", None
    return _followable(q, [res.q]), "joint", None, note


def _path_travel(arm, q, ways):
    """Total rotation and TCP travel, including motion between matching endpoints."""
    prev = kin.fk(arm, q)
    arc = distance = 0.
    for way in ways:
        pose = kin.fk(arm, way)
        arc += kin.rotation_error(prev[:3, :3], pose[:3, :3])
        distance += float(np.linalg.norm(kin.tcp(pose) - kin.tcp(prev)))
        prev = pose
    return arc, distance


def _plans(arm, q, target, path, start_joints, *, limits, loaded, turn, lite_mode=False):
    """Yield the preferred path, then other admissible loaded branches on demand.

    In particular, either wrist limit can approximate a requested rotation.
    Minimizing endpoint error alone can force a near-full turn on the way
    there or on the very next segment. Preview and execution choose the same
    endpoint from the current state; multi-segment preview continues from it.
    """
    solved = [] if loaded else None
    first = preview_ik.best(arm, target, q, start_joints[arm], candidates=solved)
    primary = _branch_path(arm, q, target, path, first)
    initial, mode, _, _ = primary
    if solved is None or (not initial and mode is None):
        yield primary
        return
    direct = bool(initial) and mode == "line" and _arrival(arm, initial[-1], target, limits)[2]
    if direct:
        yield primary  # No further work unless the sweep finds an obstruction.

    # Treat numerical variations of one IK branch as one path. An exact
    # straight-line waypoint solve is independent of the endpoint seed.
    branches = [first]
    for candidate in solved:
        if (candidate.collides or candidate.pos_err_m * 1000 > limits[0]
                or candidate.rot_err_deg > limits[1]):
            continue
        if any(max(abs(a - b) for a, b in zip(candidate.q, old.q, strict=True)) <= JOINT_STEP_RAD
               for old in branches):
            continue
        branches.append(candidate)
    ranked = []
    refusal = primary
    for branch in branches:
        if branch is first:
            if direct:
                continue
            route = primary
        else:
            if first.ok and branch.ok and path == "line":
                continue
            mode = "joint" if first.ok and branch.ok and path == "auto" else path
            route = _branch_path(arm, q, target, mode, branch, alternate=True)
        ways, _, why, _ = route
        if why or not _arrival(arm, ways[-1], target, limits)[2]:
            continue
        arc, travel = _path_travel(arm, q, ways)
        # A directly requested half turn is legitimate. Only stop a winding
        # path that carries a load beyond a half turn AND adds a quarter turn.
        if arc > 180. + ARRIVE_DEG and arc - turn > 90.:
            if lite_mode:
                # Keep the least desirable IK branch as a last resort.
                ranked.append((float("inf"), (ways, route[1], None, f"Wrist travel {arc:.0f} deg.")))
                continue
            reason = (f"loaded wrist would rotate {arc:.1f} deg for a {turn:.1f} deg change. "
                      "Change the approach or support the load and regrasp.")
            refusal = ([], "joint", reason, None)
            continue
        # Compare turns and TCP detours in line samples (8 degrees / 20 mm)
        # and native steps. Slowing a move adds samples only after selection,
        # so reducing speed cannot switch to a different wrist branch.
        cost = arc / 8. + travel / .02 + len(ways)
        ranked.append((cost, route))
    if not ranked and not direct:
        yield refusal
    for _, route in sorted(ranked, key=lambda item: item[0]):
        yield route


def _unreachable(res: kin.IKResult) -> str:
    return (
        f"out of reach: the closest pose the arm can take is {res.pos_err_m:.3f} m and "
        f"{res.rot_err_deg:.0f} deg away"
    )


class _BatchIK:
    """Keep the first unreachable request in the actor's preference order."""

    def __init__(self):
        self._probe = None
        self._result = None
        self.failures = FailedPrefixes()

    def record(self, arm, q, xyz, want, start_joints, check_cancelled):
        if self._probe is None:
            # Later segments can change the projection. Snapshot the exact IK inputs.
            self._probe = (arm, tuple(q), tuple(map(float, xyz)), tuple(map(float, want)),
                           {arm: tuple(start_joints[arm])}, check_cancelled)

    def advice(self):
        """Optional endpoint suggestions for a failed search. Never a verified route."""
        if self._probe is None:
            return None
        if self._result is None:
            arm, q, xyz, angles, seeds, check = self._probe
            alts = _alternatives(arm, q, xyz, angles, seeds, check_cancelled=check)
            self._result = dict(arm=arm, xyz=list(xyz), pitch=angles[0], yaw=angles[1],
                                roll=angles[2], alternatives=alts)
        return self._result


_BATCH_IK = ContextVar("batch_ik", default=None)


@contextmanager
def batch_ik():
    """Defer nearby-pose searches within one batch of synchronous host previews."""
    batch = _BatchIK()
    token = _BATCH_IK.set(batch)
    try:
        yield batch
    finally:
        _BATCH_IK.reset(token)


def _alternatives(
    arm: str, q: Sequence[float], xyz: Sequence[float], want: tuple, start_joints,
    *, check_cancelled=None,
) -> list[str]:
    """Nearby poses that ARE reachable: a less steep pitch here, or this pose higher / lower."""

    def ok(p: tuple[float, float, float], angles: tuple[float, float, float]) -> bool:
        if check_cancelled is not None:
            check_cancelled()
        t = np.eye(4)
        t[:3, :3] = kin.orientation(*angles)
        t[:3, 3] = p
        res = preview_ik.best(arm, t, q, start_joints[arm])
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

    It turns a joint about 0.2 rad per action; an arm that then falls behind its waypoints is
    one that something stopped.
    """

    out: list[list[float]] = []
    a = np.asarray(q, float)
    for way in ways:
        b = np.asarray(way, float)
        n = max(1, math.ceil(float(np.max(np.abs(b - a))) / JOINT_STEP_RAD))
        out.extend(list(a + (b - a) * (i / n)) for i in range(1, n + 1))
        a = b
    return out


def _timed_path(q, ways, speed):
    """Keep every checked waypoint, distributing fractional extra steps across segments."""
    speed = _speed(speed)
    if speed == 1:
        return ways
    out = []
    a = np.asarray(q, float)
    for i, way in enumerate(ways, 1):
        b = np.asarray(way, float)
        count = math.ceil(i / speed) - len(out)
        out.extend((a + (b - a) * (j / count)).tolist() for j in range(1, count))
        out.append(way)
        a = b
    return out


def pause_open(primitives, arm):
    """Cancel an unfinished widening command at the measured gap without stepping."""
    if arm not in ARMS:
        return {"error": "pause_open needs a left or right arm"}
    measured = _observed_grip(primitives, _obs(primitives)["state"], arm)
    # Both KEEP and wait reuse native targets. An explicit hold also stores
    # its own target, which can override KEEP when the opposite arm moves.
    commands = getattr(primitives, "_grip_commands", {})
    if commands.get(arm, measured) > measured:
        commands[arm] = measured
        primitives._grip_readback[arm] = measured
    held = getattr(primitives, "_holds", {})
    if arm in held and held[arm][1] > measured:
        held[arm] = held[arm][0], measured
    return {"arm": arm, "opening": measured}


def hold(primitives, arm, active=True):
    """Remember or clear a support joint target without advancing physics."""
    if arm not in ARMS or type(active) is not bool:
        return {"error": "hold needs a left or right arm and a boolean active"}
    held = primitives._holds
    if active and arm not in held:
        state = _obs(primitives)["state"]
        command = getattr(primitives, "_grip_commands", {}).get(arm, _observed_grip(primitives, state, arm))
        held[arm] = _joints(state, arm), command
    elif not active:
        held.pop(arm, None)
    return {"arm": arm, "active": active}


def _joint_targets(primitives, state, acting=()):
    joints = {arm: _joints(state, arm) for arm in ARMS}
    for arm, target in getattr(primitives, "_holds", {}).items():
        if arm not in acting:
            joints[arm] = target[0]
    return joints


def _hold_targets(primitives, state, acting=()):
    joints = _joint_targets(primitives, state, acting)
    last = getattr(primitives, "_grip_commands", {}) or {}
    grips = {arm: last.get(arm, _observed_grip(primitives, state, arm)) for arm in ARMS}
    for arm, target in getattr(primitives, "_holds", {}).items():
        if arm not in acting:
            grips[arm] = target[1]
    return joints, grips


def _has_scene(scene):
    return bool(scene and (scene.get("obstacles") or scene.get("payloads")))


def _needs_sweep(state, scene, contact=None):
    # Removing the last scene box does not remove the physical table.
    return (_has_scene(scene) or contact is not None
            or any(kin.clearance_violations(a, _joints(state, a)) for a in ARMS))


def _collision(issue, *, supports_contact=False):
    details = getattr(issue, "details", None)
    candidate = getattr(issue, "contact_candidate", None)
    if supports_contact and details and candidate:
        note = (
            "Only if intended, check start and preview this segment with contact=contact_candidate."
            if candidate["start"] else
            "start=0 covers the full segment. Verify intended initial contact and preview again."
        )
        details = dict(details, contact_candidate=candidate, contact_note=note)
    return {"collision": details} if details else {}


def _segment(index, count):
    """Fraction of the whole commanded path, including unequal dual-arm durations."""
    return index / count, (index + 1) / count


def _settle_progress(interval, contact, origin, state, target):
    """A retry of the same waypoint can already be inside its contact window.

    Keep the first live sweep's origin until the target changes. Only credit
    measured travel of the named arm. The remaining sweep still has to pass.
    """
    if not origin or not contact or contact["obstacle"] in ("left_payload", "right_payload"):
        return interval
    lo, hi = interval
    arm, onset = contact["arm"], float(contact["start"])
    if arm not in origin or not lo < onset < hi:
        return interval
    start = np.asarray(origin[arm])
    delta = np.subtract(target[arm], start)
    current = np.asarray(_joints(state, arm))
    # Every joint must have crossed the original boundary on its own.
    # A residual past the end cannot be larger than the permitted tail
    # of that joint. This also rejects drift of an uncommanded joint.
    fraction = (onset - lo) / (hi - lo)
    boundary = start + delta * fraction
    end_q = np.asarray(target[arm])
    if not np.all(np.abs(current - end_q) <= np.abs(boundary - end_q)) or delta @ delta <= 1e-18:
        return interval
    # Minor servo overrun on a subset of axes must not erase measured
    # progress or contribute to it. Never clip FK or the actual live sweep.
    over = (current - end_q) * delta > 0
    if over.any() and (np.abs(current[over] - end_q[over]).sum() > SETTLE_OVERRUN_RAD
                       or (current - end_q) @ delta >= 0):
        return interval
    credited = np.where(over, end_q, current)
    u = float((credited - start) @ delta / (delta @ delta))
    expected = _pose_of(arm, start + u * delta)
    measured = _pose_of(arm, current)
    if (np.linalg.norm(measured[:3, 3] - expected[:3, 3]) > kin.IK_POS_TOL_M
            or kin.rotation_error(measured[:3, :3], expected[:3, :3]) > kin.IK_ROT_TOL_DEG):
        return interval
    # Also require physical approach, even if joint changes mostly turn the wrist.
    end = _pose_of(arm, target[arm])[:3, 3]
    travel = np.linalg.norm(end - _pose_of(arm, start)[:3, 3])
    if travel <= kin.IK_POS_TOL_M or np.linalg.norm(end - measured[:3, 3]) > travel * (1 - fraction):
        return interval
    return onset, hi


def _path_issue(primitives, start, target, spans, **checks):
    """Use the observation's feedback contract for every path and live recheck."""
    checks["lite_mode"] = _lite_mode(primitives)
    obs = primitives._last_obs
    measured = measured_joints(obs)
    if measured:
        # A missing joint reading is not a closed hand. Even projected commands
        # cannot establish actual clearance without a valid initial measurement.
        for arm in ARMS:
            if not 0. <= _opening(obs["state"], arm, default=math.nan) <= 1.:
                spans = {**spans, arm: (0., 1.)}
    # Only an observed start with the retained jaw setpoint can recover
    # from the table margin. Projected waypoints and new strokes cannot.
    if checks.get("progress", (0., 1.))[0] == 0:
        state = obs["state"]
        checks["retained"] = tuple(
            a for a in ARMS
            if a not in getattr(primitives, "_uncertain_grips", {})
            and np.array_equal(start[a], _joints(state, a))
            and 0. <= _opening(state, a, default=math.nan) == spans[a][0] <= 1.
            and spans[a][1] == _keep(primitives, state, a)
        )
    issue = kin.pair_path_issue(start, target, spans, joint_feedback=measured, **checks)
    scene = checks.get("scene")
    if issue or not scene or not scene.get("_prior_bounds"):
        return issue
    for arm, boxes in scene["_prior_bounds"].items():
        # Keeping a loaded hand squeezing is not a new jaw motion, even when
        # the object keeps its measured opening above the command.
        held = getattr(primitives, "_holds", {}).get(arm)
        if np.array_equal(start[arm], target[arm]) and (
                spans[arm][0] == spans[arm][1] or (held and spans[arm][1] == held[1])):
            continue
        prior = dict(scene, obstacles={**scene["obstacles"], **boxes})
        trial = dict(checks, scene=prior, contact_binding=None)
        permit = trial.get("contact") or {}
        if "part" in permit and permit["obstacle"] in boxes:
            # Old and new component numbers need not identify the same surface.
            trial["contact"] = None
        alternate = kin.pair_path_issue(start, target, spans, joint_feedback=measured, **trial)
        hit = getattr(alternate, "details", {})
        if hit.get("obstacle") in boxes and hit.get("arm") == arm:
            issue = kin.SceneConflict(f"{alternate} Reduced bounds after a collision. "
                                      "Recheck the object's extent with multi-view locate or reroute.")
            size = boxes[hit["obstacle"]]["size"]
            issue.details = dict(hit, requires_remeasurement=True, reduced_bounds=True,
                                 prior_span_mm=[round(float(v) * 1000, 1) for v in size])
            return issue
    return None


def _stationary_load(source, state, scene, acting, spans):
    """Keep an inactive load's existing support only for this opposite-arm motion."""
    if len(acting) != 1 or not _lite_mode(source) or not (scene or {}).get("payloads"):
        return None
    arm = "right" if acting[0] == "left" else "left"
    if arm not in scene["payloads"] or arm in getattr(source, "_uncertain_grips", {}):
        return None
    opening, target = spans[arm]
    # An object can hold the jaws apart under the same squeeze. A pending
    # opening, changed jaw command or a different support pose is not static.
    held = getattr(source, "_holds", {}).get(arm)
    prior = held[1] if held else (getattr(source, "_grip_commands", {}) or {}).get(arm, opening)
    if (not 0. <= opening <= 1. or opening != _opening(state, arm, default=math.nan)
            or target != prior or (target != opening and target != 0.)):
        return None
    return arm, tuple(_joints(state, arm)), target


def _observed_issue(primitives, state, target, grips, scene, contact=None, progress=(0., 1.),
                    binding=None, stationary_load=None):
    """Check the commanded segment, including retained support and jaw targets."""
    actual = {a: _joints(state, a) for a in ARMS}
    spans = {a: (_opening(state, a), grips[a]) for a in ARMS}
    return _path_issue(primitives, actual, target, spans, scene=scene, contact=contact,
                       progress=progress, contact_binding=binding, stationary_load=stationary_load)


def _path_replacements(fallbacks):
    """Try changing one loaded arm before replacing both synchronized paths."""
    # The same alternatives are needed for both single-arm and paired retries.
    fallbacks = {a: tuple(options) for a, options in fallbacks.items()}
    for n in range(1, len(fallbacks) + 1):
        for arms in combinations(fallbacks, n):
            for choices in product(*(fallbacks[a] for a in arms)):
                yield dict(zip(arms, choices, strict=True))


def _checked_segment(primitives, start, paths, details, fallbacks, spans, scene, contact,
                     binding=None, stationary_load=None):
    """Only replace paths and details after a full synchronized sweep passes."""
    def sweep(candidate):
        touched = {}
        targets = [
            {a: path[min(i, len(path) - 1)] for a, path in candidate.items()}
            for i in range(max(map(len, candidate.values())))
        ]
        previous = start
        for i, target in enumerate(targets):
            primitives._check_cancelled()
            issue = _path_issue(primitives, previous, target, spans, scene=scene, contact=contact,
                                progress=_segment(i, len(targets)), contact_binding=touched,
                                stationary_load=stationary_load)
            if issue:
                return targets, (issue, f"planned step {i + 1}: ")
            previous = target
        if binding is not None:
            binding.update(touched)
        return targets, None

    targets, block = sweep(paths)
    if block and fallbacks:
        for replacements in _path_replacements(fallbacks):
            candidate = {**paths, **{a: ways for a, (ways, _) in replacements.items()}}
            alternate, issue = sweep(candidate)
            if not issue:
                for a, (ways, detail) in replacements.items():
                    paths[a], details[a] = ways, detail
                return alternate, None
    # Preserve the original collision and its matching diagnostic geometry.
    return targets, block


def _settle_contact(issue, arms):
    """Only the already overlapping fingers of a released hand, never a load or link."""
    candidate = getattr(issue, "contact_candidate", None)
    if (candidate and candidate["arm"] in arms and candidate["body"] == "gripper"
            and candidate["start"] == 0 and issue.details.get("hand_section", "").startswith("finger_")):
        return candidate


def wait(primitives, steps=1, *, scene=None, loaded_arms=(), released_arms=()):
    steps = _wait_steps(steps)
    state = _obs(primitives)["state"]
    joints, grips = _hold_targets(primitives, state)
    status = getattr(primitives.env, "get_status", lambda: {})() or {}
    start = status.get("step")
    used = 0
    loads = _loads(primitives, scene, loaded_arms)
    watch = _carry_watch(primitives, state, loads)
    idle = set(released_arms) if not loads and not getattr(primitives, "_uncertain_grips", {}) else set()
    initial_contact, clearance = None, 0.
    while used < steps and not _spent(status):
        primitives._check_cancelled()
        targets = joints
        if _needs_sweep(state, scene):
            issue = _observed_issue(primitives, state, joints, grips, scene)
            if idle:
                idle = {a for a in idle if _opening(state, a) == grips[a] == 1.
                        and kin.same_hold_sample(joints[a], _joints(state, a))}
                hit = getattr(issue, "details", {})
                arm = hit.get("arm")
                # Keep a valid hold unchanged. If jitter would pull an empty
                # hand back into a box, check and send a truly stationary pose.
                if (arm in idle and hit.get("body") == "gripper"
                        and not np.array_equal(joints[arm], _joints(state, arm))):
                    targets = {**joints, arm: _joints(state, arm)}
                    issue = _observed_issue(primitives, state, targets, grips, scene)
            if issue and idle and (candidate := _settle_contact(issue, idle)):
                if not used:
                    initial_contact = candidate
                    clearance = issue.details["clearance_mm"]
                # A second obstacle, a new contact, or increasing penetration
                # still stops the wait. No exception survives into a move.
                if (candidate == initial_contact and
                        issue.details["clearance_mm"] >= clearance - 1000 * kin.SWEEP_RESOLUTION_M):
                    issue = _observed_issue(primitives, state, targets, grips, scene, contact=candidate)
            else:
                initial_contact = None
            if issue:
                return dict(error=str(issue), reason=str(issue), blocked=True, steps_used=used,
                            **_collision(issue))
        state, status = _act(primitives, state, targets, grips, acting=())
        used += 1
        if not _spent(status) and (reason := _retention_issue(watch, state, used)):
            return dict(steps_used=used, truncated=False, blocked=True, reason=reason, grasp_alerts=watch.alerts)
    if status.get("over") and isinstance(start, int) and isinstance(status.get("step"), int):
        used = min(used, max(0, status["step"] - start))
    return dict(steps_used=used, truncated=_spent(status))


def _insert_line(primitives, arm, start, goal, preview, out):
    """Only reuse the pure IK solve, never clearance, measured contact or dispatch."""
    memory = getattr(primitives, "_scene_memory", None)
    if not preview or not getattr(memory, "lite_mode", False):
        return kin.line_path(arm, start, goal)
    stamp = (memory.physical_epoch, memory.step)
    previous, cache = getattr(primitives, "_insert_lines", (None, None))
    if previous != stamp:
        cache = {}
        primitives._insert_lines = (stamp, cache)
    key = (arm, tuple(start), goal.tobytes())
    if key in cache:
        out["kinematics_reused"] = True
    else:
        cache[key] = kin.line_path(arm, start, goal)
    return cache[key]


def insert(primitives, *, arm, entry_xyz, direction, depth, tip_offset, speed, tolerance,
           preview=False, scene=None, contact=None):
    """Track a rigid tip along the supplied unit axis, with no joint swing or jaw release."""
    state = _obs(primitives)["state"]
    start, grips = _hold_targets(primitives, state, acting=(arm,))
    pose = _pose_of(arm, start[arm])
    entry, axis, offset = (np.asarray(v, float) for v in (entry_xyz, direction, tip_offset))
    local_tip = pose[:3, :3].T @ offset

    def measure(q):
        actual = _pose_of(arm, q)
        tip = actual[:3, 3] + actual[:3, :3] @ local_tip
        delta = tip - entry
        progress = float(delta @ axis)
        lateral = float(np.linalg.norm(delta - progress * axis))
        return tip, progress, lateral

    initial_tip, initial_depth, lateral = measure(start[arm])
    travel = depth - initial_depth
    # Suggest a staging point outside the entrance. Never move sideways automatically.
    align = entry - offset + min(initial_depth, -0.01) * axis
    out = dict(entry_xyz=entry.tolist(), align_xyz=align.tolist(), direction=axis.tolist(),
               depth=depth, estimated_depth=initial_depth, estimated_tip_xyz=initial_tip.tolist(),
               lateral_error=lateral,
               feasible=False, predicted_reached=False, reached=False, blocked=False,
               steps_used=0, truncated=False)

    def stop(reason):
        collision = _collision(reason, supports_contact=True)
        blocked = (out["steps_used"] > 0 or bool(collision)) and not out["truncated"]
        return {**out, "blocked": blocked, "reason": str(reason), **collision}

    lite = _lite_mode(primitives)
    if lateral > tolerance and not lite:
        return stop("Align the tip and verify orientation outside the entrance first")
    if travel <= 0 and lite:
        # Never reverse an explicitly inward stroke that is already complete.
        within = lateral <= tolerance and abs(travel) <= tolerance
        return dict(out, feasible=True, predicted_reached=within, reached=within, planned_steps=0)
    if travel <= 0:
        return stop("Estimated tip is already at or past the requested depth")
    depth_tol = min(tolerance, depth / 2, travel / 2)
    goal = pose.copy()
    goal[:3, 3] += travel * axis
    ways, why = _insert_line(primitives, arm, start[arm], goal, preview, out)
    if why:
        return stop(why)
    path = _timed_path(start[arm], _followable(start[arm], ways), speed)
    spans = {a: (_opening(state, a), grips[a]) for a in ARMS}
    stationary = _stationary_load(primitives, state, scene, (arm,), spans)
    previous = {a: _joints(state, a) for a in ARMS}
    plan = []
    last_depth = initial_depth
    binding = {}
    for i, q in enumerate(path):
        primitives._check_cancelled()
        target = {**start, arm: q}
        issue = _path_issue(primitives, previous, target, spans, scene=scene, contact=contact,
                            progress=_segment(i, len(path)), contact_binding=binding,
                            stationary_load=stationary)
        if issue:
            return stop(issue)
        tip, progress, lateral = measure(q)
        if not lite and (lateral > tolerance or progress > depth + tolerance or progress < last_depth - depth_tol):
            return stop("Planned tip would leave the insertion corridor")
        plan.append((target, tip))
        last_depth = progress
        previous = target
    if not plan or (not lite and abs(last_depth - depth) > depth_tol):
        return stop("IK cannot reach the requested depth within tolerance")
    out.update(feasible=True, predicted_reached=lateral <= tolerance and abs(last_depth - depth) <= depth_tol,
               planned_steps=len(plan),
               target_xyz=goal[:3, 3].tolist())
    if preview:
        warning = kin.deeper_finger_overlap(
            arm, start[arm], spans[arm], scene, axis, initial_depth, depth, float(offset @ axis),
            joint_feedback=measured_joints(primitives._last_obs))
        if warning:
            out["deeper_stroke_warning"] = warning
        return out

    status = getattr(primitives.env, "get_status", lambda: {})() or {}
    # A constrained insertion changes the wrist view as the tip enters the socket.
    # Still check the squeezing hand's measured gap, even without a fitted payload.
    loads = _loads(primitives, scene, ())
    if grips[arm] == 0.:
        loads.add(arm)
    watch = _carry_watch(primitives, state, loads, gap_only={arm})
    for index, (target, expected) in enumerate(plan, 1):
        origin = None
        for _ in range(SETTLE_ACTIONS + 1):
            primitives._check_cancelled()
            if _spent(status):
                out["truncated"] = True
                return stop("episode ended")
            actual = {a: _joints(state, a) for a in ARMS}
            spans = {a: (_opening(state, a), grips[a]) for a in ARMS}
            window = _settle_progress(_segment(index - 1, len(plan)), contact, origin, state, target)
            issue = _path_issue(primitives, actual, target, spans, scene=scene, contact=contact,
                                progress=window, contact_binding=binding,
                                stationary_load=stationary)
            if issue:
                return stop(issue)
            if origin is None:
                origin = {arm: actual[arm]}
            state, status = _act(primitives, state, target, grips, acting=(arm,))
            tip, progress, lateral = measure(_joints(state, arm))
            out.update(steps_used=out["steps_used"] + 1, estimated_depth=progress,
                       estimated_tip_xyz=tip.tolist(),
                       lateral_error=lateral, truncated=_spent(status))
            if not out["truncated"] and (reason := _retention_issue(watch, state, out["steps_used"])):
                return {**stop(reason), "grasp_alerts": watch.alerts}
            if not lite and (lateral > tolerance or progress > depth + tolerance):
                return stop("Estimated tip left the insertion corridor")
            if np.linalg.norm(tip - expected) <= tolerance and (
                lite or index < len(plan) or abs(progress - depth) <= depth_tol
            ):
                break
            if out["truncated"]:
                return stop("episode ended")
        else:
            return stop("Tip tracking stalled. Inspect contact before continuing")
    reached = lateral <= tolerance and abs(progress - depth) <= depth_tol
    return {**out, "reached": reached}


def _arrival(arm, q, goal, limits):
    """Use the original requested TCP pose for both planning and measured arrival."""
    pose = kin.fk(arm, q)
    mm = float(np.linalg.norm(kin.tcp(pose) - goal[:3, 3])) * 1000
    deg = kin.rotation_error(pose[:3, :3], goal[:3, :3])
    return mm, deg, bool(mm <= limits[0] and deg <= limits[1])


def _predict(arm, final_q, goal, limits):
    # The last interpolated waypoint can differ from the IK seed or substitute pose.
    mm, deg, reached = _arrival(arm, final_q, goal, limits)
    errors = dict(position_error_mm=round(mm, 2), angle_error_deg=round(deg, 2))
    if reached:
        return errors, None
    exceeded = []
    if mm > limits[0]:
        exceeded.append(f"position {mm:.5g} mm > {limits[0]:g} mm")
    if deg > limits[1]:
        exceeded.append(f"angle {deg:.5g} deg > {limits[1]:g} deg")
    return errors, f"{arm} predicted " + (", ".join(exceeded) or "pose error is non-finite")


def _loads(source, scene, loaded_arms):
    return set(loaded_arms).union(getattr(source, "_holds", {}), (scene or {}).get("payloads", {}))


def _lite_mode(primitives):
    return getattr(getattr(primitives, "_scene_memory", None), "lite_mode", False) is True


def _carry_watch(primitives, state, loads, grips=None, *, exclude=(), gap_only=()):
    # Require an existing load and an unchanged squeeze. Never treat initial
    # closure, partial opening or a delayed release as evidence of slipping.
    last = getattr(primitives, "_grip_commands", {})
    memory = getattr(primitives, "_scene_memory", None)
    if memory is not None:
        loads = loads.union(memory.watched_arms())
    carrying = []
    for arm in ARMS:
        if arm in exclude or arm not in loads or last.get(arm, 0.) > 0:
            continue
        command = (grips or {}).get(arm)
        if command is None or command == last.get(arm) == 0.:
            carrying.append(arm)
    openings = {a: _opening(state, a, default=math.nan) for a in carrying}
    return RetentionWatch(primitives, openings, gap_only=gap_only)


def _retention_issue(watch, state, steps):
    reason = watch.check({a: _opening(state, a, default=math.nan) for a in watch.refs}, steps)
    if reason and _lite_mode(watch.primitives):
        return "suspected drop: " + ", ".join(watch.alerts)
    return reason


def _entry_review(source, state, arm, final_q, command, grasp, approach, *, lite_mode, diagnostics=None):
    """Evaluate the achievable endpoint and narrowest available gap on entry."""
    if grasp is None and approach is None:
        return None, None
    if lite_mode and command == 0.:
        return None, "Closure starts with the move. Pad fit at contact is unknown."
    pose = kin.fk(arm, final_q)
    gap = min(_opening(state, arm), _keep(source, state, arm) if command is None else command)
    phase, reference = ("entry", grasp) if grasp is not None else approach
    return assess_grasp(reference, kin.tcp(pose), pose[:3, :3], joint_gap_mm(gap),
                        phase=phase, lite_mode=lite_mode, diagnostics=diagnostics)


def _grasp_note(result, arm, warning):
    """Keep the normal Move.note and the tool outcome consistent."""
    if warning:
        result["note"] = " ".join(filter(None, (result.get("note"), warning)))
        result["grasp_warnings"] = {arm: warning}


def _closure_issue(primitives, arm, end, spans, scene, contact):
    closure = {**spans, arm: (0., max(spans[arm]))}
    return _path_issue(primitives, end, end, closure, scene=scene, contact=contact, progress=(1., 1.))


def _tip_trial(primitives, arm, specs, end, spans, scene, contact):
    """Only the entry path and the in-place closing sweep are geometric claims."""
    if not specs["right" if arm == "left" else "left"].get("hold") or specs[arm].get("_entry_refusal"):
        return False
    # The approach already passed the paired path and collision checks. Only
    # the endpoint closing sweep is new. Never advance the route projection.
    return not _closure_issue(primitives, arm, end, spans, scene, contact)


def _segment_warnings(report, row, segment):
    if (option := row.get("pace_option")) and option["saved_targets"] > (
            report.get("pace_option", {}).get("saved_targets", 0)):
        report["pace_option"] = dict(option, segment=segment)
    for arm, note in row.get("grasp_warnings", {}).items():
        warnings = report.setdefault("grasp_warnings", {})
        warnings[arm] = f"{warnings.get(arm, '')} {segment}: {note}".strip()


def _explain_entry(result, specs, start, end, details, spans):
    """Compare the first blocked interval with pad fit on this segment only.

    The sweep bounds *possible* collision, not a safe waypoint. Project the
    actual FK poses along the final pointing axis, never a fraction of the
    action count (dual-arm segments may have different durations).
    """
    collision = result.get("collision") or {}
    arm = collision.get("arm")
    section = collision.get("hand_section")
    for side, command in specs.items():
        if refusal := command.get("_entry_refusal"):
            result["reason"] += f" Also blocked for {side}: " + refusal.split(". ")[0] + "."
    if not section or arm not in details:
        return
    spec = specs[arm]
    grasp = spec.get("grasp")
    if not grasp:
        return
    result["reason"] += f" [{section}]"
    available = joint_gap_mm(min(spans[arm]))
    info = result["grasp_constraints"] = dict(
        code="collision", arm=arm, entry_gap_mm=round(float(available), 3),
        obstacle=collision["obstacle"], hand_section=section,
        hand_section_width_mm=collision["hand_section_width_mm"], blocked_tcp_xyz=collision["tcp_xyz"],
    )
    if details[arm]["path"] != "line":
        return
    initial, final = kin.fk(arm, start[arm]), kin.fk(arm, end[arm])
    rotation = final[:3, :3]
    axis = rotation[:, 0]
    origin, target = kin.tcp(initial), kin.tcp(final)
    if (kin.rotation_error(initial[:3, :3], rotation) > kin.IK_ROT_TOL_DEG
            or axis @ collision["approach_axis"] < math.cos(math.radians(kin.IK_ROT_TOL_DEG))):
        return
    delta = np.array([target, collision["tcp_xyz"]]) - origin
    travel = delta @ axis
    if (travel[0] <= 0 or travel[1] < -1e-6 or travel[1] > travel[0] + 1e-6
            or np.linalg.norm(delta - np.outer(travel, axis), axis=1).max() > kin.IK_POS_TOL_M):
        return
    required, window = grasp_bounds(grasp, target, rotation, diagnostics=info)
    info["code"] = "collision"  # The first failure was the sweep, not the endpoint fit.
    if math.isfinite(required) and required > MAX_GAP_MM + 1e-8:
        result["reason"] += (f" Requires {required:.2f} mm gap (max {MAX_GAP_MM:g} mm). "
                             "Recenter or change grip.")
        return
    if window is None or not math.isfinite(required):
        return
    planned, limit = travel * 1000
    minimum, maximum = (planned + d for d in window)
    if maximum < 0 or minimum > maximum:
        return
    minimum = max(0., minimum)
    limit = max(0., limit) if collision["path_progress"] > 0 else 0.
    note = f" Advance from segment start: blocked ~{limit:.1f} mm, pads need >={minimum:.1f} mm."
    if limit == 0.:
        status = "blocked_at_start"
        note += " Check starting clearance."
    elif required > available + 1e-8:
        status = "insufficient_gap"
        note += f" Need {required:.2f} mm gap. Recenter or change grip."
    elif limit <= minimum:
        status = "blocked_before_contact"
        note += " Change approach or grip."
    elif limit - minimum <= collision["sweep_margin_mm"] + .001:
        status = "insufficient_margin"
        note += " No reliable depth margin. Change approach or grip."
    elif any(r.get("_entry_refusal") for r in specs.values()):
        status = "entry_refused"
    else:
        status = "check_shorter_entry"
        note += " Preview a shorter entry with margin."
    collision["entry"] = dict(status=status, blocked_at_mm=round(float(limit), 3),
                              min_advance_mm=round(float(minimum), 3),
                              max_pad_advance_mm=round(float(maximum), 3),
                              required_gap_mm=round(float(required), 3))
    entry = collision["entry"]
    info.update(code=status, blocked_at_mm=entry["blocked_at_mm"],
                pad_advance_mm=[entry["min_advance_mm"], entry["max_pad_advance_mm"]],
                from_xyz=origin.round(6).tolist(), axis=axis.round(5).tolist())
    result["reason"] += note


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
    *,
    speed: float = 1.0,
    opening: float | None = None,
    position_tol_mm: float = MOVE_TOL_MM,
    angle_tol_deg: float = MOVE_TOL_DEG,
    scene=None,
    contact=None,
    loaded_arms=(),
    grasp=None,
    pick=None,
    _entry_refusal=None,
    _entry_warning=None,
    _approach_grasp=None,
) -> dict[str, Any]:
    """Move one arm's grasp point to ``xyz`` and an orientation: the tool behind ``move_to``.

    ``pitch`` / ``yaw`` / ``roll`` in degrees (:mod:`.robodojo_kinematics`); an angle left None
    keeps its current value. A position-only move preserves the measured orientation.
    To turn the wrist, request the new roll explicitly. ``path``: ``"line"`` moves the
    grasp point along a straight line (waypoints every 2 cm or 8 degrees, each solved from the
    last), ``"joint"`` swings the joints straight to the solution, ``"auto"`` takes the line and
    falls back to the swing when the line cannot be followed.  Nothing moves when the target is
    out of reach or the motion would take the arm into the table: the result says why.
    """

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    try:
        xyz = [float(v) for v in xyz]
    except (TypeError, ValueError):
        return {"error": "xyz must be three numbers"}
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        return {"error": "xyz must be three finite numbers"}
    limits = _move_tolerances(position_tol_mm, angle_tol_deg)
    state = _obs(primitives)["state"]
    loads = _loads(primitives, scene, loaded_arms)
    fallbacks = {}
    ways, goal, grip, result = _prepare_move(
        state, start_joints, arm, xyz, gripper, pitch, yaw, roll, path, speed=speed,
        opening=opening, limits=limits, loaded=arm in loads, both_loaded=loads.issuperset(ARMS),
        fallbacks=fallbacks, lite_mode=_lite_mode(primitives),
        pace_context=(primitives, scene, contact, False, dict(grasp=grasp,
                      _approach_grasp=_approach_grasp, gripper=gripper, opening=opening), loads)
        if speed == "auto" else None,
    )
    if not ways:
        return result
    steps = 0
    status: dict[str, Any] = {}
    final_q = ways[-1]

    def refused(issue, prefix=""):
        reason = prefix + str(issue)
        out = _finish_move(state, result, goal, final_q, steps, limits, check_lag=False)
        return {**out, "reached": False, "blocked": True, "reason": reason,
                **_collision(issue, supports_contact=True)}

    _, miss = _predict(arm, final_q, goal, limits)
    if miss and not _lite_mode(primitives):
        return {**refused(miss), "path": None, "ik_error": miss, "predicted_reached": False}

    def commands():
        return {a: grip if a == arm and grip is not None else _keep(primitives, state, a)
                for a in ARMS}

    stroke = None
    binding = {}

    def check(way, i, origin=None):
        joints = _joint_targets(primitives, state, acting=(arm,))
        joints[arm] = way
        if stroke:
            observed = {a: _joints(state, a) for a in ARMS}
            current = {a: (_opening(state, a), g) for a, g in commands().items()}
            if issue := stroke.live_issue(observed, joints, current, scene):
                return issue
        window = _settle_progress(_segment(i, len(ways)), contact, origin, state, joints)
        return _observed_issue(primitives, state, joints, commands(), scene, contact, window,
                               binding, stationary)

    guarded = _needs_sweep(state, scene, contact)
    if guarded:
        start = {a: _joints(state, a) for a in ARMS}
        paths = {a: [q] for a, q in _joint_targets(primitives, state, acting=(arm,)).items()}
        paths[arm] = ways
        details = {arm: result}
        spans = {a: (_opening(state, a), command) for a, command in commands().items()}
        stationary = _stationary_load(primitives, state, scene, (arm,), spans)
        targets, block = _checked_segment(primitives, start, paths, details, fallbacks, spans,
                                          scene, contact, binding, stationary)
        if block:
            return refused(*block)
        ways, result = paths[arm], details[arm]
        final_q = ways[-1]
        spec = dict(xyz=xyz, gripper=gripper, grasp=grasp, path=path)
        stroke, issue = slide_guard.prepare(primitives, primitives, scene, contact, {arm: spec},
                                            loads, start, targets, spans)
        if issue:
            return refused(issue)
    if _entry_refusal:
        return refused(_entry_refusal)
    issue, warning = _entry_review(primitives, state, arm, final_q, grip, grasp, _approach_grasp,
                                   lite_mode=_lite_mode(primitives))
    if issue and not _lite_mode(primitives):
        return refused(issue)
    warning = issue or warning or _entry_warning
    watch = _carry_watch(primitives, state, loads, {arm: grip})
    final_origin = None
    for i, way in enumerate(ways):
        primitives._check_cancelled()
        if guarded:
            issue = check(way, i)
            if issue:
                return refused(issue)
        if stroke and not steps:
            snapshot = stroke.begin(primitives)
        if contact and i == len(ways) - 1:
            final_origin = {arm: _joints(state, arm)}
        state, status = _act(primitives, state, {arm: way}, {arm: grip})
        steps += 1
        if _spent(status):
            break
        if reason := _retention_issue(watch, state, steps):
            out = {**refused(reason), "grasp_alerts": watch.alerts}
            return stroke.finish(primitives, scene, out, snapshot) if stroke else out
    for _ in range(SETTLE_ACTIONS):
        if _spent(status):
            break
        err = max(abs(a - b) for a, b in zip(_joints(state, arm), final_q, strict=True))
        if err < 0.01:
            break
        primitives._check_cancelled()
        if guarded:
            issue = check(final_q, len(ways) - 1, final_origin)
            if issue:
                return refused(issue)
        state, status = _act(primitives, state, {arm: final_q}, {arm: grip})
        steps += 1
        if not _spent(status) and (reason := _retention_issue(watch, state, steps)):
            out = {**refused(reason), "grasp_alerts": watch.alerts}
            return stroke.finish(primitives, scene, out, snapshot) if stroke else out
    result = _finish_move(state, result, goal, final_q, steps, limits, check_lag=not _spent(status))
    _grasp_note(result, arm, warning)
    if not stroke and contact:
        actual = {a: _joints(state, a) for a in ARMS}
        slide_guard.clear_departed(primitives, scene, contact, actual, spans)
    return stroke.finish(primitives, scene, result, snapshot) if stroke else result


def _prepare_move(
    state, start_joints, arm, xyz, gripper=0, pitch=None, yaw=None, roll=None, path="auto",
    *, speed=1.0, opening=None, both_loaded=False, loaded=False, limits=(MOVE_TOL_MM, MOVE_TOL_DEG),
    fallbacks=None, lite_mode=False, defer_ik=False, pace_context=None,
):
    """Plan without advancing either arm. Both planners use the same starting observation."""
    grip = _command(gripper) if opening is None else _grip_args(gripper, opening)["opening"]
    q = _joints(state, arm)
    start = _tcp(arm, q)
    target, want = _target(arm, q, xyz, pitch, yaw, roll)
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
    }
    rotation = target[:3, :3]
    turn = kin.rotation_error(kin.fk(arm, q)[:3, :3], rotation)

    def preserves_approach(path):
        # A joint-space fallback can reach the right endpoint after rolling en route.
        return turn > ARRIVE_DEG or all(
            kin.rotation_error(kin.fk(arm, way)[:3, :3], rotation) <= ARRIVE_DEG for way in path)

    # Lite lets the actor choose the final orientation. The loaded path planner
    # still evaluates wrist winding and the full sweep of both loads.
    large_turn = not lite_mode and both_loaded and turn >= DUAL_LOAD_TURN_DEG - 1e-8
    if large_turn:
        why = (f"Both hands carry loads. This would rotate the {arm} load {turn:.1f} deg. "
               "Keep its pose for observation. Use an existing view or secure one load first. "
               "Do not split a camera turn into smaller moves.")
    else:
        plans = _plans(
            arm, q, target, path, start_joints, limits=limits, loaded=loaded or both_loaded,
            turn=turn, lite_mode=lite_mode,
        )
        ways, taken, why, note = next(plans)
        if ways and not lite_mode and not preserves_approach(ways):
            why = "the path would change the requested approach orientation; try a different pre-approach"
    if why is not None:
        if defer_ik and why.startswith("out of reach"):
            result["_unreachable_angles"] = want
        elif why.startswith("out of reach"):
            alts = _alternatives(arm, q, xyz, want, start_joints)
            why += (
                "; reachable instead: " + ", or ".join(alts)
                if alts
                else "; nothing close is reachable either: use the other arm or move the object"
            )
        now = _pose_summary(arm, q)
        result.update(
            final_xyz=now["xyz"],
            final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
            dist_to_target_m=round(float(np.linalg.norm(np.asarray(now["xyz"]) - xyz)), 4),
            orientation_error_deg=round(turn, 1),
            reached=False,
        )
        if large_turn or why.startswith("loaded wrist"):
            result.update(blocked=True, reason=why)
        else:
            result["ik_error"] = why
        return [], target, grip, result

    def prepared(path, mode, message):
        detail = dict(result, path=mode)
        if message:
            detail["note"] = message
        requested = speed
        if pace_context:
            owner, scene, contact, coupled, spec, loads = pace_context
            opening_now = _opening(state, arm, default=math.nan)
            command = grip if grip is not None else _keep(owner, state, arm)
            memory = getattr(owner, "_scene_memory", None)
            suspect = getattr(memory, "pace_uncertain", None)
            phase, rate = motion_pace.phase(
                arm, q, path, spec=spec, scene=scene, contact=contact, coupled=coupled,
                loads=loads, opening=opening_now, command=command,
                uncertain=arm in getattr(owner, "_uncertain_grips", {}) or (suspect and suspect(arm)))
            if speed == "auto":
                requested = rate
                detail["pace"] = dict(phase=phase, speed=rate)
            elif (phase in ("free", "carry") and float(speed) < rate and not message
                  and math.ceil(len(path) / float(speed)) - math.ceil(len(path) / rate) >= 4):
                # Only a preview can ask for an alternative. The original
                # numerical speed and all original waypoints remain intact.
                detail["_faster"] = (phase, rate, _timed_path(q, path, rate))
        return _timed_path(q, path, requested), detail

    if fallbacks is not None and loaded:
        fallbacks[arm] = (prepared(route, mode, message) for route, mode, error, message in plans
                          if not error and (lite_mode or preserves_approach(route)))
    timed, detail = prepared(ways, taken, note)
    return timed, target, grip, detail


def _finish_move(state, result, goal, final_q, steps, limits, *, check_lag):
    arm = result["arm"]
    q_now = _joints(state, arm)
    now = _pose_summary(arm, q_now)
    mm, turn, reached = _arrival(arm, q_now, goal, limits)
    result.update(
        final_xyz=now["xyz"],
        final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
        dist_to_target_m=round(mm / 1000, 4),
        orientation_error_deg=round(turn, 1),
        reached=reached,
        steps_used=steps,
        ik_error=None,
    )
    # behind the planned pose by more than a few mm: a joint lag of 0.03 rad is already ~1 cm
    # at the grasp point (a press stalled 1.5 cm short read as no lag at all)
    planned = kin.tcp(kin.fk(arm, final_q))
    lag_m = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - planned))
    if lag_m > 0.005 and check_lag:
        result["blocked"] = "the arm stopped short of the planned pose: something is in the way"
    return result


def grip(
    primitives: Any, arm: str = "right", gripper: float = 1, opening: float | None = None,
    *, scene=None, contact=None, loaded_arms=(),
) -> dict[str, Any]:
    """Close (1) or open (-1) one gripper: repeat the command until the fingers stop.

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
    joints = _joint_targets(primitives, state)
    before = _opening(state, arm)
    steps = 0
    status: dict[str, Any] = {}
    last = before
    binding = {}
    watch = _carry_watch(primitives, state, _loads(primitives, scene, loaded_arms), exclude={arm})
    for _ in range(GRIP_MAX_ACTIONS):
        primitives._check_cancelled()
        if _needs_sweep(state, scene, contact):
            targets = {a: command if a == arm else _keep(primitives, state, a) for a in ARMS}
            issue = _observed_issue(primitives, state, joints, targets, scene, contact, (0., 1.), binding)
            if issue:
                return dict(arm=arm, opening=last, blocked=True, reason=str(issue),
                            error=str(issue), steps_used=steps,
                            **_collision(issue, supports_contact=True))
        state, status = _act(primitives, state, joints, {arm: command}, acting=(arm,))
        steps += 1
        now = _opening(state, arm)
        if not _spent(status) and (reason := _retention_issue(watch, state, steps)):
            out = _grip_result(state, arm, command, before, steps, status, measured_joints(primitives._last_obs))
            return {**out, "holding": None, "width_m": None, "blocked": True, "reason": reason,
                    "grasp_alerts": watch.alerts}
        if steps >= 2 and abs(now - last) < GRIP_STILL:
            break
        last = now
        if _spent(status):
            break
    return _grip_result(state, arm, command, before, steps, status, measured_joints(primitives._last_obs))


def _grip_result(state, arm, command, before, steps, status, joint_feedback):
    measured = _opening(state, arm)
    closing = command == 0.0
    holding = False
    width = None
    if closing:
        width = closure_width_m(measured, measured=joint_feedback)
        holding = True if width is not None else None
    return {
        "arm": arm,
        "gripper": "closed" if closing else "open",
        "opening": round(measured, 3),
        "opening_before": round(before, 3),
        "opening_source": "joint" if joint_feedback else "limited_command",
        "holding": holding,
        "width_m": width,
        "steps_used": steps,
        "status": {k: status[k] for k in ("step", "step_limit") if k in status},
    }


def preview_both(primitives: Any, start_joints: dict, left: dict, right: dict,
                 *, handoff: dict | None = None, scene=None, contact=None,
                 loaded_arms=()) -> dict[str, Any]:
    """Run the same path checks as move_both without sending any actions."""
    return _preview_pair(primitives, start_joints, left, right, handoff=handoff,
                         scene=scene, contact=contact, loaded_arms=loaded_arms,
                         receiver_advice=not handoff)


def move_both(primitives: Any, start_joints: dict, left: dict, right: dict,
              *, handoff: dict | None = None, scene=None, contact=None, loaded_arms=()) -> dict[str, Any]:
    """Execute two commands in one stream of joint actions.

    Both paths must pass preflight before the first action, including any grip
    command. The shorter path holds its last target while the other finishes.
    """
    return _pair(primitives, start_joints, left, right, preview=False, handoff=handoff,
                 scene=scene, contact=contact, loaded_arms=loaded_arms)


class _RouteProjection:
    def __init__(self, primitives, state):
        # Only replace these fields; scene estimates and camera frames are never copied.
        self._scene_memory = getattr(primitives, "_scene_memory", None)
        self.state = dict(state)
        self._slides = dict(getattr(primitives, "_slides", {}))
        self._holds = dict(getattr(primitives, "_holds", {}))
        self._grip_commands = dict(getattr(primitives, "_grip_commands", {}) or {})
        self._grip_readback = dict(getattr(primitives, "_grip_readback", {}) or {})
        self._uncertain_grips = dict(getattr(primitives, "_uncertain_grips", {}) or {})

    def advance(self, target, grips, acting):
        for arm in ARMS:
            self.state[f"{arm}_arm_joint_state"] = list(target[arm])
            command = grips[arm]
            if command is not None:
                self.state[f"{arm}_ee_joint_state"] = [command]
                self._grip_commands[arm] = command
                self._grip_readback[arm] = command
                self._uncertain_grips.pop(arm, None)
            if arm in acting and arm in self._holds:
                previous = self._holds[arm][1]
                if command is not None and command > previous:
                    del self._holds[arm]
                else:
                    self._holds[arm] = target[arm], previous if command is None else command


def _centered_entry(collision, obstacles, spec, rotation):
    """One lateral correction between opposing bounds, never a clearance test.

    Use the *predicted* lateral bias where the sweep first hits. Project
    protected boxes onto the closing axis, pairing only overlapping axial
    and transverse spans. The full path and contact checks decide the result.
    """
    origin = np.asarray(collision["tcp_xyz"])

    def bounds(box):
        center = (np.asarray(box["center"]) - origin) @ rotation
        radius = (np.asarray(box["size"]) / 2 + box["margin"]) @ np.abs(rotation)
        return center - radius, center + radius

    first = obstacles.get(collision["obstacle"])
    if first is None:
        return None
    lo, hi = bounds(first)
    if lo[1] <= 0 <= hi[1]:
        return None
    opposite = []
    for box in obstacles.values():
        low, high = bounds(box)
        if any(low[k] >= hi[k] or high[k] <= lo[k] for k in (0, 2)):
            continue
        if lo[1] > 0 and high[1] < 0:
            opposite.append(high[1])
        elif hi[1] < 0 and low[1] > 0:
            opposite.append(low[1])
    if not opposite:
        return None
    left, right = (max(opposite), lo[1]) if lo[1] > 0 else (hi[1], min(opposite))
    if (right - left) * 1000 <= collision["hand_section_width_mm"]:
        return None
    offset = (left + right) / 2
    xyz = (np.asarray(spec["xyz"]) + offset * rotation[:, 1]).round(6)
    if np.linalg.norm(xyz - spec["xyz"]) < 1e-6:
        return None
    return xyz.tolist()


def _receiver_position(arm, q, xyz):
    tcp = np.asarray(_tcp(arm, q))
    error = float(np.linalg.norm(tcp - xyz))
    return tcp, error <= .002, round(error * 1000, 4)


# Failure of a hypothetical diagnostic cannot invalidate a successful motion
# preview. The host's Cancelled signal and execution errors still propagate.
_PROBE_ERRORS = (AttributeError, KeyError, ValueError, TypeError, ArithmeticError,
                 RuntimeError, np.linalg.LinAlgError)


def _receiver_option(primitives, start_joints, specs, checks, prior, arm):
    """Probe only pitch inside the original tolerance. Never advance the requested route."""
    pose = specs[arm]
    limits = _move_tolerances(pose.get("position_tol_mm", MOVE_TOL_MM),
                              pose.get("angle_tol_deg", MOVE_TOL_DEG))
    if (pose.get("pitch") is None or not -90 <= pose["pitch"] <= 90
            or limits[1] < 2 or pose.get("_approach_grasp")):
        return None
    source = prior if prior is not None else primitives
    state = prior.state if prior is not None else primitives._last_obs["state"]
    start = _joints(state, arm)
    goal, _ = _target(arm, start, pose["xyz"], pose["pitch"], pose.get("yaw"), pose.get("roll"))
    # Omitted angles keep their exact semantics. Also respect an explicitly
    # repeated current orientation, even if its allowed tracking error is large.
    if kin.rotation_error(kin.fk(arm, start)[:3, :3], goal[:3, :3]) < 1e-5:
        return None
    delta = math.copysign(min(2., limits[1] / 2), pose["pitch"])
    # Isolate misses from the main solver's IK suggestions. Call the real
    # Transfer preflight directly, so a failed probe cannot launch more probes.
    with batch_ik():
        for pitch in (pose["pitch"] - delta, pose["pitch"] + delta):
            if not -90 <= pitch <= 90:
                continue
            projection = _RouteProjection(source, state)
            proposal = {**specs, arm: dict(pose, pitch=pitch)}
            trial = _pair(primitives, start_joints, **proposal, projection=projection, advisory=True,
                          **dict(checks, handoff=dict(stage="approach", receiver=arm)))
            if not trial["predicted_reached"] or trial.get("grasp_warnings"):
                continue
            q = _joints(projection.state, arm)
            mm, angle, meets_original = _arrival(arm, q, goal, limits)
            if meets_original and mm <= 2.:
                # Compare the same TCP samples as the real Transfer preflight.
                _, _, error_mm = _receiver_position(arm, q, pose["xyz"])
                return dict(pitch=pitch, position_error_mm=error_mm,
                            original_angle_error_deg=round(angle, 3), closure_clear=True)
    return None


def _preview_pair(primitives, start_joints, left, right, *, handoff=None, scene=None,
                  contact=None, projection=None, loaded_arms=(), receiver_advice=False, probe_pitch=True):
    checks = dict(preview=True, handoff=handoff, scene=scene, contact=contact, loaded_arms=loaded_arms)
    specs = {"left": left, "right": right}
    giver = receiver_advice and not handoff and transfer_giver(dict(specs, contact=contact))
    prior = (_RouteProjection(projection, projection.state)
             if giver and probe_pitch and projection is not None else None)
    result = _pair(primitives, start_joints, left, right, projection=projection,
                   candidate_giver=giver, **checks)
    check = result.get("transfer_check")
    if probe_pitch and check and not check["within_2_mm"] and not result.get("grasp_warnings"):
        try:
            if option := _receiver_option(primitives, start_joints, specs, checks, prior, check["receiver"]):
                check["optional_pitch"] = option
        except _PROBE_ERRORS:
            pass
    if ((result["feasible"] and result["predicted_reached"]) or result.get("slide")
            or (result.get("collision") or {}).get("requires_remeasurement")):
        return result
    if _BATCH_IK.get() is not None:
        # Half-turns are suggestions, never substitutes for a requested target.
        # Do not recursively explore them on every unreachable candidate.
        if result.get("reason", "").startswith(("left: out of reach:", "right: out of reach:")):
            return result
        checks["advisory"] = True

    # Diagnose from the same route segment. A suggested pose must pass the paired
    # path and obstacle checks, but must never advance the caller's projection.
    source = projection if projection is not None else primitives
    state = projection.state if projection is not None else primitives._last_obs["state"]
    collision = result.get("collision") or {}
    entry = collision.get("entry") or {}
    side = collision.get("arm")
    if (entry.get("status") in ("blocked_before_contact", "insufficient_margin")
            and collision["hand_section"].startswith("finger_") and not handoff
            and not any(s.get("_entry_refusal") for s in specs.values())
            and side not in loaded_arms and side not in getattr(source, "_holds", {})
            and side not in getattr(source, "_uncertain_grips", {})
            and side not in (scene or {}).get("payloads", {})):
        spec = specs[side]
        rotation, _ = kin.requested_orientation(
            kin.fk(side, _joints(state, side))[:3, :3], spec.get("pitch"), spec.get("yaw"), spec.get("roll"))
        xyz = _centered_entry(collision, scene["obstacles"], spec, rotation)
        if xyz is not None:
            command = spec.get("opening", _command(spec.get("gripper", 0)))
            if command is None:
                command = _keep(source, state, side)
            gap = joint_gap_mm(min(_opening(state, side), command))
            if not assess_grasp(spec["grasp"], xyz, rotation, gap, lite_mode=_lite_mode(primitives))[0]:
                proposed = {**specs, side: {**spec, "xyz": xyz}}
                trial = _pair(primitives, start_joints, **proposed,
                              projection=_RouteProjection(source, state), **checks)
                if trial["feasible"] and trial["predicted_reached"]:
                    entry["centered_xyz"] = xyz
                    result["reason"] = result["reason"].removesuffix(" Change approach or grip.") + (
                        f" Centering {side} xyz={xyz} passes this segment. Keep gap and contacts. "
                        "Preview the revised route.")
                    return result
    alternative_rolls = {}
    for arm, spec in specs.items():
        if ("xyz" not in spec or arm in loaded_arms or arm in getattr(source, "_holds", {})
                or arm in (scene or {}).get("payloads", {}) or arm in getattr(source, "_uncertain_grips", {})):
            continue
        # A wide object can hold the pads apart under a closing command. A requested
        # opening at the next pose does not establish that the current grasp is free.
        current = _keep(source, state, arm)
        opening = spec.get("opening", _command(spec.get("gripper", 0)))
        if opening is None:
            opening = current
        if min(_opening(state, arm), current, opening) < OPEN_FOR_HALF_TURN:
            continue
        roll = spec.get("roll")
        if roll is None:
            roll = kin.angles(kin.fk(arm, _joints(state, arm))[:3, :3])[2]
        alternative_rolls[arm] = float(roll) % 360.0 - 180.0

    for count in range(1, len(alternative_rolls) + 1):
        for arms in combinations(alternative_rolls, count):
            proposed = {**specs, **{a: {**specs[a], "roll": alternative_rolls[a]} for a in arms}}
            trial = _pair(primitives, start_joints, **proposed,
                          projection=_RouteProjection(source, state), **checks)
            if trial["feasible"] and trial["predicted_reached"]:
                rolls = ", ".join(f"{a} roll={alternative_rolls[a]:.2f}" for a in arms)
                result["reason"] += (f"; a half-turn passes preflight with {rolls}. "
                                     "Preview an explicit turn in clearance before entry.")
                return result
    return result


def _pickup_exit(primitives, state, start_joints, pose, pickup, loaded_arms):
    """Solve a fixed transport start once, without fabricating a loaded path from home."""
    arm = pickup["arm"]
    if (arm in loaded_arms or arm in getattr(primitives, "_holds", {})
            or (not _lite_mode(primitives) and arm in getattr(primitives, "_uncertain_grips", {}))):
        raise ValueError("Cannot assume a new pickup on an occupied or unconfirmed arm")
    primitives._check_cancelled()
    current = _joints(state, arm)
    target, _ = _target(arm, current, pose["xyz"], pose["pitch"], pose["yaw"], pose.get("roll", 0.))
    solution = preview_ik.best(arm, target, current, start_joints[arm])
    limits = _move_tolerances(pose.get("position_tol_mm", MOVE_TOL_MM),
                              pose.get("angle_tol_deg", MOVE_TOL_DEG))
    errors, miss = _predict(arm, solution.q, target, limits)
    if solution.collides:
        miss = "pickup exit intersects the table"
    elif not solution.ok and (solution.pos_err_m > NEAR_M or solution.rot_err_deg > NEAR_DEG):
        miss = _unreachable(solution)
    joints = {a: solution.q if a == arm else _joints(state, a) for a in ARMS}
    report = dict(feasible=not miss, predicted_reached=not miss, approximate=not solution.ok,
                  paired_targets=0, **{arm: errors})
    if miss:
        report["reason"] = f"Pickup exit: {miss}"
    return target[:3, :3], joints, report


def _start_transport(primitives, projection, scene, pickup, exit_pose):
    """Check the exit posture with its load, then continue through ordinary route checks."""
    from .layout_geometry import attach_pickup

    rotation, joints, report = exit_pose
    if not report["feasible"]:
        return report
    attach_pickup(scene, pickup, rotation)
    arm = pickup["arm"]
    grips = {a: pickup["opening"] if a == arm else None for a in ARMS}
    projection.advance(joints, grips, (arm,))
    spans = {a: (_opening(projection.state, a), _keep(projection, projection.state, a)) for a in ARMS}
    issue = _path_issue(primitives, joints, joints, spans, scene=scene)
    if issue:
        return dict(feasible=False, predicted_reached=False, reason=f"Pickup exit: {issue}", **_collision(issue))
    return report


def preview_routes(primitives, start_joints, candidates, *, scene=None, loaded_arms=(), layout=None,
                   _corridor_arms=(), _slide_goal=None, _trace=None):
    state = _obs(primitives)["state"]
    results = []
    geometry = []
    pickup = (layout or {}).get("pickup")
    batch = _BATCH_IK.get()
    failures = batch.failures if batch else FailedPrefixes()
    if layout is not None:
        from .layout_geometry import head_resolution, shifted_scene, support_envelope

        if len(layout["shifts_xy"]) != len(candidates):
            raise ValueError("Each layout needs one route")
        if pickup:
            first = candidates[0][0][pickup["arm"]]
            exit_pose = _pickup_exit(primitives, state, start_joints, first, pickup, loaded_arms)
    for i, route in enumerate(candidates):
        local_scene = scene
        if layout is not None:
            support, delta = layout["support"], layout["shifts_xy"][i]
            origin_scene = scene
            prior = getattr(primitives, "_slides", {}).get(support) if isinstance(support, str) else None
            if prior and prior.unanchored and not pickup and len(route) == 1:
                origin_scene = slide_guard.layout_origin(
                    scene, prior, route[0], state, _loads(primitives, scene, loaded_arms))
            local_scene, sweep = shifted_scene(origin_scene, support, delta)
            box = support_envelope(local_scene, support)
            geometry.append(dict(shift_xy=delta, center=box["center"], sweep=sweep,
                                 head=head_resolution(box)))
            if i == 0 and origin_scene is not scene:
                geometry[-1]["center_source"] = "projected_from_hand"
        projected = _RouteProjection(primitives, state)
        keys = {}
        # Final legs may request receiver advice. Shifted layouts, slides and
        # traces also need their own full projection, including all side data.
        if (len(route) > 1 and layout is None and _trace is None and _slide_goal is None
                and not _corridor_arms and (batch or len(candidates) > 1)):
            keys = failures.keys(primitives, start_joints, projected, local_scene, loaded_arms,
                                 "route", (("route", j, s) for j, s in enumerate(route[:-1])))
            if cached := failures.lookup(primitives, keys):
                results.append(cached)
                continue
        if _trace is not None:
            projected.trace = []
            _trace.append(projected.trace)
        if layout is not None:
            # A generic layout compares endpoint work poses. A Slide with a
            # named contact additionally translates the part from the real scene.
            projected.slide_layout = (origin_scene, dict(geometry[-1], support=support)
                                      if not pickup and len(route) == 1 else None)
        summary = dict(feasible=True, predicted_reached=True, approximate=False, paired_targets=0)
        endpoints = []
        for index, segment in enumerate(route):
            if index and _corridor_arms:
                # The insertion guard needs the actual predicted segment start, including IK error.
                summary.setdefault("_segment_starts", []).append(
                    {a: list(_joints(projected.state, a)) for a in _corridor_arms})
            if index + 1 < len(route):
                loaded = set(loaded_arms).union(projected._holds, (local_scene or {}).get("payloads", {}))
                if any(segment[arm].get("gripper") == 1 or
                       (arm in loaded and segment[arm].get("gripper") == -1)
                       for arm in ARMS):
                    if not _lite_mode(primitives):
                        summary.update(feasible=False, predicted_reached=False, failed_segment=index,
                                       reason="End the route at grasp or release; observe support before continuing.")
                        break
                    # Project hand commands only. The real payload and support
                    # are observed separately when the actor executes each leg.
                    summary["geometry_only"] = True
            obstacle = (segment.get("contact") or {}).get("obstacle")
            previous_slide = projected._slides.get(obstacle)
            if pickup and index == 0:
                result = _start_transport(primitives, projected, local_scene, pickup, exit_pose)
            else:
                result = _preview_pair(primitives, start_joints, **segment, scene=local_scene,
                                       projection=projected, loaded_arms=loaded_arms,
                                       receiver_advice=layout is None and index == len(route) - 1,
                                       probe_pitch=not any("transfer_check" in row for row in results))
            if not result["feasible"]:
                summary.update(feasible=False, predicted_reached=False, failed_segment=index,
                               reason=result["reason"])
                for key in ("collision", "slide", "grasp_constraints"):
                    if key in result:
                        summary[key] = result[key]
                break
            if obstacle in projected._slides and projected._slides[obstacle] is not previous_slide:
                summary.setdefault("slide_segments", []).append(index)
                if "slide_advice" in result:
                    summary.setdefault("slide_advice", result["slide_advice"])
                if index + 1 < len(route):
                    local_scene = projected._slides[obstacle].forecast(local_scene)
            if _slide_goal is not None:
                arm = segment["contact"]["arm"]
                endpoints.append((_joints(projected.state, arm), _opening(projected.state, arm)))
            _segment_warnings(summary, result, f"segment {index}")
            if result.get("grasp_constraints"):
                summary.setdefault("grasp_constraints", result["grasp_constraints"])
            if "transfer_check" in result:
                summary["transfer_check"] = result["transfer_check"]
            summary["paired_targets"] += result["paired_targets"]
            summary["approximate"] |= result["approximate"]
            for arm in ARMS:
                if arm in result:
                    worst = summary.setdefault(arm, {})
                    for key, error in result[arm].items():
                        worst[key] = max(worst.get(key, 0.), error)
            if not result["predicted_reached"]:
                summary.update(predicted_reached=False, failed_segment=index, reason=result["reason"])
                break
        if _slide_goal is not None and summary["predicted_reached"]:
            summary["edge_checked"] = (summary.get("slide_segments") == [2] and
                slide_guard.checked_edge(route, endpoints, scene, measured_joints(primitives._last_obs), _slide_goal))
        if not summary["predicted_reached"]:
            summary.pop("pace_option", None)
            summary.pop("slide_advice", None)
            failures.remember(keys, summary)
        results.append(summary)
    if layout is not None:
        return {"routes": results, "layout_geometry": geometry}
    return {"routes": results}


def _pair(primitives, start_joints, left, right, *, preview, handoff, scene, contact=None,
          projection=None, loaded_arms=(), advisory=False, candidate_giver=None):
    stage = (handoff or {}).get("stage")
    receiver = (handoff or {}).get("receiver")
    # In Lite the receiver can still change its grip or pose after approach.
    # Check the commanded sweep now and the closing sweep at actual closure.
    # Optional pitch suggestions must still prove the proposed closure.
    check_close = not _lite_mode(primitives) or (preview and advisory)
    close_at_target = receiver if stage == "approach" and check_close else None
    state = projection.state if projection is not None else _obs(primitives)["state"]
    specs = {"left": left, "right": right}
    start = {a: _joints(state, a) for a in ARMS}
    openings = {a: _opening(state, a) for a in ARMS}
    paths, goals, grips, details, limits = {}, {}, {}, {}, {}
    acting = tuple(a for a in ARMS if not specs[a].get("hold"))
    grip_state = projection if projection is not None else primitives
    held = getattr(grip_state, "_holds", {})
    loads = _loads(grip_state, scene, loaded_arms)
    fallbacks = {}
    batch = _BATCH_IK.get() if preview else None

    def refused(issue, prefix=""):
        reason = prefix + str(issue)
        if preview:
            return dict(feasible=False, predicted_reached=False, approximate=False,
                        reason=reason, **_collision(issue, supports_contact=True))
        return dict(reached=False, blocked=True, reason=reason, steps_used=0,
                    **_collision(issue, supports_contact=True))

    for a, spec in specs.items():
        primitives._check_cancelled()
        if "xyz" in spec:
            args = dict(spec)
            args.pop("grasp", None)
            args.pop("pick", None)
            args.pop("_entry_refusal", None)
            args.pop("_entry_warning", None)
            args.pop("_approach_grasp", None)
            limits[a] = _move_tolerances(args.pop("position_tol_mm", MOVE_TOL_MM),
                                         args.pop("angle_tol_deg", MOVE_TOL_DEG))
            speed = args.get("speed", 1.)
            pace_context = None
            if (speed == "auto" or (preview and not advisory and _lite_mode(primitives)
                                    and _speed(speed) < 1 and not contact and not handoff and len(acting) == 1)):
                pace_context = (grip_state, scene, contact, bool(handoff or len(acting) > 1), spec, loads)
            paths[a], goals[a], grips[a], details[a] = _prepare_move(
                state, start_joints, a, limits=limits[a], loaded=a in loads,
                both_loaded=loads.issuperset(ARMS), fallbacks=fallbacks,
                lite_mode=_lite_mode(primitives), defer_ik=batch is not None, pace_context=pace_context, **args)
            if not paths[a]:
                failure = refused(f"{a}: {details[a].get('reason') or details[a]['ik_error']}")
                if batch is not None and not advisory:
                    # Only a failed arm-local plan from the actual start is
                    # independent of the other arm's proposed motion.
                    if projection is None:
                        failure["_batch_failed_arm"] = a
                    if "_unreachable_angles" in details[a]:
                        batch.record(a, start[a], spec["xyz"], details[a]["_unreachable_angles"],
                                     start_joints, primitives._check_cancelled)
                return failure
        else:
            paths[a] = [held[a][0] if a in held else start[a]]
            grips[a] = None if spec.get("hold") else spec.get("opening", _command(spec["gripper"]))

    def spans(obs):
        # A closing jaw can stop early on a load. Enclose the full possible
        # stroke even when one hand is commanded to maintain its squeeze.
        return {a: (_opening(obs, a), _keep(grip_state, obs, a) if grips[a] is None else grips[a])
                for a in ARMS}

    planned_spans = spans(state)
    stationary = (_stationary_load(grip_state, state, scene, acting, planned_spans)
                  if goals else None)
    binding = {}
    targets, block = _checked_segment(
        primitives, start, paths, details, fallbacks, planned_spans, scene, contact, binding,
        stationary)
    sweep_contact = contact
    if binding:
        contact = {**contact, **binding}
    stroke, issue = slide_guard.prepare(primitives, grip_state, scene, contact, specs,
                                        loads, start, targets, planned_spans)
    if issue and not block:
        slide = {"status": "blocked", "object": contact["obstacle"]}
        result = {**refused(issue), "slide": slide}
        if isinstance(issue, slide_guard.EdgeRequired) and not handoff and projection is None:
            result["_edge_routes"] = list(slide_guard.edge_routes(primitives, scene, contact, specs, start, planned_spans))
        return result
    if block:
        result = refused(*block)
        if preview:
            _explain_entry(result, specs, start, targets[-1], details, planned_spans)
        return result

    if close_at_target is not None:
        # Check the receiver before spending actions. The real closing sweep is checked again.
        arm = close_at_target
        planned_tcp, within, _ = _receiver_position(arm, targets[-1][arm], specs[arm]["xyz"])
        if not within:
            return refused("receiver IK misses the requested handoff position by more than 2 mm")
        issue = _closure_issue(primitives, arm, targets[-1], planned_spans, scene, contact)
        if issue:
            return refused(issue, "receiver closure at target: ")

    # Recompute from the current state even when a caller skipped or reused a preview.
    # Both sides, including gripper-only commands, wait for every pose to pass.
    errors, misses = {}, []
    warnings = {a: spec["_entry_warning"] for a, spec in specs.items() if "_entry_warning" in spec}
    fit = None
    for a, goal in goals.items():
        errors[a], miss = _predict(a, targets[-1][a], goal, limits[a])
        if miss:
            misses.append(miss)
        info = {} if preview else None
        issue, warning = _entry_review(grip_state, state, a, targets[-1][a], grips[a], specs[a].get("grasp"),
                                       specs[a].get("_approach_grasp"), lite_mode=_lite_mode(primitives),
                                       diagnostics=info)
        if issue:
            if info:
                if ("tip_margin_mm" in info and not misses and not handoff and a not in loads
                        and a not in getattr(grip_state, "_uncertain_grips", {})
                        and _tip_trial(primitives, a, specs, targets[-1], planned_spans, scene, contact)):
                    info["fingertip_trial"] = (
                        "Entry and closing sweep clear. Fingertip trial possible. "
                        "Check both pads and object following on a short test lift.")
                fit = fit or dict(arm=a, **info)
            if not _lite_mode(primitives):
                result = refused(issue, f"{a} grasp: ")
                if fit:
                    result["grasp_constraints"] = fit
                return result
            # Keep the FK and collision verdict independent of grasp quality.
            warning = issue
        if warning:
            warnings[a] = warning
    if not misses:
        for spec in specs.values():
            if spec.get("_entry_refusal"):
                return refused(spec["_entry_refusal"])
    if preview:
        result = dict(feasible=True, predicted_reached=not misses,
                      approximate=any(d.get("note") for d in details.values()),
                      joint_targets={a: len(paths[a]) for a in ARMS},
                      paired_targets=len(targets), **errors)
        # An ordinary reach can tolerate a larger error. Its verdict remains
        # independent of the predicted precision and clearance for a handoff.
        if (not misses and candidate_giver and candidate_giver in (scene or {}).get("payloads", {})
                and contact["arm"] not in loads and not getattr(grip_state, "_uncertain_grips", {})):
            arm = contact["arm"]
            try:
                _, within, mm = _receiver_position(arm, targets[-1][arm], specs[arm]["xyz"])
                issue = _closure_issue(primitives, arm, targets[-1], planned_spans, scene, contact)
                check = dict(receiver=arm, position_error_mm=mm, within_2_mm=within,
                             closure_clear=not issue, path=specs[arm].get("path", "auto"))
                if issue:
                    check["closure_issue"] = str(issue)
                result["transfer_check"] = check
            except _PROBE_ERRORS:
                pass
        if warnings:
            result["grasp_warnings"] = warnings
        if fit and not misses:
            result["grasp_constraints"] = fit
        if stroke and stroke.advice and not misses:
            result["slide_advice"] = stroke.advice
        if paces := {a: d["pace"] for a, d in details.items() if "pace" in d}:
            result["pace"] = paces
        if not (misses or warnings or handoff or contact or stroke) and len(acting) == 1:
            side = acting[0]
            if alternative := details.get(side, {}).get("_faster"):
                phase, rate, faster = alternative
                # Re-sweep with the same opposing arm, box margins and
                # gripper spans. Neither geometry nor projection is changed.
                trial, blocked = _checked_segment(
                    primitives, start, {**paths, side: faster}, {}, {}, planned_spans, scene, None,
                    None, stationary)
                if not blocked:
                    result["pace_option"] = dict(
                        arm=side, phase=phase, speed=rate, paired_targets=len(trial),
                        saved_targets=len(targets) - len(trial))
        if misses:
            result["reason"] = " | ".join(misses)
        if projection is None:
            result["final_joints"] = {a: [float(v) for v in targets[-1][a]] for a in ARMS}
        elif not misses:
            if getattr(projection, "trace", None) is not None:
                projection.trace.extend(targets)
            projection.advance(targets[-1], grips, acting)
            if stroke:
                stroke.projected = True
                projection._slides[stroke.name] = stroke
            elif contact:
                slide_guard.clear_departed(projection, scene, contact, targets[-1], planned_spans)
        return result
    if misses and not _lite_mode(primitives):
        return {**refused(" | ".join(misses)), "predicted_reached": False}

    status: dict[str, Any] = {}
    steps = index = retries = 0
    reason = None
    stalled = set()
    # Gripper-only strokes get the same settling criterion as set_gripper.
    moving_fingers = {a for a in ARMS if a not in goals and grips[a] is not None}
    watch = _carry_watch(primitives, state, loads, grips, exclude=moving_fingers)
    origin = None
    while True:
        primitives._check_cancelled()
        target = targets[index]
        actual = {a: _joints(state, a) for a in ARMS}
        # A loaded or obstructed arm can lag behind the preflight trajectory.
        window = _settle_progress(_segment(index, len(targets)), contact, origin, state, target)
        issue = _path_issue(primitives, actual, target, spans(state), scene=scene, contact=sweep_contact,
                            progress=window, contact_binding=binding, stationary_load=stationary)
        if stroke and not issue:
            issue = stroke.live_issue(actual, target, spans(state), scene)
        if issue:
            reason = issue
            break
        before = state
        if stroke and not steps:
            snapshot = stroke.begin(primitives)
        if contact and origin is None:
            origin = {a: actual[a] for a in goals}
        state, status = _act(primitives, state, target, grips, acting=acting)
        steps += 1
        if _spent(status) or status.get("over"):
            reason = "episode ended"
            break
        if reason := _retention_issue(watch, state, steps):
            break
        if steps >= 2:
            moving_fingers = {
                a for a in moving_fingers
                if abs(_opening(state, a) - _opening(before, a)) >= GRIP_STILL
            }
        if moving_fingers and steps >= GRIP_MAX_ACTIONS:
            reason = f"{', '.join(sorted(moving_fingers))} gripper did not settle"
            break

        final = index == len(targets) - 1
        tolerance = 0.01 if final else 0.05
        lagging = [
            a for a in ARMS
            if np.max(np.abs(np.subtract(_joints(state, a), target[a]))) > tolerance
        ]
        if final and close_at_target is not None and close_at_target not in lagging:
            # A few millimetres of tracking lag can miss a thin exposed edge.
            actual_tcp = _tcp(close_at_target, _joints(state, close_at_target))
            if np.linalg.norm(actual_tcp - planned_tcp) > .001:
                lagging.append(close_at_target)
        if lagging:
            # Hold both targets while tracking catches up. Never drive the other
            # arm past a stalled one on a now invalid coordinated path.
            retries += 1
            if retries >= (SETTLE_ACTIONS if final else 2):
                stalled.update(lagging)
                reason = f"{', '.join(lagging)} arm stopped short of its waypoint"
                break
            continue
        retries = 0
        if not final:
            index += 1
            origin = None
        elif not moving_fingers:
            break

    ended = _spent(status) or bool(status.get("over"))
    results = {}
    for a in ARMS:
        if a in goals:
            results[a] = _finish_move(
                state, details[a], goals[a], paths[a][-1], steps, limits[a],
                check_lag=reason is None,
            )
            _grasp_note(results[a], a, warnings.get(a))
            if a in stalled:
                results[a]["blocked"] = True
        elif grips[a] is not None:
            results[a] = _grip_result(state, a, grips[a], openings[a], steps, status,
                                      measured_joints(primitives._last_obs))
            if watch.alerts and a in moving_fingers:
                results[a].update(holding=None, width_m=None)
            # Stopped fingers can mean contact. Never report a requested opening
            # as complete solely because the fingers stopped moving.
            if not reason and grips[a] > 0 and abs(_opening(state, a) - grips[a]) > 0.03:
                reason = f"{a} gripper stopped away from the requested opening"
    blocked = not ended and (reason is not None or any(r.get("blocked") for r in results.values()))
    reached = not ended and not blocked and all(r.get("reached", True) for r in results.values())
    result = {
        **{a: results.get(a) for a in ARMS},
        "steps_used": steps,
        "blocked": blocked,
        "reached": reached,
        "reason": str(reason) if reason else None,
        **_collision(reason, supports_contact=True),
    }
    if warnings:
        result["grasp_warnings"] = warnings
    if watch.alerts:
        result["grasp_alerts"] = watch.alerts
    if not stroke and contact and steps:
        actual = {a: _joints(state, a) for a in ARMS}
        slide_guard.clear_departed(primitives, scene, contact, actual, spans(state))
    return stroke.finish(primitives, scene, result, snapshot) if stroke and steps else result


def _home_path(primitives, start, initial, arms, tol, lift):
    """Build explicit joint targets so preview and execution follow the same swing."""
    path, lifted = [], {}
    current = dict(start)
    for arm in arms if lift else ():
        q = current[arm]
        if np.max(np.abs(np.subtract(q, initial[arm]))) <= tol:
            continue
        pose = _pose_of(arm, q)
        if pose[2, 3] >= HOME_LIFT_BELOW:
            continue
        for dz in (HOME_LIFT_M, HOME_LIFT_M * 2 / 3, HOME_LIFT_M / 3):
            primitives._check_cancelled()
            up = pose.copy()
            up[2, 3] += dz
            ways, why = kin.line_path(arm, q, up)
            if why is None:
                for way in _followable(q, ways):
                    current = {**current, arm: way}
                    path.append(current)
                lifted[arm] = round(dz, 3)
                break
        else:
            return [], {}, f"{arm} cannot lift clear before return. Withdraw manually"

    delta = {a: np.subtract(initial[a], current[a]) for a in arms}
    distance = max(float(np.max(np.abs(d))) for d in delta.values())
    if distance > tol:
        count = math.ceil(distance / JOINT_STEP_RAD)
        for i in range(1, count + 1):
            path.append({**current, **{
                a: (current[a] + delta[a] * (i / count)).tolist() for a in arms
            }})
    return path, lifted, None


def home(
    primitives: Any,
    start_joints: dict[str, list[float]],
    arm: str = "both",
    tol: float = HOME_TOL_RAD,
    max_steps: int | None = None,
    lift: bool = True,
    *,
    avoid=(),
    preview: bool = False,
    scene=None,
) -> dict[str, Any]:
    """Check the complete return before moving, then check tracking on each action."""
    if arm not in (*ARMS, "both"):
        return {"error": "arm must be 'left', 'right' or 'both'"}
    arms = ARMS if arm == "both" else (arm,)
    state = _obs(primitives)["state"]
    start, grips = _hold_targets(primitives, state, acting=arms)
    path, lifted, issue = _home_path(primitives, start, start_joints, arms, tol, lift)
    steps = 0

    def result(reason=None, *, ended=False):
        error = max(float(np.max(np.abs(np.subtract(_joints(state, a), start_joints[a]))))
                    for a in arms)
        return dict(arm=arm, reached=reason is None and error <= tol,
                    max_joint_error_rad=round(error, 4), steps_used=steps,
                    blocked=bool(reason and not ended), reason=reason,
                    lifted_m=lifted if reason is None else {})

    def check(previous, target, i):
        spans = {a: (_opening(state, a), grips[a]) for a in ARMS}
        return _path_issue(primitives, previous, target, spans, avoid=avoid, scene=scene,
                           progress=_segment(i - 1, len(path)))

    previous = {a: _joints(state, a) for a in ARMS}
    collision = {}
    for i, target in enumerate(path, 1):
        primitives._check_cancelled()
        issue = check(previous, target, i)
        if issue:
            collision = _collision(issue)
            issue = f"return step {i}: {issue}"
            break
        previous = target
    if preview:
        poses = [start, *path]
        indices = np.linspace(0, len(path), min(7, len(poses)), dtype=int)
        return dict(feasible=issue is None, reason=issue, planned_steps=len(path),
                    tcp_samples={a: [_tcp(a, poses[i][a]) for i in indices] for a in arms},
                    **collision)
    if issue:
        return {**result(issue), **collision}

    limit = max(HOME_MAX_ACTIONS, len(path) + SETTLE_ACTIONS) if max_steps is None else max_steps
    status = getattr(primitives.env, "get_status", lambda: {})() or {}
    watch = _carry_watch(primitives, state, _loads(primitives, scene, ()))
    for i, target in enumerate(path, 1):
        for _ in range(SETTLE_ACTIONS + 1):
            primitives._check_cancelled()
            if _spent(status):
                return result("episode ended", ended=True)
            if steps >= limit:
                return result("return did not settle in time")
            actual = {a: _joints(state, a) for a in ARMS}
            issue = check(actual, target, i)
            if issue:
                return {**result(f"return step {i}: {issue}"), **_collision(issue)}
            state, status = _act(primitives, state, target, grips, acting=arms)
            steps += 1
            if not _spent(status) and (reason := _retention_issue(watch, state, steps)):
                return {**result(reason), "grasp_alerts": watch.alerts}
            lag = max(float(np.max(np.abs(np.subtract(_joints(state, a), target[a]))))
                      for a in arms)
            if lag <= (tol if i == len(path) else .05):
                break
        else:
            return result("return stalled. Inspect clearance before retrying")
    return result()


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


def _heights(primitives: Any) -> dict[str, tuple[float, str, float | None]]:
    known = getattr(primitives, "_measured_heights", None)
    if known is None:
        known = {}
        try:
            primitives._measured_heights = known
        except AttributeError:
            pass
    return known


def _behind_robot(mask: np.ndarray, outline: np.ndarray) -> bool:
    """Whether the robot's outline runs along the mask's edge: it then hides part of the object."""

    grown = mask.copy()
    for _ in range(RIM_PX):
        wider = grown.copy()
        wider[1:] |= grown[:-1]
        wider[:-1] |= grown[1:]
        wider[:, 1:] |= grown[:, :-1]
        wider[:, :-1] |= grown[:, 1:]
        grown = wider
    rim = grown & ~mask
    return bool(rim.any()) and float(outline[rim].mean()) >= HIDDEN_RIM_SHARE


def _measure_in_colour(
    primitives: Any,
    obs: dict[str, Any],
    camera: str,
    mask: np.ndarray,
    text_prompt: str | None,
    min_score: float,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """An object's geometry from its mask in ``camera`` and whatever the other cameras show of it.

    The other cameras are asked for the object twice: by the same words, and by the pixels
    where points of the first mask's rays fall in their image (:func:`.robodojo_sight.seeds`);
    :func:`.robodojo_sight.measure` takes of those masks the one that is the same object.
    Returns the geometry (``object_geometry`` of the surface points) and what was seen.
    """

    state = _shown(obs)
    vision = obs.get("vision") or {}
    seen: dict[str, Any] = {"views": 1}
    view = _view(camera, state)
    if view is None:
        return None, seen
    first = sight.Sight(view, mask)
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
            others.append([sight.Sight(other, m, robot) for m in masks])
    key = " ".join(str(text_prompt or "").lower().split())
    known = _heights(primitives).get(key) if key else None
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
            seen["occluded"] = True
            if res.get("outgrown"):
                # two cameras measured it taller than what shows now: the rest is behind the arm
                seen["hidden"] = (
                    "the robot's arm hides part of it now (move the arm away and locate again)"
                )
                return None, seen
            seen["guess"] = (
                "one camera sees it and the robot's arm is in front of part of it: its size and "
                "place may be off (move the arm away and locate again)"
            )
            points = np.asarray(res["points"], dtype=np.float64)
            return object_geometry(points), seen
    if res["views"] >= 2:
        rough = res["match"] is not None and res["match"] < ROUGH_MATCH
        if key and not rough:
            # only what the cameras agreed on well is kept: a rough reading (an object in the
            # gripper read as a column down to the table) would spoil every later one
            _heights(primitives)[key] = (float(res["height_m"]), str(res["kind"]), res["match"])
        if rough:
            seen["guess"] = "the cameras agree only roughly: its height may be centimetres off"
    elif res.get("remembered"):
        seen["guess"] = "its height as measured before"
    else:
        seen["guess"] = "one camera sees it: its height is a guess"
    points = np.asarray(res["points"], dtype=np.float64)
    _demo_event(
        primitives,
        "object_geometry",
        f"从 {len(points)} 个表面点计算中心、顶部和轮廓长轴方向",
        "running",
    )
    geometry = object_geometry(points)
    if geometry is not None:
        _demo_event(
            primitives,
            "object_geometry",
            (
                f"center_xyz={geometry['center_xyz']}，top_z={geometry['top_z']:.3f} m，"
                f"long_axis_deg={geometry['long_axis_deg']:.1f}°"
            ),
            "done",
        )
        seen["region"] = {"camera": camera, "rows": res["rows"], "cols": res["cols"], "points": points}
        _scene(primitives, obs)["regions"].append(seen["region"])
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
    _, seen = _measure_in_colour(primitives, obs, camera, mask, None, 0.0)
    if "region" in seen:
        hit = in_region(seen["region"])
        if hit is not None:
            return hit
    elif seen.get("occluded"):
        # An occluded mask may give a rough size without reliable pixel depths.
        # Don't reuse an unrelated region or remember the whole mask as flat.
        return on_table()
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

    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return {"error": "text_prompt must be a non-empty string"}
    _demo_event(
        primitives,
        "robo.locate",
        f"目标提示词：{text_prompt.strip()}；主视角：{camera}",
        "running",
    )
    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return {"error": "sam3_client not configured"}
    _demo_event(
        primitives,
        "sam3_local.LocalSam3.segment",
        f"SAM3 文本分割：{text_prompt.strip()}（{camera}）",
        "running",
    )
    res = sam3.segment(color, text_prompt=text_prompt, min_score=float(min_score))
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
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    out: dict[str, Any] = {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3),
        "area_px": int(mask.sum()),
        "centroid_rc": [int(rows.mean()), int(cols.mean())] if len(rows) else None,
        # Tight bounds on the same visible mask used for geometry, even when
        # SAM supplies no detector box. Right and bottom are slice endpoints.
        "bbox": [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]
        if len(rows) else None,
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
            return out
    geo, seen = _measure_in_colour(primitives, obs, camera, mask, text_prompt, float(min_score))
    out["views"] = seen["views"]
    if seen.get("guess"):
        out["height_guess"] = seen["guess"]
    if geo is None:
        out["geometry_error"] = (
            seen.get("hidden") or "too little of it above the table (flat, far or hidden)"
        )
        return out
    x, y = float(geo["center_xyz"][0]), float(geo["center_xyz"][1])
    if not (
        kin.TABLE_X[0] - OFF_TABLE_M <= x <= kin.TABLE_X[1] + OFF_TABLE_M
        and kin.TABLE_Y[0] - OFF_TABLE_M <= y <= kin.TABLE_Y[1] + OFF_TABLE_M
    ):
        out["geometry_error"] = "what the mask shows is not on the table"
        return out
    out.update(geo)
    _demo_event(primitives, "robo.locate", "无深度多视角测量完成", "done")
    return out


__all__ = [
    "HOME_MAX_ACTIONS",
    "HOME_TOL_RAD",
    "back_project",
    "extrinsic_of",
    "grip",
    "hold",
    "home",
    "insert",
    "locate",
    "move_pose",
    "move_both",
    "preview_both",
    "preview_routes",
    "wait",
    "object_geometry",
    "probe",
]
