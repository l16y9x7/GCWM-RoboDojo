# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The RoboDojo robot under RoboDojo's own evaluation client: colour images, no depth image.

RoboDojo's evaluation client sends three colour images and the robot's state; the depth
image and the camera matrices its simulator can give are switched off in the client's
configuration (``env_cfg/arx_x5.yml``), and a policy cannot switch them on from its side.
The robot here works from that default: ``locate`` measures an object from its masks in the
cameras that see it (:mod:`GCWM.hosts.robodojo_sight`), ``back_project`` answers for the
object under a pixel, ``camera_meta`` is worked out from the robot's state.  Motion and the
gripper are :class:`GCWM.robodojo.RobodojoRobot`'s.

The host is :mod:`GCWM.hosts.xpolicylab_robodojo`.
"""

from __future__ import annotations

import math
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ._backend import ContactEvidenceRequired, GraspEvidenceRequired
from ._robot import motion_command
from .preview_search import preview_passed
from .robodojo import (
    MOVE_TOL_MM,
    ArmState,
    DualMove,
    Gripper,
    Home,
    Move,
    ObjectPose,
    RobodojoRobot,
    Segment,
    State,
    WorldPoint,
    _arm,
    _camera,
    _floats,
    _side_args,
    _speed,
    _tuple3,
)
from .robots import RobotAdapter

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class ObjectSight(ObjectPose):
    """Outcome of ``locate``: an object measured from its masks in the colour cameras.

    found: SAM3 produced a mask scoring at least ``min_score``.
    center_xyz: [x, y, z] of the middle of the smallest rectangle around the
        object's footprint, at half its height above the table, metres.  A
        handle, a spout or a tail is part of the footprint and moves the
        middle away from the body's.  None when no 3D measurement was
        possible (see ``note``).
    top_z: height of the object's top surface.
    height_m: ``top_z`` above the table surface (0.765 m).
    length_m / width_m: the long and the short side of the smallest rectangle
        around the footprint.
    long_axis_deg: direction of the long side on the table, degrees from +x
        (-90 .. 90); of a square, one of its sides.
    grasp_yaw: the ``yaw`` for ``move_to(..., pitch=90, yaw=grasp_yaw)``:
        pointing straight down, the fingers then close across the short side
        (a cube's: across two faces).
    views: how many cameras agreed on the measurement.  1: nothing but the
        camera asked saw the object, and its height is a guess (see
        ``locate``); ``note`` says which guess.
    score: SAM3 confidence.
    centroid: (row, col) of the mask in the image, as ``Segment.centroid``.
    bbox: visible mask bounds (x0, y0, x1, y1) in original camera pixels,
        usable as image[y0:y1, x0:x1], or None without a mask.
    area_px: mask pixels.
    camera: the camera measured from.
    note: what limits the measurement (one camera only; two that agree only
        roughly; the mask is the robot's own arm, or not on the table; too
        flat or too far to measure), else None.

    The object is taken to stand on the table.  What other things or the
    robot's own arm hide of it is not measured, so a partly hidden object
    comes out smaller and off-centre.  A held object is usually not found from
    the head camera.
    """

    views: int = 1


@dataclass(frozen=True)
class SeenPoint(WorldPoint):
    """Outcome of ``back_project``: the point seen at one pixel.

    xyz: world [x, y, z], metres: where the pixel's ray meets the object under
        the pixel, or the table.
    depth_m: distance of that point along the camera's optical axis.
    surface: ``"object"`` when the pixel lies on something that could be
        measured, ``"table"`` when the point is on the table top (z = 0.765):
        the pixel shows the table, or something too flat or too far to measure.
    """

    surface: str = "table"


@dataclass
class _HeldTip:
    local: np.ndarray
    anchor: np.ndarray
    opening: float
    error_m: float
    step: int
    recheck: bool = False
    axial_error_m: float = 0.  # Only for a new measurement relative to a completed stroke.

    def predict(self, wrist, step):
        from .hosts import robodojo_kinematics as kin

        offset = kin.rot_from_quat(wrist.eef_quat) @ self.local
        return dict(status="predicted", step=step, xyz=(wrist.tcp_pos + offset).tolist(),
                    tip_offset=offset.tolist())


@dataclass
class _PrecisionGrasp:
    evidence_epoch: tuple | None = None
    at_approach: bool = False
    opening_target: float | None = None
    retry_on_open: bool = False


class RobodojoOfficialColourRobot(RobodojoRobot):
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
    seen from above): ``locate``'s ``grasp_yaw`` is that line across an
    object's narrow side.  The table
    surface is at z = 0.765; the arms stand on it at x = -0.30 and +0.30,
    y = -0.45.

    Two gripper conventions, do not mix them up.  COMMANDS are signed:
    ``robo.CLOSE`` (1) closes, ``robo.OPEN`` (-1) opens, ``robo.KEEP`` (0)
    leaves the gripper as it is. Request clearance with ``gap_mm``.
    ``state().left.gripper`` and ``Gripper.opening`` are raw feedback.

    Motion calls block until the primitive finishes and return a typed result.
    Once the state reports ``truncated``, further motion raises ``EpisodeFinished``.

    Perception is from colour images alone; there is no depth image.  A fixed
    head camera (``cam_head``, the whole table) and one wrist camera per arm
    (``cam_left_wrist``, ``cam_right_wrist``), 640x480 each, and where each
    one is, is known from the robot's state.  ``locate`` finds an object by a
    text prompt and measures it in 3D (centre, top, footprint, heading) from
    the cameras that see it: it takes two of them to measure a height.
    ``segment`` / ``back_project`` give a mask centroid and the world point at
    one pixel.  Object poses are never given.
    """

    NAME: ClassVar[str] = "robodojo_xpl_rgb"
    RESULT_TYPES: ClassVar[tuple[type, ...]] = (
        State,
        ArmState,
        Move,
        DualMove,
        Gripper,
        Home,
        ObjectSight,
        Segment,
        SeenPoint,
    )
    SUMMARY_KEYS: ClassVar[tuple[str, ...]] = (*RobodojoRobot.SUMMARY_KEYS, "views", "surface")

    def __init__(self, backend, *, ledger=None):
        from .observation_history import ObservationHistory

        super().__init__(backend, ledger=ledger)
        self._held_points = {}
        self._alignment = {}
        self._insert_pairs = {}
        self._insert_corridors = {}
        self._pair_references = {}
        self._observation_history = ObservationHistory()
        self._slipped_grasps = set()
        self._supporting = set()
        self._grasp_checks = {}
        self._contact_evidence = {}
        self._precision_release_arms = set()
        self._release_supports = {}  # Fixed entrances survive tip changes and staged opening.
        self._pending_open = {}

    def _loaded_arms(self):
        """Load evidence known to the colour robot in addition to the host's scene."""
        return self._supporting.union(
            self._held_points, self._insert_pairs, self._slipped_grasps,
            self._precision_release_arms,
        )

    def _readonly(self, tool, kwargs, **options):
        if tool in ("preview_both", "preview_routes") and (loaded := self._loaded_arms()):
            # Keep the preview context separate from the executable motion arguments.
            kwargs = {**kwargs, "loaded_arms": sorted(loaded)}
        result = super()._readonly(tool, kwargs, **options)
        if tool == "hold":
            if kwargs["active"]:
                self._supporting.add(kwargs["arm"])
            else:
                self._supporting.discard(kwargs["arm"])
        carrying = (tool == "scene" and kwargs.get("op") == "payload") or (tool == "hold" and kwargs["active"])
        if carrying:
            arm = kwargs["arm"]
            check = self._grasp_checks.get(arm)
            if check and check.retry_on_open:
                # Thin-object closure can be inconclusive until the actor confirms a load.
                self._precision_release_arms.add(arm)
        return result

    def _grasp_epoch(self):
        # A rejected path can record a new endpoint without advancing physics.
        tick = self._backend.env_steps()
        return ("sim", tick) if tick is not None else ("endpoint", self.state().step)

    @motion_command
    def grasp_check(self, arm, *, step=None, camera=None, pads=None, depth=None, aligned=None, cancel=False) -> dict:
        """Arm a precision Pick before approach. An executed OPEN with a specified
        gap also arms it automatically. To permit one stationary close, use
        grasp_check(arm, step=s, camera=cam, pads=(first_pad_text, other_pad_text),
        depth=overlap_text, aligned=True). Use three strings describing what is
        visible: where each pad sits on the feature and how far both overlap it.
        Cite a delivered view at the current action step, or one camera per pad.
        Use aligned=False when visibility or alignment is uncertain, and
        cancel=True when abandoning the grasp.
        """
        arm = _arm(arm)
        has_evidence = any(v is not None for v in (step, camera, pads, depth, aligned))
        if type(cancel) is not bool or (cancel and has_evidence):
            raise ValueError("Use cancel=True on its own to abandon a precision grasp")
        if cancel:
            self._grasp_checks.pop(arm, None)
            return {"status": "cancelled", "arm": arm}
        check = self._grasp_checks.setdefault(arm, _PrecisionGrasp())
        check.evidence_epoch = None
        check.retry_on_open = False
        if not has_evidence:
            return {"status": "awaiting_evidence", "arm": arm}
        check.at_approach = True
        if aligned is not None and type(aligned) is not bool:
            raise GraspEvidenceRequired(arm, self.state().step, "aligned must be True or False", argument_error=True)
        if aligned is not True:
            return {"status": "needs_view", "arm": arm, "step": self.state().step}
        current_step = self.state().step
        if type(step) is not int:
            raise GraspEvidenceRequired(arm, current_step, f"Pass the current integer action step, step={current_step}",
                                        argument_error=True)
        if step != current_step:
            raise GraspEvidenceRequired(arm, current_step, "Use the current numbered approach endpoint in grasp_check")
        valid_pads = (isinstance(pads, (list, tuple)) and len(pads) == 2
                      and all(isinstance(pad, str) and pad.strip() for pad in pads)
                      and len({" ".join(pad.split()).casefold() for pad in pads}) == 2)
        if not valid_pads or not isinstance(depth, str) or not depth.strip():
            raise GraspEvidenceRequired(
                arm, current_step, "Use pads=(first_pad_text, other_pad_text), depth=overlap_text: "
                "two distinct pad descriptions and one text description of their overlap on the same feature",
                argument_error=True,
            )
        if isinstance(camera, str):
            cameras = [camera]
        elif isinstance(camera, (list, tuple)) and len(camera) == 2:
            cameras = camera
        else:
            raise GraspEvidenceRequired(arm, current_step, "Set camera to one camera name or a pair in pad order",
                                        argument_error=True)
        if not all(isinstance(name, str) and name in self.CAMERAS for name in cameras):
            raise GraspEvidenceRequired(arm, current_step, f"Use a camera name from {self.CAMERAS}", argument_error=True)
        for name in dict.fromkeys(cameras):
            try:
                self._shown_camera(name, step, None)  # Granted after delivery to the model.
            except ValueError as exc:
                raise GraspEvidenceRequired(arm, step, str(exc)) from exc
        evidence = dict(arm=arm, step=step, camera=camera, pads=list(pads), depth=depth, aligned=True)
        record = self._ledger.open("grasp_check", evidence, stateful=False)
        check.evidence_epoch = self._grasp_epoch()
        record.ok = True
        record.summary = {"status": "ready", "arm": arm, "step": step}
        self._ledger.commit(record)
        return dict(record.summary)

    def _check_precision_strokes(self, specs):
        guarded = []
        for arm, check in self._grasp_checks.items():
            spec = specs.get(arm, {})
            closing = spec.get("gripper") == self.CLOSE and not check.retry_on_open
            if "opening" in spec and check.at_approach:
                # A positive setpoint can still squeeze. Repeating the previous
                # setpoint while the fingers travel is not a new squeeze.
                target = spec["opening"]
                if check.opening_target is None or target < check.opening_target:
                    closing = target < self._latest_state().arm(arm).gripper
            if closing:
                check.at_approach = True
                if "xyz" in spec:
                    raise GraspEvidenceRequired(arm, self._latest_state().step,
                                                f"Finish the {arm} approach, check both pads, then close in place")
                if check.evidence_epoch != self._grasp_epoch():
                    raise GraspEvidenceRequired(arm, self._latest_state().step,
                                                f"Check both {arm} pads on the current view before closing")
                guarded.append(arm)
        return guarded

    def _finish_release(self, arm):
        self._pending_open.pop(arm, None)
        self._release_supports.pop(arm, None)
        self._insert_pairs.pop(arm, None)
        self._insert_corridors.pop(arm, None)
        self._precision_release_arms.discard(arm)
        self._slipped_grasps.discard(arm)
        self._held_points.pop(arm, None)
        self._alignment.pop(arm, None)
        self._forget_contact_evidence(arm)
        self._forget_observations(arm)

    def _pause_open(self, arm):
        """Cancel the controller's target, including residual travel inside the grip tolerance."""
        if arm in self._pending_open and arm in self._release_supports:
            self._readonly("pause_open", {"arm": arm})
            self._pending_open.pop(arm)
        self._forget_contact_evidence(arm)

    def _pause_disputed_open(self, arm):
        seat = self._release_supports.get(arm)
        if arm in self._pending_open and seat and seat.needs_tip and seat.pose_issue(
                self._latest_state().arm(arm), self._held_points.get(arm)):
            self._pause_open(arm)

    def _check_release_motion(self, tool, specs):
        """Keep the working hand stationary while its fingers open at a measured seat."""
        for arm in self._release_supports:
            spec = specs.get(arm, {})
            wrist = self._latest_state().arm(arm)
            # Even wait and observer-only motion replay the controller's setpoint.
            # Cancel a disputed opening before any of them can advance physics.
            self._pause_disputed_open(arm)
            widening = spec.get("gripper") == self.OPEN and spec.get("opening", 1.) > wrist.gripper
            if not widening and arm not in self._pending_open:
                continue
            moving = ((tool == "home" and (arm in specs or "both" in specs))
                      or (tool == "insert" and arm in specs))
            if "xyz" in spec:
                moving = (math.dist(spec["xyz"], wrist.tcp_pos) > 1e-6
                          or any(abs(math.remainder(spec[a] - getattr(wrist, a), 360)) > .01
                                 for a in ("pitch", "yaw", "roll") if a in spec))
            if moving:
                # A staged opening may settle just short of its target. Freeze any
                # residual travel before moving the arm, even inside grip tolerance.
                pending = self._pending_open.get(arm, 1.)
                if not widening and pending < 1. and pending - wrist.gripper <= .03:
                    self._pause_open(arm)
                    continue
                raise ValueError(f"Keep the {arm} hand still during release. Open in place with "
                                 "set_gripper and wait for the measured opening before withdrawing.")

    def _stateful(self, tool, kwargs, build, *, milestones=None):
        specs = kwargs if tool == "move_both" else {kwargs.get("arm"): kwargs}
        self._check_release_motion(tool, specs)
        sized_open = [arm for arm in self.ARMS if "opening" in specs.get(arm, {})]
        guarded = self._check_precision_strokes(specs)
        advancing = [kwargs["arm"]] if tool == "insert" else []
        if tool in ("move_pose", "move_both"):
            advancing = self._check_insertion_path(specs)
        for arm in self._precision_release_arms:
            spec = specs.get(arm, {})
            if spec.get("gripper") != self.OPEN:
                continue
            # A receiver can back out of a fresh handoff while the giver still holds.
            handoff = getattr(self, "_handoff_contact", None)
            if (tool == "grip" and handoff and arm != handoff[0]
                    and handoff[1] == self._latest_state().step and arm not in self._release_supports):
                continue
            opening = spec.get("opening", 1.)
            check = self._grasp_checks.get(arm)
            if check and check.opening_target == opening and arm not in self._release_supports:
                continue  # Reissuing the same setpoint while the fingers travel.
            if opening > self._latest_state().arm(arm).gripper:
                self._require_contact_check(arm, "release")

        def update(payload):
            if payload.get("steps_used") == 0:
                # Neither hand moved. Keep the registered tip and its alignment history.
                return build(payload)
            if payload.get("steps_used", 0):
                self._precision_release_arms.update(advancing)
            for arm in self.ARMS:
                spec = specs.get(arm, {})
                if spec.get("gripper") in (self.OPEN, self.CLOSE):
                    # A new setpoint supersedes an unfinished opening. KEEP does not.
                    self._pending_open.pop(arm, None)
                if spec.get("gripper") == self.CLOSE:
                    grip = payload.get(arm) if tool == "move_both" else payload
                    if grip and grip.get("holding") is True:
                        self._supporting.add(arm)
                opening = spec.get("gripper") == self.OPEN
                if opening and payload.get("steps_used", 0):
                    self._supporting.discard(arm)
                    target = spec.get("opening", 1.)
                    if target == 1. or arm in self._release_supports:
                        self._pending_open[arm] = target
                    elif ((kwargs.get("handoff") or {}).get("stage") == "release"
                          and arm not in self._release_supports
                          and not payload.get("blocked") and not payload.get("truncated")):
                        self._finish_release(arm)
                    if arm in sized_open:
                        self._grasp_checks.setdefault(arm, _PrecisionGrasp())
                    check = self._grasp_checks.get(arm)
                    if check is not None:
                        check.evidence_epoch = None
                        check.opening_target = spec.get("opening", 1.0)
                        check.retry_on_open = False
                if "xyz" in spec and payload.get("steps_used", 0) and arm in self._grasp_checks:
                    self._grasp_checks[arm].at_approach = True
                if (spec.get("gripper") in (self.OPEN, self.CLOSE)
                        or payload.get("blocked") or payload.get("truncated")
                        or payload.get("ik_error") or (kwargs.get("handoff") or {}).get("stage") == "release"):
                    self._held_points.pop(arm, None)
                    self._alignment.pop(arm, None)
                    self._forget_observations(arm)
                # A setpoint may be reached during wait or another arm's motion.
                # Finishing a partial opening keeps all seating evidence.
                target = self._pending_open.get(arm)
                if (target is not None and not payload.get("blocked")
                        and not payload.get("truncated") and not payload.get("ik_error")):
                    measured = self._latest_state().arm(arm).gripper
                    if target == 1. and measured >= target - .03:
                        self._finish_release(arm)
                    elif measured >= target:
                        self._pending_open.pop(arm)
            result = build(payload)
            if payload.get("steps_used", 0) and payload.get("reached", True):
                for arm in guarded:
                    if specs[arm].get("gripper") != self.CLOSE:
                        continue
                    stroke = getattr(result, arm) if isinstance(result, DualMove) else result
                    if stroke.holding is True:
                        self._precision_release_arms.add(arm)
                        del self._grasp_checks[arm]
                    else:
                        check = self._grasp_checks[arm]
                        check.evidence_epoch = None
                        check.opening_target = 0.
                        check.retry_on_open = True
            return result

        call_index = len(self._ledger)
        try:
            return super()._stateful(tool, kwargs, update, milestones=milestones)
        except BaseException:
            if (self._ledger.motion_pause or {}).get("action") == "milestone_assignment":
                raise  # Input rejected before dispatch. The current evidence is still valid.
            self._held_points.clear()
            self._alignment.clear()
            self._pair_references.clear()
            self._observation_history.clear()
            self._contact_evidence.clear()
            # A failed backend reply may follow partial motion with no new endpoint.
            if len(self._ledger) > call_index and self._ledger.records[call_index].env_steps != 0:
                self._precision_release_arms.update(advancing)
                self._precision_release_arms.update(guarded)
                for arm in self.ARMS:
                    spec = specs.get(arm, {})
                    if arm in sized_open or (arm in self._grasp_checks and spec.get("gripper") == self.OPEN):
                        self._grasp_checks[arm] = _PrecisionGrasp(at_approach=True)
                    elif arm in self._grasp_checks and "xyz" in spec:
                        self._grasp_checks[arm].at_approach = True
            for check in self._grasp_checks.values():
                check.evidence_epoch = None
            raise

    def _check_insert_views(self, cameras, step):
        if type(step) is not int or step != self.state().step:
            raise ValueError("Mark the features in images from the current numbered endpoint")
        for camera in cameras:
            self._shown_camera(camera, step, None)

    def _forget_contact_evidence(self, arm):
        self._contact_evidence.pop((arm, "insert"), None)
        self._contact_evidence.pop((arm, "release"), None)

    def _forget_observations(self, arm):
        self._pair_references.pop(arm, None)
        self._observation_history.clear("left" if arm == "right" else "right")

    def _require_tip_recheck(self, arm):
        self._forget_contact_evidence(arm)
        if arm in self._held_points:
            self._held_points[arm].recheck = True
        # The release may span several gripper commands. It outlives the registration.
        if arm in self._release_supports:
            self._release_supports[arm].needs_tip = True

    def _invalidate_tip(self, arm):
        self._require_tip_recheck(arm)
        self._held_points.pop(arm, None)
        self._alignment.pop(arm, None)
        self._forget_observations(arm)
        self._slipped_grasps.add(arm)

    def held_tip(self, arm, views=None, *, step=None, clear=False, required_pairs=None) -> dict:
        """After a confirmed rigid grasp, register one visible leading point using
        {camera: original (row,col)} from two or more views at this numbered step.
        For multiple mating features, list their distinct labels in required_pairs.
        Register the tip of the first pair. Its entrance is the insert target.
        A full opening or transfer release ends the registration. Without views, predict the tip
        after moving/turning. On slip use clear=True, then remeasure the same tip
        in two current views once the grasp is stable.
        """
        arm = _arm(arm)
        try:
            return self._held_tip(arm, views, step, clear, required_pairs)
        finally:
            # A later correct remeasurement cannot revive an interrupted command.
            self._pause_disputed_open(arm)

    def _held_tip(self, arm, views, step, clear, required_pairs):
        import numpy as np

        from . import geometry
        from .hosts import robodojo_kinematics as kin

        prior = self._insert_pairs.get(arm, ())
        labels = prior
        if required_pairs is not None:
            if (not isinstance(required_pairs, list | tuple) or len(required_pairs) < 2
                    or any(not isinstance(k, str) or not k.strip() for k in required_pairs)
                    or len(set(required_pairs)) != len(required_pairs)):
                raise ValueError("List a distinct label for every mating pair, reference tip first")
            labels = tuple(required_pairs)
            if prior and (labels[0] != prior[0] or not set(prior).issubset(labels)):
                raise ValueError("Keep the registered reference tip and all mating pairs for this grasp")
            if views is None or clear:
                raise ValueError("Declare required_pairs when registering the visible reference tip")
        if clear:
            self._invalidate_tip(arm)
            return dict(status="cleared")
        state = self.state()
        wrist = state.arm(arm)
        record = self._held_points.get(arm)
        if record and abs(wrist.gripper - record.opening) > .05:
            self._invalidate_tip(arm)
            return dict(status="unknown", reason="Jaw opening changed; confirm and remeasure the tip")
        if views is not None:
            self._require_tip_recheck(arm)
            if (not isinstance(views, dict) or type(step) is not int
                    or step != state.step or len(views) < 2):
                return dict(status="unknown", reason="Mark the same point in two current views")
            try:
                if labels or arm in self._slipped_grasps:
                    self._check_insert_views(views, step)
                observations = [(self._view(cam, step), _floats(rc, 2, "pixel"))
                                for cam, rc in views.items()]
                fit = geometry.triangulate(observations)
            except ValueError as exc:
                return dict(status="unknown", reason=str(exc))
            if not fit["consistent"]:
                return dict(status="unknown", reason="Weak or inconsistent tip observations")
            rotation = kin.rot_from_quat(wrist.eef_quat)
            local = rotation.T @ (fit["xyz"] - wrist.tcp_pos)
            views_used = [view for view, _ in observations]
            seat = self._release_supports.get(arm)
            if seat:
                error, axial_error, _ = geometry.position_uncertainty(
                    views_used, fit["xyz"], fit["error_px"], axis=seat.axis)
            else:
                error = geometry.position_uncertainty(views_used, fit["xyz"], fit["error_px"])
                axial_error = 0.
            if record:
                corridor = self._insert_corridors.get(arm)
                tolerance = corridor.request.tolerance if corridor is not None else .003
                displacement = float(np.linalg.norm(local - record.local))
                # Refining a pose must not move the reference for the entire grasp.
                drift = float(np.linalg.norm(local - record.anchor))
                if max(displacement, drift) > tolerance:
                    # A large fitted shift can be a small marking error at low parallax.
                    # Require another endpoint and evidence outside BOTH error bounds.
                    ref = self._pair_references.get(arm)
                    fresh = step > record.step and (not ref or ref.same_step(step) is None)
                    changed = displacement > tolerance + record.error_m + error
                    if not fresh or not changed:
                        return dict(status="unknown", step=step, delta_m=max(displacement, drift),
                                    position_error_m=error, reason="Tip shift unconfirmed. "
                                    "Hold the grasp and remeasure from better separated views.")
                    self._alignment.pop(arm, None)
                    self._forget_observations(arm)
                    record = None
            # Append only after a valid fit. Existing landmarks keep their names and anchors.
            if len(labels) > len(prior):
                self._insert_pairs[arm] = prior + tuple(n for n in labels if n not in prior)
            if (record and arm not in self._release_supports
                    and (step == record.step or error >= record.error_m)):
                # Only a better fit at a new endpoint can replace a trusted tip. A
                # sequence of edits to one image must all agree with the same position.
                record.recheck = False
                record.step = step
            else:
                # At release even a small axial change can put a shallow tip outside.
                # Use the fresh fit while keeping the fixed grasp anchor for drift checks.
                anchor = record.anchor if record else local
                record = _HeldTip(local, anchor, wrist.gripper, error, step, axial_error_m=axial_error)
                self._held_points[arm] = record
            check = self._grasp_checks.get(arm)
            if check and check.retry_on_open:
                self._precision_release_arms.add(arm)
        if record is None:
            return dict(status="unknown", reason="Register the visible reference tip with held_tip "
                        "in two current views after confirming the grasp")
        if record.recheck:
            return dict(status="unknown", reason="Remeasure the tip in two clear current views")
        result = record.predict(wrist, state.step)
        if views is not None:
            result["status"] = "measured"
        return result

    @motion_command
    def contact_check(self, arm, purpose, *, step=None, camera=None, edges=None) -> dict:
        """Arm a precision 'release' or 'insert'. Before acting, mark each needed
        contact edge in the delivered opposite wrist image at this numbered step.
        edges maps distinct feature names to original (row, col) pixels. Include
        all registered mating pairs. Submit only if you see the required relation.
        If an edge is hidden, keep the grip and reposition the observer first.
        """
        import numpy as np

        from .contact_evidence import ContactWitness

        arm = _arm(arm)
        if purpose not in ("release", "insert"):
            raise ValueError("purpose must be 'release' or 'insert'")
        if purpose == "release":
            self._precision_release_arms.add(arm)
        self._contact_evidence[arm, purpose] = None
        state = self.state()
        if step is None and camera is None and edges is None:
            if purpose == "release":
                self._pause_open(arm)
            return dict(status="awaiting_evidence", arm=arm, purpose=purpose, step=state.step)

        def refuse(reason, *, argument_error=False):
            if purpose == "release":
                self._pause_open(arm)
            raise ContactEvidenceRequired(arm, purpose, state.step, reason, argument_error=argument_error)

        opposite = "cam_right_wrist" if arm == "left" else "cam_left_wrist"
        if type(step) is not int or step != state.step:
            refuse("Use the current numbered action step")
        if camera != opposite:
            refuse(f"The observing camera for this arm is {opposite}")
        try:
            image = self.image(opposite, step=step)  # Available only after delivery to the model.
        except (ValueError, OSError) as exc:
            refuse(str(exc))
        if not isinstance(edges, dict) or not edges or any(not isinstance(k, str) or not k.strip() for k in edges):
            refuse("Mark each visible contact edge by name and original (row, col)", argument_error=True)
        required = self._insert_pairs.get(arm, ())
        if missing := set(required).difference(edges):
            refuse(f"Missing registered contacts: {', '.join(sorted(missing))}")
        marks = {}
        for label, rc in edges.items():
            point = np.asarray(rc)
            if (point.shape != (2,) or point.dtype.kind not in "iuf" or not np.isfinite(point).all()
                    or np.any(point < 0) or np.any(point >= image.shape[:2])):
                refuse("Use finite (row, col) pixels within the original wrist image", argument_error=True)
            marks[label] = tuple(float(v) for v in point)
        pixels = np.asarray(list(marks.values()))
        if any(np.any(np.max(np.abs(pixels[:i] - rc), axis=1) <= 4.)
               for i, rc in enumerate(pixels) if i):
            refuse("Mark the distinct contacts separately")
        anchors = [state.arm(arm).tcp_pos]
        if arm in self._held_points:
            tip = self.held_tip(arm)
            if "xyz" in tip:
                anchors.append(tip["xyz"])
        view = self._view(opposite, step)
        rows, cols, depths = view.project(np.asarray(anchors))
        height, width = image.shape[:2]
        if not np.any((depths > 0) & (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)):
            refuse("The working gripper and its registered tip are outside the observer image")
        witness = ContactWitness(step, self._grasp_epoch(), view, marks)
        corridor = self._insert_corridors.get(arm)
        seated = self._release_supports.get(arm) if purpose == "release" else None
        supports = required if purpose == "release" else ()
        if purpose == "insert" and corridor is not None:
            issue = witness.check_entries(corridor, required, self._pair_references.get(arm))
        elif seated:
            issue = seated.check(witness, supports, state.arm(arm), self._held_points.get(arm))
        else:
            payload = self.scene()["payloads"].get(arm)
            issue = witness.check_region(state.arm(arm), anchors, payload, required=supports)
        if issue:
            refuse(issue)
        self._contact_evidence[arm, purpose] = witness
        args = dict(arm=arm, purpose=purpose, step=step, camera=camera, edges=marks)
        record = self._ledger.open("contact_check", args, stateful=False)
        record.ok = True
        record.summary = dict(status="ready", arm=arm, purpose=purpose, step=step)
        self._ledger.commit(record)
        return dict(record.summary)

    def _require_contact_check(self, arm, purpose):
        state = self.state()
        step = state.step
        evidence = self._contact_evidence.get((arm, purpose))
        labels = self._insert_pairs.get(arm, ())
        issue = None
        if (not evidence or (evidence.step, evidence.epoch) != (step, self._grasp_epoch())
                or not set(labels).issubset(evidence.marks)):
            issue = "Current opposite-wrist evidence required"
        elif purpose == "insert" and arm in self._insert_corridors:
            issue = evidence.check_entries(self._insert_corridors[arm], labels,
                                           self._pair_references.get(arm))
        elif purpose == "release" and arm in self._release_supports:
            issue = self._release_supports[arm].check(
                evidence, labels, state.arm(arm), self._held_points.get(arm))
        if issue:
            if purpose == "release":
                self._pause_open(arm)
            else:
                self._forget_contact_evidence(arm)
            raise ContactEvidenceRequired(arm, purpose, step, issue)

    def contact_view(self, arm, tip_xyz, surface_xyz, *, also_frame=(), reference="cam_head",
                     direction=None, tolerance=None, axial_tolerance=None,
                     pixel_error_px=2.) -> dict:
        """Plan a free-wrist view of the contact and any additional world landmarks.
        Both cameras must frame all points. Inspect actual visibility after a feasible
        move_both(**result["move_both"]). Projection alone cannot resolve occlusion.
        Give the work direction and lateral tolerance in metres for precision planning.
        Adjacent extra points form additional feature pairs. A final odd point only
        needs to be in frame. The optional axial tolerance is also in metres.
        """
        import numpy as np

        from .contact import observer_pose
        from .measurements import check_precision

        arm = _arm(arm)
        check_precision(tolerance, axial_tolerance, pixel_error_px)
        if direction is not None:
            direction = _floats(direction, 3, "direction")
            if tolerance is None or not 0 < math.hypot(*direction) < math.inf:
                raise ValueError("Pass a nonzero direction together with tolerance")
        if arm in self._loaded_arms() or arm in self.scene()["payloads"]:
            return dict(feasible=False, precision_ok=False,
                        reason="Observer hand is supporting a load")
        if _camera(reference, self.CAMERAS) == f"cam_{arm}_wrist":
            raise ValueError("Use a distinct stationary reference camera")
        landmarks = (tip_xyz, surface_xyz, *also_frame)
        points = np.array([_floats(v, 3, "world point") for v in landmarks])
        return observer_pose(self, arm, points, reference, direction=direction, tolerance=tolerance,
                             axial_tolerance=axial_tolerance, pixel_error_px=pixel_error_px,
                             history=self._observation_history)

    def _reported_success(self) -> bool:
        # RoboDojo's client ends the episode itself the moment the task is solved, and reports
        # that verdict; by then no action is taken any more, so the hosts may stop there too
        return bool(self._backend.solved())

    @classmethod
    def _camera_intrinsics(cls) -> dict[str, dict[str, Any]]:
        from .hosts import robodojo_sight as sight

        return {
            camera: {
                "shape": [*sight.IMAGE_SHAPE, 3],
                "intrinsic_matrix": sight.intrinsic_matrix(
                    sight.HEAD_FOCAL_PX if camera == "cam_head" else sight.WRIST_FOCAL_PX
                ),
            }
            for camera in cls.CAMERAS
        }

    @property
    def intrinsics(self) -> dict[str, dict[str, Any]]:
        """Fixed original RGB shape and intrinsic matrix by camera. Reads no robot state."""
        return self._camera_intrinsics()

    def camera_meta(self, camera: str = "cam_head", *, step: int = -1) -> dict[str, Any]:
        """Return the calibration of one camera at a recorded step as a dict.

        Keys: ``shape`` (image shape), ``intrinsic_matrix`` (3x3) and
        ``extrinsic_matrix`` (4x4 camera-to-world; the camera looks down its
        own -z axis with +y up). The head pose is fixed. Wrist poses depend
        on the arm state. Match step to the image's action endpoint (0 for
        opening, -1 for latest). Intermediate sim frames have no pose lookup.
        """
        view = self._view(camera, step)
        k = [[view.fx, 0.0, view.cx], [0.0, view.fy, view.cy], [0.0, 0.0, 1.0]]
        return {
            "shape": [view.shape[0], view.shape[1], 3],
            "intrinsic_matrix": k,
            "extrinsic_matrix": [[float(v) for v in row] for row in view.pose],
        }

    def _view(self, camera, step):
        from .hosts import robodojo_sight as sight

        camera = _camera(camera, self.CAMERAS)
        if camera == "cam_head":
            return sight.head_view()
        arm = self.state(step).arm("left" if camera == "cam_left_wrist" else "right")
        return sight.wrist_view([*arm.eef_pos, *arm.eef_quat])

    def project(self, xyz, camera="cam_head", *, step=-1) -> np.ndarray:
        """World metres to original (row, col) pixels. Accepts one point or an N×3 batch.
        Returns a NumPy array. Off-screen coordinates are unclipped. Use the matching
        action endpoint for wrist views (0 opening, -1 latest) in all geometry calls.
        """
        from . import geometry

        return geometry.project(self._view(camera, step), xyz)

    def intersect_plane(self, rc, z=None, camera="cam_head", *, step=-1, point=None, normal=None) -> np.ndarray:
        """Original pixel(s) to world xyz on an assumed plane. Supply z in metres or
        point and normal for a tilted plane. Parallel or backward hits raise ValueError.
        """
        from . import geometry

        return geometry.intersect_plane(self._view(camera, step), rc, z, point, normal)

    def triangulate(self, observations) -> dict:
        """Match the same stationary point(s) across [(camera, rc[, step]), ...].
        rc is (row, col) or matching N×2 rows per view. Returns xyz, error_px per
        view, angle_deg (best ray separation) and consistent. Check correspondence
        visually. Consistent means separation ≥5° and every error ≤5 px.
        Below 1° the geometry is too weak and raises ValueError.
        """
        from . import geometry

        def observation(camera, rc, step=-1):
            return self._view(camera, step), rc

        return geometry.triangulate([observation(*item) for item in observations])

    def approach_gap(self, views, direction, *, step: int, pixel_error_px: float = 2.0,
                     previous=None, tolerance=None, axial_tolerance=None, refine=False) -> dict:
        """Measure along a world direction from a visible moving feature to its destination.

        Pass {camera: [tip_rc, surface_rc]} in at least two distinct original RGB views.
        Match the same finger or load edge and destination landmark in every view. Pass the
        numbered endpoint of those images. Positive gap means the surface is ahead.
        error_m estimates axial uncertainty. lateral_delta_xyz points toward the target sideways.
        For a short translation mark [pad, load] in both views before and after. Pass the
        earlier result as previous with the same direction and landmarks. travel gives axial
        pad (tip_m) and load (surface_m) displacements and their difference bounds from pixel error.
        A difference can also reflect rotation. A bound spanning zero is inconclusive for slip.
        A lateral tolerance (m) requests an alignment diagnosis. An axial error budget
        also guides camera selection. Use refine=True only for corresponding visible
        corners on the original images. Unknown means re-observe before advancing.
        """
        result = self._measure_gap(views, direction, step=step, pixel_error_px=pixel_error_px,
                                   previous=previous, tolerance=tolerance,
                                   axial_tolerance=axial_tolerance, refine=refine)
        if "precision_ok" in result and (
                not result["precision_ok"] or result["alignment"] in ("unknown", "uncertain")):
            for observer in self.ARMS:
                if f"cam_{observer}_wrist" in views and observer not in self._loaded_arms():
                    self._record_failed_view(observer, result, direction)
        return result

    def _measure_gap(self, views, direction, *, step, pixel_error_px, tolerance, axial_tolerance,
                     refine, previous=None):
        from . import geometry
        from .measurements import measure_gap

        if type(refine) is not bool:
            raise ValueError("refine must be a bool")
        current = self.state().step
        if type(step) is not int or step != current:
            return dict(status="unknown", step=current, alignment="unknown",
                        reason="Use images from the current numbered endpoint",
                        next_action="Mark both landmarks again at the current step.")
        started = time.perf_counter()
        observations = {name: (self._view(name, step), marks) for name, marks in views.items()}
        result = measure_gap(
            observations, direction, pixel_error_px, tolerance=tolerance,
            axial_tolerance=axial_tolerance,
            image_for=(lambda name: self.image(name, step=step)) if refine else None,
        )
        result["step"] = current
        if previous is not None:
            # Resolve the earlier measurement from this episode, even if the actor edited its copy.
            index = previous.get("measurement_id") if isinstance(previous, dict) else None
            records = self._ledger.records
            prior = records[index] if type(index) is int and 0 <= index < len(records) else None
            baseline = prior.summary if prior and prior.ok and prior.tool == "approach_gap" else None
            result["travel"] = geometry.landmark_travel(baseline, result)
        record = self._ledger.open("approach_gap", {"step": step}, stateful=False)
        record.summary = deepcopy(result)
        record.ok = True
        record.elapsed_s = time.perf_counter() - started
        self._ledger.commit(record)
        result["measurement_id"] = record.index
        return result

    def _record_failed_view(self, observer, measurement, direction):
        points = None
        if "tip_xyz" in measurement and "surface_xyz" in measurement:
            points = [measurement["tip_xyz"], measurement["surface_xyz"]]
        self._observation_history.record(self._latest_state(), observer, points, direction)

    def check_projection(self, xyz, camera="cam_head", *, step=-1, observed=None, overlay=False) -> dict:
        """Return rc and in_frame, plus error_px against optional observed pixel(s).
        With overlay=True, display(result["image"]) shows numbered cyan predictions
        and optional yellow observations on the accessible original at this step.
        """
        from . import geometry

        view = self._view(camera, step)
        image = self.image(camera, step=step) if overlay else None
        return geometry.check_projection(view, xyz, observed, image)

    def inspect_views(self, panels: list[dict]) -> dict:
        """Attach one sheet of 1–6 previously shown views. Each dict takes camera,
        optional step, sim_step, bbox=(x0,y0,x1,y1) (alias: box), and marks in original (row,col) pixels.
        Pass robo.project(xyz, camera, step=step) as marks for a matching endpoint.

        Steps default to the latest. Use the displayed sim frame number for intermediate
        frames. Marks on a moving wrist must match the image time. Boxes are clipped to
        the source. Tiles follow input order; unavailable views are reported and skipped.
        """
        info, sheet = self._inspection_sheet(panels)
        if sheet is not None:
            label = f"inspection_{len(self._show_requests) + 1}.jpg"
            self._show_requests.append((label, None, sheet))
        return info

    def _inspection_sheet(self, panels):
        from .views import inspection_panel, inspection_sheet

        if not isinstance(panels, (list, tuple)) or not 1 <= len(panels) <= 6:
            raise ValueError("inspect_views expects a list of 1–6 panel dictionaries")
        tiles, unavailable = [], []
        for i, panel in enumerate(panels):
            if not isinstance(panel, dict) or "camera" not in panel or (
                panel.keys() - {"camera", "step", "sim_step", "bbox", "box", "marks"}
            ):
                raise ValueError("Each panel takes camera and optional step, sim_step, bbox (or box), marks")
            if "bbox" in panel and "box" in panel:
                raise ValueError("Supply one crop per panel using either bbox or box")
            camera, step, sim_step = panel["camera"], panel.get("step", -1), panel.get("sim_step")
            bbox = panel.get("bbox", panel.get("box"))
            try:
                index, data = self._shown_camera(camera, step, sim_step)
                tiles.append(inspection_panel(data, camera, index, sim_step, bbox, panel.get("marks")))
            except (ValueError, TypeError, IndexError, OSError) as exc:
                unavailable.append({"panel": i + 1, "camera": camera, "reason": str(exc)})
        info = {"shown": len(tiles), **({"unavailable": unavailable} if unavailable else {})}
        return info, inspection_sheet(tiles) if tiles else None

    @motion_command
    def insert(
        self, target, direction, depth: float, *, arm: str = "right",
        tip_offset=None, plane_point=None, camera: str = "cam_head",
        min_score: float = 0.2, speed: float = 0.25, tolerance: float = 0.003,
        preview: bool = False, use_held_tip=False, views=None, paired_views=None, step=None, pixel_error_px=2.,
        contact: dict | None = None, refine: bool = False,
    ) -> dict:
        """Advance an already oriented, aligned tip along an inward world vector.

        All lengths are metres. target is an entrance xyz or a SAM3 description
        of the opening itself. For text, give a point on its plane perpendicular
        to direction to project the mask centre from camera. Otherwise match mask
        centres across views. Inspect detections before trusting their identity.
        For a single tip the checked entry_xyz of a stationary opening may be reused.

        tip_offset is the current world vector from TCP to the leading tip.
        depth is measured inward from the entrance. Both grips and wrist attitude
        are held. With preview=True, require both feasible and predicted_reached
        for the proposed correction or inward stroke. If misaligned,
        first move to align_xyz on a clear path. use_held_tip=True uses a registered
        rigid tip. Actual advance requires contact_check at the current endpoint.
        For measured correction also supply views={camera: [tip_rc,
        entrance_rc]} and their current step. One call may withdraw, centre, or
        advance. Re-mark after each correction. Allow at most two correction motions.
        For successive measured strokes, keep the entrance and axis fixed. After a
        successful advance remeasure progress at the new endpoint. Preview a deeper
        absolute depth, submit fresh insert evidence, then execute the same request.
        For multiple mating features register required_pairs with held_tip and pass
        paired_views={label: {camera: [tip_rc, entrance_rc], ...}, ...} for every
        pair at this step after the final pose adjustment. Use the first pair's
        entrance as target. A missing, unresolved or misaligned pair stops motion.
        tolerance bounds lateral error and tracking error. speed is as in move_to.
        refine accepts only corresponding corner marks, as in approach_gap.
        contact (see scene()) applies only to the insertion stroke. Measured
        withdrawal and centring corrections keep all registered boxes active.
        reached describes estimated tip travel assuming a rigid grasp. Inspect
        the object relative to the entrance before easing the grip. Verify that
        it stays seated under its own support before withdrawing.
        """
        arm = _arm(arm)
        vector = _floats(direction, 3, "direction")
        length = math.hypot(*vector)
        if not 0 < length < math.inf:
            raise ValueError("direction must be a nonzero inward world vector")
        axis = [v / length for v in vector]
        labels = self._insert_pairs.get(arm)
        if type(refine) is not bool or (refine and views is None and paired_views is None):
            raise ValueError("refine must be a bool and requires measured views when enabled")
        if labels:
            if not isinstance(paired_views, dict) or set(paired_views) != set(labels):
                return self._insert_stop(f"Mark every registered pair in paired_views: {', '.join(labels)}", preview)
            if views is not None or tip_offset is not None:
                return self._insert_stop("Use paired_views and the registered reference tip for this grasp", preview)
        elif paired_views is not None:
            return self._insert_stop("Register the reference tip and required_pairs with held_tip first", preview)
        if arm in self._slipped_grasps and tip_offset is not None:
            return self._insert_stop("After slip, remeasure with held_tip and use the registered offset", preview)
        if (use_held_tip or views is not None) and tip_offset is not None:
            raise ValueError("Use a registered tip or supply tip_offset, not both")
        depth, tolerance, min_score = _floats((depth, tolerance, min_score), 3,
                                               "depth, tolerance and min_score")
        if depth <= 0 or tolerance <= 0 or not 0 <= min_score <= 1:
            raise ValueError("positive depth and tolerance required, min_score in [0, 1]")
        registration = self._held_points.get(arm)
        if registration and registration.recheck:
            if views is None and not labels:
                return self._insert_stop("Remeasure the tip with held_tip before advancing", preview)
            # Allow a measured insert to supply the new evidence. Never use a disputed
            # tip for a direct stroke, including one with a manually supplied offset.
            state = self.state()
            if abs(state.arm(arm).gripper - registration.opening) > .05:
                self._invalidate_tip(arm)
                return self._insert_stop("Jaw opening changed. Register the tip again.", preview)
            held = registration.predict(state.arm(arm), state.step)
            tip = held["tip_offset"]
        elif (registration or views is not None or use_held_tip or labels
              or arm in self._slipped_grasps):
            held = self.held_tip(arm)
            if held["status"] != "predicted":
                return self._insert_stop(held["reason"], preview)
            tip = held["tip_offset"]
            # A cached world offset can outlive a wrist turn or a changed grasp.
            # Accept rounding within the fit, but plan and execute with the current tip.
            if tip_offset is not None:
                supplied = _floats(tip_offset, 3, "tip_offset")
                if math.dist(supplied, tip) > min(registration.error_m, tolerance):
                    return self._insert_stop(
                        "tip_offset conflicts with the registered tip. "
                        "Check the grasp, then set use_held_tip=True.",
                        preview)
        else:
            tip = _floats((0., 0., 0.) if tip_offset is None else tip_offset, 3, "tip_offset")
        if type(preview) is not bool:
            raise ValueError("preview must be a bool")
        speed = _speed(speed)
        detections = {}
        if isinstance(target, str):
            camera = _camera(camera, self.CAMERAS)
            try:
                entry = self._entrance(target, camera, min_score, plane_point, axis, detections)
            except ValueError as exc:
                return {**self._insert_stop(str(exc), preview), "detections": detections}
        else:
            if plane_point is not None:
                raise ValueError("plane_point applies only to a SAM text target")
            entry = target
        args = dict(arm=arm, entry_xyz=list(_floats(entry, 3, "entry_xyz")),
                    direction=axis, depth=depth, tip_offset=list(tip),
                    speed=speed, tolerance=tolerance)
        if contact is not None:
            args["contact"] = contact
        self._remember_insertion_path(args)
        if labels:
            return self._paired_insert(args, labels, paired_views, step, pixel_error_px,
                                       held, preview, refine)
        if views is not None:
            try:
                self._check_insert_views(views, step)
            except ValueError as exc:
                return self._insert_stop(str(exc), preview)
            measurement = self._measure_gap(
                views, axis, step=step, pixel_error_px=pixel_error_px,
                tolerance=tolerance, axial_tolerance=depth, refine=refine,
            )
            return self._measured_insert(args, measurement, held, preview, cameras=views)
        if arm in self._alignment:
            return self._insert_stop("Remeasure the tip and entrance in current views before advancing", preview)
        result = self._insert_stroke(args, preview)
        if not preview:
            result["truncated"] = bool(result.get("truncated") or self._latest_state().truncated)
        # Verify.check_result otherwise treats reaching the TCP target as task evidence.
        status = "failed" if result.get("truncated") or result.get("blocked") else "needs_verification"
        return {**result, "primitive": "insert", "preview": preview,
                "status": status, "detections": detections}

    def _remember_insertion_path(self, args, *, measurements=None):
        import numpy as np
        from .contact import InsertionCorridor, InsertionPath
        from .hosts import robodojo_kinematics as kin

        arm = args["arm"]
        state = self._latest_state()
        rotation = kin.rot_from_quat(state.arm(arm).eef_quat)
        path = InsertionPath(
            np.asarray(args["entry_xyz"]), np.asarray(args["direction"]),
            rotation.T @ args["tip_offset"], args["depth"], args["tolerance"],
        )
        corridor = self._insert_corridors.get(arm)
        if measurements is not None:
            # The first accepted fit refines the request. Compare a repeat only
            # with the previous fit at this endpoint, never with nominal inputs.
            entrances = [(tuple(m["surface_xyz"]), m["position_errors_m"][1])
                         for m in measurements]
            if (corridor.step == state.step and corridor.measured is not None
                    and (not corridor.measured.same_geometry(path)
                         or len(corridor.entrances or ()) != len(entrances)
                         or not np.allclose([p for p, _ in corridor.entrances],
                                            [p for p, _ in entrances], atol=1e-6, rtol=0))):
                self._forget_contact_evidence(arm)
            corridor.measured, corridor.step, corridor.entrances = path, state.step, entrances
            return
        if corridor is not None:
            if corridor.request.same_geometry(path):
                return
            self._forget_contact_evidence(arm)
        self._insert_corridors[arm] = InsertionCorridor(path)

    def _check_insertion_path(self, specs):
        advancing = []
        for arm, path in self._insert_corridors.items():
            spec = specs.get(arm, {})
            if "xyz" in spec and path.advances(self._latest_state().arm(arm), spec):
                self._require_contact_check(arm, "insert")
                registration = self._held_points.get(arm)
                if registration and registration.recheck:
                    raise ValueError("Remeasure the tip with held_tip before advancing")
                if arm in self._insert_pairs or arm in self._slipped_grasps or arm in self._alignment:
                    raise ValueError("Use robo.insert to verify the registered tip and mating features before advancing")
                advancing.append(arm)
        return advancing

    def _insert_stroke(self, args, preview, *, measurements=None):
        if preview:
            result = self._preview_paths("preview_insert", args, skill="insert")
            # Earlier hosts included both corridor and depth checks in feasible.
            result.setdefault("predicted_reached", result["feasible"])
            return result
        from .contact_evidence import SeatedContacts

        arm = args["arm"]
        self._require_contact_check(arm, "insert")
        before = self._latest_state().arm(arm)
        corridor = self._insert_corridors[arm]
        path = corridor.measured if measurements is not None else corridor.request
        result = self._stateful("insert", args, dict)
        if (result.get("steps_used") and result.get("reached") and not result.get("blocked")
                and not result.get("truncated") and not result.get("ik_error")
                and not self._latest_state().truncated):
            seat = SeatedContacts.capture(
                self._insert_pairs.get(arm, ()), path, before, self._latest_state().arm(arm),
                measurements, registered=arm in self._held_points)
            if measurements is not None:
                # Only a completed stroke establishes the seat. Its accepted tip is
                # the origin for BOTH subsequent triangulation and release geometry.
                first = measurements[0]
                tip = seat.reference_tip.copy()
                self._held_points[arm] = _HeldTip(
                    tip, tip.copy(), before.gripper, first["position_errors_m"][0], first["step"])
            self._release_supports[arm] = seat
        return result

    def _insert_stop(self, reason, preview):
        if not preview:
            self._ledger.pause_motion("insert", reason)
        return dict(primitive="insert", preview=preview, status="needs_verification",
                    feasible=False, predicted_reached=False, reached=False,
                    steps_used=0, reason=reason)

    def _paired_insert(self, args, labels, views, step, pixel_error_px, held, preview, refine):
        from .contact import pair_alignment

        cameras = set()
        for label in labels:
            marks = views[label]
            if not isinstance(marks, dict) or len(marks) < 2:
                reason = f"Mark {label} and its own entrance in two distinct current views"
                return self._insert_stop(reason, preview)
            cameras.update(marks)
        try:
            self._check_insert_views(cameras, step)
            measurements = [
                self._measure_gap(views[label], args["direction"], step=step,
                                  pixel_error_px=pixel_error_px, tolerance=args["tolerance"],
                                  refine=refine, axial_tolerance=args["depth"] if i == 0 else None)
                for i, label in enumerate(labels)
            ]
        except ValueError as exc:
            return self._insert_stop(str(exc), preview)
        check = pair_alignment(measurements, args["tolerance"])
        for label, pair, measurement in zip(labels, check["pairs"], measurements, strict=True):
            pair["label"] = label
            for key in ("cameras", "pixel_error_px", "refined", "refinement_reason"):
                if key in measurement:
                    pair[key] = measurement[key]
        result = self._measured_insert(args, measurements[0], held, preview, cameras=cameras,
                                       pair_check=check, pairs=measurements)
        result["pair_alignment"] = check
        return result

    def _measured_insert(self, args, m, held, preview, *, cameras, pair_check=None, pairs=None):
        import numpy as np

        from .contact import SLIPPED_TIP, alignment_action, alignment_diagnosis
        from .contact_evidence import ContactReference
        from .contact_identity import independently_visible, validate_identities

        arm, axis = args["arm"], np.asarray(args["direction"])
        measurements = pairs or [m]
        diagnosis = alignment_diagnosis(m, args["tolerance"], depth=args["depth"])

        def stop(reason, issue=None):
            output = self._insert_stop(reason, preview)
            output.update(alignment=issue["alignment"] if issue else "unknown", measurement=m)
            if issue:
                output["next_action"] = issue["next_action"]
                if issue["alignment"] in ("unknown", "uncertain"):
                    observer = "left" if arm == "right" else "right"
                    if f"cam_{observer}_wrist" in cameras and observer not in self._loaded_arms():
                        # A bad correspondence can move the apparent goal. Match the retry
                        # to the registered pair, even if the solver dropped the wrist view.
                        self._observation_history.record(
                            self._latest_state(), observer, [held["xyz"], args["entry_xyz"]], axis)
            return output

        if "position_error_m" not in m:
            return stop(m["reason"], diagnosis)
        paired = pair_check is not None
        old = self._alignment.get(arm)
        entry = np.asarray(args["entry_xyz"] if old is None else old["entry"])
        if old and (np.linalg.norm(entry - args["entry_xyz"]) > args["tolerance"]
                    or not np.allclose(axis, old["axis"]) or old["tolerance"] != args["tolerance"]
                    or (old["phase"] != "advance" and old["depth"] != args["depth"])):
            return stop(f"Target changed. Check the grasp, then use held_tip('{arm}', clear=True) "
                        "and register the tip again")
        gaps = tuple((v["gap_m"], v["error_m"]) for v in (pairs or (m,)) if "gap_m" in v)
        phase, action = alignment_action(m, held["xyz"], entry, axis, args["tolerance"], old,
                                         paired=paired, depth=args["depth"], gaps=gaps)
        registration = self._held_points[arm]
        reference = self._pair_references.get(arm)
        tip_error = m["position_errors_m"][0]
        shift = np.linalg.norm(np.subtract(m["tip_xyz"], held["xyz"]))
        if phase == "stop" and action == SLIPPED_TIP:
            if (not (reference and reference.same_step(m["step"]) is not None)
                    and shift > args["tolerance"] + registration.error_m + tip_error):
                self._invalidate_tip(arm)
                return stop(action)
            self._require_tip_recheck(arm)
        if registration.recheck and (shift + tip_error > args["tolerance"]
                                     or not independently_visible(m)):
            return stop("Tip position needs confirmation",
                        dict(alignment="uncertain", next_action="Hold the grasp. Remeasure "
                             "the tip with held_tip in two clear, separated views."))
        if paired and not pair_check["aligned"]:
            return stop(pair_check["reason"], pair_check)
        if phase == "stop":
            return stop(action, diagnosis if diagnosis["alignment"] != "aligned" else None)
        wrist = self._latest_state().arm(arm)
        labels = self._insert_pairs.get(arm, ())
        prior, repeated = (None, None) if reference is None else reference.sources(
            wrist, entry, axis, args["tolerance"], m["step"], labels)
        issue = validate_identities(measurements, held["xyz"], entry, axis, args["tolerance"],
                                    previous=prior, same_step=repeated)
        if issue:
            self._forget_contact_evidence(arm)
            index = issue.get("pair_index", 0)
            measurements[index].update(precision_ok=False, alignment=issue["alignment"],
                                       alignment_reason=issue["reason"],
                                       next_action=issue["next_action"])
            if paired:
                pair_check["pairs"][index].update(aligned=False, **issue)
                pair_check.update(aligned=False, **issue)
            return stop(issue["reason"], issue)
        registration.recheck = False
        if not independently_visible(m):
            # The independent registration resolved an overlap at the contact plane.
            m.update(precision_ok=True, alignment=diagnosis["alignment"], identity_verified=True)
            m.pop("alignment_reason", None)
            m.pop("next_action", None)
        if reference is None:
            self._pair_references[arm] = ContactReference.capture(wrist, entry, axis, measurements, labels)
        else:
            reference.remember(measurements, wrist=wrist, axis=axis, labels=labels,
                               entry=entry, tolerance=args["tolerance"])
        tcp = np.asarray(wrist.tcp_pos)
        if phase == "advance":
            args.update(entry_xyz=m["surface_xyz"], tip_offset=(m["tip_xyz"] - tcp).tolist())
            self._remember_insertion_path(args, measurements=measurements)
            result = self._insert_stroke(args, preview, measurements=measurements)
        else:
            pose = dict(xyz=(tcp + action).tolist(), path="line", speed=args["speed"],
                        position_tol_mm=min(1000 * args["tolerance"], MOVE_TOL_MM))
            pair = {a: pose if a == arm else {"hold": True} for a in self.ARMS}
            specs = {a: _side_args(a, pair[a]) for a in self.ARMS}
            result = self._preview_paths("preview_both", specs, skill="insert", search_candidates=preview)
            if not preview and preview_passed(result):
                move = self.move_both(**pair)
                result.update(steps_used=move.steps_used, blocked=move.blocked, truncated=move.truncated,
                              correction_reached=move.reached, reason=move.reason)
            result.update(reached=False)
        if not preview:
            # Only a dispatched motion creates a new baseline for measuring progress.
            if result.get("steps_used"):
                count = old["count"] if old else 0
                self._alignment[arm] = dict(
                    entry=entry, axis=axis, depth=args["depth"], phase=phase,
                    count=count + int(phase != "advance"), gap=m["gap_m"],
                    drift=m["lateral_offset_m"], tolerance=args["tolerance"],
                    step=m["step"], gaps=gaps,
                    reached=bool(result.get("reached") and not result.get("blocked")
                                 and not result.get("truncated")),
                )
            # A completed stroke still needs new images before more motion.
            # The ledger preserves an earlier failure or slip on this same call.
            reached = result.get("reached" if phase == "advance" else "correction_reached")
            if reached and not (result.get("blocked") or result.get("truncated") or result.get("ik_error")):
                self._ledger.pause_motion("insert", "Inspect contact in fresh views", self._latest_state().step,
                                          evidence_arm=arm, evidence_kind="insert_observation")
            else:
                self._ledger.pause_motion("insert", result.get("reason") or "Insertion motion did not reach its target")
        # Preserve the compact representation of an alignment preview.
        result.update(steps_used=result.get("steps_used", 0), phase=phase,
                      primitive="insert", preview=preview, measurement=m, alignment=diagnosis["alignment"],
                      status="failed" if result.get("blocked") or result.get("truncated") else "needs_verification")
        return result

    def _entrance(self, target, camera, min_score, plane, axis, detections):
        cameras = [camera]
        if plane is None:
            cameras.extend(c for c in self.CAMERAS if c != camera)
        for name in cameras:
            mask = self.segment(target, name, min_score)
            if mask.found and mask.centroid is not None:
                detections[name] = dict(rc=mask.centroid, score=mask.score)
        if plane is not None:
            if camera not in detections:
                raise ValueError("No entrance detected in the selected camera")
            return self.intersect_plane(detections[camera]["rc"], camera=camera,
                                        point=_floats(plane, 3, "plane_point"), normal=axis)
        if len(detections) < 2:
            raise ValueError("Need two views of the same entrance, a plane_point or measured xyz")
        fit = self.triangulate([(name, d["rc"]) for name, d in detections.items()])
        for d, error in zip(detections.values(), fit["error_px"], strict=True):
            d["error_px"] = round(float(error), 2)
        if not fit["consistent"]:
            raise ValueError("Entrance rays disagree or have too little parallax")
        return fit["xyz"]

    def back_project(self, row: int, col: int, camera: str = "cam_head") -> SeenPoint:
        """Return the world point seen at one pixel of the current image of ``camera``.

        There is no depth image, so a pixel alone is only a ray.  The object
        under the pixel is segmented from that pixel (SAM3) and measured as
        ``locate`` measures one, and the answer is where the pixel's ray
        meets it.  A pixel on the table top itself gives the point of the
        table it shows, exactly.

        Args:
            row / col: pixel, row 0 at the top, col 0 at the left (images are
                480 rows x 640 cols).
            camera: the camera the pixel was read from (default ``"cam_head"``).
        Returns:
            SeenPoint; check ``surface``.  ``"object"``: ``xyz`` is on the
            object under the pixel, as well as ``locate`` would measure that
            object from this camera and the others that see it.
            ``"table"``: ``xyz`` is on the table top; a pixel that shows
            something too flat or too far to measure also answers so.  A thin
            part in mid-air is not measured
            reliably: reason from the image and from ``locate`` of the whole
            object instead.
        Raises:
            ToolError: pixel out of range, or it looks past the table.
        """
        camera = _camera(camera, self.CAMERAS)
        kwargs: dict[str, Any] = {"row": int(row), "col": int(col), "camera": camera}
        p = self._readonly("back_project", kwargs)
        pixel = p.get("pixel") or (int(row), int(col))
        return SeenPoint(
            pixel=(int(pixel[0]), int(pixel[1])),
            xyz=_tuple3(p.get("world_xyz")),
            depth_m=float(p.get("depth_m", math.nan)),
            camera=str(p.get("camera", camera)),
            surface=str(p.get("surface") or "table"),
        )

    def locate(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> ObjectSight:
        """Find an object by a text prompt and measure it in 3D from the colour cameras.

        SAM3 segments the current image of ``camera`` (as ``segment``); the
        same object is then looked for in the other two cameras, and its
        height and footprint are those that fit every camera that shows it.
        One camera cannot measure a height: a low deep thing and a tall
        shallow one look alike from it.  ``views`` says how many cameras
        agreed.  Nothing moves.

        Args:
            text_prompt: one object by its visible properties, e.g. ``"the
                small red cube on the left"``.
            camera: ``"cam_head"`` (default; the whole table),
                ``"cam_left_wrist"`` or ``"cam_right_wrist"`` (close up, from
                the gripper).
            min_score: masks scoring below this are reported as not found.
        Returns:
            ObjectSight.  For a top grasp: ``move_to([x, y, top_z + 0.09],
            pitch=90)`` above it, ``locate`` it again from there (the wrist
            camera then looks down on it and the reading is good to a few
            mm), turn to ``yaw=grasp_yaw`` and go down to the height to hold
            it at.  With ``views >= 2`` and no ``note`` a solid upright
            object is measured to within a few mm; a ``note`` that
            the cameras agree only roughly leaves the height uncertain.  With
            ``views == 1`` the height is a guess, the tallest upright shape
            that fits the one image: close for a solid, straight-sided
            object, wrong for a hollow one or anything wider above than below, and for a tall
            thing that tapers; ``center_xyz`` is then off, along the line
            away from the robot, by about half of what the height is wrong
            by.  An object once measured with ``views >= 2`` keeps that height
            in later calls with the same prompt.  No position comes back
            (``center_xyz`` None, ``note`` says why) for a mask on the robot's
            own arm or on something that is not on the table.  The mask is
            the best match for the text, not proof of identity: check it
            against the image.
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
        note = p.get("geometry_error") or p.get("height_guess")
        return ObjectSight(
            found=bool(p.get("found")),
            center_xyz=_tuple3(center) if center is not None else None,
            top_z=num("top_z"),
            height_m=num("height_m"),
            length_m=num("length_m"),
            width_m=num("width_m"),
            long_axis_deg=num("long_axis_deg"),
            grasp_yaw=num("grasp_yaw"),
            score=num("score"),
            centroid=(int(centroid[0]), int(centroid[1])) if len(centroid) == 2 else None,
            area_px=int(p.get("area_px") or 0),
            camera=str(p.get("camera", camera)),
            note=str(note) if note else None,
            views=int(p.get("views") or 1),
            bbox=tuple(p["bbox"]) if p.get("bbox") is not None else None,
        )


ADAPTER = RobotAdapter(
    name="robodojo_xpl_rgb",
    robot_cls=RobodojoOfficialColourRobot,
    host="GCWM.hosts.xpolicylab_robodojo",
    knowledge="robodojo_xpl_rgb",
    blurb="the ARX-X5 arms and grippers",
    show_examples=(
        "`robo.show('cam_head')`, `robo.show('cam_left_wrist')` or `robo.show('cam_right_wrist')`"
    ),
    services="a SAM3 segmentation service",
)


__all__ = ["ADAPTER", "ObjectSight", "RobodojoOfficialColourRobot", "SeenPoint"]
