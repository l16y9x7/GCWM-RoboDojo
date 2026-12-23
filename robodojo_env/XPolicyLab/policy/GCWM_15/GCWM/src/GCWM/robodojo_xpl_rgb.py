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
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from . import insert_options
from ._backend import ContactEvidenceRequired, GraspEvidenceRequired, ToolError
from ._robot import motion_command
from .grasp_geometry import assess_grasp, normalize_grasp
from .gripper import OVERTRAVEL_MM, STROKE_MM, at_closed_stop, held_width_mm, joint_gap_mm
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
from .scene_catalog import SceneInputError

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
    feature: str | None = None

    def predict(self, wrist, step):
        from .hosts import robodojo_kinematics as kin

        offset = kin.rot_from_quat(wrist.eef_quat) @ self.local
        return dict(status="predicted", step=step, xyz=(wrist.tcp_pos + offset).tolist(),
                    tip_offset=offset.tolist())


@dataclass
class _PrecisionGrasp:
    evidence_epoch: tuple | None = None
    review_requested: bool = False
    at_approach: bool = False
    opening_target: float | None = None
    retry_on_open: bool = False
    releasing: bool = False
    geometry_required: bool = False
    grasp: dict | None = None
    disputed_at: ArmState | None = None
    local_only: bool = False  # An otherwise unguarded hand may abandon this site.


@dataclass(frozen=True)
class _EmptyReturn:
    """Retrace an unclosed entry, or continue axially out from a cleared release."""
    pre: ArmState | None  # A cleared release has no pregrasp waypoint.
    entry: ArmState
    previous: tuple | None = None

    def at_endpoint(self, wrist):
        from .hosts import robodojo_kinematics as kin

        xyz, rot = self.previous or (self.entry.tcp_pos, kin.rot_from_quat(self.entry.eef_quat))
        return (math.dist(xyz, wrist.tcp_pos) <= kin.IK_POS_TOL_M
                and kin.rotation_error(kin.rot_from_quat(wrist.eef_quat), rot) <= kin.IK_ROT_TOL_DEG)

    def current(self, wrist):
        return self.at_endpoint(wrist) and abs(wrist.gripper - self.entry.gripper) <= .03

    def advance(self, spec, wrist=None):
        import numpy as np
        from .hosts import robodojo_kinematics as kin

        if self.pre is None and spec.get("gripper") == -1 and "xyz" not in spec:
            # A stationary widening can interrupt a retreat. Never extrapolate
            # this to a squeeze, a moving opening or an unfinished stroke.
            gap = spec.get("opening", 1.)
            if not self.entry.gripper < gap < 1.:
                return None
            if wrist is not None:
                if (wrist.gripper <= self.entry.gripper or abs(wrist.gripper - gap) > .03
                        or not self.at_endpoint(wrist)):
                    return None
                gap = wrist.gripper
            return replace(self, entry=replace(self.entry, gripper=gap))
        if (spec.get("path") != "line" or spec.get("gripper") != 0
                or "grasp" in spec or "xyz" not in spec):
            return None
        rotation = kin.rot_from_quat(self.entry.eef_quat)
        start, current = self.previous or (self.entry.tcp_pos, rotation)
        if self.pre is None:
            axis, length = -rotation[:, 0], math.inf
        else:
            axis = np.subtract(self.pre.tcp_pos, self.entry.tcp_pos)
            length = np.linalg.norm(axis)
            if length <= kin.IK_POS_TOL_M:
                return None
            axis /= length

        def on_return(xyz, rot):
            delta = np.subtract(xyz, self.entry.tcp_pos)
            # Do not extend a reversed entry past its start or let consecutive
            # segments drift sideways from the measured axis.
            return (np.subtract(xyz, start) @ axis > 0
                    and delta @ axis <= length + 2 * kin.IK_POS_TOL_M
                    and np.linalg.norm(delta - (delta @ axis) * axis) <= kin.IK_POS_TOL_M
                    and kin.rotation_error(rotation, rot) <= kin.IK_ROT_TOL_DEG)

        xyz = spec["xyz"]
        rot, _ = kin.requested_orientation(current, spec.get("pitch"), spec.get("yaw"), spec.get("roll"))
        if not on_return(xyz, rot):
            return None
        if wrist is not None:
            xyz, rot = wrist.tcp_pos, kin.rot_from_quat(wrist.eef_quat)
            if not on_return(xyz, rot) or abs(wrist.gripper - self.entry.gripper) > .03:
                return None
        return replace(self, previous=(tuple(xyz), rot))


@dataclass
class _Withdrawal:
    """Only measured separation can end a verified release or closed-pad push."""
    origin: ArmState
    near_face: float | None = None  # Set by unregistering the box, or zero for empty pads.
    push_axis: np.ndarray | None = None
    # Previous endpoint for direction and omitted angles only. Never shift the origin.
    previous: tuple[tuple[float, ...], np.ndarray] | None = None
    needs_support: bool = False  # A stationary refusal invalidates authority, not the measured origin.

    @staticmethod
    def at_stop(wrist):
        # Only meaningful with measured joints. Never infer an empty grasp from
        # a CLOSE command, an inconclusive width estimate or a missing readout.
        return at_closed_stop(wrist.gripper)

    def _backoff(self, xyz, start=None):
        from .hosts import robodojo_kinematics as kin

        axes = kin.rot_from_quat(self.origin.eef_quat)
        dx, dy, dz = axes.T @ xyz - axes.T @ (self.origin.tcp_pos if start is None else start)
        return -dx if -dx > math.hypot(dy, dz) else 0.

    def advance(self, spec, wrist=None):
        """Project one contiguous exit leg, checking its actual endpoint when provided."""
        from .hosts import robodojo_kinematics as kin

        if (self.needs_support or self.near_face is None or spec.get("path") != "line" or spec.get("gripper") != 0
                or "grasp" in spec or "xyz" not in spec):
            return None
        origin = kin.rot_from_quat(self.origin.eef_quat)
        start, current = self.previous or (self.origin.tcp_pos, origin)

        def retreating(xyz, rotation):
            return (self._backoff(xyz, start) > 0
                    and kin.rotation_error(origin, rotation) <= kin.IK_ROT_TOL_DEG
                    and (self.push_axis is None or self.push_axis @ xyz < self.push_axis @ start))

        xyz = spec["xyz"]
        rotation, _ = kin.requested_orientation(current, spec.get("pitch"), spec.get("yaw"), spec.get("roll"))
        if not retreating(xyz, rotation):
            return None
        if wrist is not None:
            requested = rotation
            xyz, rotation = wrist.tcp_pos, kin.rot_from_quat(wrist.eef_quat)
            if (not retreating(xyz, rotation) or abs(wrist.gripper - self.origin.gripper) > .03
                    or kin.rotation_error(requested, rotation) > spec.get("angle_tol_deg", math.inf)
                    or (self.push_axis is not None and not self.at_stop(wrist))):
                return None
        return replace(self, previous=(tuple(xyz), rotation))

    def clearance(self):
        from .hosts import robodojo_kinematics as kin

        return kin.TIP_OFFSET - kin.TCP_OFFSET + kin.IK_POS_TOL_M - min(0., self.near_face)

    def shorter_exits(self, spec, wrist, corridor):
        """Prefer a short axial exit, then small offsets in the original wrist frame."""
        from .hosts import robodojo_kinematics as kin

        if spec.get("path") not in ("line", "auto") or self.near_face is None:
            return []
        # An auto request can be offered a separate straight path. It never
        # becomes a verified withdrawal just because the endpoint looks suitable.
        line = {**spec, "path": "line"}
        if self.advance(line) is None:
            return []
        distance = self.clearance() - self._backoff(wrist.tcp_pos) + 3 * kin.IK_POS_TOL_M
        if distance <= 0 or self._backoff(spec["xyz"], wrist.tcp_pos) <= distance:
            return []
        axes = kin.rot_from_quat(self.origin.eef_quat)
        centre = wrist.tcp_pos - distance * axes[:, 0]
        side = min(distance / 4, 3 * kin.IK_POS_TOL_M)
        # Tighten loose endpoint limits for the suggested path only.
        line["position_tol_mm"] = min(line.get("position_tol_mm", math.inf), kin.IK_POS_TOL_M * 1000)
        line["angle_tol_deg"] = min(line.get("angle_tol_deg", math.inf), kin.IK_ROT_TOL_DEG)
        options = []
        for offset in (0, axes[:, 2], -axes[:, 2], axes[:, 1], -axes[:, 1]):
            candidate = dict(line, xyz=(centre + side * offset).tolist())
            projected = self.advance(candidate)
            if projected and projected.cleared() and not (corridor and corridor.advances(wrist, candidate)):
                options.append(candidate)
        return options

    def cleared(self):
        from .hosts import robodojo_kinematics as kin

        if self.previous is None:
            return False
        xyz, _ = self.previous
        return (self._backoff(xyz) > self.clearance()
                and (self.push_axis is None or
                     self.push_axis @ self.origin.tcp_pos - self.push_axis @ xyz > kin.IK_POS_TOL_M))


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
    seen from above).  The table surface is at z = 0.765.
    The arms stand on it at x = -0.30 and +0.30,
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
    SUMMARY_KEYS: ClassVar[tuple[str, ...]] = (*RobodojoRobot.SUMMARY_KEYS, "views", "surface",
                                             "geometry_error", "height_guess",
                                             "length_m", "height_m", "slide_proxy", "prior_bounds_changed")

    @property
    def _lite_mode(self):
        return self._ledger.memory.lite_mode

    @_lite_mode.setter
    def _lite_mode(self, enabled):
        # One switch for public calls, previews, the ledger and the native host.
        self._ledger.memory.lite_mode = enabled

    def __init__(self, backend, *, ledger=None):
        from .measurements import ProjectionHistory
        from .observation_history import ObservationHistory
        from .vision_candidates import VisionCandidates
        from .visual_batch import VisualMarks

        super().__init__(backend, ledger=ledger)
        if hasattr(type(backend), "bind_scene_memory"):
            backend.bind_scene_memory(self._ledger.memory)
        self._held_points = {}
        self._wrist_views = {}
        self._alignment = {}
        self._insert_pairs = {}
        self._insert_corridors = {}
        self._insert_options = {}
        self._fit_notices = {}
        self._changed_insert = {}
        self._seat_probes = {}
        self._seat_disputes = {}
        self._pair_references = {}
        self._observation_history = ObservationHistory()
        self._projections = ProjectionHistory()
        self._features = VisionCandidates()
        self._visual_marks = VisualMarks()
        self._slipped_grasps = set()
        self._exchange_notices = set()
        self._supporting = set()
        self._grasp_checks = {}
        self._refresh_after_motion = False
        # Membership tracks placement even before a Pick is armed. Only an
        # achieved move associates a nominal target with its observed endpoint.
        self._positioned = {}
        self._preapproaches = []  # Exact first segments of checked, two-stage entries.
        self._last_grasp_trial = None  # Avoid rechecking the same optional search on unchanged evidence.
        self._contact_evidence = {}
        self._release_views = {}
        self._disputed_holds = set()  # Grasp alarms and unexpected aperture changes.
        self._precision_release_arms = set()
        self._fit_grasps = set()  # A partial opening can erase the registered tip.
        self._release_supports = {}  # Fixed entrances survive tip changes and staged opening.
        self._pending_open = {}
        self._withdrawals = {}
        self._empty_returns = {}
        self._reviewed_losses = {}

    def objects(self, names=(), *, aliases=None) -> dict:
        """Declare visible objects or query the current name-to-ID map.

        Additional calls extend the same inventory. Use aliases={label: existing_object}
        for another description, and 'object/part' for a distinct collision box.
        """
        return self._ledger.memory.declare(names, aliases=aliases)

    def observe(self, name: str, *, evidence: str, orientation=None, relation=None,
                visibility=None, changed=False, uncertain=False, step=None) -> dict:
        """Report a visible change to a registered object in the latest delivered view.

        Give the camera name as evidence. A relation is (predicate, endpoint).
        Use another object, '@left' or '@right' as the endpoint.
        Use stable tags for orientations and predicates. Give visibility as
        visible/partial/hidden. Set changed=True for an observed shift or turn,
        uncertain=True for tentative observations. Omit unchanged fields.
        This records a visual report only. It cannot certify contact or completion.
        """
        if evidence not in self.CAMERAS:
            raise SceneInputError(f"observe evidence must be one delivered camera name from {self.CAMERAS}.")
        camera = _camera(evidence, self.CAMERAS)
        capture = getattr(self._backend, "_capture", None)
        memory = self._ledger.memory
        if step is not None and (type(step) is not int or step != memory.step):
            raise ValueError("Use the current observation step.")
        if (capture is None or capture.index(-1) != memory.step
                or camera not in capture.delivered_endpoint_cameras(memory.step)):
            raise ValueError("Use a camera delivered at the current endpoint. Wait for the view before reporting.")
        report = memory.observe(name, evidence=camera, orientation=orientation, relation=relation,
                                visibility=visibility, changed=changed, uncertain=uncertain)
        if (self._lite_mode and relation and relation[0] == "separate_from"
                and relation[1] in ("@left", "@right")):
            arm = relation[1][1:]
            prior = memory._facts.get("operation/" + arm, {})
            if (changed and visibility == "visible" and not uncertain
                    and self._confirm_empty_stop(arm, report["object_id"])):
                report.update(confirmed_empty=arm, snapshot_id=memory.version,
                              next="Protect the dropped object. Clear its payload if still registered. "
                                   "Check clearance before opening in place.")
            elif (prior.get("status") == "lost" and prior.get("entity") == report["object_id"]
                  and self._released_hand(arm)):
                # Do not turn a repeated observation into a new support request.
                report.update(recovery="cleared", next="The previous grasp ended. Check clearance before opening.")
            else:
                report.update(recovery="uncertain", next="Check the object, grip and support before opening.")
        return report

    def memory(self, name: str, *, proxies=(), center_xyz=None, error_mm=None, cameras=(),
               step=None, snapshot_id=None) -> dict:
        """Read one named object's current facts or a previous snapshot in this episode.

        With proxies=[box_name, ...], associate existing protection boxes with the
        same object for failure attribution. With center_xyz in world metres, give
        the current step, source cameras and optional error_mm to register a
        candidate fit. A bounded multi-view fit may flag a conflicting path.
        It never grants contact or replaces the registered box.
        Earlier grip attempts, when present, describe past feedback, not current support.
        """
        memory = self._ledger.memory
        if snapshot_id is not None:
            if proxies or center_xyz is not None or error_mm is not None or cameras or step is not None:
                raise ValueError("Historical snapshots are read only.")
            return memory.read(name, snapshot_id)
        if center_xyz is not None:
            center_xyz = list(center_xyz)
            if self._latest_state().step != step:
                raise ValueError("Use the current endpoint for a new measurement.")
        before = memory.projection_key()
        result = memory.register(name, proxies, center_xyz, error_mm, cameras, step)
        if memory.projection_key() != before:
            self._ledger.projection_changed()
            self._preapproaches.clear()
        return result

    def preview_pick(self, name: str, arm: str, *, grasp_part: str, approaching_direction: str,
                     closing_axis: str = "across", center_xyz=None, width_mm=None,
                     axis_deg=None, error_mm=None) -> dict:
        """Plan an open-jaw approach to a specific part. No motion or inferred grip.

        Give that part's center_xyz in world metres, span width_mm along closure,
        per-side error_mm and long axis_deg from +X in XY for 'across'. 'body'
        can reuse a current whole-object measurement. For a local part, either
        supply its geometry or select opposing stereo edges with measure(...,
        record=(name, grasp_part)) at this step. Check the observed edge height.
        Approach from above, left (-X), right (+X), front (-Y), back or bottom.
        Choose 'across' the part or a world closing axis 'x', 'y', 'z'.

        Each candidates[i] is [pre, entry] for move_both(**segment), or the
        approach of preview_transport. Check actual arrival before closing and
        test lift. For a manual entry, pick=result['intent'] records the choice.
        """
        from .pick_planning import preview_pick

        return preview_pick(self, name, _arm(arm), grasp_part, approaching_direction,
                            closing_axis, center_xyz, width_mm, axis_deg, error_mm)

    def preview_grasps(self, name: str, arm: str, *, profile, approach, carry, retreat=None,
                       next_approach=None) -> dict:
        """Search measured sections valid across finger height. Never infer from a guard.
        profile=dict(center_xyz=world_point_at_grasp_height, error_mm=per_side,
        radius_mm=r) for circles. For rectangles replace radius_mm with
        size_mm=[depth,width] along pointing/closing axes.

        Two approach poses, fixed explicit pitch, yaw, roll. Start fingertips clear.
        Search sizes OPEN, enters straight with KEEP and offsets carry/retreat.
        Supply intended contacts. Omit retreat to check only through carry.
        candidates holds up to 3 preview_transport kwargs. Verify predicted span
        by actual closure and a short lift before carrying.
        """
        from .grasp_search import search_grasps

        if self._ledger.preview_search:
            self._ledger.preview_search.explicit_grasp_search = True
        return search_grasps(self, name, _arm(arm), profile, approach, carry, retreat, next_approach)

    def solve_moves(self, candidates: list, *, execute: bool | Literal["route"] = False,
                    milestones=None) -> dict:
        """Try interchangeable alternatives in preference order at the current pose.

        Each candidate is a move_both dict (left, right, optional contact), one
        preview_routes route, or complete preview_transport keyword arguments.
        Example: solve_moves([dict(left=hold, right=p) for p in targets], execute=True).
        The first feasible, predicted_reached candidate sets selected_index
        (zero-based) and preview. Without execution next_move is its first segment.
        execute=True sends only that segment to move_both with milestones.
        execute='route' runs the selected route up to the first unsuccessful move.
        Example: solve_moves([[lift, across], [detour, across]], execute='route').
        End each route where you want to observe. For transport candidates this
        executes only the explicit approach segments. The simulated grasp, carry,
        release and retreat remain predictions. A rigid fit is one move.
        motion is the last DualMove attempted. Route execution also returns
        motions, completed_segments, steps_used and stop. No automatic retries.
        Check actual task progress. Geometry alone cannot verify support.
        No selection leaves motion and next_move None. Inspect failure, skipped
        and optional ik_advice (unverified) or untested_from (search budget).

        For a rigid load before contact use a list of fit alternatives instead:
        [dict(arm='left', step=s, fit=[(held_xyz, goal_xyz), ...])].
        Use corresponding measured world points in metres at the current step.
        One point translates, two align a line with minimal twist, three
        noncollinear points fix orientation. Use goals clear of the entrance.
        Optional tolerance=.003 bounds predicted point error, error_m is the
        combined measurement uncertainty. path='line', speed=.25, contact=None.
        For a free-twist two-point approach only, optionally pass edge_lift
        (world m vector away from the entrance, perpendicular to the edge).
        After nominal alignment, allow either end raised up to this length.
        Check fit.edge_setup for the actual goals and lift before executing.
        Keep the payload registered. No automatic grip change or insertion.
        Check actual points after moving. A predicted fit cannot verify seating.
        """
        if (isinstance(candidates, (list, tuple)) and candidates
                and isinstance(candidates[0], dict) and "fit" in candidates[0]):
            from .rigid_fit import solve_fit

            result = solve_fit(self, candidates, execute=execute, milestones=milestones)
            if search := self._ledger.preview_search:
                fit = result.get("fit") or {}
                search.fit_note = " ".join(fit[k] for k in ("note", "warning") if k in fit) or (
                    result.get("failure") or {}).get("reason")
            return result

        from .candidate_search import solve_moves

        return solve_moves(self, candidates, execute=execute, milestones=milestones)

    def run_moves(self, segments: list, *, milestones=None, stop_if=None) -> dict:
        """Execute an explicit sequence of move_both dicts, including grip-only sides.

        Example with a planned right entry, closure in place and short test lift:
        H = dict(hold=True)
        seq = [dict(left=H, right=p) for p in (entry, dict(gripper=robo.CLOSE), lift)]
        r = robo.run_moves(seq, stop_if=lambda i, m: i == 1 and m.right.holding is not True)
        Inspect fresh views after lifting. A completed command does not prove object motion.

        Pass any intended contact per segment. milestones applies to each pair.
        No search or retries. Ends on missed, blocked or truncated motion, or if
        stop_if(zero_based_index, DualMove) is true before the next segment.
        Returns motions in order, motion (last), steps_used (sum), completed_segments
        and stop (None on normal completion). Normal motion exceptions still apply.
        """
        from .move_sequence import sequence

        return sequence(self, segments, milestones=milestones, stop_if=stop_if)

    def solve_transport(self, name: str, arm: str, *, approach, carry, retreat, held_span_mm=None,
                        gap_mm=None, receiver_grasp_zone=None, allow_transfer=True, allow_stage=True) -> dict:
        """Compare full routes to ONE final placement. Read-only, before pickup.

        robo.solve_transport(**final_plan, receiver_grasp_zone=zone) takes a single-arm
        preview_transport plan with lift, final placement and retreat, even if unreachable.
        direct: original hand delivers. transfer: receiver takes the load in air.
        stage: set down on the table, withdraw and regrasp with the other hand.
        Disable modes the task disallows. Give the intended final pose, not a waypoint.
        Optional zone=dict(contacts=[p,q], error_mm=e) marks opposing faces at a second
        grasp site on the object BEFORE pickup, world xyz in metres. For a measured
        uniform horizontal strip use dict(axis=[start,end], width_mm=w, error_mm=e).
        A measured grasp.surface_mm can supply an alternate site. A box cannot.
        Save the result r. Print r['plans'][mode] for full preview_transport kwargs.
        feasible=None means untested. next_move is the first motion only. Use robo.transfer
        for direct handover, verify support and update payload. Never assume grip from IK.
        """
        from .transport_solver import compare

        span = held_width_mm(held_span_mm=held_span_mm, gap_mm=gap_mm)
        plan = dict(name=name, arm=_arm(arm), held_span_mm=span,
                    approach=approach, carry=carry, retreat=retreat)
        search = self._ledger.preview_search
        if search:
            previous = search.explicit_grasp_search
            search.transport_solution = None
            search.explicit_grasp_search = True
        try:
            result = compare(self, plan, receiver_grasp_zone=receiver_grasp_zone,
                             allow_transfer=allow_transfer, allow_stage=allow_stage)
        finally:
            if search:
                search.explicit_grasp_search = previous
        if search and self._lite_mode:
            from .transport_solver import summary

            search.transport_solution = dict(giver=plan["arm"], **summary(name, result))
            search.clear_handoff_hint(name, plan["arm"])
        return result

    def preview_transport(self, name: str, arm: str, *, held_span_mm=None, approach, carry,
                          retreat=None, next_approach=None, gap_mm=None, relative_to=None, overlay=None) -> dict:
        """Preview one protected box with preview_routes segments and explicit contacts.
        held_span_mm is expected closed width (legacy gap_mm). Set wider entry_gap_mm
        on OPEN and supply grasp on the next KEEP entry. Only the exact first
        waypoint shares a passing fit check. Carry with KEEP. Omit retreat or pass
        None for scope='through_carry' (release_checked and retreat_checked false).
        Otherwise assume full opening before retreat.

        next_approach can check either hand after placement, or take the receiver's
        dict(held_span_mm=w, approach=a, carry=c, retreat=r, mode='stage').
        'stage' sets down and withdraws giver first. In mode='transfer' end carry
        in air, approach giver payload, close receiver before giver release, then
        withdraw giver from receiver payload. Geometry only. Verify real grip,
        receiver support before release, contacts and withdrawal.

        Lite, single delivery with retreat: relative_to is a protected destination
        name. Pass world poses as usual. Remember the planned object's position
        and rotation relative to that box. A changed reference updates intent
        in memory, never your commands. Replan using the new target.
        On early failure, goal_preview can check end poses independently.
        IK estimates do not check paths or predict actual contact. overlay=True
        requests a head-view projection, False suppresses it. By default only
        show a first placement miss. Predictions cannot verify success.
        """
        from .transport_search import receiver_plan, suggest_exchange

        span = held_width_mm(held_span_mm=held_span_mm, gap_mm=gap_mm)
        kwargs = dict(object_name=name, arm=_arm(arm), gap_mm=span,
                      approach=self._parse_route(approach)[0], carry=self._parse_route(carry)[0],
                      retreat=None if retreat is None else self._parse_route(retreat)[0],
                      next_approach=receiver_plan(self, name, arm, next_approach))
        if retreat and isinstance(next_approach, dict) and next_approach.get("mode") == "transfer":
            raw = retreat["segments"] if isinstance(retreat, dict) else retreat
            if "path" not in raw[0][arm]:
                kwargs["retreat"][0][arm]["path"] = "line"  # Match transfer(..., 'withdraw').
        search = self._ledger.preview_search
        if search:
            search.transport_solution = None
            search.before(1, layout=True)
        since = len(self._ledger)
        start = time.monotonic()
        try:
            result = self._checked_preview("preview_transport", kwargs)
            ledger = self._ledger
            plan = ledger._plan_scope(ledger.preview_plan())
            oid = ledger.memory.lookup(name, part=True)
            scope = ledger._current_preview_scope(plan, pickup=oid)
            if search:
                ledger.note_preview_checks("preview_transport", since, [result])
                search.count_collisions([result], layout=True)
                search.note_scope(scope, [result])
                if self._lite_mode and scope[0] == plan[0] and not search.explicit_grasp_search:
                    stage = result.get("failed_stage")
                    fit = result.get("entry_fit") or result.get("grasp_constraints") or {}
                    fit_advice = kwargs["arm"] in result.get("grasp_warnings", {}) and fit.get("arm") == kwargs["arm"]
                    carry_failed = (stage in ("carry", "release", "retreat")
                                    and (kwargs["retreat"] or ledger.memory.transport_target(name, kwargs["arm"]))
                                    and not kwargs["next_approach"]
                                    and kwargs["approach"][-1][kwargs["arm"]].get("grasp"))
                    if not isinstance(kwargs["next_approach"], dict) and (
                          (stage in ("approach", "close")
                           and (result.get("grasp_constraints") or {}).get("arm") == kwargs["arm"])
                          or fit_advice or carry_failed):
                        key = ledger.memory.grasp_offer_key(name, kwargs["arm"])
                        if search.grasp_context != key:
                            search.grasp_attempts.clear()
                            search.transport_failure = None
                            search.grasp_context = key
                        search.grasp_attempts.append(deepcopy(kwargs))
                        if carry_failed:
                            search.transport_failure = (search.grasp_attempts[-1], deepcopy(result))
            ledger.memory.transport_result(kwargs, result, alternative=scope[0] != plan[0],
                                           relative_to=relative_to)
            if self._lite_mode and not (search and search.explicit_grasp_search):
                if search:
                    search.note_pace(result, f"preview {search.checked}")
                suggest_exchange(self, kwargs, result, search)
        finally:
            if search:
                search.seconds += time.monotonic() - start
        # A prior grasp search suppresses automatic hints for the rest of this
        # cell, not an actor's subsequent explicit placement request.
        if self._lite_mode and (relative_to is not None or overlay is True
                                or not (search and search.explicit_grasp_search)):
            from .grasp_angles import advise_transport
            from .placement_preview import annotate_transport
            from .route_options import advise_transport_height

            if not (search and search.explicit_grasp_search):
                result = advise_transport_height(self, kwargs, result)
                result = advise_transport(self, kwargs, result)
            return annotate_transport(self, kwargs, result, relative_to, overlay)
        return result

    def payload_world(self, arm: str, center, size, margin: float = 0., *, yaw_deg=0., parts=None) -> dict:
        """Attach a current world box to the measured wrist, without moving.

        As in protect, give world center, local lengths, yaw_deg and optional local parts.
        The box turns with the grasp. This does not remove static guards or
        confirm pickup. Re-measure after slip or a change of grasp.
        """
        from .hosts import robodojo_kinematics as kin
        from .hosts.layout_geometry import world_payload

        arm = _arm(arm)
        center = _floats(center, 3, "center")
        size = _floats(size, 3, "size")
        wrist = self.state().arm(arm)
        source = dict(yaw_deg=float(yaw_deg))
        if parts is not None:
            source["parts"] = parts
        box = world_payload(center, size, margin, wrist.tcp_pos, kin.rot_from_quat(wrist.eef_quat),
                            source=source)
        return self._readonly("scene", dict(op="payload", arm=arm, **box))

    def _release_check_summary(self):
        """Report outstanding checks to the reviewer. This issues no permission."""
        return {
            arm: {"precision_guard": arm in self._precision_release_arms,
                  "recheck_tip": bool(getattr(self._release_supports.get(arm), "needs_tip", False)),
                  "tracking_exit": arm in self._withdrawals,
                  "pending_open": self._pending_open.get(arm)}
            for arm in self.ARMS if arm in self._precision_release_arms
            or arm in self._withdrawals or arm in self._pending_open
        }

    def _loaded_arms(self):
        """Load evidence known to the colour robot in addition to the host's scene."""
        return self._supporting.union(
            self._held_points, self._insert_pairs, self._slipped_grasps,
            self._precision_release_arms,
        )

    def _transport_arms(self):
        """A prior grasp or slip does not reserve a hand for a hypothetical pickup.

        The host separately checks current payloads, hold commands and unavailable feedback.
        """
        return set() if self._lite_mode else self._loaded_arms()

    def _summary(self, tool, payload):
        summary = super()._summary(tool, payload)
        if tool == "preview_insert":
            for key in ("geometry_feasible", "insert_ready", "action_allowed", "recovery"):
                if key in payload:
                    summary[key] = deepcopy(payload[key])
        return summary

    def _readonly(self, tool, kwargs, **options):
        staged = []
        removed = None
        if tool == "preview_insert":
            def review_insert(result):
                if not result.get("feasible") or (not self._lite_mode and not preview_passed(result)):
                    result["action_allowed"] = False

            options["refine_result"] = review_insert
        transport = tool == "preview_transport"
        path_preview = tool in ("preview_both", "preview_routes", "preview_transport")
        if tool == "scene" and kwargs.get("op") == "clear_payload" and kwargs["arm"] in self._withdrawals:
            removed = self.scene()["payloads"].get(kwargs["arm"])
        if path_preview and "layout" not in kwargs:
            if tool == "preview_both":
                kwargs = self._guard_entry_route([kwargs], preview=True)[0]
            else:
                # Only the pickup approach starts in the live state. Subsequent
                # phases model a hypothetical grasp and cannot grant any rights.
                routes = [kwargs["approach"]] if transport else kwargs["candidates"]
                guarded = [self._guard_entry_route(r, preview=True) for r in routes]
                kwargs = {**kwargs, "approach": guarded[0]} if transport else {**kwargs, "candidates": guarded}
                if not self._lite_mode and self._insert_corridors and any(len(route) > 1 for route in routes):
                    kwargs["_corridor_arms"] = sorted(self._insert_corridors)
                staged = [(r[0], {a: r[1][a]["grasp"] for a in self.ARMS if self._staged_entry(r, a)})
                          for r in routes]
        if path_preview:
            pickup = transport or (kwargs.get("layout") or {}).get("pickup")
            loaded = self._transport_arms() if pickup else self._loaded_arms()
            if loaded:
                kwargs = {**kwargs, "loaded_arms": sorted(loaded)}
        revision = self._ledger.preview_history.geometry_version
        result = super()._readonly(tool, kwargs, **options)
        if tool == "locate" and revision != self._ledger.preview_history.geometry_version:
            self._preapproaches.clear()
        if tool in ("hold", "pause_open") or (tool == "scene" and kwargs.get("op") != "scene"):
            self._preapproaches.clear()
        if path_preview and not self._lite_mode and (
                self._pending_open or self._precision_release_arms or self._insert_corridors):
            routes = ([kwargs["approach"]] if transport else
                      kwargs["candidates"] if tool == "preview_routes" else [[kwargs]])
            results = result["routes"] if tool == "preview_routes" else [result]
            for route, preview in zip(routes, results, strict=True):
                starts = preview.pop("_segment_starts", ())
                if transport and not preview_passed(preview):
                    continue  # Preserve the host's failure stage and local segment index.
                for index, segment in enumerate(route):
                    if index > preview.get("failed_segment", index):
                        break
                    issue = self._check_release_motion("move_both", segment, preview=True)
                    readiness = "release_ready"
                    # Geometry comes from the host. A safe path alone cannot
                    # authorize widening, especially after a partial release.
                    if not issue and preview_passed(preview) and "layout" not in kwargs:
                        issue = self._preview_release_issue(route, index)
                        if not issue and self._insert_corridors:
                            readiness = "insert_ready"
                            issue = self._preview_insertion_issue(segment, index, starts, preview)
                    if issue:
                        if preview_passed(preview):
                            preview["geometry_feasible"] = True
                        preview[readiness] = False
                        preview.pop("pace_option", None)
                        preview.update(feasible=False, predicted_reached=False, approximate=False, reason=issue)
                        if transport:
                            if "giver_withdraw" in kwargs:
                                preview.update(failed_stage="next_approach", failed_segment=index,
                                               receiver_transport_checked=False)
                            else:
                                preview.update(failed_stage="approach", failed_segment=index)
                        elif tool == "preview_routes":
                            preview.update(failed_segment=index)
                        break
        if staged and "giver_withdraw" not in kwargs:
            outcomes = [result] if transport else result["routes"]
            for (first, references), outcome in zip(staged, outcomes, strict=True):
                if references and preview_passed(outcome):
                    self._preapproaches.append(deepcopy((first, references)))
        if tool == "hold":
            if kwargs["active"]:
                self._supporting.add(kwargs["arm"])
            else:
                self._supporting.discard(kwargs["arm"])
        carrying = (tool == "scene" and kwargs.get("op") == "payload") or (tool == "hold" and kwargs["active"])
        if carrying:
            arm = kwargs["arm"]
            self._empty_returns.pop(arm, None)
            self._reviewed_losses.pop(arm, None)
            self._withdrawals.pop(arm, None)
            check = self._grasp_checks.get(arm)
            if check and check.retry_on_open:
                # Thin-object closure can be inconclusive until the actor confirms a load.
                self._precision_release_arms.add(arm)
        if removed:
            withdrawal = self._withdrawals[kwargs["arm"]]
            span = removed["size"][0]
            if "axes" in removed:
                # Project the padded corners onto the finger axis before clearing the load.
                span = sum(abs(u) * (d + 2 * removed["margin"])
                           for u, d in zip(removed["axes"][0], removed["size"], strict=True))
                withdrawal.near_face = removed["offset"][0] - span / 2
            else:
                withdrawal.near_face = removed["offset"][0] - span / 2 - removed["margin"]
        if tool == "scene" and kwargs.get("op") == "clear_payload":
            self._resolve_loss(kwargs["arm"])
        return result

    def _preview_paths(self, tool, kwargs, submitted=None, *, skill=None, search_candidates=True,
                       check_endpoint=None):
        report = super()._preview_paths(tool, kwargs, submitted, skill=skill,
                                        search_candidates=search_candidates, check_endpoint=check_endpoint)
        if check_endpoint:
            report.pop("_edge_routes", None)
            return report
        if self._lite_mode and tool == "preview_both" and not skill and "layout" not in kwargs:
            from .placement_geometry import placement_preview

            placement_preview(self, kwargs, report)
        if (tool == "preview_both" and (options := report.pop("_edge_routes", None))
                and search_candidates and not skill and "layout" not in kwargs):
            self._preview_edge_setup(kwargs, options)
        if (self._lite_mode and not skill and search_candidates and "layout" not in kwargs
                and tool in ("preview_both", "preview_routes")):
            from .route_options import advise_route

            advise_route(self, tool, kwargs, report)
        if (not self._withdrawals or skill or not search_candidates or "layout" in kwargs
                or tool not in ("preview_both", "preview_routes")):
            return report
        rows = report["routes"] if tool == "preview_routes" else [report]
        if any(preview_passed(row) for row in rows):
            return report
        routes = kwargs["candidates"] if tool == "preview_routes" else [[kwargs]]
        search = self._ledger.preview_search
        for route, row in zip(routes, rows, strict=True):
            if row.get("failed_segment", 0) != 0:
                continue
            first = route[0]
            contact = first.get("contact")
            # A later contact fraction belongs to the requested destination.
            # Only a contact already present can follow a shortened retreat.
            if contact is not None and contact.get("start") != 0:
                continue
            for arm, exit_check in self._withdrawals.items():
                other = "right" if arm == "left" else "left"
                if (not first[other].get("hold") or (contact and contact.get("arm") != arm)
                        or (search and arm in search.withdrawals_checked)):
                    continue
                wrist = self._latest_state().arm(arm)
                corridor = self._insert_corridors.get(arm)
                choices = exit_check.shorter_exits(first[arm], wrist, corridor)
                if not choices:
                    continue
                if search:
                    search.withdrawals_checked.add(arm)
                option = self._preview_short_exit(first, arm, choices, search)
                if option:
                    # Keep the failed request and its next_move unchanged.
                    row["withdrawal_option"] = option
                    if search:
                        search.withdrawal = (arm, exit_check, corridor, len(self._ledger), row, deepcopy(option))
                    row["reason"] = (row.get("reason") or "Exit missed its target") + (
                        ". Short straight withdrawal passed. Auto or a new grasp ends the exit.")
                    if not search:
                        row["reason"] += (" Use robo.move_both(**row['withdrawal_option'])"
                                          " and verify separation before opening.")
                return report
        return report

    def _preview_edge_setup(self, request, options, *, pause=None):
        """Offer only a checked alternative. Preserve the submitted route's refusal."""
        search = self._ledger.preview_search
        if (not search or search.slide_checked or search.feasible_route or search.feasible_skill
                or self._withdrawals or self._pending_open or self._ledger.motion_pause is not pause):
            return
        search.slide_checked = True
        arm = request["contact"]["arm"]
        goal = request[arm]["xyz"]
        for route in options:
            if not search.remaining():
                return
            result = super()._preview_paths("preview_routes", {"candidates": [route], "_slide_goal": goal},
                                             [route], skill="slide_setup")["routes"][0]
            if preview_passed(result) and result.get("edge_checked"):
                dz = round(1000 * (route[1][arm]["xyz"][2] - route[0][arm]["xyz"][2]), 2)
                search.slide_setup = dict(
                    arm=arm, geometry_only=True, edge_height_change_mm=dz, paired_targets=result["paired_targets"],
                    next_move=route[0], then=route[1:],
                    recheck="Preview as ONE route. Retreat first, then approach only after reaching it. "
                            "Inspect actual edge contact before trial and object following afterwards.",
                )
                search.slide_goal = self._ledger.memory._current
                search.slide_pause = pause
                return

    def _withdrawal_recommendation(self, search, output, namespace):
        from .preview_search import withdrawal_call

        # New tip/contact evidence can revoke a withdrawal without moving the robot.
        arm, exit_check, corridor, start, row, option = search.withdrawal
        if (self._withdrawals.get(arm) is not exit_check
                or self._insert_corridors.get(arm) is not corridor
                or any(record.stateful for record in self._ledger.records[start:])):
            return None
        return {
            "next": f"For {arm} withdrawal, prefer this checked short exit over another search.",
            "call": withdrawal_call(option, row, output, namespace),
            "after": "Confirm actual separation, then recheck opening permission separately.",
        }

    def _preview_short_exit(self, first, arm, choices, search):
        # Prefer the original finger axis. Charge each extra candidate through
        # the normal geometry, release, history and per-cell budget checks.
        for group in (choices[:1], choices[1:]):
            if search:
                group = group[:search.remaining()]
            if not group:
                break
            routes = [[{**first, arm: side}] for side in group]
            checks = super()._preview_paths("preview_routes", {"candidates": routes}, routes, skill="withdrawal")
            for candidate, check in zip(routes, checks["routes"], strict=True):
                if check.get("feasible") is True and check.get("predicted_reached") is True:
                    return deepcopy(candidate[0])
        return None

    def _grasp_epoch(self):
        # A rejected path can record a new endpoint without advancing physics.
        tick = self._backend.env_steps()
        return ("sim", tick) if tick is not None else ("endpoint", self.state().step)

    def _live_grasp_review(self, wrist, grasp, committed=None, target=None):
        from .hosts import robodojo_kinematics as kin

        opening = wrist.gripper
        if committed is not None and committed > 0:
            opening = min(opening, committed)
        if target is not None:
            opening = min(opening, target)
        return assess_grasp(grasp, wrist.tcp_pos, kin.rot_from_quat(wrist.eef_quat),
                            joint_gap_mm(opening), lite_mode=self._lite_mode)

    @staticmethod
    def _same_grasp_pose(wrist, xyz, rotation):
        from .hosts import robodojo_kinematics as kin

        # Use the precise solver's window. Exact equality loses normal tracking
        # error, while the ordinary move tolerance can include another feature.
        return (math.dist(wrist.tcp_pos, xyz) <= kin.IK_POS_TOL_M
                and kin.rotation_error(kin.rot_from_quat(wrist.eef_quat), rotation) <= kin.IK_ROT_TOL_DEG)

    @classmethod
    def _at_grasp_endpoint(cls, wrist, endpoint):
        from .hosts import robodojo_kinematics as kin

        return cls._same_grasp_pose(wrist, endpoint.tcp_pos, kin.rot_from_quat(endpoint.eef_quat))

    def _record_grasp_position(self, arm, target, reached):
        wrist = self._latest_state().arm(arm)
        if target is not None:
            self._positioned[arm] = (target, wrist) if reached else None
        elif reached:  # Returning home ends the previous approach.
            self._positioned.pop(arm, None)
        check = self._grasp_checks.get(arm)
        if (check and check.disputed_at is not None
                and not self._at_grasp_endpoint(wrist, check.disputed_at)):
            check.disputed_at = None
            if check.local_only and check.opening_target in (None, 1.):
                del self._grasp_checks[arm]

    def _dispute_grasp(self, arm):
        old = self._grasp_checks.get(arm)
        self._grasp_checks[arm] = _PrecisionGrasp(
            # A measurement alone is not an executed approach. In particular a
            # free hand can still make a first, geometrically checked entry.
            at_approach=bool(old and old.at_approach),
            geometry_required=True, disputed_at=self._latest_state().arm(arm),
            opening_target=old.opening_target if old else None, local_only=old is None or old.local_only)
        self._preapproaches = [(first, refs) for first, refs in self._preapproaches if arm not in refs]

    def _matches_grasp_site(self, arm, wrist, target):
        """Match the live pose, or a repeated goal while still at its observed endpoint."""
        from .hosts import robodojo_kinematics as kin

        xyz, rotation = target
        if self._same_grasp_pose(wrist, xyz, rotation):
            return True
        last = self._positioned.get(arm)
        if not last:
            return False
        (requested_xyz, requested_rotation), endpoint = last
        # Different Euler triples may describe the same rotation. Allow only
        # float32 roundoff in the three input angles when comparing requests.
        eps = 2**-23
        return (all(math.isclose(a, b, rel_tol=eps) for a, b in zip(requested_xyz, xyz, strict=True))
                and self._at_grasp_endpoint(wrist, endpoint)
                and (kin.rotation_error(kin.rot_from_quat(wrist.eef_quat), rotation) <= kin.IK_ROT_TOL_DEG
                     or (requested_rotation is not None
                         and kin.rotation_error(requested_rotation, rotation) <= 3 * 360 * eps)))

    def _reconcile_grasp_measurements(self, specs):
        """Resolve targets before motion and reconcile both hands before any guard can reject."""
        from .hosts import robodojo_kinematics as kin

        targets = {}
        for arm in self.ARMS:
            spec = specs.get(arm, {})
            if "xyz" not in spec:
                continue
            angles = spec.get("pitch"), spec.get("yaw"), spec.get("roll")
            # A plain KEEP has no independent orientation target. Avoid an
            # extra state request for free travel or fully specified poses.
            if angles == (None, None, None) and "grasp" not in spec and self._last_state is None:
                rotation = None
            elif None not in angles:
                rotation = kin.orientation(*angles)
            else:
                start = self._latest_state().arm(arm)
                rotation, _ = kin.requested_orientation(kin.rot_from_quat(start.eef_quat), *angles)
            targets[arm] = (tuple(spec["xyz"]), rotation)
            if "grasp" not in spec:
                continue
            wrist = self._latest_state().arm(arm)
            if not self._matches_grasp_site(arm, wrist, targets[arm]):
                continue
            check = self._grasp_checks.get(arm)
            # A proposed gap has not been sent. Only the live opening and
            # already committed setpoint can contradict the current grasp.
            issue, _ = self._live_grasp_review(wrist, spec["grasp"], check and check.opening_target)
            if issue:
                self._dispute_grasp(arm)
        return targets

    def _check_grasp_fit(self, arm, check, target=None):
        """Check the live pad frame and opening independently of visual descriptions."""
        if not check.geometry_required and not (target is not None and arm in self._positioned):
            return
        state = self._latest_state()
        if check.grasp is None:
            raise GraspEvidenceRequired(
                arm, state.step, "After a sized or guarded approach, supply grasp=dict(contacts=[p, q], "
                "width_mm=w, error_mm=e) with opposing stable contact points in world metres, "
                "upper entry width and position error in mm", argument_error=True)
        issue, warning = self._live_grasp_review(state.arm(arm), check.grasp, check.opening_target, target)
        if issue:
            raise GraspEvidenceRequired(arm, state.step, f"{arm} grasp: {issue.rstrip('.')}")
        return warning

    def _validate_grasp(self, arm, check, grasp, step):
        if grasp is not None:
            check.geometry_required = True
            try:
                check.grasp = normalize_grasp(grasp)
            except ValueError as exc:
                check.grasp = None
                raise GraspEvidenceRequired(arm, step, str(exc), argument_error=True) from exc
        try:
            return self._check_grasp_fit(arm, check)
        except GraspEvidenceRequired:
            if self._lite_mode:
                # Retain the measured fit for advice on the next stroke, but
                # do not let it stand as a successful inspection.
                check.review_requested = True
                check.evidence_epoch = None
            elif grasp is not None:
                self._dispute_grasp(arm)
            raise

    def _reentered_after_collapse(self, arm):
        """A sized approach after a measured loss can have new pad evidence."""
        hold = self._ledger.memory._holds.get(arm)
        check = self._grasp_checks.get(arm)
        endpoint = self._positioned.get(arm)
        if (not hold or hold["status"] != "releasing" or arm in self._pending_open
                or not self._joint_feedback or arm not in self._disputed_holds or not endpoint
                or not check or not check.opening_target or check.opening_target >= 1
                or arm in self._supporting or self._explicit_hold(arm)):
            return False
        wrist = self._latest_state().arm(arm)
        if not joint_gap_mm(wrist.gripper) or not self._at_grasp_endpoint(wrist, endpoint[1]):
            return False
        # A close may have no object ID. Match the physical arm and current
        # cycle, including when the other arm missed a paired waypoint.
        positioned = reopened = False
        for record in reversed(self._ledger.records):
            if not record.stateful:
                continue
            summary, args = record.summary, record.kwargs
            if not record.ok or summary.get("step", -1) <= hold["start"]:
                break
            if not record.env_steps:
                continue
            alert = (summary.get("grasp_alerts") or {}).get(arm)
            if alert:
                return (reopened and alert.get("kind") == "gap_collapse"
                        and alert.get("gap_mm") == 0 and alert.get("initial_gap_mm", 0) > 3)
            spec = args.get(arm, {}) if record.tool == "move_both" else (
                args if args.get("arm") == arm else {})
            if spec.get("gripper") == self.CLOSE:
                if not reopened or summary.get("arms", {}).get(arm, {}).get("gap_mm") != 0:
                    break
            if not reopened:
                positioned |= "xyz" in spec
                if spec.get("gripper") == self.OPEN:
                    if not positioned or spec.get("opening") != check.opening_target:
                        break
                    reopened = True
        return False

    def _post_close_report(self, arm, *, aligned, grasp):
        """Read the live pinch cycle without issuing or revoking a close permit."""
        memory = self._ledger.memory
        hold = memory._holds.get(arm)
        if hold and hold["status"] == "releasing" and arm not in self._pending_open:
            # A partial OPEN after an empty squeeze can prepare a new Pick.
            # Keep a deliberate re-pinch on the normal path, including a
            # negative update that must revoke a previously accepted check.
            check = self._grasp_checks.get(arm)
            empty_retry = not hold.get("closure_stop") and arm not in self._precision_release_arms
            entry = check and (check.evidence_epoch is not None or self._measured_approach(arm, check))
            if empty_retry or entry or (aligned is True and grasp is not None):
                return
        if not hold:
            # A confirmed loss is retired on opening. A bare closed joint
            # reading alone cannot distinguish a thin object from an empty hand.
            if (memory._facts.get("operation/" + arm, {}).get("status") != "lost"
                    or not self._joint_feedback or not at_closed_stop(self._latest_state().arm(arm).gripper)):
                return
            phase = "lost"
        elif (hold["status"] == "needs_review" or arm in self._disputed_holds
              or arm in self._slipped_grasps or aligned is False):
            phase = "needs_review"
        elif hold["status"] == "releasing":
            phase = "releasing"
        else:
            load = memory._facts.get("load/" + arm, {})
            if load.get("cycle") == hold["cycle"] and load.get("status") == "estimated":
                phase = "load_declared"
            elif hold.get("closure_stop") and self._joint_feedback:
                phase = "closure_stop"
            else:
                phase = "unconfirmed"
        from .lite_feedback import post_close_status

        latest = next((r for r in reversed(self._ledger.records) if r.stateful), None)
        follow = (latest.summary.get("lift_follow") or {}).get(arm) if latest and hold else None
        if follow and (follow["close_step"] != hold["start"] or follow["lift_step"] != memory.step):
            follow = None
        report = post_close_status(arm, memory.step, phase, follow)
        if (self._ledger.current_cell is not None and report["review_first"]
                and phase not in ("lost", "releasing")):
            self._ledger.pinch_reviews[arm] = memory.step
        return report

    @motion_command
    def grasp_check(self, arm, *, step=None, camera=None, pads=None, depth=None, aligned=None,
                    cancel=False, grasp=None) -> dict:
        """Review pad fit. In Lite this is advisory, including a negative result.
        In Lite, grasp alone checks the current geometry. For a visual review use
        grasp_check(arm, step=s, camera=cam,
        pads=(first_pad_text, other_pad_text), depth=overlap_text, aligned=True).
        Use distinct pad positions and shared feature overlap as three strings.
        Cite a delivered current-step camera or a pair in pad order.
        Use aligned=False if unsure, cancel=True alone to abandon.

        To check a sized entry supply grasp=dict(contacts=[p,q], width_mm=w, error_mm=e)
        here or at final entry. p,q are stable opposing points in world m, w the
        widest closing span, e includes position and centring error. Remeasure
        after shifts. For measured flat strips mark near-edge centres instead.
        Add surface_mm=dict(along=[dx,dy,dz], height=h) for the common near-to-far
        world vector and full usable transverse extent in mm.
        """
        try:
            return self._grasp_review(arm, step, camera, pads, depth, aligned, cancel, grasp)
        except GraspEvidenceRequired as exc:
            if not self._lite_mode:
                raise
            # A failed inspection gives System 2 evidence, not a motion pause.
            result = dict(status="needs_review", arm=exc.arm, step=exc.step, ready=False,
                          grasp_warnings={exc.arm: exc.reason})
            record = self._ledger.open("grasp_check", dict(arm=exc.arm, step=exc.step), stateful=False)
            record.ok = True
            record.summary = deepcopy(result)
            self._ledger.commit(record)
            return result

    def _grasp_review(self, arm, step, camera, pads, depth, aligned, cancel, grasp):
        arm = _arm(arm)
        has_evidence = any(v is not None for v in (step, camera, pads, depth, aligned, grasp))
        if type(cancel) is not bool or (cancel and has_evidence):
            raise ValueError("Use cancel=True on its own to abandon a precision grasp")
        not_ready = {"ready": False} if self._lite_mode else {}
        if cancel:
            old = self._grasp_checks.pop(arm, None)
            # Cancelling a plan does not reset the physical controller setpoint.
            if old and old.disputed_at is not None:
                old.evidence_epoch = old.grasp = None
                old.local_only = True
                self._grasp_checks[arm] = old
            elif old and old.opening_target is not None and 0 < old.opening_target < 1:
                self._grasp_checks[arm] = _PrecisionGrasp(
                    opening_target=old.opening_target, at_approach=arm in self._positioned,
                    geometry_required=arm in self._positioned)
            self._preapproaches.clear()
            return {"status": "cancelled", "arm": arm, **not_ready}
        reentered = self._lite_mode and self._reentered_after_collapse(arm)
        if self._lite_mode and not reentered:
            report = self._post_close_report(arm, aligned=aligned, grasp=grasp)
            if report:
                return report
        check = self._grasp_checks.setdefault(arm, _PrecisionGrasp())
        # A measured approach already has pad geometry. Asking about it or
        # confirming it in Lite does not require two extra text descriptions.
        geometry_only = (self._lite_mode and grasp is not None
                         and all(v is None for v in (camera, pads, depth, aligned)))
        reuse = ((aligned is True or not has_evidence) and self._measured_approach(arm, check)
                 and not (isinstance(grasp, dict) and grasp.get("fingertip") is True))
        if (geometry_only or reuse) and (step is None or (type(step) is int and step == self._latest_state().step)):
            current = self._latest_state().step
            warning = self._validate_grasp(arm, check, grasp, current)
            result = dict(status="ready", arm=arm, step=current, basis="measured_geometry", ready=True)
            if warning:
                result["grasp_warnings"] = {arm: warning}
                result["fit"] = "uncertain"
                if check.grasp.get("fingertip"):
                    result.update(status="needs_review", ready=False, fit="fingertip_only")
                record = self._ledger.open("grasp_check", dict(arm=arm, step=current), stateful=False)
                record.ok = True
                record.summary = deepcopy(result)
                self._ledger.commit(record)
            return result
        check.review_requested = True
        check.evidence_epoch = None
        check.retry_on_open = False
        if not has_evidence:
            check.local_only = False
            return {"status": "awaiting_evidence", "arm": arm, **not_ready}
        check.at_approach = True
        if aligned is not None and type(aligned) is not bool:
            raise GraspEvidenceRequired(arm, self.state().step, "aligned must be True or False", argument_error=True)
        if aligned is not True:
            return {"status": "needs_view", "arm": arm, "step": self.state().step, **not_ready}
        current_step = self.state().step
        if self._lite_mode and step is None:
            step = current_step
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
        if reentered and check.geometry_required and grasp is None and check.grasp is None:
            # Preserve a valid current view even when a sized approach lacks
            # 3-D contacts. Leave evidence_epoch unset and the fit unverified.
            record = self._ledger.open("grasp_check", evidence, stateful=False)
            record.ok = True
            record.summary = dict(status="needs_review", arm=arm, step=step, basis="visual", ready=False,
                                  grasp_warnings={arm: "Visual pad report recorded. No measured 3D pad fit."})
            self._ledger.commit(record)
            return deepcopy(record.summary)
        warning = self._validate_grasp(arm, check, grasp, step)
        check.disputed_at = None
        check.local_only = False
        if check.grasp is not None:
            evidence["grasp"] = deepcopy(check.grasp)
        record = self._ledger.open("grasp_check", evidence, stateful=False)
        check.evidence_epoch = self._grasp_epoch()
        record.ok = True
        record.summary = {"status": "ready", "arm": arm, "step": step}
        if self._lite_mode:
            record.summary["ready"] = True
        if warning:
            record.summary["grasp_warnings"] = {arm: warning}
            record.summary["fit"] = "fingertip_only" if check.grasp and check.grasp.get("fingertip") else "uncertain"
        self._ledger.commit(record)
        return deepcopy(record.summary)

    @staticmethod
    def _staged_entry(route, arm):
        """A free waypoint may carry the same aperture into a measured entry."""
        if len(route) < 2 or route[0].get("contact"):
            return False
        pre, entry = route[0][arm], route[1][arm]
        return ("xyz" in pre and "grasp" not in pre and "grasp" in entry
                and entry.get("gripper") == 0 and pre["xyz"] != entry["xyz"])

    def _withdrawal_progress_mm(self, arm, state):
        """Report only a measured, incomplete exit from the live release origin."""
        exit_check = self._withdrawals.get(arm)
        if (not exit_check or exit_check.previous is None or exit_check.near_face is None
                or arm in self._pending_open):
            return None
        measured = exit_check._backoff(state.arm(arm).tcp_pos)
        minimum = exit_check.clearance()
        if 0 < measured <= minimum:
            return measured * 1000, minimum * 1000
        return None

    def _guard_entry_route(self, route, *, preview=False):
        """Project each hand's aperture without granting any visual approval."""
        if route[0].get("handoff"):
            return route  # Transfer checks receiver clearance and closure separately.
        checked = [dict(segment) for segment in route]
        for arm in self.ARMS:
            check = self._grasp_checks.get(arm)
            target = check.opening_target if check else None
            positioned = arm in self._positioned
            measured = None
            # Only the contiguous exit prefix is exempt. Each candidate projects
            # its own endpoints without changing the live seat or opening rights.
            exit_check = self._withdrawals.get(arm)
            if exit_check and exit_check.needs_support:
                exit_check = None
            unloading = exit_check is not None and exit_check.near_face is not None
            empty = self._empty_returns.get(arm)
            if empty and (arm in self._loaded_arms() or not empty.current(self._latest_state().arm(arm))
                          or (empty.pre is None and self._handoff_active(self._latest_state().step))):
                empty = None
            for index, segment in enumerate(checked):
                spec = segment.get(arm, {})
                if not spec or spec.get("hold"):
                    continue
                opening = spec.get("opening")
                moving = "xyz" in spec and not self._plain_open(arm, spec, segment, live=index == 0)
                reason = None
                warning = None
                guarded = check and check.at_approach
                # The first command would execute at the current camera endpoint.
                # Later, hypothetical closures cannot rely on today's view.
                if preview and index == 0 and self._precision_close(spec, check):
                    try:
                        warning = self._require_precision_stroke(arm, check, spec)
                    except GraspEvidenceRequired as exc:
                        reason = str(exc)
                elif preview and opening is not None and (guarded or (positioned and not moving)):
                    if measured is None:
                        measured = self._latest_state().arm(arm).gripper
                    if opening < measured and (target is None or opening < target):
                        try:
                            warning = self._require_precision_stroke(arm, None if index else check, spec)
                        except GraspEvidenceRequired as exc:
                            reason = str(exc)
                if spec.get("gripper") == self.OPEN:
                    target = measured = spec.get("opening", 1.)
                elif spec.get("gripper") == self.CLOSE:
                    target = measured = 0.
                if empty:
                    stroke = (self._opening_only(spec) if "xyz" in spec and not moving else spec)
                    empty = empty.advance(stroke)
                releasing = check and check.releasing and opening is None
                if unloading:
                    exit_check = exit_check.advance(spec) if exit_check else None
                    releasing = exit_check is not None
                    if releasing and exit_check.cleared():
                        if self._lite_mode and exit_check.push_axis is None:
                            # Only this candidate projects a cleared hand. Execution
                            # will independently check its measured separation.
                            endpoint = replace(exit_check.origin, tcp_pos=exit_check.previous[0])
                            empty = _EmptyReturn(None, endpoint, exit_check.previous)
                        exit_check = None
                elif (not self._lite_mode and releasing and moving and target is not None and 0 < target < 1
                      and not exit_check and arm not in self._supporting
                      and (seat := self._release_supports.get(arm))):
                    # A small trial opening or a disputed release has no measured
                    # exit. Do not lose the only pose where support can be checked.
                    wrist = self._latest_state().arm(arm)
                    if (math.dist(wrist.tcp_pos, seat.tcp) <= seat.tolerance < math.dist(spec["xyz"], seat.tcp)
                            and _Withdrawal(wrist)._backoff(spec["xyz"]) > 0
                            and arm not in self.scene()["payloads"]):
                        reason = (f"No verified {arm} exit. Recheck support and open further in place "
                                  "before retreat, or re-establish a secure grasp.")
                if moving and opening is not None and arm in self._precision_release_arms:
                    wrist = self._latest_state().arm(arm)
                    releasing = opening > wrist.gripper and not self._pose_changes(spec, wrist)
                if (moving and target is not None and 0 < target < 1 and "grasp" not in spec
                        and not releasing and not empty):
                    # A successful route can authorize only the exact first waypoint
                    # from this state. The final entry always runs its own fit check.
                    reference = None
                    if index == 0 and self._staged_entry(route, arm):
                        reference = route[1][arm]["grasp"]
                    elif index == 0:
                        reference = next((refs[arm] for first, refs in reversed(self._preapproaches)
                                          if arm in refs and first == route[0]), None)
                    if reference:
                        segment[arm] = {**spec, "_approach_grasp": ("waypoint", reference)}
                    elif index == 0 and check and check.grasp and opening is None:
                        segment[arm] = {**spec, "_approach_grasp": ("adjust", check.grasp)}
                    elif self._lite_mode:
                        if not unloading and arm not in self._loaded_arms():
                            warning = warning or "Sized entry without contact geometry. Pad fit unverified."
                    elif (unloading and index == 0 and spec.get("path") == "auto"
                          and self._withdrawals[arm].advance({**spec, "path": "line"})):
                        reason = (f"For the verified {arm} withdrawal use path='line', KEEP and unchanged "
                                  "orientation. Auto or a new grasp ends this withdrawal.")
                    elif index == 0 and opening is None and self._ledger.memory.release_in_progress(arm):
                        reason = (f"The {arm} hand is partially open. Check support and separation, then "
                                  "finish the release in place before previewing retreat.")
                        if preview and unloading:
                            state = self._latest_state()
                            if progress := self._withdrawal_progress_mm(arm, state):
                                reason = str(ContactEvidenceRequired(
                                    arm, "release", state.step, reason, withdrawal_mm=progress
                                ))
                    else:
                        reason = (f"Supply grasp=dict(contacts=[p,q], width_mm=w, error_mm=e) for "
                                  f"the {arm} sized entry. For a free waypoint preview it together "
                                  "with the final KEEP entry, or travel fully open.")
                if reason:
                    segment[arm] = {**spec, "_entry_refusal": reason}
                elif warning:
                    segment[arm] = {**spec, "_entry_warning": warning}
                positioned |= moving
        return checked

    def _track_empty_return(self, arm, spec, pre, reached):
        from .hosts import robodojo_kinematics as kin

        previous = self._empty_returns.pop(arm, None)
        if not reached or arm in self._loaded_arms():
            return
        wrist = self._latest_state().arm(arm)
        if pre is not None:
            if (abs(pre.gripper - wrist.gripper) <= .03 and kin.rotation_error(
                    kin.rot_from_quat(pre.eef_quat), kin.rot_from_quat(wrist.eef_quat)) <= kin.IK_ROT_TOL_DEG):
                self._empty_returns[arm] = _EmptyReturn(pre, wrist)
        elif previous and (progress := previous.advance(spec, wrist)):
            self._empty_returns[arm] = progress
            # Retracing the path abandons the attempted grip even when the
            # actor did not explicitly cancel. A new approach must remeasure.
            check = self._grasp_checks.get(arm)
            if check:
                check.evidence_epoch = check.grasp = None

    def _measured_approach(self, arm, check):
        endpoint = self._positioned.get(arm)
        return (self._lite_mode and endpoint and check and check.grasp
                and not check.grasp.get("fingertip")
                and check.geometry_required and check.at_approach
                and not check.review_requested and check.disputed_at is None
                and self._at_grasp_endpoint(self._latest_state().arm(arm), endpoint[1]))

    def _require_precision_stroke(self, arm, check, spec):
        if self._lite_mode:
            if "xyz" in spec:
                # The endpoint review uses the actual path and gripper sweep.
                return "Closure starts with the move, before reaching the target."
            if check and check.grasp:
                issue, note = self._live_grasp_review(self._latest_state().arm(arm), check.grasp,
                                                      check.opening_target, spec.get("opening"))
                if issue or note:
                    return issue or note
            if check and ((check.review_requested and check.evidence_epoch is None)
                          or check.disputed_at is not None):
                return "Pad contact unconfirmed. Check object following on lift."
            if not check or (check.geometry_required and not check.grasp):
                return "No measured pad fit. Check object following on lift."
            return None
        if "xyz" in spec:
            raise GraspEvidenceRequired(arm, self._latest_state().step,
                                        f"Finish the {arm} approach, check both pads, then close in place")
        # Only an executed, reached approach can supply the live pad geometry.
        # A hypothetical waypoint or a negative visual review cannot.
        if not self._measured_approach(arm, check) and (
                not check or check.evidence_epoch != self._grasp_epoch()):
            raise GraspEvidenceRequired(arm, self._latest_state().step,
                                        f"Check both {arm} pads on the current view before closing")
        return self._check_grasp_fit(arm, check, spec.get("opening"))

    def _precision_close(self, spec, check):
        return check is not None and spec.get("gripper") == self.CLOSE and not check.retry_on_open

    def _check_precision_strokes(self, specs):
        guarded = {}
        for arm in self.ARMS:
            spec = specs.get(arm, {})
            check = self._grasp_checks.get(arm)
            if ((arm in self._positioned or (check and check.disputed_at is not None))
                    and "opening" in spec and "xyz" not in spec
                    and not specs.get("handoff") and spec["opening"] < self._latest_state().arm(arm).gripper):
                # OPEN can still be a squeeze, even if no precision Pick existed
                # when the hand moved. Rejection also protects a later direct close.
                check = self._grasp_checks.setdefault(arm, _PrecisionGrasp())
                check.at_approach = check.geometry_required = True
            if check is None:
                continue
            closing = self._precision_close(spec, check)
            if "opening" in spec and check.at_approach:
                # A positive setpoint can still squeeze. Repeating the previous
                # setpoint while the fingers travel is not a new squeeze.
                target = spec["opening"]
                if check.opening_target is None or target < check.opening_target:
                    closing = target < self._latest_state().arm(arm).gripper
            if closing:
                check.at_approach = True
                guarded[arm] = self._require_precision_stroke(arm, check, spec)
        return guarded

    def _loss_at_stop(self, arm, state):
        # gap_mm in the review candidate requires physical joint feedback.
        # Match its 0.1 mm resolution, never a zero controller command.
        return (arm in self._supporting and arm not in self._pending_open
                and self._flat_support_allowed(arm, state.step) and not self._explicit_hold(arm)
                and abs(state.arm(arm).gripper * STROKE_MM - OVERTRAVEL_MM) <= .05)

    def _review_failed_grasp(self, milestone, step):
        """A negative check scopes a review. Never interpret its free text as proof."""
        if not self._lite_mode or self._truncated:
            return
        memory = self._ledger.memory
        capture = getattr(self._backend, "_capture", None)
        if (step != memory.step or capture is None or capture.index(-1) != step
                or not capture.delivered_endpoint_cameras(step)):
            return
        for arm, hold in tuple(memory._holds.items()):
            oid = hold.get("entity")
            if (oid and oid in milestone.get("refs", ()) and hold.get("mid") == milestone["id"]
                    and milestone["verification"].get("arm") in (None, arm)):
                self._confirm_empty_stop(arm, oid, visible_separation=False)

    def _review_cleared_load(self, arm, oid, *, visible_separation):
        """Retire stale release evidence only for a corroborated, unloaded pickup."""
        from .grasp_review import cleared_after_collapse

        memory = self._ledger.memory
        hold = memory._holds.get(arm)
        if (not hold or hold.get("entity") != oid or hold.get("status") != "needs_review"
                or not hold.get("closure_stop") or arm not in self._disputed_holds
                or arm not in self._supporting or arm in self._pending_open
                or not self._flat_support_allowed(arm, memory.step)
                or self._explicit_hold(arm) or any(h is not hold and h.get("entity") == oid
                                                   for h in memory._holds.values())):
            return False
        proxy = cleared_after_collapse(self._ledger.records, arm, hold, memory.step,
                                       measured=self._joint_feedback, visible_separation=visible_separation)
        if not proxy:
            return False
        state = self._latest_state()
        if state.step != memory.step:
            return False
        wrist = state.arm(arm)
        if not visible_separation:
            # A generic failure may concern something else. Require the same object
            # re-registered beyond the full finger sweep, including its margins.
            import numpy as np
            from .hosts import robodojo_kinematics as kin

            box = memory.boxes.get(proxy)
            if (not box or memory.owners.get(proxy) != oid or memory.lookup(proxy) != oid
                    or any(owner == oid and key != proxy for key, owner in memory.owners.items())
                    or proxy in memory.guards or "recheck_offset" in box):
                return False
            centers, extents = kin._hand_boxes((0., 1.))
            bounds = np.abs(centers[4:] - [kin.TCP_OFFSET, 0., 0.]) + extents[4:]
            gap = np.abs(np.subtract(box["center"], wrist.tcp_pos)) - np.asarray(box["size"]) / 2 - box["margin"]
            if np.linalg.norm(np.maximum(gap, 0.)) <= np.linalg.norm(bounds, axis=1).max():
                return False
        return self._joint_feedback or wrist.gripper == 0

    def _confirm_empty_stop(self, arm, oid, *, visible_separation=True):
        """Match a scoped separation report to a specific grasp cycle and feedback source."""
        from .grasp_review import measured_stop_after_grasp

        memory = self._ledger.memory
        if self._truncated or not hasattr(self, "_joint_feedback"):
            return False
        if not self._joint_feedback or not visible_separation:
            if not self._review_cleared_load(arm, oid, visible_separation=visible_separation):
                return False
            if not self._joint_feedback:
                memory.loss(arm, memory.step)
                self._forget_lost_grasp(arm)
                return True
        # Confirmation removes the graph hold, but opening still requires
        # clearing the payload. A later frame may renew an expired review.
        hold = memory._holds.get(arm)
        prior = hold or memory._facts.get("operation/" + arm, {})
        if hold:
            if hold.get("status") != "needs_review" or not hold.get("closure_stop"):
                return False
        elif prior.get("status") != "lost" or arm not in self._supporting:
            return False
        loss = memory._facts.get("last_grasp_loss/" + oid, {})
        if prior.get("entity") != oid or loss.get("arm") != arm or loss.get("cycle") != prior["cycle"]:
            return False
        records = (r for r in reversed(self._ledger.records) if r.stateful)
        motion = next(records, None)
        if not motion or motion.summary.get("step") != memory.step:
            return False
        # A collapse only triggers once. The actor can wait for settling or
        # move to see the object before reporting separation in a fresh view.
        while motion.summary.get("step") != loss["step"]:
            args, summary = motion.kwargs, motion.summary
            jaw = summary.get("arms", {}).get(arm, {})
            spec = (args.get(arm) or {}) if motion.tool == "move_both" else (
                args if args.get("arm") == arm else {})
            if (not motion.ok or summary.get("truncated") or args.get("handoff")
                    or spec.get("gripper") or "opening" in spec or jaw.get("gap_mm") != 0
                    or jaw.get("holding") or arm in (summary.get("grasp_alerts") or {})
                    or arm in (summary.get("grasp_changes") or {})):
                return False
            motion = next(records, None)
            if motion is None:
                return False
        alert = (motion.summary.get("grasp_alerts") or {}).get(arm, {})
        if (alert.get("kind") != "gap_collapse" or alert.get("gap_mm") != 0
                or alert.get("initial_gap_mm", 0) <= 3):
            return False
        if hold:
            close = next((r for r in records if r.summary.get("step") == hold["start"]), None)
            if not close or not measured_stop_after_grasp(arm, close, motion):
                return False
        return self._record_loss(arm, memory.step, since=motion)

    def _record_loss(self, arm, step, *, since=None):
        """Visual separation agrees with an unloaded mechanical stop."""
        state = self._latest_state()
        if state.step != step or not self._loss_at_stop(arm, state):
            return False
        # A payload may have been cleared or replaced between loss and review.
        cleared = False
        for record in reversed(self._ledger.records):
            if record is since or (since is None and record.stateful):
                break
            if record.ok and record.tool == "scene" and record.kwargs.get("arm") == arm:
                if record.kwargs.get("op") == "payload":
                    return False
                cleared |= record.kwargs.get("op") == "clear_payload"
        self._reviewed_losses[arm] = self._grasp_epoch()
        self._ledger.memory.loss(arm, step)
        if cleared:
            self._resolve_loss(arm)
        return True

    def _resolve_loss(self, arm):
        epoch = self._reviewed_losses.pop(arm, None)
        if epoch is None or epoch != self._grasp_epoch() or not self._loss_at_stop(arm, self._latest_state()):
            return
        self._forget_lost_grasp(arm)

    def _forget_lost_grasp(self, arm):
        self._supporting.discard(arm)
        self._finish_release(arm)
        # No former geometry, pad check or close permission survives a drop.
        self._grasp_checks[arm] = _PrecisionGrasp(at_approach=True, geometry_required=True)

    def _finish_release(self, arm):
        self._empty_returns.pop(arm, None)
        self._reviewed_losses.pop(arm, None)
        self._withdrawals.pop(arm, None)
        self._pending_open.pop(arm, None)
        self._release_supports.pop(arm, None)
        self._insert_pairs.pop(arm, None)
        self._insert_corridors.pop(arm, None)
        self._insert_options.pop(arm, None)
        self._clear_entry_guide(arm)
        self._changed_insert.pop(arm, None)
        self._seat_probes.pop(arm, None)
        self._seat_disputes.pop(arm, None)
        self._precision_release_arms.discard(arm)
        self._fit_grasps.discard(arm)
        self._disputed_holds.discard(arm)
        self._slipped_grasps.discard(arm)
        self._held_points.pop(arm, None)
        self._alignment.pop(arm, None)
        self._forget_contact_evidence(arm)
        self._forget_observations(arm)

    def _released_hand(self, arm):
        """Cleanup cannot turn a completed Lite release back into an active grasp."""
        if (not self._lite_mode or arm in self._loaded_arms() or arm in self._pending_open
                or arm in self._withdrawals or arm in self._ledger.memory._holds
                or arm in self._disputed_holds or arm in self._seat_disputes):
            return False
        state = self._latest_state()
        if not self._flat_support_allowed(arm, state.step):
            return False
        empty = self._empty_returns.get(arm)
        if empty and empty.pre is None and empty.current(state.arm(arm)):
            return True
        # Use the last actual stroke, measured exit or confirmed loss. A new load or closure
        # starts a different cycle, even if the fingers still look fully open.
        operation = self._ledger.memory._facts.get("operation/" + arm, {})
        for record in reversed(self._ledger.records):
            args = record.kwargs
            if (record.tool == "scene" and record.ok and args.get("arm") == arm
                    and args.get("op") == "payload"):
                return False
            if not record.env_steps:
                continue
            if arm in (record.summary.get("verified_exits") or ()):
                return True
            if operation.get("status") == "lost" and record.summary.get("step") == operation["step"]:
                return True
            side = args.get(arm, {}) if record.tool == "move_both" else (
                args if args.get("arm") == arm else {})
            if side.get("gripper") in (self.OPEN, self.CLOSE):
                return (record.ok and side["gripper"] == self.OPEN and side.get("opening", 1.) == 1.
                        and state.arm(arm).gripper >= .97)
        return False

    def _explicit_hold(self, arm):
        """Separate a requested support from a historical positive closure."""
        for record in reversed(self._ledger.records):
            if not record.ok:
                continue
            args = record.kwargs
            if record.tool == "hold" and args["arm"] == arm:
                return args["active"]
            if record.env_steps:
                side = args.get(arm, {}) if record.tool == "move_both" else (
                    args if args.get("arm") == arm else {})
                if side.get("gripper") == self.OPEN:
                    break
        return False

    def _track_withdrawal(self, arm, spec, payload, approved, interrupted):
        """A partial release alone never authorizes more opening or a fresh grasp."""
        # A past slip still prohibits stale tip offsets. A newly verified seat
        # may nevertheless be released. A subsequent dispute cancels the exit
        # in _require_tip_recheck before another motion can run.
        seat = self._release_supports.get(arm)
        exit_check = self._withdrawals.get(arm)
        pushing = exit_check is not None and exit_check.push_axis is not None
        if (self._lite_mode and exit_check and spec.get("gripper", self.KEEP) == self.KEEP
                and abs(self._latest_state().arm(arm).gripper - exit_check.origin.gripper) > .03):
            self._disputed_holds.add(arm)
            self._require_tip_recheck(arm)
            return
        if (exit_check and exit_check.near_face is not None and (interrupted or "xyz" in spec)
                and arm in self._grasp_checks):
            self._grasp_checks[arm].releasing = False
        if (payload.get("blocked") or payload.get("truncated") or self._truncated or payload.get("ik_error")
                or payload.get("collision") or arm in (payload.get("grasp_alerts") or ())
                or interrupted or (arm in self._supporting and not pushing)
                or (arm in self._slipped_grasps and (not seat or seat.needs_tip))):
            self._withdrawals.pop(arm, None)
            return
        if spec.get("gripper") in (self.OPEN, self.CLOSE):
            self._withdrawals.pop(arm, None)
            if arm in approved and "xyz" not in spec and spec.get("opening", 1.) < 1.:
                wrist = self._latest_state().arm(arm)
                if wrist.gripper >= spec["opening"] - .03 and wrist.gripper > approved[arm] + .03:
                    self._withdrawals[arm] = _Withdrawal(wrist)
            return
        if exit_check is None or "xyz" not in spec:
            return
        self._withdrawals.pop(arm)
        if arm in self._pending_open or (pushing and not self._joint_feedback):
            return
        measured = self._latest_state().arm(arm)
        if not payload.get("reached"):
            # A tight waypoint tolerance can fail after the fingers have cleared.
            # Keep the command failure and pause. Only a measured position miss
            # inside the ordinary arrival envelope may still prove separation.
            feedback = payload.get("arms", {}).get(arm, {})
            distance = 1000 * math.dist(spec["xyz"], measured.tcp_pos)
            if (pushing or payload.get("reached") is not False or payload.get("reason")
                    or payload.get("step") is None or feedback.get("holding") is True
                    or "tcp_xyz" not in feedback or "opening" not in feedback
                    or feedback.get("blocked") or feedback.get("ik_error")
                    or not spec.get("position_tol_mm", MOVE_TOL_MM) < distance <= MOVE_TOL_MM):
                return
        progress = exit_check.advance(spec, measured)
        if progress is None:
            return
        if not progress.cleared():
            self._withdrawals[arm] = progress
        else:
            self._supporting.discard(arm)
            self._finish_release(arm)
            # Do not carry a release exception or a former Pick authorization
            # into a new sized approach. Opening in place is now ordinary.
            self._grasp_checks[arm] = _PrecisionGrasp(
                opening_target=None if pushing else measured.gripper,
                at_approach=True, geometry_required=True)
            if self._lite_mode and not pushing:
                self._empty_returns[arm] = _EmptyReturn(None, measured)
            return True

    def _pause_open(self, arm):
        """Cancel the controller's target, including residual travel inside the grip tolerance."""
        if self._lite_mode:
            return  # A visual review must not change the actor's finger setpoint.
        # A flat placement has no insertion seat. The controller may also retain
        # a wider setpoint after the measured gap entered the completion tolerance.
        self._forget_contact_evidence(arm)
        self._readonly("pause_open", {"arm": arm})
        self._pending_open.pop(arm, None)

    def _pause_disputed_open(self, arm):
        seat = self._release_supports.get(arm)
        if arm in self._pending_open and seat and seat.needs_tip and seat.pose_issue(
                self._latest_state().arm(arm), self._held_points.get(arm)):
            self._pause_open(arm)

    @staticmethod
    def _pose_changes(spec, wrist):
        return (math.dist(spec["xyz"], wrist.tcp_pos) > 1e-6
                or any(abs(math.remainder(spec[a] - getattr(wrist, a), 360)) > .01
                       for a in ("pitch", "yaw", "roll") if a in spec))

    def _check_release_motion(self, tool, specs, *, preview=False):
        """Keep the working hand still until its measured release stroke is complete."""
        if self._lite_mode:
            return
        guarded = self._release_supports.keys() | (self._pending_open.keys() & self._precision_release_arms)
        for arm in sorted(guarded):
            spec = specs.get(arm, {})
            wrist = self._latest_state().arm(arm)
            # Even wait and observer-only motion replay the controller's setpoint.
            # Cancel a disputed opening before any of them can advance physics.
            if not preview:
                self._pause_disputed_open(arm)
            widening = spec.get("gripper") == self.OPEN and spec.get("opening", 1.) > wrist.gripper
            if not widening and arm not in self._pending_open:
                continue
            moving = ((tool == "home" and (arm in specs or "both" in specs))
                      or (tool == "insert" and arm in specs))
            if "xyz" in spec:
                moving = self._pose_changes(spec, wrist)
            if moving:
                # A staged opening may settle just short of its target. Freeze any
                # residual travel before moving the arm, even inside grip tolerance.
                pending = self._pending_open.get(arm, 1.)
                if not widening and pending < 1. and pending - wrist.gripper <= .03:
                    if not preview:
                        self._pause_open(arm)
                    continue
                message = (f"Keep the {arm} hand still during release. Open in place with "
                           "set_gripper and wait for the measured opening before withdrawing.")
                if preview:
                    return message
                raise ValueError(message)

    @staticmethod
    def _opening_only(spec):
        return {k: spec[k] for k in ("gripper", "opening") if k in spec}

    def _plain_open(self, arm, spec, kwargs, *, live=True):
        """Recognize in-place release without removing the pose from the physical plan."""
        contact = kwargs.get("contact")
        if ("handoff" in kwargs or (isinstance(contact, dict)
                and contact.get("obstacle") in ("left_payload", "right_payload"))):
            return False
        if "xyz" not in spec:
            return True
        # A later waypoint may return to the live pose from a different position.
        if not live or not self._lite_mode or spec.get("gripper") != self.OPEN or "grasp" in spec:
            return False
        if arm not in self._loaded_arms() and (arm, "release") not in self._contact_evidence:
            empty = self._empty_returns.get(arm)
            if not empty or empty.pre is not None or not empty.current(self._latest_state().arm(arm)):
                return False  # A sized pregrasp must retain its approach geometry.
        state = self._latest_state()
        wrist = state.arm(arm)
        if (self._handoff_active(state.step) or spec.get("opening", 1.) <= wrist.gripper
                or self._pose_changes(spec, wrist)):
            return False
        # Near vertical the displayed yaw/roll are simplified. Reissuing them
        # can turn the actual wrist. Allow only the three angles' rounding error.
        from .hosts import robodojo_kinematics as kin

        rotation = kin.rot_from_quat(wrist.eef_quat)
        target, _ = kin.requested_orientation(rotation, spec.get("pitch"), spec.get("yaw"), spec.get("roll"))
        return kin.rotation_error(rotation, target) <= 3 * .005

    def _release_requests(self, tool, specs, kwargs, *, live=True):
        """Use the same actual opening and stroke exemptions in preview and dispatch."""
        widening, checks = set(), {}
        for arm in sorted(self._precision_release_arms):
            spec = specs.get(arm, {})
            if spec.get("gripper") != self.OPEN:
                continue
            # A receiver can back out of a fresh handoff while the giver still holds.
            handoff = getattr(self, "_handoff_contact", None)
            if (tool == "grip" and handoff and arm != handoff[0]
                    and handoff[1] == self._latest_state().step and arm not in self._release_supports):
                continue
            opening = spec.get("opening", 1.)
            if opening <= self._latest_state().arm(arm).gripper:
                continue
            widening.add(arm)
            check = self._grasp_checks.get(arm)
            if (check and check.opening_target == opening and arm not in self._release_supports
                    and self._pending_open.get(arm) == opening):
                continue  # Only an uninterrupted stroke may reuse its previous authorization.
            checks[arm] = self._plain_open(arm, spec, kwargs, live=live)
        return widening, checks

    def _preview_release_issue(self, route, index):
        """A future support check cannot borrow evidence from the current endpoint."""
        if self._lite_mode:
            return
        segment = route[index]
        _, checks = self._release_requests("move_both", segment, segment, live=index == 0)
        for arm, plain_open in checks.items():
            if index:
                # A verified exit can end protection before the final opening.
                # Only execution may retire the live seat from measured progress.
                progress = self._withdrawals.get(arm)
                for prior in route[:index]:
                    if not progress or progress.cleared():
                        break
                    if not prior[arm].get("hold"):
                        progress = progress.advance(prior[arm])
                if progress and progress.cleared():
                    continue
                if progress and progress.previous is not None:
                    return (f"The {arm} hand would still be inside the release clearance. "
                            "Continue the verified straight retreat before opening.")
                return (f"Stop before opening the {arm} hand. Recheck support with "
                        "robo.contact_check at the new endpoint, then preview the opening.")
            issue = self._require_contact_check(arm, "release", plain_open=plain_open, preview=True)
            if issue:
                return issue

    def _stateful(self, tool, kwargs, build, *, milestones=None):
        if self._refresh_after_motion:
            # Even wait or an action on the other hand can replay a setpoint.
            # A failed read must leave the refresh pending and send no action.
            self._latest_state()
            self._refresh_after_motion = False
        specs = kwargs if tool == "move_both" else {kwargs.get("arm"): kwargs}
        targets = self._reconcile_grasp_measurements(specs) if tool in ("move_pose", "move_both") else {}
        entry_starts = {arm: self._latest_state().arm(arm) for arm in targets
                        if "grasp" in specs[arm] and specs[arm].get("path") == "line"
                        and specs[arm].get("gripper") == self.KEEP and "handoff" not in kwargs
                        and arm not in self._loaded_arms()}
        self._check_release_motion(tool, specs)
        sized_open = [arm for arm in self.ARMS if "opening" in specs.get(arm, {})]
        guarded = self._check_precision_strokes(specs)
        advancing = [kwargs["arm"]] if tool == "insert" else []
        if tool in ("move_pose", "move_both"):
            advancing = self._check_insertion_path(specs)
            if tool == "move_both":
                kwargs = self._guard_entry_route([specs])[0]
            else:
                # Match the normalized pair in preview_routes even for single-arm execution.
                side = dict(kwargs)
                arm = side.pop("arm")
                pair = {a: side if a == arm else {"hold": True} for a in self.ARMS}
                if "contact" in side:
                    pair["contact"] = side.pop("contact")
                kwargs = {**kwargs, **self._guard_entry_route([pair])[0][arm]}
        widening, checks = self._release_requests(tool, specs, kwargs)
        in_place = {arm for arm in self.ARMS if "xyz" in specs.get(arm, {})
                    and self._plain_open(arm, specs[arm], kwargs)}
        approved = {}
        for arm, plain_open in checks.items():
            if not self._lite_mode:
                self._require_contact_check(arm, "release", plain_open=plain_open)
            approved[arm] = self._latest_state().arm(arm).gripper

        def motion_record():
            # Plan binding and result construction may themselves log observations.
            return next((r for r in self._ledger.records[call_index:]
                         if r.stateful and r.tool == tool), None)

        edge_options = []

        def update(payload):
            if payload.get("steps_used") == 0:
                # Measurements were reconciled before dispatch. No motion to record.
                if tool == "move_both" and payload.get("blocked"):
                    edge_options.extend(payload.pop("_edge_routes", ()))
                return build(payload)
            for arm, warning in guarded.items():
                if warning:
                    motion_record().summary.setdefault("grasp_warnings", {}).setdefault(arm, warning)
            verified_exits = []
            if payload.get("steps_used", 0):
                self._precision_release_arms.update(advancing)
                self._preapproaches.clear()
                self._reviewed_losses.clear()
            for arm in self.ARMS:
                spec = specs.get(arm, {})
                if arm in in_place:
                    # Record an opening, not a new grasp approach. Keep the measured
                    # partial-stroke origin available for withdrawal as for grip().
                    spec = self._opening_only(spec)
                if (spec.get("gripper") == self.CLOSE or "handoff" in kwargs
                        or (tool in ("home", "insert") and (arm in specs or "both" in specs))):
                    self._empty_returns.pop(arm, None)
                elif spec.get("gripper") == self.OPEN and arm in self._empty_returns:
                    self._track_empty_return(arm, spec, None, not (
                        payload.get("blocked") or payload.get("truncated") or payload.get("ik_error")))
                if "xyz" in spec or (tool == "home" and (arm in specs or "both" in specs)):
                    outcome = payload.get(arm) if tool == "move_both" else payload
                    self._record_grasp_position(arm, targets.get(arm), outcome and outcome.get("reached"))
                    if arm in entry_starts or arm in self._empty_returns:
                        self._track_empty_return(arm, spec, entry_starts.get(arm),
                                                 outcome and outcome.get("reached"))
                seat = self._release_supports.get(arm)
                if seat and seat.guide_rotation is not None:
                    # Do not restore local evidence by returning to an old pose.
                    # The original entrance and all regular checks remain available.
                    if (spec.get("gripper") in (self.OPEN, self.CLOSE)
                            or (tool in ("home", "insert") and (arm in specs or "both" in specs))
                            or ("xyz" in spec and (spec.get("path") != "line" or "grasp" in spec
                                or not seat.at_guide(self._latest_state().arm(arm))))):
                        seat.guide_rotation = None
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
                    elif arm in widening:
                        # An in-place pose can arrive before the commanded finger gap.
                        self._pending_open[arm] = target
                    if arm in sized_open:
                        entry = self._grasp_checks.setdefault(arm, _PrecisionGrasp())
                        if arm in self._positioned and "handoff" not in kwargs and arm not in widening:
                            entry.at_approach = entry.geometry_required = True
                    check = self._grasp_checks.get(arm)
                    if check is not None:
                        check.evidence_epoch = None
                        check.opening_target = spec.get("opening", 1.0)
                        check.retry_on_open = False
                        check.releasing = arm in widening
                if "xyz" in spec and payload.get("steps_used", 0):
                    if "grasp" in spec:
                        entry = self._grasp_checks.setdefault(arm, _PrecisionGrasp())
                        entry.grasp = deepcopy(spec["grasp"])
                        entry.review_requested = False
                        entry.retry_on_open = False
                        entry.local_only = False
                        entry.evidence_epoch = None
                    if arm in self._grasp_checks:
                        entry = self._grasp_checks[arm]
                        approach = kwargs.get(arm, kwargs).get("_approach_grasp")
                        if approach and approach[0] == "waypoint":
                            entry.grasp = None
                            from .entry_view import check_waypoint

                            summary = motion_record().summary
                            hint = check_waypoint(getattr(self._backend, "_capture", None),
                                                  self._last_state, summary, arm, approach[1])
                            if hint:
                                summary.setdefault("entry_view", {})[arm] = hint
                        entry.at_approach = True
                        entry.geometry_required = True
                if (spec.get("gripper") in (self.OPEN, self.CLOSE)
                        or payload.get("blocked") or payload.get("truncated")
                        or payload.get("ik_error") or (kwargs.get("handoff") or {}).get("stage") == "release"):
                    self._held_points.pop(arm, None)
                    self._insert_options.pop(arm, None)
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
                if payload.get("steps_used") and (arm in self._withdrawals or arm in approved):
                    # Home and insert can move this wrist without an xyz field.
                    repositioned = tool in ("home", "insert") and (arm in specs or "both" in specs)
                    summary = motion_record().summary
                    if self._track_withdrawal(arm, spec, summary, approved, repositioned or "handoff" in kwargs):
                        verified_exits.append(arm)
            result = build(payload)
            if payload.get("steps_used", 0) and payload.get("reached", True):
                for arm in guarded:
                    if specs[arm].get("gripper") != self.CLOSE:
                        continue
                    stroke = getattr(result, arm) if isinstance(result, DualMove) else result
                    if getattr(stroke, "holding", None) is True:
                        self._precision_release_arms.add(arm)
                        self._grasp_checks.pop(arm, None)
                    elif (check := self._grasp_checks.get(arm)) is not None:
                        check.evidence_epoch = None
                        check.opening_target = 0.
                        check.retry_on_open = True
            if verified_exits and (record := motion_record()) is not None:
                record.summary["verified_exits"] = verified_exits
            if self._lite_mode and tool == "insert" and before and payload.get("steps_used"):
                from .insert_flow import observe_insert

                # Use the pre-motion load, and include evidence in the live end
                # event as well as the Python return. An actual loss takes priority.
                summary = motion_record().summary
                if kwargs.get("arm") not in (summary.get("grasp_alerts") or {}):
                    if hint := observe_insert(self, before, kwargs):
                        summary["insert_observation"] = hint
                        result["insert_observation"] = deepcopy(hint)
            if (self._lite_mode and before and tool in ("move_pose", "move_both")
                    and (kwargs.get("contact") or kwargs.get("loaded_arms"))
                    and payload.get("steps_used")):
                from .insert_flow import observe_contact_move

                summary = motion_record().summary
                if hint := observe_contact_move(self, before, kwargs, summary):
                    summary["load_motion"] = hint
            if self._lite_mode and before and (self._release_views or any(
                    specs.get(a, {}).get("gripper") == self.OPEN for a in self.ARMS)):
                from .placement import watch_release

                watch_release(self, before, motion_record(), specs)
            return result

        call_index = len(self._ledger)
        before = self._last_state
        try:
            if tool in ("move_pose", "move_both", "grip", "wait") and (loaded := self._loaded_arms()):
                kwargs = {**kwargs, "loaded_arms": sorted(loaded)}
            elif tool == "wait" and self._lite_mode and before is not None:
                # Derive this here, never from a contact exception supplied by the caller.
                released = [a for a in ("left", "right") if self._released_hand(a)]
                if released:
                    kwargs = {**kwargs, "released_arms": released}
            result = super()._stateful(tool, kwargs, update, milestones=milestones)
            summary = motion_record().summary
            for arm in set(summary.get("grasp_alerts") or ()) | set(summary.get("grasp_changes") or ()):
                self._require_tip_recheck(arm)
                self._disputed_holds.add(arm)
                if self._lite_mode:
                    self._precision_release_arms.add(arm)
                self._alignment.pop(arm, None)
                if arm in self._grasp_checks:
                    self._grasp_checks[arm].evidence_epoch = None
        except BaseException as exc:
            if (self._ledger.motion_pause or {}).get("action") == "milestone_assignment":
                raise  # Input rejected before dispatch. The current evidence is still valid.
            record = motion_record()
            # A rejected stroke can create a new camera endpoint without moving.
            # Keep geometry only when both counters agree. Always revoke old checks.
            stationary = (
                isinstance(exc, ToolError) and exc.tool == tool and exc.payload.get("blocked")
                and record is not None and record.env_steps == 0
                and record.summary.get("steps_used") == 0 and "step" in record.summary
                and isinstance(before, State) and isinstance(self._last_state, State)
                and all(before.arm(a) == self._last_state.arm(a) for a in self.ARMS)
                and not (self._truncated or record.summary.get("truncated")
                         or record.summary.get("grasp_alerts") or record.summary.get("grasp_changes"))
            )
            if stationary:
                self._ledger.memory.refusal(record)
                # A zero-step refusal changed neither wrist. Lite can retry a
                # different collision-checked route from the same measured origin.
                if not self._lite_mode:
                    self._withdrawals = {
                        arm: replace(exit_check, needs_support=True)
                        for arm, exit_check in self._withdrawals.items()
                        if arm in approved and exit_check.previous is None
                        and exit_check.push_axis is None
                    }
            else:
                self._withdrawals.clear()
                # An unexplained change in aperture must not look like the
                # intentional removal of a tip after an approved partial release.
                for arm in self._release_supports.keys() & self._held_points.keys():
                    self._require_tip_recheck(arm)
                self._held_points.clear()
                self._insert_options.clear()
                self._alignment.clear()
                self._pair_references.clear()
                self._observation_history.clear()
            self._contact_evidence.clear()
            if not stationary or not self._lite_mode:
                self._empty_returns.clear()
            else:
                self._empty_returns = {a: path for a, path in self._empty_returns.items() if path.pre is None}
            self._reviewed_losses.clear()
            # A failed backend reply may follow partial motion with no new endpoint.
            if record is not None and record.env_steps != 0:
                for seat in self._release_supports.values():
                    seat.guide_rotation = None
                self._last_state = None
                self._refresh_after_motion = True
                self._preapproaches.clear()
                self._precision_release_arms.update(advancing)
                self._precision_release_arms.update(guarded)
                for arm in self.ARMS:
                    spec = specs.get(arm, {})
                    if "xyz" in spec:
                        self._positioned[arm] = None
                    if ("grasp" in spec or arm in sized_open
                            or (arm in self._grasp_checks and spec.get("gripper") == self.OPEN)):
                        # The arm may have entered the grasp even if its reply was lost.
                        # Do not grant a close based on the commanded pose.
                        self._grasp_checks[arm] = _PrecisionGrasp(
                            at_approach=True, geometry_required=True, opening_target=spec.get("opening"))
                    elif arm in self._grasp_checks and "xyz" in spec:
                        self._grasp_checks[arm].at_approach = True
                        self._grasp_checks[arm].geometry_required = True
                        self._grasp_checks[arm].grasp = None
            for check in self._grasp_checks.values():
                check.evidence_epoch = None
            raise

        # A preceding approach can finish inside motion tolerance yet stop
        # short of the edge. Probe only after committing that exact refusal.
        if (edge_options and (pause := self._ledger.motion_pause)
                and pause["action"] == tool and pause["step"] == summary.get("step")
                and pause["reason"] == summary.get("reason") and motion_record().env_steps == 0
                and not self._truncated and not summary.get("grasp_alerts") and not summary.get("grasp_changes")):
            try:
                self._preview_edge_setup(kwargs, edge_options, pause=pause)
            except ToolError:
                # The failed optional preview has its own ledger entry. Keep
                # the original zero-step result and its motion pause intact.
                pass
        return result

    def _check_insert_views(self, cameras, step):
        if type(step) is not int or step != self.state().step:
            raise ValueError("Mark the features in images from the current numbered endpoint")
        for camera in cameras:
            self._shown_camera(camera, step, None)

    def _forget_contact_evidence(self, arm):
        self._contact_evidence.pop((arm, "insert"), None)
        self._contact_evidence.pop((arm, "release"), None)

    def _clear_entry_guide(self, arm):
        guide = self._ledger.contact_guide
        if guide and guide[1] == arm:
            self._ledger.contact_guide = None

    def _forget_observations(self, arm):
        self._pair_references.pop(arm, None)
        self._observation_history.clear("left" if arm == "right" else "right")

    def _require_tip_recheck(self, arm):
        self._clear_entry_guide(arm)
        self._withdrawals.pop(arm, None)
        self._changed_insert.pop(arm, None)
        self._seat_probes.pop(arm, None)
        self._forget_contact_evidence(arm)
        if arm in self._held_points:
            self._held_points[arm].recheck = True
        # The release may span several gripper commands. It outlives the registration.
        if arm in self._release_supports:
            self._release_supports[arm].needs_tip = True
            self._release_supports[arm].guide_rotation = None

    def _invalidate_tip(self, arm):
        self._insert_options.pop(arm, None)
        self._require_tip_recheck(arm)
        self._held_points.pop(arm, None)
        self._alignment.pop(arm, None)
        self._forget_observations(arm)
        self._slipped_grasps.add(arm)

    def held_tip(self, arm, views=None, *, step=None, clear=False, required_pairs=None,
                 feature=None) -> dict:
        """After a confirmed rigid grasp, register one visible leading point using
        {camera: original (row,col)} from two or more views at this numbered step.
        For multiple mating features, list their distinct labels in required_pairs.
        Register the tip of the first pair. Its entrance is the insert target.
        A full opening or transfer release ends the registration. Without views, predict the tip
        after moving/turning. On slip use clear=True, then remeasure the same tip
        in two current views once the grasp is stable.

        In Lite, use feature='edge' with views for a different physical point on
        the same stationary grasp before insertion. Select that feature again
        without views at this endpoint. The default name is 'tip'. Each choice
        needs its own contact check. Do not change names to resolve a slip.
        """
        arm = _arm(arm)
        search = self._ledger.preview_search
        if (search and search.fit_draft and search.fit_draft["arm"] == arm
                and (views is not None or clear or feature is not None or required_pairs is not None)):
            # A new reference (even a failed remeasurement) supersedes a queued
            # correction. Reading the current reference does not change it.
            search.fit_draft = None
        try:
            if not clear and self._visual_marks.is_row(views):
                current = self.state().step
                try:
                    views = self._visual_marks.read(views, current, step, "tip")
                except ValueError as exc:
                    return dict(status="unknown", reason=str(exc))
                step = current
            if feature is not None:
                if (not self._lite_mode or not isinstance(feature, str)
                        or not 0 < len(feature.strip()) <= 64 or "/" in feature
                        or required_pairs is not None or clear):
                    raise ValueError("Use a short feature name for one Lite tip without clear")
                feature = feature.strip()
            result = self._held_tip(arm, views, step, clear, required_pairs, feature)
            if result.get("status") == "unknown" and self._lite_mode:
                active = self._held_points.get(arm)
                if (active and active.recheck) or arm in self._slipped_grasps:
                    self._ledger.memory.forget_tip_features(arm)
            return result
        finally:
            # A later correct remeasurement cannot revive an interrupted command.
            self._pause_disputed_open(arm)

    def _held_tip(self, arm, views, step, clear, required_pairs, feature=None):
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
            if self._released_hand(arm):
                return dict(status="cleared")
            # An approved partial opening already discarded the tip. Lite accepts
            # cleanup of the absent tip and the payload in either order.
            # Once retreat starts, a fresh dispute still cancels its authority.
            exit_check = self._withdrawals.get(arm)
            seat = self._release_supports.get(arm)
            check = self._grasp_checks.get(arm)
            # A small but measured widening can discard the tip without proving
            # separation. Cleaning it up never creates withdrawal permission.
            partial = (self._lite_mode and check and check.releasing and seat
                       and self._latest_state().arm(arm).gripper > seat.opening)
            retained = (exit_check and exit_check.near_face is not None
                        and exit_check.push_axis is None and exit_check.previous is None)
            if (views is None and arm not in self._held_points and arm not in self._supporting
                    and seat and not seat.needs_tip and (partial or retained)):
                self._ledger.memory.tip_cleanup(arm, retained=exit_check is not None)
                return dict(status="cleared")
            # A reference chosen and abandoned on the very same image, before
            # any stroke, has not slipped. Drop the binding, not the observation.
            if (views is None and arm in self._held_points
                    and insert_options.can_switch(self, arm)):
                choices = insert_options.options(self, arm, self._latest_state())
                choices.select(None)
                self._held_points.pop(arm)
                self._forget_contact_evidence(arm)
                self._clear_entry_guide(arm)
                self._changed_insert.pop(arm, None)
                self._ledger.memory.tip_features(arm, choices)
                return dict(status="cleared", scope="draft",
                            next="Check the new entry before motion.")
            self._invalidate_tip(arm)
            self._ledger.memory.tip_cleanup(arm, retained=False)
            return dict(status="cleared")
        state = self.state()
        wrist = state.arm(arm)
        record = self._held_points.get(arm)
        if record and abs(wrist.gripper - record.opening) > .05:
            self._invalidate_tip(arm)
            return dict(status="unknown", reason="Jaw opening changed; confirm and remeasure the tip")
        choices = None
        switching = False
        if self._lite_mode and not labels and (views is not None or feature is not None):
            choices = insert_options.options(self, arm, state)
            current = choices.active or (record.feature if record else None)
            name = feature or current or "tip"
            switching = feature is not None and feature != current
            if feature is not None and views is None and step not in (None, state.step):
                return dict(status="unknown", reason="Use the current endpoint for this feature")
            if switching:
                if not insert_options.can_switch(self, arm):
                    return dict(status="unknown", reason="Recheck the current grasp and tip first")
                record = choices.points.get(name)
                if views is None and (not record or record.recheck):
                    return dict(status="unknown", reason="Measure this point in two current views")
            elif views is not None and record is None:
                record = choices.points.get(name)
        elif feature is not None:
            return dict(status="unknown", reason="Keep all registered mating pairs together")
        if views is not None:
            if isinstance(views, dict):
                observed = {k: v for k, v in views.items() if not self._projections.copied(k, v)}
                if len(observed) < len(views) and len(observed) < 2:
                    return dict(status="unknown", provenance="projection",
                                reason="A projected tip cannot verify a grasp. Register a visible "
                                       "tip in two images, or query held_tip without views. "
                                       "For a single inferred point, use tip_offset for direct "
                                       "preview and contact_check the visible entry before motion.")
                views = observed
            if not switching:
                self._require_tip_recheck(arm)
            if not isinstance(views, dict):
                return dict(status="unknown", reason="Use views={camera: (row, col), ...} "
                            f"from at least two cameras at step={state.step}.")
            if type(step) is not int:
                issue = "Missing step." if step is None else "Step must be an integer."
                return dict(status="unknown", reason=f"{issue} If these marks are from the current "
                            f"images (step={state.step}), retry with step=robo.state().step.")
            if step != state.step:
                return dict(status="unknown", reason=f"Step {step} is not current. Mark the tip again "
                            f"in two images from step={state.step} and pass that step.")
            if len(views) < 2:
                return dict(status="unknown", reason=f"Mark the same visible tip in at least two "
                            f"distinct cameras at step={state.step}.")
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
                        hint = {}
                        if choices and step == record.step and not seat:
                            hint["next"] = ("Recheck the original tip first. For a new point "
                                            "use held_tip with feature='other' and two views.")
                        return dict(status="unknown", step=step, delta_m=max(displacement, drift),
                                    position_error_m=error, reason="Tip shift unconfirmed. "
                                    "Hold the grasp and remeasure from better separated views.",
                                    **hint)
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
            self._fit_grasps.add(arm)
            check = self._grasp_checks.get(arm)
            if check and check.retry_on_open:
                self._precision_release_arms.add(arm)
        if record is None:
            return dict(status="unknown", reason="Register the visible reference tip with held_tip "
                        "in two current views after confirming the grasp")
        if record.recheck:
            return dict(status="unknown", reason="Remeasure the tip in two clear current views")
        if choices:
            if switching:
                self._clear_entry_guide(arm)
                self._forget_contact_evidence(arm)
                self._changed_insert.pop(arm, None)
                choices.select(name)
                self._held_points[arm] = record
            if views is not None or switching:
                record.feature = choices.active = name
                choices.points[name] = record
                self._ledger.memory.tip_features(arm, choices)
        result = record.predict(wrist, state.step)
        if feature is not None:
            result["feature"] = feature
        if views is not None:
            result["status"] = "measured"
        return result

    def _handoff_active(self, step):
        return any(marker and marker[1] == step for marker in (
            getattr(self, "_handoff_contact", None), getattr(self, "_handoff_release", None)))

    def _flat_support_allowed(self, arm, step):
        """A fit or a handoff cannot use the flat placement shortcut."""
        fits = (
            self._fit_grasps, self._held_points, self._insert_pairs, self._insert_corridors,
            self._alignment, self._pair_references, self._release_supports, self._slipped_grasps,
        )
        if any(arm in active for active in fits):
            return False
        return not self._handoff_active(step)

    def _check_entry_evidence(self, arm, evidence, state, corridor=None):
        corridor = corridor or self._insert_corridors[arm]
        labels = self._insert_pairs.get(arm, ())
        seat = self._release_supports.get(arm) if arm not in self._held_points else None
        if self._lite_mode:
            self._clear_entry_guide(arm)
            evidence = replace(evidence, guide={"diagnose": True})
        issue = evidence.check_entries(corridor, labels, self._pair_references.get(arm),
                                       seat=seat, wrist=state.arm(arm))
        if self._lite_mode and issue and "entry" in evidence.guide:
            guide = evidence.guide
            guide["diagnosis"] = evidence.entry_diagnosis(corridor)
            if not labels and evidence.sources:
                choices = insert_options.options(self, arm, state)
                if choices.repeated_miss(evidence, corridor.request):
                    guide["diagnosis"] += " Same pixels and entry. Relabeling adds no evidence."
            anchors = [state.arm(arm).tcp_pos]
            if tip := self._held_points.get(arm):
                anchors.append(tip.predict(state.arm(arm), state.step)["xyz"])
            self._ledger.contact_guide = (state.step, arm, guide, anchors)
            issue += ". " + guide["diagnosis"]
        return issue

    @motion_command
    def contact_check(self, arm, purpose, *, step=None, camera=None, edges=None,
                      flat_support=False) -> dict:
        """Verify visible contacts for 'release' or 'insert' at the current step.
        Use the head and working wrist first. camera is one delivered camera name
        or a mapping from each edge name to its camera. edges maps the same names
        to original (row, col) pixels. Include every registered mating pair.
        On a clear flat support, use flat_support=True and mark at least two
        separate support edges including the far edge, then open in place.
        Lite reports visual evidence separately from permission to move.
        """
        arm = _arm(arm)
        if purpose not in ("release", "insert"):
            raise ValueError("purpose must be 'release' or 'insert'")
        state = self.state()
        self._clear_entry_guide(arm)
        if purpose == "release" and self._released_hand(arm):
            return dict(status="uncertain", arm=arm, purpose=purpose, step=state.step,
                        contact_verified=False, seating_confirmed=None,
                        reason="Already released. Inspect the object's support independently.")
        optional = purpose == "release" and self._lite_mode
        try:
            return self._review_contacts(
                arm, purpose, state, step, camera, edges, flat_support, optional)
        except ContactEvidenceRequired as exc:
            if not self._lite_mode:
                raise
            # Missing pixels must not become authorization, or a permanent
            # requirement to reconstruct an earlier view of a released part.
            return dict(status="uncertain", arm=arm, purpose=purpose, step=state.step,
                        contact_verified=False, seating_confirmed=None, reason=exc.reason)

    def _review_contacts(self, arm, purpose, state, step, camera, edges, flat_support, optional):
        import numpy as np

        from .contact_evidence import ContactWitness

        self._contact_evidence[arm, purpose] = None
        if purpose == "release":
            if not optional:
                self._precision_release_arms.add(arm)
            # During a measured retreat the old contact is no longer reachable.
            # No new mark can substitute for the remaining travel.
            if not optional and (progress := self._withdrawal_progress_mm(arm, state)):
                raise ContactEvidenceRequired(arm, purpose, state.step, "", withdrawal_mm=progress)
        # Rechecking in place suspends use of the origin. A missing label need
        # not erase the stroke, and a later invalidation must never be undone.
        withdrawal = self._withdrawals.get(arm)
        if withdrawal and not optional and not (self._lite_mode and purpose == "insert"):
            if purpose != "release" or withdrawal.previous or withdrawal.push_axis is not None:
                del self._withdrawals[arm]
                withdrawal = None
            else:
                withdrawal = self._withdrawals[arm] = replace(withdrawal, needs_support=True)
        flat_allowed = purpose == "release" and self._flat_support_allowed(arm, state.step)

        def refuse(reason, *, argument_error=False):
            if purpose == "release" and (not optional or arm in self._pending_open):
                self._pause_open(arm)
            raise ContactEvidenceRequired(arm, purpose, state.step, reason,
                                          argument_error=argument_error, flat_allowed=flat_allowed)

        if self._visual_marks.is_row(edges):
            try:
                edges, source = self._visual_marks.read(edges, state.step, step, "contact")
            except ValueError as exc:
                refuse(str(exc))
            if camera is not None and camera != source:
                refuse("Camera does not match the selected marks.")
            camera, step = source, state.step
        if type(flat_support) is not bool:
            refuse("flat_support must be True or False", argument_error=True)
        if flat_support and not flat_allowed:
            refuse("Flat support cannot verify a precision fit or handoff. Mark all required contacts")
        if purpose == "insert":
            self._fit_grasps.add(arm)
        if step is None and camera is None and edges is None and not flat_support:
            if optional:
                refuse("No contact marks supplied")
            if purpose == "release":
                self._pause_open(arm)
            return dict(status="awaiting_evidence", arm=arm, purpose=purpose, step=state.step,
                        contact_verified=False, seating_confirmed=None,
                        next="Mark the visible contact edges in current views and repeat contact_check.")
        if type(step) is not int or step != state.step:
            refuse("Use the current numbered action step")
        if (not isinstance(edges, dict) or not edges
                or any(not isinstance(k, str) or not k.strip() for k in edges)):
            refuse("Mark each visible contact edge by name and original (row, col)",
                   argument_error=True)
        sources = dict(camera) if isinstance(camera, dict) else dict.fromkeys(edges, camera)
        if (sources.keys() != edges.keys()
                or any(not isinstance(cam, str) or cam not in self.CAMERAS for cam in sources.values())):
            refuse("Use a camera name or map every edge name to its camera", argument_error=True)
        # Retain the original single observing-wrist check. A new flat support
        # judged from the head or carrying wrist needs the full footprint check.
        if flat_allowed and not flat_support and any(
                cam in ("cam_head", f"cam_{arm}_wrist") for cam in sources.values()):
            refuse("For an ordinary placement mark the support edges with flat_support=True")
        if flat_support:
            names = {" ".join(k.split()).casefold() for k in edges}
            if len(names) < 2 or len(names) != len(edges):
                refuse("Mark at least two distinct visible support edges, including the far edge")
        required = self._insert_pairs.get(arm, ())
        if missing := set(required).difference(edges):
            refuse(f"Missing registered contacts: {', '.join(sorted(missing))}")
        anchors = [state.arm(arm).tcp_pos]
        if arm in self._held_points:
            tip = self.held_tip(arm)
            if "xyz" in tip:
                anchors.append(tip["xyz"])
        views, shapes, images = {}, {}, {}
        for cam in dict.fromkeys(sources.values()):
            try:
                # Only pixels delivered for this endpoint may authorize contact.
                images[cam] = self.image(cam, step=step)
                height, width = shapes[cam] = images[cam].shape[:2]
            except (ValueError, OSError) as exc:
                refuse(str(exc))
            view = views[cam] = self._view(cam, step)
            rows, cols, depths = view.project(np.asarray(anchors))
            if not np.any((depths > 0) & (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)):
                if len(anchors) == 1:
                    refuse(f"Working TCP is outside the observer image ({cam}). "
                           "No current registered tip projection is available")
                refuse(f"Working TCP and registered tip are outside the observer image ({cam})")
        marks = {}
        for label, rc in edges.items():
            cam = sources[label]
            try:
                point = np.asarray(rc)
            except (TypeError, ValueError):
                refuse("Use finite (row, col) pixels within the original image",
                       argument_error=True)
            if (point.shape != (2,) or point.dtype.kind not in "iuf" or not np.isfinite(point).all()
                    or np.any(point < 0) or np.any(point >= shapes[cam])):
                refuse("Use finite (row, col) pixels within the original image",
                       argument_error=True)
            if any(sources[other] == cam and np.max(np.abs(point - pixel)) <= 4.
                   for other, pixel in marks.items()):
                refuse("Mark the distinct contacts separately")
            if self._projections.copied(cam, point):
                refuse("Use a visible contact edge in the image, not a copied projection")
            marks[label] = tuple(float(v) for v in point)
        by_label = {label: views[cam] for label, cam in sources.items()}
        witness = ContactWitness(step, self._grasp_epoch(), by_label, marks, flat_support=flat_support,
                                 sources=dict(sources),
                                 guide={} if self._ledger.current_cell is not None else None)
        corridor = self._insert_corridors.get(arm)
        seated = self._release_supports.get(arm) if purpose == "release" else None
        if self._lite_mode and purpose == "insert" and not required:
            choices = insert_options.options(self, arm, state)
            corridor = choices.preview or (None if choices.detached else corridor)
        supports = required if purpose == "release" else ()
        if purpose == "insert" and corridor is not None:
            issue = self._check_entry_evidence(arm, witness, state, corridor)
            if self._lite_mode and not required:
                witness.path = corridor.request
        elif seated:
            issue = seated.check(witness, supports, state.arm(arm), self._held_points.get(arm))
        else:
            payload = self.scene()["payloads"].get(arm)
            issue = witness.check_region(state.arm(arm), anchors, payload, required=supports)
            if issue and flat_support and payload and "axes" not in payload:
                issue += (". Check the load frame before remarking. payload uses TCP-local size and offset. "
                          f"For a measured current world box use robo.payload_world('{arm}', center, size, margin) "
                          "in metres. Verify real support, not the hand or a projection")
        if issue:
            if witness.guide:
                # New marks cannot repair an invalid seat. Show the blocking cause instead.
                if seated and (reason := seated.pose_issue(state.arm(arm), self._held_points.get(arm))):
                    refuse(reason)
                self._ledger.contact_guide = (step, arm, witness.guide, anchors)
            refuse(issue)
        witness.guide = None
        if purpose == "release":
            # Even the first observation can contradict the proposed release.
            self._precision_release_arms.add(arm)
        seat = None
        if purpose == "insert":
            self._changed_insert.pop(arm, None)
            self._seat_probes.pop(arm, None)
        elif (self._lite_mode and not flat_support and (seated or corridor or arm in self._fit_grasps)
              and not self._handoff_active(step)):
            from .seat_review import review_seat

            # Compare frames only across an approved in-place partial opening.
            previous = self._seat_probes.pop(arm, None)
            unloaded = withdrawal and arm not in self._pending_open
            if seated:
                payload = self.scene()["payloads"].get(arm) if "load" in sources else None
            seat, probe = review_seat(witness, state.arm(arm), sources, images, seated, corridor,
                                      previous if unloaded else None, measured=self._joint_feedback,
                                      anchors=anchors, payload=payload)
            # Re-labelling an unchanged image cannot undo an observed shift.
            dispute = self._seat_disputes.pop(arm, None)
            if dispute and dispute[0] == witness.epoch:
                seat = dispute[1]
            if seat["status"] == "contradicted":
                self._withdrawals.pop(arm, None)
                self._seat_disputes[arm] = (witness.epoch, seat.copy())
            elif probe is not None:
                self._seat_probes[arm] = probe
        if not seat or seat["status"] != "contradicted":
            self._contact_evidence[arm, purpose] = witness
            # A valid mark is not proof of separation. Preserve the original
            # reference; only measured travel beyond the payload can finish it.
            if withdrawal and purpose == "release":
                withdrawal.needs_support = False
        args = dict(arm=arm, purpose=purpose, step=step,
                    camera=sources if isinstance(camera, dict) else camera, edges=marks)
        if flat_support:
            args["flat_support"] = True
        record = self._ledger.open("contact_check", args, stateful=False)
        record.ok = True
        # Marks can match the contact region even if the fit moves under load.
        # Only the seat review can resolve stability during partial unloading.
        record.summary = dict(status="ready", arm=arm, purpose=purpose, step=step,
                              contact_verified=True, seating_confirmed=None)
        if self._lite_mode and purpose == "insert" and not required:
            record.summary["scope"] = "entry" if corridor else "region_only"
            if not corridor:
                record.summary["next"] = "Preview insert to check these marks against your entry."
        if seat:
            record.summary["seat"] = seat
            if seat["status"] == "contradicted":
                record.summary.update(status="needs_verification", seating_confirmed=False,
                                      reason=seat["reason"])
            elif seat["status"] == "confirmed":
                record.summary["seating_confirmed"] = True
        elif flat_support:
            record.summary["next"] = "For a fit, verify alignment and seating depth separately."
        self._ledger.commit(record)
        return deepcopy(record.summary)

    def _require_contact_check(self, arm, purpose, *, plain_open=True, preview=False,
                               required_action=None, insert_feedback=None, candidate=None):
        state = self._latest_state() if preview else self.state()
        step = state.step
        evidence = self._contact_evidence.get((arm, purpose))
        labels = self._insert_pairs.get(arm, ())
        flat_allowed = purpose == "release" and plain_open and self._flat_support_allowed(arm, step)
        issue = None
        withdrawal_mm = None
        change = self._changed_insert.get(arm) if purpose == "insert" else None
        if change and change[:2] != (step, self._grasp_epoch()):
            change = None
        corridor = candidate or self._insert_corridors.get(arm)
        if (not evidence or (evidence.step, evidence.epoch) != (step, self._grasp_epoch())
                or not set(labels).issubset(evidence.marks)):
            issue = "Current contact evidence required"
            if change:
                issue += ". " + change[2]
            # An unfinished exit needs actual separation before further opening.
            if purpose == "release" and plain_open:
                withdrawal_mm = self._withdrawal_progress_mm(arm, state)
        elif evidence.flat_support:
            # Even without motion a new insertion preview or payload edit can
            # change what these marks would authorize.
            if not flat_allowed:
                issue = "Flat support only permits opening in place, outside a precision fit or handoff"
            else:
                wrist = state.arm(arm)
                payload = self.scene()["payloads"].get(arm)
                issue = evidence.check_region(wrist, [wrist.tcp_pos], payload)
        elif purpose == "insert" and corridor:
            if candidate:
                self._clear_entry_guide(arm)
            if preview and evidence.guide is not None:
                evidence = replace(evidence, guide=dict(evidence.guide))
            bound = evidence.path
            if (candidate and bound and not bound.same_geometry(candidate.request)
                    and not insert_options.can_recheck_depth(
                        self, arm, state.arm(arm), bound, candidate.request)):
                from .seat_review import changed_plan

                notice = changed_plan(bound, candidate.request, measured=False)
                change = (step, self._grasp_epoch(), notice, bound.depth)
                issue = "Current contact evidence required. " + notice
            else:
                issue = self._check_entry_evidence(arm, evidence, state, corridor)
                if not issue and candidate and bound is None:
                    evidence.path = candidate.request
        elif purpose == "release" and arm in self._release_supports:
            seat = self._release_supports[arm]
            if preview:
                seat = replace(seat)  # A successful check clears needs_tip on its receiver.
            issue = seat.check(evidence, labels, state.arm(arm), self._held_points.get(arm))
        if issue:
            if required_action:
                issue = f"{required_action}. {issue}"
            error = ContactEvidenceRequired(arm, purpose, step, issue, flat_allowed=flat_allowed,
                                            withdrawal_mm=withdrawal_mm)
            if purpose == "insert" and not required_action:
                recovery = dict(action="contact_check", arm=arm, purpose=purpose, step=step,
                                then="If ready, keep the previewed insertion plan unchanged.")
                if corridor:
                    recovery["new_total_depth_m"] = corridor.request.depth
                if change:
                    recovery["previous_total_depth_m"] = change[3]
                error.recovery = recovery
                error.action_allowed = False
                if insert_feedback is not None:
                    insert_feedback.update(action_allowed=False, recovery=recovery)
            if preview:
                # Leaving an old seat precludes release, not a fresh insertion.
                seat = self._release_supports.get(arm) if purpose == "release" else None
                if seat and withdrawal_mm is None:
                    pose_issue = seat.pose_issue(state.arm(arm), self._held_points.get(arm))
                    if pose_issue:
                        return f"{arm} release blocked. {pose_issue}."
                return str(error)
            if purpose == "release":
                self._pause_open(arm)
            elif not candidate:
                self._forget_contact_evidence(arm)
            raise error

    def contact_view(self, arm, tip_xyz, surface_xyz, *, also_frame=(), reference="cam_head",
                     direction=None, tolerance=None, axial_tolerance=None,
                     pixel_error_px=2.) -> dict:
        """Plan a free-wrist view of the contact and any additional world landmarks.
        Use an empty, unassigned hand only for a hidden precision contact.
        Both cameras must frame all points. A feasible
        path with insufficient precision returns diagnostics without move_both.
        Check actual visibility after moving. Projection cannot resolve occlusion.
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
        loaded = arm in self._loaded_arms()
        payloads = {} if loaded else self.scene()["payloads"]
        if loaded or arm in payloads:
            return dict(feasible=False, precision_ok=False,
                        reason="Observer hand is supporting a load. Keep its pose and use current views.")
        if _camera(reference, self.CAMERAS) == f"cam_{arm}_wrist":
            raise ValueError("Use a distinct stationary reference camera")
        points = [_floats(p, 3, "world point") for p in (tip_xyz, surface_xyz)]
        # A nested pair has the same two adjacent landmarks as the flat form.
        # Never flatten arbitrary dimensions or pair a stray point with the next tip.
        for item in also_frame:
            if np.shape(item) == (2, 3):
                if len(points) % 2:
                    raise ValueError("Finish the previous feature pair before adding a nested pair")
                points.extend(_floats(p, 3, "world point") for p in item)
            else:
                points.append(_floats(item, 3, "world point"))
        points = np.asarray(points)
        return observer_pose(self, arm, points, reference, direction=direction, tolerance=tolerance,
                             axial_tolerance=axial_tolerance, pixel_error_px=pixel_error_px,
                             history=self._observation_history, payloads=payloads)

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
            **({"extrinsic_direction": "camera_to_world"} if getattr(self, "_lite_mode", False) else {}),
            "extrinsic_matrix": [[float(v) for v in row] for row in view.pose],
        }

    def _view(self, camera, step):
        from .hosts import robodojo_sight as sight

        camera = _camera(camera, self.CAMERAS)
        if camera == "cam_head":
            return sight.head_view()
        if getattr(self, "_stop_reason", None) is not None or getattr(self, "_truncated", False) or getattr(self, "_done", False):
            self._guard()
        # Cache only immutable recorded views, never the relative alias -1.
        # A pending observation after an interrupted motion must be captured first.
        step = int(step)
        views = getattr(self, "_wrist_views", None)
        resolve = getattr(getattr(self, "_backend", None), "view_index", None)
        idx = resolve(step) if callable(resolve) else (step if step >= 0 else None)
        if views and idx is not None and (step != -1 or getattr(self._last_state, "step", None) == idx):
            view = views.get((camera, idx))
            if view is not None:
                return view
        state = self.state(step)
        arm = state.arm("left" if camera == "cam_left_wrist" else "right")
        view = sight.wrist_view([*arm.eef_pos, *arm.eef_quat])
        if views is not None and getattr(state, "step", -1) >= 0:
            if len(views) >= 64:
                views.pop(next(iter(views)))
            views[camera, state.step] = view
        return view

    def project(self, xyz, camera="cam_head", *, step=-1) -> np.ndarray:
        """World metres to original (row, col) pixels. Accepts one point or an N×3 batch.
        Returns a NumPy array. Off-screen coordinates are unclipped. Use the matching
        action endpoint for wrist views (0 opening, -1 latest) in all geometry calls.
        """
        from . import geometry

        view = self._view(camera, step)
        if self._lite_mode:
            rc = self._visual_marks.solve(self._ledger, "project", [(camera, step, view)],
                                          (xyz,), lambda: geometry.project(view, xyz))
        else:
            rc = geometry.project(view, xyz)
        if self._ledger.current_cell is not None:
            self._projections.remember(camera, rc)
        return rc

    def intersect_plane(self, rc, z=None, camera="cam_head", *, step=-1, point=None, normal=None) -> np.ndarray:
        """Original (row, col) or N×2 pixels in one call to world xyz on a shared plane.
        Supply z in metres or
        point and normal for a tilted plane. Parallel or backward hits raise ValueError.
        """
        from . import geometry

        view = self._view(camera, step)
        if self._lite_mode:
            result = self._visual_marks.solve(
                self._ledger, "intersect_plane", [(camera, step, view)], (rc, z, point, normal),
                lambda: geometry.intersect_plane(view, rc, z, point, normal))
            self._visual_marks.planar_samples(self._ledger, rc, z, camera, step)
            return result
        return geometry.intersect_plane(view, rc, z, point, normal)

    def triangulate(self, observations) -> dict:
        """Match the same stationary point(s) across [(camera, rc[, step]), ...].
        rc is (row, col) or matching N×2 rows per view. Returns xyz, error_px per
        view, angle_deg (best ray separation) and consistent. Check correspondence
        visually. Consistent means separation ≥5° and every error ≤5 px.
        Below 1° the geometry is too weak and raises ValueError.
        """
        from . import geometry

        copied, cameras = [], []

        def observation(camera, rc, step=-1):
            if self._projections.copied(camera, rc):
                copied.append(camera)
            view = self._view(camera, step)
            cameras.append((camera, step, view))
            return view, rc

        points = [observation(*item) for item in observations]
        if self._lite_mode:
            fit = self._visual_marks.solve(
                self._ledger, "triangulate", cameras, [rc for _, rc in points],
                lambda: geometry.triangulate(points, precision=True))
        else:
            fit = geometry.triangulate(points)
        if copied:
            fit.update(provenance="projection", projected_views=copied)
        elif self._lite_mode:
            memory = self._ledger.memory
            self._visual_marks.precision(self._ledger.current_cell, cameras, fit, memory.step)
            memory.height_evidence.triangulated(fit, cameras, memory.step)
            search = self._ledger.preview_search
            if not search or len(search.fit_points) >= 3:
                return fit
            import numpy as np

            # Only a cue that a set of features is available. Their roles are unknown.
            current = memory.step
            if any(step in (-1, current) for _, step, _ in cameras):
                xyz = np.asarray(fit["xyz"]).reshape(-1, 3)
                good = np.asarray(fit["consistent"]).reshape(-1)
                for point in xyz[good]:
                    search.fit_points.add(tuple(point.round(6)))
                    if len(search.fit_points) >= 3:
                        break
        return fit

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
                                   axial_tolerance=axial_tolerance, refine=refine, for_review=True)
        if self._lite_mode:
            self._visual_marks.save(result, views, error=pixel_error_px)
        if result.get("provenance") != "projection" and "precision_ok" in result and (
                not result["precision_ok"] or result["alignment"] in ("unknown", "uncertain")):
            for observer in self.ARMS:
                if f"cam_{observer}_wrist" in views and observer not in self._loaded_arms():
                    self._record_failed_view(observer, result, direction)
        return result

    def _measure_gap(self, views, direction, *, step, pixel_error_px, tolerance, axial_tolerance,
                     refine, previous=None, for_review=False):
        import numpy as np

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
            axial_tolerance=axial_tolerance, projections=self._projections,
            image_for=(lambda name: self.image(name, step=step)) if refine else None,
        )
        refined_rc = result.pop("_refined_rc", {})
        result["step"] = current
        if previous is not None:
            # Resolve the earlier measurement from this episode, even if the actor edited its copy.
            index = previous.get("measurement_id") if isinstance(previous, dict) else None
            records = self._ledger.records
            prior = records[index] if type(index) is int and 0 <= index < len(records) else None
            baseline = prior.summary if prior and prior.ok and prior.tool == "approach_gap" else None
            result["travel"] = geometry.landmark_travel(baseline, result)
        # An insert probe is captured before pair identity and slip checks. Only
        # standalone measurements may be reused for independent verification.
        evidence = {"step": step}
        if for_review:
            if self._lite_mode:
                evidence["goal_id"] = self._ledger.memory.active_goal
            evidence["requested_pixel_error_px"] = float(pixel_error_px)
            if "direction" not in result:
                axis = np.asarray(direction, dtype=float)
                evidence["direction"] = (axis / np.linalg.norm(axis)).tolist()
            # A new camera may contradict the original pair before a joint fit
            # exists. Preserve every valid input mark, even on unknown results.
            evidence["marks_rc"] = refined_rc
            for name, (view, marks) in observations.items():
                if name in refined_rc or name in result.get("projected_views", ()):
                    continue
                try:
                    rc = np.asarray(marks, dtype=float)
                except (TypeError, ValueError, OverflowError):
                    continue
                if rc.shape == (2, 2) and np.all((rc >= 0) & (rc < getattr(view, "shape", np.inf))):
                    evidence["marks_rc"][name] = rc.tolist()
        else:
            evidence["source"] = "insert"
        if result.get("provenance") == "projection":
            evidence["source"] = "projection"
        record = self._ledger.open("approach_gap", evidence, stateful=False)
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
        result = geometry.check_projection(view, xyz, observed, image)
        if self._ledger.current_cell is not None:
            self._projections.remember(camera, result["rc"])
        return result

    def edges(self, roi=None, camera="cam_head", *, step=-1, direction="any",
              limit=8, overlay=True) -> dict:
        """Find numbered straight edges on a delivered RGB endpoint. No scene changes.

        Use roi=(x0,y0,x1,y1), end exclusive, or the full image. direction is
        any, vertical or horizontal in the image. Returns up to 12 candidates
        with id, original (row,col) endpoints rc, length_px, support, fit residual
        and polarity across increasing column (vertical) or row (horizontal).
        Inspect the overlay before choosing inner vs outer edges or rejecting
        shadows. IDs are valid for the last 16 nonempty detections at most.
        """
        return self._features.detect(self, "edge", roi, camera, step, limit, overlay,
                                     direction=direction)

    def contours(self, roi=None, camera="cam_head", *, step=-1, shape="auto",
                 limit=8, overlay=True) -> dict:
        """Find numbered visible outlines in a delivered RGB image, with the same roi as edges.

        shape is auto, contour, rectangle or ellipse. Each candidate includes
        id, outline rc and center_rc in original pixels. Inspect for occlusion,
        nested outlines or an apparent center that is not a physical landmark.
        """
        return self._features.detect(self, "contour", roi, camera, step, limit, overlay,
                                     shape=shape)

    def measure_candidates(self, candidates: list, *, step: int, overlay: bool = False) -> list:
        """Current step, original rc. Choose per row.
        observations=[(cam,rc[,step]), ...] compares matching stationary point(s) across
        recorded views, including the same wrist at different steps. Optional plane=z
        in metres or dict(point=xyz,normal=xyz). points[i] has the joint xyz, error_px
        and plane_xyz in sources order. For 3+ views pairs compares two-view fits
        against all marks. Planning estimates only. No evidence_id for this row.
        before=[(cam,rc_rows,s0),...], after=[(cam,rc_rows,s1),...] compares the same
        ordered features. Optional axis=xyz, arm='left' or 'right'. Use two cameras
        per endpoint for 3D. A fixed single camera gives image motion only.
        views={cam:rc_rows} → triangulate only, no tolerance/refine. For [tip_rc,surface_rc] per view
        add direction=xyz → gap, supports tolerance, axial_tolerance, refine.
        Optional back_rc={cam:rear_rc,...} on a gap row estimates rear-to-tip tilt
        from direction in axis_fit. Use a visible mark on the part axis in every view.
        Measured row → held_tip/insert. camera,marks={name:rc} → contact_check(edges=row).
        Overlay crops use boxes={cam:roi} for views, roi for marks.
        camera,roi[,direction,limit] → edges.

        dict(camera='cam_head',outlines=[dict(roi=box,z=za,shape='circle'),
        dict(id='C2',z=zb)],axis=[0,1],limits_mm=[lo,hi])
        Signed A→B gap along axis, nearest edges without axis. Use pixel_error_px
        for gaps/outlines. Include whole face plus border. shape only for roi: contour,
        rectangle, ellipse, circle (horizontal rim), silhouette (isolated).
        Containment: object then dict(xy=polygon_m,error_mm=e) or dict(rc=vertices,z=z).
        Positive containment_margin_mm means nominally inside. One outline can reuse a current inner region.

        register=[current,target] uses two outlines as above. For a uniform flat face
        use dict(roi=box,z=z), optionally step=0 on the target. Rotate the current
        footprint by yaw_delta_deg about pivot_xy_mm, then add delta_xy_mm. A symmetric
        fit may have no unique yaw. fit_rms_mm measures shape mismatch, not accuracy.
        placement=[moving,support] estimates offsets, tilt and gap, not stability.
        Each uses center_xyz (m) + normal or ordered outline_xyz in world m.
        For the moving face add depth_m along -normal and optional foot_radius_m
        to compare the foot. Supply source, step, error_mm or radius_m as available.

        Give z (m), optional z_error_mm, or object_id for graph height (proxy estimated).
        base_z (m),base_error_mm support stereo height. Outputs: graph_check, second_view
        (height overrides, null keeps z), error_mm, height_sensitivity,
        observer_option (preflighted move_both).
        """
        from .visual_batch import measure_candidates

        return measure_candidates(self, candidates, step, overlay)

    def measure(self, pairs, *, plane=None, pixel_error_px=2.0, overlay=False, record=None) -> dict:
        """Check edge spacing or apparent contour-center distance in mm at the current step.

        Give matching IDs in the same order across cameras, e.g. [('E1','E2'),('E9','E10')].
        To compare alternatives use {'inner': pairs, 'outer': other_pairs}. Each result
        stands alone. overlay=True highlights the selected IDs. One camera needs a
        world plane, e.g. ('E1','E2') with plane=dict(point=[0,0,z],normal=[0,0,1]).
        Plane and center results are conditional. error_mm estimates only pixel and
        fit error. Check identity, calibration and plane yourself. Unknown means recheck.

        After choosing, repeat a single proposal with record=(object_id, 'width')
        to retain advisory evidence in memory until motion. No box or grip is changed.
        Lite also reports outline clearance and containment for two contour IDs
        on one explicit plane. Center distance retains its original meaning.
        """
        return self._features.measure(self, pairs, plane, pixel_error_px, overlay, record)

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
            if self._lite_mode and isinstance(panel, dict) and "roi" in panel:
                if "bbox" in panel or "box" in panel:
                    raise ValueError("Supply one crop per panel")
                panel = panel.copy()
                panel["bbox"] = panel.pop("roi")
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
        self, target, direction, depth: float | None = None, *, total_depth_m: float | None = None,
        arm: str = "right",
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
        Pass exactly one of total_depth_m or legacy depth. Both specify total
        inward depth from the entrance, not extra travel. Both grips and wrist attitude
        are held. With preview=True, require both feasible and predicted_reached
        for the proposed correction or inward stroke. If misaligned,
        first move to align_xyz on a clear path. use_held_tip=True uses a registered
        rigid tip. Standard mode requires contact_check at the current endpoint.
        In Lite, explicit geometry suffices. Contact marks are optional. If the
        supplied views cannot resolve a correction, Lite keeps the requested
        axial stroke and reports the unresolved fit. Preview first to inspect it.
        For measured correction also supply views={camera: [tip_rc,
        entrance_rc]} and their current step. One call may withdraw, centre, or
        advance. Re-mark after each correction. Allow at most two correction motions.
        For successive measured strokes, keep the entrance and axis fixed. After a
        successful advance remeasure progress at the new endpoint. Preview a deeper
        absolute depth with fresh evidence, then execute the same request.
        For multiple mating features register required_pairs with held_tip and pass
        paired_views={label: {camera: [tip_rc, entrance_rc], ...}, ...} for every
        pair at this step after the final pose adjustment. Use the first pair's
        entrance as target. Standard mode requires a resolved fit for every pair.
        tolerance bounds lateral error and tracking error. speed is as in move_to.
        refine accepts only corresponding corner marks, as in approach_gap.
        contact (see scene()) applies only to the insertion stroke. Measured
        withdrawal and centring corrections keep all registered boxes active.
        reached describes estimated tip travel assuming a rigid grasp. Inspect
        the object relative to the entrance before easing the grip. Verify that
        it stays seated under its own support before withdrawing.
        """
        if (depth is None) == (total_depth_m is None):
            raise ValueError("Pass exactly one of total_depth_m or depth from the entrance")
        depth = total_depth_m if total_depth_m is not None else depth
        arm = _arm(arm)
        vector = _floats(direction, 3, "direction")
        length = math.hypot(*vector)
        if not 0 < length < math.inf:
            raise ValueError("direction must be a nonzero inward world vector")
        axis = [v / length for v in vector]
        labels = self._insert_pairs.get(arm)
        if self._lite_mode and paired_views is None:
            labels = None
        if type(refine) is not bool or (refine and views is None and paired_views is None):
            raise ValueError("refine must be a bool and requires measured views when enabled")
        if labels:
            if not isinstance(paired_views, dict) or set(paired_views) != set(labels):
                return self._insert_stop(f"Mark every registered pair in paired_views: {', '.join(labels)}", preview)
            if views is not None or tip_offset is not None:
                return self._insert_stop("Use paired_views and the registered reference tip for this grasp", preview)
        elif paired_views is not None:
            return self._insert_stop("Register the reference tip and required_pairs with held_tip first", preview)
        if paired_views is not None or self._visual_marks.is_row(views):
            groups = paired_views if labels else {None: views}
            try:
                groups, step, pixel_error_px = self._visual_marks.insertion(
                    groups, self.state().step, step, pixel_error_px)
            except ValueError as exc:
                return self._insert_stop(str(exc), preview)
            if labels:
                paired_views = groups
            else:
                views = groups[None]
        if not self._lite_mode and arm in self._slipped_grasps and tip_offset is not None:
            registration = self._held_points.get(arm)
            guidance = ("Set use_held_tip=True for the same registered point."
                        if registration and not registration.recheck else
                        "Remeasure with held_tip, then set use_held_tip=True.")
            return self._insert_stop(
                "Prior tip registration cleared or invalidated. Omit tip_offset. " + guidance, preview)
        if (use_held_tip or views is not None) and tip_offset is not None:
            raise ValueError("Use a registered tip or supply tip_offset, not both")
        depth, tolerance, min_score = _floats((depth, tolerance, min_score), 3,
                                               "depth, tolerance and min_score")
        if depth <= 0 or tolerance <= 0 or not 0 <= min_score <= 1:
            raise ValueError("positive depth and tolerance required, min_score in [0, 1]")
        registration = self._held_points.get(arm)
        if self._lite_mode and tip_offset is not None:
            # A supplied current offset supersedes an older prediction.
            tip = _floats(tip_offset, 3, "tip_offset")
        elif self._lite_mode and registration:
            state = self.state()
            held = registration.predict(state.arm(arm), state.step)
            tip = held["tip_offset"]
        elif registration and registration.recheck:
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
              or (not self._lite_mode and arm in self._slipped_grasps)):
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
        direct = self._lite_mode and not labels and views is None
        candidate = self._remember_insertion_path(args, draft=direct)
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
        if not self._lite_mode and arm in self._alignment:
            return self._insert_stop("Remeasure the tip and entrance in current views before advancing", preview)
        result = self._insert_stroke(args, preview, candidate=candidate)
        if direct and preview and (search := self._ledger.preview_search):
            from .rigid_fit import lateral_draft

            # A text detection or an implicit TCP is not an explicit point match.
            tip_error = None
            if not isinstance(target, str) and (registration or tip_offset is not None):
                tip_error = registration.error_m if registration else 0.
            search.fit_draft = lateral_draft(args, result, tip_error=tip_error)
        if not preview:
            result["truncated"] = bool(result.get("truncated") or self._latest_state().truncated)
        # Verify.check_result otherwise treats reaching the TCP target as task evidence.
        status = "failed" if result.get("truncated") or result.get("blocked") else "needs_verification"
        return {**result, "primitive": "insert", "preview": preview,
                "status": status, "detections": detections}

    def _remember_insertion_path(self, args, *, measurements=None, draft=False):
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
        if draft:
            # A hypothesis is not a new seat, slip, or command. Keep it separate
            # from the live route until geometry has actually been checked.
            return InsertionCorridor(path, source_cell=self._ledger.current_cell)
        self._insert_options.pop(arm, None)
        self._clear_entry_guide(arm)

        def expire(old):
            if getattr(self, "_lite_mode", False):
                from .seat_review import changed_plan

                witness = self._contact_evidence.get((arm, "insert"))
                previous = self._changed_insert.get(arm)
                now = state.step, self._grasp_epoch()
                if ((witness and (witness.step, witness.epoch) == now)
                        or (previous and previous[:2] == now)):
                    reason = changed_plan(old, path, measured=measurements is not None)
                    self._changed_insert[arm] = (*now, reason, old.depth)
                self._seat_probes.pop(arm, None)
            self._forget_contact_evidence(arm)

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
                expire(corridor.measured)
            corridor.measured, corridor.step, corridor.entrances = path, state.step, entrances
            return
        if corridor is not None:
            if corridor.request.same_geometry(path):
                return
            expire(corridor.request)
        self._insert_corridors[arm] = InsertionCorridor(path, source_cell=self._ledger.current_cell)

    def _insertion_requirement(self, arm):
        registration = self._held_points.get(arm)
        if registration and registration.recheck:
            return f"Remeasure the {arm} tip with held_tip before advancing with robo.insert"
        if arm in self._insert_pairs or arm in self._slipped_grasps or arm in self._alignment:
            return f"Use robo.insert to verify the {arm} tip and mating features before advancing"

    def _preview_insertion_issue(self, segment, index, starts, feedback):
        from .hosts import robodojo_kinematics as kin

        for arm, path in self._insert_corridors.items():
            spec = segment[arm]
            if "xyz" not in spec:
                continue
            wrist = self._latest_state().arm(arm)
            if index:
                pose = kin.fk(arm, starts[index - 1][arm])
                pitch, yaw, roll = kin.angles(pose[:3, :3])
                wrist = replace(wrist, tcp_pos=tuple(kin.tcp(pose)), pitch=pitch, yaw=yaw, roll=roll,
                                eef_quat=kin.quat_wxyz(pose[:3, :3]))
            if not path.advances(wrist, spec):
                continue
            if issue := self._insertion_requirement(arm):
                return issue
            if index:
                return f"Stop before advancing the {arm} hand. Use robo.contact_check at the new endpoint."
            if issue := self._require_contact_check(
                    arm, "insert", preview=True, insert_feedback=feedback):
                return issue

    def _check_insertion_path(self, specs):
        if self._lite_mode:
            return []
        advancing = []
        for arm, path in self._insert_corridors.items():
            spec = specs.get(arm, {})
            if "xyz" in spec and path.advances(self._latest_state().arm(arm), spec):
                issue = self._insertion_requirement(arm)
                self._require_contact_check(arm, "insert", required_action=issue)
                if issue:
                    raise ValueError(issue)
                advancing.append(arm)
        return advancing

    def _insert_stroke(self, args, preview, *, measurements=None, candidate=None, record_support=True):
        arm = args["arm"]
        if preview:
            result = self._preview_paths("preview_insert", args, skill="insert")
            if candidate and (result.get("geometry_feasible") or preview_passed(result)):
                choices = insert_options.options(self, arm, self._latest_state())
                choices.preview = candidate
                # Give feedback on any supplied mark without changing feasibility.
                evidence = self._contact_evidence.get((arm, "insert"))
                state = self._latest_state()
                if (evidence and (evidence.step, evidence.epoch) == (state.step, self._grasp_epoch())):
                    self._check_entry_evidence(arm, evidence, state, candidate)
                if arm not in self._insert_corridors or (
                        preview_passed(result) and arm not in self._release_supports):
                    self._insert_corridors[arm] = candidate
            # Earlier hosts included both corridor and depth checks in feasible.
            result.setdefault("predicted_reached", result["feasible"])
            return result
        from .contact_evidence import SeatedContacts

        if not self._lite_mode:
            self._require_contact_check(arm, "insert")
        before = self._latest_state().arm(arm)
        closed = self._joint_feedback and _Withdrawal.at_stop(before)
        corridor = candidate or self._insert_corridors[arm]
        path = corridor.measured if measurements is not None else corridor.request
        result = self._stateful("insert", args, dict)
        if candidate and result.get("steps_used"):
            self._insert_corridors[arm] = candidate
            self._insert_options.pop(arm, None)
            self._clear_entry_guide(arm)
        if self._lite_mode and result.get("steps_used"):
            # The old entrance cannot certify support after a new stroke.
            self._release_supports.pop(arm, None)
        if (record_support and result.get("steps_used") and result.get("reached") and not result.get("blocked")
                and not result.get("truncated") and not result.get("ik_error")
                and arm not in result.get("grasp_alerts", {})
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
            after = self._latest_state().arm(arm)
            if (closed and self._joint_feedback and _Withdrawal.at_stop(after)
                    and measurements and seat.at_fingertips()
                    and arm not in self.scene()["payloads"]
                    and (arm not in self._supporting or not self._explicit_hold(arm))):
                # A previous grasp can outlive a dropped load in bookkeeping.
                # Keep the seat guarded until the closed fingers actually back out.
                self._withdrawals[arm] = _Withdrawal(after, near_face=0., push_axis=seat.axis)
        return result

    def _insert_stop(self, reason, preview):
        if not preview and not self._lite_mode:
            self._ledger.pause_motion("insert", reason)
        result = dict(primitive="insert", preview=preview, status="needs_verification",
                      feasible=False, predicted_reached=False, reached=False, action_allowed=False,
                      steps_used=0, reason=reason)
        return self._audit_preview("preview_insert", result) if preview else result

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
            for key in ("cameras", "pixel_error_px", "refined", "refinement_reason", "provenance"):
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
        def unresolved(reason):
            if not self._lite_mode:
                return self._insert_stop(reason, preview)
            # A failed visual correction must not change the actor's target,
            # assert a fit, or bypass the normal axial IK and swept collision test.
            candidate = self._remember_insertion_path(args, draft=True)
            result = self._insert_stroke(args, preview, candidate=candidate, record_support=False)
            result.update(primitive="insert", preview=preview, phase="advance",
                          status="failed" if result.get("blocked") or result.get("truncated")
                          else "needs_verification", fit_warning=reason)
            return result

        for measurement in measurements:
            if measurement.get("provenance") == "projection":
                hint = measurement["next_action"]
                if (pair_check is None and arm not in self._alignment
                        and not self._held_points[arm].recheck):
                    hint += (" For a hidden, stable registered tip, preview with use_held_tip=True "
                             "without views, then contact_check the visible entry before motion.")
                return dict(unresolved(measurement["reason"]), alignment="unknown",
                            measurement=measurement, provenance="projection", next_action=hint)
        diagnosis = alignment_diagnosis(m, args["tolerance"], depth=args["depth"])

        def stop(reason, issue=None):
            output = unresolved(reason)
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
        offset = paired and not pair_check["aligned"]
        if offset:
            refusal = stop(pair_check["reason"], pair_check)
            search = self._ledger.preview_search
            if (not self._lite_mode or not preview or old or registration.recheck
                    or pair_check["alignment"] != "offset" or not search or search.remaining() <= 0
                    or search.fit_probed):
                return refusal
        elif phase == "stop":
            return stop(action, diagnosis if diagnosis["alignment"] != "aligned" else None)
        wrist = self._latest_state().arm(arm)
        labels = self._insert_pairs.get(arm, ())
        prior, repeated = (None, None) if reference is None else reference.sources(
            wrist, entry, axis, args["tolerance"], m["step"], labels)
        issue = validate_identities(measurements, held["xyz"], entry, axis, args["tolerance"],
                                    previous=prior, same_step=repeated)
        if offset:
            # Leave the rejected stroke, its history and all contact permissions unchanged.
            if not issue:
                from .rigid_fit import measured_correction

                search.fit_probed = True
                if proposal := measured_correction(self, arm, measurements, axis, args["tolerance"]):
                    refusal.update(proposal)
            return refusal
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
            if (preview and self._lite_mode and not paired and not old
                    and (search := self._ledger.preview_search)):
                from .rigid_fit import lateral_draft

                search.fit_draft = lateral_draft(args, result, tip_error=registration.error_m,
                                                 measurement=m)
        else:
            pose = dict(xyz=(tcp + action).tolist(), path="line", speed=args["speed"],
                        position_tol_mm=min(1000 * args["tolerance"], MOVE_TOL_MM))
            pair = {a: pose if a == arm else {"hold": True} for a in self.ARMS}
            specs = {a: _side_args(a, pair[a]) for a in self.ARMS}
            result = self._preview_paths("preview_both", specs, skill="insert", search_candidates=preview)
            if self._lite_mode and preview and phase == "align" and preview_passed(result):
                from .rigid_fit import measured_correction

                if proposal := measured_correction(self, arm, measurements, axis, args["tolerance"],
                                                    checked=(pair, result)):
                    result.update(proposal)
            if not preview and (preview_passed(result) or (self._lite_mode and result.get("feasible"))):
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
            # Lite reports corrections without forcing another observation.
            reached = result.get("reached" if phase == "advance" else "correction_reached")
            if reached and not (result.get("blocked") or result.get("truncated") or result.get("ik_error")):
                if not self._lite_mode:
                    self._ledger.pause_motion(
                        "insert", "Inspect contact in fresh views", self._latest_state().step,
                        evidence_arm=arm, evidence_kind="insert_observation")
            elif not self._lite_mode:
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
            text_prompt: describe visible color and shape, e.g. ``"small red cube"``.
                Omit position words. An object ID uses its registered name.
            camera: ``"cam_head"`` (default; the whole table),
                ``"cam_left_wrist"`` or ``"cam_right_wrist"`` (close up, from
                the gripper).
            min_score: masks scoring below this are reported as not found.
        Returns:
            ObjectSight.  With ``views >= 2`` and no ``note`` a solid upright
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
        memory = self._ledger.memory
        if memory.catalog and prompt.strip().casefold().startswith("o"):
            # Segment by the declared visual description, never by an opaque ID.
            oid = memory.lookup(prompt)
            if oid and prompt.strip().casefold() == oid.casefold():
                prompt = next(n for n, value in memory.entities.items() if value == oid)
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
