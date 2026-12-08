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
cameras that see it (:mod:`robodojo.hosts.robodojo_sight`), ``back_project`` answers for the
object under a pixel, ``camera_meta`` is worked out from the robot's state.  Motion and the
gripper are :class:`robodojo.robodojo.RobodojoRobot`'s.

The host is :mod:`robodojo.hosts.xpolicylab_robodojo`.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, ClassVar

from .robodojo import (
    ArmState,
    Gripper,
    Home,
    Move,
    ObjectPose,
    RobodojoRobot,
    Segment,
    State,
    WorldPoint,
    _camera,
    _tuple3,
)
from .robots import RobotAdapter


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
    geometry_quality: source, match, warnings and whether a fresh table-supported
        height passed geometry checks. ``match`` is not SAM confidence or a
        calibrated height error; ``height_usable`` does not certify clearance.
    source: measurement ID, native/observation steps, actual contributing cameras,
        and original height provenance when a cached height was reused.
    score: SAM3 confidence.
    centroid: (row, col) of the mask in the image, as ``Segment.centroid``.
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
    geometry_quality: dict[str, Any] = field(default_factory=lambda: {
        "source": "unknown", "views": 0, "match": None,
        "shape_model": None, "remembered": False, "outgrown": False,
        "warnings": ["quality_unavailable"], "height_usable": False,
    })
    source: dict[str, Any] = field(default_factory=dict)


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


class RobodojoOfficialColourRobot(RobodojoRobot):
    """The RoboDojo dual-arm station: two 6-DoF ARX-X5 arms with parallel grippers at a table.

    World frame: x runs across the table (the LEFT arm is at negative x and
    appears on the LEFT of the head image), y points away from the robot
    towards the far edge of the table, z is up; metres.  Orientations are unit
    quaternions ordered [w, x, y, z].  The arms are ``"left"`` and ``"right"``
    (``robo.LEFT`` / ``robo.RIGHT``); a motion call names one arm and holds
    the other where it is.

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
    keeps the last gripper command. Reports (``state().left.gripper``,
    ``Gripper.opening``) use 1.0 = open, 0.0 = closed. Check
    ``gripper_feedback_source`` / ``feedback_source``: ``command_target``
    reports the requested opening, not measured finger separation or grasp
    evidence. Only measured feedback supports an opening-based holding
    heuristic; an unknown ``holding`` is not evidence of an empty grasp.

    Every native action (one step of ``move_to``, ``set_gripper`` or
    ``home``) counts against the episode's
    native-action budget; when it is spent the state reports ``truncated``
    and motion calls raise ``EpisodeFinished``.  Motion calls block until the
    primitive finishes and return a typed result; nothing is queued.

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
        Gripper,
        Home,
        ObjectSight,
        Segment,
        SeenPoint,
    )
    SUMMARY_KEYS: ClassVar[tuple[str, ...]] = (*RobodojoRobot.SUMMARY_KEYS, "views", "surface")

    def _reported_success(self) -> bool:
        # RoboDojo's client ends the episode itself the moment the task is solved, and reports
        # that verdict; by then no action is taken any more, so the hosts may stop there too
        return bool(self._backend.solved())

    def check_reachability(
        self, candidates: list[dict[str, Any]], arm: str = "right", path: str = "auto",
    ) -> dict[str, Any]:
        """Check up to eight candidate poses without moving or changing a gripper.

        Each candidate is ``{"xyz": [x, y, z], "pitch": ..., "yaw": ..., "roll": ...}``;
        omitted angles keep the current orientation. Coordinates are metres and angles
        degrees. Supply only nearby task-relevant candidates, not a workspace search.
        Inputs must be finite, within +/-5 m / +/-3600 degrees.

        ``candidates[i].kinematically_feasible`` means the strict IK and requested
        table-guarded path passed from this recorded joint state. ``auto`` is line-only;
        no near-pose substitution or wrist half-turn is tried. This does NOT check
        objects, the other arm or the held object's clearance, or establish a grasp.
        Inspect current images before choosing one explicit motion; ``move_to`` always
        replans from its current state. ``native_step`` marks the observation used.
        """
        from .hosts import robodojo_tools as motion

        if arm not in self.ARMS or path not in ("auto", "line", "joint"):
            raise ValueError("arm must be left/right and path auto/line/joint")
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 8:
            raise ValueError("provide between one and eight candidate poses")

        def number(value: Any, limit: float, name: str) -> float:
            if isinstance(value, bool):
                raise ValueError(f"{name} must be a finite number")
            value = float(value)
            if not math.isfinite(value) or abs(value) > limit:
                raise ValueError(f"{name} must be finite and within +/-{limit:g}")
            return value

        normalized = []
        for candidate in candidates:
            if not isinstance(candidate, dict) or set(candidate) - {"xyz", "pitch", "yaw", "roll"}:
                raise ValueError("candidate keys are xyz, pitch, yaw and roll")
            xyz = candidate.get("xyz")
            if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
                raise ValueError("candidate xyz must contain three coordinates")
            normalized.append({
                "xyz": [number(v, 5.0, "xyz") for v in xyz],
                **{name: None if candidate.get(name) is None else
                   number(candidate[name], 3600.0, name) for name in ("pitch", "yaw", "roll")},
            })
        # Only the permitted recorded joint observations are read. No host simulator
        # state, action handler or hidden object poses are involved in these checks.
        # Read latest last: legacy state readers absorb the requested envelope
        # into their cached state even when it is the initial snapshot.
        initial, state = self.state(0), self.state()
        q = tuple(float(v) for v in state.arm(arm).joints)
        start = {arm: tuple(float(v) for v in initial.arm(arm).joints)}
        if len(q) != 6 or len(start[arm]) != 6 or not all(
            math.isfinite(v) for v in (*q, *start[arm])
        ):
            raise ValueError("reachability requires six finite observed joints")
        results = []
        for index, candidate in enumerate(normalized):
            target, angles = motion._target(
                arm, q, candidate["xyz"], candidate["pitch"], candidate["yaw"], candidate["roll"],
            )
            ways, taken, why, _ = motion._plan(
                arm, q, target, path, start, auto_joint_fallback=False, allow_near_target=False,
            )
            results.append({
                "index": index, "xyz": candidate["xyz"],
                "angles": dict(zip(("pitch", "yaw", "roll"), angles)),
                "kinematically_feasible": why is None, "reason": why,
                "path": taken, "controls_planned": len(ways) if why is None else 0,
            })
        return {
            "arm": arm, "native_step": state.step, "path": path,
            "scope": "ik_and_table_path_only", "scene_collision_checked": False,
            "candidates": results,
        }

    def camera_meta(self, camera: str = "cam_head", *, step: int = -1) -> dict[str, Any]:
        """Return the calibration of one camera at a recorded step as a dict.

        Keys: ``shape`` (image shape), ``intrinsic_matrix`` (3x3) and
        ``extrinsic_matrix`` (4x4 camera-to-world; the camera looks down its
        own -z axis with +y up).  The head camera is fixed; a wrist camera
        moves with its arm, and its pose is worked out from that arm's state.
        """
        from .hosts import robodojo_sight as sight

        camera = _camera(camera, self.CAMERAS)
        if camera == "cam_head":
            view = sight.head_view()
        else:
            arm = self.state(step).arm("left" if camera == "cam_left_wrist" else "right")
            view = sight.wrist_view([*arm.eef_pos, *arm.eef_quat])
        k = [[view.fx, 0.0, view.cx], [0.0, view.fy, view.cy], [0.0, 0.0, 1.0]]
        return {
            "shape": [view.shape[0], view.shape[1], 3],
            "intrinsic_matrix": k,
            "extrinsic_matrix": [[float(v) for v in row] for row in view.pose],
        }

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
            by. Previously measured heights are reused only with an unchanged
            primary image, object mask and camera pose; a prompt alone is not
            object identity. Inspect ``geometry_quality`` and ``source`` to
            distinguish current measurements from cached heights. No position comes back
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
            **({"geometry_quality": deepcopy(p["geometry_quality"])}
               if isinstance(p.get("geometry_quality"), dict) else {}),
            source=deepcopy(p["source"]) if isinstance(p.get("source"), dict) else {},
        )


ADAPTER = RobotAdapter(
    name="robodojo_xpl_rgb",
    robot_cls=RobodojoOfficialColourRobot,
    host=f"{__package__}.hosts.xpolicylab_robodojo",
    knowledge="robodojo_xpl_rgb",
    blurb="a dual-arm ARX-X5 robot in the RoboDojo benchmark",
    show_examples=(
        "`robo.show('cam_head')`, `robo.show('cam_left_wrist')` or `robo.show('cam_right_wrist')`"
    ),
    services="a SAM3 segmentation service",
)


__all__ = ["ADAPTER", "ObjectSight", "RobodojoOfficialColourRobot", "SeenPoint"]
