"""Task-agnostic embodied primitives over the live ``robo`` API.

Grammar (preferred):

```python
import primitives
sk = primitives.bind(robo)

obj = sk.find("the red cube")
sk.approach_top("right", obj)          # cell boundary: inspect images
sk.descend_grasp("right", obj)         # cell boundary: inspect alignment
grip = sk.close("right")               # cell boundary: confirm holding
sk.lift("right", dz=0.08)
# Each transport stage belongs in its own cell; inspect before advancing.
raised = sk.place_at("right", [x, y, z], stage="raise")
shifted = sk.place_at("right", [x, y, z], stage="translate", transit_z=raised.data["transit_z"])
lowered = sk.place_at("right", [x, y, z], stage="descend", transit_z=raised.data["transit_z"])
# Verify the object's placement before deciding to release it.
sk.open("right")
sk.home()
```

Primitives return :class:`Result` with ``ok`` / ``evidence`` for harness verify.
Check ``needs_verification`` before treating a false ``ok`` as a failure: an
executed gripper command alone does not establish its physical outcome.
Prefer staged calls over composites; keep irreversible actions alone in a cell.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any, Sequence

from .results import Result

_ARMS = ("left", "right")
# Match move_to's documented Cartesian arrival tolerance. Stage motions still
# keep the measured fixed coordinates, rather than correcting them diagonally.
_TRANSPORT_POSITION_TOL_M = 0.01
_PUSH_ORIENTATION_TOL_DEG = 5.0


def _finite_number(value: Any, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or (nonnegative and number < 0):
        suffix = "nonnegative " if nonnegative else ""
        raise ValueError(f"{name} must be a finite {suffix}number")
    return number


def _finite_xyz(value: Any, name: str) -> list[float]:
    xyz = _xyz(value)
    if not all(math.isfinite(component) for component in xyz):
        raise ValueError(f"{name} must contain three finite coordinates")
    return xyz


def _transport_rejected(primitive: str, error: str, evidence: str, **data: Any) -> Result:
    return Result(ok=False, primitive=primitive, evidence=evidence, error=error,
                  action_ok=False, data={"next_stage": None, **data},
                  status="needs_verification" if error == "observation_required" else None)


def _orientation_distance(a: dict[str, float], b: dict[str, float]) -> float:
    """Rotation distance, including equivalent Euler angles at a vertical wrist.

    The robot uses Rz(90 + yaw) Ry(pitch) Rx(roll). Its fixed world yaw offset
    cancels in a relative rotation, so ordinary ZYX quaternions suffice here.
    """
    def quaternion(angles: dict[str, float]) -> tuple[float, float, float, float]:
        r, p, y = (math.radians(angles[key]) / 2 for key in ("roll", "pitch", "yaw"))
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(y), math.sin(y)
        return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)

    dot = abs(sum(x * y for x, y in zip(quaternion(a), quaternion(b))))
    return math.degrees(2 * math.acos(min(1.0, dot)))


def _gripper_feedback_source(value: Any, field: str = "feedback_source") -> str:
    # Older backends exposed measured openings without a source field. Preserve
    # their contract; explicit unknown sources must never inherit that assumption.
    source = getattr(value, field, "legacy_measured")
    return source if isinstance(source, str) and source else "unspecified"


def _measured_gripper_feedback(source: str) -> bool:
    return source in {"measured", "legacy_measured"}


def _arm(name: str) -> str:
    arm = str(name).lower()
    if arm not in _ARMS:
        raise ValueError(f"arm must be 'left' or 'right', got {name!r}")
    return arm


def _xyz(value: Any) -> list[float]:
    if value is None:
        raise ValueError("xyz is required")
    seq = list(value)
    if len(seq) != 3:
        raise ValueError(f"xyz must have 3 numbers, got {value!r}")
    return [float(v) for v in seq]


def _unwrap_target(obj: Any) -> Any:
    """Accept a locate object, xyz, dict, or a find() Result."""

    if isinstance(obj, Result):
        data = obj.data or {}
        if data.get("raw") is not None:
            return data["raw"]
        if isinstance(data.get("object"), dict):
            return data["object"]
    return obj


def _obj_xyz(obj: Any) -> list[float] | None:
    obj = _unwrap_target(obj)
    if obj is None:
        return None
    if hasattr(obj, "center_xyz") and getattr(obj, "center_xyz", None) is not None:
        return _xyz(obj.center_xyz)
    if isinstance(obj, (list, tuple)) and len(obj) == 3:
        return _xyz(obj)
    if isinstance(obj, dict) and obj.get("center_xyz") is not None:
        return _xyz(obj["center_xyz"])
    return None


def _obj_top_z(obj: Any) -> float | None:
    obj = _unwrap_target(obj)
    if obj is None:
        return None
    if hasattr(obj, "top_z") and getattr(obj, "top_z", None) is not None:
        return float(obj.top_z)
    if isinstance(obj, dict) and obj.get("top_z") is not None:
        return float(obj["top_z"])
    return None


def _obj_yaw(obj: Any) -> float | None:
    obj = _unwrap_target(obj)
    if obj is None:
        return None
    if hasattr(obj, "grasp_yaw") and getattr(obj, "grasp_yaw", None) is not None:
        return float(obj.grasp_yaw)
    if isinstance(obj, dict) and obj.get("grasp_yaw") is not None:
        return float(obj["grasp_yaw"])
    return None


def _summarize_obj(obj: Any) -> dict[str, Any]:
    obj = _unwrap_target(obj)
    if obj is None:
        return {}
    keys = (
        "found",
        "center_xyz",
        "top_z",
        "height_m",
        "length_m",
        "width_m",
        "grasp_yaw",
        "score",
        "note",
        "camera",
        "views",
        "geometry_quality",
        "source",
    )
    out: dict[str, Any] = {}
    for key in keys:
        if hasattr(obj, key):
            value = getattr(obj, key)
            if value is not None:
                out[key] = value
        elif isinstance(obj, dict) and obj.get(key) is not None:
            out[key] = obj[key]
    # Finding a coordinate must not upgrade an unknown height into a measurement.
    if not isinstance(out.get("geometry_quality"), dict):
        out["geometry_quality"] = {"source": "unknown", "height_usable": False,
                                   "warnings": ["quality_unavailable"]}
    if not isinstance(out.get("source"), dict):
        out["source"] = {}
    return out


class Skills:
    """Embodied skill surface bound to one episode's ``robo`` object."""

    def __init__(self, robo: Any) -> None:
        if robo is None:
            raise ValueError("robo is required")
        self.robo = robo
        self.CLEARANCE_M = 0.08
        self.GRASP_OFFSET_M = 0.02
        self._push_plans: dict[str, dict[str, Any]] = {}
        self._unreachable: dict[tuple, Result] = {}

    # -- perception ---------------------------------------------------------

    def find(
        self,
        query: str,
        *,
        camera: str = "cam_head",
        min_score: float = 0.2,
    ) -> Result:
        """Locate an object by text; does not move."""

        try:
            sight = self.robo.locate(str(query), camera=camera, min_score=float(min_score))
        except Exception as exc:  # noqa: BLE001 - returned to the agent as evidence
            payload = getattr(exc, "payload", None)
            summary = _summarize_obj(deepcopy(payload) if isinstance(payload, dict) else {})
            summary["geometry_quality"]["height_usable"] = False
            return Result(
                ok=False,
                primitive="find",
                evidence="locate raised",
                error=getattr(exc, "code", None) or f"{type(exc).__name__}: {exc}",
                data={"query": query, "camera": camera, "object": summary,
                      "needs_observation": True},
            )
        found = bool(getattr(sight, "found", False))
        summary = _summarize_obj(sight)
        return Result(
            ok=found and summary.get("center_xyz") is not None,
            primitive="find",
            evidence=(
                f"found {query!r} at {summary.get('center_xyz')}"
                if found
                else f"not found: {query!r} ({summary.get('note') or 'no mask'})"
            ),
            observation=str(summary.get("note") or ""),
            data={"query": query, "object": summary, "raw": sight,
                  "needs_observation": not (
                      found and summary.get("center_xyz") is not None
                      and summary["geometry_quality"].get("height_usable") is True
                  )},
            error=None if found else "object_not_found",
        )

    def relocalize(self, query: str, arm: str) -> Result:
        """Re-measure from the named arm's wrist camera before a precise grasp."""

        arm = _arm(arm)
        camera = "cam_left_wrist" if arm == "left" else "cam_right_wrist"
        return self.find(query, camera=camera)

    # -- atomic motion ------------------------------------------------------

    def check_reachability(
        self, arm: str, candidates: list[Any], *, pitch: float | None = None,
        yaw: float | None = None, roll: float | None = None, path: str = "auto",
    ) -> Result:
        """Read-only strict IK/path checks for up to eight explicit candidate poses.

        A candidate may be ``[x, y, z]`` or a dict with ``xyz`` and optional
        pitch/yaw/roll overrides. A feasible result is not scene/held-object
        clearance or action success. Choose a pose after inspecting images,
        then use a separate explicit ``goto``; no candidate is executed here.
        """
        try:
            arm = _arm(arm)
            if not isinstance(candidates, list) or not 1 <= len(candidates) <= 8:
                raise ValueError("provide between one and eight candidate poses")
            poses = []
            for candidate in candidates:
                values = {"pitch": pitch, "yaw": yaw, "roll": roll}
                values.update(candidate if isinstance(candidate, dict) else {"xyz": candidate})
                poses.append(values)
            checked = self.robo.check_reachability(poses, arm=arm, path=path)
        except Exception as exc:  # noqa: BLE001 - a rejected query never acts
            return Result(ok=False, primitive="check_reachability", action_ok=False,
                          evidence="reachability query rejected", error=str(exc))
        count = sum(item.get("kinematically_feasible") is True for item in checked["candidates"])
        return Result(
            ok=count > 0, primitive="check_reachability", action_ok=False,
            evidence=f"{count}/{len(poses)} candidate paths passed strict IK/table checks; no action sent",
            observation="Check current scene, other arm and held-object clearance before choosing a motion.",
            data=checked, error=None if count else "no_feasible_candidate",
        )

    def _failure_key(self, arm: str, target: list[float], angles: tuple, path: str,
                     keep_hold: bool) -> tuple | None:
        """Exact measured state only: noisy/unknown state disables failure reuse."""
        try:
            state = self.robo.state()
            current = state.arm(arm)
            resolved = tuple(_finite_number(value if value is not None else getattr(current, name), name)
                             for name, value in zip(("pitch", "yaw", "roll"), angles))
            joints = []
            for name in _ARMS:
                observed = state.arm(name)
                q = tuple(_finite_number(v, "joints") for v in observed.joints)
                if len(q) != 6:
                    return None
                joints.append((q, _finite_number(observed.gripper, "gripper")))
            return (arm, tuple(target), tuple(value is None for value in angles), resolved, path, keep_hold,
                    getattr(state, "motion_safety", None), tuple(joints))
        except Exception:  # noqa: BLE001 - unavailable state disables this optimization
            return None

    def goto(
        self,
        arm: str,
        xyz: Sequence[float],
        *,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        keep_hold: bool = True,
        path: str = "auto",
    ) -> Result:
        """Move one arm's grasp point to ``xyz``; reject unchanged known IK failures."""

        arm = _arm(arm)
        target = _finite_xyz(xyz, "xyz")
        gripper = self.robo.KEEP if keep_hold else self.robo.OPEN
        key = self._failure_key(arm, target, (pitch, yaw, roll), path, keep_hold)
        if key is not None and key in self._unreachable:
            previous = deepcopy(self._unreachable[key])
            previous.data["previous_error"] = previous.error
            previous.error = "repeated_unreachable_target"
            previous.evidence = "unchanged target already failed strict IK/path checks at this joint state; no action sent"
            previous.observation = "Check a small candidate set with sk.check_reachability; choose a new target or arm after observation."
            previous.data["failure_reused"] = True
            previous.action_ok = False
            return previous
        try:
            move = self.robo.move_to(
                target,
                arm=arm,
                gripper=gripper,
                pitch=pitch,
                yaw=yaw,
                roll=roll,
                path=path,
            )
        except Exception as exc:  # noqa: BLE001
            return Result(
                ok=False,
                primitive="goto",
                evidence="move_to raised",
                error=getattr(exc, "code", None) or f"{type(exc).__name__}: {exc}",
                data={"arm": arm, "xyz": target},
                action_ok=False,
                status="needs_verification" if getattr(exc, "code", None) == "observation_required" else None,
            )
        partial = bool(getattr(move, "partial", False))
        try:
            final_xyz = _finite_xyz(getattr(move, "final_xyz", None), "final_xyz")
        except (OverflowError, TypeError, ValueError):
            final_xyz = None
        ok = (bool(getattr(move, "reached", False))
              and not bool(getattr(move, "blocked", False)) and not partial and final_xyz is not None)

        def measurement(value: Any, digits: int) -> str:
            try:
                return f"{_finite_number(value, 'motion feedback'):.{digits}f}"
            except (OverflowError, TypeError, ValueError):
                return "unavailable"

        position_text = tuple(round(v, 3) for v in final_xyz) if final_xyz is not None else "unavailable"
        result = Result(
            ok=ok,
            primitive="goto",
            evidence=(
                f"{arm} {'reached' if ok else 'stopped at'} {position_text}; "
                f"err={measurement(getattr(move, 'dist_to_target_m', None), 3)}m/"
                f"{measurement(getattr(move, 'orientation_error_deg', None), 1)}deg"
            ),
            observation=str(getattr(move, "stop_reason", None) or getattr(move, "note", None)
                            or getattr(move, "ik_error", None) or ""),
            data={
                "arm": arm,
                "reached": bool(move.reached),
                "blocked": bool(move.blocked),
                "partial": partial,
                "stop_reason": getattr(move, "stop_reason", None),
                "final_xyz": final_xyz,
                "raw": move,
            },
            error=None if ok else ("partial_motion" if partial else
                                  (getattr(move, "ik_error", None) or
                                   ("motion_feedback_unavailable" if final_xyz is None else "not_reached"))),
        )
        # Never cache a partially executed motion, tracking failure, quota refusal,
        # exception or an old backend that does not report the native action count.
        ik_error = getattr(move, "ik_error", None)
        if (key is not None and not ok and not partial and not getattr(move, "blocked", False)
                and not getattr(move, "stop_reason", None)
                and not getattr(move, "truncated", False)
                and getattr(move, "steps_used", None) == 0
                and isinstance(ik_error, str) and ik_error.strip()):
            result.action_ok = False
            result.data.update(
                failure_kind="kinematic_rejection", native_actions=0, failure_reused=False,
                recovery="Use sk.check_reachability for a small candidate set; no candidate executes automatically.",
            )
            self._unreachable[key] = deepcopy(result)
            if len(self._unreachable) > 32:
                self._unreachable.pop(next(iter(self._unreachable)))
        return result

    def approach_top(
        self,
        arm: str,
        target: Any,
        *,
        clearance: float | None = None,
        yaw: float | None = None,
        keep_hold: bool = False,
    ) -> Result:
        """Move above an object/point with pitch=90, without closing the gripper."""

        arm = _arm(arm)
        xyz = _obj_xyz(target)
        if xyz is None:
            return Result(
                ok=False,
                primitive="approach_top",
                evidence="target has no center_xyz",
                error="bad_target",
                data={"arm": arm},
            )
        top_z = _obj_top_z(target)
        clear = float(self.CLEARANCE_M if clearance is None else clearance)
        z = (float(top_z) + clear) if top_z is not None else (xyz[2] + clear)
        use_yaw = yaw if yaw is not None else _obj_yaw(target)
        return self.goto(
            arm,
            [xyz[0], xyz[1], z],
            pitch=90.0,
            yaw=use_yaw,
            keep_hold=keep_hold,
        )

    def descend_grasp(
        self,
        arm: str,
        target: Any,
        *,
        offset_z: float | None = None,
        yaw: float | None = None,
    ) -> Result:
        """Descend to a top-grasp height; do not close. Inspect before ``close``."""

        arm = _arm(arm)
        xyz = _obj_xyz(target)
        if xyz is None:
            return Result(
                ok=False,
                primitive="descend_grasp",
                evidence="target has no center_xyz",
                error="bad_target",
            )
        top_z = _obj_top_z(target)
        off = float(self.GRASP_OFFSET_M if offset_z is None else offset_z)
        if top_z is not None:
            z = float(top_z) - off
        else:
            z = xyz[2]
        use_yaw = yaw if yaw is not None else _obj_yaw(target)
        # Keep gripper open while descending onto a free object.
        result = self.goto(
            arm,
            [xyz[0], xyz[1], z],
            pitch=90.0,
            yaw=use_yaw,
            keep_hold=False,
        )
        result.primitive = "descend_grasp"
        return result

    def close(self, arm: str) -> Result:
        """Close one gripper; report a hold only when feedback supports it."""

        arm = _arm(arm)
        try:
            grip = self.robo.set_gripper(arm, self.robo.CLOSE)
        except Exception as exc:  # noqa: BLE001
            return Result(
                ok=False,
                primitive="close",
                evidence="set_gripper raised",
                error=getattr(exc, "code", None) or f"{type(exc).__name__}: {exc}",
                data={"arm": arm},
                action_ok=False,
                status="needs_verification" if getattr(exc, "code", None) == "observation_required" else None,
            )
        source = _gripper_feedback_source(grip)
        reported_holding = getattr(grip, "holding", None)
        if not _measured_gripper_feedback(source) or not isinstance(reported_holding, bool):
            return Result(
                ok=False,
                primitive="close",
                evidence=f"{arm} close command completed; grasp is unverified (feedback_source={source})",
                observation="Use current permitted observations to verify the grasp before choosing a subsequent action.",
                data={
                    "arm": arm,
                    "holding": None,
                    "grasp_status": "unknown",
                    "opening": float(grip.opening),
                    "width_m": None,
                    "feedback_source": source,
                    "raw": grip,
                },
                action_ok=True,
                status="needs_verification",
            )
        holding = reported_holding
        return Result(
            ok=holding,
            primitive="close",
            evidence=(
                f"{arm} holding width={getattr(grip, 'width_m', None)} opening={grip.opening:.3f}"
                if holding
                else f"{arm} closed on nothing (opening={grip.opening:.3f})"
            ),
            data={
                "arm": arm,
                "holding": holding,
                "opening": float(grip.opening),
                "width_m": getattr(grip, "width_m", None),
                "feedback_source": source,
                "grasp_status": getattr(grip, "grasp_status", "holding" if holding else "empty"),
                "raw": grip,
            },
            error=None if holding else "not_holding",
            action_ok=True,
        )

    def open(self, arm: str, *, opening: float | None = None) -> Result:
        """Open one gripper."""

        arm = _arm(arm)
        try:
            grip = self.robo.set_gripper(arm, self.robo.OPEN, opening=opening)
        except Exception as exc:  # noqa: BLE001
            return Result(
                ok=False,
                primitive="open",
                evidence="set_gripper raised",
                error=getattr(exc, "code", None) or f"{type(exc).__name__}: {exc}",
                data={"arm": arm},
                action_ok=False,
                status="needs_verification" if getattr(exc, "code", None) == "observation_required" else None,
            )
        source = _gripper_feedback_source(grip)
        if not _measured_gripper_feedback(source):
            return Result(
                ok=False,
                primitive="open",
                evidence=f"{arm} open command completed; physical opening is unverified (feedback_source={source})",
                data={
                    "arm": arm, "opening": float(grip.opening), "feedback_source": source,
                    "holding": None, "grasp_status": "unknown", "width_m": None, "raw": grip,
                },
                action_ok=True,
                status="needs_verification",
            )
        return Result(
            ok=True,
            primitive="open",
            evidence=f"{arm} opened to {grip.opening:.3f}",
            data={"arm": arm, "opening": float(grip.opening), "feedback_source": source, "raw": grip},
            action_ok=True,
        )

    def lift(self, arm: str, dz: float = 0.08) -> Result:
        """Lift vertically, keeping the measured wrist orientation and gripper command."""

        try:
            arm = _arm(arm)
            distance = _finite_number(dz, "dz", nonnegative=True)
            current = self.robo.state().arm(arm)
            pos = _finite_xyz(current.tcp_pos, "current tcp_pos")
            orientation = {name: _finite_number(getattr(current, name), name)
                           for name in ("pitch", "yaw", "roll")}
            pos[2] = _finite_number(pos[2] + distance, "lift target z")
        except (AttributeError, OverflowError, TypeError, ValueError) as exc:
            return _transport_rejected("lift", "invalid_lift", str(exc))
        result = self.goto(arm, pos, **orientation, keep_hold=True, path="line")
        result.primitive = "lift"
        return result

    def place_at(
        self,
        arm: str,
        xyz: Sequence[float],
        *,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        clearance: float = 0.06,
        transit_z: float | None = None,
        stage: str = "raise",
    ) -> Result:
        """Execute one orientation-preserving transport stage, without releasing.

        Call ``raise``, inspect, then ``translate``, inspect, then ``descend``.
        Pass the returned ``transit_z`` to later stages. Its default is
        max(current TCP z, target z + clearance); it is a path height, not a
        guarantee of obstacle clearance. Explicit orientation changes must be
        made with a separate ``goto`` and inspected before transport.

        Reaching any stage, including the final descent, still requires visual
        verification of the object. It does not certify a successful placement.
        """

        try:
            arm = _arm(arm)
            if stage not in ("raise", "translate", "descend"):
                raise ValueError("stage must be 'raise', 'translate', or 'descend'")
            target = _finite_xyz(xyz, "xyz")
            clear = _finite_number(clearance, "clearance", nonnegative=True)
            minimum_z = _finite_number(target[2] + clear, "target z + clearance")
            current = self.robo.state().arm(arm)
            position = _finite_xyz(current.tcp_pos, "current tcp_pos")
            orientation = {name: _finite_number(getattr(current, name), name)
                           for name in ("pitch", "yaw", "roll")}
            for name, requested in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
                if requested is not None:
                    angle = _finite_number(requested, name)
                    difference = (angle - orientation[name] + 180.0) % 360.0 - 180.0
                    if abs(difference) > 1e-6:
                        return _transport_rejected(
                            "place_at", "transport_orientation_change",
                            f"{name} differs from the current wrist orientation; use a separate goto and inspect first",
                            stage=stage,
                        )
            height = (max(position[2], minimum_z) if transit_z is None
                      else _finite_number(transit_z, "transit_z"))
            if height < minimum_z:
                raise ValueError("transit_z must be at least target z + clearance")
            if stage == "raise" and height + _TRANSPORT_POSITION_TOL_M < position[2]:
                raise ValueError("raise transit_z must not be below the current TCP height")
        except (AttributeError, OverflowError, TypeError, ValueError) as exc:
            return _transport_rejected("place_at", "invalid_transport", str(exc), stage=stage)

        details = {"arm": arm, "stage": stage, "target_xyz": target,
                   "transit_z": height, "orientation": orientation}
        if stage == "raise":
            # A small measured overshoot must neither lower the arm nor change
            # the fixed transit height returned to subsequent stages.
            waypoint = [position[0], position[1], max(position[2], height)]
            next_stage = "translate"
        elif stage == "translate":
            if position[2] + _TRANSPORT_POSITION_TOL_M < height:
                return _transport_rejected(
                    "place_at", "transport_height_not_reached",
                    "raise to transit_z and inspect before translating", **details,
                )
            waypoint = [target[0], target[1], position[2]]
            next_stage = "descend"
        else:
            if math.hypot(position[0] - target[0], position[1] - target[1]) > _TRANSPORT_POSITION_TOL_M:
                return _transport_rejected(
                    "place_at", "transport_xy_not_aligned",
                    "translate to the target XY and inspect before descending", **details,
                )
            if target[2] > position[2]:
                return _transport_rejected(
                    "place_at", "transport_target_above_current",
                    "descend cannot raise the TCP; begin a new raised transport", **details,
                )
            waypoint = [position[0], position[1], target[2]]
            next_stage = None

        motion = self.goto(arm, waypoint, **orientation, keep_hold=True, path="line")
        reached = bool(motion.ok) and not bool(motion.data.get("partial"))
        details.update(waypoint_xyz=waypoint, motion_reached=reached,
                       next_stage=next_stage if reached else stage,
                       transport_complete=stage == "descend" and reached,
                       placement_verified=False, motion=motion.to_dict())
        if not reached:
            return Result(
                ok=False, primitive="place_at", evidence=motion.evidence,
                observation=motion.observation, data=details,
                error=motion.error or "transport_stage_incomplete", action_ok=False,
                status=motion.status if motion.error == "observation_required" else None,
            )
        return Result(
            ok=False, primitive="place_at",
            evidence=f"{stage} motion reached its waypoint; object placement is unverified",
            observation="Inspect the current images and held object before advancing or releasing; transit_z does not prove obstacle clearance.",
            data=details, action_ok=True, status="needs_verification",
        )

    def place_on(
        self,
        arm: str,
        support: Any,
        *,
        clearance: float = 0.02,
        approach_clearance: float = 0.08,
        transit_z: float | None = None,
        stage: str = "raise",
    ) -> Result:
        """One transport stage toward a support's top, preserving the held orientation.

        ``clearance`` offsets the target above the support; ``approach_clearance``
        sets the minimum transit height above that target. Neither proves that
        the path is obstacle-free. Inspect between stages and before releasing.
        """

        try:
            arm = _arm(arm)
            offset = _finite_number(clearance, "clearance", nonnegative=True)
            approach = _finite_number(approach_clearance, "approach_clearance", nonnegative=True)
            xyz = _obj_xyz(support)
            top_z = _obj_top_z(support)
            if xyz is None or top_z is None:
                raise ValueError("support has no center_xyz/top_z")
            xyz = _finite_xyz(xyz, "support center_xyz")
            top = _finite_number(top_z, "support top_z")
            target_z = _finite_number(top + offset, "support top_z + clearance")
        except (AttributeError, OverflowError, TypeError, ValueError) as exc:
            return _transport_rejected("place_on", "bad_support", str(exc), stage=stage)
        result = self.place_at(arm, [xyz[0], xyz[1], target_z], clearance=approach,
                               transit_z=transit_z, stage=stage)
        result.primitive = "place_on"
        return result

    def home(self, arm: str = "both") -> Result:
        """Return arm(s) to the episode start pose."""

        which = str(arm)
        if which not in ("left", "right", "both"):
            return Result(
                ok=False,
                primitive="home",
                evidence=f"bad arm {arm!r}",
                error="bad_arm",
            )
        try:
            home = self.robo.home(which)
        except Exception as exc:  # noqa: BLE001
            return Result(
                ok=False,
                primitive="home",
                evidence="home raised",
                error=getattr(exc, "code", None) or f"{type(exc).__name__}: {exc}",
                action_ok=False,
                status="needs_verification" if getattr(exc, "code", None) == "observation_required" else None,
            )
        ok = bool(getattr(home, "reached", False))
        return Result(
            ok=ok,
            primitive="home",
            evidence=f"home({which}) reached={ok} max_err={home.max_joint_error_rad:.4f}rad",
            data={"arm": which, "reached": ok, "raw": home},
            error=None if ok else "not_homed",
        )

    def push_along(
        self,
        arm: str,
        start_xyz: Sequence[float],
        end_xyz: Sequence[float],
        *,
        stage: str | None = None,
        pitch: float = 90.0,
        yaw: float | None = None,
    ) -> Result:
        """Execute one explicit push stage, then return for observation.

        Reuse this Skills instance and the same start/end/pitch/yaw arguments.
        ``approach`` goes to the start with an open gripper; ``prepare`` only
        closes it; ``push`` only moves in a line, preserving the prepared grip
        and orientation. Inspect between stages. No stage silently repairs a
        displaced start or chains the next action. End-point arrival does not
        establish that the intended object moved successfully.
        """

        try:
            arm = _arm(arm)
            if stage not in {"approach", "prepare", "push"}:
                raise ValueError("explicit stage must be 'approach', 'prepare' or 'push'")
            start = _finite_xyz(start_xyz, "start_xyz")
            end = _finite_xyz(end_xyz, "end_xyz")
            if math.dist(start, end) <= 1e-9:
                raise ValueError("push start and end must differ")
            pitch = _finite_number(pitch, "pitch")
            yaw = None if yaw is None else _finite_number(yaw, "yaw")
            requested = {"start_xyz": start, "end_xyz": end, "pitch": pitch, "yaw": yaw}
            current = self.robo.state().arm(arm)
            position = _finite_xyz(current.tcp_pos, "current tcp_pos")
            orientation = {name: _finite_number(getattr(current, name), name)
                           for name in ("pitch", "yaw", "roll")}
        except (AttributeError, OverflowError, TypeError, ValueError) as exc:
            return _transport_rejected("push_along", "invalid_push", str(exc), stage=stage)

        plan = self._push_plans.get(arm)
        if stage == "approach":
            plan = {**requested, "orientation": {**orientation, "pitch": pitch,
                    "yaw": orientation["yaw"] if yaw is None else yaw}, "next_stage": "approach"}
        else:
            if plan is None or plan["next_stage"] != stage:
                return _transport_rejected(
                    "push_along", "push_stage_not_ready",
                    "complete and inspect approach, then prepare, before pushing", stage=stage,
                )
            if any(plan[key] != value for key, value in requested.items()):
                return _transport_rejected(
                    "push_along", "push_plan_changed",
                    "reuse the same push arguments or explicitly begin a new approach", stage=stage,
                )
            if math.dist(position, start) > _TRANSPORT_POSITION_TOL_M:
                return _transport_rejected(
                    "push_along", "push_start_not_reached",
                    "current TCP is no longer at the push start; inspect and re-approach", stage=stage,
                )
            if _orientation_distance(orientation, plan["orientation"]) > _PUSH_ORIENTATION_TOL_DEG:
                return _transport_rejected(
                    "push_along", "push_orientation_changed",
                    "current orientation differs from the prepared push; inspect and re-approach",
                    stage=stage,
                )
            if stage == "push":
                try:
                    opening = _finite_number(current.gripper, "current gripper")
                except (AttributeError, OverflowError, TypeError, ValueError) as exc:
                    return _transport_rejected("push_along", "push_gripper_unavailable",
                                               str(exc), stage=stage)
                if abs(opening - plan["opening"]) > 0.02:
                    return _transport_rejected(
                        "push_along", "push_gripper_changed",
                        "gripper feedback changed since prepare; inspect and begin a new approach",
                        stage=stage,
                    )

        # Returned data is editable by the generated program; it must not alias
        # the internal prepared route used to validate subsequent phases.
        details = deepcopy({"arm": arm, "stage": stage, **requested,
                            "orientation": plan["orientation"], "actual_start_xyz": position,
                            "object_motion_verified": False})
        if stage == "prepare":
            try:
                grip = self.robo.set_gripper(arm, self.robo.CLOSE)
                opening = _finite_number(grip.opening, "prepared gripper")
            except Exception as exc:  # noqa: BLE001 - preserve the runtime observation boundary
                return _transport_rejected(
                    "push_along", getattr(exc, "code", None) or f"{type(exc).__name__}: {exc}",
                    "push preparation did not complete; inspect before retrying",
                    next_stage=stage if getattr(exc, "code", None) == "observation_required" else None,
                    **details,
                )
            plan.update(opening=opening, next_stage="push")
            details.update(next_stage="push", opening=opening,
                           feedback_source=_gripper_feedback_source(grip))
            return Result(
                ok=False, primitive="push_along", action_ok=True, status="needs_verification",
                evidence="prepare gripper command completed; inspect contact before pushing",
                data=details,
            )

        motion = self.goto(arm, start if stage == "approach" else end,
                           **plan["orientation"], keep_hold=stage == "push", path="line")
        reached = bool(motion.ok) and not bool(motion.data.get("partial"))
        next_stage = ("prepare" if stage == "approach" and reached else
                      stage if motion.error == "observation_required" else None)
        if reached and stage == "approach":
            plan["next_stage"] = next_stage
            self._push_plans[arm] = plan
        elif motion.error != "observation_required":
            self._push_plans.pop(arm, None)
        details.update(next_stage=next_stage, motion_reached=reached,
                       actual_end_xyz=motion.data.get("final_xyz"), motion=motion.to_dict())
        if not reached:
            return Result(ok=False, primitive="push_along", action_ok=False,
                          evidence=motion.evidence, observation=motion.observation,
                          status=motion.status if motion.error == "observation_required" else None,
                          error=motion.error or "push_stage_incomplete", data=details)
        return Result(
            ok=False, primitive="push_along", action_ok=True, status="needs_verification",
            evidence=f"{stage} reached its waypoint; inspect the object before continuing",
            data=details,
        )

    # -- evidence helpers ---------------------------------------------------

    def holding(self, arm: str) -> Result:
        """Use measured opening as a weak check; command targets cannot prove a hold."""

        arm = _arm(arm)
        state = self.robo.state()
        arm_state = state.arm(arm)
        opening = float(arm_state.gripper)
        source = _gripper_feedback_source(arm_state, "gripper_feedback_source")
        if not _measured_gripper_feedback(source):
            return Result(
                ok=False,
                primitive="holding",
                evidence=f"{arm} grasp is unverified (feedback_source={source}); no measured opening is available",
                data={
                    "arm": arm, "opening": opening, "feedback_source": source,
                    "holding": None, "likely_holding": None, "grasp_status": "unknown", "width_m": None,
                },
                status="needs_verification",
            )
        # Measured opening: 0 = closed on nothing, >~0.01 often means something between fingers.
        likely = opening > 0.01
        return Result(
            ok=likely,
            primitive="holding",
            evidence=f"{arm} opening={opening:.3f} (likely_holding={likely})",
            data={"arm": arm, "opening": opening, "likely_holding": likely, "feedback_source": source},
            error=None if likely else "likely_empty",
        )

    def snapshot(self) -> Result:
        """Readonly state summary for verify notes."""

        state = self.robo.state()
        data = {
            "step": state.step,
            "truncated": state.truncated,
            "left_tcp": list(state.left.tcp_pos),
            "right_tcp": list(state.right.tcp_pos),
            "left_grip": float(state.left.gripper),
            "right_grip": float(state.right.gripper),
            "left_grip_feedback_source": _gripper_feedback_source(state.left, "gripper_feedback_source"),
            "right_grip_feedback_source": _gripper_feedback_source(state.right, "gripper_feedback_source"),
        }
        return Result(
            ok=not state.truncated,
            primitive="snapshot",
            evidence=f"step={state.step} truncated={state.truncated}",
            data=data,
        )


_BOUND: Skills | None = None


def bind(robo: Any) -> Skills:
    """Bind primitives to the live ``robo`` for this episode."""

    global _BOUND
    _BOUND = Skills(robo)
    return _BOUND


def use(robo: Any) -> Skills:
    """Alias of :func:`bind`."""

    return bind(robo)


def get() -> Skills:
    """Return the episode-bound :class:`Skills`, or raise if ``bind`` was not called."""

    if _BOUND is None:
        raise RuntimeError("call primitives.bind(robo) once before using module-level helpers")
    return _BOUND


def find(query: str, **kwargs: Any) -> Result:
    return get().find(query, **kwargs)


def relocalize(query: str, arm: str) -> Result:
    return get().relocalize(query, arm)


def goto(arm: str, xyz: Sequence[float], **kwargs: Any) -> Result:
    return get().goto(arm, xyz, **kwargs)


def check_reachability(arm: str, candidates: list[Any], **kwargs: Any) -> Result:
    return get().check_reachability(arm, candidates, **kwargs)


def approach_top(arm: str, target: Any, **kwargs: Any) -> Result:
    return get().approach_top(arm, target, **kwargs)


def descend_grasp(arm: str, target: Any, **kwargs: Any) -> Result:
    return get().descend_grasp(arm, target, **kwargs)


def close(arm: str) -> Result:
    return get().close(arm)


def open(arm: str, **kwargs: Any) -> Result:  # noqa: A001 - primitive name
    return get().open(arm, **kwargs)


def lift(arm: str, dz: float = 0.08) -> Result:
    return get().lift(arm, dz=dz)


def place_at(arm: str, xyz: Sequence[float], **kwargs: Any) -> Result:
    return get().place_at(arm, xyz, **kwargs)


def place_on(arm: str, support: Any, **kwargs: Any) -> Result:
    return get().place_on(arm, support, **kwargs)


def home(arm: str = "both") -> Result:
    return get().home(arm)


def push_along(
    arm: str,
    start_xyz: Sequence[float],
    end_xyz: Sequence[float],
    **kwargs: Any,
) -> Result:
    return get().push_along(arm, start_xyz, end_xyz, **kwargs)


def holding(arm: str) -> Result:
    return get().holding(arm)


def snapshot() -> Result:
    return get().snapshot()
