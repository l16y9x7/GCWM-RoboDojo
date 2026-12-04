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
sk.place_at("right", [x, y, z])
sk.open("right")
sk.home()
```

Primitives return :class:`Result` with ``ok`` / ``evidence`` for harness verify.
Check ``needs_verification`` before treating a false ``ok`` as a failure: an
executed gripper command alone does not establish its physical outcome.
Prefer staged calls over composites; keep irreversible actions alone in a cell.
"""

from __future__ import annotations

from typing import Any, Sequence

from .results import Result

_ARMS = ("left", "right")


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
    )
    out: dict[str, Any] = {}
    for key in keys:
        if hasattr(obj, key):
            value = getattr(obj, key)
            if value is not None:
                out[key] = value
        elif isinstance(obj, dict) and obj.get(key) is not None:
            out[key] = obj[key]
    return out


class Skills:
    """Embodied skill surface bound to one episode's ``robo`` object."""

    def __init__(self, robo: Any) -> None:
        if robo is None:
            raise ValueError("robo is required")
        self.robo = robo
        self.CLEARANCE_M = 0.08
        self.GRASP_OFFSET_M = 0.02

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
            return Result(
                ok=False,
                primitive="find",
                evidence="locate raised",
                error=f"{type(exc).__name__}: {exc}",
                data={"query": query, "camera": camera},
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
            data={"query": query, "object": summary, "raw": sight},
            error=None if found else "object_not_found",
        )

    def relocalize(self, query: str, arm: str) -> Result:
        """Re-measure from the named arm's wrist camera before a precise grasp."""

        arm = _arm(arm)
        camera = "cam_left_wrist" if arm == "left" else "cam_right_wrist"
        return self.find(query, camera=camera)

    # -- atomic motion ------------------------------------------------------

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
        """Move one arm's grasp point to ``xyz``."""

        arm = _arm(arm)
        target = _xyz(xyz)
        gripper = self.robo.KEEP if keep_hold else self.robo.OPEN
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
                error=f"{type(exc).__name__}: {exc}",
                data={"arm": arm, "xyz": target},
            )
        ok = bool(getattr(move, "reached", False)) and not bool(getattr(move, "blocked", False))
        return Result(
            ok=ok,
            primitive="goto",
            evidence=(
                f"{arm} reached {tuple(round(v, 3) for v in move.final_xyz)}; "
                f"err={move.dist_to_target_m:.3f}m/{move.orientation_error_deg:.1f}deg"
            ),
            observation=str(getattr(move, "note", None) or getattr(move, "ik_error", None) or ""),
            data={
                "arm": arm,
                "reached": bool(move.reached),
                "blocked": bool(move.blocked),
                "partial": bool(getattr(move, "partial", False)),
                "final_xyz": list(move.final_xyz),
                "raw": move,
            },
            error=None if ok else (move.ik_error or "not_reached"),
        )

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
                error=f"{type(exc).__name__}: {exc}",
                data={"arm": arm},
                action_ok=False,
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
                error=f"{type(exc).__name__}: {exc}",
                data={"arm": arm},
                action_ok=False,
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
        """Lift the named arm by ``dz`` metres while keeping the gripper command."""

        arm = _arm(arm)
        state = self.robo.state()
        pos = list(state.arm(arm).tcp_pos)
        pos[2] += float(dz)
        result = self.goto(arm, pos, pitch=90.0, keep_hold=True)
        result.primitive = "lift"
        return result

    def place_at(
        self,
        arm: str,
        xyz: Sequence[float],
        *,
        pitch: float = 90.0,
        yaw: float | None = None,
        clearance: float = 0.06,
    ) -> Result:
        """Carry to above ``xyz``, descend to place height; do not open yet."""

        arm = _arm(arm)
        target = _xyz(xyz)
        above = [target[0], target[1], target[2] + float(clearance)]
        pre = self.goto(arm, above, pitch=pitch, yaw=yaw, keep_hold=True)
        if not pre.ok:
            pre.primitive = "place_at"
            return pre
        down = self.goto(arm, target, pitch=pitch, yaw=yaw, keep_hold=True)
        down.primitive = "place_at"
        return down

    def place_on(
        self,
        arm: str,
        support: Any,
        *,
        clearance: float = 0.02,
        approach_clearance: float = 0.08,
    ) -> Result:
        """Carry above a support object and descend to its top + clearance; do not open."""

        arm = _arm(arm)
        xyz = _obj_xyz(support)
        top_z = _obj_top_z(support)
        if xyz is None or top_z is None:
            return Result(
                ok=False,
                primitive="place_on",
                evidence="support has no center_xyz/top_z",
                error="bad_support",
            )
        place_xyz = [xyz[0], xyz[1], float(top_z) + float(clearance)]
        return self.place_at(
            arm,
            place_xyz,
            pitch=90.0,
            yaw=_obj_yaw(support),
            clearance=float(approach_clearance),
        )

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
                error=f"{type(exc).__name__}: {exc}",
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
        pitch: float = 90.0,
        yaw: float | None = None,
    ) -> Result:
        """Contact-style push: go to start (open), then slide to end while closed lightly."""

        arm = _arm(arm)
        start = _xyz(start_xyz)
        end = _xyz(end_xyz)
        pre = self.goto(arm, start, pitch=pitch, yaw=yaw, keep_hold=False)
        if not pre.ok:
            pre.primitive = "push_along"
            return pre
        # Close enough to make contact / drag; holding may be false for a push.
        try:
            self.robo.set_gripper(arm, self.robo.CLOSE)
        except Exception as exc:  # noqa: BLE001
            return Result(
                ok=False,
                primitive="push_along",
                evidence="close before push failed",
                error=f"{type(exc).__name__}: {exc}",
            )
        slide = self.goto(arm, end, pitch=pitch, yaw=yaw, keep_hold=True, path="line")
        slide.primitive = "push_along"
        return slide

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
