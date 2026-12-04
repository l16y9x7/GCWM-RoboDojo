# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The robot's toolkit over RoboDojo's evaluation client.

The client gives an observation (three colour images and the robot's state) and takes an
action of joint targets.  :class:`NativeToolkit` is what the robot class needs on top of that
and no more: the tools of :mod:`.robodojo_tools` (from the colour images alone), ``segment``,
the recorded steps (``view_env_state``, the images of each step, and the cameras' calibration
where the client sends it) and the envelope a state-changing tool's result comes in, which
:func:`robodojo._backend.unwrap` reads.

``env`` is anything with ``get_obs() -> dict`` (``vision`` / ``state``, and the task's official
description in ``extra_info["detailed_instruction"]`` or else ``instruction``; see
:func:`instruction_of`),
``step(action) -> (obs, reward, done, info)`` with ``info["status"]`` holding ``step`` and
``step_limit``, and ``get_status()``.  ``sam3_client`` segments an image by words or by a pixel
(:class:`.sam3_local.LocalSam3`).
"""

from __future__ import annotations

import io
import json
import threading
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from . import robodojo_tools as tools

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
STATEFUL = frozenset({"move_pose", "grip", "home"})


class Cancelled(Exception):
    """The episode was stopped while a tool was running."""


class _Primitives:
    """What the tools of :mod:`.robodojo_tools` are bound to."""

    def __init__(self, env: Any, sam3_client: Any) -> None:
        self.env = env
        self.sam3_client = sam3_client
        self._last_obs: dict[str, Any] | None = None
        self.cancelled = threading.Event()

    def _check_cancelled(self) -> None:
        if self.cancelled.is_set():
            raise Cancelled()


def _png(image: Any) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image)[..., :3].astype(np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def instruction_of(obs: dict[str, Any]) -> str:
    """The task instruction of an observation: RoboDojo's official Detail Description.

    The Agent Track allows one task-conditioned text, ``obs["extra_info"]["detailed_instruction"]``
    (rule section 2), so that is read first and passed on verbatim.  An observation without it
    (an older client, a test scene) falls back to its ``instruction`` / ``instructions``.
    """

    extra = obs.get("extra_info")
    detailed = extra.get("detailed_instruction") if isinstance(extra, dict) else None
    if isinstance(detailed, (list, tuple)) and all(isinstance(line, str) for line in detailed):
        detailed = "\n".join(detailed)
    if isinstance(detailed, str) and detailed.strip():
        return detailed
    return str(obs.get("instruction") or obs.get("instructions") or "")


def _plain(value: Any) -> Any:
    """A state entry as plain lists and numbers (it is written to JSON and read back)."""

    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class Steps:
    """The recorded steps of an episode: the state in memory, the images on disk."""

    def __init__(self, out_dir: Path) -> None:
        self.root = Path(out_dir) / "steps"
        self.root.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self.gripper_feedback_source = "measured"
        self.motion_safety = asdict(tools.MotionSafety())

    def record(self, obs: dict[str, Any], status: dict[str, Any]) -> int:
        step = len(self.records)
        folder = self.root / f"{step:04d}"
        folder.mkdir(exist_ok=True)
        frames_path = folder / "frames.json"
        if not frames_path.exists():
            frames_path.write_text("[]\n", encoding="utf-8")
        image_folder = folder if step == 0 else folder / "final"
        image_folder.mkdir(exist_ok=True)
        for name, cam in (obs.get("vision") or {}).items():
            color = (cam or {}).get("color")
            if color is not None:
                (image_folder / f"{name}.png").write_bytes(_png(color))
        try:
            spent = int(status.get("step", 0)) >= int(status.get("step_limit", 1 << 30))
        except (TypeError, ValueError):
            spent = False
        cameras = {}
        for name, cam in (obs.get("vision") or {}).items():
            cam = cam or {}
            pose = tools.extrinsic_of(cam)
            if cam.get("intrinsic_matrix") is None and pose is None:
                continue  # an observation without calibration: nothing to record
            cameras[name] = {
                "shape": _plain(cam.get("shape")),
                "intrinsic_matrix": _plain(cam.get("intrinsic_matrix")),
                "extrinsic_matrix": _plain(pose),
            }
        self.records.append(
            {
                "state": _plain(obs.get("state") or {}),
                "gripper_feedback_source": self.gripper_feedback_source,
                "motion_safety": dict(self.motion_safety),
                "instruction": instruction_of(obs),
                "truncated": bool(spent or status.get("over")),
                "cameras": cameras,
            }
        )
        return step

    def record_sim_frame(
        self, step: int, event: dict[str, Any], *, tool: str | None = None
    ) -> None:
        folder = self.root / f"{step:04d}"
        frames_path = folder / "frames.json"
        try:
            frames = json.loads(frames_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            frames = []
        frame_index = len(frames) + 1
        frame_name = f"sim_{frame_index:03d}"
        frame_folder = folder / frame_name
        images = {
            camera: image
            for camera, image in (event.get("images") or {}).items()
            if image is not None
        }
        if not images:
            return
        frame_folder.mkdir(parents=True, exist_ok=True)
        for camera, image in images.items():
            (frame_folder / f"{camera}.png").write_bytes(_png(image))
        frames.append(
            {
                "name": frame_name,
                "seq": int(event["seq"]),
                "sim_step": event.get("step"),
                "tool": tool,
                "cameras": list(images),
            }
        )
        temporary = frames_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(frames, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(frames_path)

    def index(self, step: int) -> int:
        if not self.records:
            raise IndexError("no step recorded")
        index = len(self.records) + step if step < 0 else step
        if not 0 <= index < len(self.records):
            raise IndexError(f"step {step} is not recorded (0 .. {len(self.records) - 1})")
        return index

    def artifact_path(self, name: str, step: int = -1) -> Path:
        index = self.index(step)
        folder = self.root / f"{index:04d}"
        if index > 0:
            folder = folder / "final"
        return folder / name

    def load_bytes(self, name: str, step: int = -1) -> bytes:
        return self.artifact_path(name, step).read_bytes()

    def sim_frames(self, step: int = -1) -> list[dict[str, Any]]:
        index = self.index(step)
        folder = self.root / f"{index:04d}"
        frames = json.loads((folder / "frames.json").read_text(encoding="utf-8"))
        result = []
        for sim_index, frame in enumerate(frames, start=1):
            result.append(
                {
                    "step": index,
                    "sim_step": sim_index,
                    "seq": frame["seq"],
                    "source_step": frame.get("sim_step"),
                    "tool": frame.get("tool"),
                    "images": {
                        camera: (folder / frame["name"] / f"{camera}.png").read_bytes()
                        for camera in frame["cameras"]
                    },
                }
            )
        return result


def segment(
    primitives: Any, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
) -> dict[str, Any]:
    """Segment an object by words in the current image of one camera."""

    obs = tools._obs(primitives)
    cam = (obs.get("vision") or {}).get(camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return {"error": "sam3_client not configured"}
    res = sam3.segment(color, text_prompt=text_prompt, min_score=float(min_score))
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    count = int(rows.size)
    return {
        "camera": camera,
        "found": True,
        "score": float(res.score) if res.score is not None else None,
        "box_px": [float(v) for v in res.box] if res.box is not None else None,
        "mask_shape": list(mask.shape),
        "mask_moments": [count, int(rows.sum()), int(cols.sum())],
        "centroid_rc": [int(rows.sum()) // count, int(cols.sum()) // count] if count else None,
    }


class NativeToolkit:
    """The robot's tools over a bare environment, with the steps they record."""

    def __init__(
        self,
        env: Any,
        sam3_client: Any,
        out_dir: Path,
        verdict: Callable[[], bool] | None = None,
    ) -> None:
        obs = env.get_obs()
        self._primitives = _Primitives(env, sam3_client)
        self._primitives.gripper_feedback_source = "measured"
        self._primitives.motion_safety = tools.MotionSafety()
        self.state = Steps(out_dir)
        self._verdict = verdict
        self._lock = threading.Lock()
        self._capture_lock = threading.Lock()
        self._capture_step: int | None = None
        self._capture_tool: str | None = None
        self._perception_evidence = None
        self._perception_context_provider = None
        self._primitives._last_obs = obs
        start = {arm: tools._joints(obs.get("state") or {}, arm) for arm in tools.ARMS}
        self._tools: dict[str, Callable[..., dict[str, Any]]] = {
            "move_pose": partial(tools.move_pose, self._primitives, start),
            "grip": partial(tools.grip, self._primitives),
            "home": partial(tools.home, self._primitives, start),
            "locate": partial(tools.locate, self._primitives),
            "back_project": partial(tools.back_project, self._primitives),
            "segment": partial(segment, self._primitives),
        }
        self.state.record(obs, self._status())
        bridge = getattr(env, "bridge", None)
        self._frame_unsubscribe = None
        if bridge is not None and callable(getattr(bridge, "subscribe_frames", None)):
            bridge.subscribe_frames(self._record_bridge_frame)
            self._frame_unsubscribe = bridge.unsubscribe_frames

    def configure_gripper_feedback(self, feedback_source: str = "command_target") -> None:
        """Declare this episode's gripper report before its first motion.

        ``command_target`` disables contact/width inferences without changing
        commands or KEEP. Other toolkit instances retain their own setting.
        """
        if feedback_source not in {"measured", "command_target"}:
            raise ValueError("gripper feedback must be 'measured' or 'command_target'")
        with self._lock:
            if len(self.state.records) > 1:
                raise RuntimeError("configure gripper feedback before the first motion")
            self._primitives.gripper_feedback_source = feedback_source
            self.state.gripper_feedback_source = feedback_source
            for record in self.state.records:
                record["gripper_feedback_source"] = feedback_source

    def configure_motion_safety(
        self,
        enabled: bool = True,
        *,
        joint_tolerance_rad: float = 0.08,
        position_tolerance_m: float = 0.015,
        settle_actions: int = 3,
        min_progress_rad: float = 0.005,
        min_progress_m: float = 0.001,
    ) -> dict[str, Any]:
        """Configure this instance before its first motion; return the effective settings.

        Enabled auto moves never fall back to a joint swing. Near-pose replacements
        and implicit half-turns are disabled; normal IK tolerances still apply.
        Observed arm joints/FK
        are checked after every waypoint, irrespective of grasp inference. A lag
        over 0.08 rad or 0.015 m holds that waypoint for at most 3 extra actions.
        A persistent lag stops the path; progress of 0.005 rad or 0.001 m during
        retries distinguishes slow following from a stall, not collision causes.
        Settle actions count against normal caps/budgets and remain cancellable.
        Explicit joint moves remain available with the same tracking checks.
        """
        config = tools.MotionSafety(
            enabled=enabled,
            joint_tolerance_rad=joint_tolerance_rad,
            position_tolerance_m=position_tolerance_m,
            settle_actions=settle_actions,
            min_progress_rad=min_progress_rad,
            min_progress_m=min_progress_m,
        )
        with self._lock:
            if len(self.state.records) > 1:
                raise RuntimeError("configure motion safety before the first motion")
            self._primitives.motion_safety = config
            self.state.motion_safety = asdict(config)
            for record in self.state.records:
                record["motion_safety"] = asdict(config)
        return asdict(config)

    def enable_perception_evidence(self, context_provider=None) -> None:
        """Audit actual SAM calls for this episode; ordinary episodes stay unchanged."""
        from .perception_evidence import PerceptionEvidence

        self._perception_context_provider = context_provider
        if self._perception_evidence is not None or self._primitives.sam3_client is None:
            return
        self._perception_evidence = PerceptionEvidence(
            self._primitives.sam3_client,
            self.state.root.parent / "perception",
            lambda: self._primitives._last_obs,
        )
        self._primitives.sam3_client = self._perception_evidence

    def _perception_scope(self, tool: str, arguments: dict[str, Any]):
        if self._perception_evidence is None:
            return nullcontext()
        context = None
        context_error = None
        if self._perception_context_provider is not None:
            try:
                context = self._perception_context_provider()
            except Exception as error:
                context_error = f"{type(error).__name__}: {error}"
        return self._perception_evidence.scope(
            tool=tool,
            arguments=arguments,
            native_step=len(self.state.records) - 1,
            observation_step=self._status().get("step"),
            milestone_hint=context.get("milestone_hint") if isinstance(context, dict) else context,
            context=context,
            context_error=context_error,
        )

    def _record_bridge_frame(self, event: dict[str, Any]) -> None:
        with self._capture_lock:
            step = self._capture_step
            if step is not None:
                self.state.record_sim_frame(step, event, tool=self._capture_tool)

    def _status(self) -> dict[str, Any]:
        try:
            status = self._primitives.env.get_status()
        except Exception:  # noqa: BLE001 - optional metadata
            return {}
        return status if isinstance(status, dict) else {}

    def _envelope(self, step: int, tool: str | None, payload: dict[str, Any]) -> dict[str, Any]:
        index = self.state.index(step)
        record = self.state.records[index]
        return {
            "step": index,
            "task_language": record["instruction"],
            "terminated": False,
            "truncated": record["truncated"],
            "state": {
                "state": record["state"],
                "instruction": record["instruction"],
                "cameras": record["cameras"],
                "gripper_feedback_source": record["gripper_feedback_source"],
                "motion_safety": dict(record["motion_safety"]),
            },
            "log": {"tool": tool, "result": payload},
        }

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        """Run one tool; a state-changing one answers with the step it recorded."""

        kwargs = dict(input_dict or {})
        if name == "view_env_state":
            try:
                return self._envelope(int(kwargs.get("step", -1)), name, {})
            except IndexError as exc:
                return {"error": str(exc)}
        handler = self._tools.get(name)
        if handler is None:
            return {"error": f"this RoboDojo host has no tool {name!r}"}
        with self._lock:
            capture_step = len(self.state.records) if name in STATEFUL else None
            with self._capture_lock:
                self._capture_step = capture_step
                self._capture_tool = name if capture_step is not None else None
            try:
                with self._perception_scope(name, kwargs):
                    payload = handler(**kwargs)
            except Cancelled:
                payload = {"interrupted": True, "code": "tool_cancelled"}
            except TypeError as exc:
                with self._capture_lock:
                    self._capture_step = None
                    self._capture_tool = None
                return {"error": f"{name}: {exc}"}
            finally:
                if capture_step is not None:
                    with self._capture_lock:
                        self._capture_step = None
                        self._capture_tool = None
            if name not in STATEFUL:
                return payload
            obs = tools._obs(self._primitives)
            step = self.state.record(obs, self._status())
            return self._envelope(step, name, payload)

    def conclude(self) -> None:
        """The policy has finished: let the environment judge the scene as it stands."""

        conclude = getattr(self._primitives.env, "conclude", None)
        if callable(conclude):
            conclude()

    def solved(self) -> bool:
        return bool(self._verdict()) if self._verdict is not None else False

    def episode_over(self) -> bool:
        """Whether the environment's owner has ended the episode (a client that judges it)."""

        over = getattr(self._primitives.env, "episode_over", None)
        return bool(over()) if callable(over) else False

    def cancel_active_and_wait(self) -> None:
        self._primitives.cancelled.set()

    def close(self) -> None:
        self._primitives.cancelled.set()
        if self._frame_unsubscribe is not None:
            bridge = getattr(self._primitives.env, "bridge", None)
            if bridge is not None:
                bridge.unsubscribe_frames(self._record_bridge_frame)
            self._frame_unsubscribe = None


class NativeBackend:
    """A :class:`NativeToolkit` as a :class:`robodojo.Backend`."""

    def __init__(self, toolkit: NativeToolkit) -> None:
        self._toolkit = toolkit

    @property
    def toolkit(self) -> NativeToolkit:
        return self._toolkit

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> Any:
        return self._toolkit.execute_tool(name, input_dict)

    def conclude(self) -> None:
        self._toolkit.conclude()

    def solved(self) -> bool:
        return self._toolkit.solved()

    def episode_over(self) -> bool:
        return self._toolkit.episode_over()

    def artifact(self, name: str, step: int = -1) -> bytes:
        return self._toolkit.state.load_bytes(name, step=step)

    def sim_frames(self, step: int = -1) -> list[dict[str, Any]]:
        return self._toolkit.state.sim_frames(step=step)

    def perception_records(self) -> list[dict[str, Any]]:
        evidence = self._toolkit._perception_evidence
        return evidence.records() if evidence is not None else []

    def env_steps(self) -> int | None:
        step = self._toolkit._status().get("step")
        try:
            return int(step)
        except (TypeError, ValueError):
            return None

    def cancel(self) -> None:
        self._toolkit.cancel_active_and_wait()


__all__ = ["CAMERAS", "Cancelled", "NativeBackend", "NativeToolkit", "Steps", "segment"]
