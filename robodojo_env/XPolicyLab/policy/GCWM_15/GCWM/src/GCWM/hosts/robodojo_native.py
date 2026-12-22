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
:func:`GCWM._backend.unwrap` reads.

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
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from ..robodojo import STATEFUL_TOOLS as STATEFUL
from ..grasp_review import openings
from ..gripper import measured_joints
from . import robodojo_tools as tools
from . import slide_guard
from .proxy_guard import BlockedBounds
from .robodojo_scene import update_scene
from .transport_preview import preview_transport

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class Cancelled(Exception):
    """The episode was stopped while a tool was running."""


class _Primitives:
    """What the tools of :mod:`.robodojo_tools` are bound to."""

    def __init__(self, env: Any, sam3_client: Any) -> None:
        self.env = env
        self.sam3_client = sam3_client
        self._last_obs: dict[str, Any] | None = None
        self.endpoint_pending = False
        self._holds: dict[str, tuple[list[float], float]] = {}
        self._slides = {}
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
    """Keep the full episode archive separate from the views shown to the model."""

    def __init__(self, out_dir: Path) -> None:
        self.root = Path(out_dir) / "steps"
        self.root.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self._shown: dict[tuple[int, int], set[str]] = {}
        self._defaults: dict[tuple[int, str], Path] = {}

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
            if name in CAMERAS and color is not None:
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
                "joint_feedback": measured_joints(obs),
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
            if camera in CAMERAS and image is not None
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
                "openings": openings(event.get("gripper_state") or {}),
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

    def snapshot(self, step: int) -> dict[str, bytes]:
        """Host only. Assemble an observation before deciding which views to send."""
        return {camera: path.read_bytes() for camera in CAMERAS
                if (path := self.artifact_path(f"{camera}.png", step)).is_file()}

    def delivered_endpoint_cameras(self, step: int) -> set[str]:
        return {camera for camera in CAMERAS if (step, camera) in self._defaults}

    def on_delivery(self, frames: list[dict]) -> Callable[[], None]:
        """Grant access only after the final request includes this preview and succeeds."""
        # Keep identifiers only for the cameras included in the delivered panels.
        sources = [(self.index(f["step"]), f.get("sim_step"), tuple(f["images"]),
                    f.get("endpoint", False)) for f in frames]

        def grant() -> None:
            for step, number, cameras, endpoint in sources:
                if number is not None:
                    self._shown.setdefault((step, number), set()).update(cameras)
                for camera in cameras:
                    if number is None:
                        self._defaults[step, camera] = self.artifact_path(f"{camera}.png", step)
                    elif endpoint:
                        path = self.root / f"{step:04d}" / f"sim_{number:03d}" / f"{camera}.png"
                        self._defaults.setdefault((step, camera), path)

        return grant

    def load_bytes(self, name: str, step: int = -1) -> bytes:
        index = self.index(step)
        camera = name.removesuffix(".png")
        if name != f"{camera}.png" or (index, camera) not in self._defaults:
            steps = sorted(s for s, c in self._defaults if c == camera)[-3:]
            available = ", ".join(map(str, steps)) or "none"
            message = f"{name} unavailable at step={index}. Recent delivered endpoint steps for {camera}: {available}."
            if index == len(self.records) - 1:
                message += " End this Python call to receive any newly selected views."
            raise ValueError(message)
        return self._defaults[index, camera].read_bytes()

    def frame_info(self, step: int) -> list[dict]:
        path = self.root / f"{self.index(step):04d}" / "frames.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def candidates(self, step: int, *, last_only=False, only_camera=None, numbers=None) -> list[dict]:
        """Host only. Read the full archive to compose new action and review images."""
        return self._read_frames(step, only_camera=only_camera, last_only=last_only, shown_only=False,
                                 numbers=numbers)

    def sim_frames(self, step: int = -1, *, sim_step=None, only_camera=None) -> list[dict]:
        """Public lookup checks the exact frame and camera before reading any pixels."""
        return self._read_frames(step, sim_step=sim_step, only_camera=only_camera, shown_only=True)

    def _read_frames(self, step, *, shown_only, sim_step=None, only_camera=None, last_only=False, numbers=None):
        index = self.index(step)
        folder = self.root / f"{index:04d}"
        frames = self.frame_info(index)
        result = []
        for number, frame in enumerate(frames, 1):
            if numbers is not None and number not in numbers:
                continue
            if last_only and number != len(frames):
                continue
            if sim_step is not None and number != sim_step:
                continue
            allowed = self._shown.get((index, number), ()) if shown_only else CAMERAS
            images = {
                camera: (folder / frame["name"] / f"{camera}.png").read_bytes()
                for camera in frame["cameras"]
                if camera in allowed and (only_camera is None or camera == only_camera)
            }
            if images:
                result.append(dict(step=index, sim_step=number, seq=frame["seq"],
                                   source_step=frame.get("sim_step"), tool=frame.get("tool"),
                                   endpoint=number == len(frames), images=images))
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
        *,
        audit_dir: Path | str | None = None,
    ) -> None:
        bridge = getattr(env, "bridge", None)
        self._audit = None
        if audit_dir and callable(getattr(bridge, "audit_dispatch", None)):
            self._audit = bridge.audit_dispatch(out_dir if Path(audit_dir) == Path(".") else audit_dir)
        obs = env.get_obs()
        self._primitives = _Primitives(env, sam3_client)
        self.state = Steps(out_dir)
        self._verdict = verdict
        self._lock = threading.Lock()
        self._capture_lock = threading.Lock()
        self._capture_step: int | None = None
        self._capture_tool: str | None = None
        self._frame_writer: ThreadPoolExecutor | None = None
        self._frame_write: Future[None] | None = None
        self._primitives._last_obs = obs
        start = {arm: tools._joints(obs.get("state") or {}, arm) for arm in tools.ARMS}
        # One toolkit per episode. Never share visual estimates across stations.
        self._scene = {"obstacles": {}, "payloads": {}}
        self._bounds = BlockedBounds()
        self._memory = None
        self._tools: dict[str, Callable[..., dict[str, Any]]] = {
            "scene": partial(update_scene, self._scene),
            "move_pose": partial(tools.move_pose, self._primitives, start),
            "move_both": partial(tools.move_both, self._primitives, start),
            "preview_both": partial(tools.preview_both, self._primitives, start),
            "preview_routes": partial(tools.preview_routes, self._primitives, start),
            "preview_transport": partial(preview_transport, self._primitives, start),
            "grip": partial(tools.grip, self._primitives),
            "hold": partial(tools.hold, self._primitives),
            "pause_open": partial(tools.pause_open, self._primitives),
            "wait": partial(tools.wait, self._primitives),
            "insert": partial(tools.insert, self._primitives),
            "preview_insert": partial(tools.insert, self._primitives, preview=True),
            "home": partial(tools.home, self._primitives, start),
            "preview_home": partial(tools.home, self._primitives, start, preview=True),
            "locate": partial(tools.locate, self._primitives),
            "back_project": partial(tools.back_project, self._primitives),
            "segment": partial(segment, self._primitives),
        }
        self.state.record(obs, self._status())
        self._frame_unsubscribe = None
        if bridge is not None and callable(getattr(bridge, "subscribe_frames", None)):
            bridge.subscribe_frames(self._record_bridge_frame)
            self._frame_unsubscribe = bridge.unsubscribe_frames

    def _supplement(self, current, compared, supplemental):
        if self._memory is None:
            return
        obstacles = current["obstacles"]
        for source, box in self._memory.boxes.items():
            if "recheck_offset" in box and source in obstacles:
                obstacles[source]["recheck_offset"] = box["recheck_offset"]
                compared.append(source)
        for source, box in self._memory.guards.items():
            key = f"recheck:{source}"
            while key in obstacles:
                key = "recheck:" + key
            obstacles[key] = dict(obstacles.get(source, box), center=box["center"], memory_guard=True)
            supplemental.append(key)

    def _record_bridge_frame(self, event: dict[str, Any]) -> None:
        # The bridge already owns an independent snapshot. Do not hold its
        # observation lock while compressing three PNGs. At most one frame may
        # still be writing when the next observation arrives.
        with self._capture_lock:
            step = self._capture_step
            if step is None:
                return
            if self._frame_write is not None and self._frame_write.exception() is not None:
                # Deliver the error on the tool thread, never break the feedback handshake.
                return
            if self._frame_writer is None:
                self._frame_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gcwm-frame")
            self._frame_write = self._frame_writer.submit(
                self.state.record_sim_frame, step, event, tool=self._capture_tool
            )

    def _finish_capture(self) -> None:
        """Publish all frames before the endpoint, even on early returns and cancellation."""
        with self._capture_lock:
            self._capture_step = self._capture_tool = None
            if self._frame_writer is not None:
                self._frame_writer.shutdown(wait=True)
                self._frame_writer = None
            last, self._frame_write = self._frame_write, None
            if last is not None:
                last.result()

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
                "joint_feedback": record["joint_feedback"],
                "instruction": record["instruction"],
                "cameras": record["cameras"],
            },
            "log": {"tool": tool, "result": payload},
        }

    def _record_endpoint(self) -> int:
        obs = tools._obs(self._primitives)
        step = self.state.record(obs, self._status())
        self._primitives.endpoint_pending = False
        return step

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        """Run one tool; a state-changing one answers with the step it recorded."""

        kwargs = dict(input_dict or {})
        if name == "view_env_state":
            step = int(kwargs.get("step", -1))
            # env.step may have run without ever reaching the normal recorder.
            # Do not serve the pre-action record as the latest observation.
            if step == -1 and self._primitives.endpoint_pending:
                with self._lock:
                    if self._primitives.endpoint_pending:
                        step = self._record_endpoint()
            try:
                return self._envelope(step, name, {})
            except IndexError as exc:
                return {"error": str(exc)}
        handler = self._tools.get(name)
        if handler is None:
            return {"error": f"this RoboDojo host has no tool {name!r}"}
        with self._lock:
            capture_step = len(self.state.records) if name in STATEFUL else None
            if self._audit is not None and capture_step is not None:
                self._audit.bind(self._memory, name, capture_step)
            with self._capture_lock:
                self._capture_step = capture_step
                self._capture_tool = name if capture_step is not None else None
            supplemental = []
            current = self._scene
            compared = []
            try:
                if name in {"move_pose", "move_both", "preview_both", "preview_routes", "preview_transport", "grip", "wait",
                            "insert", "preview_insert", "home", "preview_home"}:
                    # Preview and execution must use the same host-owned geometry.
                    # Forecasted obstacles and temporary loads must stay local to the trial.
                    # Live slides can still commit measured travel to the real registry.
                    if name.startswith("preview_"):
                        from copy import deepcopy
                        current = deepcopy(self._scene)
                    comparison = self._bounds.compare(current, self._memory)
                    if getattr(self._memory, "lite_mode", False):
                        self._memory.note_revised_bounds(comparison.get("_prior_bounds", {}))
                        kwargs["scene"] = current
                    else:
                        kwargs["scene"] = comparison
                    self._supplement(current, compared, supplemental)
                with tools.preview_ik.solving(self._primitives, name):
                    payload = handler(**kwargs)
                if self._bounds.record(name, kwargs, payload, self._scene, self._memory) and not getattr(
                        self._memory, "lite_mode", False):
                    payload = dict(payload, prior_bounds_changed=True)
                if self._primitives._slides:
                    if name == "locate":
                        updated = slide_guard.observe_location(self._primitives, self._scene, payload)
                        if updated:
                            payload["slide_proxy"] = updated
                    elif name == "scene" and kwargs.get("op") == "protect":
                        slide_guard.retain_extent(self._primitives, self._scene, kwargs["name"])
                        payload = update_scene(self._scene, "scene")
            except Cancelled:
                payload = {"interrupted": True, "code": "tool_cancelled"}
            except (TypeError, ValueError) as exc:
                return {"error": f"{name}: {exc}"}
            finally:
                for key in supplemental:
                    current["obstacles"].pop(key, None)
                for key in compared:
                    current["obstacles"].get(key, {}).pop("recheck_offset", None)
                if capture_step is not None:
                    self._finish_capture()
            if name not in STATEFUL:
                return payload
            step = self._record_endpoint()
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
        self._finish_capture()


class NativeBackend:
    """A :class:`NativeToolkit` as a :class:`GCWM.Backend`."""

    def __init__(self, toolkit: NativeToolkit) -> None:
        self._toolkit = toolkit

    def bind_scene_memory(self, memory):
        if isinstance(self._toolkit, NativeToolkit):
            self._toolkit._memory = memory
            self._toolkit._primitives._scene_memory = memory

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
        # Offline recording readers may expose only state and image lookups.
        over = getattr(self._toolkit, "episode_over", None)
        return bool(over()) if callable(over) else False

    def artifact(self, name: str, step: int = -1) -> bytes:
        return self._toolkit.state.load_bytes(name, step=step)

    def sim_frames(self, step: int = -1, **selection) -> list[dict[str, Any]]:
        return self._toolkit.state.sim_frames(step=step, **selection)

    @property
    def _capture(self) -> Steps:
        return self._toolkit.state

    def recorded_index(self, step: int) -> int:
        return self._toolkit.state.index(step)

    def view_index(self, step: int) -> int | None:
        """Only resolve an alias when the next state read would use that recording."""
        if not isinstance(self._toolkit, NativeToolkit):
            return None
        if step == -1 and self._toolkit._primitives.endpoint_pending:
            return None
        try:
            return self.recorded_index(step)
        except IndexError:
            return None  # let the real state reader report the error

    def env_steps(self) -> int | None:
        step = self._toolkit._status().get("step")
        try:
            return int(step)
        except (TypeError, ValueError):
            return None

    def cancel(self) -> None:
        self._toolkit.cancel_active_and_wait()


__all__ = ["CAMERAS", "Cancelled", "NativeBackend", "NativeToolkit", "Steps", "segment"]
