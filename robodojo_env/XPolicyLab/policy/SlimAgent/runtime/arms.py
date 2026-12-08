# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The agent's tools and its contract.

:class:`ArmToolkit` is a tiny toolkit (``get_tools_spec`` / ``execute_tool``) with three tools:
``python(code)``, which runs the code in a *persistent* namespace where ``robo`` lives (like a
notebook: variables and functions defined in one cell are available in the next), and
``finish(status, summary)`` and read-only ``read_skill(names)``. Every tool result is text
(stdout, errors, optionally the ledger
of primitive calls and the robot state) plus camera images as the image policy says.
:func:`arm_contract` renders the instructions the agent reads about them.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import math
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._backend import EpisodeFinished
from ._robot import RobotBase
from .sandbox import audit_source, blocked_names, make_builtins
from .skills import SkillLibrary

#: When camera images are attached to a tool result: after a turn that moved,
#: after each state-changing primitive, only when ``robo.show()`` is called,
#: or never.
IMAGE_POLICIES = ("on-motion", "on-primitive", "on-sim-step", "on-demand", "none")
IMAGE_RETURN_MODES = ("all", "final", "none")
#: What a tool result contains besides the program's own output.  ``pure`` is
#: python-tool semantics: stdout, stderr, the exception, the trailing value and
#: whatever ``robo.show()`` asked for, nothing else.  ``rich`` adds the robot
#: state, the ledger of primitive calls and step counts.
FEEDBACK_MODES = ("pure", "rich")
MAX_TEXT_CHARS = 20_000


@dataclass
class ArmResult:
    """What a tool hands back: ``result`` (dict) and images, also as content blocks."""

    result: dict[str, Any]
    images: list[bytes] = field(default_factory=list)
    #: Trusted camera source for each image; None identifies displays/unknown sources.
    image_cameras: list[str | None] = field(default_factory=list)
    #: Host-captured checkpoint metadata aligned with images (not model-generated labels).
    image_contexts: list[dict[str, Any] | None] = field(default_factory=list)
    #: Current post-action cameras that must survive this batch's image cap.
    #: Host metadata only: the model cannot select or forge these indices.
    observation_image_indices: list[int] = field(default_factory=list)

    @property
    def content_blocks(self) -> list[dict[str, Any]]:
        text = json.dumps(self.result, indent=2, ensure_ascii=False, default=str)
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS] + "\n[truncated]"
        blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for data in self.images:
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(data).decode("ascii"),
                    },
                }
            )
        return blocks


def _to_png(item: Any) -> bytes:
    """Encode a numpy array, PIL image or PNG bytes as PNG bytes."""
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    from PIL import Image

    if hasattr(item, "save") and hasattr(item, "mode"):
        image = item
    else:
        import numpy as np

        array = np.asarray(item)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _trim(text: str, limit: int = 8000) -> str:
    if len(text) <= limit:
        return text
    return (
        text[: limit // 2]
        + f"\n... [{len(text) - limit} chars omitted] ...\n"
        + text[-limit // 2 :]
    )


def _state_dict(robo: RobotBase) -> dict[str, Any]:
    try:
        return robo._summary_dict()
    except Exception as exc:  # noqa: BLE001 - reported to the agent
        return {"error": f"state unavailable: {exc}"}


def _blocked_message(names: list[str], what: str) -> str:
    """Why a cell was not run (it named :data:`BLOCKED_NAMES` members)."""

    return (
        f"SandboxError: {', '.join(names)} may not be used by policy code; the {what} was not "
        "run.  Stay within the documented `robo` API."
    )


class ArmToolkit:
    """The agent's tools around one robot (a :class:`RobotBase`)."""

    def __init__(
        self,
        robo: RobotBase,
        *,
        workspace: Path,
        images: bool | str = True,
        feedback: str = "rich",
        max_turns: int | None = None,
        skill_library: SkillLibrary | None = None,
    ) -> None:
        if images is True:
            images = "on-motion"
        elif images is False:
            images = "none"
        if images not in IMAGE_POLICIES:
            raise ValueError(f"images must be one of {IMAGE_POLICIES}, got {images!r}")
        if feedback not in FEEDBACK_MODES:
            raise ValueError(f"feedback must be one of {FEEDBACK_MODES}, got {feedback!r}")
        self.feedback = feedback
        self.robo = robo
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        #: Decision budget: at most this many `python` calls.
        self.max_turns = max_turns
        self.turn_budget_exhausted = False
        self.images = images
        self._image_return_override: str | None = None
        self.finish: dict[str, Any] | None = None
        self.turns: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._displayed: list[Any] = []
        self.image_context_provider = None
        #: Audit flags of every cell that raised any (host-side only).
        self.sandbox_flags: list[dict[str, Any]] = []
        self._last_flags: list[str] = []
        self._builtins = make_builtins(self.workspace)
        self._globals: dict[str, Any] = {
            "__name__": "__policy__",
            "__builtins__": self._builtins,
            "robo": robo,
            "math": math,
            "time": time,
            "display": self._display,
            "log": print,
        }
        try:
            import numpy as np

            self._globals["np"] = np
            self._globals["numpy"] = np
        except ImportError:  # pragma: no cover - numpy is expected at runtime
            pass
        self._cell_index = 0
        self._skills = skill_library if skill_library is not None else SkillLibrary()
        self._decision_round_managed = False
        self._decision_observation_ready = False

    def begin_decision_round(self) -> None:
        """Share one action slot across every tool call in one model reply.

        Called only after a successful model response, never for HTTP retries.
        A missing post-action camera image keeps the previous slot occupied;
        a subsequent read-only Python call can retry collecting that image.
        """
        with self._lock:
            if not isinstance(self.robo, RobotBase):
                return  # Lightweight non-robot toolkits have no motion dispatch.
            if (not self._decision_round_managed or self.robo._decision_action is None
                    or self._decision_observation_ready):
                self.robo._begin_decision_round()
                self._decision_observation_ready = False
            self._decision_round_managed = True

    def _ensure_decision_observation(self, result: ArmResult, moved: bool) -> None:
        """Always return a current camera observation after a guarded action."""
        if not self._decision_round_managed or self.robo._decision_action is None:
            return
        if moved:
            self._decision_observation_ready = False
        if self._decision_observation_ready:
            return
        cameras = result.image_cameras or [None] * len(result.images)
        contexts = result.image_contexts or [None] * len(result.images)
        current = any(
            camera in self.robo.CAMERAS and context is None
            for camera, context in zip(cameras, contexts, strict=True)
        )
        if not current:
            # image_return='none', an empty Bridge frame list, or a restrictive
            # image policy cannot suppress the observation boundary. Checkpoint
            # images and display() output do not substitute for current cameras.
            labels = list(result.result.get("images") or [])
            labels.extend(f"image_{i}" for i in range(len(labels), len(result.images)))
            artifact_cameras = {
                name: camera for (camera, _resolution), name in self.robo.IMAGE_ARTIFACTS.items()
            }
            failures = []
            result.image_cameras = list(cameras)
            result.image_contexts = list(contexts)
            for name in self.robo.ON_MOTION_IMAGES:
                camera = artifact_cameras.get(name)
                if camera not in self.robo.CAMERAS:
                    continue
                try:
                    png = self.robo.artifact(name)
                except Exception as exc:  # noqa: BLE001 - report and retain the action lock
                    failures.append(f"{camera}: {type(exc).__name__}: {exc}")
                    continue
                result.images.append(png)
                result.image_cameras.append(camera)
                result.image_contexts.append(None)
                labels.append(f"current_{name}")
                current = True
            if current:
                result.result["images"] = labels
                result.result["observation_forced"] = True
            elif failures:
                result.result["observation_errors"] = failures
        self._decision_observation_ready = current
        if current:
            # Keep the last observation from each camera if image_return='all'
            # included several intermediate frames. The runner moves these
            # parts to the end of the batch before applying its global cap.
            seen = set()
            contexts = result.image_contexts or [None] * len(result.images)
            for index in range(len(result.images) - 1, -1, -1):
                camera = result.image_cameras[index]
                if camera in self.robo.CAMERAS and contexts[index] is None and camera not in seen:
                    result.observation_image_indices.append(index)
                    seen.add(camera)
            result.observation_image_indices.sort()
        if not current:
            result.result["observation_missing"] = (
                "No current camera image was returned after the action. Further robot "
                "actions remain blocked; use a read-only Python call to retry observation."
            )

    def reset_skill_context(self) -> None:
        """Start a fresh model transcript without retaining document delivery state."""
        with self._lock:
            self._skills.reset()

    def skill_context_state(self) -> list[dict[str, Any]]:
        """Document metadata only, for an explicit context-compaction boundary."""
        with self._lock:
            return self._skills.context_state()

    def _display(self, image: Any) -> None:
        """Attach an image (numpy array, PIL image or PNG bytes) to this turn's result."""
        self._displayed.append(image)

    # -- toolkit contract ---------------------------------------------------

    def get_tools_spec(self) -> list[dict[str, Any]]:
        finish = {
            "name": "finish",
            "description": (
                "End the episode when current evidence supports the task and its required "
                "final state, or when you cannot make progress, then stop. The benchmark "
                "judges success after the episode; this is your assessment, not its verdict."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["success", "failure", "stuck"]},
                    "summary": {"type": "string", "description": "one or two sentences"},
                },
                "required": ["status", "summary"],
            },
        }
        main = {
            "name": "python",
            "description": (
                "Execute Python code in a persistent session where `robo` "
                "(the robot), `np`, `math` and `time` are defined. "
                "Variables, functions and imports persist between calls. "
                "Returns stdout, stderr, the exception if any, the value of a "
                "trailing expression, the robot state, and camera images "
                "according to the configured policy. Set `image_return` to "
                "`all`, `final` or `none` to override optional images. One model "
                "reply may submit at most one stateful robot API call, across all "
                "Python calls. A current camera observation after that action is "
                "mandatory; inspect it before acting in a later reply."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python source"},
                    "image_return": {
                        "type": "string",
                        "enum": list(IMAGE_RETURN_MODES),
                        "description": "override optional images; post-action camera feedback remains mandatory",
                    },
                },
                "required": ["code"],
            },
        }
        read_skill = {
            "name": "read_skill",
            "description": (
                "Read operating instructions and live API documentation for skills in the "
                "prompt's catalogue. Read the response before writing dependent robot code; "
                "do not combine this tool with python in the same response. This tool does "
                "not move the robot, capture images, or spend a Python-call budget slot. "
                "Choose exactly one guide for the current stage; do not preload future "
                "stages. The default compact guide includes the needed API. Use detail=full "
                "only to resolve a specific missing API detail. Already-loaded versions "
                "return references until a context compaction resets their delivery state."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 1,
                        "description": "One skill identifier for the current stage.",
                    },
                    "detail": {"type": "string", "enum": ["compact", "full"],
                               "description": "compact by default; full for a specific missing detail"},
                },
                "required": ["names"],
                "additionalProperties": False,
            },
        }
        return [main, finish, read_skill]

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ArmResult:
        with self._lock:
            if name == "read_skill":
                # This branch must not touch the robot, ledger, pending checkpoints or
                # Python budget. Document lookup has no observation/action side effects.
                started = time.perf_counter()
                try:
                    payload = self._skills.read(input_dict.get("names"), detail=input_dict.get("detail", "compact"))
                except Exception as exc:  # noqa: BLE001 - return lookup errors to the model
                    payload = {"error": f"{type(exc).__name__}: {exc}"}
                self.turns.append({
                    "index": len(self.turns), "tool": name,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                    "ok": "error" not in payload, "moved": False, "env_steps": 0,
                    "terminated": False, "sandbox_flags": [],
                })
                return ArmResult(payload)
            image_return = input_dict.get("image_return")
            if image_return is not None and image_return not in IMAGE_RETURN_MODES:
                return ArmResult({"error": f"image_return must be one of {IMAGE_RETURN_MODES}"})
            self._image_return_override = image_return
            # Primitive telemetry is emitted while the Python cell is still
            # executing.  The ledger hook uses this context to associate each
            # primitive with its cell before the final calls.jsonl is written.
            next_cell = self._cell_index + 1 if name == "python" else None
            self.robo._ledger.set_context(cell=next_cell, tool=name)
            started = time.perf_counter()
            calls_before = len(self.robo._ledger)
            steps_before = self.robo._backend.env_steps()
            rejections_before = (
                self.robo._decision_rejections if self._decision_round_managed else 0
            )
            try:
                if name == "finish":
                    result = self._finish(input_dict)
                elif name == "python":
                    result = self._python(str(input_dict.get("code", "")))
                else:
                    result = ArmResult({"error": f"unknown tool: {name}"})
            except Exception as exc:  # noqa: BLE001 - never crash the server
                result = ArmResult({"error": f"{type(exc).__name__}: {exc}"})
            provider = getattr(self, "image_context_provider", None)
            if provider is not None:
                try:
                    checkpoints = provider()
                    if checkpoints:
                        if not result.image_cameras:
                            result.image_cameras = [None] * len(result.images)
                        if not result.image_contexts:
                            result.image_contexts = [None] * len(result.images)
                        labels = list(result.result.get("images") or [])
                        labels.extend(f"image_{index}" for index in range(len(labels), len(result.images)))
                        for label, png, camera, context in checkpoints:
                            labels.append(label)
                            result.images.append(png)
                            result.image_cameras.append(camera)
                            result.image_contexts.append(context)
                        result.result["images"] = labels
                except Exception as exc:  # noqa: BLE001 - report evidence failure to the policy
                    result.result["milestone_capture_error"] = f"{type(exc).__name__}: {exc}"
            moved_flag = any(r.stateful for r in self.robo._ledger.records[calls_before:])
            self._ensure_decision_observation(result, moved_flag)
            if self._decision_round_managed:
                rejected = self.robo._decision_rejections - rejections_before
                if rejected:
                    # Preserve the boundary signal even if policy/primitives
                    # catch the exception and continue with read-only work.
                    boundary = {
                        "code": "observation_required",
                        "previous_tool": self.robo._decision_action,
                        "blocked_calls": rejected,
                        "observation_ready": self._decision_observation_ready,
                    }
                    # Put the refusal before potentially long stdout so text
                    # truncation cannot hide the reason the second action stopped.
                    result.result = {
                        "error": result.result.get("error", "observation_required"),
                        "action_boundary": boundary,
                        **result.result,
                    }
            steps_after = self.robo._backend.env_steps()
            steps_delta = (
                steps_after - steps_before
                if steps_before is not None and steps_after is not None
                else None
            )
            flags, self._last_flags = self._last_flags, []
            self.turns.append(
                {
                    "index": len(self.turns),
                    "tool": name,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                    "ok": "error" not in result.result,
                    "moved": bool(result.result.get("moved", moved_flag)),
                    "env_steps": result.result.get("env_steps", steps_delta),
                    "terminated": self.robo._reported_success(),
                    "sandbox_flags": flags,
                }
            )
            self.robo._ledger.set_context()
            self._image_return_override = None
            if flags:
                self.sandbox_flags.append({"turn": len(self.turns) - 1, "flags": flags})
            return result

    # -- tools ----------------------------------------------------------------

    def _finish(self, args: dict[str, Any]) -> ArmResult:
        self.finish = {
            "status": str(args.get("status", "")),
            "summary": str(args.get("summary", "")),
        }
        return ArmResult({"ok": True, **self.finish})

    def _snapshot(self) -> tuple[int, int | None]:
        return len(self.robo._ledger), self.robo._backend.env_steps()

    def _feedback(self, before: tuple[int, int | None], extra: dict[str, Any]) -> ArmResult:
        calls_before, steps_before = before
        records = self.robo._ledger.records[calls_before:]
        moved = any(r.stateful for r in records)
        steps_after = self.robo._backend.env_steps()
        result: dict[str, Any] = dict(extra)
        if self.feedback == "pure":
            return self._attach_images(result, moved, {}, records)
        result["primitive_calls"] = [
            {
                "tool": r.tool,
                "kwargs": r.kwargs,
                "ok": r.ok,
                "error": r.error,
                **{k: v for k, v in r.summary.items() if k != "eef_pos"},
            }
            for r in records
            if r.tool not in ("artifact",)
        ][-40:]
        result["moved"] = moved
        result["env_steps"] = (
            steps_after - steps_before
            if steps_before is not None and steps_after is not None
            else None
        )
        result["state"] = _state_dict(self.robo)
        return self._attach_images(result, moved, result, records)

    def _attach_images(
        self,
        result: dict[str, Any],
        moved: bool,
        _unused: dict[str, Any],
        records: list[Any],
    ) -> ArmResult:
        images: list[bytes] = []
        image_cameras: list[str | None] = []
        artifact_cameras: dict[str, str | None] = {}
        for (camera, _resolution), name in getattr(type(self.robo), "IMAGE_ARTIFACTS", {}).items():
            if name in artifact_cameras and artifact_cameras[name] != camera:
                artifact_cameras[name] = None
            else:
                artifact_cameras[name] = camera
        requested = self.robo._take_show_requests()
        attached: list[str] = []
        policy = self.images
        image_return = getattr(self, "_image_return_override", None)
        if image_return == "all":
            policy = "on-sim-step"
        elif image_return == "final":
            policy = "on-motion"
        elif image_return == "none":
            policy = "none"
        if policy == "on-sim-step" and moved:
            for record in records:
                if not record.stateful or record.summary.get("step") is None:
                    continue
                try:
                    frames = self.robo.sim_frames(step=int(record.summary["step"]))
                except (IndexError, RuntimeError, OSError, ValueError):
                    continue
                selected_frames = frames if image_return == "all" else frames[-1:]
                for frame in selected_frames:
                    for camera, data in frame["images"].items():
                        images.append(_to_png(data))
                        image_cameras.append(camera)
                        attached.append(
                            f"step_{frame['step']:04d}_sim_{frame['sim_step']:03d}_{camera}"
                        )
        elif policy == "on-primitive" and moved:
            for record in records:
                if not record.stateful or record.summary.get("step") is None:
                    continue
                for name in type(self.robo).ON_MOTION_IMAGES:
                    try:
                        images.append(self.robo.artifact(name, step=int(record.summary["step"])))
                        image_cameras.append(artifact_cameras.get(name))
                        attached.append(name)
                    except Exception:  # noqa: BLE001 - image is optional
                        continue
        elif policy == "on-motion" and moved:
            wanted = list(type(self.robo).ON_MOTION_IMAGES)
            for name in wanted:
                try:
                    images.append(self.robo.artifact(name))
                    image_cameras.append(artifact_cameras.get(name))
                    attached.append(name)
                except Exception:  # noqa: BLE001 - image is optional
                    continue
        elif policy == "on-demand":
            wanted = self.robo._show_artifacts(requested)
            for name in wanted:
                try:
                    images.append(self.robo.artifact(name))
                    image_cameras.append(artifact_cameras.get(name))
                    attached.append(name)
                except Exception:  # noqa: BLE001 - image is optional
                    continue
        else:
            wanted = []
        displayed, self._displayed = self._displayed, []
        for index, item in enumerate(displayed):
            try:
                images.append(_to_png(item))
                image_cameras.append(None)
                attached.append(f"display_{index}")
            except Exception as exc:  # noqa: BLE001 - reported, not fatal
                result.setdefault("display_errors", []).append(f"{type(exc).__name__}: {exc}")
        if attached:
            result["images"] = attached
        return ArmResult(result, images, image_cameras)

    def _budget_left(self, used: int) -> bool:
        """False once the decision budget is spent; ends the episode on the robot."""
        if self.max_turns is None or used < self.max_turns:
            return True
        if not self.turn_budget_exhausted:
            self.turn_budget_exhausted = True
            self.robo._stop_episode("call_budget")
        return False

    def _python(self, code: str) -> ArmResult:
        if not self._budget_left(self._cell_index):
            return ArmResult(
                {
                    "error": "call budget exhausted: the episode is over, call finish",
                    "cell": self._cell_index,
                }
            )
        self._cell_index += 1
        index = self._cell_index
        (self.workspace / f"cell_{index:03d}.py").write_text(code, encoding="utf-8")
        self._last_flags = audit_source(code, workspace=self.workspace)
        before = self._snapshot()
        stdout, stderr = io.StringIO(), io.StringIO()
        extra: dict[str, Any] = {"cell": index}
        blocked = blocked_names(code)
        if blocked:
            extra["exception"] = _blocked_message(blocked, "cell")
            return self._feedback(before, extra)
        started = time.perf_counter()
        try:
            tree = ast.parse(code, filename=f"<cell {index}>")
        except SyntaxError as exc:
            extra["exception"] = f"SyntaxError: {exc}"
            return self._feedback(before, extra)
        tail: ast.Expr | None = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            tail = tree.body.pop()  # type: ignore[assignment]
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(  # noqa: S102 - the whole point of this arm
                    compile(tree, f"<cell {index}>", "exec"), self._globals
                )
                if tail is not None:
                    value = eval(  # noqa: S307 - trailing expression echo
                        compile(ast.Expression(tail.value), f"<cell {index}>", "eval"),
                        self._globals,
                    )
                    if value is not None:
                        extra["value"] = repr(value)
        except EpisodeFinished as exc:
            extra["episode_finished"] = exc.reason
        except SystemExit as exc:  # exit()/quit() are removed, sys is not importable
            extra["exception"] = f"SystemExit: {exc}"
        except Exception:  # noqa: BLE001 - reported to the agent
            extra["exception"] = traceback.format_exc()
        # Keep the original result for archival. ContextBudget bounds the JSON
        # sent to the model and provides a sandbox-readable archive reference.
        extra["stdout"] = stdout.getvalue()
        extra["stderr"] = stderr.getvalue()
        extra["elapsed_s"] = round(time.perf_counter() - started, 2)
        return self._feedback(before, extra)


INTERACTION_PROTOCOL = """\
## Module 1: Planning and Summary Pattern

Use an observe-plan-act-review loop. Decide what to do next from the actual
images and robot state; do not treat a successful action command as task
success.

Before the first tool call, briefly state the plan and do not call a tool in
that first reply. When the prerequisites are available, give the complete plan
from the current state to the final goal, not just the next step. For example,
a pick-and-place plan should include:

1. Locate the target object.
2. Reach and confirm alignment at the pre-grasp position.
3. Grasp the object and confirm the grasp.
4. Move while holding the object to a position near the destination and
   confirm arrival.
5. Place the object and confirm placement.
6. Bring the robot to the final state the task description requires (for
   example, grippers open and both arms back at their initial poses, or the
   object still held) and confirm it.

The complete plan must state the final goal, known scene facts, and unresolved
questions. For every milestone, specify its target state and observable
completion evidence. If a prerequisite is
missing (for example, a demonstration still needs to be observed), plan and
complete that prerequisite first; write the complete task plan before the
first task action.

After every tool result and before the next call, briefly report the result and
evidence, unresolved questions, and the status and evidence for every
milestone. Use `not started`, `in progress`, `confirmed`, or `blocked` for
milestone status. Also judge whether the current plan follows Module 2 and
whether the action just taken followed Module 3; for each, answer `yes`, `no`,
or `not applicable` and give a brief reason. Confirm a milestone only when its
planned completion evidence is present; command success or script completion
alone is not evidence. When evidence is insufficient or unexpected, observe
and adjust before taking an action that depends on an unconfirmed result.
Keep the plan current as new evidence arrives. Keep summaries useful and do
not reveal hidden reasoning.

Use these formats, omitting fields that do not apply to the task:

Plan (before the first tool call; give the complete plan when prerequisites are
available):
- Goal: ...
- Scene facts / unresolved questions: ...
- Complete milestone plan: list every stage in dependency order, with its
  target state, confirmation evidence, and status (`not started` / `in
  progress` / `confirmed` / `blocked`)
- If prerequisites are missing: steps to complete them first; then the full
  task plan once they are met
- Boundary of this call: only ...; inspect ... when it returns

Summary (after every tool result):
- Action and result this turn: ...
- Evidence / unresolved questions: ...
- Status of every milestone: list each milestone's status (`not started` /
  `in progress` / `confirmed` / `blocked`) and its supporting evidence
- Plan follows planning principles: yes / no / not applicable; reason: ...
- Action follows motion rules: yes / no / not applicable; reason: ...
- Next step and call boundary: ...

## Module 2: Planning Principles

When one hand performs the task and the other is idle, first inspect the
initial images and both arm states. Make establishing an observer pose for the
idle hand the first robot-action milestone.

- If the idle hand is already in a safe, elevated pose, its wrist camera faces
  the work area, and it will neither block the target nor enter the working
  hand's path, confirm the observer pose and begin the task.
- Otherwise, make a separate tool call only to move the idle hand to an
  observer pose suited to the current scene. Do not start moving the working
  hand in the same call.
- When that call returns, inspect the images and state. Confirm that the idle
  hand can see the work area, does not block the target, and does not obstruct
  the working hand's path.

Leaving the idle hand at its starting pose, returning it to `home`, or merely
keeping it clear of the work area does not establish an observer pose. Keep
the idle hand in its observer pose while the working hand acts. If that pose
becomes unsafe or obstructs the task, replan and confirm a new safe observer
pose before continuing. Choose the pose for the current scene; do not assume a
fixed coordinate works in every scene.

After the task result is confirmed, read the task description for the final
state it requires and make reaching that state the final execution milestone.
If the description asks for open grippers and both arms back at their initial
poses, call `set_gripper(arm, robo.OPEN)` for each arm and then return both
arms home; if it asks for an object to stay held, inserted or in place, keep
it so and do not open, withdraw or home. Do only what the description asks.
Inspect the images and robot state and confirm the required final state before
submitting the task. Do not submit while the task result or any part of the
required final state is unconfirmed.

## Module 3: Motion Rules

### Grasping and Carrying

#### Approach the Target

First move near the target and stop before closing the gripper. Inspect the
images and robot state; relocalize or make a small correction if needed.
Close the gripper only after the approach appears credible and aligned with
the target.

#### Close the Gripper and Confirm the Grasp

Close the gripper in its own tool call. When it returns, inspect gripper
feedback, robot state, and images before deciding what to do next. Lift or
transport only after evidence confirms that the target is actually held.

When available, combine a `holding` signal or measured gripper opening with
visual evidence. A closed gripper or successful command alone does not prove a
grasp. If the evidence is unclear, hold the current pose and continue
observing, relocalize, or adjust; do not begin transport.

### Placement

Keep the gripper closed while moving near the destination, then stop and
inspect. Check the images and robot state, and correct the position if needed.
Release only in a later, separate tool call once alignment is credible. After
releasing, inspect the images and state to confirm that the object was placed
successfully.

### Insertion

For an insertion, first move the working hand to the approach position aligned
with the insertion point and stop before entering it. In a separate tool call,
move the other hand to a suitable observation position where it can see the
insertion point and the working hand without blocking either. Inspect the
images and robot state to confirm the working hand and object are aligned with
the opening. Only after alignment is confirmed, use a separate tool call to
perform the insertion. If alignment is uncertain, adjust or observe again; do
not insert based only on the commanded pose.

### Two-arm Collaboration and Handoffs

When handing an object between hands, approach from opposite sides of the
object, with the hands facing each other.

Perform a handoff in stages, using a separate tool call for each stage:

1. Keep the holding hand's gripper closed until the receiving hand is confirmed
   to have a secure grasp.
2. After the receiving hand closes its gripper, inspect images and available
   state to confirm it actually holds the object.
3. Only after the receiving hand's grasp is confirmed may the holding hand
   release.
4. After the holding hand releases, confirm the receiving hand still holds the
   object, then move the hands out of the handoff area one at a time.

If any stage is uncertain, keep both grippers closed and observe or adjust
before proceeding. A successful gripper command does not prove that the
receiving hand has a secure grasp.
"""


CELLS_CONTRACT = """\
# How you control the robot

You control {robot_blurb} through ONE tool,
`python(code)`.  Each call executes your code in a persistent Python session
(like a notebook): `robo` (a `{cls}` bound to the live simulator{svc_nl}), `np`, `math`, `time`,
`log(value)` and `display(image)` are predefined, and every variable,
function or import you create stays
available in later calls: helpers you define once can be called directly in
any later call, without re-defining or re-importing them.  {feedback_note}
{image_note}
The session is sandboxed: you may import `numpy`, `math`, `time`, `json`,
`re`, `PIL` and other pure-computation modules, but not `os`, `sys`,
`subprocess`, `pathlib` or networking, and `open` only works inside your
workspace; code that reaches for Python internals (`__globals__`,
`__subclasses__`, ...) is refused.

# How the episode is scored

{scoring_head}
{ending_note}
{scoring_tail}

# Interaction protocol
{interaction_protocol}

## Additional Robot-specific Guidance

Use an observe-plan-act-review loop. Before the first tool call, write a short
plain-text task plan; do not call a tool in that first reply. State the final
goal, scene facts and uncertainties that affect action choices, and ordered
milestones. For each milestone, state its target state and observable evidence
that will count as completion. Mark the boundary of the next tool call. Keep
actions that require inspecting a result before deciding what to do next in
separate calls; do not put dependent follow-up actions in the same script.

After every tool result and before the next call, briefly report what was done,
whether it matched expectations, what the images, state, or tool feedback
confirm, and what remains uncertain. Update relevant milestones as not started,
in progress, confirmed, or blocked. Mark a milestone confirmed only when its
stated evidence is present; a successful command or completed script is not
evidence by itself. Name the next milestone and the boundary of the next call.
If evidence is insufficient or something unexpected happened, observe,
relocalize, adjust, or recover before taking any action that depends on the
uncertain result. Report the status and evidence for every milestone on every
turn. Update only affected plan details when new evidence changes them; do not
repeat the full plan details every turn. Report useful observations,
evidence, status, and decisions only, not hidden reasoning. Then use the tool
for one bounded action phase. Treat visual locations as estimates, not
exact coordinates. For a grasp, move near the estimated target first and stop
before closing the gripper; inspect the returned view and robot state, then
relocalize or make a small correction if needed. Close the gripper only in a
later tool call, after the approach looks aligned. Make the closing call by
itself, then inspect its gripper feedback, robot state, and images to confirm
the object is actually held before lifting or transporting it. Use an explicit
`holding` signal or measured gripper opening when available, together with
visual evidence. A successful command or a closed gripper alone does not prove
a grasp. If the evidence is unclear, stay in place and inspect, relocalize, or
adjust; do not begin transport. For placement, move near the
destination while keeping the gripper closed, stop and inspect, then correct
the pose if needed. Release only in a later tool call once alignment is
credible, and inspect the result to verify the object was placed successfully.
Never assume a grasp, transport, or placement succeeded just because its
script ran.

Perform every object handoff in separate tool calls, with an inspection between
stages. The holding hand must keep its gripper closed until the receiving hand
is confirmed to have a secure grasp. Keep the holding hand still while the
receiving hand moves into position and stops for inspection. After the
receiving hand closes, inspect images and available state to confirm it holds
the object. Only then may the holding hand release. If the grasp is uncertain,
keep both grippers closed and inspect or adjust; do not release. After release,
confirm the receiving hand still holds the object before moving either hand
away from the handoff area. A successful gripper command alone does not confirm
a grasp.

Your working directory is a scratch workspace: you may keep notes or helper
files there.  Do not read files outside it and do not use the shell to reach
the simulator; every action goes through `python`.
"""

IMAGE_NOTES = {
    "on-motion": (
        "Whenever the robot moved during the call, the current camera images "
        "configured by this robot are attached as well. Inspect all returned "
        "views after important stages; use `robo.show(camera)` to request a "
        "specific additional view when needed. Write short calls so you can "
        "review each stage before deciding what to do next."
    ),
    "on-primitive": (
        "At the end of each tool call, the configured camera images from every "
        "state-changing primitive in that call are attached in execution order. "
        "This can produce several image sets for one script."
    ),
    "on-sim-step": (
        "At the end of each tool call, the last Bridge image frame captured for "
        "each state-changing primitive is attached. All received frames remain "
        "available in code with `robo.sim_frames(step)`. Use the tool argument "
        "`image_return='all'` to attach every archived frame. Each frame has an "
        "`images` mapping of RGB numpy arrays; pass a processed image to "
        "`display(image)` to attach it to the result."
    ),
    "on-demand": (
        "Images are NOT attached automatically: call {show_examples} "
        "to see a current camera view, or "
        "`display(image)` to show any image array you built (a crop, an "
        "overlay, a picture you kept in memory), when you need to look before "
        "writing the next turn.  Prefer cells that carry out several steps with "
        "in-code checks (segment, back_project, gripper opening, Move.reached) "
        "and look only when a decision depends on the picture."
    ),
    "none": ("Camera images are never attached; rely on the returned state and results."),
}

IMAGE_CONTEXT_NOTE = (
    "Historical checkpoints show past states; use the latest observations to assess "
    "the current scene. SAM3 results apply only to their labelled source images."
)

#: What a tool result holds besides images, per feedback mode.
FEEDBACK_NOTES = {
    "pure": (
        "The tool returns exactly what your code produced: stdout, stderr, "
        "the exception if any, and the value of a trailing expression.  "
        "Nothing else is added: print what you want to know (for example "
        "`print(robo.state())` or the result of a motion call)."
    ),
    "rich": (
        "The tool returns stdout, stderr, the exception if any, the value of "
        "a trailing expression, the ledger of primitive calls made during "
        "the call and the robot state."
    ),
}


#: The scoring bullets around ``{ending_note}``.  RoboDojo judges the scene the episode
#: leaves behind and reports nothing meanwhile.
SCORING_NOTES = (
    "- Success is judged by the benchmark from the final scene, after the episode\n"
    "  has ended.  Nothing reports it while you work: no result carries a\n"
    "  task-success flag, so judge progress from the images and the robot state.",
    "- When the scene shows that the instruction is satisfied, call\n"
    '  `finish(status="success", ...)` and stop.  If you cannot make progress, call\n'
    "  `finish` with `failure` or `stuck`.",
)


#: How the episode ends, per budget mode: a limit ends the episode, and what the
#: scene shows then is what counts.
ENDING_NOTES = {
    "wall": (
        "- The episode ends after {budget_s} s of wall clock in total (your thinking\n"
        "  included), or when the environment ends it; the scene is judged as it is\n"
        "  then."
    ),
    "calls": (
        "- The number of `{tool}` calls in an episode is limited (every call counts,\n"
        "  including calls that only look, print or display); the environment may also\n"
        "  end the episode.  When it ends the scene is judged\n"
        "  as it is, so make every call do purposeful work and verify results in code."
    ),
}
BUDGET_MODES = tuple(ENDING_NOTES)


#: Wording used when a caller does not pass a robot adapter's own words.
DEFAULT_ROBOT = {
    "robot_blurb": "a dual-arm ARX-X5 robot in the RoboDojo benchmark",
    "cls": "RobodojoOfficialColourRobot",
    "svc": ", a SAM3 segmentation service",
    "svc_nl": ", a\nSAM3 segmentation service",
    "show_examples": (
        "`robo.show('cam_head')`, `robo.show('cam_left_wrist')` or "
        "`robo.show('cam_right_wrist')`"
    ),
}


MOTION_CAP_NOTE = """\
## Short-motion cap

Each `robo.move_to` executes at most {max_controls} native controls from its
planned path (including settle). Any remaining controls are discarded. When
the returned `Move.partial` is true, the arm stopped mid-path: inspect images
and state (and `dist_to_target_m` / `note`) before issuing another `move_to`
toward the same goal. Do not assume the gripper or pose finished the full
request. Longer motions cost more environment steps across multiple calls.
"""


def arm_contract(
    *,
    budget_s: int,
    images: str = "on-motion",
    feedback: str = "rich",
    budget_mode: str = "wall",
    robot: dict[str, str] | None = None,
    max_controls: int | None = None,
) -> str:
    """Render the contract: how the agent controls the robot and how the episode is scored.

    ``budget_mode="wall"`` states the wall-clock budget; ``"calls"`` states
    that the number of tool calls is limited (without the number, which the
    agent is not told).  ``robot`` names
    the robot for the contract (keys of :data:`DEFAULT_ROBOT`; default RoboDojo).
    ``max_controls`` documents a per-``move_to`` native-action cap when set.
    """

    if budget_mode not in BUDGET_MODES:
        raise ValueError(f"budget_mode must be one of {BUDGET_MODES}, got {budget_mode!r}")
    return _arm_contract(
        budget_s=budget_s,
        images=images,
        feedback=feedback,
        budget_mode=budget_mode,
        robot=robot,
        max_controls=max_controls,
    )


def robot_words(adapter: Any) -> dict[str, str]:
    """Contract wording for a :class:`robodojo.robots.RobotAdapter`."""

    phrase = getattr(adapter, "services", "") or ""
    head, _, tail = phrase.partition(" ")
    return {
        "robot_blurb": adapter.blurb,
        "cls": adapter.robot_cls.__name__,
        "svc": f", {phrase}" if phrase else "",
        # the cells contract breaks the line after the first word of the phrase
        "svc_nl": f", {head}\n{tail}" if tail else (f", {phrase}" if phrase else ""),
        "show_examples": adapter.show_examples,
    }


def _arm_contract(
    *,
    budget_s: int,
    images: str = "on-motion",
    feedback: str = "rich",
    budget_mode: str = "wall",
    robot: dict[str, str] | None = None,
    max_controls: int | None = None,
) -> str:
    words = dict(DEFAULT_ROBOT, **(robot or {}))
    image_note = (
        IMAGE_NOTES[images].format(show_examples=words["show_examples"])
        + " "
        + IMAGE_CONTEXT_NOTE
    )
    feedback_note = FEEDBACK_NOTES[feedback]
    ending_note = ENDING_NOTES[budget_mode].format(
        budget_s=budget_s,
        tool="python",
    )
    scoring_head, scoring_tail = SCORING_NOTES
    motion_cap = (
        "\n" + MOTION_CAP_NOTE.format(max_controls=int(max_controls)).rstrip() + "\n"
        if max_controls is not None
        else ""
    )
    return CELLS_CONTRACT.format(
        budget_s=budget_s,
        image_note=image_note,
        feedback_note=feedback_note,
        ending_note=ending_note,
        scoring_head=scoring_head,
        scoring_tail=scoring_tail,
        interaction_protocol=INTERACTION_PROTOCOL + motion_cap,
        **words,
    )


__all__ = [
    "DEFAULT_ROBOT",
    "BUDGET_MODES",
    "FEEDBACK_MODES",
    "IMAGE_POLICIES",
    "IMAGE_RETURN_MODES",
    "ArmResult",
    "ArmToolkit",
    "arm_contract",
    "robot_words",
]
