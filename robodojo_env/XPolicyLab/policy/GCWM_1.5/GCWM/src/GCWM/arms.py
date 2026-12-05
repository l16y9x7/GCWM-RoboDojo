# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The agent's tools and its contract.

:class:`ArmToolkit` is a tiny toolkit (``get_tools_spec`` / ``execute_tool``) with two tools:
``python(code)``, which runs the code in a *persistent* namespace where ``robo`` lives (like a
notebook: variables and functions defined in one cell are available in the next), and
``finish(status, summary)``.  Every tool result is text (stdout, errors, optionally the ledger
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
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._backend import EpisodeFinished
from ._robot import RobotBase
from .milestone_status import review_reason
from .sandbox import audit_source, blocked_names, make_builtins, module_note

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
    image_cameras: list[str | None] = field(default_factory=list)
    image_contexts: list[dict[str, Any] | None] = field(default_factory=list)
    on_sent: dict[str, Callable[[], None]] = field(default_factory=dict)
    overview_sources: dict[tuple[int, str], str] = field(default_factory=dict)

    def combine_matching_overviews(self, labels: list[str]) -> None:
        """One identical observation can serve as both action feedback and milestone evidence."""
        redundant = []
        for index in reversed(range(len(self.image_contexts))):
            context = self.image_contexts[index]
            if not context:
                continue
            source = context.get("source") or {}
            action = self.overview_sources.pop(
                (source.get("native_step"), source.get("frame_sha256")), None
            )
            if action is None:
                continue
            self.image_contexts[index] = {**context, "also_action": action}
            label = labels[index]
            action_sent = self.on_sent.pop(action, None)
            checkpoint_sent = self.on_sent.get(label)
            if action_sent and checkpoint_sent:
                def both(first=action_sent, second=checkpoint_sent):
                    first()
                    second()
                self.on_sent[label] = both
            elif action_sent:
                self.on_sent[label] = action_sent
            redundant.append(labels.index(action))
        for pos in sorted(redundant, reverse=True):
            for items in (labels, self.images, self.image_cameras, self.image_contexts):
                items.pop(pos)

    @property
    def ok(self) -> bool:
        """Did the tool run without an error? Physical outcomes are tracked separately."""
        return "error" not in self.result and "exception" not in self.result

    @property
    def text(self) -> str:
        text = json.dumps(self.result, indent=2, ensure_ascii=False, default=str)
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS] + "\n[truncated]"
        return text

    @property
    def content_blocks(self) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = [{"type": "text", "text": self.text}]
        for data in self.images:
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg" if data.startswith(b"\xff\xd8") else "image/png",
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
        self._reviewed_steps: set[int] = set()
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

    def _display(self, image: Any) -> None:
        """Attach an image (numpy array, PIL image or PNG bytes) to this turn's result."""
        self._displayed.append(image)

    # -- toolkit contract ---------------------------------------------------

    def get_tools_spec(self) -> list[dict[str, Any]]:
        finish = {
            "name": "finish",
            "description": (
                "End the episode. Call it once the task predicate has fired "
                "(a tool result showed terminated=true) or when you cannot make "
                "progress, then stop."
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
                "`all`, `final` or `none` for new actions. Historical lookups only "
                "allow the exact frames and cameras already shown to you."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python source"},
                    "image_return": {
                        "type": "string",
                        "enum": list(IMAGE_RETURN_MODES),
                        "description": "override this call's configured image policy",
                    },
                },
                "required": ["code"],
            },
        }
        return [main, finish]

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ArmResult:
        with self._lock:
            image_return = input_dict.get("image_return")
            if image_return is not None and image_return not in IMAGE_RETURN_MODES:
                return ArmResult({"error": f"image_return must be one of {IMAGE_RETURN_MODES}"})
            self._image_return_override = image_return
            capture = getattr(self.robo._backend, "_capture", None)
            # Primitive telemetry is emitted while the Python cell is still
            # executing.  The ledger hook uses this context to associate each
            # primitive with its cell before the final calls.jsonl is written.
            next_cell = self._cell_index + 1 if name == "python" else None
            self.robo._ledger.set_context(cell=next_cell, tool=name)
            started = time.perf_counter()
            calls_before = len(self.robo._ledger)
            steps_before = self.robo._backend.env_steps()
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
                        labels.extend(
                            f"image_{index}" for index in range(len(labels), len(result.images))
                        )
                        for label, preview, camera, context in checkpoints:
                            labels.append(label)
                            result.images.append(preview)
                            result.image_cameras.append(camera)
                            result.image_contexts.append(context)
                            milestone = context.get("milestone") or {}
                            step = (context.get("source") or {}).get("native_step")
                            if capture is not None and step is not None:
                                cameras = context["source"].get("cameras", [camera])
                                result.on_sent[label] = capture.on_delivery([dict(step=step, images=cameras)])
                            if (review_reason(milestone) and step
                                    and self._image_return_override is None
                                    and self.images == "on-sim-step"):
                                review = self._error_review(step, result.result, result.on_sent)
                                if review:
                                    review_label, strip = review
                                    labels.append(review_label)
                                    result.images.append(strip)
                                    result.image_cameras.append(None)
                                    result.image_contexts.append(None)
                        result.combine_matching_overviews(labels)
                        result.result["images"] = labels
                except Exception as exc:  # noqa: BLE001 - report evidence failure to policy
                    result.result["milestone_capture_error"] = (
                        f"{type(exc).__name__}: {exc}"
                    )
            moved_flag = any(r.stateful for r in self.robo._ledger.records[calls_before:])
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
                    "ok": result.ok,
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

    def _error_review(self, step, result, on_sent):
        """A failed verification may arrive in a later, motion-free Python call."""
        from .views import review_frames, review_sheet

        if step in self._reviewed_steps:
            return None
        try:
            capture = getattr(getattr(self.robo, "_backend", None), "_capture", None)
            frames = (capture.candidates(step) if capture
                      else self.robo.sim_frames(step=step))
            selected = review_frames(frames)
            strip = review_sheet(selected, step=step)
            if strip:
                self._reviewed_steps.add(step)
                label = f"step_{step:04d}_error_review.jpg"
                if capture is not None:
                    on_sent[label] = capture.on_delivery(selected)
                return label, strip
        except Exception as exc:  # Review is optional and must preserve the action result.
            result.setdefault("image_warnings", []).append(f"Review step {step}: {exc}")
        return None

    def _attach_images(
        self,
        result: dict[str, Any],
        moved: bool,
        _unused: dict[str, Any],
        records: list[Any],
    ) -> ArmResult:
        images: list[bytes] = []
        image_cameras: list[str | None] = []
        from . import views

        requested = self.robo._take_show_requests()
        attached: list[str] = []
        image_return = getattr(self, "_image_return_override", None)
        policy = {"all": "on-sim-step", "final": "on-motion", "none": "none"}.get(
            image_return, self.images
        )
        actions = [r for r in records if r.stateful and r.summary.get("step") is not None]
        capture = getattr(getattr(self.robo, "_backend", None), "_capture", None)
        on_sent = {}
        overview_sources = {}

        def attach(label, data, camera=None):
            attached.append(label)
            images.append(data)
            image_cameras.append(camera)

        if moved and policy in ("on-sim-step", "on-motion", "on-primitive"):
            for record in actions:
                step = int(record.summary["step"])
                failed = (
                    bool(getattr(record, "error", None) or record.summary.get("ik_error"))
                    or record.summary.get("reached") is False
                    or record.summary.get("success") is False
                    or record.summary.get("blocked") is True
                    or (record is actions[-1] and bool(result.get("exception")))
                )
                send = record is actions[-1] or image_return == "all" or policy == "on-primitive"
                if send:
                    frames = []
                    if policy == "on-sim-step":
                        try:
                            if capture is not None:
                                frames = capture.candidates(step, last_only=image_return != "all")
                            else:
                                frames = self.robo.sim_frames(step=step)
                                if image_return != "all":
                                    frames = frames[-1:]
                        except (IndexError, RuntimeError, OSError, ValueError) as exc:
                            result.setdefault("image_warnings", []).append(str(exc))
                    for frame in frames or [{"step": step, "images": views.snapshot(self.robo, step)}]:
                        index = frame.get("sim_step")
                        source = f"sim_{index:03d}" if index is not None else "final"
                        if not frame["images"]:
                            result.setdefault("image_warnings", []).append(f"No views at step {step}")
                            continue
                        try:
                            preview = views.overview(frame["images"], step=step, sim_step=index)
                            label = f"step_{step:04d}_{source}_overview.jpg"
                            attach(label, preview)
                            if image_return != "all":
                                overview_sources[step, views.frame_digest(frame["images"])] = label
                            if capture is not None:
                                on_sent[label] = capture.on_delivery([frame])
                        except (OSError, ValueError, TypeError) as exc:
                            result.setdefault("image_warnings", []).append(str(exc))
                if failed and image_return is None:
                    review = self._error_review(step, result, on_sent)
                    if review:
                        attach(*review)
        for label, camera, data in requested:
            attach(label, data, camera)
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
        return ArmResult(result, images, image_cameras, on_sent=on_sent,
                         overview_sources=overview_sources)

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
                        extra["value"] = _trim(repr(value), 4000)
        except EpisodeFinished as exc:
            extra["episode_finished"] = exc.reason
        except SystemExit as exc:
            extra["exception"] = f"SystemExit: {exc}"
        except Exception:  # noqa: BLE001 - reported to the agent
            extra["exception"] = _trim(traceback.format_exc(), 4000)
        extra["stdout"] = _trim(stdout.getvalue())
        extra["stderr"] = _trim(stderr.getvalue())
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
4. Plan the carry height, lift until the entire load clears the route and
   destination, then move above the placement point and confirm alignment.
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
milestone. Use `pending` for work awaiting its turn, `active` for work underway
or awaiting correction, and `completed` only after verifying the target state.
Describe obstacles in the evidence or note. Also judge whether the current plan follows Module 2 and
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
- Complete milestone plan: use the numbered dictionary format above. List every
  stage in dependency order with id, name, target, evidence and status.
- If prerequisites are missing: steps to complete them first; then the full
  task plan once they are met
- Boundary of this call: only ...; inspect ... when it returns

Summary (after every tool result):
- Action and result this turn: ...
- Evidence / unresolved questions: ...
- Status of every milestone: use the compact dictionaries above with the same
  id, current status (`pending` / `active` / `completed`) and actual observation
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

### Grasping

Follow this procedure to grasp an object:

1. Move to a pre-grasp position near the target and stop before closing the
   gripper.
2. Check whether the position is accurate: closing the gripper from the
   current position should grasp the object. Reposition or make a small
   correction if needed.
3. Close the gripper, then use gripper feedback and visual information to
   confirm a stable grasp.

### Picking Up

Warning: Do not pick up irregular objects that are prone to slipping with the
gripper oriented vertically downward.

Before carrying an object sideways, plan how high to lift it. Check that
the intended grasp can reach this height over the destination.

1. Estimate the highest world z under the full width of the load along the
   route, including the destination support, container rim, existing stack
   and nearby obstacles. Update this estimate after each placement.
2. Allow for how far the lowest point of the object or fingers extends
   below the grasp point. Use the largest offset over any planned rotation.
   Set `carry_z >= highest_z + offset_below_grasp + margin`. Aim for 5 cm
   of free space (0.05 m) and allow more for uncertain heights, tilt or swing.
3. With the gripper closed, lift straight up first. Check the actual grasp
   point height and the images to confirm a secure hold and enough clearance.
   A small test lift may confirm the grasp but still leave the load too low.
4. Only then move sideways at the verified height. If clearance is uncertain
   or unreachable, inspect again, route around the obstacle or replan the
   grasp. Avoid diagonal shortcuts that cross a rim while rising or descending.

### Placement

Follow this procedure to place an object:

1. Keep the gripper closed at carry height until the object is over the target.
2. Check horizontal alignment and the descent path. Correct lateral errors
   while still clear of the rim, stack and surrounding objects.
3. Lower the arm until the object is stably resting on the supporting surface
   or inside the container.
4. Open the gripper, then inspect the images and state to confirm that the
   object is stably placed.

### Insertion

Follow this procedure to insert an object:

1. Move the working hand to an approach position aligned with the opening and
   stop before entering it.
2. Move the other hand to a suitable observation position where it can see
   both the opening and the working hand without blocking either.
3. Inspect the images and robot state to confirm that the working hand and
   object are aligned with the opening.
4. Insert only after alignment is confirmed.
5. If alignment is uncertain, adjust and observe again.

### Two-arm Collaboration and Handoffs

When handing off an object, approach it from opposite sides, with the two
hands facing each other.

Perform a handoff in stages, using a separate tool call for each stage:

1. Keep the holding hand's gripper closed until the receiving hand is confirmed
   to have a secure grasp.
2. After the receiving hand closes its gripper, inspect the images and
   available state to confirm that it has actually grasped the object.
3. The holding hand may release only after the receiving hand's secure grasp
   is confirmed.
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
{module_note}
Normal Python imports work, including other installed libraries and workspace
modules. Use the documented signatures or `inspect.signature(fn)` for public
APIs. Use only permitted episode inputs. Keep files inside the workspace and
avoid private state, shell commands, network access and package installation.
If an import is missing, switch methods. NumPy supports image operations and
linear least squares (`np.linalg.lstsq`). For nonlinear fits without a solver,
consider a bounded search.

# How the episode is scored

{scoring_head}
{ending_note}
{scoring_tail}

# Interaction protocol
{interaction_protocol}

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
        "After motion, inspect the last action's synchronized overview. HEAD is "
        "on the left at 640x480. LEFT WRIST is upper right and RIGHT WRIST lower "
        "right, both reduced to 320x240. Labels give the action step and frame. "
        "Use the overview for decisions. For precise pixels request the original "
        "with robo.show('cam_left_wrist') or robo.show('cam_head', step=2, sim_step=3). "
        "Use original camera-local (row, col) coordinates for geometry. Composite "
        "pixel coordinates include borders and scaling. back_project and locate "
        "use current observations only. A failed action may include a chronological "
        "three-view review with up to six frames. Similar intermediate frames are skipped. "
        "The first and last available frames are kept. Pass the displayed sim frame as sim_step. "
        "Only shown cameras can be retrieved. Missing panels and skipped frames are unavailable. "
        "For arrays use robo.image(camera, step=...) or robo.sim_frames(step). "
        "For a new action, image_return='all' requests every frame as an overview, 'final' the final "
        "snapshot, and 'none' suppresses automatic images. Explicit show and display "
        "requests still work. A lookup alone does not advance the simulation."
    ),
    "on-demand": (
        "Images are NOT attached automatically. Call {show_examples} "
        "to revisit a previously shown view, or "
        "`display(image)` to show any image array you built (a crop, an "
        "overlay, a picture you kept in memory), when you need to look before "
        "writing the next turn.  Prefer cells that carry out several steps with "
        "in-code checks (segment, back_project, gripper opening, Move.reached) "
        "and look only when a decision depends on the picture."
    ),
    "none": ("Camera images are never attached; rely on the returned state and results."),
}

IMAGE_CONTEXT_NOTE = (
    "Use the structured `harness.Plan` and `harness.Verify` workspace APIs to record task "
    "milestones and evidence. Explicit `verify.check(...)`, failed `verify.check_result(...)`, "
    "and `plan.mark(name, 'completed')` capture a synchronized three-view "
    "overview. With the default OpenAI history settings, a new image "
    "batch removes ordinary historical views and keeps only the latest overview "
    "for each milestone with evidence. The latest batch can still contain every available camera "
    "and displayed image, subject to `max_context_images` (default 40). "
    "Camera lookup is restricted to the exact step, frame and camera already shown to you. "
    "These views remain available after leaving context. Filtered views in the host archive "
    "are for human debugging only. Do not read the archive directly. These statuses are policy "
    "self-checks, not the benchmark's success verdict."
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
        "  included) or {max_env_steps} simulator steps; the scene is judged as it is\n"
        "  then."
    ),
    "calls": (
        "- The number of `{tool}` calls in an episode is limited (every call counts,\n"
        "  including calls that only look, print or display); the episode also ends\n"
        "  after {max_env_steps} simulator steps.  At either limit the scene is judged\n"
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


def arm_contract(
    *,
    budget_s: int,
    max_env_steps: int,
    images: str = "on-motion",
    feedback: str = "rich",
    budget_mode: str = "wall",
    robot: dict[str, str] | None = None,
) -> str:
    """Render the contract: how the agent controls the robot and how the episode is scored.

    ``budget_mode="wall"`` states the wall-clock budget; ``"calls"`` states
    that the number of tool calls is limited (without the number, which the
    agent is not told).  ``robot`` names
    the robot for the contract (keys of :data:`DEFAULT_ROBOT`; default RoboDojo).
    """

    if budget_mode not in BUDGET_MODES:
        raise ValueError(f"budget_mode must be one of {BUDGET_MODES}, got {budget_mode!r}")
    return _arm_contract(
        budget_s=budget_s,
        max_env_steps=max_env_steps,
        images=images,
        feedback=feedback,
        budget_mode=budget_mode,
        robot=robot,
    )


def robot_words(adapter: Any) -> dict[str, str]:
    """Contract wording for a :class:`GCWM.robots.RobotAdapter`."""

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
    max_env_steps: int,
    images: str = "on-motion",
    feedback: str = "rich",
    budget_mode: str = "wall",
    robot: dict[str, str] | None = None,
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
        max_env_steps=max_env_steps,
        tool="python",
    )
    scoring_head, scoring_tail = SCORING_NOTES
    return CELLS_CONTRACT.format(
        module_note=module_note(),
        budget_s=budget_s,
        max_env_steps=max_env_steps,
        image_note=image_note,
        feedback_note=feedback_note,
        ending_note=ending_note,
        scoring_head=scoring_head,
        scoring_tail=scoring_tail,
        interaction_protocol=INTERACTION_PROTOCOL,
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
