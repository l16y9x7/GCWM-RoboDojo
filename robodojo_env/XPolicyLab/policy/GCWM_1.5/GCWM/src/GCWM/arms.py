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
        self._reviewed_grasps: dict[tuple[str, int], tuple[int, str | None]] = {}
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
                "End the episode. Report success when observations confirm the requested "
                "outcome and final state. Report failure or stuck if you cannot proceed."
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
                "Run Python in the persistent session with robo. End the call to receive "
                "new motion images. Inspect the preview before querying originals in a later call."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python source"},
                    "image_return": {
                        "type": "string",
                        "enum": list(IMAGE_RETURN_MODES),
                        "description": "Usually omit for automatic feedback. Use all for available frames, "
                        "final for the last view or none to suppress automatic motion images.",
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
                                    review_label, strip, review_context = review
                                    labels.append(review_label)
                                    result.images.append(strip)
                                    result.image_cameras.append(None)
                                    result.image_contexts.append(review_context)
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
            # Demo results are returned to Python. Keep their source metadata
            # in the audit ledger without repeating it in model feedback.
            if r.tool not in ("artifact", "demo")
        ][-40:]
        result["moved"] = moved
        result["env_steps"] = (
            steps_after - steps_before
            if steps_before is not None and steps_after is not None
            else None
        )
        result["state"] = _state_dict(self.robo)
        return self._attach_images(result, moved, result, records)

    def _error_review(self, step, result, on_sent, *, failed=True):
        """A failed verification may arrive in a later, motion-free Python call."""
        from .grasp_review import grasp_review
        from .views import review_frames, review_sheet

        capture = getattr(getattr(self.robo, "_backend", None), "_capture", None)
        if capture is not None and self.images == "on-sim-step":
            try:
                review = grasp_review(capture, self.robo._ledger.records, step, failed, self._reviewed_grasps)
                if review is not None:
                    if not review:
                        return None
                    first, end, selected, sheet, caption = review
                    if not sheet:
                        result["grasp_review"] = caption
                        return None
                    label = f"grasp_{first:04d}_{end:04d}_review.jpg"
                    on_sent[label] = capture.on_delivery(selected)
                    return label, sheet, {"grasp_review": caption}
            except Exception as exc:
                result.setdefault("image_warnings", []).append(f"Grasp review step {step}: {exc}")
        if not failed or step in self._reviewed_steps:
            return None
        try:
            frames = (capture.candidates(step) if capture
                      else self.robo.sim_frames(step=step))
            selected = review_frames(frames)
            strip = review_sheet(selected, step=step)
            if strip:
                self._reviewed_steps.add(step)
                label = f"step_{step:04d}_error_review.jpg"
                if capture is not None:
                    on_sent[label] = capture.on_delivery(selected)
                return label, strip, None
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
        review_contexts = {}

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
                if image_return is None and (failed or policy == "on-sim-step"):
                    review = self._error_review(step, result, on_sent, failed=failed)
                    if review:
                        label, strip, context = review
                        attach(label, strip)
                        if context:
                            review_contexts[label] = context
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
        contexts = [review_contexts.get(label) for label in attached] if review_contexts else []
        return ArmResult(result, images, image_cameras, image_contexts=contexts, on_sent=on_sent,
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
## Planning and summaries

Plan (before the first tool call)
- Give the goal and a numbered plan in dependency order with observable completion criteria.
  Include useful overlaps and any required final robot state. If facts are
  missing, identify the measurement and refine the plan before motion.
- Use the first Python call for planning and any needed measurements.
  Register the plan before motion. Keep the full plan in the harness.

Summary (after every tool result)
- State what changed, the evidence and any uncertainty. Report only changed
  milestone IDs and statuses.
- If contact moved a part that should stay fixed, pause. Before another
  motion, log the drift in verify.check with the bracing hand, contact and
  opposing direction, or explain how you will secure the part another way.
- Next step and where to stop for observation. If both hands have work, name
  the pair or the dependency that prevents overlap. Keep this brief.

## Planning principles

When a grasp, transfer or sequence is unclear, consult `robo.demo()` before
committing or repeating a miss. Read the head grid in time order. Use the
approximate gripper events below it to find contacts between sampled frames.
If needed, inspect all three views with `robo.demo(frames=[35, 40])` or
`robo.demo(start=30, end=60, count=6)` (inclusive, up to 8 frames). Use demo
frame numbers starting at 0. Keep the same example when following up, or
try `example=2` for another. These are reference scenes. Measure and plan
in the live scene. Never replay a trajectory. If unavailable, proceed unaided.

Batch cheap measurements on an unchanged scene. Path checks can be slow.
For `robo.preview_both`, rank candidates by geometry, clearance and previous
results. Test at most four total before reassessing, best first. Stop at the
first suitable path. Avoid Cartesian grids and nested sweeps. If none works,
use the refusal to change the approach, contact or hand. Reuse checks only
while the starting state and commands match.

In paired commands use dict(hold=True) for a stationary hand maintaining
its grip. A gripper-only side takes OPEN or CLOSE. KEEP is valid only with xyz.

Reuse variables. Print only useful results. Assign plan updates to a variable
to avoid echoing the plan. End the call whenever the next decision needs
new evidence. Use one motion at a time at such boundaries, including a paired
motion when both hands can act independently.

Before each motion, look one milestone ahead for useful work for both hands.
Prefer `robo.move_both` when both can start now and their paths, loads and
views remain clear even if one finishes early. Separate calls run serially.
Reconsider pairing after every lift, release, withdrawal or change of hand.

- Overlap a clear approach with wrist positioning, transport with preparation,
  or withdrawal after release with the next approach or reset. Leave an idle
  arm still if moving adds no value.
- If one action depends on the other, look for a shorter independent segment
  up to the first observation or contact. Keep uncertain contact, slip
  recovery and transfers of support sequential.
- If reach or arm separation is uncertain, use `robo.preview_both`. Execute
  a feasible pair in the same call when the scene is clear. Check obstacles,
  loads and visibility yourself. Both grip commands start immediately.
  Pass the paired result to `verify.check_result` and inspect both outcomes.

## Motion rules

Apply the relevant guidance to the scene. Adapt the sequence to the task.

### Support during contact

Before pushing, pulling, turning or inserting, identify what should move,
what must stay fixed and what resists the force or torque. Compare the moving
part against its base and the base against the scene. If the base can slide
or tip, use the free hand to brace a firm surface against the expected drift.
Keep clear of moving parts, pinch points and the other arm's path.

Establish support first. Hold it while the other hand makes a small test
motion. If the base shifts, stop and revise the support before retrying.
Verify stability before continuing. Release only when the result holds.

### Grasp and test

- For difficult grasps, compare candidate contacts and briefly justify the
  choice. Treat material and friction as uncertain from appearance alone.
  Prefer rigid opposing surfaces, broad pad contact or a feature that bears
  weight. Among stable contacts, reduce torque about the grip by considering
  the centre of mass and heavy ends. The geometric centre can be a poor
  contact. Check reach, placement and finger withdrawal.
- Choose the approach direction and the jaw closing axis separately.
  For thin or slippery parts compare top, angled and side approaches.
  Prefer side entry when it seats the pads deeper or supports the load.
  Compare a thin pinch with closing across a wider span. A wider rigid
  span can improve squeeze if both jaws fit and resist sliding. Changing
  approach alone does not increase friction.
- Move to a pre-grasp position near the target. Check alignment and advance
  until the contact lies near the middle of both finger pads. Before closing,
  check actual depth, clearance from supports and neighbours, and whether
  closing could push the part out. If only the tips reach, adjust the grasp.
- Zero opening can still hold a thin part. Treat holding=None as uncertain
  and True as possible contact. Inspect both pads before retrying. For a risky
  lift keep orientation fixed and test just clear of support. Confirm the
  intended object follows and stays seated. Consider help from the free hand.

### Lift and transport

Before moving sideways, estimate `highest_z` across the full swept width,
including obstacles, the destination support and its edges. Plan
`carry_z >= highest_z + offset_below_grasp + margin` at the grasp point.
`offset_below_grasp` is the largest plausible vertical drop from the grasp
point to any part of the load or fingers, allowing for tilt, swing and settling.
Aim for about 0.05 m of free space when feasible. Increase the margin with
uncertainty. Bound hidden geometry or inspect another view.

Lift clear before crossing an edge. Check actual height and hold. Record
estimated clearance and assumptions in the lift evidence. If clearance
is insufficient, lift higher within reach, reroute or change the grasp.
Recheck after rotation or scene changes. For risky transfers use short
level segments and compare wrist contact and opening to the last secure hold.

### Miss, slip or obstruction

If the load shifts toward the tips or the fingers keep closing, pause lateral travel.
If possible lower an unstable load onto clear support. Locate a lost object again.

On a suspected failure, inspect the grasp review if present. Compare the
approach view with available frames through closure, lift and later motion.
Track the object relative to both pads. Match the first visible loss of
contact to the opening trend, citing the relevant step and frame. Distinguish a missed
or shallow grip, squeeze-out, later slip, collision and unreachable motion.
A narrow opening or a reached pose alone cannot establish the outcome.

Record a failed grasp with `verify.check(milestone_id, ok=False, evidence=...)`
on the active milestone. If you need a review, end that call before moving again.
If views are missing or ambiguous, obtain evidence where possible.
Before retrying, give the evidence, likely cause or uncertainty, one change
and how to test it. For contact failure, change depth, angle or grasp point
as warranted. Avoid repeating an unchanged failed attempt.

### Placement

Align the held object over the destination while clear. Recheck the offset
from the pads to its bottom. For a supported placement, descend toward
support height plus that offset at the grasp point. Allow room for opening
and withdrawal. Confirm support before releasing, withdraw clear before
moving sideways and verify stability afterward.

### Insertion

Align outside the opening. Move the other hand to a suitable observation position
if needed. Insert only after alignment is confirmed. Recheck before advancing
if resistance or occlusion makes the fit uncertain.

### Handoff and finish

Check which hand can both pick and finish. If a transfer is needed, plan
both contacts before picking. Leave enough exposed surface for both
receiving pads to seat past a rounded or tapered edge. If closing pushes
the object back, change the contact or regrasp before trying again.
Present it in shared reach. Consider approaching from opposite sides.
Allow room for both pads, their opening strokes, cameras and withdrawal.
If blocked, change the presentation. Check obstacles and the carried load
visually. The paired check approximates arm and hand geometry only.

Use `robo.handoff(giver, stage, ...)` one stage per observation. For example,
with the left hand holding, stage the right using 'open' (optional opening)
and 'approach' (pose=dict(xyz=..., pitch=..., yaw=..., roll=...)). Use
preview=True to check a stage. 'close' keeps the giver gripping. Inspect
both wrists and openings for opposing contact on the object. If the receiver
misses, reopen it and adjust. Otherwise call 'release' with evidence describing
its secure grasp. If holding=None, add confirmed=True only after visual
confirmation. Keep the giver closed while uncertain. Check retention,
then 'withdraw' the giver along a clear
path. Verify the object follows the receiver on a small test move.

If staging on a support, first verify the next grasp, including clearance
under the intended contacts. Avoid laying a thin object flush when that
would hide its only graspable edges. Prefer a stable tilt or exposed edge.

At the end, read the task description for the final state it requires.
If the object must stay held or engaged, do not open, withdraw or home in
a way that undoes it. If both hands must open and return, pair independent
actions where clear. Confirm the object and robot state before reporting success.
"""


CELLS_CONTRACT = """\
# How you control the robot

Use `python(code)` to control {robot_blurb} via `robo` ({cls}{svc}).
Variables, helpers and imports persist. You have `np`, `math`, `time`,
`log(value)` and `display(image)`. {feedback_note}

{image_note}

{module_note}
Use installed libraries and workspace modules. Check public signatures
with `inspect.signature(fn)` if needed. Use only permitted episode inputs.
Keep files in the workspace. Avoid private state, shell commands, network
access and package installation.

# How the episode is scored

{scoring_head}
{scoring_tail}

# Interaction protocol
{interaction_protocol}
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
        "Normally omit image_return. Inspect the latest overview. The head view is on "
        "the left. On the right, the left wrist is above the right wrist. A failure or suspected slip may "
        "add up to six chronological three-view panels. Grasp reviews span closure "
        "and later motion. L/R are measured openings. Similar frames may be skipped. "
        "Use the labelled step and sim frame, e.g. "
        "`robo.show('cam_left_wrist', step=2, sim_step=3)`. "
        "Explicit image_return overrides can suppress automatic reviews."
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

#: What a tool result holds besides images, per feedback mode.
FEEDBACK_NOTES = {
    "pure": (
        "The tool returns printed output, errors and the value of a trailing expression. "
        "Read robo.state() when needed. Keep large arrays in Python."
    ),
    "rich": (
        "The tool returns stdout, stderr, the exception if any, the value of "
        "a trailing expression, the ledger of primitive calls made during "
        "the call and the robot state."
    ),
}


#: The scoring bullets. RoboDojo judges the scene the episode
#: leaves behind and reports nothing meanwhile.
SCORING_NOTES = (
    "The benchmark scores after the episode. Judge progress from images and robot state.",
    "Call `finish` with success once verified, or failure or stuck if unable to proceed.",
)


BUDGET_MODES = ("wall", "calls")


#: Wording used when a caller does not pass a robot adapter's own words.
DEFAULT_ROBOT = {
    "robot_blurb": "a dual-arm ARX-X5 robot in the RoboDojo benchmark",
    "cls": "RobodojoOfficialColourRobot",
    "svc": " with a SAM3 segmentation service",
    "show_examples": (
        "`robo.show('cam_head')`, `robo.show('cam_left_wrist')` or "
        "`robo.show('cam_right_wrist')`"
    ),
}


def arm_contract(
    *,
    budget_s: int | None = None,
    max_env_steps: int | None = None,
    images: str = "on-motion",
    feedback: str = "rich",
    budget_mode: str = "wall",
    robot: dict[str, str] | None = None,
) -> str:
    """Render the contract: how the agent controls the robot and how the episode is scored.

    Budget arguments remain accepted for older callers. Runtime limits stay
    private because a configured fallback may differ from the simulator limit.
    """

    if budget_mode not in BUDGET_MODES:
        raise ValueError(f"budget_mode must be one of {BUDGET_MODES}, got {budget_mode!r}")
    words = dict(DEFAULT_ROBOT, **(robot or {}))
    scoring_head, scoring_tail = SCORING_NOTES
    return CELLS_CONTRACT.format(
        module_note=module_note(),
        image_note=IMAGE_NOTES[images].format(show_examples=words["show_examples"]),
        feedback_note=FEEDBACK_NOTES[feedback],
        scoring_head=scoring_head,
        scoring_tail=scoring_tail,
        interaction_protocol=INTERACTION_PROTOCOL,
        **words,
    )


def robot_words(adapter: Any) -> dict[str, str]:
    """Contract wording for a :class:`GCWM.robots.RobotAdapter`."""

    phrase = getattr(adapter, "services", "") or ""
    return {
        "robot_blurb": adapter.blurb,
        "cls": adapter.robot_cls.__name__,
        "svc": f" with {phrase}" if phrase else "",
        "show_examples": adapter.show_examples,
    }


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
