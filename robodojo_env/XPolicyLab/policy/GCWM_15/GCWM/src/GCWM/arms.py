# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The agent's tools and its contract.

:class:`ArmToolkit` exposes the agent's tools through ``get_tools_spec`` and ``execute_tool``:
``python(code)``, which runs the code in a *persistent* namespace where ``robo`` lives (like a
notebook: variables and functions defined in one cell are available in the next),
``finish(status, summary)`` and ``give_up(reason)``. Every tool result is text (stdout, errors, optionally the ledger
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

from ._backend import EVIDENCE_PAUSES, EpisodeFinished, MotionPaused, VisualEvidenceRequired, motion_failure
from ._robot import RobotBase
from .milestone_status import review_reason
from .preview_search import PreviewSearchStopped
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
FINISH_HOLD_STEPS = 10


@dataclass
class ArmResult:
    """What a tool hands back: ``result`` (dict) and images, also as content blocks."""

    result: dict[str, Any]
    images: list[bytes] = field(default_factory=list)
    image_cameras: list[str | None] = field(default_factory=list)
    image_contexts: list[dict[str, Any] | None] = field(default_factory=list)
    on_sent: dict[str, Callable[[], None]] = field(default_factory=dict)
    overview_sources: dict[tuple[int, str], str] = field(default_factory=dict)
    # An observed execution issue and the composite image that shows it.
    review_images: dict[int, str] = field(default_factory=dict)
    preview_stall: dict | None = None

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
            label = labels[index]
            if self.review_images.get(source.get("native_step")) == action:
                self.review_images[source["native_step"]] = label
            self.image_contexts[index] = {**context, "also_action": action}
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
        return not any(key in self.result for key in ("error", "exception", "skipped_after"))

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


def _motion_issue(record) -> bool:
    return motion_failure(record) is not None


def _motion_outcome(record, *, measurements: bool) -> dict:
    summary = record.summary
    outcome = {"action": record.tool}
    if arm := record.kwargs.get("arm"):
        outcome["arm"] = arm
    for key in ("step", "reached", "blocked"):
        if summary.get(key) is not None:
            outcome[key] = summary[key]
    if measurements and summary.get("arms"):
        outcome["arms"] = summary["arms"]
    checks = summary.get("milestone_checks", ())
    if len(checks) > 1:
        outcome["milestones"] = {check["arm"]: check["id"] for check in checks}
    if measurements:
        for key in ("dist_to_target_m", "opening_before", "opening", "width_m", "holding",
                    "estimated_depth", "lateral_error"):
            if summary.get(key) is not None:
                outcome[key] = summary[key]
    if reason := (record.error or summary.get("reason") or summary.get("ik_error")):
        outcome["reason"] = str(reason)[:300]
    return outcome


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
        self.review_give_up: Callable[[str, list | None], dict] | None = None
        self.milestone_recorder = None
        if (ledger := getattr(robo, "_ledger", None)) is not None:
            ledger.preview_plan = lambda: self.milestone_recorder.context() if self.milestone_recorder else {}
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
                "Report success when observations confirm the requested outcome and final state. "
                f"Finish automatically holds both arms and grips for up to {FINISH_HOLD_STEPS} final simulation steps. "
                "Use give_up to request an early stop for an unattainable task."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["success"]},
                    "summary": {"type": "string", "description": "one or two sentences"},
                },
                "required": ["status", "summary"],
            },
        }
        main = {
            "name": "python",
            "description": (
                "Run Python with robo in a persistent session. When the call returns a camera "
                "overview, use it to choose any original views you need next."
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
        give_up = {
            "name": "give_up",
            "description": "Request approval to stop early. Approval starts a checked return of both arms.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Observed blocker, attempts and remaining options."},
                    "avoid": {"type": "array", "description": "Optional world-space boxes for the return path.",
                              "items": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}},
                },
                "required": ["reason"],
            },
        }
        return [main, finish, give_up]

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ArmResult:
        with self._lock:
            if self.finish is not None:
                return ArmResult({"error": "The episode has already finished."})
            image_return = input_dict.get("image_return")
            if image_return is not None and image_return not in IMAGE_RETURN_MODES:
                return ArmResult({"error": f"image_return must be one of {IMAGE_RETURN_MODES}"})
            self._image_return_override = image_return
            capture = getattr(self.robo._backend, "_capture", None)
            # Primitive telemetry is emitted while the Python cell is still
            # executing.  The ledger hook uses this context to associate each
            # primitive with its cell before the final calls.jsonl is written.
            next_cell = self._cell_index + 1 if name == "python" else None
            self.robo._ledger.set_context(
                cell=next_cell, tool=name, check_motion=self._changed_grasp,
                bind_action=getattr(self.milestone_recorder, "bind_action", None),
            )
            started = time.perf_counter()
            calls_before = len(self.robo._ledger)
            steps_before = self.robo._backend.env_steps()
            try:
                if name == "finish":
                    result = self._finish(input_dict)
                elif name == "give_up":
                    result = self._give_up(input_dict.get("reason"), input_dict.get("avoid"))
                elif name == "python":
                    result = self._python(str(input_dict.get("code", "")))
                else:
                    result = ArmResult({"error": f"unknown tool: {name}"})
            except Exception as exc:  # noqa: BLE001 - never crash the server
                result = ArmResult({"error": f"{type(exc).__name__}: {exc}"})
                if self.robo._ledger.motion_pause:
                    result.result["motion_pause"] = self.robo._ledger.motion_pause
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
                            if (review_reason(milestone) and step is not None
                                    and self._image_return_override is None
                                    and self.images == "on-sim-step"):
                                if camera == "overview":
                                    result.review_images.setdefault(step, label)
                                review = self._error_review(step, result.result, result.on_sent)
                                if review:
                                    review_label, strip, review_context = review
                                    result.review_images[step] = review_label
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
            result.preview_stall = self.robo._ledger.finish_previews(
                eligible=name == "python" and result.ok and not (
                    moved_flag or steps_delta or result.review_images or result.result.get("motion_pause")
                )
            )
            self.robo._ledger.set_context()
            self._image_return_override = None
            if flags:
                self.sandbox_flags.append({"turn": len(self.turns) - 1, "flags": flags})
            return result

    # -- tools ----------------------------------------------------------------

    def _finish(self, args: dict[str, Any]) -> ArmResult:
        if args.get("status") in ("failure", "stuck"):
            return self._give_up(args.get("summary"), args.get("avoid"))
        if args.get("status") != "success":
            return ArmResult({"error": "Use finish for observed success or give_up for an early stop."})
        if self.milestone_recorder is not None and (pending := self.milestone_recorder.pending_acceptance()):
            return ArmResult({"error": "Resolve the listed milestone checks before finish.",
                              "pending_milestones": pending})
        # Advance physics while keeping the current pose and grip commands.
        # Native wait stops early on a terminal observation or exhausted budget.
        try:
            hold = self.robo.wait(FINISH_HOLD_STEPS)
        except EpisodeFinished as exc:
            hold = {"truncated": True, "interrupted": exc.reason}
        else:
            if self.milestone_recorder is not None and (pending := self.milestone_recorder.pending_acceptance()):
                return ArmResult({"error": "A required end state changed during the final hold.",
                                  "pending_milestones": pending, "final_hold": hold})
        self.finish = {
            "status": str(args.get("status", "")),
            "summary": str(args.get("summary", "")),
            "final_hold": hold,
        }
        return ArmResult({"ok": True, **self.finish})

    def _give_up(self, reason: str, avoid: list | None) -> ArmResult:
        if not isinstance(reason, str) or not reason.strip():
            return ArmResult({"error": "Describe the observed blocker and the approaches already tried."})
        if self.review_give_up is None or self.turn_budget_exhausted:
            return ArmResult({"error": "Give-up approval is unavailable."})
        decision = self.review_give_up(reason.strip(), avoid)
        if decision.get("approved") is not True:
            return ArmResult({"give_up_review": decision})
        before = self._snapshot()
        try:
            home = self.robo.home(arm="both", avoid=avoid)
        except EpisodeFinished as exc:
            return ArmResult({"give_up_review": decision, "episode_finished": exc.reason})
        except Exception as exc:
            return self._feedback(before, {"give_up_review": decision, "error": f"Home failed: {exc}"})
        feedback = {"give_up_review": decision, "home": {
            "reached": home.reached, "blocked": home.blocked, "truncated": home.truncated,
            "reason": home.reason, "steps_used": home.steps_used,
        }}
        if home.truncated or home.blocked or not home.reached:
            feedback["error"] = "Both arms must reach home before abandonment can finish."
            return self._feedback(before, feedback)
        self.finish = {"status": "abandoned", "summary": reason.strip(), **feedback}
        return ArmResult({"ok": True, **self.finish})

    def _snapshot(self) -> tuple[int, int | None]:
        return len(self.robo._ledger), self.robo._backend.env_steps()

    def _feedback(self, before: tuple[int, int | None], extra: dict[str, Any]) -> ArmResult:
        calls_before, steps_before = before
        records = self.robo._ledger.records[calls_before:]
        moved = any(r.stateful for r in records)
        result: dict[str, Any] = dict(extra)
        if self.robo._ledger.motion_pause and "episode_finished" not in result:
            result = {"motion_pause": self.robo._ledger.motion_pause, **result}
            self._image_return_override = None
        if self.feedback == "pure":
            actions = [r for r in records if r.stateful]
            if actions:
                result = {"motion": _motion_outcome(actions[-1], measurements=True), **result}
                earlier = [_motion_outcome(r, measurements=False) for r in actions[:-1] if _motion_issue(r)]
                if earlier:
                    result["motion"]["earlier_issues"] = earlier[-3:]
                    if len(earlier) > 3:
                        result["motion"]["earlier_issue_count"] = len(earlier)
            return self._attach_images(result, moved, {}, records)
        steps_after = self.robo._backend.env_steps()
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

    def _changed_grasp(self, record):
        from .grasp_review import changed_grasp

        capture = getattr(self.robo._backend, "_capture", None)
        step = record.summary.get("step")
        if (self.images == "on-sim-step" and step is not None
                and 0 <= step < len(getattr(capture, "records", ()))):
            return changed_grasp(capture, self.robo._ledger.records, step, self._reviewed_grasps)
        return None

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
        review_images = {}
        pause = result.get("motion_pause") or {}
        needs_evidence_view = pause.get("kind") in EVIDENCE_PAUSES
        pending_endpoint_cameras = set()

        def attach(label, data, camera=None):
            attached.append(label)
            images.append(data)
            image_cameras.append(camera)

        if moved and policy in ("on-sim-step", "on-motion", "on-primitive"):
            for record in actions:
                step = int(record.summary["step"])
                motion_issue = _motion_issue(record)
                stopped_here = not needs_evidence_view and pause.get("step") == step
                failed = (motion_issue or stopped_here
                          or (not pause and record is actions[-1] and bool(result.get("exception"))))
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
                            if motion_issue or stopped_here:
                                review_images[step] = label
                            if image_return != "all":
                                overview_sources[step, views.frame_digest(frame["images"])] = label
                            if capture is not None:
                                on_sent[label] = capture.on_delivery([frame])
                            if needs_evidence_view and step == pause["step"] and (index is None or frame.get("endpoint")):
                                pending_endpoint_cameras.update(frame["images"])
                        except (OSError, ValueError, TypeError) as exc:
                            result.setdefault("image_warnings", []).append(str(exc))
                if image_return is None and (failed or policy == "on-sim-step"):
                    review = self._error_review(step, result, on_sent, failed=failed)
                    if review:
                        label, strip, context = review
                        attach(label, strip)
                        if motion_issue or stopped_here or not failed:
                            review_images[step] = label
                        if context:
                            review_contexts[label] = context
        if needs_evidence_view and capture is not None and pause["step"] == capture.index(-1):
            step = pause["step"]
            available = capture.delivered_endpoint_cameras(step) | pending_endpoint_cameras
            if set(views.CAMERAS) - available and (not available or pause.get("issue") != "argument_format"):
                try:
                    current = capture.snapshot(step)
                    if current.keys() - available:
                        label = f"step_{step:04d}_final_overview.jpg"
                        attach(label, views.overview(current, step=step))
                        on_sent[label] = capture.on_delivery([dict(step=step, images=current)])
                        overview_sources[step, views.frame_digest(current)] = label
                except (OSError, ValueError, TypeError) as exc:
                    result.setdefault("image_warnings", []).append(f"Contact view step {step}: {exc}")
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
                         overview_sources=overview_sources, review_images=review_images)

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
        except PreviewSearchStopped:
            pass  # Running out of preview candidates is a planning result.
        except (MotionPaused, VisualEvidenceRequired):
            pass  # _feedback reports the first failed action and its observation.
        except EpisodeFinished as exc:
            extra["episode_finished"] = exc.reason
        except SystemExit as exc:
            extra["exception"] = f"SystemExit: {exc}"
            self.robo._ledger.pause_motion("python", extra["exception"])
        except Exception as exc:  # noqa: BLE001 - reported to the agent
            self.robo._ledger.pause_motion("python", f"{type(exc).__name__}: {exc}")
            extra["exception"] = _trim(traceback.format_exc(), 4000)
        search = self.robo._ledger.preview_search
        if search is not None and search.stopped:
            extra = {"preview_search": search.stopped, **extra}
        history = self.robo._ledger.preview_feedback(stopped=bool(search and search.stopped))
        if history:
            extra["preview_history"] = history
        extra["stdout"] = _trim(stdout.getvalue())
        extra["stderr"] = _trim(stderr.getvalue())
        extra["elapsed_s"] = round(time.perf_counter() - started, 2)
        return self._feedback(before, extra)


INTERACTION_PROTOCOL = """\
## Plan and act

At the start of a multi-stage task, compare working in place with
repositioning a movable support or target closer to the robot and within
shared reach. For repeated placement on a movable base or a delivery near
reach limits, use `robo.preview_layouts` before the first grasp. Protect the
support, part and neighbours first. Start with default shifts and `pickup`.
Compare transport from a fixed pickup exit clear of adjacent objects to
the destination approach. Back out along the entry before crossing a crowded
area. For a common blocker fix the exit first. Refine shifts only if needed.
If a nearer layout avoids a collision, transfer or regrasp, check moving the
support there first. Prefer it when safe and simpler. State the choice and why
in one sentence. Preserve a clear head view of contacts.
Respect fixed locations, completed work and required support.
Check the relocation first. After moving, remeasure moved features and
update their obstacle boxes, then preview the actual route.

1. Choose a skill for the next action. A milestone may require several skills.
   When continuing, report only a changed decision, milestone status or new evidence.
   If nothing changed, call the tool directly.
2. Gather independent observations for one decision in a single call. Reuse
   stable measurements. Mark features, compare matches and fit geometry in the
   same cell. For ambiguous matches, request a view that distinguishes them.
3. Branch on results in Python. After a successful preview, execute in the
   same call only if the start and target are unchanged and all required
   evidence is available. Stop for a new view whenever the next decision
   depends on it, especially after a precision approach or test lift.
   Stop on refusal, partial motion, unexpected contact or review.
4. Save results in variables. Print only new information needed for the
   decision, including uncertainty for measurements.

## Skills

A skill is a high-level guide. Start each with one dictionary containing
`milestone` (ID), `skill`, `phase`, `args` and `check` (expected observation).
Keep routine motions within the parent skill. One phase can span several calls.

| Skill | Example args | Example check | Atomic phases |
| --- | --- | --- | --- |
| Grasp | `{"arm":"left","object":"part","grasp_part":"sides","entry":"above","closing_axis":"across width","gap_mm":"g"}` | Both pads contact opposite faces | open → approach → align → close → check |
| Pick | `{"arm":"left","object":"part","grasp_part":"sides","entry":"above","closing_axis":"across width","gap_mm":"g","grasp_xyz":"p","grasp_depth_m":"d"}` | Part follows the pads | grasp → test lift or pull → check → lift clear |
| Place | `{"arm":"left","object":"part","target":"support","relation":"centered","orientation":"level","carry_z":"z","release_when":"fully supported"}` | Pose holds after release | transport → align → lower → check support → release → retreat |
| Carry | `{"object":"load","left_contact":"left edge","right_contact":"right edge","target_pose":"goal_pose","support":"base"}` | Both ends move together | grip both sides → test lift → move together → lower → check support → release |
| Hold | `{"arm":"left","object":"base","contact":"side","motion":"turn with right hand","release_when":"stable"}` | Contact holds as the other hand works | brace → confirm → support through motion → disengage |
| Transfer | `{"object":"part","giver":"left","receiver_contact":"free end","pose":"receive_pose"}` | Receiver alone supports the load | open → approach → close → check → release → check → withdraw |
| Insert | `{"arm":"right","target":"entry_xyz","direction":"inward_axis","depth":"d","tip_offset":"offset"}` | All contacts seat at the required depth | approach → align → check → advance → inspect |
| Home | `{"arm":"both","avoid":"boxes"}` | Requested joints reach their initial positions | clear path → preview → return → check |

Use variables for measured values in the dictionary. Put the numbers in Python.

## Motion calls

Execute in Python using only the listed APIs. Grip commands apply at motion start.
If release depends on arrival, open separately. Turn only for reach, contact,
clearance or a required pose. Match preview and execution tolerances.

## Arm coordination

Before each motion, check ready milestones for work each hand can do.
Before taking a second load, plan both releases. If a precision step needs
an observer, stagger independent pickups. Once aligned or
in contact, keep that hand on its task through local correction and release
unless blocked or unsafe. Secure the load before switching tasks.
Pair independent moves in `robo.move_both`, including a retreat with the next
approach. Both paths must stay clear whichever hand finishes first.
If paths converge, use a shorter independent segment or take turns.
Check both results. Preserve the other grip if one fails.

When the hands advance different milestones, use
`robo.move_both(left, right, milestones=dict(left=left_id, right=right_id))`.
Map both moving hands whenever multiple milestones are active. For a shared
outcome, use the same ID. Include gripper-only commands and omit a side
using `dict(hold=True)`. For single-arm calls without a mapping, set
`plan.set_next(mid)` to that hand's actual goal, including grip commands.

## Contact views

Prefer paths that avoid blocking the target or working feature in `cam_head`
throughout the motion. Check the head and working wrist first.
Move the other wrist for a better view only during precision work, when a
critical detail remains hidden. That hand must be empty and unassigned.
Never turn a loaded hand for a camera view.

For precise Pick, Place, Transfer or Insert, use `robo.approach_gap` with the
working direction and clearance. If `alignment` is `uncertain` or `unknown`,
hold the working pose and remeasure. For `offset`, realign in free space.
`aligned` alone does not prove contact.

## Path checks

Box obstacles and completed work, leaving openings clear. Update shifted boxes.
Protect placed objects before checking retreat.

Compare up to four distinct routes in one `robo.preview_routes` call, best first.
Submit only alternatives that preserve the intended contact and support.
For tight fits, check the full entry including any preceding turn.
Stop searching once a route passes preview and fits the intended contact.
When evidence is complete, run its first move in the same Python call.
After drift or a route change, recheck the object's required face, orientation,
contact and support. Reject reachable routes that lose these conditions.
If the hand hits before stable contact, change the approach, grip or setup.
Keep obstacles protected. Stop small variations of the same blocked entry.

### Preview API

Check reachability and collision risk without moving. Inspect unmodelled contacts
visually. For Transfer, Insert and Home use `preview=True`.

## Motion rules

Plan the contact point, direction, support and stopping condition.
Reassess after contact, lift, release or transfer. Omit `speed` in clear space.
Slow down for precision work, brief contact or an unstable load.
Use `robo.wait` for settling or an external response. If nothing changes,
check the trigger before waiting again.

### Grasp

- Plan back from release and withdrawal. Choose a grasp that can reach both
  poses with the intended orientation. Before staging, check the next grasp
  and route. Choose the closing axis across opposing faces or a load-bearing
  feature, with visible pad contacts and clearance from supports.
- Measure `grasp_depth_m` along the entry direction from the near edge to
  the intended pad midpoint. Use that midpoint as `grasp_xyz`. Aim for enough
  pad overlap with fingertip and palm clearance. Remeasure if depth is
  uncertain, views disagree or the target shifts.
- Use the upper width estimate across the widest section. Add centering
  uncertainty plus clearance on each side. Check the outer faces of both open
  fingers along the entire entry path. In tight spaces refine width and centre
  or change the grasp. Never narrow below the required gap to pass collision
  checks. Keep that gap through the approach. Turn in free space
  and hold orientation through closure. Preview any suggested half-turn and entry
  together as a new route.
- Specifying an opening enables `robo.grasp_check`. With default opening,
  arm it with `robo.grasp_check(arm)` before a tight, obscured or previously
  missed grasp. Stop after entry. If the target shifted against a fixed reference,
  back out with the jaws open and realign to its new pose.
- Inspect the latest wrist view. If a face is hidden or overlap is uncertain,
  change view or realign. Close in a separate command once both pads straddle
  the target at grasp depth and the check passes.

### Pick

For large or slippery objects, choose a stable grip near the centre of mass
or on a load-bearing edge with broad pad contact. For off-centre loads,
support the far end with the free hand or pivot on a stable support.
Use Carry if one hand cannot prevent slip or twist.

Apply Grasp, then close. Make a small test lift or a short pull along a clear
path at fixed wrist orientation and end the call. Continue only if the returned
views show motion relative to the support while the object stayed fixed relative to both pads.
If the view is unclear, inspect another angle.

### Place

1. Inspect hidden obstacles. Estimate `highest_z` across the swept width
   including destination edges. Use `carry_z >= highest_z + offset_below_grasp + margin`.
   Include tilt and swing at the lowest load or finger point. Allow for measurement
   error and tracking deviation. Check grip and clearance before crossing. If clear,
   move directly above the destination. Otherwise lift higher or reroute.
2. After turns or contact, compare the load with the pads. Lower to support
   height plus the pad-to-bottom offset. Check wrist, finger and retreat clearance.
3. Confirm support at the destination. For a precision fit, check each independent
   contact before release, including the far edge. If hidden, keep the grip and confirm seating
   from a view that exposes it. If needed, measure the axial gap.
4. Before opening, run `robo.contact_check` with `"release"` for precision fits
   and after insertion. A `holding=True` grasp made with `gap_mm`, `opening` or
   `grasp_check` also requires it, even on an open surface. For ordinary flat
   placement, use `flat_support=True` when visible edges confirm support.
   A top face alone cannot confirm support. No side view is needed just to see the underside.
   Open in place to the required final gap when clear. Recheck before widening
   a staged release. Read back the opening before retreat. Pose arrival alone
   does not prove the jaws arrived.
5. Check depth, orientation, stability and disengagement before retreat. Near a
   tolerance limit, remeasure the same relation from another view. Regrasp only
   if the result, including its uncertainty, falls outside the allowed range.
   After a verified partial release, clear the detached payload, back straight
   out with KEEP and `path="line"`, then finish opening in place once clear.

### Carry

Balance one load between two grips under one shared milestone. Leave room
to withdraw. Test lift together and inspect both ends. Derive both targets
from each new load pose. Keep each grip fixed relative to a rigid load.

Register the load once. For sustained contact of the other hand, pass
`contact=dict(arm=other, obstacle=payload_name, body="gripper", start=0)`
to both `robo.preview_both` and `robo.move_both` on each short segment.
Use `"left_payload"` or `"right_payload"` for the registered arm.
Replan if one contact pair is insufficient.

Use paired lines with `robo.KEEP`. Compare `joint_targets` counts and slow
the shorter side or subdivide. The shorter path waits. On slip, twist or
partial motion, stop and restore support. Confirm both ends are supported
before a separate release and check stability.

### Hold

Decide what should move, what must stay fixed and what resists force or
torque. Brace a sliding or tipping base against the expected drift. Avoid
pinch points, moving parts and the other arm's path.

Establish support first. Call `robo.hold(arm)` once to maintain that hand's
joint and grip targets. It neither moves the arm nor grasps the object.
For coordinated motion, give both arms targets in the same `robo.move_both`
call with `robo.KEEP` on the supporting hand. Use `dict(hold=True)` only for
stationary support.

Watch both contacts. On slip, report the lost outcome. Log drift and a
revised brace (hand, contact and direction). Verify stability before continuing.
Track a rigid working tip with `robo.held_tip`. When supported and clear,
call `robo.hold(arm, active=False)` before opening or withdrawing.

### Transfer

Execute one handover stage per call. Leave the receiver a clear grasp site in
shared reach, often from opposite sides. Allow room to open and retreat.
Measure tight gaps. Arrange views before closing. Between close, release and
withdrawal, inspect without moving either hand. Any intervening motion
invalidates the previous stage. Update the payload. Test that the object
follows the receiver.

### Insert

Make one correction or inward stroke per call.

- Brace any moving receiver. Choose a pose that keeps the entrance in the
  working wrist's view while preserving the insertion axis. After alignment,
  match each leading feature to its own entrance in two current views.
- Advance only when all pairs are visible and aligned within clearance,
  including measurement uncertainty. Otherwise hold clear and realign or
  change view. Recheck every pair.
- Preview each stroke with `preview=True`. Require both `feasible` and
  `predicted_reached` for corrections and advances. Before advancing, use
  `robo.contact_check` with `"insert"`. Execute the checked arguments with
  `preview=False`.
- Use short strokes for tight fits. Re-mark after each correction or stroke.
  Increase `depth` only after a successful advance and measured progress at every pair.
  Compare travel with `result = robo.approach_gap(views, direction, step=s, previous=before)`.
  On stall, slip or one-sided contact, support the load and remeasure.
- Keep before and after views of required crossings. Follow Place before
  release. Withdraw only when the load stays seated.

### Home

Return the selected arms to their initial joint angles in one call, preserving
grip commands. Check the path with all registered boxes and no contact exceptions.

## Unexpected outcomes

Stop on failure. Read the diagnosis before choosing the next action. If a
view contradicts the expected result even with reached=True, report
`verify.check(milestone_id, ok=False, evidence=...)` and end the call.
This reopens a regressed milestone. For possible disturbance to completed work,
use `plan.recheck(ids, reason=...)` and verify again.
Restore any reopened final hand condition before finishing.

Find the first sign of trouble by step and frame. Use `robo.show` for detail.
Compare pad contact, measured opening and load motion. If unsure, keep the
grip and check another angle. On slip, stop lifting or carrying. Restore
support, leave a graspable edge exposed and remeasure. Locate lost objects again.
Separate release from the next approach.

Retry a failed approach only after a material change. State the change and how
to verify it. Prior attempts are in `harness/failed_approaches.json` under the
current milestone ID.
"""


CONTROL_NOTES = """\
# Controls and observations

`robo` is already initialized in the Python workspace.
Use `python(code)` to control {robot_blurb} through `robo`.
Python keeps definitions and imports across calls. NumPy is loaded as `np`.
Read dict keys as `result["status"]` and object attributes as `result.reached`.
{feedback_note}

{module_note}
For details, import `inspect` and use `inspect.getdoc(fn)` or `inspect.signature(fn)`.
Use only permitted episode inputs. Keep files in the workspace. Avoid
private state, shell commands, network access and package installation.

With `xyz`, omit `gripper` or use `robo.KEEP` to continue that hand's last
gripper command while moving. An unfinished opening continues to its target.
A closed grip keeps squeezing.

## Camera views

{image_note}

Use `robo.show` for a full-resolution view, `robo.image` for an endpoint RGB array
(`resolution="high"` only) and `display(image)` for a crop or overlay.
For PNG bytes pass `camera + ".png"` to `robo.artifact`.

A panel is one previously shown camera view. `panels` is an ordered list
of 1–6 dictionaries with `camera` and optional `step`, `sim_step` (omit for
endpoint), `bbox=(x0,y0,x1,y1)` and `marks` in original (row, col) pixels.
`robo.inspect_views` combines panels on one sheet, skipping and reporting
missing views in `unavailable`.

## Observation API"""


CELLS_CONTRACT = """\
# Execution guidelines

{interaction_protocol}
## Scoring and completion

{scoring_head}
{scoring_tail}
"""


IMAGE_NOTES = {
    "on-motion": "After motion, the call returns the latest overview.",
    "on-primitive": (
        "Each call returns one overview per action in execution order."
    ),
    "on-sim-step": (
        "An overview combines three views at one instant. The head view is on the\n"
        "left, the left wrist at top right and the right wrist at bottom right.\n"
        "Use the displayed `sim frame` as `sim_step`. Review frames may also show\n"
        "L/R gripper openings. Read the current opening from the arm state.\n\n"
        "After a failure or suspected slip, you may see up to six overviews in\n"
        "time order. Similar frames may be skipped. Check whether the object moved\n"
        "with the gripper after the fingers closed. If it slipped, find the first\n"
        "frame where it shifted relative to the fingers."
    ),
    "on-demand": (
        "Request views as needed with {show_examples}. Motion images are not sent automatically."
    ),
    "none": "Automatic motion images are off. Use the returned state and action results.",
}

#: What a tool result holds besides images, per feedback mode.
FEEDBACK_NOTES = {
    "pure": (
        "Python returns stdout, errors and the final expression. Motion feedback\n"
        "includes the last action's outcome. When available, `motion.arms` reports\n"
        "`tcp_xyz` (m) and `opening` (0–1) per hand. On a pause, read `motion_pause.reason`."
    ),
    "rich": (
        "The tool returns stdout, stderr, errors, the final expression, the list\n"
        "of actions and the robot state."
    ),
}


#: The scoring bullets. RoboDojo judges the scene the episode
#: leaves behind and reports nothing meanwhile.
SCORING_NOTES = (
    """Protect partial credit while pursuing the highest attainable tier. For
all-or-nothing tasks pursue the full goal. When blocked, protect the current
progress before changing approach or advancing an independent milestone.

Follow the requested final state. If open jaws are required, check each
measured opening against the requested target (full range if unspecified).
Disengagement alone is insufficient. For a required hold, do not open, withdraw or
home that hand. Call `finish` once all milestones are approved and the state holds.""",
    """If progress appears impossible, send `give_up(reason, avoid=...)` alone.
Describe the blocker, attempts, alternatives, held loads and return clearance.
On denial, follow review feedback. Approval starts homing before termination.
If homing stalls, inspect and clear the path before retrying.""",
)


BUDGET_MODES = ("wall", "calls")


#: Wording used when a caller does not pass a robot adapter's own words.
DEFAULT_ROBOT = {
    "robot_blurb": "the ARX-X5 arms and grippers",
    "show_examples": (
        "`robo.show('cam_head')`, `robo.show('cam_left_wrist')` or "
        "`robo.show('cam_right_wrist')`"
    ),
}


def arm_contract_parts(
    *,
    images: str = "on-motion",
    feedback: str = "rich",
    budget_mode: str = "wall",
    robot: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Define controls before planning and give execution rules after planning."""
    if budget_mode not in BUDGET_MODES:
        raise ValueError(f"budget_mode must be one of {BUDGET_MODES}, got {budget_mode!r}")
    words = dict(DEFAULT_ROBOT, **(robot or {}))
    scoring_head, scoring_tail = SCORING_NOTES
    definitions = CONTROL_NOTES.format(
        module_note=module_note(),
        image_note=IMAGE_NOTES[images].format(show_examples=words["show_examples"]),
        feedback_note=FEEDBACK_NOTES[feedback],
        **words,
    )
    guidelines = CELLS_CONTRACT.format(
        scoring_head=scoring_head,
        scoring_tail=scoring_tail,
        interaction_protocol=INTERACTION_PROTOCOL,
    )
    return definitions, guidelines


def arm_contract(
    *,
    budget_s: int | None = None,
    max_env_steps: int | None = None,
    images: str = "on-motion",
    feedback: str = "rich",
    budget_mode: str = "wall",
    robot: dict[str, str] | None = None,
) -> str:
    """Render the standalone contract. Legacy budget values stay private."""
    return "\n\n".join(arm_contract_parts(images=images, feedback=feedback,
                                         budget_mode=budget_mode, robot=robot))


def robot_words(adapter: Any) -> dict[str, str]:
    """Contract wording for a :class:`GCWM.robots.RobotAdapter`."""

    return {
        "robot_blurb": adapter.blurb,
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
    "arm_contract_parts",
    "robot_words",
]
