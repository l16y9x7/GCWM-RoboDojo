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

from ._backend import EpisodeFinished, GraspEvidenceRequired, MotionPaused, motion_failure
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
            self.robo._ledger.set_context(cell=next_cell, tool=name, check_motion=self._changed_grasp)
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
        needs_grasp_view = pause.get("kind") == "grasp_evidence_required"
        pending_endpoint_cameras = set()

        def attach(label, data, camera=None):
            attached.append(label)
            images.append(data)
            image_cameras.append(camera)

        if moved and policy in ("on-sim-step", "on-motion", "on-primitive"):
            for record in actions:
                step = int(record.summary["step"])
                motion_issue = _motion_issue(record)
                stopped_here = not needs_grasp_view and pause.get("step") == step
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
                            if needs_grasp_view and step == pause["step"] and (index is None or frame.get("endpoint")):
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
        if needs_grasp_view and capture is not None and pause["step"] == capture.index(-1):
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
                    result.setdefault("image_warnings", []).append(f"Grasp view step {step}: {exc}")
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
        except (MotionPaused, GraspEvidenceRequired):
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

Use the demo for hand roles, support and release cues. Measure poses in the live
scene. `robo.demo()` shows the grid. Choose frames from its tiles or gripper
events with `robo.demo(frames=selected_frames)` or start/end/count (zero-based,
inclusive, up to 8 frames).

1. Describe a new skill once, using the live scene:
   `{"milestone":2,"skill":"Pick","phase":"approach","args":{"arm":"<chosen hand>","object":"<target>","grasp_part":"<contact feature>","entry":"<approach direction>","grasp_depth_m":"d","grasp_xyz":"p","closing_axis":"<direction across contacts>"},"check":"both pads aligned with the chosen contacts"}`
   On later calls, report only a changed decision, milestone status or new
   evidence. If nothing changed, call the tool directly. Keep numeric arguments in Python.
2. Gather independent observations for one decision in a single call. Reuse the
   latest overview and stable measurements. Request up to six views together
   with `robo.inspect_views(panels)`. Once features are marked, compare matches
   and fit geometry in the same cell. Return the estimate and its uncertainty.
   If matches are ambiguous, request a view that distinguishes them.
3. Branch on measured results in Python. After a successful preview, execute
   in the same call if the start and target are unchanged. Stop on refusal,
   partial motion, unexpected contact or review. End the call when you need to
   see the result before proceeding, including after a precision approach or
   test lift and before a precision release.
4. Assign motion and verification results to variables. The tool returns them
   automatically. Print only new calculations needed for the decision.

## Skills

The skill dictionary guides your actions. Execute it in Python using only the
listed APIs. Implement Pick with arm motions and gripper commands.

Keep approach, lift, routine transport, turning and retreat within the parent skill.
Choose contact, direction, support and an observable effect. Use relevant args.
- Grasp secures contact. Pick confirms the load follows before carrying. Place specifies destination,
  relation, orientation, carry_z and release condition.
- Carry moves one load supported by both hands throughout. Use it when one
  grip would let the load tip, twist or slip. For example,
  `{"milestone":2,"skill":"Carry","phase":"test lift","args":{"object":"wide load","left_contact":"left edge","right_contact":"right edge","target_pose":"centered and level","support":"destination surface"},"check":"both ends rise together without tilt or slip"}`
- Hold is a support role for the same milestone. Name the supporting hand,
  load-bearing contact, the access or relative motion the working hand needs,
  and the release cue. The supporting hand can carry or turn the object
  while the other hand acts.
- For other contact skills, specify where to act, how to move, what needs
  support and when to stop.
- Transfer, Insert and Home have dedicated methods `robo.transfer`, `robo.insert`
  and `robo.home`. Follow their signatures. preview=True only checks feasibility.
- `robo.move_to` moves an arm on this fixed base. Use it directly for a
  viewpoint or pose adjustment.
  Sensing, preview and waiting need no milestone of their own.

## Planning principles

Before each motion, look across all ready milestones for work each hand can do.
If two segments stay clear in either finish order, send both targets in one
`robo.move_both` call. Pair two approaches, transport with preparation, or a
retreat with the next approach. If paths converge, pair a shorter independent segment
where possible. If one grasp fails, preserve the other hand's confirmed load;
replan the affected side and pair again when their paths are independent.
Take turns if paths conflict or one action needs the other's result.
For a shared load, follow Carry below. On a clear route, move a verified load directly
above its destination. Reassess after contact, lift, release or transfer.
Keep the current wrist orientation for translation. Omit `pitch`, `yaw` and
`roll` unless reach, contact, clearance or the required final pose calls for a turn.
Among stable routes with enough clearance, prefer one that keeps the working
feature and its target visible together in `cam_head` throughout the motion.
Account for occlusion by the wrist, forearm or load.
If contact will hide an edge, position a free wrist with `robo.contact_view`
before entry. Include the far contact in `also_frame`, inspect visibility and
keep that view through contact. With both hands occupied, pause for another
view or measurement when a required contact is hidden.

Before working near clutter or completed milestones, protect nearby parts with
`robo.protect(name, center, size, margin)` from measured world bounds. Leave
openings clear by boxing solid parts separately. Track bulky loads with
`robo.payload(arm, size, offset)` in the hand frame. Update boxes after shifts.
On release clear the load, protect the placed object and check the retreat.

Use `robo.preview_both` for one uncertain segment. Before turning for a tight
approach, rank up to four routes and call `robo.preview_routes(candidates)` once.
Each route includes the approach and entry as ordered pairs of arm targets.
Include a preceding turn when the approach requires one.
When a milestone covers several objects or contact goals, set `robo.preview_focus(target, purpose)` before previewing each one.
If the history shows the same blocker, change the entry, approach direction or clearance before retrying.
Use the first feasible route in that ranked order. Replan on drift, new contact or changed support.
Inspect both outcomes. Grip commands act at motion start. A stationary side
takes dict(hold=True); a gripper-only side takes dict(gripper=robo.OPEN) or CLOSE.
Moving sides take move_to args without arm. KEEP requires xyz.

## Motion rules

Omit `speed` in clear space; slow only short contact or unstable-load segments.
Use `robo.wait` for settling or an external response. Let visible progress finish;
if nothing changes, check the trigger before waiting again.

### Support during contact

Before pushing, pulling, turning or inserting, identify what should move,
what must stay fixed relative to the object or scene, and what resists the
force or torque. Compare actual motion with the intended motion. If the base can slide
or tip, use the free hand to brace a firm surface against the expected drift.
Keep clear of moving parts, pinch points and the other arm's path.

Establish support first. At confirmed contact call `robo.hold(arm)` once.
To move together, give both arms targets in the same `robo.move_both` call.
Use `robo.KEEP` on the supporting hand as it translates or rotates the load.
Choose `dict(hold=True)` for a segment that calls for a stationary brace.
Watch the grasp relative to the load and the working hand relative to its
contact. If either slips, stop. Log drift and a revised brace (hand, contact and opposing
direction) or another support in verify.check. Verify stability before continuing.
For a confirmed rigid load whose working tip matters, mark it with `robo.held_tip`
once. Recheck after contact and clear the mark on visible slip or a changed grasp.
At the release cue, once the load is supported and the other arm is clear, use
`robo.hold(arm, active=False)`, then open or withdraw as needed.

### Grasp and test

- Plan back from release and withdrawal. Choose a hand and grasp that can
  reach both poses with the load oriented for placement. Carry directly when
  feasible. Before staging, check the receiving grasp and its route to the goal.
- For difficult grasps, choose the closing axis across opposing faces or
  a load-bearing feature. Choose the approach from visible pad contacts,
  clearance from supports and room for placement.
- For Pick, measure `grasp_depth_m` along the entry direction from the near edge
  of the chosen feature to the intended pad midpoint. Use that midpoint as
  `grasp_xyz`. Choose enough overlap for both pads while keeping the fingertips
  and palm clear of surrounding surfaces. If depth is uncertain, views disagree,
  or the target shifted, use `robo.approach_gap` on fresh views before advancing.
  If the sign is unresolved, use `robo.contact_view` with a free wrist. Check
  the proposed path, then re-mark both features after moving the observer.
- Set the opening for the widest section along the closing axis. Start with the
  upper width estimate and add centering uncertainty plus clearance on each side.
  Check the outer faces of both open fingers along the entire entry path. If
  space is tight, refine the width and center or change the approach or grasp site.
  Keep that gap through the approach. Turn in free space before entry and hold
  that orientation through closure. If preview suggests a half-turn, preview the
  explicit turn and entry together before moving.
- Specifying an opening arms the precision check. With a default opening, call
  `robo.grasp_check(arm)` before a tight, partly hidden or previously missed grasp.
  End the entry call. If the target shifted against a fixed reference, back out
  with the jaws open and realign to its new pose. Close in a separate command
  once both pads straddle the target at grasp depth. For a precision grasp,
  identify each pad's opposing face and their overlap in the latest action's
  numbered view (or one view per pad from that step). Submit
  `robo.grasp_check(arm, step=s, camera=cam, pads=(first_pad_text, second_pad_text),
  depth=overlap_text, aligned=True)`. All three descriptions are strings. If
  either side is hidden or only the tips reach, keep the jaws open, inspect
  another angle or realign, then check again. For off-centre loads, grip nearer the
  centre of mass, support the far end with the free hand or pivot on a
  stable support.
- After closing, make a small test lift or a short pull along a clear path at
  fixed wrist orientation. End the call there. Continue only if the returned
  views show the grasped feature moved relative to its support and stayed
  fixed relative to both pads. If it stayed behind or slipped, support it and
  realign before retrying. If the view is unclear, inspect another angle.

### Lift and transport

Estimate `highest_z` over the full swept width, including obstacles and destination
edges. Use `carry_z >= highest_z + offset_below_grasp + margin`, where the offset
covers the lowest load or finger point across expected tilt and swing. Choose a
margin for measurement error and tracking deviation. Inspect hidden obstacles before crossing.
Lift clear before crossing an edge. Check actual height and hold, record clearance,
and lift higher or reroute if needed. After a loaded turn, contact or change of support, use its returned view to
compare the same feature against the pads before the next dependent motion.
If it slipped, support the load and remeasure the grasp and tip offset.

### Carry

Use one shared outcome. Balance the load between two contacts with room to
withdraw. Test lift together and inspect both ends before continuing.
Derive both targets from each new object pose, keeping
each grip fixed relative to a rigid load. Check the whole swept volume.
Register a shared payload once. See `robo.scene()` for the other hand's
finger contact. If one allowed contact pair is insufficient, replan.
Use short paired line segments with `robo.KEEP`. Check `robo.preview_both`
before `robo.move_both`. Compare `joint_targets` counts and slow the shorter
side or subdivide. The shorter path waits. Stop on slip, twist or partial motion and restore
support before adjusting either grip. Verify both ends are supported before
a separate release, then check stability.

### Unexpected outcomes

Execution stops further motion on a failed return. Read the diagnosis
before choosing the next action. If a new image contradicts the expected
change, even with reached=True, report `verify.check(milestone_id, ok=False,
evidence=...)` and end the call. This also reopens a regressed milestone.
If uncertain, find the first sign of trouble by step
and frame or use `robo.show` for the specific original. For grasps compare
object motion with pad contact and measured opening. Retry a failed approach only
after a material change. State what changed and how to verify it. See `harness/failed_approaches.json`
under the current milestone ID for earlier attempts.

If contact is unclear, keep the grip and check another angle. If the load shifts,
stop lifting or carrying. Before regrasping, settle it on support with a graspable
edge exposed. Separate release from the next approach; locate a lost object again.

### Placement

When mating features must enter corresponding openings along an axis, use Insert
for the entry. For a tight fit, align outside the opening and use short strokes.
Mark the same [pad, load] features before and after; compare their
axial travel with `robo.approach_gap(..., previous=before)`. If the load stalls,
slips or catches on one side, pause with support and remeasure before advancing.
For an open placement, descend to support height plus the pad-to-bottom offset.
Check finger, wrist and retreat clearance. Confirm support before release and
disengagement before retreat. For seating, check each independent contact against
its support, including the far end. Inspect depth, orientation and stability after
release; if a contact is hidden, change view or measure the axial gap. Keep valid placements.

### Insert, Transfer and Home

- Brace a moving receiver. After the final pose adjustment, verify the entry
  direction and match each leading feature to its own entrance in two current
  views. For multiple pairs, register `required_pairs` and submit every match
  together in `paired_views`. Start the inward stroke only when all pairs are
  visible and aligned within clearance, including measurement uncertainty.
  Otherwise hold clear, change view or realign, then recheck all pairs. If the
  load shifts in the jaws, stabilize it and remeasure the TCP-to-tip offset
  before rechecking. For a required entry path, keep views before and after
  crossing. Ease the grip in place. Support and realign a slipping load.
  Withdraw once the load holds its pose relative to the receiver.
- Transfer in shared reach. Plan both contacts and space for pads, opening and
  retreat, often from opposite sides. In tight clearance, measure from the receiver's
  pad to the exposed grasp site before closing. Confirm support before the giver opens.
  Change presentation if blocked; when staging,
  leave the next contact exposed. Use `robo.transfer(giver, stage, ...)` one stage
  per observation: 'open' sets the receiver gap; 'approach' takes pose=dict(xyz=..., ...);
  'close' keeps the giver gripping. Inspect both wrists; keep the giver closed if
  uncertain. Use 'release' with evidence of secure contact; for holding=None set
  confirmed=True only after visual confirmation. Verify retention, then 'withdraw'
  the giver with pose. Test that the object follows the receiver.
- Follow the requested final state. For a required hold do not open, withdraw or
  home that hand. Reserve room for required release, retreat and Home once other
  work is complete. If a shared support shifts or a placed part is knocked,
  call `plan.recheck(ids, reason=...)` for the affected completed milestones.
  Reconfirm them from fresh evidence before finish.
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
        "Execution failures request review even with image_return='none'."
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
        "Python returns stdout, errors and the final expression. Motion feedback includes "
        "the last action's outcome, measured TCP xyz (metres) and "
        "gripper openings (0–1) where available. Use these with the overview. Read robo.state() "
        "for additional fields. Milestone reviews are returned automatically."
    ),
    "rich": (
        "The tool returns stdout, stderr, the exception if any, the value of "
        "a trailing expression, the ledger of primitive calls made during "
        "the call and the robot state. Milestone reviews are returned automatically."
    ),
}


#: The scoring bullets. RoboDojo judges the scene the episode
#: leaves behind and reports nothing meanwhile.
SCORING_NOTES = (
    """Aim for the full goal. Follow the task's scoring conditions. For partial credit,
secure compatible tiers early and protect progress while pursuing the highest attainable tier.
If stuck, change approach or advance an independent milestone. For all-or-nothing tasks
keep pursuing the full goal.""",
    """Call `finish` after all critical outcomes are approved and the required final state holds.
If further progress appears impossible, call `give_up(reason, avoid=...)` with the
observed blocker, attempts and remaining alternatives. Send this tool alone.
Describe any held load and its clearance on the return path. If denied, follow the review feedback. On
approval both arms return home before termination. If homing stalls, inspect
the scene and clear the path before requesting again.""",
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
