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
from .lite_feedback import action_note, earlier_review, endpoint_observations, history_excerpt
from .lite_workspace import CellSources
from .milestone_status import review_reason
from .preview_search import PreviewSearchStopped
from .sandbox import audit_source, blocked_names, make_builtins, module_note
from .scene_catalog import SceneInputError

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
STDOUT_LIMIT = 8000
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
    # Delivery metadata only, separate from the tool's public return fields.
    handoff_notice: tuple[str, str] | None = None
    # Give Lite a chance to remove echoes before the ordinary stdout cut.
    # Never expose additional content unless the entire reduced output fits.
    uncut_stdout: str | None = None
    # Only positive knowledge of zero physical steps permits hiding an unchanged pose.
    stopped_before_motion: bool = False

    def drop_sole_contact_guide(self) -> None:
        """An unsolicited illustration must not stop a queued call or outlive its target."""
        labels = self.result.get("images", ())
        if (len(self.images) == len(labels) == 1 and labels[0].startswith("contact_guide_")
                and "contact_guide" in self.result and not self.result.get("motion_pause")):
            self.on_sent.pop(labels[0], None)
            self.result.pop("contact_guide")
            self.result.pop("images")
            self.images.clear()
            self.image_cameras.clear()
            self.image_contexts.clear()

    def defer_to_queued_tools(self) -> None:
        """Extra illustrations alone must not suppress the actor's other queued calls."""
        labels = self.result.get("images", [])
        if len(labels) == len(self.images) == len(self.image_contexts):
            for i in reversed(range(len(labels))):
                context = self.image_contexts[i] or {}
                if context.get("forecast") and context.get("automatic"):
                    if labels[i].startswith("goal_"):
                        # The numbers remain visible, but no attachment was delivered.
                        for note in self.result.get("goal_preview", ()):
                            if labels[i].startswith(f"goal_{note['arm']}_step_{note.get('step')}_"):
                                note.pop("overlay", None)
                    self.on_sent.pop(labels.pop(i), None)
                    self.images.pop(i)
                    self.image_contexts.pop(i)
                    if self.image_cameras:
                        self.image_cameras.pop(i)
            if not labels:
                self.result.pop("images", None)
        self.drop_sole_contact_guide()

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
        return not any(key in self.result for key in ("error", "exception", "skipped_after", "python_input_error"))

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


def _trim(text: str, limit: int = STDOUT_LIMIT) -> str:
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


def _settle_option(record):
    """A new frame requires physics to advance. Offer it at release/exit, never run it."""
    s = record.summary
    if (record.tool not in ("grip", "move_both", "move_pose") or not record.ok
            or not record.env_steps or _motion_issue(record) or s.get("truncated")
            or s.get("grasp_changes") or s.get("grasp_alerts")):
        return None
    for arm, state in s.get("arms", {}).items():
        if (state.get("opening") or 0) < .97:
            continue
        side = record.kwargs.get(arm, {}) if record.tool == "move_both" else (
            record.kwargs if record.kwargs.get("arm") == arm else {})
        observed = (s.get("release_observation") or {}).get(arm, {})
        if observed.get("status") == "contradicted":
            continue
        prior = state.get("opening_before", s.get("opening_before"))
        opened = (side.get("gripper") == -1 and side.get("opening", 1.) == 1.
                  and (observed or (prior is not None and prior < .97)))
        exited = arm in (s.get("verified_exits") or ()) or (observed and "xyz" in side)
        if opened or exited:
            return (f"If clear, robo.wait({FINISH_HOLD_STEPS}) then robo.show() to check settling. "
                    "Same-step images cannot show further motion.")
    return None


def _motion_outcome(record, *, measurements: bool) -> dict:
    summary = record.summary
    outcome = {"action": record.tool}
    if arm := record.kwargs.get("arm"):
        outcome["arm"] = arm
    for key in ("step", "reached", "blocked", "slide", "grasp_alerts"):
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


def _poll_cell_loops(tree):
    """Cooperative cancellation at Python loop boundaries, without tracing host calls.

    Instrument only the compiled tree. Keep the original code, line numbers and
    inspect.getsource for helpers, including helpers reused by later cells.
    """
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
            call = ast.Call(ast.Name("__gcwm_poll__", ast.Load()), [], [])
            node.body.insert(0, ast.copy_location(ast.Expr(call), node))
        elif isinstance(node, ast.comprehension):
            call = ast.Call(ast.Name("__gcwm_poll__", ast.Load()), [], [])
            node.ifs.insert(0, ast.copy_location(call, node.iter))
    ast.fix_missing_locations(tree)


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
        self._placement_retry: dict = {}
        self._reviewed_steps: set[int] = set()
        self._sent_contact_guides: set[tuple] = set()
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
        self._cell_sources = CellSources() if getattr(robo, "_lite_mode", False) else None
        if self._cell_sources:
            from .lite_history import HistoryIndex
            self._history_index = HistoryIndex({})
            self._globals["recall"] = self._lite_recall = self._history_index.recall
        self._next_poll = 0.
        if self._cell_sources and isinstance(robo, RobotBase):
            self._builtins["__gcwm_poll__"] = self._poll_episode

    def _poll_episode(self):
        """Check existing stop signals. No limit on points, iterations or live reads."""
        robot = self.robo
        if robot._stop_reason is not None or robot._truncated or robot._done:
            robot._guard()
        now = time.monotonic()
        if now >= self._next_poll:
            self._next_poll = now + .05
            over = getattr(robot._backend, "episode_over", None)
            if callable(over) and over() is True:
                raise EpisodeFinished("cancelled")
        return True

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
                "Run Python with robo in a persistent session. For detail, call robo.show(camera) "
                "after the last motion to request an original with its overview."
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
                    code = input_dict.get("code", "")
                    if self._cell_sources is not None and (not isinstance(code, str) or not code.strip()):
                        why = ("missing" if "code" not in input_dict else
                               "blank" if isinstance(code, str) else "not a string")
                        result = ArmResult({"python_input_error":
                                            f"Nothing ran. 'code' was {why}. Send Python in the 'code' string."})
                    else:
                        result = self._python(str(code))
                else:
                    result = ArmResult({"error": f"unknown tool: {name}"})
            except EpisodeFinished as exc:
                result = ArmResult({"episode_finished": exc.reason})
            except MotionPaused as exc:
                # Final hold or reviewed home can be stopped by the same guards as Python.
                extra = {} if self.robo._ledger.drop_interrupted else {"error": str(exc) or "Motion paused."}
                result = self._feedback((calls_before, steps_before), extra)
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
            if (getattr(self.robo, "_lite_mode", False) and not moved
                    and not result.keys() & {"episode_finished", "exception", "motion_pause", "preview_search"}):
                from .rigid_fit import fit_advice

                if hint := fit_advice(self.robo, records):
                    result.update(hint)
            # A measured approach can be followed by a close in the same cell.
            # Keep its advice visible even when the caller did not print it.
            warnings = {}
            for record in records:
                if record.stateful or record.tool == "grasp_check":
                    warnings.update(record.summary.get("grasp_warnings") or {})
            if warnings:
                result["grasp_warnings"] = warnings
            actions = [r for r in records if r.stateful]
            if actions:
                # A second action may end this same cell. Keep the source steps
                # so an earlier lift is not mistaken for the current pose.
                lift = {}
                for record in actions:
                    lift.update(record.summary.get("lift_observation") or {})
                if lift:
                    result = {"lift_observation": lift, **result}
                result = {"motion": _motion_outcome(actions[-1], measurements=True), **result}
                if getattr(self.robo, "_lite_mode", False):
                    if current := endpoint_observations(actions[-1]):
                        result.update(current)
                    else:
                        # A wait or second motion may follow an observation. Keep
                        # its own frame numbers, never attribute it to the new pose.
                        for previous in reversed(actions[:-1]):
                            if evidence := endpoint_observations(previous):
                                result["motion"]["previous_observation"] = evidence
                                break
                    if follow := actions[-1].summary.get("lift_follow"):
                        result["lift_follow"] = follow
                    if earlier_grip := earlier_review(
                        getattr(self.robo._ledger, "pinch_reviews", {}), actions[-1].summary.get("step")
                    ):
                        result["earlier_grip_review"] = earlier_grip
                if (getattr(self.robo, "_lite_mode", False)
                        and not result.keys() & {"motion_pause", "exception", "episode_finished", "release_change"}
                        and (option := _settle_option(actions[-1]))):
                    result["motion"]["settle_option"] = option
                # The hand can reach its target even if the object stalls. Keep
                # the latest slide observation when another action ends the cell.
                previous_slide = next((r for r in reversed(actions[:-1]) if r.summary.get("slide")), None)
                if previous_slide and not actions[-1].summary.get("slide"):
                    result["motion"]["previous_slide"] = {
                        "step": previous_slide.summary.get("step"), **previous_slide.summary["slide"]}
                earlier = [_motion_outcome(r, measurements=False) for r in actions[:-1] if _motion_issue(r)]
                if earlier:
                    result["motion"]["earlier_issues"] = earlier[-3:]
                    if len(earlier) > 3:
                        result["motion"]["earlier_issue_count"] = len(earlier)
            reply = self._attach_images(result, moved, {}, records)
            if (actions or result.get("motion_pause")) and getattr(self.robo, "_lite_mode", False):
                from .lite_display import physical_reason

                # Preserve measured state, observations and images without
                # layering an unrelated action suggestion over a physical stop.
                if physical_reason((result.get("motion_pause") or {}).get("reason")):
                    reply.stopped_before_motion = bool(actions) and all(r.env_steps == 0 for r in actions)
                    return reply
                note = action_note(
                    reply.result, actions[-1] if actions else None,
                    handoff_contact=getattr(self.robo, "_handoff_contact", None),
                    handoff_release=getattr(self.robo, "_handoff_release", None),
                )
                if note:
                    reply.result["decision"] = note
            return reply
        steps_after = self.robo._backend.env_steps()
        result["primitive_calls"] = [
            {
                "tool": r.tool,
                "kwargs": r.kwargs,
                "ok": r.ok,
                "error": r.error,
                **({"count": r.count} if getattr(r, "count", 1) > 1 else {}),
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

    def _attach_contact_guide(self, guide, capture, attach, on_sent, result):
        from . import views

        step, arm, targets, anchors = guide
        # A different mark label, camera or rejected zero-step command is not
        # a new physical view. Deduplicate only after actual model delivery.
        lite_entry = getattr(self.robo, "_lite_mode", False) and "entry" in targets
        if lite_entry:
            xyz = tuple(round(float(v), 6) for v in targets["entry"])
            key = self.robo._ledger.memory.physical_epoch, arm, xyz
            if key in self._sent_contact_guides:
                return
        regions = views.contact_regions(
            self.robo, step, capture.delivered_endpoint_cameras(step), targets, anchors)
        if not regions:
            return
        camera, bins, rgb = regions
        if not lite_entry:
            key = (step, arm, camera, bins, targets.get("label"))
            if key in self._sent_contact_guides:
                result["contact_guide"] = (f"Recheck the earlier step {step} {camera} guide. "
                                           "If obscured or inconsistent, change view or remeasure.")
                return
        label = f"contact_guide_step_{step:04d}_{arm}_{camera}.png"
        attach(label, views.contact_guide(rgb, bins), camera)
        # No observation rights are granted by a prediction, even after delivery.
        on_sent[label] = lambda: self._sent_contact_guides.add(key)
        names = {name for name, *_ in bins}
        options = []
        if "E" in names:
            options.append("E = original entrance")
        if "F" in names:
            options.append("both F = leading contact and S = support at grip")
        result["contact_guide"] = (
            f"Predicted areas in {camera}. Check " + " OR ".join(options)
            + ". Mark only visible edges in original RGB. If hidden or inconsistent, change view or remeasure.")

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
        ledger = getattr(self.robo, "_ledger", None)
        search = getattr(ledger, "preview_search", None)
        forecasts = {}
        if search and (search.forecasts or search.goal_previews):
            requested, forecasts = search.delivery(ledger.memory, requested, result)
        attached: list[str] = []
        image_return = getattr(self, "_image_return_override", None)
        policy = {"all": "on-sim-step", "final": "on-motion", "none": "none"}.get(
            image_return, self.images
        )
        actions = [r for r in records if r.stateful and r.summary.get("step") is not None]
        capture = getattr(getattr(self.robo, "_backend", None), "_capture", None)
        on_sent = {}
        overview_sources = {}
        review_contexts = forecasts
        review_images = {}
        pause = result.get("motion_pause") or {}
        needs_evidence_view = pause.get("kind") in EVIDENCE_PAUSES
        pending_endpoint_cameras = set()
        endpoint_frame = None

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
                                if record is actions[-1] and (index is None or frame.get("endpoint")):
                                    endpoint_frame = frame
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
        # Lite can return uncertain without pausing Python. Show only the
        # unresolved endpoint, even when the caller printed selected fields.
        guide = getattr(ledger, "contact_guide", None)
        if guide and capture is not None and guide[0] == capture.index(-1):
            lite = getattr(self.robo, "_lite_mode", False)
            paused = (needs_evidence_view and pause.get("action") == "contact_check"
                      and pause.get("issue") == "visual_evidence"
                      and guide[:2] == (pause.get("step"), pause.get("arm")))
            if lite and (diagnosis := guide[2].get("diagnosis")):
                printed = (str(result.get(k, "")) for k in ("stdout", "value", "motion_pause"))
                if all(diagnosis not in field for field in printed):
                    result["contact_diagnostic"] = diagnosis
            if (paused or (lite and "entry" in guide[2])) and policy not in ("none", "on-demand"):
                try:
                    self._attach_contact_guide(guide, capture, attach, on_sent, result)
                except Exception as exc:  # Preserve the actual contact decision.
                    result.setdefault("image_warnings", []).append(
                        f"Contact guide step {guide[0]}: {exc}")
        if (actions and getattr(self.robo, "_lite_mode", False) and getattr(self, "feedback", None) == "pure"
                and (self._placement_retry or any(r.summary.get("release_observation") for r in actions))):
            retry, self._placement_retry = getattr(self, "_placement_retry", None), {}
            if endpoint_frame and not (pause or "episode_finished" in result or "exception" in result):
                try:
                    from .placement_feedback import spacing_after_release

                    checks, self._placement_retry = spacing_after_release(
                        self.robo, actions, endpoint_frame, retry)
                    if checks:
                        result["placement_check"] = checks
                except Exception as exc:  # Optional vision must never change a motion result.
                    result.setdefault("image_warnings", []).append(f"Placement check: {type(exc).__name__}")
        # Share the overview's exact endpoint. An original can survive image
        # filtering alone, so its delivery callback grants just that camera.
        for camera in getattr(ledger, "endpoint_views", ()):
            if (not endpoint_frame or endpoint_frame["step"] != ledger.cell_endpoint
                    or camera not in endpoint_frame["images"]):
                result.setdefault("image_warnings", []).append(f"No automatic endpoint view for {camera}")
                continue
            data = endpoint_frame["images"][camera]
            index = endpoint_frame.get("sim_step")
            source = f"sim_{index:03d}" if index is not None else "final"
            label = f"original_step_{ledger.cell_endpoint:04d}_{source}_{camera}.png"
            attach(label, data, camera)
            on_sent[label] = capture.on_delivery([{**endpoint_frame, "images": {camera: data}}])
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
        sources = self._cell_sources
        source = (sources.active(index, code, tree) if sources
                  else contextlib.nullcontext(f"<cell {index}>"))
        try:
            with (source as filename, contextlib.redirect_stdout(stdout),
                  contextlib.redirect_stderr(stderr)):
                if sources and isinstance(self.robo, RobotBase):
                    self._next_poll = 0.
                    self._poll_episode()
                    _poll_cell_loops(tree)
                tail: ast.Expr | None = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    tail = tree.body.pop()  # type: ignore[assignment]
                exec(  # noqa: S102 - the whole point of this arm
                    compile(tree, filename, "exec"), self._globals
                )
                if tail is not None:
                    value = eval(  # noqa: S307 - trailing expression echo
                        compile(ast.Expression(tail.value), filename, "eval"),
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
        except SceneInputError as exc:
            # Stop this cell and any sibling tools. Pure input errors need no physical diagnosis.
            extra["exception"] = f"ValueError: {exc}"
            if any(r.stateful for r in self.robo._ledger.records[before[0]:]):
                self.robo._ledger.pause_motion("python", extra["exception"])
        except Exception as exc:  # noqa: BLE001 - reported to the agent
            message, trace = f"{type(exc).__name__}: {exc}", traceback.format_exc()
            if sources:
                message, trace = sources.display(message), sources.display(trace)
            self.robo._ledger.pause_motion("python", message)
            extra["exception"] = _trim(trace, 4000)
        search = self.robo._ledger.preview_search
        if (search and search.grasp_attempts and not search.stopped and not search.transport_passed
                and not search.explicit_grasp_search and not self.robo._ledger.motion_pause
                and "exception" not in extra and "episode_finished" not in extra):
            from .grasp_search import suggest_grasps

            if candidates := suggest_grasps(self.robo, search):
                extra = {"grasp_candidates": candidates, **extra}
        if search is not None and search.stopped:
            extra = {"preview_search": search.stopped, **extra}
        history = self.robo._ledger.preview_feedback(stopped=bool(search and search.stopped))
        if history:
            extra["preview_history"] = history
        if notice := self.robo._ledger.memory.notice(paused=bool(self.robo._ledger.motion_pause)):
            extra = {"scene_memory": notice, **extra}
        if (search and search.slide_setup and not (search.feasible_route or search.feasible_skill)
                and self.robo._ledger.motion_pause is search.slide_pause and "episode_finished" not in extra
                and search.slide_goal == self.robo._ledger.memory._current):
            memory = extra.setdefault("scene_memory", dict(snapshot_id=self.robo._ledger.memory.version))
            memory.setdefault("updates", []).append(dict(slide_setup=search.slide_setup))
        output = stdout.getvalue()
        if getattr(self.robo, "_lite_mode", False):
            output = history_excerpt(output, archive=getattr(self, "_history_index", None))
        extra["stdout"] = _trim(output)
        if search and "episode_finished" not in extra and not self.robo._ledger.motion_pause:
            shown = extra["stdout"] + extra.get("value", "")
            for field, note in (search.route_advice or {}).items():
                if repr(note) not in shown:
                    extra[field] = note
            if getattr(search, "wrist_option", None) and "wrist_option" not in shown:
                extra["wrist_option"] = search.wrist_option
        if (search and getattr(self.robo, "_lite_mode", False)
                and not self.robo._ledger.motion_pause
                and "episode_finished" not in extra and "exception" not in extra):
            from .transport_search import stationary_option, transport_comparison

            if option := stationary_option(self.robo, search):
                extra["stationary_option"] = option
            if advice := search.receiver_advice(extra["stdout"] + extra.get("value", "")):
                extra["transfer_check"] = advice
            if search.transport_solution:
                extra["transport_comparison"] = search.transport_solution
            elif comparison := transport_comparison(search.transport_checks, handoff=bool(search.handoff_hint)):
                extra["transport_comparison"] = comparison
            if search.handoff_hint and not any(
                    search.handoff_hint in extra.get(k, "") for k in ("stdout", "value")):
                extra["handoff_hint"] = search.handoff_hint
            if search.pace_option and self.robo._ledger.cell_endpoint is None:
                extra["pace_option"] = dict(
                    search.pace_option, use="Optional speed='auto' on this move only. "
                    "Keep contact speeds. Check load stability before faster carries.")
        if (search and search.fit_note and getattr(self.robo, "_lite_mode", False)
                and search.fit_note not in extra["stdout"] and "episode_finished" not in extra):
            extra["fit_note"] = search.fit_note
        if (getattr(self.robo, "_lite_mode", False) and not self.robo._ledger.motion_pause
                and "episode_finished" not in extra and self.robo._ledger.cell_endpoint is None):
            from .preview_diagnosis import summarize

            if search and (summary := summarize(search.diagnostics)):
                printed = extra["stdout"] + extra.get("value", "")
                useful = (not summary["passed"] or summary["checked"] >= 4 or "read" in summary
                          or "fingertip_trial" in summary)
                if useful and repr(summary) not in printed:
                    extra["preview_summary"] = (
                        {k: v for k, v in summary.items() if k != "next"}
                        if "transport_comparison" in extra and "fingertip_trial" not in summary
                        and all(item.tool == "preview_transport" for item in search.diagnostics)
                        else summary)
                if search.stopped and "common_entry" in summary:
                    search.stopped["next"] = summary["next"]
            marks = getattr(self.robo, "_visual_marks", None)
            if (marks and "exception" not in extra and not (search and search.stopped)
                    and (hint := marks.batch_hint(self.robo._ledger.current_cell))):
                extra["visual_batch"] = hint
            if (marks and "exception" not in extra and not self._displayed
                    and not self.robo._show_requests
                    and (hint := marks.reuse_hint(self.robo._ledger.current_cell))):
                extra["visual_reuse"] = hint
        if getattr(self.robo, "_lite_mode", False) and "episode_finished" not in extra:
            marks = getattr(self.robo, "_visual_marks", None)
            printed = extra["stdout"] + extra.get("value", "")
            if marks and (hint := marks.precision_hint(self.robo._ledger.current_cell, printed)):
                extra["triangulation"] = hint
            if (marks and not self.robo._ledger.motion_pause and "yaw_delta_deg" not in printed
                    and (hint := marks.planar_hint(self.robo))):
                extra["outline_comparison"] = hint
            if search and search.placement_checks and self.robo._ledger.cell_endpoint is None:
                from .placement_geometry import placement_hint

                if hint := placement_hint(self.robo, printed):
                    extra["placement_check"] = hint
        if (search and search.withdrawal and not (search.feasible_route or search.feasible_skill)
                and not self.robo._ledger.motion_pause
                and "episode_finished" not in extra):
            recommendation = self.robo._withdrawal_recommendation(search, extra, self._globals)
            if recommendation:
                if search.stopped:
                    search.stopped["next"] = "For withdrawal, see withdrawal_recommendation."
                extra = {"withdrawal_recommendation": recommendation, **extra}
        extra["stderr"] = _trim(stderr.getvalue())
        extra["elapsed_s"] = round(time.perf_counter() - started, 2)
        reply = self._feedback(before, extra)
        if getattr(self.robo, "_lite_mode", False) and STDOUT_LIMIT < len(output) <= MAX_TEXT_CHARS:
            reply.uncut_stdout = output
        if search and search.handoff_hint:
            reply.handoff_notice = (search.handoff_object, search.handoff_hint)
        return reply


INTERACTION_PROTOCOL = """\
## Plan and act

For multi-stage work compare the current layout with repositioning a movable
support or target into shared reach and clear head view. For repeated
placement on a movable base or near reach limits, use `robo.preview_layouts`
before pickup. Protect the support, part and neighbours first. Start with
default shifts and `pickup`. Compare from a fixed pickup exit. Fix any
shared blocker where it occurs. Prefer a safe relocation if it simplifies
work without disturbing fixed targets, supports or completed work. For a clear
shift on one flat surface, prefer Slide over Pick if the task allows it.
Preview relocation first, then remeasure moved features, update boxes and replan.

- Choose a skill for the next action. A milestone may require several skills.
  Report only a changed decision, milestone status or new evidence.
  If nothing changed, call the tool directly.
- Gather independent observations for one decision in a single call. Reuse
  stable measurements. Mark, compare matches and fit geometry in the same cell.
  For ambiguous matches request a view that distinguishes them.
- Reuse a valid preview while state, route and constraints are unchanged.
  Execute its first move in the same call only if the
  start and target are unchanged and all required evidence is available.
  Stop for a new view if needed, especially after a precision approach or
  test lift. Stop on refusal, partial motion, unexpected contact or review.
- Save results. Print only new decision data, including uncertainty.

## Skills

A skill is a high-level guide. Start with one dictionary of `milestone` (ID),
`skill`, `phase`, `args` and `check`. Keep routine motions within the parent skill.
Use variables for measurements. A phase may span calls.

| Skill | Example args | Check | Phases |
| --- | --- | --- | --- |
| Slide | `{"arm":"left","object":"part","mode":"pull","contact_xyz":"p","delta_xy":"d"}` | Supported motion without drift | contact → test → check → slide → withdraw |
| Grasp | `{"arm":"left","object":"part","gap_mm":"g"}` | Opposing pads | open → enter → align → close |
| Pick | `{"arm":"left","gap_mm":"g","grasp_xyz":"p","grasp_depth_m":"d"}` | Part follows pads | grasp → test → lift |
| Place | `{"target":"support","orientation":"level"}` | Stable pose | transport → lower → check → release → retreat |
| Carry | `{"object":"load","left_contact":"end A","right_contact":"end B","target_pose":"p","support":"base"}` | Ends move together | grip → test → move → lower → release |
| Hold | `{"arm":"left","contact":"side"}` | No drift | brace → support → disengage |
| Transfer | `{"giver":"left","receiver_contact":"end"}` | Receiver supports load | open → approach → close → verify → release → verify → withdraw |
| Insert | `{"target":"entry","direction":"axis","depth":"d"}` | All pairs seated | approach → align → check → advance |
| Home | `{"arm":"both"}` | Initial joints | preview → return → check |

## Motion calls

Execute in Python using only the listed APIs. Grip commands apply at motion start.
If release depends on arrival, open separately. Turn only for reach, contact,
clearance or a required pose. Match preview and execution tolerances.

## Arm coordination

Before each motion, check ready milestones and give both hands a role.
Pair independent moves in `robo.move_both`, such as a retreat with the next
approach. If paths conflict, try moving one hand just far enough to clear
the other as it advances. Return home only if needed. Keep clear whichever
hand finishes first. With no other work, use the free wrist to watch the
working hand from its current view or during an already planned move.

Before taking two loads, plan both releases. If precision needs an observer,
stagger independent pickups.
Stay with each load through local correction and release unless unsafe.
Secure it before switching. Alternate when simultaneous motion is unsafe.
Check both results and preserve the other grip on failure.

When the hands advance different milestones, use
`robo.move_both(left, right, milestones=dict(left=left_id, right=right_id))`.
Map both hands when multiple milestones are active. For a shared outcome,
use the same ID. Include gripper-only commands and omit a side using
`dict(hold=True)`. For unmapped single-arm calls set `plan.set_next(mid)`
to that hand's goal.

## Contact views

Prefer paths that avoid blocking the target or working feature in `cam_head`
throughout the motion. Check the head and working wrist first. Move the other
wrist for a better view only during precision work, when a critical detail
remains hidden. That hand must be empty and unassigned. Never turn a loaded
hand for a camera view.

For precise contacts use `robo.approach_gap`. On `uncertain` or `unknown`
hold pose and remeasure. Correct `offset` in free space. `aligned` alone
does not prove contact.

## Path checks

Box obstacles and completed work, leaving openings clear. Protect placed
objects before retreat. With clear evidence, use `robo.move_both` directly
for a single clear free-space segment. It prechecks internally.
For tight or precise approaches preview the full entry including any preceding turn.
Compare up to four distinct routes in one `robo.preview_routes` call, best first.
Stop searching once a route passes preview and fits the intended contact.
Preserve required face, orientation, contact and support after any change.
If blocked before stable contact, change the approach, grip or setup.
Keep obstacles protected.

### Preview API

Check reachability and collision risk without moving. Inspect unmodelled contacts
visually. For Transfer, Insert and Home use `preview=True`.

## Motion rules

Plan contact, support and when to stop. Omit `speed` in clear space.
Slow down for precision work, brief contact or an unstable load.
Use `robo.wait` for settling or external response. Check the trigger before repeating.

### Slide

Push from the near side (`push`) or reach past the far edge and pull back
(`pull`). Aim through the centre with an empty hand clear of the surface.
Keep the object protected. Pass the contact segment to
`robo.preview_layouts(name, [segment], shifts_xy=[delta_xy])` (world metres).
Require a clear object sweep. Preview the hand separately. Allow only
`body="gripper"` contact with that object.
Test a short, level stroke with `path="line"`, fixed wrist and `robo.KEEP`.
Stop and check object travel and rotation in the new view. Update `robo.protect`
after each stroke. On lost contact, stall, tip or drift, replan before continuing.
Withdraw and verify the settled pose.

### Grasp

- Plan back from release and withdrawal. Choose a grasp that can reach both
  poses. Set the closing axis across opposing faces with visible pad contacts
  and support clearance. Confirm the next grasp and route before staging.
- Measure `grasp_depth_m` along the entry direction from near edge to pad
  midpoint. Use that midpoint as `grasp_xyz`. Check pad overlap, fingertip
  and palm clearance. Resolve uncertain depth or conflicting views.
- Add centering uncertainty plus clearance on each side to the upper width estimate.
  Check the outer faces of both open fingers along the entire entry path.
  Never narrow below the required gap. Refine width and centre or change grasp.
  Keep that gap through the approach. Turn in free space, hold orientation
  through closure. Preview suggested half-turns together with entry.
- Sized openings arm `robo.grasp_check`. With default opening arm it via
  `robo.grasp_check(arm)` for tight, obscured or missed grasps. Stop after entry.
  If the object shifted, back out with the jaws open and realign to its new pose.
- Inspect the latest wrist view. Close in a separate command only after the
  check passes and both pads straddle the target at grasp depth.

### Pick

For large or slippery objects use a stable grip near the centre of mass or
a broad load-bearing edge. For off-centre loads support the far end with
the free hand. Use Carry if needed.

Apply Grasp, then close. End the call after a small test lift or a short pull
with fixed wrist orientation. Continue only if the returned views show the
object moved relative to its support and stayed fixed relative to both pads.
If the view is unclear, inspect another angle.

### Place

1. Across the full swept width, including hidden obstacles and destination edges,
   use `carry_z >= highest_z + offset_below_grasp + margin`. Include the lowest
   finger or load point, swing, measurement error and tracking deviation.
   With secure grip and clearance move directly above the destination, else reroute.
2. Recheck grip after turns or contact. Lower to support height plus pad-to-bottom
   offset. Check hand and retreat clearance.
3. Confirm support at the destination. For precision fits check each independent
   contact before release, including the far edge. If hidden, keep the grip and
   confirm seating from a view that exposes it. If needed, measure the axial gap.
4. Run `robo.contact_check` with `"release"` for precision fits, after insertion
   and for `holding=True` with `gap_mm`, `opening` or `grasp_check`, even on an open surface.
   For flat placement use `flat_support=True` with visible support edges.
   A top face alone cannot confirm support. No side view is needed just to see the underside.
   Open in place to the final gap when clear. Recheck before widening a staged release.
   Read back opening, pose, stability and disengagement before retreat.
5. After partial opening, confirm detachment before `robo.clear_payload(arm)`.
   Back straight out with KEEP and `path="line"` at fixed orientation and gap.
   Once clear, finish opening in place. Verify actual opening.
   Near a limit, remeasure the same relation from another view. Regrasp only if
   the result, including its uncertainty, falls outside the allowed range.

### Carry

Use one milestone. Leave withdrawal room. Test lift both ends together.
Derive both targets from each load pose, keeping rigid grips fixed.
Register one load (`"left_payload"` or `"right_payload"`). For sustained second-hand
contact pass `contact=dict(arm=other, obstacle=payload_name, body="gripper", start=0)`
to `robo.preview_both` and `robo.move_both` on each short segment.

Pair lines with `robo.KEEP`. Match `joint_targets` counts by speed or subdivision.
The shorter path waits. On slip, twist or partial motion restore support.
Confirm both ends are supported before a separate release and stability check.

### Hold

Identify what must stay fixed. Brace against expected drift, clear of pinch
points, moving parts and the other arm. Establish support first.
Use `robo.hold(arm)` once to maintain that hand's joint and grip targets.
It neither moves the arm nor grasps the object. For motion give both arms
targets in the same `robo.move_both` call with `robo.KEEP` for support.
Reserve `dict(hold=True)` for stationary support.

Watch both contacts. Report slip. Log drift and a revised brace (hand, point,
direction). Verify stability before continuing. When supported, cancel with
`robo.hold(arm, active=False)` before opening or withdrawing.

### Transfer

Use one handover stage per call. Leave grasp and retreat room in shared reach,
often from opposite sides. Measure tight gaps. Frame contacts before closing.
Between close, release and withdrawal inspect without moving either hand.
Intervening motion invalidates the stage. Update the payload.
Test that the object follows the receiver.

### Insert

Make one correction or inward stroke per call. Brace a moving receiver.
Choose a pose that keeps the entrance in the working wrist's view while
preserving the insertion axis. After alignment match each leading feature
to its own entrance in two current views.

- Advance only when all pairs are visible and aligned within clearance,
  including measurement uncertainty. Otherwise hold clear and realign or change view.
- Preview each stroke with `preview=True`. Require `feasible` and `predicted_reached`.
  Before advancing run `robo.contact_check` with `"insert"`. Execute the checked
  arguments with `preview=False`.
- Use short strokes for tight fits. Re-mark all pairs after each correction
  or stroke. Increase `depth` only after successful advance and measured progress
  at every pair. Compare `robo.approach_gap(views, direction, step=s, previous=before)`.
  On stall, slip or asymmetric contact support and remeasure.
- Keep before and after views of crossings. Follow Place for release.
  Withdraw only if seated.

### Home

Return the selected arms to their initial joint angles in one call, preserving
grip commands. Check the path with all registered boxes and no contact exceptions.

## Unexpected outcomes

Stop on failure. Read the diagnosis before choosing the next action.
If observations contradict expectations even with reached=True, report
`verify.check(milestone_id, ok=False, evidence=...)` and end the call.
This reopens a regressed milestone. For possible disturbance use
`plan.recheck(ids, reason=...)`. Reverify reopened outcomes, including hand state.

Locate the first sign of trouble by step and frame. Compare pad contact,
opening and load motion. If unsure keep the grip and check another angle.
On slip stop lifting or carrying, restore support and remeasure. Locate lost
objects again. Separate release from the next approach.

Retry a failed approach only after a material change. State the change and
test. See `harness/failed_approaches.json` by milestone ID.
"""


CONTROL_NOTES = """\
# Controls and observations

`robo` is already initialized for {robot_blurb}.
`python(code)` retains definitions and imports. NumPy is loaded as `np`.
Read dicts via `result["status"]`, objects via `result.reached`.
{feedback_note}

{module_note}
For details use `inspect.getdoc(fn)` or `inspect.signature(fn)` after importing `inspect`.
Use only allowed episode inputs and workspace files. No private state,
shell, network or installs.

With `xyz`, omit `gripper` or use `robo.KEEP` to maintain grip commands.
An unfinished opening continues to its target. Closed jaws keep squeezing.

## Camera views

{image_note}

Use `robo.show` for a full-resolution view, `robo.image` for an endpoint RGB array
(`resolution="high"` only) and `display(image)` for a crop or overlay.
For PNG bytes pass `camera + ".png"` to `robo.artifact`.

A panel is one previously shown camera view. `panels` is an ordered list
of 1–6 dictionaries with `camera` and optional `step`, `sim_step` (omit for
endpoint), `bbox=(x0,y0,x1,y1)` and `marks` in original (row, col) pixels.
`robo.inspect_views` combines panels and lists missing views in `unavailable`.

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
        "Overviews show head on left, left wrist at top right, right wrist at bottom right.\n"
        "Use displayed `sim frame` as `sim_step`. Review frames may also show L/R gripper openings.\n"
        "Failure or suspected slip may return up to six overviews in time order, skipping similar\n"
        "frames. Check whether the object moved with the gripper after closing and when it first\n"
        "shifted relative to the fingers."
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
    """Protect partial credit while pursuing the highest attainable tier.
For all-or-nothing tasks pursue the full goal. Preserve progress when blocked.

Follow the requested final state. For open jaws check each measured opening
against the target (full range if unspecified), even after disengagement.
For a required hold do not open, withdraw or home that hand.
Call `finish` once all milestones are approved and the state holds.""",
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
