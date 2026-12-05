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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._backend import EpisodeFinished
from ._robot import RobotBase
from .features import DEFAULT_FEATURES, PolicyFeatures
from .grasp_plan import GraspPlan
from .image_manager import ImageAction
from .review import ReviewConfig, ReviewSession, action_error_signals
from .sandbox import audit_source, blocked_names, make_builtins, restrict_private_data

#: When camera images are attached to a tool result: after a turn that moved,
#: after each state-changing primitive, only when ``robo.show()`` is called,
#: or never.
IMAGE_POLICIES = ("on-motion", "on-primitive", "on-sim-step", "on-demand", "none")
IMAGE_RETURN_MODES = ("all", "final", "none")
#: What a tool result contains besides the program's own output.  ``pure`` is
#: python-tool semantics: stdout, stderr, the exception, the trailing value and
#: camera feedback and budget after motion.  ``rich`` also adds the robot
#: state, the ledger of primitive calls and step counts.
FEEDBACK_MODES = ("pure", "rich")
MAX_TEXT_CHARS = 20_000


@dataclass
class ArmResult:
    """What a tool hands back: ``result`` (dict) and images, also as content blocks."""

    result: dict[str, Any]
    images: list[bytes] = field(default_factory=list)
    endpoint_indices: tuple[int, ...] = ()
    review_indices: tuple[int, ...] = ()
    image_action: ImageAction | None = None

    @property
    def text_content(self) -> str:
        text = json.dumps(self.result, indent=2, ensure_ascii=False, default=str)
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS] + "\n[truncated]"
        return text

    @property
    def content_blocks(self) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = [{"type": "text", "text": self.text_content}]
        labels = self.result.get("images", []) if "review" in self.result else []
        for index, data in enumerate(self.images):
            if index < len(labels):
                blocks.append({"type": "text", "text": labels[index]})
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


AUTO_END_FINISH_STATUSES = ("no_budget", "stuck", "keep_partial")


class ArmToolkit:
    """The agent's tools around one robot (a :class:`RobotBase`)."""

    _review: ReviewSession | None = None
    _independent_review = False

    def __init__(
        self,
        robo: RobotBase,
        *,
        workspace: Path,
        grasp_plan: GraspPlan | None = None,
        images: bool | str = True,
        feedback: str = "rich",
        max_turns: int | None = None,
        review: ReviewConfig = ReviewConfig(),
        review_log: Path | None = None,
        review_reader: Any = None,
        features: PolicyFeatures = DEFAULT_FEATURES,
        independent_review: bool = False,
        private_roots: tuple[Path, ...] = (),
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
        self._features = features
        self._private_roots = tuple(path.resolve() for path in private_roots)
        self.robo._policy_features = features
        self._independent_review = independent_review
        if independent_review and (images != "on-motion" or review.enabled and review.trigger != "on_error"):
            raise ValueError("Independent review requires on-motion images and the on_error trigger")
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        #: Decision budget: at most this many `python` calls.
        self.max_turns = max_turns
        self.turn_budget_exhausted = False
        self.images = images
        self._review = ReviewSession(review, robo._backend, review_reader) if review.enabled else None
        self._review_log = review_log
        self._image_return_override: str | None = None
        self.finish: dict[str, Any] | None = None
        self.turns: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._displayed: list[Any] = []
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
        self._grasp_plan = grasp_plan
        if grasp_plan is not None:
            self.robo._grasp_plan = grasp_plan
            self._globals.update(plan_grasp=grasp_plan.plan, observe_grasp=grasp_plan.observe)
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
        if getattr(self, "_features", DEFAULT_FEATURES).auto_end:
            finish["description"] = (
                "End the episode early; the scene is judged as it stands. The episode "
                "ends by itself when the task is complete. Call this only when nothing "
                "you can still do would raise the score."
            )
            finish["input_schema"]["properties"]["status"]["enum"] = list(AUTO_END_FINISH_STATUSES)
        main = {
            "name": "python",
            "description": (
                "Execute Python code in a persistent session where `robo` "
                "(the robot), `np`, `math` and `time` are defined. "
                "Variables, functions and imports persist between calls. "
                "Returns stdout, stderr, the exception if any, the value of a "
                "trailing expression, the robot state, and camera images "
                "according to the configured policy. Set `image_return` to "
                "`all`, `final` or `none` to override it."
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
        tools = [main, finish]
        if self._review is not None or self._independent_review:
            # The experiment configuration pins the automatic frames across all methods.
            main["description"] = main["description"].replace(
                " Set `image_return` to `all`, `final` or `none` to override it.", ""
            )
            main["input_schema"]["properties"].pop("image_return")
            if self._review is not None and not self._independent_review and self._review.config.offers_review_last:
                tools.insert(1, {
                    "name": "review_last",
                    "description": "Inspect original images from recent completed action cells in this episode. "
                                   "Ordered by time, with the camera and frame identifier on each image.",
                    "input_schema": {"type": "object", "additionalProperties": False,
                                     "properties": {"cells": {"type": "integer", "minimum": 1,
                                                              "maximum": 3, "default": 1}}},
                })
        return tools

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ArmResult:
        with self._lock:
            image_return = input_dict.get("image_return")
            if (self._review is not None or self._independent_review) and image_return is not None:
                return ArmResult({"error": "Frame return is fixed for this run. Omit image_return."})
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
            try:
                if name == "finish":
                    result = self._finish(input_dict)
                elif (name == "review_last" and self._review is not None and not self._independent_review
                      and self._review.config.offers_review_last):
                    if set(input_dict) - {"cells"}:
                        raise ValueError("review_last accepts only cells")
                    result = self._review_result(input_dict.get("cells", 1))
                elif name == "python":
                    with restrict_private_data(getattr(self, "_private_roots", ())):
                        result = self._python(str(input_dict.get("code", "")))
                else:
                    result = ArmResult({"error": f"unknown tool: {name}"})
            except Exception as exc:  # noqa: BLE001 - never crash the server
                result = ArmResult({"error": f"{type(exc).__name__}: {exc}"})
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
        if self._features.auto_end and args.get("status") not in AUTO_END_FINISH_STATUSES:
            return ArmResult({
                "error": "Unsupported finish status. Allowed reasons: no_budget, stuck, keep_partial.",
                "allowed_statuses": list(AUTO_END_FINISH_STATUSES),
            })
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
        if moved and self._features.step_budget:
            result["budget"] = self.robo._readonly("motion_budget", {})
        if self.feedback != "pure":
            self._add_rich_feedback(result, records, moved, steps_before, steps_after)
        feedback = self._attach_images(result, moved, result if self.feedback != "pure" else {}, records)
        if moved and self._features.image_manager:
            feedback.image_action = self._image_action(records, result)
        return feedback

    def _add_rich_feedback(self, result, records, moved, steps_before, steps_after):
        result["primitive_calls"] = [
            {
                "tool": r.tool,
                "kwargs": r.kwargs,
                "ok": r.ok,
                "error": r.error,
                **{k: v for k, v in r.summary.items() if k != "eef_pos"},
            }
            for r in records
            if r.tool not in ("artifact", "other_wrist")
        ][-40:]
        result["moved"] = moved
        result["env_steps"] = (
            steps_after - steps_before
            if steps_before is not None and steps_after is not None
            else None
        )
        result["state"] = _state_dict(self.robo)

    @staticmethod
    def _image_action(records, result):
        def action_arms(record):
            arm = record.kwargs.get("arm")
            if arm == "both" or record.tool == "move_both":
                return frozenset(("left", "right"))
            return frozenset((arm,)) if arm in ("left", "right") else frozenset()

        actions = {r.index: r for r in records if r.stateful}
        last = next(reversed(actions.values()))
        signals = action_error_signals(list(actions.values()), result)
        failed = bool(signals or result.get("episode_finished") or result.get("error"))
        arms = frozenset().union(*(action_arms(r) for r in actions.values()))
        failed_arms = frozenset().union(*(action_arms(actions[s["call"]]) for s in signals
                                          if s.get("call") in actions))
        tool = {"move_pose": "move_to", "grip": "set_gripper"}.get(last.tool, last.tool)
        side = "/".join(sorted(action_arms(last)))
        description = " ".join(part for part in (tool, side, "有异常" if failed else "完成") if part)
        return ImageAction(description, arms, failed_arms, failed)

    def _attach_images(
        self,
        result: dict[str, Any],
        moved: bool,
        _unused: dict[str, Any],
        records: list[Any],
    ) -> ArmResult:
        images: list[bytes] = []
        requested = self.robo._take_show_requests()
        attached: list[str] = []
        endpoints: tuple[int, ...] = ()
        review_indices: tuple[int, ...] = ()
        if self._review is not None and not self._independent_review:
            return self._review_feedback(result, moved, records, requested)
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
                for frame in frames:
                    for camera, data in frame["images"].items():
                        images.append(_to_png(data))
                        attached.append(
                            f"step_{frame['step']:04d}_sim_{frame['sim_step']:03d}_{camera}"
                        )
        elif policy == "on-primitive" and moved:
            for record in records:
                if not record.stateful or record.summary.get("step") is None:
                    continue
                start = len(images)
                for name in type(self.robo).ON_MOTION_IMAGES:
                    try:
                        images.append(self.robo.artifact(name, step=int(record.summary["step"])))
                        attached.append(name)
                    except Exception:  # noqa: BLE001 - image is optional
                        continue
                if len(images) > start:
                    endpoints = tuple(range(start, len(images)))
        elif policy == "on-motion" and moved:
            wanted = list(type(self.robo).ON_MOTION_IMAGES)
            for name in wanted:
                try:
                    images.append(self.robo.artifact(name))
                    attached.append(name)
                except Exception:  # noqa: BLE001 - image is optional
                    continue
        elif policy == "on-demand":
            wanted = self.robo._show_artifacts(requested)
            for name in wanted:
                try:
                    images.append(self.robo.artifact(name))
                    attached.append(name)
                except Exception:  # noqa: BLE001 - image is optional
                    continue
        else:
            wanted = []
        if moved and policy == "on-sim-step":
            endpoints = self._endpoint_views(records, attached, images)
        elif moved and policy in ("on-motion", "on-demand"):
            endpoints = tuple(range(len(images)))
        if self._independent_review:
            review_indices = self._append_error_review(result, moved, records, attached, images)
            for name in self.robo._show_artifacts(requested):
                try:
                    images.append(self.robo.artifact(name))
                    attached.append(f"requested_{name}")
                except (IndexError, OSError, KeyError, RuntimeError, ValueError):
                    continue
        displayed, self._displayed = self._displayed, []
        for index, item in enumerate(displayed):
            try:
                images.append(_to_png(item))
                attached.append(f"display_{index}")
            except Exception as exc:  # noqa: BLE001 - reported, not fatal
                result.setdefault("display_errors", []).append(f"{type(exc).__name__}: {exc}")
        if attached:
            result["images"] = attached
        return ArmResult(result, images, endpoints, review_indices)

    def _endpoint_views(self, records, names, images):
        """Mark the last motion's actual archived views, adding a missing camera once."""
        last = next((r for r in reversed(records) if r.stateful), None)
        step = last.summary.get("step") if last else None
        if step is None:
            return ()
        indices = []
        for artifact in self.robo.ON_MOTION_IMAGES:
            try:
                data = self.robo.artifact(artifact, step=step)
            except (IndexError, OSError, KeyError, RuntimeError, ValueError):
                continue
            if not data:
                continue
            camera = artifact.removesuffix(".png")
            for i in reversed(range(len(names))):
                label = names[i].removesuffix(".png")
                if ((label == camera or label.startswith(f"step_{step:04d}_") and label.endswith("_" + camera))
                        and images[i] == data):
                    indices.append(i)
                    break
            else:
                indices.append(len(images))
                names.append(f"step_{step:04d}_final_{artifact}")
                images.append(data)
        return tuple(indices)

    def _log_review(self, event):
        if self._review_log is not None:
            with self._review_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _review_result(
        self, cells: int, *, origin: str = "requested", error_signals: list[dict] | None = None
    ) -> ArmResult:
        info, selected, images = self._review.render(cells)
        if error_signals:
            info["error_signals"] = error_signals
        self._log_review(dict(kind="packet", origin=origin, trigger=self._review.config.trigger,
                              tool_turn=len(self.turns),
                              method=self._review.config.method, **info, selected=selected))
        return ArmResult({"review": info, "images": [s["name"] for s in selected]}, images,
                         review_indices=tuple(range(len(images))))

    def _append_error_review(self, result, moved, records, names, images) -> tuple[int, ...]:
        if not moved:
            return ()
        cell = result.get("cell", result.get("program"))
        signals = action_error_signals(records, result)
        if not signals:
            return ()
        self._log_review(dict(kind="action_error", cell=cell, tool_turn=len(self.turns), signals=signals))
        if self._review is not None:
            self._review.remember(cell, records)
            packet = self._review_result(1, origin="automatic", error_signals=signals)
            result["review"] = packet.result["review"]
            names.extend(packet.result["images"])
            start = len(images)
            images.extend(packet.images)
            return tuple(range(start, len(images)))
        return ()

    def _review_feedback(self, result, moved, records, requested) -> ArmResult:
        cell = result.get("cell", result.get("program"))
        self._review.remember(cell, records)
        names, images = [], []
        review_indices: tuple[int, ...] = ()
        trigger = self._review.config.trigger
        signals = action_error_signals(records, result) if moved and trigger == "on_error" else []
        if moved and (trigger == "after_cell" or signals):
            packet = self._review_result(1, origin="automatic", error_signals=signals)
            result["review"] = packet.result["review"]
            names, images = packet.result["images"], packet.images
            review_indices = packet.review_indices
        endpoints = self._endpoint_views(records, names, images) if moved else ()
        if moved and not images:
            result.setdefault("review", {"cells": [cell], "no_observation": True})
        automatic = len(images)
        for artifact in self.robo._show_artifacts(requested):
            try:
                images.append(self.robo.artifact(artifact))
                names.append(f"requested_{artifact}")
            except (IndexError, OSError, KeyError, RuntimeError, ValueError):
                continue
        displayed, self._displayed = self._displayed, []
        for index, item in enumerate(displayed):
            try:
                images.append(_to_png(item))
                names.append(f"display_{index}")
            except Exception as exc:
                result.setdefault("display_errors", []).append(f"{type(exc).__name__}: {exc}")
        if names:
            result["images"] = names
        self._log_review(dict(kind="cell_feedback", cell=cell, method=self._review.config.method,
                              trigger=self._review.config.trigger, automatic=names[:automatic],
                              explicit=names[automatic:]))
        return ArmResult(result, images, endpoints, review_indices)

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
        if self._grasp_plan is not None:
            self._grasp_plan.cell = index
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
        except SystemExit as exc:  # exit()/quit() are removed, sys is not importable
            extra["exception"] = f"SystemExit: {exc}"
        except Exception:  # noqa: BLE001 - reported to the agent
            failure = traceback.format_exc()
            for folder in getattr(self, "_private_roots", ()):
                failure = failure.replace(str(folder), "[private data]")
            extra["exception"] = _trim(failure, 4000)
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

{observer_guidance}
{synchronized_move}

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

{grasp_checks}Use the wrist view or re-localize after a small lift to
confirm the intended object moved with the gripper before carrying it sideways.

### Placement

Keep the gripper closed while moving near the destination, then stop and
inspect. Check the images and robot state, and correct the position if needed.
Release only in a later, separate tool call once alignment is credible. After
releasing, inspect the images and state to confirm that the object was placed
successfully.

### Insertion

For an insertion, first move the working hand to the approach position aligned
with the insertion point and stop before entering it. Inspect existing synchronized
views first. Reposition a free hand only if the point remains occluded. Inspect the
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

You control {robot_blurb} through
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

Your working directory is a scratch workspace: you may keep notes or helper
files there.  Do not read files outside it and do not use the shell to reach
the simulator; every action goes through `python`.
"""

IMAGE_NOTES = {
    "review-after-cell": (
        "After each action cell, inspect the returned original observations in timestamp and "
        "camera order. Compare the object's visible state with the intended change before "
        "choosing your next action. Report uncertainty when contact or support is obscured."
    ),
    "review-on-request": (
        "After an action cell, inspect the final observations. If the action's course or "
        "outcome is unclear, call review_last(cells=1) to see the recorded observations. "
        "Use up to three recent completed action cells to follow a change across cell boundaries."
    ),
    "review-on-error": (
        "After an action cell with a reported motion failure or an execution error, the executor "
        "automatically attaches a replay of that cell. Read its error_signals and labeled camera "
        "images before choosing the next action. Otherwise you receive the final observations. "
        "When a grasp must hold an object, check the gripper result (for example, assert g.holding "
        "after assigning the grasp result to g). If an outcome is unclear or you suspect a slip, "
        "call the read-only tool review_last(cells=1), up to three recent action cells."
    ),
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
        "At the end of each tool call, every Bridge image frame captured while "
        "each state-changing primitive ran is attached in receive order, including "
        "the last frame. Read frames in code with `robo.sim_frames(step)`; use "
        "the tool argument `image_return='final'` to return only the final "
        "observation. Each frame has an `images` mapping of RGB numpy arrays; "
        "pass a processed image to `display(image)` to attach it to the result."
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
    "The image window is bounded by max_context_images. The runtime retains the task's "
    "opening views and the latest available motion endpoint before older process images. "
    "The raw observations stay in the local episode archive."
)
MANAGED_IMAGE_CONTEXT_NOTE = (
    "The image history keeps the opening head view, the latest available endpoint for each "
    "camera and the latest unresolved automatic error review for a few action cells. "
    "Near-identical endpoints can refer to an earlier image. When history is compacted, a text "
    "placeholder identifies each removed frame. Use a fresh view if current evidence is unclear."
)
UNPROTECTED_CONTEXT_NOTE = (
    "The image window is bounded by max_context_images. The runtime keeps the newest images. "
    "The raw observations stay in the local episode archive."
)
ERROR_REVIEW_NOTE = (
    "After an action cell with a reported motion failure or an execution error, "
    "the executor also attaches a replay of that cell. Read its error_signals and labeled "
    "camera images before choosing your next action."
)

#: What a tool result holds besides images, per feedback mode.
FEEDBACK_NOTES = {
    "pure": (
        "The tool returns stdout, stderr, exceptions and the value of a trailing expression. "
        "After motion, budget reports remaining environment steps, estimated home steps "
        "and their difference. Print motion receipts or inspect robo.state() for details."
    ),
    "rich": (
        "The tool returns stdout, stderr, the exception if any, the value of "
        "a trailing expression, the ledger of primitive calls made during "
        "the call and the robot state. After motion, budget reports remaining environment steps, "
        "estimated home steps and their difference."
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

AUTO_END_SCORING_NOTES = (
    "- The benchmark checks the scene after every simulator step and ends the\n"
    "  episode by itself the moment every task condition is met. That is a success.\n"
    "  While the episode is still running, the task is not complete, however\n"
    "  finished the pictures look.",
    "- When the scene looks complete but the episode keeps running, go through the\n"
    "  instruction and official description condition by condition. Use the images\n"
    "  and robot state to find and fix what is missing: the pose of an arm, an open\n"
    "  gripper, an object fully supported, or the order the Scoring section gives.\n"
    "  If it still runs after two careful rounds of fixes, consider `stuck` or\n"
    "  `keep_partial`.\n"
    "- `finish` ends the episode early and the scene is judged as it stands. Call\n"
    "  it only with `no_budget` (not enough steps for another attempt), `stuck`\n"
    "  (no way forward), or `keep_partial` (another attempt risks partial credit).",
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
    features: PolicyFeatures = DEFAULT_FEATURES,
    append_error_review: bool = False,
    fixed_images: bool = False,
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
        features=features,
        append_error_review=append_error_review,
        fixed_images=fixed_images,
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
    max_env_steps: int,
    images: str = "on-motion",
    feedback: str = "rich",
    budget_mode: str = "wall",
    robot: dict[str, str] | None = None,
    features: PolicyFeatures = DEFAULT_FEATURES,
    append_error_review: bool = False,
    fixed_images: bool = False,
) -> str:
    words = dict(DEFAULT_ROBOT, **(robot or {}))
    image_note = IMAGE_NOTES[images].format(show_examples=words["show_examples"])
    if fixed_images:
        image_note += " The frame return is fixed for this episode."
    if features.image_manager:
        image_note += "\n" + MANAGED_IMAGE_CONTEXT_NOTE
    else:
        image_note += "\n" + (IMAGE_CONTEXT_NOTE if features.opening_images else UNPROTECTED_CONTEXT_NOTE)
    if append_error_review:
        image_note += "\n" + ERROR_REVIEW_NOTE
    feedback_note = FEEDBACK_NOTES[feedback]
    if not features.step_budget:
        feedback_note = feedback_note.replace(
            "After motion, budget reports remaining environment steps, estimated home steps "
            "and their difference.", ""
        ).strip().replace(".  Print", ". Print")
    synchronized_move = (
        "For independent pre-positioning in separate work areas, use a single synchronized "
        "`robo.move_both(left, right)` move.\n" if features.move_both else ""
    )
    grasp_checks = (
        "Check Move.reached and Move.blocked inside the same Python cell. Stop the cell\n"
        "on a refused or blocked move before issuing a dependent command. After a visually\n"
        "aligned approach, close the gripper and inspect opening, holding and width_m in that cell.\n"
        "On XPolicyLab these values come from a control target adjusted using joint position. "
        "Treat them as clues. If grasp evidence is unclear, stop before a dependent move, "
        "inspect the wrist and, if safe, use a small vertical verification lift. " if features.same_cell_checks else
        "After a visually aligned approach, close the gripper. "
    )
    if features.observer_arm:
        wrist = ("`robo.other_wrist(working_arm)` or the named wrist camera via `robo.image`"
                 if features.other_wrist else "the named wrist camera via `robo.image`")
        observer_guidance = (
            "For single-arm work, first inspect both arms and the head and wrist views at the same step. "
            "Confirm that the free arm's wrist sees the work area and clears the working arm and its path. "
            "If needed, move only the free arm with `robo.move_to(..., arm=observer, gripper=robo.KEEP)` "
            "in a separate Python call, then verify its returned view before the working arm moves. "
            f"With the observer in place, use {wrist} to read its view. "
            "Keep the observer stationary during work. Reposition it separately if the view is lost "
            "or it obstructs the path. When both arms are needed for contact or support, plan both roles."
        )
    else:
        observer_guidance = (
            "Read the head and both wrist views at the same recorded step before moving a camera.\n"
            "If occlusion still prevents a judgment, reposition a free arm only when it is\n"
            "not gripping or supporting an object and its path clears the working arm."
        )
    ending_note = ENDING_NOTES[budget_mode].format(
        budget_s=budget_s,
        max_env_steps=max_env_steps,
        tool="python",
    )
    scoring_head, scoring_tail = AUTO_END_SCORING_NOTES if features.auto_end else SCORING_NOTES
    protocol = INTERACTION_PROTOCOL
    if features.demo_brief:
        point = "- Scene facts / unresolved questions: ..."
        protocol = protocol.replace(point, point + "\n- Demonstration reading: the stages and arm "
            "roles the demonstration shows, grasp orientation, opening, and heights. Explain what "
            "differs in the current scene and what you will measure again.")
    return CELLS_CONTRACT.format(
        budget_s=budget_s,
        max_env_steps=max_env_steps,
        image_note=image_note,
        feedback_note=feedback_note,
        ending_note=ending_note,
        scoring_head=scoring_head,
        scoring_tail=scoring_tail,
        interaction_protocol=protocol.format(
            observer_guidance=observer_guidance, synchronized_move=synchronized_move, grasp_checks=grasp_checks,
        ),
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
