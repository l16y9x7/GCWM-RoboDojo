# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Drive one episode: boot the robot over RoboDojo's evaluation client and run the agent.

:func:`play_episode` is what the XPolicyLab adapter's ``model.py`` calls for each episode.
The host (``GCWM.hosts.xpolicylab_robodojo``) wraps the evaluation client's observations
in the robot class, :class:`GCWM.arms.ArmToolkit` gives the agent its ``python``, ``finish``
and ``give_up`` tools, and :func:`GCWM.openai_runtime.run_openai_agent` runs the conversation
against an OpenAI-compatible endpoint.  This module owns the budget and ``result.json``.
One episode per call.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import sys
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

from ._backend import Ledger
from .arms import ArmToolkit, arm_contract_parts, robot_words
from .demonstrations import opening_overview
from .evidence import MilestoneRecorder
from .harness import build_harness_prompt, seed_workspace
from .hosts.common import RESULT_SCHEMA, stop_all
from .openai_runtime import run_openai_agent
from .prompt import knowledge_text, with_robot_details
from .robots import RobotAdapter, get_adapter
from .sandbox import DESCRIPTION as SANDBOX_DESCRIPTION
from .sandbox import module_note


_workspace_lock = threading.Lock()


def _atomic_result(path: Path, record: dict[str, Any]) -> None:
    """Readers must see a whole record, including while the richer one replaces it."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _terminal_record(result: dict[str, Any], archive_status: str) -> dict[str, Any]:
    """Keep the outcome independent of transcript size and serializability."""
    keys = (
        "schema", "system", "backend", "robot", "suite", "task", "seed", "model", "policy_mode",
        "created_at", "status", "reason", "error", "environment_success", "policy_wall_s",
        "total_wall_s", "calls", "call_records", "stateful_calls", "env_steps", "env_steps_total",
        "tool_turns", "archive_errors",
    )
    return {**{k: result[k] for k in keys if k in result}, "archive_status": archive_status}


@contextmanager
def _archive_part(result: dict[str, Any], name: str):
    """A broken diagnostic must not change the verdict or skip later files."""
    try:
        yield
    except Exception as exc:
        result.setdefault("archive_errors", {})[name] = f"{type(exc).__name__}: {exc}"[:500]


def _client_verdict(result: dict[str, Any], bridge: Any) -> None:
    """Recover an already delivered verdict even when the agent raised while unwinding."""
    verdict = getattr(bridge, "over", None)
    if not isinstance(verdict, dict):
        return
    count = verdict.get("executed_action_steps", verdict.get("step"))
    if type(count) is int and count >= 0:
        result["env_steps_total"] = count
    # Bridge.abandon() synthesizes success=False on reset without an evaluator verdict.
    # An actor's deliberate give_up, in contrast, receives an ordinary trial_end.
    if verdict.get("success") is not True and (verdict.get("abandoned") or verdict.get("cancelled")):
        result["environment_success"] = None
        if result["status"] == "completed":
            result.update(status="cancelled", reason="client cancelled the episode")
    elif isinstance(verdict.get("success"), bool):
        result["environment_success"] = verdict["success"]


def _reset_workspace(out_dir: Path) -> tuple[Path, list[str]]:
    workspace = out_dir.resolve() / "workspace"
    if workspace.resolve() != workspace:
        raise ValueError("episode workspace must be inside its own result directory")
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir()
    return workspace, seed_workspace(workspace)


@contextmanager
def _use_workspace(workspace: Path):
    previous = Path.cwd()
    previous_path = sys.path.copy()
    os.chdir(workspace)
    sys.path.insert(0, str(workspace))
    try:
        yield
    finally:
        try:
            local = []
            for name, module in sys.modules.copy().items():
                if isinstance(module, ModuleType):
                    fields = vars(module)
                    origin = fields.get("__file__")
                    spec = fields.get("__spec__")
                    paths = (origin,) if origin else (getattr(spec, "submodule_search_locations", None) or ())
                    if any(isinstance(p, str) and Path(p).is_relative_to(workspace) for p in paths):
                        local.append(name)
            for name in local:
                sys.modules.pop(name, None)
        finally:
            os.chdir(previous)
            sys.path[:] = previous_path
            for path in list(sys.path_importer_cache):
                if isinstance(path, str) and Path(path).is_relative_to(workspace):
                    sys.path_importer_cache.pop(path, None)
            importlib.invalidate_caches()


def _recordable(options: dict[str, Any]) -> dict[str, Any]:
    """What of a host's boot options ``result.json`` can hold: live objects by their type."""

    kept: dict[str, Any] = {}
    for key, value in options.items():
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            kept[key] = f"<{type(value).__name__}>"
        else:
            kept[key] = value
    return kept


def _conclude(backend: Any) -> None:
    """Tell a backend that the policy has finished, where it wants to know.

    A host that runs RoboDojo's own evaluation loop lets that loop judge the scene once, when
    the policy is done: its backend has ``conclude()``.
    """

    conclude = getattr(backend, "conclude", None)
    if callable(conclude):
        conclude()


def _full_guide(
    adapter: RobotAdapter,
    *,
    images: str,
    feedback: str,
    budget_mode: str,
) -> str:
    definitions, guidelines = arm_contract_parts(
        images=images,
        feedback=feedback,
        budget_mode=budget_mode,
        robot=robot_words(adapter),
    )
    calibration = getattr(adapter.robot_cls, "_camera_intrinsics", None)
    controls = [definitions.rstrip()]
    if calibration is not None:
        cameras = calibration()
        controls.append(
            "## Fixed camera intrinsics\n\n"
            "Use `K = np.asarray(robo.intrinsics[camera]['intrinsic_matrix'])`. "
            "Shape is [height, width, channels]. "
            "K uses original image pixels (x = column, y = row). Convert overview coordinates "
            "to original camera pixels first.\n"
            + "\n".join(
                f"- {name}  shape={meta['shape']}  K={meta['intrinsic_matrix']}"
                for name, meta in cameras.items()
            )
            + "\nFor a pose, read `robo.camera_meta(camera, step=s)['extrinsic_matrix']` "
            "at the matching action step. The head pose stays fixed. Refresh wrist poses "
            "after arm motion."
        )
    controls.append("## Measuring a scene")
    guide = build_harness_prompt(guidelines.rstrip(), definitions="\n\n".join(controls))
    return with_robot_details(guide, adapter.robot_cls, knowledge_text(adapter.knowledge))


def build_prompt_parts(
    card: Any,
    *,
    budget_s: int | None = None,
    images: str = "on-motion",
    feedback: str = "rich",
    budget_mode: str = "wall",
    adapter: RobotAdapter | None = None,
    demo_status: Literal["attached", "unavailable", "on_demand"] | None = None,
    lite_mode: bool = False,
) -> tuple[str, str]:
    """Keep the actor's fixed instructions separate from all episode inputs."""
    adapter = adapter or get_adapter(getattr(card, "robot", "robodojo_xpl_rgb"))
    if lite_mode:
        from .lite_prompt import lite_guide

        guide = lite_guide(adapter.robot_cls, images=images, feedback=feedback)
    else:
        guide = _full_guide(adapter, images=images, feedback=feedback, budget_mode=budget_mode)
    task = card.render()
    if demo_status is not None:
        note = {
            "attached": "Demo grid attached (example 1).",
            "unavailable": "No demo available. Plan from live observations.",
            "on_demand": "Demo availability unchecked. Request the grid if needed.",
        }[demo_status]
        header = "# Task card\n"
        if task.startswith(header):
            task = f"{header}- {note}\n" + task.removeprefix(header)
        else:
            task = f"{note}\n\n{task}"
    return guide, task


def build_prompt(card: Any, **options: Any) -> str:
    """Full opening text, with the task card after the shared instructions."""
    return "\n\n".join(build_prompt_parts(card, **options))


def play_episode(
    cell: Any,
    out_dir: Path,
    *,
    model: str,
    budget_s: float = 1200.0,
    base_url: str | None = None,
    api_key_env: str | None = None,
    images: str = "on-motion",
    feedback: str = "rich",
    max_attempts: int = 3,
    max_turns: int | None = None,
    robot: str = "robodojo_xpl_rgb",
    boot_options: dict[str, Any] | None = None,
    openai_options: dict[str, Any] | None = None,
    demonstrations: Any = None,
) -> dict[str, Any]:
    """Run one episode on ``cell`` and write ``result.json``.

    ``robot`` selects the adapter (robot class, host module, knowledge); ``cell`` is that
    host's ``Cell`` and ``boot_options`` its ``boot`` keyword arguments (the bridge the
    adapter serves).  The agent runs in-process against ``base_url`` (else ``OPENAI_BASE_URL``
    or ``GCWM_BASE_URL``), the key read from ``api_key_env`` (else ``OPENAI_API_KEY``);
    ``openai_options`` are :func:`run_openai_agent`'s keyword arguments (``temperature``,
    ``max_tokens``, ``extra_body``, ``image_max_side``, ``nudges`` ...).  ``max_turns``
    switches the episode to a decision budget: at most that many tool calls, ``budget_s``
    then being only a safety ceiling that the prompt does not mention.
    """

    adapter = get_adapter(robot)
    host = adapter.host_module()
    boot_options = dict(boot_options or {})
    bridge = boot_options.get("bridge")
    lite_mode = bool((openai_options or {}).get("lite_mode", False))
    if lite_mode:
        # Do not inherit a dispatch gate from a previous experiment on this host.
        boot_options["audit_dir"] = ""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "system": "GCWM",
        "backend": adapter.name,
        "robot": adapter.name,
        "suite": cell.suite,
        "task": cell.task,
        "seed": cell.seed,
        "task_language": None,
        "model": model,
        "images": images,
        "feedback": feedback,
        "max_turns": max_turns,
        "budget_mode": "calls" if max_turns else "wall",
        "environment_success": None,
        "status": "boot_error",
        "reason": None,
        "error": None,
        "finish": None,
        "calls": 0,
        "stateful_calls": 0,
        "env_steps": 0,
        "tool_turns": 0,
        "policy_wall_s": None,
        "startup_s": None,
        "total_wall_s": None,
        "timeout_s": budget_s,
        "max_episode_steps": cell.max_episode_steps,
        "prompt": None,
        "generation": None,
        "host": {
            "python": sys.executable,
            "cuda_device": cell.cuda_device,
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "GCWM": {
            "evaluation_id": str(boot_options.get("GCWM_run_id") or "") or None,
            "trial_id": boot_options.get("trial_id"),
            "action_case_id": boot_options.get("action_case_id"),
        },
        "notes": [],
    }
    toolkit = None
    daemons: list[Any] = []
    live_calls_path = out_dir / "calls.live.jsonl"

    def live_call_hook(phase: str, record: Any, context: dict[str, Any]) -> None:
        """Append primitive start/end events while the agent is executing."""
        payload = record.to_dict()
        payload["phase"] = phase
        payload["cell"] = context.get("cell")
        payload["tool_context"] = context.get("tool")
        with live_calls_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
            handle.flush()

    ledger = Ledger(live_hook=live_call_hook)
    arm_toolkit: ArmToolkit | None = None
    session = ExitStack()
    path = out_dir / "result.json"
    listen = getattr(bridge, "set_verdict_hook", None)
    publish_lock = threading.Lock()
    finalizing = False
    verdict_saved = False

    def save_client_verdict():
        nonlocal verdict_saved
        # An HTTP response may take longer than the client's trial_end grace period.
        # Publish from the client thread, outside the bridge lock. Do not race the
        # normal writer, claim unfinished counts or overwrite a completed report.
        with publish_lock:
            if finalizing or path.exists():
                return
            brief = _terminal_record(result, "pending")
            for key in ("calls", "stateful_calls", "env_steps", "tool_turns"):
                brief.pop(key, None)
            brief.update(status="completed", total_wall_s=time.perf_counter() - started)
            _client_verdict(brief, bridge)
            with _archive_part(result, "client_verdict"):
                _atomic_result(path, brief)
                verdict_saved = True

    try:
        if callable(listen):
            listen(save_client_verdict)
        # Cwd and imports are process-wide. A reset can arrive while the old worker unwinds.
        session.enter_context(_workspace_lock)
        workspace, seeded = _reset_workspace(out_dir)
        toolkit, daemons = host.boot(cell, out_dir, **boot_options)
        result["host"]["boot_options"] = _recordable(boot_options)
        if result["GCWM"].get("evaluation_id"):
            result["GCWM"]["source"] = "xpolicylab.websocket"
        result["host"]["sandbox"] = SANDBOX_DESCRIPTION
        result["host"]["sandbox_modules"] = module_note()
        result["startup_s"] = time.perf_counter() - started
        backend = host.make_backend(toolkit)
        card = host.dump_card(toolkit, cell, out_dir)
        result["task_language"] = card.task_language
        robo = adapter.robot_cls(backend, ledger=ledger)
        if lite_mode:
            robo._lite_mode = True
            ledger.memory.lite_mode = True
            result["policy_mode"] = "lite"
        robo._demonstrations = demonstrations
        # The contract tells the agent its working directory is the scratch workspace; make
        # that true for code run by the `python` tool.  Everything the host touches from here
        # on uses absolute paths.
        session.enter_context(_use_workspace(workspace))
        result["harness"] = {"files": seeded, "workspace": str(workspace / "harness")}
        import harness.events as harness_events

        milestone_recorder = MilestoneRecorder(robo, workspace, out_dir)
        ledger.memory.enable_graph()
        if getattr(toolkit, "_audit", None) is not None:
            from .iteration import IterationAudit
            ledger.audit = IterationAudit(out_dir)
        harness_events.bind(milestone_recorder, scene=ledger.memory)
        result["milestone_evidence"] = {
            "index": str(milestone_recorder.archive / "checks.jsonl"),
            "workspace_index": str(workspace / "harness/checkpoints.jsonl"),
        }
        arm_toolkit = ArmToolkit(
            robo,
            workspace=workspace,
            images=images,
            feedback=feedback,
            max_turns=max_turns,
        )
        arm_toolkit.image_context_provider = milestone_recorder.drain
        arm_toolkit.milestone_recorder = milestone_recorder
        # Reserve a single image slot for the live scene. A skipped lookup
        # does not establish that the reference is unavailable.
        if demonstrations is not None and (openai_options or {}).get("max_context_images") == 1:
            opening_demo, demo_status = None, "on_demand"
        else:
            opening_demo = opening_overview(demonstrations)
            demo_status = "attached" if opening_demo else "unavailable"
        prompt = build_prompt(
            card,
            images=images,
            feedback=feedback,
            adapter=adapter,
            demo_status=demo_status,
            lite_mode=lite_mode,
        )
        (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        result["prompt"] = {
            "chars": len(prompt),
            "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "images": list(card.images.values()),
            "opening_demo": opening_demo[0] if opening_demo else None,
            "harness": True,
        }
        events_path = out_dir / "openai_events.jsonl"
        events_path.write_bytes(b"")  # fresh for this episode; retries below append
        images_in = list(card.images.values())
        if not base_url:
            base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get("GCWM_BASE_URL")
        if not base_url:
            raise ValueError("the agent needs a base URL (OPENAI_BASE_URL or GCWM_BASE_URL)")
        result["host"]["base_url"] = base_url
        policy_started = time.perf_counter()
        result["status"] = "error"  # boot is complete, a subsequent exception belongs to the run
        attempts = 0
        generation: dict[str, Any] | None = None
        while True:
            attempts += 1
            remaining = budget_s - (time.perf_counter() - policy_started)
            if remaining <= 0:
                status, returncode = "timeout", None
                break
            generation = run_openai_agent(
                prompt,
                images_in,
                arm_toolkit,
                model=model,
                base_url=base_url,
                api_key=(
                    os.environ.get(api_key_env) if api_key_env else os.environ.get("OPENAI_API_KEY")
                ),
                max_turns=max_turns,
                budget_s=remaining,
                out_dir=out_dir,
                on_timeout=lambda: robo._stop_episode("timeout"),
                initial_image_cameras=list(card.images),
                opening_demo=opening_demo,
                review_plan=lambda: {**milestone_recorder.context(), "task_instruction": card.task_language},
                # a backend whose environment somebody else owns says when that owner has
                # ended the episode
                should_stop=getattr(backend, "episode_over", None),
                **(openai_options or {}),
            )
            status, returncode = generation["status"], generation["returncode"]
            if generation.get("archive_errors"):
                result.setdefault("archive_errors", {}).update(generation["archive_errors"])
            if status == "error":
                # The provider failed after the retries: judged below like any other provider
                # failure (planner_error when nothing was solved and finish was never called).
                status = "completed"
            # A planner that died before touching the robot (provider overload, 429, transport
            # error) is retried; the episode state is untouched.
            if (
                status == "completed"
                and generation.get("errors")
                and not arm_toolkit.turns
                and getattr(bridge, "over", None) is None
                and attempts < max_attempts
            ):
                result["notes"].append(
                    f"attempt {attempts}: planner failed before any tool call; retrying"
                )
                time.sleep(15)
                continue
            break
        result["policy_wall_s"] = time.perf_counter() - policy_started
        result["status"] = status
        result["reason"] = "timeout" if status == "timeout" else None
        if status == "blocked":
            result["reason"] = generation["blocked_reason"]
        result["openai_returncode"] = returncode
        result["planner_attempts"] = attempts
        result["generation"] = generation or {
            "runtime": "openai",
            "errors": ["the wall clock expired before the agent started"],
            "tool_calls": {},
        }
        result["finish"] = arm_toolkit.finish
        result["generation"]["sandbox_flags"] = arm_toolkit.sandbox_flags
        if arm_toolkit.sandbox_flags:
            result["notes"].append(
                f"{len(arm_toolkit.sandbox_flags)} cell(s) raised sandbox audit flags; "
                "see tool_turns.json"
            )
        if getattr(bridge, "over", None) is None:
            _conclude(backend)
        if bridge is None:
            result["environment_success"] = bool(backend.solved())
        else:
            _client_verdict(result, bridge)
        if (result["status"] == "completed" and (arm_toolkit.finish or {}).get("status") == "abandoned"
                and not result["environment_success"]):
            result["reason"] = arm_toolkit.finish["give_up_review"]["reason"]
        if (
            result["status"] == "completed"
            and arm_toolkit.turn_budget_exhausted
            and not result["environment_success"]
        ):
            result["status"] = "call_budget"
            result["reason"] = f"call budget exhausted ({max_turns})"
        if (
            result["status"] == "completed"
            and result["generation"].get("errors")
            and arm_toolkit.finish is None
            and not result["environment_success"]
        ):
            # The provider dropped the session (overload, 429, transport) and the agent never
            # got to finish.  The status records why the episode ended; the episode is reported
            # as it stands, like any other.
            result["status"] = "planner_error"
            result["reason"] = "provider error mid-episode"
        if "env_steps_total" not in result:
            result["env_steps_total"] = backend.env_steps()
        if status == "completed" and returncode != 0:
            result["notes"].append(f"the agent loop exited {returncode}")
        if result["generation"].get("errors"):
            result["notes"].append(f"the agent loop reported errors; see {events_path.name}")
    except BaseException as exc:  # noqa: BLE001 - the result records the failure
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        if result["status"] == "boot_error":
            result["notes"].append("host failed before the agent started")
        elif result["status"] not in ("timeout", "cancelled"):
            result["status"] = "error"
        _client_verdict(result, bridge)
    finally:
        if callable(listen):
            listen(None)
        with publish_lock:
            finalizing = True
            _client_verdict(result, bridge)
        result["calls"] = ledger.total_calls
        result["call_records"] = len(ledger)
        result["stateful_calls"] = ledger.stateful_calls()
        result["env_steps"] = ledger.env_steps()
        if arm_toolkit is not None:
            result["tool_turns"] = len(arm_toolkit.turns)
        # The client can reclaim the worker while large diagnostics are still being archived.
        result["total_wall_s"] = time.perf_counter() - started
        with _archive_part(result, "terminal_record"):
            _atomic_result(path, _terminal_record(result, "pending"))
        with _archive_part(result, "workspace"):
            session.close()
        with _archive_part(result, "host"):
            stop_all(toolkit, daemons)
        if arm_toolkit is not None:
            with _archive_part(result, "tool_turns.json"):
                (out_dir / "tool_turns.json").write_text(
                    json.dumps(arm_toolkit.turns, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
        with _archive_part(result, "calls.jsonl"):
            ledger.write_jsonl(out_dir / "calls.jsonl")
        with _archive_part(result, "scene_memory.json"):
            (out_dir / "scene_memory.json").write_text(
                json.dumps(ledger.memory.archive(), ensure_ascii=False, separators=(",", ":"), default=repr) + "\n",
                encoding="utf-8",
            )
        with _archive_part(result, "preview_history.json"):
            (out_dir / "preview_history.json").write_text(
                json.dumps(ledger.preview_history.summary(limit=None), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        with _archive_part(result, "GCWM.json"):
            (out_dir / "GCWM.json").write_text(
                json.dumps(result["GCWM"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
            )
        result["total_wall_s"] = time.perf_counter() - started
        with _archive_part(result, "result.json"):
            _atomic_result(path, result)
        if "result.json" in result.get("archive_errors", {}):
            # A failed replacement leaves a valid first record in place. If neither
            # write succeeded, surface a persistent storage failure to the caller.
            try:
                _atomic_result(path, _terminal_record(result, "partial"))
            except OSError:
                if not verdict_saved and "terminal_record" in result["archive_errors"]:
                    raise
    return result


__all__ = ["build_prompt", "build_prompt_parts", "play_episode"]
