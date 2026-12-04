"""Drive one SlimRoboHarness episode: seed the code harness, then run the LLM loop.

Reuses RoboDojo's host, robot API, sandbox, and OpenAI runtime. Differentiates by
materializing Plan-Execute-Verify as episode-local executable workspace artifacts
(*code as agent harness*) before the first model turn.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from .runtime._backend import Ledger
from .runtime.arms import ArmToolkit
from .runtime.hosts.common import RESULT_SCHEMA, stop_all
from .runtime.openai_runtime import run_openai_agent
from .runtime.play import build_prompt
from .runtime.robots import get_adapter
from .runtime.sandbox import DESCRIPTION as SANDBOX_DESCRIPTION
from .runtime.skills import SkillLibrary

from .evidence import MilestoneRecorder
from .harness import (
    build_slimroboharness_prompt,
    expose_seeded_packages,
    harness_result_fields,
    release_seeded_packages,
    seed_workspace,
)


def _recordable(options: dict[str, Any]) -> dict[str, Any]:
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
    conclude = getattr(backend, "conclude", None)
    if callable(conclude):
        conclude()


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
    max_controls: int | None = None,
) -> dict[str, Any]:
    """Run one SlimRoboHarness episode and write ``result.json``."""

    adapter = get_adapter(robot)
    host = adapter.host_module()
    boot_options = dict(boot_options or {})
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace = out_dir / "workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir()
    started = time.perf_counter()
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "system": "slimroboharness",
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
        "max_controls": max_controls,
        "budget_mode": "calls" if max_turns else "wall",
        "environment_success": False,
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
        "robodojo": {
            "evaluation_id": str(boot_options.get("robodojo_run_id") or "") or None,
            "trial_id": boot_options.get("trial_id"),
            "action_case_id": boot_options.get("action_case_id"),
        },
        "notes": [],
    }
    toolkit = None
    daemons: list[Any] = []
    live_calls_path = out_dir / "calls.live.jsonl"

    def live_call_hook(phase: str, record: Any, context: dict[str, Any]) -> None:
        payload = record.to_dict()
        payload["phase"] = phase
        payload["cell"] = context.get("cell")
        payload["tool_context"] = context.get("tool")
        with live_calls_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
            handle.flush()

    ledger = Ledger(live_hook=live_call_hook)
    arm_toolkit: ArmToolkit | None = None
    harness_events = None
    try:
        toolkit, daemons = host.boot(cell, out_dir, **boot_options)
        configure_gripper = getattr(toolkit, "configure_gripper_feedback", None)
        if not callable(configure_gripper):
            raise RuntimeError(
                "SlimRoboHarness requires a runtime with configure_gripper_feedback; "
                "restore the matching bundled SlimRoboHarness.runtime with this policy"
            )
        # Official XPolicyLab observations expose gripper control targets.
        # Configure this episode before the task card or robot sees state.
        configure_gripper(feedback_source="command_target")
        result["gripper_feedback_source"] = "command_target"
        configure_motion = getattr(toolkit, "configure_motion_safety", None)
        if not callable(configure_motion):
            raise RuntimeError(
                "SlimRoboHarness requires a runtime with configure_motion_safety; "
                "restore the matching bundled SlimRoboHarness.runtime with this policy"
            )
        result["motion_safety"] = configure_motion(enabled=True)
        result["host"]["boot_options"] = _recordable(boot_options)
        if result["robodojo"].get("evaluation_id"):
            result["robodojo"]["source"] = "xpolicylab.websocket"
        result["host"]["sandbox"] = SANDBOX_DESCRIPTION
        result["startup_s"] = time.perf_counter() - started
        backend = host.make_backend(toolkit)
        card = host.dump_card(toolkit, cell, out_dir)
        result["task_language"] = card.task_language
        robo = adapter.robot_cls(backend, ledger=ledger)
        if max_controls is not None:
            robo._max_controls = int(max_controls)

        seeded = seed_workspace(workspace)
        result.update(harness_result_fields(seeded))
        result["notes"].append(f"seeded code harness: {', '.join(seeded)}")
        expose_seeded_packages(workspace)

        os.chdir(workspace)
        milestone_recorder = MilestoneRecorder(robo, workspace, out_dir)
        enable_perception = getattr(toolkit, "enable_perception_evidence", None)
        if callable(enable_perception):
            enable_perception(context_provider=milestone_recorder.context)
        harness_events = importlib.import_module("harness.events")
        harness_events.bind(milestone_recorder)
        arm_toolkit = ArmToolkit(
            robo,
            workspace=workspace,
            images=images,
            feedback=feedback,
            max_turns=max_turns,
            skill_library=SkillLibrary(adapter.robot_cls),
        )
        arm_toolkit.image_context_provider = milestone_recorder.drain
        result["milestone_evidence"] = {
            "index": str(milestone_recorder.archive / "checks.jsonl"),
            "workspace_index": str(workspace / "harness/checkpoints.jsonl"),
        }
        base_prompt = build_prompt(
            card,
            budget_s=int(budget_s),
            images=images,
            feedback=feedback,
            budget_mode="calls" if max_turns else "wall",
            adapter=adapter,
        )
        prompt = build_slimroboharness_prompt(base_prompt)
        (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        (out_dir / "harness_contract.txt").write_text(
            prompt.split("# How you control the robot", 1)[0],
            encoding="utf-8",
        )
        result["prompt"] = {
            "chars": len(prompt),
            "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "images": list(card.images.values()),
            "harness": True,
        }
        events_path = out_dir / "openai_events.jsonl"
        events_path.write_bytes(b"")
        images_in = list(card.images.values())
        if not base_url:
            base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get("ROBODOJO_BASE_URL")
        if not base_url:
            raise ValueError("the agent needs a base URL (OPENAI_BASE_URL or ROBODOJO_BASE_URL)")
        result["host"]["base_url"] = base_url
        policy_started = time.perf_counter()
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
                should_stop=getattr(backend, "episode_over", None),
                initial_image_cameras=list(card.images),
                **(openai_options or {}),
            )
            status, returncode = generation["status"], generation["returncode"]
            if status == "error":
                status = "completed"
            if (
                status == "completed"
                and generation.get("errors")
                and (generation.get("provider_error") or {}).get("retryable", True)
                and not arm_toolkit.turns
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
        _conclude(backend)
        result["environment_success"] = bool(backend.solved())
        if (
            status == "completed"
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
            result["status"] = "planner_error"
            result["error"] = result["generation"].get("provider_error")
            result["reason"] = (result["error"] or {}).get("message") or "provider error mid-episode"
        result["env_steps_total"] = backend.env_steps()
        if status == "completed" and returncode != 0:
            result["notes"].append(f"the agent loop exited {returncode}")
        if result["generation"].get("errors"):
            result["notes"].append(f"the agent loop reported errors; see {events_path.name}")
        _snapshot_harness(workspace, out_dir, result)
    except BaseException as exc:  # noqa: BLE001 - the result records the failure
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        if result["status"] == "boot_error":
            result["notes"].append("host failed before the agent started")
        else:
            result["status"] = "error"
    finally:
        if harness_events is not None:
            harness_events.bind(None)
        release_seeded_packages(workspace)
        result["calls"] = len(ledger)
        result["stateful_calls"] = ledger.stateful_calls()
        result["env_steps"] = ledger.env_steps()
        if arm_toolkit is not None:
            result["tool_turns"] = len(arm_toolkit.turns)
            (out_dir / "tool_turns.json").write_text(
                json.dumps(arm_toolkit.turns, indent=2, ensure_ascii=False) + "\n"
            )
        ledger.write_jsonl(out_dir / "calls.jsonl")
        stop_all(toolkit, daemons)
        result["total_wall_s"] = time.perf_counter() - started
        (out_dir / "robodojo.json").write_text(
            json.dumps(result["robodojo"], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out_dir / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return result


def _snapshot_harness(workspace: Path, out_dir: Path, result: dict[str, Any]) -> None:
    """Copy final harness artifacts next to result.json for inspection."""

    harness_dir = workspace / "harness"
    if not harness_dir.is_dir():
        return
    archive = out_dir / "harness_final"
    if archive.exists():
        shutil.rmtree(archive)
    shutil.copytree(harness_dir, archive)
    snapshot: dict[str, Any] = {}
    for name in ("plan.json", "memory.json", "meta.json"):
        path = harness_dir / name
        if path.is_file():
            try:
                snapshot[name] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                snapshot[name] = {"raw": path.read_text(encoding="utf-8")}
    verify_path = harness_dir / "verify.jsonl"
    if verify_path.is_file():
        snapshot["verify.jsonl"] = [
            json.loads(line)
            for line in verify_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    result["harness_snapshot"] = snapshot
    (out_dir / "harness_snapshot.json").write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


__all__ = ["play_episode"]
