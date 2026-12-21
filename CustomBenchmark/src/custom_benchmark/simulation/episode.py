"""Single-trial evaluation runner; policy transport is provided by the caller."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import time
import traceback
from typing import Any, Callable

from .bootstrap import asset_preflight
from .control import validate_action
from .protocols import PolicyAdapter, PolicyResponse
from .recording import EpisodeRecorder, jsonable, save_json


@dataclass
class EpisodeConfig:
    assets_root: str | Path
    layout_path: str | Path
    output_dir: str | Path
    task_id: str = "arrange_tableware_relations"
    seed: int = 0
    device: str = "cpu"
    step_limit: int = 800
    wall_timeout_s: float = 3600.0
    cancel_path: str | Path | None = None
    settle_seconds: float = 2.0
    record_video: bool = True
    identity: dict[str, Any] = field(default_factory=dict)
    benchmark_id: str = "custom10"
    benchmark_version: str = "0.1.0"


IDENTITY_KEYS = {"execution_id", "simulation_run_id", "policy_session_id", "workstation_id",
                 "evaluation_id", "trial_id", "action_case_id", "batch_id", "repeat_index"}


def run_episode(config: EpisodeConfig, policy: PolicyAdapter, *, app=None, shared=None,
                on_event: Callable[[str, dict], None] | None = None,
                is_cancelled: Callable[[], bool] | None = None) -> dict:
    """Run one isolated Isaac episode on the calling thread.

    Policy methods must have bounded network timeouts. External service owns the
    process watchdog for a stuck driver or network call. Wait responses never
    step physics, render, or resubmit observations. Every executed action gets
    fresh three-camera feedback; chunks are prevalidated before any execution.
    """
    output = Path(config.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    execution_started = None
    probe_kind = getattr(policy, "probe_kind", None)
    if probe_kind not in {"no_action_probe", "deterministic_hold_probe"}:
        probe_kind = None
    identity = {key: value for key, value in config.identity.items() if key in IDENTITY_KEYS}
    result = {**identity, "identity": identity, "benchmark_id": config.benchmark_id,
              "benchmark_version": config.benchmark_version, "task_name": config.task_id,
              "seed": config.seed, "success": False, "status": "exception", "reason": "not_started",
              "executed_action_steps": 0, "step_limit": config.step_limit,
              "synthetic_fixture": False, "policy_executed": False, "policy_adapter_executed": False,
              "external_policy_executed": False, "probe": probe_kind is not None,
              "policy_backend": probe_kind or "external_policy", "score": 0.0}
    if probe_kind is not None:
        result["llm_requests"] = 0
    geometry = {}
    if config.task_id == "assemble_two_level_shelf":
        geometry = dict(assembly_geometry_revision=None, socket_clearance_mm=None, task_source_sha256=None)
    native, recorder = None, None
    owns_app = app is None and shared is None
    queue_seconds = 0.0

    def event(name, **fields):
        payload = {**identity, "benchmark_id": config.benchmark_id,
                   "benchmark_version": config.benchmark_version, "task_name": config.task_id,
                   "event": name, "timestamp": datetime.now(timezone.utc).isoformat(), **fields}
        with (output / "lifecycle.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(jsonable(payload), ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
        if on_event:
            on_event(name, payload)
        return payload

    def stop_reason():
        if ((config.cancel_path is not None and Path(config.cancel_path).exists())
                or (is_cancelled is not None and is_cancelled())):
            return "cancelled"
        if time.monotonic() - started - queue_seconds >= config.wall_timeout_s:
            return "wall_timeout"
        if native and native.actions_executed >= config.step_limit:
            return "step_limit"
        return None

    def observe():
        started_observation = time.perf_counter()
        observation = native.observation()
        if (observation.get("additional_info") or {}).get("custom_benchmark", {}).get("phase") == "preview":
            # Deliver the actual opening image before starting the timer. Camera frames are
            # archived once; the video holds this stationary image for its real duration.
            seconds = 3.0
            policy.update_obs(observation)
            deadline = time.monotonic() + seconds
            recorder.capture(observation, native.actions_executed, preview_seconds=seconds)
            native.finish_preview(seconds)
            time.sleep(max(0.0, deadline - time.monotonic()))
            event("preview_finished", step=native.actions_executed, duration_seconds=seconds)
            started_observation = time.perf_counter()
            observation = native.observation()
        rendered = time.perf_counter()
        recorder.capture(observation, native.actions_executed)
        recorded = time.perf_counter()
        policy.update_obs(observation)
        return {"observation": rendered - started_observation,
                "capture": recorded - rendered,
                "update_obs": time.perf_counter() - recorded}

    try:
        if (config.benchmark_id, config.benchmark_version) != ("custom10", "0.1.0"):
            raise ValueError("This worker only implements custom10 version 0.1.0")
        from custom_benchmark.tasks.catalog import TASK_IDS
        if config.task_id not in ("arrange_tableware_relations", *TASK_IDS):
            raise ValueError("This custom task is not implemented")
        if not isinstance(config.step_limit, int) or not 1 <= config.step_limit <= 5000:
            raise ValueError("step_limit must be between 1 and 5000")
        if not math.isfinite(config.wall_timeout_s) or config.wall_timeout_s <= 0:
            raise ValueError("wall_timeout_s must be finite and positive")
        if not math.isfinite(config.settle_seconds) or config.settle_seconds < 0:
            raise ValueError("settle_seconds must be finite and nonnegative")
        if config.device != "cpu":
            raise ValueError("custom10 0.1.0 uses the validated CPU PhysX profile (GPU rendering)")
        layout = Path(config.layout_path).resolve(strict=True)
        proof = asset_preflight(config.assets_root) if shared is None else shared.proof(config.assets_root)
        layout_root = Path(proof["assets_root"]) / "Eval_Layout/CustomBenchmark/arx_x5"
        if not layout.is_relative_to(layout_root):
            raise ValueError("Layout must belong to the independent asset release")
        proof.update(layout=str(layout), layout_sha256=hashlib.sha256(layout.read_bytes()).hexdigest())
        save_json(output / "runtime_manifest.json", {**proof, **geometry})
        event("preparing")
        reason = stop_reason()
        if reason:
            result.update(status=reason, reason=reason)
            return result
        if shared is None:
            if app is None:
                from .config import launch_app
                app = launch_app(config.device)
            from .native import NativeEpisode
            native = NativeEpisode(config, app)
        else:
            native, queue_seconds = shared.acquire(config, event)
            result["scene_queue_seconds"] = queue_seconds
            if native is None:
                result.update(status="cancelled", reason="cancelled")
                return result
        if geometry:
            try:
                observed = native.shelf_record()
                geometry.update({key: observed.get(key) for key in geometry})
            except (AttributeError, ImportError) as exc:
                # An older station may not have the optional geometry reader yet.
                logging.getLogger(__name__).warning("Missing shelf record reader: %s", exc)
            save_json(output / "runtime_manifest.json", {**proof, **geometry})
        recorder = EpisodeRecorder(output, video=config.record_video)
        event("scene_ready", physics_time_seconds=native.physics_time())
        if native.diagnostics()["success"]:
            raise RuntimeError("Initial saved layout is already successful")
        reason = stop_reason()
        if reason:
            result.update(status=reason, reason=reason)
            return result
        policy.prepare_case({**identity, "benchmark_id": config.benchmark_id,
                             "benchmark_version": config.benchmark_version, "task_id": config.task_id,
                             "seed": config.seed, "action_type": "joint", "env_cfg_type": "arx_x5"})
        policy.reset()
        observe()
        result["policy_adapter_executed"] = True
        result["policy_executed"] = probe_kind is None
        result["external_policy_executed"] = probe_kind is None
        execution_started = time.monotonic()
        result["started_at"] = event("execution_started", step=0)["timestamp"]
        while True:
            reason = stop_reason()
            if reason:
                result.update(status=reason, reason=reason)
                break
            response = policy.get_action()
            if not isinstance(response, PolicyResponse):
                raise TypeError("Policy adapter must return PolicyResponse; raw wait metadata is not a joint action")
            if response.kind == "wait":
                time.sleep(0.05)
                continue
            if response.kind == "done":
                result.update(status="failed", reason="policy_done_before_environment_success")
                break
            actions = [validate_action(action) for action in response.actions]
            for action in actions:
                reason = stop_reason()
                if reason:
                    result.update(status=reason, reason=reason)
                    break
                step = native.actions_executed + 1
                started_step = time.perf_counter()
                clock_before = native.physics_time()
                before_record = time.perf_counter()
                recorder.begin_action(action, step, clock_before)
                before_apply = time.perf_counter()
                diagnostic = native.apply_action(action)
                applied = time.perf_counter()
                clock_after = native.physics_time()
                before_finish = time.perf_counter()
                recorder.finish_action(diagnostic, clock_after)
                timing = {"physics_clock": before_record - started_step + before_finish - applied,
                          "begin_action": before_apply - before_record,
                          "apply_action": applied - before_apply,
                          "finish_action": time.perf_counter() - before_finish}
                result.update(executed_action_steps=native.actions_executed, score=diagnostic["score"])
                # Final feedback is delivered too, so an asynchronous tool call can finish.
                timing.update(observe())
                # Native observation rendering checks that physics has not advanced.
                # Reusing the post-action clock avoids a redundant Kit thread round trip.
                event("execution_progress", step=native.actions_executed,
                      physics_time_seconds=clock_after,
                      timing_ms={k: round(1000 * v, 3) for k, v in timing.items()})
                if diagnostic["success"]:
                    result.update(success=True, status="succeeded", reason="environment_success")
                    break
            if result["success"] or reason:
                break
    except Exception as exc:
        result.update(status="exception", reason=f"{type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc())
    finally:
        if native is not None:
            result["executed_action_steps"] = native.actions_executed
            try:
                result["final_diagnostics"] = jsonable(native.diagnostics())
                result["physics_time_seconds"] = native.physics_time()
                result["score"] = result["final_diagnostics"]["score"]
            except Exception as exc:
                result["diagnostic_error"] = str(exc)
        if recorder is not None:
            try:
                result["artifacts"] = recorder.close()
            except Exception as exc:
                result["recording_error"] = str(exc)
        result["wall_seconds"] = time.monotonic() - started
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        result["duration_seconds"] = time.monotonic() - execution_started if execution_started is not None else None
        result.update(geometry)
        save_json(output / "result.json", result)
        # Isaac shutdown may call SystemExit/os._exit. Final evidence must exist
        # before invoking any backend cleanup, rather than after run_episode returns.
        event("execution_finished", status=result["status"], success=result["success"],
              step=result["executed_action_steps"], result_file="result.json")
        try:
            # Keep private geometry off the policy transport, even after the last action.
            policy.on_trial_end({k: v for k, v in result.items() if k not in geometry} if geometry else result)
        except Exception as exc:
            result["policy_end_error"] = str(exc)
        try:
            policy.close()
        except Exception as exc:
            result["policy_close_error"] = str(exc)
        save_json(output / "result.json", result)
        if native is not None:
            try:
                native.close()
            except Exception as exc:
                result["cleanup_error"] = str(exc)
        save_json(output / "result.json", result)
        if owns_app and app is not None:
            try:
                app.close()
            except Exception as exc:
                result["app_cleanup_error"] = str(exc)
        save_json(output / "result.json", result)
    return result
