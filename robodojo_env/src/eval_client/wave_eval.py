"""Drive same-task vector environments as independent policy episodes."""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import sys
import time
from datetime import UTC, datetime
from typing import Any

from src.eval_client.policy_access_client import CONTROL_KEY


def _timing_event(event: str, **fields: Any) -> None:
    payload = {"event": event, "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"), **fields}
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), file=sys.stderr, flush=True)


def _waiting(actions: Any) -> bool:
    return (
        isinstance(actions, (list, tuple))
        and len(actions) == 1
        and isinstance(actions[0], dict)
        and isinstance(actions[0].get(CONTROL_KEY), str)
        and actions[0] == {CONTROL_KEY: "wait"}
    )


def _policy_done(actions: Any) -> bool:
    return (
        isinstance(actions, (list, tuple))
        and len(actions) == 1
        and isinstance(actions[0], dict)
        and isinstance(actions[0].get(CONTROL_KEY), str)
        and actions[0] == {CONTROL_KEY: "policy_done"}
    )


def _status(task_env: Any, env_idx: int) -> dict[str, Any]:
    name = task_env.station_name(env_idx) if getattr(task_env, "inbox", None) else task_env.task_name
    info = {"step": int(task_env.take_action_cnt[env_idx]), "task_name": name}
    seeds = getattr(task_env, "env_seeds", None)
    if seeds is not None and seeds[env_idx] is not None:
        info["layout"] = int(seeds[env_idx])
    try:
        from env.camera_manager.capture import render_sync  # noqa: F401
        info["pictures_behind"] = 0
    except Exception:
        info["pictures_behind"] = 1
    return info


def eval_wave(task_env: Any, model_client: Any, *, inbox=None) -> None:
    """Run independent conversations while stepping ready env slots together.

    Isaac owns all environment and robot access on this thread. Network action
    polls run concurrently so a thinking policy in one slot does not delay the
    other slots in the same wave.
    """
    queues = [deque() for _ in range(task_env.num_envs)]
    awaiting = [False] * task_env.num_envs
    submitting: set[int] = set()
    ended = set(i for i in range(task_env.num_envs) if task_env.end_flag[i])
    manifest_path = os.environ.get("ROBODOJO_WAVE_MANIFEST_PATH")
    trace_identities = [{} for _ in range(task_env.num_envs)]
    cancel_paths: list[str | None] = [None] * task_env.num_envs
    if manifest_path:
        with open(manifest_path, encoding="utf-8") as stream:
            manifest = json.load(stream)
        cancel_paths = [item.get("cancel_path") for item in manifest.get("items", [])]
        if len(cancel_paths) != task_env.num_envs:
            raise RuntimeError("wave manifest items must match configured num_envs")
        trace_identities = [
            {key: item.get(key) for key in (
                "execution_id", "simulation_run_id", "policy_session_id", "workstation_id",
            )}
            for item in manifest.get("items", [])
        ]
    if inbox is not None:
        for slot, item in enumerate(task_env.station_items):
            if item:
                trace_identities[slot] = {key: item[key] for key in ("execution_id", "simulation_run_id", "workstation_id", "policy_session_id")}
                cancel_paths[slot] = str(inbox.runtime / "cancel" / (item["simulation_run_id"] + ".json"))
    trial_ended = {slot for slot in ended if inbox is not None and task_env.station_items[slot] is None}
    control_pending: set[int] = set()
    control_cursor = 0

    def fail_env(env_idx: int, error: Exception, *, reason: str = "policy_exchange_failed", operation: str = "") -> None:
        detail = f"{type(error).__name__}: {error}"
        message = f"{reason}: {operation}: {detail}" if operation else f"{reason}: {detail}"
        print(f"[wave_eval] env{env_idx} {message}", flush=True)
        task_env.success[env_idx] = False
        task_env.end_flag[env_idx] = True
        queues[env_idx].clear()
        awaiting[env_idx] = False
        mark_incomplete = getattr(task_env, "mark_runtime_episode_incomplete", None)
        if callable(mark_incomplete):
            mark_incomplete(env_idx, message)
        if hasattr(task_env, "clear_pending_control"):
            task_env.clear_pending_control(env_idx)
        control_pending.discard(env_idx)
        try:
            task_env.get_obs_batch(env_idx_list=[env_idx], last_frame=True)
        except Exception as frame_error:
            print(
                f"[wave_eval] env{env_idx} final frame capture failed: "
                f"{type(frame_error).__name__}: {frame_error}", flush=True,
            )
        ended.add(env_idx)

    def finish_policy_session(env_idx: int) -> None:
        if env_idx in trial_ended:
            return
        verdict = _status(task_env, env_idx)
        verdict["success"] = bool(task_env.success[env_idx])
        if inbox is not None:
            item = task_env.station_items[env_idx]
            finish_video = inbox.complete(task_env, env_idx)
            verdict["success"] = bool(task_env.success[env_idx])
            client = model_client.detach(env_idx)

            def finish():
                try:
                    if finish_video:
                        finish_video()
                except Exception as error:
                    print(f"[resident] video finalization failed for {item['simulation_run_id']}: {error}", flush=True)
                try:
                    if client is not None:
                        client.call("trial_end", obs=verdict)
                except Exception as error:
                    print(f"[resident] policy end failed for {item['simulation_run_id']}: {error}", flush=True)
                finally:
                    if client is not None:
                        client.close()
                    inbox.released(item)
            pool.submit(finish)
            task_env.station_items[env_idx] = None
            trial_ended.add(env_idx)
            return
        try:
            model_client.call("trial_end", obs=verdict, env_idx=env_idx)
        except Exception as error:
            print(
                f"[wave_eval] env{env_idx} policy session end failed: "
                f"{type(error).__name__}: {error}", flush=True,
            )
        trial_ended.add(env_idx)

    def cancel_env(env_idx: int) -> None:
        task_env.success[env_idx] = False
        task_env.end_flag[env_idx] = True
        if hasattr(task_env, "clear_pending_control"):
            task_env.clear_pending_control(env_idx)
        control_pending.discard(env_idx)
        try:
            task_env.get_obs_batch(env_idx_list=[env_idx], last_frame=True)
        except Exception as error:
            print(
                f"[wave_eval] env{env_idx} final frame capture failed: "
                f"{type(error).__name__}: {error}", flush=True,
            )
        ended.add(env_idx)

    first = next(item for item in task_env.station_items if item) if inbox is not None else None
    try:
        model_client.call("reset")
        with ThreadPoolExecutor(max_workers=max(2, task_env.num_envs * (3 if inbox is not None else 2))) as pool:
            in_flight = {}
            submit_in_flight = {}
            poll_started = {}
            while True:
                pending = set(in_flight.values()) | {i for i, _ in submit_in_flight.values()}
                for slot in sorted(ended - pending - trial_ended):
                    finish_policy_session(slot)
                if inbox is not None:
                    inbox.refresh()
                    for candidate, layout in inbox.replacements(first, ended - pending, task_env.station_layout):
                        slot = candidate["slot_index"]
                        item = inbox.take(candidate)
                        try:
                            model_client.bind(slot, item)
                            model_client.clients[slot].call("reset")
                        except Exception as error:
                            inbox.fail(item, f"{type(error).__name__}: {error}")
                            model_client.unbind(slot)
                            continue
                        started = time.perf_counter()
                        task_env.reuse_station(slot, item, layout)
                        _timing_event("resident_station_prepared", simulation_run_id=item["simulation_run_id"],
                                      task_name=item["task_name"], slot=slot, ready=not task_env.end_flag[slot],
                                      duration_ms=round((time.perf_counter() - started) * 1000, 3))
                        queues[slot].clear()
                        control_pending.discard(slot)
                        awaiting[slot] = False
                        cancel_paths[slot] = str(inbox.runtime / "cancel" / (item["simulation_run_id"] + ".json"))
                        trace_identities[slot] = {key: item[key] for key in ("execution_id", "simulation_run_id", "workstation_id", "policy_session_id")}
                        trial_ended.discard(slot)
                        if not task_env.end_flag[slot]:
                            ended.discard(slot)
                        else:
                            finish_policy_session(slot)
                if len(ended) == task_env.num_envs and not pending:
                    if inbox is None or inbox.pending:
                        break
                    time.sleep(0.2)
                    continue
                for env_idx in range(task_env.num_envs):
                    cancel_path = cancel_paths[env_idx]
                    if env_idx in ended or not cancel_path or not Path(cancel_path).exists():
                        continue
                    cancel_env(env_idx)
                    control_pending.discard(env_idx)
                active = [i for i in range(task_env.num_envs) if i not in ended]
                observation_slots = [i for i in active if not queues[i] and not awaiting[i]
                                     and i not in submitting and i not in control_pending]
                if observation_slots:
                    capture_started = time.perf_counter()
                    observations = task_env.get_obs_batch(env_idx_list=observation_slots)
                    _timing_event(
                        "sim_observation_capture_timing",
                        slots=[trace_identities[i] for i in observation_slots],
                        env_indices=observation_slots,
                        duration_ms=round((time.perf_counter() - capture_started) * 1000, 3),
                        observation_count=len(observations),
                    )
                else:
                    observations = []
                for obs in observations:
                    env_idx = obs["env_idx"]
                    additional = dict(obs.get("additional_info") or {})
                    additional["robodojo"] = _status(task_env, env_idx)
                    obs["additional_info"] = additional
                    submitting.add(env_idx)
                    submit_in_flight[pool.submit(model_client.call, "update_obs", obs=obs, env_idx=env_idx)] = (
                        env_idx, time.perf_counter(),
                    )

                polling = [i for i in active if awaiting[i] and not queues[i]
                           and i not in in_flight.values()]
                for env_idx in polling:
                    future = pool.submit(model_client.call, "get_action", env_idx=env_idx)
                    in_flight[future] = env_idx
                    poll_started[future] = time.perf_counter()
                waiting = set(in_flight) | set(submit_in_flight)
                if waiting:
                    completed, _ = wait(
                        waiting, timeout=0.001 if control_pending else 0.2,
                        return_when=FIRST_COMPLETED,
                    )
                else:
                    completed = set()
                for future in completed:
                    if future in submit_in_flight:
                        env_idx, request_started = submit_in_flight.pop(future)
                        submitting.discard(env_idx)
                        try:
                            future.result()
                            if hasattr(task_env, "_notify_runtime_progress"):
                                task_env._notify_runtime_progress(env_idx)
                            if (task_env.take_action_cnt[env_idx] == 0
                                    and hasattr(task_env, "_notify_runtime_episode_started")):
                                task_env._notify_runtime_episode_started(env_idx)
                        except Exception as error:
                            _timing_event(
                                "sim_observation_submit_timing", **trace_identities[env_idx],
                                env_idx=env_idx,
                                duration_ms=round((time.perf_counter() - request_started) * 1000, 3),
                                outcome=type(error).__name__,
                            )
                            if env_idx not in ended:
                                fail_env(env_idx, error, operation="submit_observation")
                        else:
                            _timing_event(
                                "sim_observation_submit_timing", **trace_identities[env_idx],
                                env_idx=env_idx,
                                duration_ms=round((time.perf_counter() - request_started) * 1000, 3),
                                outcome="accepted",
                            )
                            if env_idx not in ended:
                                awaiting[env_idx] = True
                        continue
                    env_idx = in_flight.pop(future)
                    try:
                        actions = future.result()
                    except Exception as error:
                        _timing_event(
                            "sim_policy_poll_timing", **trace_identities[env_idx],
                            env_idx=env_idx,
                            duration_ms=round((time.perf_counter() - poll_started.pop(future)) * 1000, 3),
                            outcome=type(error).__name__,
                        )
                        awaiting[env_idx] = False
                        fail_env(env_idx, error, operation="poll_action")
                        continue
                    _timing_event(
                        "sim_policy_poll_timing", **trace_identities[env_idx],
                        env_idx=env_idx,
                        duration_ms=round((time.perf_counter() - poll_started.pop(future)) * 1000, 3),
                        outcome=("wait" if _waiting(actions) else "policy_done" if _policy_done(actions) else "action"),
                    )
                    cancel_path = cancel_paths[env_idx]
                    if cancel_path and Path(cancel_path).exists():
                        awaiting[env_idx] = False
                        cancel_env(env_idx)
                        continue
                    if env_idx in ended:
                        awaiting[env_idx] = False
                        continue
                    if _waiting(actions):
                        continue
                    if hasattr(task_env, "_notify_runtime_progress"):
                        task_env._notify_runtime_progress(env_idx)
                    awaiting[env_idx] = False
                    if _policy_done(actions):
                        # Only the simulator can decide whether the current
                        # physical state satisfies the task's final checks.
                        try:
                            task_env.finish_env_from_policy(env_idx)
                        except Exception as error:
                            fail_env(env_idx, error, operation="finish_env_from_policy")
                            continue
                        if not task_env.success[env_idx]:
                            print(
                                f"[wave_eval] env{env_idx} policy ended before task success "
                                f"at step {task_env.take_action_cnt[env_idx]}",
                                flush=True,
                            )
                        ended.add(env_idx)
                        continue
                    try:
                        if not isinstance(actions, (list, tuple)) or not actions:
                            raise ValueError("policy must return a non-empty action list")
                        # Admit a chunk atomically: validation must not advance
                        # physics, consume support-arm trajectories or update
                        # counters, even when a later action is malformed.
                        for action_index, action in enumerate(actions):
                            try:
                                task_env.validate_action_dict(action)
                            except (TypeError, ValueError) as error:
                                raise ValueError(f"action[{action_index}]: {error}") from error
                    except (TypeError, ValueError) as error:
                        fail_env(env_idx, error, reason="invalid_policy_action")
                        continue
                    queues[env_idx].extend(actions)

                ready = [i for i in active if i not in ended and i not in control_pending and queues[i]]
                if ready:
                    actions = [queues[env_idx].popleft() for env_idx in ready]
                    queue_started = time.perf_counter()
                    queued = task_env._queue_action_batch(actions, env_idx_list=ready)
                    control_pending.update(queued)
                    _timing_event(
                        "sim_action_queue_timing",
                        slots=[trace_identities[i] for i in queued], env_indices=queued,
                        duration_ms=round((time.perf_counter() - queue_started) * 1000, 3),
                    )

                if control_pending:
                    progressing = sorted(control_pending)
                    offset = control_cursor % len(progressing)
                    progressing = progressing[offset:] + progressing[:offset]
                    control_cursor = (control_cursor + 1) % len(progressing)
                    step_before = {i: int(task_env.take_action_cnt[i]) for i in progressing}
                    step_started = time.perf_counter()
                    completed_controls = task_env.advance_action_batch(progressing)
                    control_pending.difference_update(completed_controls)
                    _timing_event(
                        "sim_control_progress_timing",
                        slots=[trace_identities[i] for i in progressing], env_indices=progressing,
                        completed_env_indices=completed_controls,
                        step_before=step_before,
                        step_after={i: int(task_env.take_action_cnt[i]) for i in progressing},
                        duration_ms=round((time.perf_counter() - step_started) * 1000, 3),
                    )

                for env_idx in list(active):
                    if env_idx not in ended and task_env.end_flag[env_idx]:
                        if hasattr(task_env, "clear_pending_control"):
                            task_env.clear_pending_control(env_idx)
                        control_pending.discard(env_idx)
                        ended.add(env_idx)

    finally:
        model_client.close()
