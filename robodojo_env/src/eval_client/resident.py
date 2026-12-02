"""GPU worker inbox and per-episode lifecycle, shared by the node and Isaac."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import traceback
from uuid import uuid4


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


class WorkerInbox:
    def __init__(self, root, profiles):
        self.root = Path(root)
        self.runtime = self.root.parents[2]
        self.profiles = profiles
        self.pending_dir = self.root / "pending"
        self.pending_dir.mkdir(parents=True, exist_ok=True)
        self.next_poll = 0.0
        self.pending = []

    def config(self, item):
        common = self.profiles.get("common", {})
        return {**common, **self.profiles.get("tasks", {}).get(item["task_name"], {})}

    def profile(self, item):
        cfg = self.config(item)
        return tuple(cfg.get(key) for key in ("robot_config", "camera_config", "scene_config"))

    def compatible(self, first):
        """Serve FIFO until the next hardware or capacity change."""
        for item in self.pending:
            if self.profile(item) != self.profile(first) or item["capacity"] != first["capacity"]:
                break
            yield item

    def refresh(self):
        if time.monotonic() < self.next_poll:
            return
        self.next_poll = time.monotonic() + 0.25
        pending = []
        for path in self.pending_dir.glob("*.json"):
            item = read_json(path)
            if item is None:
                continue
            if self.cancelled(item):
                self.fail(item, "cancelled before scene preparation")
                path.unlink(missing_ok=True)
            else:
                pending.append(item)
        self.pending = sorted(pending, key=lambda item: (item["queued_at"], item["simulation_run_id"]))

    def take(self, item):
        (self.pending_dir / f"{item['simulation_run_id']}.json").unlink()
        self.pending.remove(item)
        return item

    def cancelled(self, item):
        return (self.runtime / "cancel" / f"{item['simulation_run_id']}.json").is_file()

    def marker(self, item, event, **fields):
        run = item["simulation_run_id"]
        suffix = ".scene_ready.json" if event == "scene_ready" else ".json"
        path = self.runtime / (run + suffix)
        value = {"event_type": event, "occurred_at": now(), "simulation_run_id": run, **fields}
        previous = read_json(path)
        if previous and previous["event_type"] in ("episode_finished", "execution_failed"):
            return
        if previous and previous["event_type"] == "episode_started":
            value["episode_started_at"] = previous["occurred_at"]
        write_json(path, value)
        if event == "scene_ready" and not (self.root / "ready.json").exists():
            write_json(self.root / "ready.json", {"at": value["occurred_at"]})

    def released(self, item):
        write_json(self.root / "released" / (item["simulation_run_id"] + ".json"), {"at": now()})

    def fail(self, item, reason):
        self.marker(item, "execution_failed", reason=reason)
        self.released(item)

    def report_dir(self, item):
        run = item["simulation_run_id"]
        return (self.runtime.parent / "RoboDojo" / item["task_name"] / item["policy_name"]
                / item["env_cfg"] / f"{item['seed']}_run_id={run}" / run)

    def complete(self, env, slot):
        item = env.station_items[slot]
        reason = env.runtime_incomplete_episodes.get(slot)
        if slot in env.unstable_envs:
            reason = reason or "unstable simulation layout"
        if reason or self.cancelled(item):
            env.success[slot] = False
            self.marker(item, "execution_failed", reason=reason or "execution cancelled")
            env._abort_video_writers([slot])
            return
        succeeded = bool(env.success[slot])
        task = env.station_tasks[slot]
        score = 1.0 if succeeded else (float(task.reward_manager.get_score()[0]) / 100.0
                                      if hasattr(task, "get_score") else 0.0)
        detail = {"layout_id": item["layout_id"], "success": succeeded, "score": score}
        directory = self.report_dir(item)
        write_json(directory / "_result.json", {"eval_time": 1, "success_rate": float(succeeded),
                                               "score": score * 100, "details": {"0": detail}})
        self.marker(item, "episode_finished", success=succeeded, score=score)
        writers = env.video_writers.pop(slot, {})
        def finish_video():
            env.save_video_writers(slot, writers, str(directory / "episode_0000000.mp4"),
                                   "success" if succeeded else "fail")
        return finish_video


def serve(inbox, build_env):
    """One SimulationApp per GPU. Rebuild the stage only at a hardware boundary."""
    while True:
        inbox.refresh()
        if not inbox.pending:
            time.sleep(0.2)
            continue
        first = inbox.pending[0]
        active = [None] * first["capacity"]
        for item in list(inbox.compatible(first)):
            slot = item["slot_index"]
            if active[slot] is None:
                active[slot] = inbox.take(item)
        env = None
        started = time.monotonic()
        try:
            env = build_env(inbox, active)
            env.reset(seed=[item["layout_id"] if item else None for item in env.station_items])
            for slot, item in enumerate(env.station_items):
                if item and not env.end_flag[slot]:
                    env.register_task_checks(slot)
            print(json.dumps({"event": "resident_world_ready", "seconds": round(time.monotonic() - started, 3),
                              "runs": [item["simulation_run_id"] for item in active if item]}), flush=True)
            from .wave_eval import eval_wave
            eval_wave(env, env.model_client, inbox=inbox)
        except Exception as error:
            # A broken USD/tensor context cannot be reused. The host observes
            # the process exit for any other pending tickets in this generation.
            traceback.print_exc()
            reason = f"{type(error).__name__}: {error}"
            write_json(inbox.root / "failure.json", {"at": now(), "reason": reason})
            for item in (env.station_items if env is not None else active):
                if item:
                    inbox.fail(item, reason)
            raise
        # Kit and its tensors are safe to tear down only after a normal drain.
        try:
            env.model_client.close()
        finally:
            env.close()
