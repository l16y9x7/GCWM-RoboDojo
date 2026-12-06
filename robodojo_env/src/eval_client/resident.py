"""GPU worker inbox and per-episode lifecycle, shared by the node and Isaac."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import traceback
from uuid import uuid4

from .scene_reuse import layout_key, resident_layout_key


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
        self.scene_state = {}
        self.drain_run = None

    def config(self, item):
        common = self.profiles.get("common", {})
        return {**common, **self.profiles.get("tasks", {}).get(item["task_name"], {})}

    def profile(self, item):
        cfg = self.config(item)
        return tuple(cfg.get(key) for key in ("robot_config", "camera_config", "scene_config", "render_interval"))

    def station_profile(self, item):
        # These two PhysX settings are authored per scene/articulation at world creation.
        cfg = self.config(item)
        return self.profile(item), cfg.get("data_source") == "teleop", cfg.get("robot_self_collision", True)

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

    def publish_scenes(self, phase, **fields):
        state = {**self.scene_state, **fields, "phase": phase}
        if state != self.scene_state:
            self.scene_state = state
            write_json(self.root / "scenes.json", state)

    def world_ready(self, env):
        permissions = {}
        slots = []
        for slot, item in enumerate(env.station_items):
            key = resident_layout_key(env.scene_manager, slot) if item and not env.end_flag[slot] else None
            if not key:
                slots.append(None)
                continue
            profile = self.station_profile(item)
            if profile not in permissions:
                default = self.station_profile({"task_name": ""}) == profile
                exceptions = sorted(name for name in self.profiles.get("tasks", {})
                                    if (self.station_profile({"task_name": name}) == profile) != default)
                permissions[profile] = {"default_matches": default, "exceptions": exceptions}
            slots.append({"key": key, "layout": f"{item['task_name']}:{item['seed']}:{item['layout_id']}",
                          **permissions[profile]})
        self.drain_run = None
        self.publish_scenes("ready", slots=slots)

    def replacements(self, first, available, load):
        """Keep incompatible tickets queued until eval_wave has drained the entire world."""
        if self.drain_run and any(i["simulation_run_id"] == self.drain_run for i in self.pending):
            return []
        self.drain_run = None
        replacements = []
        available = set(available)
        slots = self.scene_state["slots"]
        for item in list(self.pending):
            slot = item["slot_index"]
            compatible = (item["capacity"] == first["capacity"] and self.profile(item) == self.profile(first)
                          and 0 <= slot < len(slots) and slots[slot] is not None)
            if compatible:
                current = slots[slot]
                compatible = current["default_matches"] != (item["task_name"] in current["exceptions"])
            if compatible:
                if slot not in available:
                    continue
                try:
                    layout = load(item=item)
                    compatible = layout_key(layout) == slots[slot]["key"]
                except (OSError, ValueError) as error:
                    self.fail(self.take(item), str(error))
                    continue
            if not compatible:
                self.drain_run = item["simulation_run_id"]
                self.publish_scenes("draining")
                return replacements
            replacements.append((item, layout))
            available.discard(slot)
        self.publish_scenes("ready")
        return replacements

    def initial_group(self):
        first = self.pending[0]
        target = min(first.get("target_wave_size", 1), first["capacity"])
        remaining = first.get("collect_timeout_s", 0)
        if target > 1 and remaining:
            queued = datetime.fromisoformat(first["queued_at"].replace("Z", "+00:00"))
            remaining -= max(0, (datetime.now(timezone.utc) - queued).total_seconds())
        deadline = time.monotonic() + max(0, remaining)
        while True:
            group = list(self.compatible(first))
            if (len({i["slot_index"] for i in group}) >= target or len(group) < len(self.pending)
                    or time.monotonic() >= deadline or first not in self.pending):
                return group if first in self.pending else []
            time.sleep(0.1)
            self.refresh()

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
            if "step_limit" in previous:
                value["step_limit"] = previous["step_limit"]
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
        task = env.station_tasks[slot]
        reason = env.runtime_incomplete_episodes.get(slot)
        if slot in env.unstable_envs:
            reason = reason or "unstable simulation layout"
            slots = list(self.scene_state.get("slots", ()))
            if slot < len(slots) and slots[slot]:
                slots[slot] = None
                self.publish_scenes(self.scene_state["phase"], slots=slots)
        if reason or self.cancelled(item):
            env.success[slot] = False
            if task is not None:
                task.reward_manager.log_final_score(0, None, None, reason=reason or "execution cancelled")
            self.marker(item, "execution_failed", reason=reason or "execution cancelled")
            env._abort_video_writers([slot])
            return
        succeeded = bool(env.success[slot])
        score = 1.0 if succeeded else (float(task.reward_manager.get_score()[0]) / 100.0
                                      if hasattr(task, "get_score") else 0.0)
        if task is not None:
            task.reward_manager.log_final_score(0, succeeded, score * 100)
        detail = {"layout_id": item["layout_id"], "success": succeeded, "score": score,
                  "sim_step": int(env.take_action_cnt[slot]), "step_limit": int(env.step_limit_for(slot))}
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
    """One SimulationApp per GPU. Only rebuild stages between drained groups."""
    while True:
        inbox.refresh()
        if not inbox.pending:
            time.sleep(0.2)
            continue
        inbox.publish_scenes("building", slots=[])
        group = inbox.initial_group()
        if not group:
            continue
        first = group[0]
        active = [None] * first["capacity"]
        for item in group:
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
            inbox.world_ready(env)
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
        inbox.publish_scenes("building", slots=[])
        try:
            env.model_client.close()
        finally:
            env.close()
