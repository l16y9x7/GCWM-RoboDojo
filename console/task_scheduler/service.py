"""SQLite-backed batch scheduling and sim_node command coordination."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
import uuid
from pathlib import Path
from typing import Any

from core.models import NodeState, utc_now
from core.scheduling import (
    AllocationMode,
    Batch as BatchModel,
    BatchState,
    ItemState,
    ResourcePoolSnapshot,
    TaskPlanItem,
)
from core.models import WorkstationState
from core.task_catalog import TASK_NAMES, agent_evaluation_plan, configured_step_limit, resident_profile
from core.benchmark_registry import BEYOND, benchmark_identity, benchmark_key, execution_runtime, get_benchmark, supports_execution


class SchedulerError(RuntimeError):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.status = status


MAX_ITEM_RETRIES = 3
RESOURCE_HEALTH_SAMPLES_TO_RECOVER = 3
RECONCILIATION_RETRY_INTERVAL_S = 30
MAX_COMMANDS_PER_POLL = 30
# Reserve one measured Isaac worker startup footprint until memory sampling sees it.
GPU_STARTUP_BUDGET_MIB = 4096
OCCUPIED_STATION_STATES = {"reserved", "preparing", "scene_ready", "running", "cleaning"}


def _wave_task(item: dict[str, Any]) -> tuple:
    return *benchmark_key(item), item["task_name"], "layout_id" in item


def _task_profile(item):
    benchmark = get_benchmark(*benchmark_key(item))
    return resident_profile(item["task_name"]) if benchmark.legacy else benchmark.profile(item["task_name"])


def _custom_ram_blocker(memory, assignments, pool_id):
    """Count host reservations and not-yet-observed console starts exactly once."""
    active = memory.get("active", {})
    if memory.get("available_mib") is None:
        return "host_memory_unavailable"
    pending = [(execution, pool) for execution, pool in assignments if execution not in active]
    if len(active) + len(pending) >= memory["max_active"]:
        return "custom_node_concurrency_limit"
    gpu = pool_id.rsplit("-gpu-", 1)[-1]
    on_gpu = sum(str(row["gpu_index"]) == gpu for row in active.values())
    if on_gpu + sum(pool == pool_id for _, pool in pending) >= memory["max_per_gpu"]:
        return "custom_gpu_concurrency_limit"
    needed = memory["reserve_mib"] + memory["pending_mib"] + (1 + len(pending)) * memory["per_worker_mib"]
    return "host_memory_reserve" if memory["available_mib"] < needed else None


def _task_limit(item):
    benchmark = get_benchmark(*benchmark_key(item))
    return configured_step_limit(item["task_name"]) if benchmark.legacy else benchmark.step_limit(item["task_name"])


def _layout_name(item):
    seed = item.get("seed", 0)
    return f"{item['task_name']}:{seed}:{item.get('layout_id', seed)}"


def _mixed_startup_count(runtime, pool_id, assignments, candidate):
    """Reserve all unobserved workers sharing the physical GPU, across backends."""
    workers = set()

    def reserve(item, execution_id):
        profile = execution_runtime(runtime, item)
        identity = benchmark_key(item)
        if profile.get("resident_stations") is True:
            if pool_id not in profile.get("warm_worker_pools", []):
                workers.add(("resident", *identity))
        elif profile.get("worker_per_execution") is True:
            workers.add(("execution", *identity, execution_id))
        else:
            workers.add(("wave", *identity, item["task_name"], int(item.get("seed", 0))))

    for assignment in assignments:
        identity = json.loads(assignment["data_json"])
        execution_id = identity["execution_id"]
        # A preparing container can already appear in active_execution_ids.
        # Only its own stable event or a stable sample after execution_started
        # confirms that its startup footprint is represented by free memory.
        if identity.get("resources_stable") is not True:
            reserve(json.loads(assignment["item_json"]), execution_id)
    reserve(candidate, None)
    return len(workers)


def _mixed_legacy_idle(runtime, assignments, observed_ids):
    """Other benchmark leases do not keep an unused legacy world alive."""
    if runtime.get("mixed_benchmark_slots") is not True:
        return False
    known = set()
    for assignment in assignments:
        identity = json.loads(assignment["data_json"])
        if benchmark_key(identity) == ("robodojo", "legacy"):
            return False
        known.add(identity["execution_id"])
    # Unknown observed occupancy must be reconciled before any eviction hint.
    return observed_ids <= known


def _reusable_group_size(world, free_slots, first_slot, first_layout, layouts):
    """Count distinct compatible slots left after placing the first layout."""
    if len(layouts) == 1:
        return 1
    remaining = list(layouts)
    remaining.remove(first_layout)
    matches = world.get("layouts", {})
    choices = [set(matches.get(world["slots"].get(slot), ())) for slot in free_slots if slot != first_slot]
    placed = {}

    def place(layout, seen):
        for slot, allowed in enumerate(choices):
            if slot in seen or layout not in allowed:
                continue
            seen.add(slot)
            if slot not in placed or place(placed[slot], seen):
                placed[slot] = layout
                return True
        return False

    for layout in remaining:
        place(layout, set())
        if len(placed) == len(choices):
            break
    return 1 + len(placed)


def _resource_failure(result: dict[str, Any]) -> tuple[str, str] | None:
    error = result.get("error")
    if not isinstance(error, dict):
        return None
    code = str(error.get("code") or "").lower()
    message = str(error.get("message") or "")
    haystack = f"{code} {message}".lower()
    if code == "gpu_memory_exhausted" or any(token in haystack for token in (
        "error_out_of_device_memory", "out of gpu memory", "cuda out of memory",
        "gpu memory exhausted", "failed to allocate gpu memory",
    )):
        return "gpu_memory_exhausted", message or "GPU 显存不足"
    if code == "gpu_unavailable" or any(token in haystack for token in (
        "no cuda gpus are available", "failed to initialize nvml", "nvml_error",
        "gpu has fallen off the bus", "cuda device is unavailable", "no cuda device",
    )):
        return "gpu_unavailable", message or "容器内 GPU/NVML 不可用"
    return None


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class SchedulerService:
    """Own authoritative batch/item/assignment state and node commands."""

    def __init__(self, database_path: str | Path, *, default_safety_reserve_mib: float = 8192,
                 node_timeout_s: float = 15):
        self.database_path = str(database_path)
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self.default_safety_reserve_mib = float(default_safety_reserve_mib)
        self.node_timeout_s = float(node_timeout_s)
        self._lock = threading.RLock()
        self._commands_changed = threading.Condition(self._lock)
        self._scene_drains: dict[str, str] = {}
        self._last_reclaim: dict[str, tuple[str, float]] = {}
        # Artifact cleanup may scan slow storage. Fence only its batch while
        # releasing the scheduler lock so heartbeats and reads keep working.
        self._batch_maintenance: set[str] = set()
        self._db = sqlite3.connect(self.database_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._init_db()
        self._health_stop = threading.Event()
        self._sweep_stale_nodes()
        self._health_thread = threading.Thread(target=self._health_loop, name="scheduler-node-health", daemon=True)
        self._health_thread.start()

    def close(self) -> None:
        self._health_stop.set()
        self._health_thread.join(timeout=2)
        with self._lock:
            self._db.close()

    def _health_loop(self) -> None:
        interval = min(max(self.node_timeout_s / 4, 0.2), 2.0)
        while not self._health_stop.wait(interval):
            self._sweep_stale_nodes()

    def _sweep_stale_nodes(self) -> None:
        """Mark nodes offline and reconcile their provisional executions on reconnect."""
        with self._lock, self._db:
            nodes = self._db.execute("SELECT node_id,observed_at,state FROM nodes WHERE state!='offline'").fetchall()
            for node in nodes:
                if self._fresh(node["observed_at"]):
                    continue
                node_id = node["node_id"]
                self._db.execute("UPDATE nodes SET state='offline' WHERE node_id=?", (node_id,))
                self._db.execute("UPDATE pools SET memory_stable=0 WHERE node_id=?", (node_id,))
                assignments = self._db.execute(
                    "SELECT * FROM assignments WHERE node_id=? AND state IN ('reserved','accepted')", (node_id,),
                ).fetchall()
                for assignment in assignments:
                    self._db.execute(
                        "UPDATE commands SET state='cancelled' WHERE node_id=? AND command_type='start_execution' "
                        "AND state IN ('pending','delivered') AND json_extract(payload_json,'$.payload.execution_id')=?",
                        (node_id, assignment["execution_id"]),
                    )
                    # Keep the execution state provisional until the node reports
                    # whether it is still running, finished, or was cleaned up.
                    self._db.execute("UPDATE assignments SET state='expired' WHERE execution_id=?", (assignment["execution_id"],))
                    self._db.execute("UPDATE workstations SET state='error' WHERE workstation_id=?", (assignment["workstation_id"],))
                self._dispatch_locked()
                self._notify_commands()

    def _init_db(self) -> None:
        self._db.executescript("""
        CREATE TABLE IF NOT EXISTS policies (
          policy_id TEXT PRIMARY KEY, state TEXT NOT NULL, updated_at TEXT NOT NULL,
          max_instances_per_gpu INTEGER NOT NULL DEFAULT 30
        );
        CREATE TABLE IF NOT EXISTS settings (
          setting_key TEXT PRIMARY KEY, setting_value TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS workstation_profiles (
          name TEXT PRIMARY KEY, default_size INTEGER NOT NULL, overrides_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS nodes (
          node_id TEXT PRIMARY KEY, state TEXT NOT NULL, observed_at TEXT NOT NULL,
          metadata_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pools (
          resource_pool_id TEXT PRIMARY KEY, node_id TEXT NOT NULL, gpu_id TEXT NOT NULL,
          observed_at TEXT NOT NULL, memory_total_mib REAL NOT NULL, memory_free_mib REAL NOT NULL,
          memory_stable INTEGER NOT NULL, active_json TEXT NOT NULL,
          stabilizing_execution_id TEXT, gpu_available INTEGER NOT NULL DEFAULT 1,
          degraded_slots INTEGER NOT NULL DEFAULT 0, degraded_reason TEXT,
          healthy_samples INTEGER NOT NULL DEFAULT 0,
          recovery_reserve_mib REAL NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS workstations (
          workstation_id TEXT PRIMARY KEY, node_id TEXT NOT NULL, resource_pool_id TEXT NOT NULL,
          state TEXT NOT NULL, current_execution_id TEXT, process_id TEXT,
          availability_reason TEXT
        );
        CREATE TABLE IF NOT EXISTS batches (
          batch_id TEXT PRIMARY KEY, state TEXT NOT NULL, created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL, config_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS items (
          item_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
          state TEXT NOT NULL, item_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS items_by_batch ON items(batch_id, ordinal);
        CREATE TABLE IF NOT EXISTS assignments (
          assignment_id TEXT PRIMARY KEY, execution_id TEXT NOT NULL UNIQUE,
          batch_id TEXT NOT NULL, item_id TEXT NOT NULL, node_id TEXT NOT NULL,
          workstation_id TEXT NOT NULL, resource_pool_id TEXT NOT NULL,
          state TEXT NOT NULL, data_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS executions (
          execution_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, item_id TEXT NOT NULL,
          attempt_number INTEGER NOT NULL, simulation_run_id TEXT NOT NULL,
          workstation_id TEXT NOT NULL, state TEXT NOT NULL, started_at TEXT,
          finished_at TEXT, duration_seconds REAL, result_json TEXT,
          policy_id TEXT, policy_instance_id TEXT, policy_session_id TEXT,
          node_id TEXT, resource_pool_id TEXT, process_id TEXT, gpu_id TEXT, config_version TEXT
        );
        CREATE TABLE IF NOT EXISTS commands (
          command_id TEXT PRIMARY KEY, node_id TEXT NOT NULL, command_type TEXT NOT NULL,
          state TEXT NOT NULL, created_at TEXT NOT NULL, accepted_at TEXT,
          payload_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS commands_by_node ON commands(node_id, state, created_at);
        CREATE TABLE IF NOT EXISTS events (
          event_id TEXT PRIMARY KEY, node_id TEXT NOT NULL, event_type TEXT NOT NULL,
          received_at TEXT NOT NULL, payload_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS manual_requests (
          request_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, item_id TEXT NOT NULL,
          workstation_id TEXT NOT NULL, state TEXT NOT NULL, requested_at TEXT NOT NULL,
          message TEXT
        );
        """)
        # SQLite cannot alter a CHECK constraint. Keep saved limits when upgrading
        # a running installation, including overrides for temporarily offline GPUs.
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            schema = self._db.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='workstation_pool_limits'"
            ).fetchone()
            migrate_limits = schema is not None and re.search(r"\bBETWEEN\s+1\s+AND\s+30\b", schema[0], re.I)
            if migrate_limits:
                self._db.execute("ALTER TABLE workstation_pool_limits RENAME TO workstation_pool_limits_v1")
            self._db.execute("""CREATE TABLE IF NOT EXISTS workstation_pool_limits (
                resource_pool_id TEXT PRIMARY KEY, size INTEGER NOT NULL CHECK(size BETWEEN 0 AND 30)
            )""")
            if migrate_limits:
                self._db.execute("INSERT INTO workstation_pool_limits SELECT resource_pool_id,size FROM workstation_pool_limits_v1")
                self._db.execute("DROP TABLE workstation_pool_limits_v1")
        execution_columns = {
            row[1] for row in self._db.execute("PRAGMA table_info(executions)").fetchall()
        }
        for column in ("policy_id", "policy_instance_id", "policy_session_id"):
            if column not in execution_columns:
                self._db.execute(f"ALTER TABLE executions ADD COLUMN {column} TEXT")
        for column in ("node_id", "resource_pool_id", "process_id", "gpu_id", "config_version"):
            if column not in execution_columns:
                self._db.execute(f"ALTER TABLE executions ADD COLUMN {column} TEXT")
        for column, default in (("benchmark_id", "robodojo"), ("benchmark_version", "legacy")):
            if column not in execution_columns:
                self._db.execute(f"ALTER TABLE executions ADD COLUMN {column} TEXT NOT NULL DEFAULT '{default}'")
        workstation_columns = {
            row[1] for row in self._db.execute("PRAGMA table_info(workstations)").fetchall()
        }
        if "process_id" not in workstation_columns:
            self._db.execute("ALTER TABLE workstations ADD COLUMN process_id TEXT")
        policy_columns = {row[1] for row in self._db.execute("PRAGMA table_info(policies)").fetchall()}
        if "max_instances_per_gpu" not in policy_columns:
            self._db.execute("ALTER TABLE policies ADD COLUMN max_instances_per_gpu INTEGER NOT NULL DEFAULT 30")
        pool_columns = {row[1] for row in self._db.execute("PRAGMA table_info(pools)").fetchall()}
        for column, declaration in (
            ("gpu_available", "INTEGER NOT NULL DEFAULT 1"),
            ("degraded_slots", "INTEGER NOT NULL DEFAULT 0"),
            ("degraded_reason", "TEXT"),
            ("healthy_samples", "INTEGER NOT NULL DEFAULT 0"),
            ("recovery_reserve_mib", "REAL NOT NULL DEFAULT 0"),
        ):
            if column not in pool_columns:
                self._db.execute(f"ALTER TABLE pools ADD COLUMN {column} {declaration}")
        if "availability_reason" not in workstation_columns:
            self._db.execute("ALTER TABLE workstations ADD COLUMN availability_reason TEXT")
        self._db.commit()

    def _workstation_limits(self) -> tuple[int, dict[str, int]]:
        row = self._db.execute(
            "SELECT setting_value FROM settings WHERE setting_key='workstation_pool_size'",
        ).fetchone()
        default = min(30, max(1, int(row[0]) if row else 1))
        return default, dict(self._db.execute("SELECT resource_pool_id,size FROM workstation_pool_limits"))

    def _set_setting(self, key: str, value: str) -> None:
        self._db.execute(
            "INSERT INTO settings(setting_key,setting_value,updated_at) VALUES(?,?,?) "
            "ON CONFLICT(setting_key) DO UPDATE SET setting_value=excluded.setting_value,updated_at=excluded.updated_at",
            (key, value, utc_now()),
        )

    def save_workstation_profile(self, name: str | None) -> dict[str, Any]:
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 64:
            raise SchedulerError("invalid_profile", "配置名称须为 1–64 个字符")
        name = name.strip()
        with self._lock, self._db:
            default, overrides = self._workstation_limits()
            self._db.execute(
                "INSERT INTO workstation_profiles(name,default_size,overrides_json) VALUES(?,?,?) "
                "ON CONFLICT(name) DO UPDATE SET default_size=excluded.default_size,overrides_json=excluded.overrides_json",
                (name, default, json.dumps(overrides, sort_keys=True)),
            )
            self._set_setting("active_workstation_profile", name)
        return self.workstation_pool()

    def _apply_batch_workstation_profile(self, config: dict[str, Any]) -> None:
        profile = config.get("workstation_profile")
        if profile is None:
            return
        # Called in the same transaction as starting the batch, before dispatch.
        self._set_setting("workstation_pool_size", str(profile["default_size"]))
        self._db.execute("DELETE FROM workstation_pool_limits")
        self._db.executemany(
            "INSERT INTO workstation_pool_limits(resource_pool_id,size) VALUES(?,?)", profile["overrides"].items(),
        )
        saved = self._db.execute(
            "SELECT default_size,overrides_json FROM workstation_profiles WHERE name=?", (profile["name"],),
        ).fetchone()
        if saved and saved["default_size"] == profile["default_size"] and json.loads(saved["overrides_json"]) == profile["overrides"]:
            self._set_setting("active_workstation_profile", profile["name"])
        else:
            # An older draft can still apply its snapshot after this name was reused.
            self._db.execute("DELETE FROM settings WHERE setting_key='active_workstation_profile'")

    def workstation_pool(self, size: int | None = None, resource_pool_id: str | None = None) -> dict[str, Any]:
        """Read capacities, set the default, or set/reset one registered GPU's override."""
        minimum = 0 if resource_pool_id is not None else 1
        if size is not None and (type(size) is not int or not minimum <= size <= 30):
            raise SchedulerError("invalid_workstation_pool", f"workstation pool size must be between {minimum} and 30")
        with self._lock, self._db:
            pools = dict(self._db.execute("SELECT resource_pool_id,node_id FROM pools ORDER BY node_id,resource_pool_id"))
            default, overrides = self._workstation_limits()
            if resource_pool_id is not None:
                if not isinstance(resource_pool_id, str) or resource_pool_id not in pools:
                    raise SchedulerError("resource_pool_not_found", "unknown GPU resource pool", 404)
                if overrides.get(resource_pool_id) != size:
                    self._db.execute("DELETE FROM settings WHERE setting_key='active_workstation_profile'")
                if size is None:
                    overrides.pop(resource_pool_id, None)
                    self._db.execute("DELETE FROM workstation_pool_limits WHERE resource_pool_id=?", (resource_pool_id,))
                else:
                    overrides[resource_pool_id] = size
                    self._db.execute(
                        "INSERT INTO workstation_pool_limits(resource_pool_id,size) VALUES(?,?) "
                        "ON CONFLICT(resource_pool_id) DO UPDATE SET size=excluded.size", (resource_pool_id, size),
                    )
            elif size is not None and size != default:
                default = size
                self._set_setting("workstation_pool_size", str(size))
                self._db.execute("DELETE FROM settings WHERE setting_key='active_workstation_profile'")
            pool_sizes = {pool_id: overrides.get(pool_id, default) for pool_id in pools}
            stations = self._db.execute(
                "SELECT w.workstation_id,w.node_id,w.resource_pool_id,w.state,w.current_execution_id,w.availability_reason,"
                "n.state AS node_state,n.observed_at AS node_observed,a.data_json AS assignment_json "
                "FROM workstations w JOIN pools p USING(resource_pool_id) JOIN nodes n ON n.node_id=w.node_id "
                "LEFT JOIN assignments a ON a.execution_id=w.current_execution_id ORDER BY w.workstation_id",
            ).fetchall()
            by_pool: dict[str, dict[int, sqlite3.Row]] = {pool_id: {} for pool_id in pools}
            for station in stations:
                by_index = by_pool[station["resource_pool_id"]]
                match = re.search(r"-ws-(\d+)$", station["workstation_id"])
                index = int(match.group(1)) if match else max(by_index, default=0) + 1
                by_index[index] = station
            slots = []
            for pool_id, by_index in by_pool.items():
                indices = set(range(1, pool_sizes[pool_id] + 1))
                # Occupied slots above a reduced limit stay visible until release.
                indices.update(index for index, station in by_index.items()
                               if station["current_execution_id"] or station["state"] in OCCUPIED_STATION_STATES)
                slots.extend(self._pool_slot(pool_id, pools[pool_id], index, by_index.get(index))
                             for index in sorted(indices))
            active = self._db.execute("SELECT setting_value FROM settings WHERE setting_key='active_workstation_profile'").fetchone()
            return {
                "active_profile": active[0] if active else None,
                "profiles": [row[0] for row in self._db.execute("SELECT name FROM workstation_profiles ORDER BY name")],
                "configured": default, "pool_sizes": pool_sizes, "total_configured": sum(pool_sizes.values()),
                "overridden_pools": [pool_id for pool_id in pools if pool_id in overrides],
                "registered": len(stations),
                "occupied": sum(bool(station["current_execution_id"]) or station["state"] in OCCUPIED_STATION_STATES
                                for station in stations),
                "slots": slots, "observed_at": utc_now(),
            }

    def _pool_slot(self, pool_id: str, node_id: str, index: int, station: sqlite3.Row | None) -> dict[str, Any]:
        slot = {"index": index, "resource_pool_id": pool_id, "node_id": node_id,
                "workstation_id": None, "registered": False, "state": "idle", "status": "idle",
                "execution_id": None, "assignment": None, "availability_reason": None}
        if station is None:
            return slot
        status = "idle"
        if (station["availability_reason"] or station["state"] == WorkstationState.ERROR.value
                or station["node_state"] != NodeState.ONLINE.value or not self._fresh(station["node_observed"])):
            status = "error"
        elif station["state"] in OCCUPIED_STATION_STATES or station["current_execution_id"]:
            status = "busy"
        slot.update(workstation_id=station["workstation_id"], registered=True, state=station["state"],
                    status=status, execution_id=station["current_execution_id"],
                    availability_reason=station["availability_reason"])
        if station["assignment_json"]:
            identity = json.loads(station["assignment_json"])
            slot["assignment"] = {key: identity.get(key) for key in (
                "batch_id", "item_id", "execution_id", "policy_id", "policy_instance_id", "policy_session_id",
            )}
        return slot

    def workstation_pool_config(self, node_id: str) -> dict[str, Any]:
        """Return the default and applicable GPU overrides over the node's outbound channel."""
        with self._lock:
            self._require_node(node_id)
            default, overrides = self._workstation_limits()
            pool_sizes = {row[0]: overrides[row[0]] for row in self._db.execute(
                "SELECT resource_pool_id FROM pools WHERE node_id=?", (node_id,),
            ) if row[0] in overrides}
            # A resize can race with a start already handed to the node. Keep its slot
            # and wave valid until the runtime acknowledges that immutable command.
            for row in self._db.execute(
                "SELECT payload_json FROM commands WHERE node_id=? AND command_type='start_execution' "
                "AND state IN ('pending','delivered')", (node_id,),
            ):
                start = json.loads(row[0])["payload"]
                pool_id = start["resource_pool_id"]
                required = max(self._workstation_index(start["workstation_id"]), start.get("target_wave_size", 1))
                if required > pool_sizes.get(pool_id, default):
                    pool_sizes[pool_id] = required
            revision = hashlib.sha256(json.dumps([default, pool_sizes], sort_keys=True).encode()).hexdigest()[:16]
            return {"node_id": node_id, "workstations_per_gpu": default, "pool_sizes": pool_sizes, "revision": revision}

    def register_policy(
        self, policy_id: str, *, ready: bool = True, max_instances_per_gpu: int = 30,
    ) -> dict[str, Any]:
        if not policy_id.strip():
            raise SchedulerError("invalid_policy", "policy_id is required")
        if not isinstance(ready, bool):
            raise SchedulerError("invalid_policy", "ready must be boolean")
        if isinstance(max_instances_per_gpu, bool) or not isinstance(max_instances_per_gpu, int) or not 1 <= max_instances_per_gpu <= 30:
            raise SchedulerError("invalid_policy", "max_instances_per_gpu must be between 1 and 30")
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO policies(policy_id,state,updated_at,max_instances_per_gpu) VALUES(?,?,?,?) "
                "ON CONFLICT(policy_id) DO UPDATE SET state=excluded.state,updated_at=excluded.updated_at,"
                "max_instances_per_gpu=excluded.max_instances_per_gpu",
                (policy_id, "ready" if ready else "unavailable", utc_now(), max_instances_per_gpu),
            )
        return {"policy_id": policy_id, "state": "ready" if ready else "unavailable",
                "max_instances_per_gpu": max_instances_per_gpu}

    def register_node(self, payload: dict[str, Any]) -> dict[str, Any]:
        node_id = self._text(payload, "node_id")
        pools = payload.get("resource_pools")
        stations = payload.get("workstations")
        state = payload.get("state", "online")
        if state not in {NodeState.ONLINE.value, NodeState.DEGRADED.value}:
            raise SchedulerError("invalid_node", "state must be online or degraded")
        if not isinstance(pools, list) or not isinstance(stations, list):
            raise SchedulerError("invalid_node", "resource_pools and workstations must be arrays")
        if state == "online" and not pools:
            raise SchedulerError("invalid_node", "online nodes require resource pools")
        now = utc_now()
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            raise SchedulerError("invalid_node", "metadata must be an object")
        pool_ids: set[str] = set()
        station_ids: set[str] = set()
        released_batches: set[str] = set()
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO nodes VALUES(?,?,?,?) ON CONFLICT(node_id) DO UPDATE SET "
                "state=excluded.state,observed_at=excluded.observed_at,metadata_json=excluded.metadata_json",
                (node_id, state, now, json.dumps(metadata)),
            )
            expired = self._db.execute(
                "SELECT execution_id,resource_pool_id FROM assignments WHERE node_id=? AND state='expired'",
                (node_id,),
            ).fetchall()
            for pool in pools:
                pool_id = self._text(pool, "resource_pool_id")
                total = self._number(pool, "memory_total_mib")
                free = self._number(pool, "memory_free_mib")
                if free > total:
                    raise SchedulerError("invalid_resource", "memory_free_mib exceeds memory_total_mib")
                stable = pool.get("memory_stable", True)
                if not isinstance(stable, bool):
                    raise SchedulerError("invalid_resource", "memory_stable must be boolean")
                gpu_available = pool.get("gpu_available", True)
                if not isinstance(gpu_available, bool):
                    raise SchedulerError("invalid_resource", "gpu_available must be boolean")
                ResourcePoolSnapshot(pool_id, node_id, self._text(pool, "gpu_id"), now, total, free, stable)
                # NVIDIA UUIDs identify physical devices across node aliases.
                # A second runtime must not advertise the same GPU as a new pool.
                gpu_id = pool["gpu_id"]
                if gpu_id.startswith("GPU-"):
                    duplicate = self._db.execute(
                        "SELECT resource_pool_id,node_id FROM pools WHERE gpu_id=? AND resource_pool_id!=? LIMIT 1",
                        (gpu_id, pool_id),
                    ).fetchone()
                    if duplicate:
                        raise SchedulerError("duplicate_physical_gpu", "GPU UUID is already registered in another resource pool", 409)
                pool_ids.add(pool_id)
                self._db.execute(
                    "INSERT INTO pools(resource_pool_id,node_id,gpu_id,observed_at,memory_total_mib,memory_free_mib,"
                    "memory_stable,active_json,stabilizing_execution_id,gpu_available) VALUES(?,?,?,?,?,?,?,?,NULL,?) "
                    "ON CONFLICT(resource_pool_id) DO UPDATE SET "
                    "node_id=excluded.node_id,gpu_id=excluded.gpu_id,observed_at=excluded.observed_at,"
                    "memory_total_mib=excluded.memory_total_mib,memory_free_mib=excluded.memory_free_mib,"
                    "memory_stable=CASE WHEN pools.resource_pool_id IN (SELECT resource_pool_id FROM assignments WHERE node_id=excluded.node_id AND state='expired') "
                    "THEN 0 ELSE excluded.memory_stable END,active_json=excluded.active_json,"
                    "gpu_available=excluded.gpu_available",
                    (pool_id, node_id, self._text(pool, "gpu_id"), now, total, free,
                     int(stable), json.dumps(sorted(set(pool.get("active_execution_ids", [])))),
                     int(gpu_available)),
                )
            if state == "online" and not stations:
                default, limits = self._workstation_limits()
                runtime = metadata.get("runtime")
                reported = runtime.get("pool_sizes") if isinstance(runtime, dict) else None
                if any(limits.get(pool_id, default) > 0 and not (isinstance(reported, dict) and reported.get(pool_id) == 0)
                       for pool_id in pool_ids):
                    raise SchedulerError("invalid_node", "online nodes require workstations unless all GPUs are disabled")
            for station in stations:
                workstation_id = self._text(station, "workstation_id")
                pool_id = self._text(station, "resource_pool_id")
                station_state = station.get("state", WorkstationState.IDLE.value)
                if station_state not in {item.value for item in WorkstationState}:
                    raise SchedulerError("invalid_node", f"invalid workstation state: {station_state}")
                if pool_id not in pool_ids:
                    raise SchedulerError("invalid_node", f"unknown resource pool: {pool_id}")
                station_ids.add(workstation_id)
                released_batches.update(self._apply_workstation_snapshot(
                    node_id, workstation_id, pool_id, station_state, station.get("process_id"),
                ))
            for pool in pools:
                if pool.get("gpu_available", True) is False:
                    pool_id = pool["resource_pool_id"]
                    reason = str(pool.get("gpu_error") or "容器内 GPU/NVML 不可用")[:1000]
                    self._db.execute(
                        "UPDATE pools SET degraded_reason=?,healthy_samples=0 WHERE resource_pool_id=?",
                        (reason, pool_id),
                    )
                    self._db.execute(
                        "UPDATE workstations SET availability_reason=?,state=CASE "
                        "WHEN current_execution_id IS NULL THEN 'error' ELSE state END "
                        "WHERE resource_pool_id=?", (reason, pool_id),
                    )
            self._prune_node_resources(node_id, pool_ids, station_ids)
            if expired:
                self._enqueue_reconciliation(node_id, expired)
            else:
                self._dispatch_locked()
            for batch_id in released_batches:
                self._finish_stopping_batch(batch_id)
                self._refresh_batch_state(batch_id)
        self._notify_commands()
        return self.get_node(node_id)

    def _prune_node_resources(
        self, node_id: str, pool_ids: set[str], station_ids: set[str],
    ) -> None:
        """Remove resources omitted by a fresh node registration.

        A registration is a complete snapshot. Without pruning, changing a node
        from multiple GPUs to one leaves the old pools in the scheduler database,
        so the allocator and web UI continue to expose hardware that the agent no
        longer owns. Keep a resource only while it still has a non-released
        assignment; reconciliation must finish that assignment before it can be
        removed safely.
        """
        if station_ids:
            stale_stations = self._db.execute(
                "SELECT workstation_id,current_execution_id FROM workstations "
                "WHERE node_id=? AND workstation_id NOT IN ({})".format(
                    ",".join("?" for _ in station_ids)
                ),
                (node_id, *station_ids),
            ).fetchall()
        else:
            stale_stations = self._db.execute(
                "SELECT workstation_id,current_execution_id FROM workstations WHERE node_id=?",
                (node_id,),
            ).fetchall()
        removable_stations: list[str] = []
        for station in stale_stations:
            execution_id = station["current_execution_id"]
            if execution_id:
                assignment = self._db.execute(
                    "SELECT state FROM assignments WHERE execution_id=? AND node_id=?",
                    (execution_id, node_id),
                ).fetchone()
                if assignment and assignment["state"] != "released":
                    continue
            removable_stations.append(station["workstation_id"])
        for workstation_id in removable_stations:
            self._db.execute(
                "DELETE FROM workstations WHERE workstation_id=? AND node_id=?",
                (workstation_id, node_id),
            )

        if pool_ids:
            stale_pools = self._db.execute(
                "SELECT resource_pool_id FROM pools WHERE node_id=? AND resource_pool_id NOT IN ({})".format(
                    ",".join("?" for _ in pool_ids)
                ),
                (node_id, *pool_ids),
            ).fetchall()
        else:
            stale_pools = self._db.execute(
                "SELECT resource_pool_id FROM pools WHERE node_id=?",
                (node_id,),
            ).fetchall()
        for pool in stale_pools:
            pool_id = pool["resource_pool_id"]
            referenced = self._db.execute(
                "SELECT 1 FROM workstations WHERE node_id=? AND resource_pool_id=? LIMIT 1",
                (node_id, pool_id),
            ).fetchone()
            active_assignment = self._db.execute(
                "SELECT 1 FROM assignments WHERE node_id=? AND resource_pool_id=? "
                "AND state!='released' LIMIT 1",
                (node_id, pool_id),
            ).fetchone()
            if referenced or active_assignment:
                continue
            self._db.execute(
                "DELETE FROM pools WHERE resource_pool_id=? AND node_id=?",
                (pool_id, node_id),
            )

    def _mixed_resource_barrier(self, node_id, pool_id, *, confirmed=(), sampled_active=(), excluded=()):
        row = self._db.execute("SELECT metadata_json FROM nodes WHERE node_id=?", (node_id,)).fetchone()
        runtime = json.loads(row[0] or "{}").get("runtime") or {}
        if not isinstance(runtime, dict) or runtime.get("mixed_benchmark_slots") is not True:
            return False, None
        pending = []
        for assignment in self._db.execute(
                "SELECT a.execution_id,a.data_json,e.state FROM assignments a JOIN executions e USING(execution_id) "
                "WHERE a.resource_pool_id=? AND a.state!='released' ORDER BY a.rowid", (pool_id,)).fetchall():
            execution_id = assignment["execution_id"]
            if execution_id in excluded:
                continue
            identity = json.loads(assignment["data_json"])
            if (execution_id in confirmed or execution_id in sampled_active and assignment["state"] == "running"):
                identity["resources_stable"] = True
                self._db.execute("UPDATE assignments SET data_json=? WHERE execution_id=?", (json.dumps(identity), execution_id))
            if identity.get("resources_stable") is not True:
                pending.append(execution_id)
        return True, pending[-1] if pending else None

    def heartbeat(self, node_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        pools = payload.get("resource_pools")
        if not isinstance(pools, list):
            raise SchedulerError("invalid_heartbeat", "resource_pools must be an array")
        now = utc_now()
        state = payload.get("state", "online")
        if state not in {NodeState.ONLINE.value, NodeState.DEGRADED.value}:
            raise SchedulerError("invalid_heartbeat", "state must be online or degraded")
        metadata = payload.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            raise SchedulerError("invalid_heartbeat", "metadata must be an object")
        stations = payload.get("workstations")
        if stations is not None and not isinstance(stations, list):
            raise SchedulerError("invalid_heartbeat", "workstations must be an array")
        with self._lock, self._db:
            self._require_node(node_id)
            released_batches: set[str] = set()
            expired = self._db.execute(
                "SELECT execution_id,resource_pool_id FROM assignments WHERE node_id=? AND state='expired'",
                (node_id,),
            ).fetchall()
            for pool in pools:
                pool_id = self._text(pool, "resource_pool_id")
                row = self._db.execute("SELECT * FROM pools WHERE resource_pool_id=? AND node_id=?", (pool_id, node_id)).fetchone()
                if row is None:
                    raise SchedulerError("resource_pool_not_found", f"unknown resource pool: {pool_id}", 404)
                free = self._number(pool, "memory_free_mib")
                if free > row["memory_total_mib"]:
                    raise SchedulerError("invalid_resource", "memory_free_mib exceeds memory_total_mib")
                stable = pool.get("memory_stable", True)
                if not isinstance(stable, bool):
                    raise SchedulerError("invalid_resource", "memory_stable must be boolean")
                gpu_available = pool.get("gpu_available", True)
                if not isinstance(gpu_available, bool):
                    raise SchedulerError("invalid_resource", "gpu_available must be boolean")
                active = pool.get("active_execution_ids", json.loads(row["active_json"]))
                if not isinstance(active, list) or any(not isinstance(value, str) for value in active):
                    raise SchedulerError("invalid_resource", "active_execution_ids must be an array of strings")
                stabilizing = pool.get("stabilizing_execution_id", row["stabilizing_execution_id"])
                if stable and stabilizing and stabilizing not in active:
                    assignment = self._db.execute(
                        "SELECT state FROM assignments WHERE execution_id=? AND node_id=? AND resource_pool_id=?",
                        (stabilizing, node_id, pool_id),
                    ).fetchone()
                    if assignment is None or assignment["state"] == "released":
                        stabilizing = None
                mixed, barrier = self._mixed_resource_barrier(node_id, pool_id, sampled_active=active if stable else ())
                if mixed:
                    stabilizing = barrier
                    stable = stable and barrier is None
                self._db.execute(
                    "UPDATE pools SET observed_at=?,memory_free_mib=?,memory_stable=?,active_json=?,"
                    "stabilizing_execution_id=?,gpu_available=? WHERE resource_pool_id=?",
                    (now, free, int(stable and not any(row["resource_pool_id"] == pool_id for row in expired)),
                     json.dumps(sorted(set(active))), stabilizing, int(gpu_available), pool_id),
                )
                if not gpu_available:
                    reason = str(pool.get("gpu_error") or "容器内 GPU/NVML 不可用")[:1000]
                    self._db.execute(
                        "UPDATE pools SET degraded_reason=?,healthy_samples=0 WHERE resource_pool_id=?",
                        (reason, pool_id),
                    )
                    self._db.execute(
                        "UPDATE workstations SET availability_reason=?,state=CASE "
                        "WHEN current_execution_id IS NULL THEN 'error' ELSE state END "
                        "WHERE resource_pool_id=?", (reason, pool_id),
                    )
                recovery_reserve = max(
                    self.default_safety_reserve_mib, float(row["recovery_reserve_mib"] or 0),
                )
                healthy_samples = row["healthy_samples"] + 1 if (
                    stable and gpu_available and free >= recovery_reserve
                ) else 0
                if row["degraded_reason"] and healthy_samples >= RESOURCE_HEALTH_SAMPLES_TO_RECOVER:
                    if row["degraded_reason"].startswith("显存不足：") and row["degraded_slots"] > 0:
                        recovering = self._db.execute(
                            "SELECT workstation_id FROM workstations WHERE resource_pool_id=? "
                            "AND availability_reason='显存不足，暂时停用该工位' "
                            "ORDER BY workstation_id DESC LIMIT 1", (pool_id,),
                        ).fetchone()
                        if recovering:
                            remaining = row["degraded_slots"] - 1
                            self._db.execute(
                                "UPDATE workstations SET availability_reason=NULL,state=CASE "
                                "WHEN current_execution_id IS NULL AND state='error' THEN 'idle' ELSE state END "
                                "WHERE workstation_id=?", (recovering["workstation_id"],),
                            )
                            self._db.execute(
                                "UPDATE pools SET degraded_slots=?,degraded_reason=?,healthy_samples=0,"
                                "recovery_reserve_mib=CASE WHEN ?=0 THEN 0 ELSE recovery_reserve_mib END "
                                "WHERE resource_pool_id=?",
                                (remaining, row["degraded_reason"] if remaining else None, remaining, pool_id),
                            )
                        else:
                            self._db.execute("UPDATE pools SET healthy_samples=0 WHERE resource_pool_id=?",
                                             (pool_id,))
                    else:
                        self._db.execute(
                            "UPDATE pools SET degraded_slots=0,degraded_reason=NULL,healthy_samples=0,"
                            "recovery_reserve_mib=0 WHERE resource_pool_id=?", (pool_id,),
                        )
                        self._db.execute(
                            "UPDATE workstations SET availability_reason=NULL,state=CASE "
                            "WHEN current_execution_id IS NULL AND state='error' THEN 'idle' ELSE state END "
                            "WHERE resource_pool_id=?", (pool_id,),
                        )
                else:
                    self._db.execute("UPDATE pools SET healthy_samples=? WHERE resource_pool_id=?",
                                     (healthy_samples, pool_id))
            self._db.execute(
                "UPDATE nodes SET state=?,observed_at=?,metadata_json=COALESCE(?,metadata_json) WHERE node_id=?",
                (state, now, json.dumps(metadata) if metadata is not None else None, node_id),
            )
            for station in stations or []:
                workstation_id = self._text(station, "workstation_id")
                station_state = station.get("state")
                if station_state not in {item.value for item in WorkstationState}:
                    raise SchedulerError("invalid_heartbeat", f"invalid workstation state: {station_state}")
                row = self._db.execute(
                    "SELECT current_execution_id,resource_pool_id FROM workstations WHERE workstation_id=? AND node_id=?",
                    (workstation_id, node_id),
                ).fetchone()
                if row is None:
                    raise SchedulerError("workstation_not_found", f"unknown workstation: {workstation_id}", 404)
                released_batches.update(self._apply_workstation_snapshot(
                    node_id, workstation_id, row["resource_pool_id"], station_state,
                    station.get("process_id"),
                ))
            if stations is not None:
                self._prune_node_resources(
                    node_id,
                    {pool["resource_pool_id"] for pool in pools},
                    {station["workstation_id"] for station in stations},
                )
            reclaim = None
            if expired:
                self._enqueue_reconciliation(node_id, expired)
            else:
                reclaim = self._dispatch_locked(reclaim_node=node_id)
            for batch_id in released_batches:
                self._finish_stopping_batch(batch_id)
                self._refresh_batch_state(batch_id)
        self._notify_commands()
        return {"node_id": node_id, "state": state, "observed_at": now,
                **({"reclaim_idle_worker": reclaim} if reclaim else {})}

    def _apply_workstation_snapshot(
        self,
        node_id: str,
        workstation_id: str,
        resource_pool_id: str,
        reported_state: str,
        process_id: str | None,
    ) -> set[str]:
        """Apply a node snapshot without letting stale attempts pin an idle station.

        A runtime that reports ``idle`` is authoritative for the physical station. If
        the scheduler still points at an interrupted or terminal attempt, release that
        bookkeeping record before accepting new work. Running/preparing attempts remain
        protected and are not cleared by a heartbeat.
        """
        released_batches: set[str] = set()
        row = self._db.execute(
            "SELECT current_execution_id,availability_reason FROM workstations WHERE workstation_id=? AND node_id=?",
            (workstation_id, node_id),
        ).fetchone()
        if row is None:
            self._db.execute(
                "INSERT INTO workstations(workstation_id,node_id,resource_pool_id,state,current_execution_id,process_id) "
                "VALUES(?,?,?, ?,NULL,?)",
                (workstation_id, node_id, resource_pool_id, reported_state, process_id),
            )
            return released_batches

        current_execution_id = row["current_execution_id"]
        assignment_state = None
        if current_execution_id:
            assignment_row = self._db.execute(
                "SELECT state FROM assignments WHERE execution_id=?", (current_execution_id,),
            ).fetchone()
            assignment_state = assignment_row["state"] if assignment_row else None
        # A process identity makes the idle report authoritative. Older clients
        # may omit it; keep those snapshots conservative and let explicit
        # reconciliation handle their stale assignment.
        if (current_execution_id and reported_state == "idle" and process_id is not None
                and assignment_state != "expired"):
            execution = self._db.execute(
                "SELECT batch_id,state FROM executions WHERE execution_id=?",
                (current_execution_id,),
            ).fetchone()
            if execution and execution["state"] in {
                ItemState.INTERRUPTED.value, ItemState.STOPPED.value,
                ItemState.SUCCEEDED.value, ItemState.FAILED.value, ItemState.EXCEPTION.value,
            }:
                self._db.execute(
                    "UPDATE assignments SET state='released' WHERE execution_id=? AND state!='released'",
                    (current_execution_id,),
                )
                self._db.execute(
                    "UPDATE workstations SET state=CASE WHEN availability_reason IS NULL THEN 'idle' ELSE 'error' END,"
                    "current_execution_id=NULL,process_id=? "
                    "WHERE workstation_id=? AND current_execution_id=?",
                    (process_id, workstation_id, current_execution_id),
                )
                released_batches.add(execution["batch_id"])
                return released_batches

        # Process identity is independent of task ownership and must be refreshed
        # even while an execution is being reconciled.
        self._db.execute(
            "UPDATE workstations SET process_id=? WHERE workstation_id=? AND node_id=?",
            (process_id, workstation_id, node_id),
        )
        if current_execution_id is None:
            self._db.execute(
                "UPDATE workstations SET state=CASE WHEN availability_reason IS NULL THEN ? ELSE 'error' END "
                "WHERE workstation_id=? AND node_id=?",
                (reported_state, workstation_id, node_id),
            )
        return released_batches

    def create_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            benchmark = get_benchmark(payload.get("benchmark_id"), payload.get("benchmark_version"))
        except ValueError as exc:
            raise SchedulerError("invalid_benchmark", str(exc)) from exc
        policy_id = payload.get("policy_id")
        if policy_id is not None and (not isinstance(policy_id, str) or not policy_id.strip()):
            raise SchedulerError("invalid_batch", "policy_id must be a non-empty string when provided")
        mode = payload.get("allocation_mode", "auto")
        if mode not in {item.value for item in AllocationMode}:
            raise SchedulerError("invalid_batch", "allocation_mode must be auto or manual")
        task_plan = payload.get("task_plan")
        if "preset" in payload:
            if not benchmark.legacy or payload["preset"] != "agent_full" or "task_plan" in payload:
                raise SchedulerError("invalid_batch", "请选择 agent_full 预设或提供自定义 task_plan")
            try:
                task_plan = agent_evaluation_plan(payload.get("seed", 0))
            except (OSError, ValueError) as exc:
                raise SchedulerError("invalid_batch", str(exc)) from exc
        if not isinstance(task_plan, list) or not task_plan:
            raise SchedulerError("invalid_batch", "task_plan must be a non-empty array")
        reserve = payload.get("gpu_safety_reserve_mib", self.default_safety_reserve_mib)
        if isinstance(reserve, bool) or not isinstance(reserve, (int, float)):
            raise SchedulerError("invalid_batch", "gpu_safety_reserve_mib must be non-negative")
        plan_models: list[TaskPlanItem] = []
        for plan in task_plan:
            if not isinstance(plan, dict):
                raise SchedulerError("invalid_batch", "each task_plan entry must be an object")
            try:
                task_name = plan.get("task_name")
                for field, expected in benchmark.identity.items():
                    if field in plan and plan[field] != expected:
                        raise ValueError("a batch cannot mix benchmark identities or versions")
                task_model = TaskPlanItem(
                    task_name, plan.get("seed", 0), plan.get("repeat_count", 1), plan.get("layout_id"),
                )
                benchmark.validate_case(task_name, task_model.seed, task_model.layout_id)
                plan_models.append(task_model)
            except (TypeError, ValueError) as exc:
                raise SchedulerError("invalid_batch", str(exc)) from exc
        batch_id = _id("batch")
        config_version = _id("config")
        now = utc_now()
        try:
            BatchModel(
                batch_id=batch_id, name=payload.get("name") or batch_id, policy_id=policy_id,
                allocation_mode=AllocationMode(mode), state=BatchState.DRAFT, created_at=now,
                task_plan=tuple(plan_models), gpu_safety_reserve_mib=float(reserve), updated_at=now,
                config_version=config_version,
                **benchmark.identity,
            )
        except (TypeError, ValueError) as exc:
            raise SchedulerError("invalid_batch", str(exc)) from exc
        with self._lock, self._db:
            profile = None
            profile_name = payload.get("workstation_profile_name")
            if profile_name is not None:
                if not isinstance(profile_name, str) or not profile_name.strip():
                    raise SchedulerError("invalid_profile", "请选择已保存的 GPU 配置")
                saved = self._db.execute(
                    "SELECT name,default_size,overrides_json FROM workstation_profiles WHERE name=?", (profile_name,),
                ).fetchone()
                if saved is None:
                    raise SchedulerError("profile_not_found", "所选 GPU 配置不存在", 404)
                profile = {"name": saved["name"], "default_size": saved["default_size"],
                           "overrides": json.loads(saved["overrides_json"])}
            if policy_id is not None:
                policy = self._db.execute("SELECT state FROM policies WHERE policy_id=?", (policy_id,)).fetchone()
                if policy is None or policy["state"] != "ready":
                    raise SchedulerError("policy_unavailable", f"policy is not ready: {policy_id}", 409)
            items: list[dict[str, Any]] = []
            ordinal = 0
            for plan_model in plan_models:
                task_name = plan_model.task_name
                seed = plan_model.seed
                for repeat_index in range(1, plan_model.repeat_count + 1):
                    ordinal += 1
                    item_id = f"{batch_id}_item_{ordinal:04d}"
                    item = {
                        "item_id": item_id, "batch_id": batch_id, "task_name": task_name,
                        **benchmark.identity,
                        "policy_id": policy_id, "policy_instance_id": None, "policy_session_id": None,
                        "seed": seed, "repeat_index": repeat_index, "state": ItemState.QUEUED.value,
                        "attempt_number": 0, "execution_id": None, "simulation_run_id": None,
                        "node_id": None, "resource_pool_id": None, "workstation_id": None,
                        "process_id": None, "gpu_id": None, "requested_workstation_id": None,
                        "created_at": now, "started_at": None, "finished_at": None,
                        "duration_seconds": None, "result": None, "blocked_reason": None,
                        "config_version": config_version,
                    }
                    if plan_model.layout_id is not None:
                        item["layout_id"] = plan_model.layout_id
                    if not benchmark.legacy:
                        item.update(step_limit=benchmark.step_limit(task_name), step_limit_source="manifest")
                    items.append(item)
                    self._db.execute("INSERT INTO items VALUES(?,?,?,?,?)", (
                        item_id, batch_id, ordinal, ItemState.QUEUED.value, json.dumps(item),
                    ))
            config = {
                "batch_id": batch_id, "name": payload.get("name") or batch_id,
                **benchmark.identity,
                "policy_id": policy_id, "allocation_mode": mode,
                "gpu_safety_reserve_mib": float(reserve), "task_plan": task_plan,
                "config_version": config_version,
            }
            if profile is not None:
                config["workstation_profile"] = profile
            if "preset" in payload:
                config["preset"] = payload["preset"]
            self._db.execute("INSERT INTO batches VALUES(?,?,?,?,?)", (
                batch_id, BatchState.DRAFT.value, now, now, json.dumps(config),
            ))
        return self.get_batch(batch_id)

    def start_batch(self, batch_id: str, policy_id: str | None = None) -> dict[str, Any]:
        with self._lock, self._db:
            self._require_batch_available(batch_id)
            row = self._batch_row(batch_id)
            config = json.loads(row["config_json"])
            bound_policy_id = config.get("policy_id")
            if policy_id is not None and (not isinstance(policy_id, str) or not policy_id.strip()):
                raise SchedulerError("invalid_policy", "policy_id must be a non-empty string")
            if bound_policy_id and policy_id and policy_id != bound_policy_id:
                raise SchedulerError("policy_immutable", "batch policy is fixed after its first start", 409)
            if row["state"] in {BatchState.QUEUED.value, BatchState.RUNNING.value}:
                return self.get_batch(batch_id)
            if row["state"] != BatchState.DRAFT.value:
                raise SchedulerError("invalid_state", f"cannot start batch in {row['state']}", 409)
            selected_policy_id = bound_policy_id or policy_id
            if not selected_policy_id:
                raise SchedulerError("policy_required", "select a policy service before starting this batch", 409)
            policy = self._db.execute(
                "SELECT state FROM policies WHERE policy_id=?", (selected_policy_id,),
            ).fetchone()
            if policy is None or policy["state"] != "ready":
                raise SchedulerError("policy_unavailable", f"policy is not ready: {selected_policy_id}", 409)
            if not bound_policy_id:
                config["policy_id"] = selected_policy_id
                self._db.execute(
                    "UPDATE batches SET config_json=?,updated_at=? WHERE batch_id=?",
                    (json.dumps(config), utc_now(), batch_id),
                )
                item_rows = self._db.execute(
                    "SELECT item_id,item_json FROM items WHERE batch_id=?", (batch_id,),
                ).fetchall()
                for item_row in item_rows:
                    item = json.loads(item_row["item_json"])
                    item["policy_id"] = selected_policy_id
                    self._save_item(item["item_id"], item)
            self._apply_batch_workstation_profile(config)
            self._set_batch_state(batch_id, BatchState.QUEUED.value)
            self._dispatch_locked()
            self._refresh_batch_state(batch_id)
        self._notify_commands()
        return self.get_batch(batch_id)

    def stop_batch(self, batch_id: str) -> dict[str, Any]:
        with self._lock, self._db:
            self._require_batch_available(batch_id)
            row = self._batch_row(batch_id)
            if row["state"] in {BatchState.COMPLETED.value, BatchState.STOPPED.value}:
                raise SchedulerError("invalid_state", f"cannot stop batch in {row['state']}", 409)
            if row["state"] == BatchState.STOPPING.value:
                return self.get_batch(batch_id)
            self._set_batch_state(batch_id, BatchState.STOPPING.value)
            active = self._db.execute("SELECT * FROM assignments WHERE batch_id=? AND state!='released'", (batch_id,)).fetchall()
            for assignment in active:
                command = self._db.execute(
                    "SELECT * FROM commands WHERE node_id=? AND command_type='start_execution' AND state='pending' "
                    "AND json_extract(payload_json,'$.payload.execution_id')=?",
                    (assignment["node_id"], assignment["execution_id"]),
                ).fetchone()
                if command:
                    self._db.execute("UPDATE commands SET state='cancelled' WHERE command_id=?", (command["command_id"],))
                    item_row = self._item_row(batch_id, assignment["item_id"])
                    item = json.loads(item_row["item_json"])
                    item.update({"state": ItemState.QUEUED.value, "execution_id": None,
                                 "simulation_run_id": None, "workstation_id": None,
                                 "policy_instance_id": None, "policy_session_id": None})
                    self._save_item(item["item_id"], item)
                    self._db.execute("UPDATE assignments SET state='released' WHERE execution_id=?", (assignment["execution_id"],))
                    self._db.execute("UPDATE workstations SET state=CASE WHEN availability_reason IS NULL THEN 'idle' ELSE 'error' END,"
                                     "current_execution_id=NULL WHERE workstation_id=?",
                                     (assignment["workstation_id"],))
                    mixed, barrier = self._mixed_resource_barrier(assignment["node_id"], assignment["resource_pool_id"])
                    self._db.execute("UPDATE pools SET memory_stable=?,stabilizing_execution_id=? WHERE resource_pool_id=?",
                                     (int(not mixed or barrier is None), barrier, assignment["resource_pool_id"]))
                    self._db.execute("UPDATE executions SET state='cancelled',finished_at=? WHERE execution_id=?",
                                     (utc_now(), assignment["execution_id"]))
                    self._db.execute("UPDATE manual_requests SET state='pending' WHERE batch_id=? AND item_id=? AND state='reserved'",
                                     (batch_id, assignment["item_id"]))
                    continue
                pending_stop = self._db.execute(
                    "SELECT 1 FROM commands WHERE node_id=? AND command_type='stop_execution' AND state='pending' "
                    "AND json_extract(payload_json,'$.payload.execution_id')=?",
                    (assignment["node_id"], assignment["execution_id"]),
                ).fetchone()
                if pending_stop:
                    continue
                command_id = _id("cmd")
                now = utc_now()
                identity = json.loads(assignment["data_json"])
                payload = {"command_id": command_id, "command_type": "stop_execution", "node_id": assignment["node_id"],
                           "created_at": now, "payload": {"batch_id": batch_id, "item_id": assignment["item_id"],
                           "execution_id": assignment["execution_id"],
                           "simulation_run_id": identity["simulation_run_id"],
                           "node_id": assignment["node_id"],
                           "workstation_id": assignment["workstation_id"],
                           "resource_pool_id": assignment["resource_pool_id"],
                           **{key: identity[key] for key in (
                               "process_id", "gpu_id", "policy_id", "policy_instance_id",
                               "policy_session_id", "config_version", "benchmark_id", "benchmark_version",
                           ) if identity.get(key) is not None}}}
                self._db.execute("INSERT INTO commands VALUES(?,?,?,'pending',?,NULL,?)", (
                    command_id, assignment["node_id"], "stop_execution", now, json.dumps(payload),
                ))
            self._finish_stopping_batch(batch_id)
        self._notify_commands()
        return self.get_batch(batch_id)

    def resume_batch(self, batch_id: str) -> dict[str, Any]:
        with self._lock, self._db:
            self._require_batch_available(batch_id)
            row = self._batch_row(batch_id)
            if row["state"] not in {BatchState.STOPPED.value, BatchState.PAUSED.value}:
                raise SchedulerError("invalid_state", f"cannot resume batch in {row['state']}", 409)
            unresolved = self._db.execute(
                "SELECT execution_id FROM assignments WHERE batch_id=? AND state IN ('expired','error')",
                (batch_id,),
            ).fetchone()
            if unresolved:
                raise SchedulerError(
                    "reconciliation_pending",
                    "node execution state must be reconciled before resuming this batch",
                    409,
                )
            active = self._db.execute(
                "SELECT execution_id FROM assignments WHERE batch_id=? AND state!='released' LIMIT 1",
                (batch_id,),
            ).fetchone()
            if active:
                raise SchedulerError(
                    "execution_not_released",
                    "正在等待仿真端清理旧 execution；所有工位释放后再恢复批次",
                    409,
                )
            available = self._db.execute(
                "SELECT 1 FROM workstations w JOIN pools p USING(resource_pool_id) "
                "JOIN nodes n ON n.node_id=w.node_id WHERE w.state='idle' "
                "AND w.availability_reason IS NULL AND p.gpu_available=1 "
                "AND p.memory_stable=1 AND n.state='online' LIMIT 1",
            ).fetchone()
            if not available:
                raise SchedulerError(
                    "resource_unavailable",
                    "GPU/runtime 尚未恢复健康；确认 63 端工位全部释放且节点在线后再恢复",
                    409,
                )
            item_rows = self._db.execute("SELECT * FROM items WHERE batch_id=? ORDER BY ordinal", (batch_id,)).fetchall()
            for item_row in item_rows:
                item = json.loads(item_row["item_json"])
                should_retry_failure = (
                    item["state"] in {ItemState.FAILED.value, ItemState.EXCEPTION.value}
                    and int(item.get("attempt_number", 0)) < MAX_ITEM_RETRIES + 1
                )
                if item["state"] in {ItemState.STOPPED.value, ItemState.INTERRUPTED.value} or should_retry_failure:
                    item.update({"state": ItemState.QUEUED.value, "execution_id": None,
                                 "simulation_run_id": None, "workstation_id": None,
                                 "policy_instance_id": None, "policy_session_id": None,
                                 "started_at": None, "finished_at": None,
                                 "duration_seconds": None, "result": None, "blocked_reason": None,
                                 "retry_pending": should_retry_failure, "last_error": None})
                    self._save_item(item["item_id"], item)
                    self._db.execute("UPDATE manual_requests SET state='pending' WHERE batch_id=? AND item_id=? AND state IN ('reserved','pending')",
                                     (batch_id, item["item_id"]))
            config = json.loads(row["config_json"])
            config.pop("pause_reason", None)
            self._db.execute("UPDATE batches SET config_json=? WHERE batch_id=?",
                             (json.dumps(config), batch_id))
            self._set_batch_state(batch_id, BatchState.QUEUED.value)
            self._dispatch_locked()
            self._refresh_batch_state(batch_id)
        self._notify_commands()
        return self.get_batch(batch_id)

    def restart_batch(
        self,
        batch_id: str,
        *,
        overwrite_existing: bool = False,
        delete_artifacts=None,
    ) -> dict[str, Any]:
        """Queue every item again, optionally replacing its stored result records."""
        with self._lock, self._db:
            self._require_batch_available(batch_id)
            self._restartable_batch(batch_id)
            if overwrite_existing:
                if not callable(delete_artifacts):
                    raise SchedulerError(
                        "result_store_unavailable",
                        "result storage is required to overwrite existing records",
                        503,
                    )
            self._batch_maintenance.add(batch_id)
        try:
            # Never hold the global lock or a SQLite transaction across archive
            # cleanup. The batch fence prevents a concurrent resume/retry/delete
            # from racing this operation; unrelated batches remain available.
            if overwrite_existing:
                delete_artifacts()
            with self._lock, self._db:
                row, items = self._restartable_batch(batch_id)
                for item_row in items:
                    item = json.loads(item_row["item_json"])
                    item.update({
                        "state": ItemState.QUEUED.value, "execution_id": None, "simulation_run_id": None,
                        "node_id": None, "resource_pool_id": None, "workstation_id": None,
                        "process_id": None, "gpu_id": None, "policy_instance_id": None, "policy_session_id": None,
                        "started_at": None, "finished_at": None, "duration_seconds": None, "result": None,
                        "result_id": None, "result_path": None, "report_path": None,
                        "artifact_status": None, "video_status": None, "artifact_error": None,
                        "blocked_reason": None,
                    })
                    self._save_item(item["item_id"], item)
                    self._db.execute(
                        "UPDATE manual_requests SET state='pending',message=NULL WHERE batch_id=? AND item_id=?",
                        (batch_id, item["item_id"]),
                    )
                self._apply_batch_workstation_profile(json.loads(row["config_json"]))
                self._set_batch_state(batch_id, BatchState.QUEUED.value)
                self._dispatch_locked()
                self._refresh_batch_state(batch_id)
        finally:
            # On failure keep the persisted batch/item state unchanged and do
            # not queue an execution. Files already removed cannot be restored.
            with self._lock:
                self._batch_maintenance.discard(batch_id)
        self._notify_commands()
        return self.get_batch(batch_id)

    def _restartable_batch(self, batch_id):
        row = self._batch_row(batch_id)
        if row["state"] not in {
            BatchState.COMPLETED.value, BatchState.FAILED.value, BatchState.STOPPED.value,
            BatchState.PAUSED.value, BatchState.CANCELLED.value,
        }:
            raise SchedulerError("invalid_state", f"cannot restart all tasks in {row['state']}", 409)
        active = self._db.execute(
            "SELECT 1 FROM assignments WHERE batch_id=? AND state!='released' LIMIT 1", (batch_id,),
        ).fetchone()
        if active:
            raise SchedulerError("execution_not_released", "all executions must release their workstations before restart", 409)
        items = self._db.execute("SELECT item_id,item_json FROM items WHERE batch_id=?", (batch_id,)).fetchall()
        if not items:
            raise SchedulerError("empty_batch", "batch contains no tasks", 409)
        return row, items

    def _require_batch_available(self, batch_id):
        if batch_id in self._batch_maintenance:
            raise SchedulerError("batch_maintenance", "batch artifact cleanup is still in progress", 409)

    def _item_counts_by_batch(self, batch_ids: list[str]) -> dict[str, dict[str, int]]:
        """Read only item state columns while the caller holds the scheduler lock."""
        counts: dict[str, dict[str, int]] = {bid: {} for bid in batch_ids}
        if batch_ids:
            placeholders = ",".join("?" for _ in batch_ids)
            for bid, state, count in self._db.execute(
                f"SELECT batch_id,state,COUNT(*) FROM items WHERE batch_id IN ({placeholders}) "
                "GROUP BY batch_id,state", batch_ids,
            ):
                counts[bid][state] = count
        return counts

    def batch_status(self, batch_id: str) -> dict[str, Any]:
        with self._lock:
            batch = self._batch_row(batch_id)
            counts = self._item_counts_by_batch([batch_id])[batch_id]
            active = self._db.execute(
                "SELECT COUNT(*) FROM assignments WHERE batch_id=? AND state!='released'", (batch_id,),
            ).fetchone()[0]
        finished = (counts.get(ItemState.SUCCEEDED.value, 0) + counts.get(ItemState.FAILED.value, 0)
                    + counts.get(ItemState.EXCEPTION.value, 0))
        total = sum(counts.values())
        if batch["state"] in {BatchState.QUEUED.value, BatchState.RUNNING.value, BatchState.STOPPING.value}:
            status = "running"
        elif total and finished == total:
            status = "completed"
        elif batch["state"] in {BatchState.STOPPED.value, BatchState.PAUSED.value, BatchState.CANCELLED.value}:
            status = "stopped"
        else:
            status = "not_started"
        return {
            "batch_id": batch_id, "status": status, "is_running": status == "running",
            "batch_state": batch["state"], "item_counts": counts,
            "active_execution_count": active, "total_items": total,
            "finished_items": finished, "updated_at": batch["updated_at"],
        }

    def delete_batch(self, batch_id: str, *, delete_artifacts=None) -> dict[str, Any]:
        """Permanently delete a terminal batch and its stored artifacts atomically with state checks."""
        with self._lock, self._db:
            self._require_batch_available(batch_id)
            batch = self._db.execute("SELECT state FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
            if batch is not None:
                if batch["state"] not in {
                    BatchState.DRAFT.value, BatchState.PAUSED.value, BatchState.STOPPED.value,
                    BatchState.COMPLETED.value, BatchState.FAILED.value, BatchState.CANCELLED.value,
                }:
                    raise SchedulerError("batch_active", "运行中的批次必须先停止后才能删除", 409)
                active = self._db.execute(
                    "SELECT execution_id FROM assignments WHERE batch_id=? AND state!='released' LIMIT 1",
                    (batch_id,),
                ).fetchone()
                if active:
                    raise SchedulerError("execution_active", "批次仍有未释放的仿真工位，暂时不能删除", 409)
                pending = self._db.execute(
                    "SELECT command_id FROM commands WHERE state IN ('pending','delivered') "
                    "AND json_extract(payload_json,'$.payload.batch_id')=? LIMIT 1", (batch_id,),
                ).fetchone()
                if pending:
                    raise SchedulerError("pending_commands", "批次仍有待处理的仿真命令，暂时不能删除", 409)
            counts = {
                "batches": int(batch is not None),
                "items": self._db.execute("SELECT COUNT(*) FROM items WHERE batch_id=?", (batch_id,)).fetchone()[0],
                "assignments": self._db.execute("SELECT COUNT(*) FROM assignments WHERE batch_id=?", (batch_id,)).fetchone()[0],
                "executions": self._db.execute("SELECT COUNT(*) FROM executions WHERE batch_id=?", (batch_id,)).fetchone()[0],
            }
            artifacts = delete_artifacts() if delete_artifacts else {}
            if batch is not None:
                self._db.execute("DELETE FROM manual_requests WHERE batch_id=?", (batch_id,))
                self._db.execute("DELETE FROM executions WHERE batch_id=?", (batch_id,))
                self._db.execute("DELETE FROM assignments WHERE batch_id=?", (batch_id,))
                self._db.execute("DELETE FROM items WHERE batch_id=?", (batch_id,))
                self._db.execute("DELETE FROM batches WHERE batch_id=?", (batch_id,))
                self._db.execute(
                    "DELETE FROM commands WHERE json_extract(payload_json,'$.payload.batch_id')=?", (batch_id,),
                )
        return {"batch_id": batch_id, "status": "deleted", "deleted": counts, "artifacts": artifacts}

    def delete_result_artifacts(self, batch_id: str, item_id: str | None, delete_artifacts):
        """Check scheduler state before permanently removing one completed run's output."""
        with self._lock, self._db:
            self._require_batch_available(batch_id)
            batch = self._db.execute("SELECT state FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
            if batch is not None and item_id:
                item_row = self._db.execute(
                    "SELECT state FROM items WHERE batch_id=? AND item_id=?", (batch_id, item_id),
                ).fetchone()
                if item_row is not None:
                    if item_row["state"] in {
                        ItemState.ASSIGNED.value, ItemState.PREPARING.value, ItemState.SCENE_READY.value,
                        ItemState.RUNNING.value,
                    }:
                        raise SchedulerError("task_active", "运行中的任务不能删除", 409)
                    active = self._db.execute(
                        "SELECT 1 FROM assignments WHERE batch_id=? AND item_id=? AND state!='released' LIMIT 1",
                        (batch_id, item_id),
                    ).fetchone()
                    if active:
                        raise SchedulerError("execution_active", "任务仍占用仿真工位，暂时不能删除", 409)
                elif batch["state"] in {BatchState.QUEUED.value, BatchState.RUNNING.value,
                                        BatchState.STOPPING.value}:
                    raise SchedulerError("batch_active", "无法确认运行中批次内该任务的状态", 409)
            elif batch is not None and batch["state"] in {
                BatchState.QUEUED.value, BatchState.RUNNING.value, BatchState.STOPPING.value,
            }:
                raise SchedulerError("batch_active", "无法确认运行中批次内该任务的状态", 409)
            return delete_artifacts()

    def clear_batch_records(self) -> dict[str, int]:
        """Remove historical batch state, retaining nodes, policies and dedupe events."""
        with self._lock, self._db:
            if self._batch_maintenance:
                raise SchedulerError("batch_maintenance", "batch artifact cleanup is still in progress", 409)
            active_batch = self._db.execute(
                "SELECT batch_id,state FROM batches WHERE state IN ('queued','running','stopping') LIMIT 1",
            ).fetchone()
            if active_batch:
                raise SchedulerError(
                    "active_batches", f"batch {active_batch['batch_id']} is {active_batch['state']}; stop it before clearing records", 409,
                )
            active_assignment = self._db.execute(
                "SELECT batch_id,execution_id FROM assignments WHERE state!='released' LIMIT 1",
            ).fetchone()
            if active_assignment:
                raise SchedulerError(
                    "active_executions", f"execution {active_assignment['execution_id']} has not released its workstation", 409,
                )
            batch_ids = [row[0] for row in self._db.execute("SELECT batch_id FROM batches").fetchall()]
            if not batch_ids:
                return {"batches": 0, "items": 0, "assignments": 0, "executions": 0, "manual_requests": 0}
            pending = self._db.execute(
                "SELECT command_id FROM commands WHERE state IN ('pending','delivered') "
                "AND json_extract(payload_json,'$.payload.batch_id') IN (SELECT batch_id FROM batches) LIMIT 1",
            ).fetchone()
            if pending:
                raise SchedulerError(
                    "pending_commands", f"command {pending['command_id']} is still pending; wait for node reconciliation", 409,
                )
            counts = {
                "batches": len(batch_ids),
                "items": self._db.execute("SELECT COUNT(*) FROM items").fetchone()[0],
                "assignments": self._db.execute("SELECT COUNT(*) FROM assignments").fetchone()[0],
                "executions": self._db.execute("SELECT COUNT(*) FROM executions").fetchone()[0],
                "manual_requests": self._db.execute("SELECT COUNT(*) FROM manual_requests").fetchone()[0],
            }
            self._db.execute("DELETE FROM manual_requests")
            self._db.execute("DELETE FROM executions")
            self._db.execute("DELETE FROM assignments")
            self._db.execute("DELETE FROM items")
            self._db.execute("DELETE FROM batches")
            self._db.execute("DELETE FROM commands WHERE state IN ('completed','cancelled')")
            return counts

    def retry_item(self, batch_id: str, item_id: str) -> dict[str, Any]:
        """Explicitly enqueue a failed item again without replacing its prior attempt."""
        with self._lock, self._db:
            self._require_batch_available(batch_id)
            batch = self._batch_row(batch_id)
            if batch["state"] not in {BatchState.COMPLETED.value, BatchState.FAILED.value,
                                      BatchState.QUEUED.value, BatchState.RUNNING.value,
                                      BatchState.STOPPED.value}:
                raise SchedulerError("invalid_state", f"cannot retry item in batch state {batch['state']}", 409)
            row = self._item_row(batch_id, item_id)
            item = json.loads(row["item_json"])
            if item["state"] not in {ItemState.FAILED.value, ItemState.EXCEPTION.value}:
                raise SchedulerError("item_not_retryable", "only a failed or exceptional item can be explicitly retried", 409)
            if int(item.get("attempt_number", 0)) >= MAX_ITEM_RETRIES + 1:
                raise SchedulerError("retry_limit_reached", "task has used all 3 retries", 409)
            active_attempt = self._db.execute(
                "SELECT 1 FROM assignments WHERE item_id=? AND state!='released' LIMIT 1", (item_id,),
            ).fetchone()
            if active_attempt:
                raise SchedulerError("execution_not_released", "execution must release its workstation before retry", 409)
            if batch["state"] == BatchState.STOPPED.value:
                available = self._db.execute(
                    "SELECT 1 FROM workstations w JOIN pools p USING(resource_pool_id) "
                    "JOIN nodes n ON n.node_id=w.node_id WHERE w.state='idle' "
                    "AND w.availability_reason IS NULL AND p.gpu_available=1 "
                    "AND p.memory_stable=1 AND n.state='online' LIMIT 1",
                ).fetchone()
                if not available:
                    raise SchedulerError(
                        "resource_unavailable",
                        "GPU/runtime 尚未恢复健康；确认仿真端在线后再重试失败任务",
                        409,
                    )
            item.update({
                "state": ItemState.QUEUED.value, "execution_id": None,
                "simulation_run_id": None, "workstation_id": None,
                "policy_instance_id": None, "policy_session_id": None,
                "started_at": None, "finished_at": None,
                "duration_seconds": None, "result": None, "blocked_reason": None,
                "last_error": None, "retry_pending": False,
            })
            self._save_item(item_id, item)
            if batch["state"] in {BatchState.COMPLETED.value, BatchState.FAILED.value,
                                   BatchState.STOPPED.value}:
                self._set_batch_state(batch_id, BatchState.QUEUED.value)
            self._dispatch_locked()
        self._notify_commands()
        return self.get_batch(batch_id)

    def cancel_batch(self, batch_id: str) -> dict[str, Any]:
        with self._lock, self._db:
            self._require_batch_available(batch_id)
            row = self._batch_row(batch_id)
            if row["state"] not in {BatchState.DRAFT.value, BatchState.QUEUED.value,
                                    BatchState.PAUSED.value}:
                raise SchedulerError("invalid_state", f"cannot cancel batch in {row['state']}", 409)
            active = self._db.execute(
                "SELECT 1 FROM assignments WHERE batch_id=? AND state!='released' LIMIT 1", (batch_id,),
            ).fetchone()
            if active:
                raise SchedulerError("active_executions", "stop and release active executions before cancellation", 409)
            items = self._db.execute("SELECT item_id,item_json FROM items WHERE batch_id=?", (batch_id,)).fetchall()
            for row_item in items:
                item = json.loads(row_item["item_json"])
                if item["state"] == ItemState.QUEUED.value:
                    item["state"] = ItemState.CANCELLED.value
                    item["blocked_reason"] = None
                    self._save_item(item["item_id"], item)
            self._set_batch_state(batch_id, BatchState.CANCELLED.value)
        return self.get_batch(batch_id)

    def request_assignment(self, batch_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        item_id = self._text(payload, "item_id")
        workstation_id = self._text(payload, "workstation_id")
        now = utc_now()
        with self._lock, self._db:
            self._require_batch_available(batch_id)
            batch = self._batch_row(batch_id)
            if batch["state"] not in {BatchState.DRAFT.value, BatchState.QUEUED.value}:
                raise SchedulerError("invalid_state", "manual assignment requires a queued batch", 409)
            config = json.loads(batch["config_json"])
            if config["allocation_mode"] != AllocationMode.MANUAL.value:
                raise SchedulerError("invalid_mode", "batch is not in manual allocation mode", 409)
            item_row = self._item_row(batch_id, item_id)
            if item_row["state"] != ItemState.QUEUED.value:
                raise SchedulerError("item_unavailable", "item is not queued", 409)
            station = self._db.execute("SELECT workstation_id FROM workstations WHERE workstation_id=?", (workstation_id,)).fetchone()
            if station is None:
                raise SchedulerError("workstation_not_found", f"unknown workstation: {workstation_id}", 404)
            request_id = _id("assign")
            self._db.execute("INSERT INTO manual_requests VALUES(?,?,?,?,?,?,NULL)", (
                request_id, batch_id, item_id, workstation_id, "pending", now,
            ))
            if batch["state"] != BatchState.DRAFT.value:
                self._dispatch_locked()
            request = self._db.execute("SELECT state,message FROM manual_requests WHERE request_id=?", (request_id,)).fetchone()
        self._notify_commands()
        return {"request_id": request_id, "batch_id": batch_id, "item_id": item_id,
                "workstation_id": workstation_id, "state": request["state"],
                "message": request["message"], "requested_at": now}

    def poll_commands(self, node_id: str, timeout_s: float = 20) -> list[dict[str, Any]]:
        deadline = time.monotonic() + max(0, timeout_s)
        with self._commands_changed:
            while True:
                self._require_node(node_id)
                self._dispatch_locked()
                rows = self._db.execute(
                    "SELECT * FROM commands WHERE node_id=? AND state IN ('pending','delivered') ORDER BY created_at "
                    f"LIMIT {MAX_COMMANDS_PER_POLL}",
                    (node_id,),
                ).fetchall()
                if rows:
                    self._db.executemany("UPDATE commands SET state='delivered' WHERE command_id=? AND state='pending'",
                                         [(row["command_id"],) for row in rows])
                    return [self._command_dict(row) for row in rows]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                self._commands_changed.wait(min(remaining, 1.0))

    def node_event(self, node_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        event_id = self._text(payload, "event_id")
        event_type = self._text(payload, "event_type")
        received_at = utc_now()
        with self._lock, self._db:
            self._require_node(node_id)
            prior = self._db.execute("SELECT event_id FROM events WHERE event_id=?", (event_id,)).fetchone()
            if prior:
                self._db.execute("UPDATE nodes SET observed_at=? WHERE node_id=?", (received_at, node_id))
                return {"accepted": True, "duplicate": True}
            self._db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (
                event_id, node_id, event_type, received_at, json.dumps(payload),
            ))
            if event_type == "command_accepted":
                command_id = self._text(payload, "command_id")
                command = self._db.execute("SELECT * FROM commands WHERE command_id=? AND node_id=?", (command_id, node_id)).fetchone()
                if command is None:
                    raise SchedulerError("command_not_found", "command does not belong to node", 404)
                command_payload = json.loads(command["payload_json"])["payload"]
                if payload.get("execution_id") != command_payload.get("execution_id"):
                    raise SchedulerError("identity_mismatch", "command and execution identities differ", 409)
                if benchmark_key(payload) != benchmark_key(command_payload):
                    raise SchedulerError("identity_mismatch", "command benchmark identity differs", 409)
                self._db.execute("UPDATE commands SET state='accepted',accepted_at=? WHERE command_id=? AND state IN ('pending','delivered')",
                                 (received_at, command_id))
                self._update_execution(node_id, command_payload, "accepted")
            elif event_type == "node_reconciled":
                self._apply_node_reconciliation(node_id, payload)
            elif event_type in {"execution_preparing", "scene_ready", "execution_started", "execution_progress", "resource_stable", "execution_finished", "execution_failed", "execution_stopped", "execution_released", "policy_session_bound", "result_registered", "result_artifact_retry", "artifacts_published", "videos_published", "result_artifact_publish_exhausted"}:
                self._apply_execution_event(node_id, event_type, payload, received_at)
            else:
                raise SchedulerError("unknown_event", f"unsupported event_type: {event_type}")
            self._dispatch_locked()
            self._db.execute("UPDATE nodes SET observed_at=? WHERE node_id=?", (received_at, node_id))
        self._notify_commands()
        return {"accepted": True, "duplicate": False}

    def _enqueue_reconciliation(self, node_id: str, assignments: list[sqlite3.Row]) -> None:
        pending = self._db.execute(
            "SELECT 1 FROM commands WHERE node_id=? AND command_type='reconcile_node' "
            "AND state IN ('pending','delivered') LIMIT 1", (node_id,),
        ).fetchone()
        if pending:
            return
        latest = self._db.execute(
            "SELECT created_at FROM commands WHERE node_id=? AND command_type='reconcile_node' "
            "ORDER BY created_at DESC LIMIT 1", (node_id,),
        ).fetchone()
        if latest:
            try:
                last_created = datetime.fromisoformat(latest["created_at"].replace("Z", "+00:00"))
                age = (datetime.now(timezone.utc) - last_created).total_seconds()
            except (TypeError, ValueError):
                age = RECONCILIATION_RETRY_INTERVAL_S
            if age < RECONCILIATION_RETRY_INTERVAL_S:
                return
        command_id = _id("cmd")
        now = utc_now()
        executions = [{
            **benchmark_identity(json.loads(row["data_json"])),
            "execution_id": row["execution_id"], "batch_id": row["batch_id"],
            "item_id": row["item_id"], "simulation_run_id": json.loads(row["data_json"])["simulation_run_id"],
            "workstation_id": row["workstation_id"], "resource_pool_id": row["resource_pool_id"],
        } for row in self._db.execute(
            "SELECT * FROM assignments WHERE node_id=? AND state='expired' ORDER BY execution_id", (node_id,),
        ).fetchall()]
        command = {
            "command_id": command_id, "command_type": "reconcile_node", "node_id": node_id,
            "created_at": now, "payload": {"executions": executions},
        }
        self._db.execute("INSERT INTO commands VALUES(?,?,?,'pending',?,NULL,?)", (
            command_id, node_id, "reconcile_node", now, json.dumps(command),
        ))
        self._commands_changed.notify_all()

    def _apply_node_reconciliation(self, node_id: str, payload: dict[str, Any]) -> None:
        command_id = self._text(payload, "command_id")
        command = self._db.execute(
            "SELECT * FROM commands WHERE command_id=? AND node_id=? AND command_type='reconcile_node' "
            "AND state IN ('delivered','accepted')", (command_id, node_id),
        ).fetchone()
        if command is None:
            raise SchedulerError("command_not_found", "reconciliation command is not active for this node", 404)
        command_payload = json.loads(command["payload_json"]).get("payload", {})
        command_executions = command_payload.get("executions")
        if not isinstance(command_executions, list):
            raise SchedulerError("invalid_reconciliation", "command executions must be an array")
        expected_ids = {
            self._text(execution, "execution_id")
            for execution in command_executions
            if isinstance(execution, dict)
        }
        if len(expected_ids) != len(command_executions):
            raise SchedulerError("invalid_reconciliation", "command has invalid or duplicate execution identities")
        expected_rows = []
        for execution_id in expected_ids:
            assignment = self._db.execute(
                "SELECT * FROM assignments WHERE execution_id=? AND node_id=?",
                (execution_id, node_id),
            ).fetchone()
            if assignment is not None:
                expected_rows.append(assignment)
        reports = payload.get("executions")
        if not isinstance(reports, list):
            raise SchedulerError("invalid_reconciliation", "executions must be an array")
        expected = {row["execution_id"]: row for row in expected_rows}
        received: set[str] = set()
        for report in reports:
            if not isinstance(report, dict):
                raise SchedulerError("invalid_reconciliation", "each execution report must be an object")
            execution_id = self._text(report, "execution_id")
            if execution_id not in expected_ids:
                stale = self._db.execute(
                    "SELECT state FROM assignments WHERE execution_id=? AND node_id=?",
                    (execution_id, node_id),
                ).fetchone()
                if stale is not None and stale["state"] == "released":
                    continue
                raise SchedulerError("identity_mismatch", f"execution is not awaiting reconciliation: {execution_id}", 409)
            if execution_id in received:
                raise SchedulerError("invalid_reconciliation", f"duplicate execution report: {execution_id}")
            received.add(execution_id)
            assignment = expected.get(execution_id)
            if assignment is None or assignment["state"] != "expired":
                # A normal lifecycle event may release an execution after this
                # reconciliation command was queued. Its delayed report is stale.
                continue
            try:
                if benchmark_key(report) != benchmark_key(json.loads(assignment["data_json"])):
                    raise ValueError("reconciliation benchmark does not match execution")
            except ValueError as exc:
                raise SchedulerError("identity_mismatch", str(exc), 409) from exc
            state = report.get("state")
            cleaned = report.get("cleaned", False)
            if state not in {"preparing", "scene_ready", "running", "succeeded", "failed", "exception", "absent", "unknown"}:
                raise SchedulerError("invalid_reconciliation", f"unsupported execution state: {state}")
            if not isinstance(cleaned, bool):
                raise SchedulerError("invalid_reconciliation", "cleaned must be boolean")
            item_row = self._item_row(assignment["batch_id"], assignment["item_id"])
            item = json.loads(item_row["item_json"])
            item_terminal = item["state"] in {
                ItemState.SUCCEEDED.value, ItemState.FAILED.value, ItemState.EXCEPTION.value,
            }
            if state in {"preparing", "scene_ready", "running"}:
                if item_terminal:
                    self._db.execute("UPDATE workstations SET state='error' WHERE workstation_id=?",
                                     (assignment["workstation_id"],))
                    continue
                item["state"] = state
                if report.get("started_at"):
                    item["started_at"] = report["started_at"]
                self._db.execute("UPDATE assignments SET state='accepted' WHERE execution_id=?", (execution_id,))
                self._db.execute("UPDATE executions SET state=?,started_at=COALESCE(started_at,?) WHERE execution_id=?",
                                 (state, item.get("started_at"), execution_id))
                self._db.execute("UPDATE workstations SET state=?,current_execution_id=? WHERE workstation_id=?",
                                 (state, execution_id, assignment["workstation_id"]))
            elif state in {"succeeded", "failed", "exception"}:
                result = report.get("result")
                if not isinstance(result, dict):
                    raise SchedulerError("invalid_reconciliation", "terminal report requires a result")
                if state == "exception":
                    if not isinstance(result.get("error"), dict):
                        raise SchedulerError("invalid_reconciliation", "exception report requires result.error")
                elif result.get("success") is not (state == "succeeded"):
                    raise SchedulerError("invalid_reconciliation", "terminal report requires a matching result.success")
                if item_terminal and item["state"] != state:
                    raise SchedulerError("terminal_conflict", "node result conflicts with persisted terminal result", 409)
                if not item_terminal:
                    item.update({"state": state, "result": result,
                                 "finished_at": report.get("finished_at") or utc_now(),
                                 "duration_seconds": report.get("duration_seconds")})
                    item["last_error"] = result.get("error") if state in {"failed", "exception"} else None
                    self._db.execute("UPDATE executions SET state=?,finished_at=?,duration_seconds=?,result_json=? WHERE execution_id=?",
                                     (state, item["finished_at"], item["duration_seconds"], json.dumps(result), execution_id))
                if cleaned:
                    self._release_reconciled_assignment(assignment)
                else:
                    self._db.execute("UPDATE workstations SET state='error' WHERE workstation_id=?", (assignment["workstation_id"],))
            elif state == "absent" and cleaned:
                batch_state = self._batch_row(assignment["batch_id"])["state"]
                if not item_terminal:
                    finished_at = utc_now()
                    item["state"] = (ItemState.STOPPED.value if batch_state == BatchState.STOPPING.value
                                     else ItemState.EXCEPTION.value)
                    item["finished_at"] = finished_at
                    item["duration_seconds"] = None
                    if item["state"] == ItemState.EXCEPTION.value:
                        error = {
                            "code": "execution_lost_after_node_disconnect",
                            "message": "节点恢复后确认仿真 execution 已不存在，需人工重试该任务",
                        }
                        item["last_error"] = error
                        item["result"] = {"success": False, "error": error}
                    self._db.execute(
                        "UPDATE executions SET state=?,finished_at=?,duration_seconds=NULL,result_json=? WHERE execution_id=?",
                        (item["state"], finished_at, json.dumps(item.get("result")) if item.get("result") else None,
                         execution_id),
                    )
                self._release_reconciled_assignment(assignment)
            else:
                # An unknown or not-yet-cleaned execution stays provisional;
                # a later heartbeat queues another authoritative reconciliation.
                self._db.execute("UPDATE workstations SET state='error' WHERE workstation_id=?", (assignment["workstation_id"],))
            if not (state in {"preparing", "scene_ready", "running"} and item_terminal):
                self._save_item(item["item_id"], item)

        if received != expected_ids:
            missing = sorted(expected_ids - received)
            raise SchedulerError("incomplete_reconciliation", f"missing execution reports: {', '.join(missing)}", 409)

        pools = payload.get("resource_pools", [])
        if not isinstance(pools, list):
            raise SchedulerError("invalid_reconciliation", "resource_pools must be an array")
        for resource in pools:
            pool_id = self._text(resource, "resource_pool_id")
            pool = self._db.execute("SELECT * FROM pools WHERE resource_pool_id=? AND node_id=?", (pool_id, node_id)).fetchone()
            if pool is None:
                raise SchedulerError("resource_pool_not_found", f"unknown resource pool: {pool_id}", 404)
            free = self._number(resource, "memory_free_mib")
            if free > pool["memory_total_mib"]:
                raise SchedulerError("invalid_resource", "memory_free_mib exceeds memory_total_mib")
            active = resource.get("active_execution_ids", [])
            if not isinstance(active, list) or any(not isinstance(value, str) for value in active):
                raise SchedulerError("invalid_resource", "active_execution_ids must be an array of strings")
            unresolved = self._db.execute(
                "SELECT 1 FROM assignments WHERE resource_pool_id=? AND state IN ('expired','error') LIMIT 1", (pool_id,),
            ).fetchone()
            stable = resource.get("memory_stable", False)
            if not isinstance(stable, bool):
                raise SchedulerError("invalid_resource", "memory_stable must be boolean")
            self._db.execute("UPDATE pools SET observed_at=?,memory_free_mib=?,memory_stable=?,active_json=?,"
                             "stabilizing_execution_id=NULL WHERE resource_pool_id=?",
                             (resource.get("observed_at") or utc_now(), free, int(stable and not unresolved),
                              json.dumps(sorted(set(active))), pool_id))
        self._db.execute("UPDATE commands SET state='completed',accepted_at=? WHERE command_id=? AND node_id=?",
                         (utc_now(), command_id, node_id))
        self._db.execute("UPDATE nodes SET state='online',observed_at=? WHERE node_id=?", (utc_now(), node_id))
        for batch_id in {row["batch_id"] for row in expected_rows}:
            self._finish_stopping_batch(batch_id)
            self._refresh_batch_state(batch_id)
        self._dispatch_locked()

    def _release_reconciled_assignment(self, assignment: sqlite3.Row) -> None:
        self._db.execute("UPDATE assignments SET state='released' WHERE execution_id=?", (assignment["execution_id"],))
        self._db.execute("UPDATE workstations SET state=CASE WHEN availability_reason IS NULL THEN 'idle' ELSE 'error' END,"
                         "current_execution_id=NULL WHERE workstation_id=? AND current_execution_id=?",
                         (assignment["workstation_id"], assignment["execution_id"]))

    def _apply_execution_event(self, node_id: str, event_type: str, payload: dict[str, Any], now: str) -> None:
        execution_id = self._text(payload, "execution_id")
        assignment = self._db.execute("SELECT * FROM assignments WHERE execution_id=?", (execution_id,)).fetchone()
        if assignment is None or assignment["node_id"] != node_id:
            raise SchedulerError("execution_not_found", "execution does not belong to node", 404)
        item_row = self._item_row(assignment["batch_id"], assignment["item_id"])
        item = json.loads(item_row["item_json"])
        assignment_identity = json.loads(assignment["data_json"])
        try:
            if benchmark_key(payload) != benchmark_key(assignment_identity):
                raise ValueError("event benchmark does not match execution")
        except ValueError as exc:
            raise SchedulerError("identity_mismatch", str(exc), 409) from exc
        identity_fields = (
            ("batch_id", assignment["batch_id"]),
            ("item_id", assignment["item_id"]),
            ("simulation_run_id", assignment_identity.get("simulation_run_id") or item["simulation_run_id"]),
            ("node_id", assignment["node_id"]),
            ("resource_pool_id", assignment["resource_pool_id"]),
            ("workstation_id", assignment["workstation_id"]),
        )
        for field, expected in identity_fields:
            if expected is not None and payload.get(field) != expected:
                raise SchedulerError("identity_mismatch", f"event {field} does not match execution", 409)
        late_terminal_event = (
            item.get("execution_id") == execution_id
            and event_type in {
                "execution_finished", "execution_failed", "execution_stopped", "execution_released",
                "result_registered", "result_artifact_retry", "artifacts_published",
                "videos_published", "result_artifact_publish_exhausted",
            }
        )
        if assignment["state"] in {"expired", "released"} and not late_terminal_event:
            # An interrupted/released attempt can still have lifecycle events in
            # the node's ordered outbox. Acknowledge them after checking its
            # stable identity so they cannot block the authoritative reconcile.
            return
        for field, expected in (
            ("process_id", assignment_identity.get("process_id")),
            ("gpu_id", assignment_identity.get("gpu_id")),
            ("policy_id", assignment_identity.get("policy_id")),
            ("policy_instance_id", assignment_identity.get("policy_instance_id")),
            ("policy_session_id", assignment_identity.get("policy_session_id")),
            ("config_version", assignment_identity.get("config_version")),
        ):
            if expected is not None and payload.get(field) != expected:
                raise SchedulerError("identity_mismatch", f"event {field} does not match execution", 409)
        if event_type in {"result_registered", "result_artifact_retry", "artifacts_published", "videos_published",
                          "result_artifact_publish_exhausted"} and item.get("execution_id") != execution_id:
            # Artifact transfer can outlive workstation release. Ignore an old
            # attempt's late status instead of applying it to a retried item.
            return
        pool = self._db.execute("SELECT * FROM pools WHERE resource_pool_id=?", (assignment["resource_pool_id"],)).fetchone()
        if event_type == "policy_session_bound":
            policy_instance_id = self._text(payload, "policy_instance_id")
            policy_session_id = self._text(payload, "policy_session_id")
            if payload.get("policy_id") != assignment_identity.get("policy_id"):
                raise SchedulerError("identity_mismatch", "policy session does not match assignment", 409)
            for field, value in (
                ("policy_instance_id", policy_instance_id), ("policy_session_id", policy_session_id),
                ("process_id", payload.get("process_id")), ("gpu_id", payload.get("gpu_id")),
            ):
                if value is None:
                    continue
                existing = assignment_identity.get(field)
                if existing is not None and existing != value:
                    raise SchedulerError("identity_mismatch", f"{field} is already bound to another value", 409)
                assignment_identity[field] = value
            item["policy_instance_id"] = policy_instance_id
            item["policy_session_id"] = policy_session_id
            if payload.get("process_id") is not None:
                item["process_id"] = payload["process_id"]
            if payload.get("gpu_id") is not None:
                item["gpu_id"] = payload["gpu_id"]
            self._db.execute("UPDATE assignments SET data_json=? WHERE execution_id=?",
                             (json.dumps(assignment_identity), execution_id))
            self._db.execute(
                "UPDATE executions SET policy_instance_id=?,policy_session_id=?,process_id=COALESCE(?,process_id),"
                "gpu_id=COALESCE(?,gpu_id) WHERE execution_id=?",
                (policy_instance_id, policy_session_id, payload.get("process_id"), payload.get("gpu_id"), execution_id),
            )
        elif event_type == "execution_preparing":
            if item["state"] == ItemState.ASSIGNED.value:
                item["state"] = ItemState.PREPARING.value
                self._db.execute("UPDATE executions SET state='preparing' WHERE execution_id=?", (execution_id,))
                self._db.execute("UPDATE workstations SET state='preparing' WHERE workstation_id=? AND current_execution_id=?",
                                 (assignment["workstation_id"], execution_id))
        elif event_type == "scene_ready":
            if item["state"] not in {ItemState.ASSIGNED.value, ItemState.PREPARING.value}:
                raise SchedulerError("invalid_transition", f"cannot mark scene ready for item in {item['state']}", 409)
            item["state"] = ItemState.SCENE_READY.value
            self._db.execute("UPDATE executions SET state='scene_ready' WHERE execution_id=?", (execution_id,))
        elif event_type == "execution_started":
            if item["state"] not in {ItemState.ASSIGNED.value, ItemState.PREPARING.value,
                                      ItemState.SCENE_READY.value}:
                raise SchedulerError("invalid_transition", f"cannot start item in {item['state']}", 409)
            item["state"] = ItemState.RUNNING.value
            item["started_at"] = payload.get("started_at") or now
            limit = payload.get("step_limit")
            item["step_limit"] = (limit if type(limit) is int and limit > 0 else
                                  _task_limit(item) if benchmark_key(item) != ("robodojo", "legacy") else None)
            if type(limit) is int and limit > 0:
                item["step_limit_source"] = "runtime"
            self._db.execute("UPDATE executions SET state='running',started_at=? WHERE execution_id=?",
                             (item["started_at"], execution_id))
            self._db.execute("UPDATE workstations SET state='running' WHERE workstation_id=? AND current_execution_id=?",
                             (assignment["workstation_id"], execution_id))
        elif event_type == "execution_progress":
            # The event has already passed the full execution and benchmark
            # identity checks. Delayed progress cannot resurrect a finished run.
            if item["state"] != ItemState.RUNNING.value or item.get("execution_id") != execution_id:
                return
            step = payload.get("sim_step", payload.get("step"))
            if type(step) is not int or step < 0:
                raise SchedulerError("invalid_progress", "progress step must be a nonnegative integer")
            previous = item.get("sim_step")
            if type(previous) is not int or step > previous:
                item.update(sim_step=step, sim_step_source="runtime", progress_updated_at=now)
                phase = payload.get("phase")
                if isinstance(phase, str) and phase:
                    item["progress_phase"] = phase[:120]
            # started_at and the authoritative step budget are intentionally
            # unchanged by progress messages.
        elif event_type == "resource_stable":
            if payload.get("resource_pool_id") != assignment["resource_pool_id"]:
                raise SchedulerError("identity_mismatch", "resource pool does not match assignment", 409)
            memory_free = payload.get("memory_free_mib")
            if isinstance(memory_free, bool) or not isinstance(memory_free, (int, float)) or memory_free < 0 or memory_free > pool["memory_total_mib"]:
                raise SchedulerError("invalid_resource", "resource_stable requires valid memory_free_mib")
            active = set(json.loads(pool["active_json"]))
            active.add(execution_id)
            mixed, barrier = self._mixed_resource_barrier(assignment["node_id"], assignment["resource_pool_id"],
                                                          confirmed=(execution_id,))
            self._db.execute("UPDATE pools SET observed_at=?,memory_free_mib=?,memory_stable=?,active_json=?,"
                             "stabilizing_execution_id=? WHERE resource_pool_id=?",
                             (payload.get("observed_at") or now, float(memory_free), int(not mixed or barrier is None),
                              json.dumps(sorted(active)), barrier, assignment["resource_pool_id"]))
        elif event_type == "result_registered":
            result_id = self._text(payload, "result_id")
            if result_id != assignment_identity.get("simulation_run_id"):
                raise SchedulerError("identity_mismatch", "result_id must match simulation_run_id", 409)
            item["result_id"] = result_id
            item["result_path"] = payload.get("record_path")
            item["report_path"] = payload.get("stored_report_path")
            item["artifact_status"] = "pending"
        elif event_type == "result_artifact_retry":
            item["artifact_status"] = "uploading"
            item["artifact_error"] = str(payload.get("message") or "")[:1000]
        elif event_type in {"artifacts_published", "result_artifact_publish_exhausted"}:
            item["artifact_status"] = payload.get("artifact_status") or "pending"
            item["artifact_error"] = str(payload.get("artifact_error") or payload.get("message") or "")[:1000]
        elif event_type == "videos_published":
            item["video_status"] = payload.get("video_status") or "pending"
            item["video_error"] = "; ".join(str(error) for error in payload.get("video_errors", []))[:1000]
            if item.get("result_id") and item["video_status"] != "none":
                item["video_manifest_id"] = item["result_id"]
        elif event_type == "execution_finished":
            if item["state"] not in {
                ItemState.RUNNING.value, ItemState.SCENE_READY.value,
                ItemState.PREPARING.value, ItemState.INTERRUPTED.value,
            }:
                raise SchedulerError("invalid_transition", f"cannot finish item in {item['state']}", 409)
            result = payload.get("result")
            if not isinstance(result, dict) or not isinstance(result.get("success"), bool):
                raise SchedulerError("invalid_result", "result.success boolean is required")
            resource_failure = None if result["success"] else _resource_failure(result)
            if resource_failure:
                category, message = resource_failure
                self._quarantine_resource_failure(pool, category, message, assignment["batch_id"])
                if category != "gpu_memory_exhausted":
                    self._pause_for_resource_failure(assignment["batch_id"], category, message)
                retry_pending = int(item.get("attempt_number", 0)) <= MAX_ITEM_RETRIES
                item["state"] = ItemState.QUEUED.value if retry_pending else ItemState.FAILED.value
                item["retry_pending"] = retry_pending
                item["last_error"] = {
                    "code": category, "message": message,
                    "retry_number": max(0, int(item.get("attempt_number", 1)) - 1),
                    "retry_limit": MAX_ITEM_RETRIES,
                }
            elif not result["success"] and self._retryable_start_failure(result):
                retry_pending = int(item.get("attempt_number", 0)) <= MAX_ITEM_RETRIES
                item["state"] = ItemState.QUEUED.value if retry_pending else ItemState.FAILED.value
                item["retry_pending"] = retry_pending
                item["last_error"] = {
                    **(result.get("error") or {}),
                    "retry_number": max(0, int(item.get("attempt_number", 1)) - 1),
                    "retry_limit": MAX_ITEM_RETRIES,
                }
            else:
                item["state"] = ItemState.SUCCEEDED.value if result["success"] else ItemState.FAILED.value
                item["retry_pending"] = False
                item["last_error"] = result.get("error") if not result["success"] else None
            item["finished_at"] = payload.get("finished_at") or now
            item["duration_seconds"] = payload.get("duration_seconds")
            item["result"] = result
            execution_state = ItemState.SUCCEEDED.value if result["success"] else ItemState.FAILED.value
            self._db.execute("UPDATE executions SET state=?,finished_at=?,duration_seconds=?,result_json=? WHERE execution_id=?",
                             (execution_state, item["finished_at"], item["duration_seconds"], json.dumps(result), execution_id))
        elif event_type == "execution_failed":
            if item["state"] not in {
                ItemState.ASSIGNED.value, ItemState.PREPARING.value, ItemState.SCENE_READY.value,
                ItemState.RUNNING.value, ItemState.INTERRUPTED.value,
            }:
                raise SchedulerError("invalid_transition", f"cannot fail item in {item['state']}", 409)
            result = payload.get("result")
            error = payload.get("error") or (result.get("error") if isinstance(result, dict) else None)
            if not isinstance(error, dict) or not error.get("code") or not error.get("message"):
                raise SchedulerError("invalid_result", "execution_failed requires an error code and message")
            if not isinstance(result, dict):
                result = {"success": False, "error": error}
            else:
                result["success"] = False
                result["error"] = error
            resource_failure = _resource_failure(result)
            if resource_failure:
                category, message = resource_failure
                self._quarantine_resource_failure(pool, category, message, assignment["batch_id"])
            item["state"] = ItemState.EXCEPTION.value
            item["retry_pending"] = False
            item["last_error"] = error
            item["finished_at"] = payload.get("finished_at") or now
            item["duration_seconds"] = payload.get("duration_seconds")
            item["result"] = result
            self._db.execute(
                "UPDATE executions SET state='exception',finished_at=?,duration_seconds=?,result_json=? WHERE execution_id=?",
                (item["finished_at"], item["duration_seconds"], json.dumps(result), execution_id),
            )
        elif event_type == "execution_stopped":
            if item["state"] not in {
                ItemState.SUCCEEDED.value, ItemState.FAILED.value, ItemState.EXCEPTION.value,
            }:
                item["state"] = ItemState.STOPPED.value
                item["finished_at"] = payload.get("finished_at") or now
                duration = payload.get("duration_seconds")
                if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration < 0:
                    duration = None
                item["duration_seconds"] = duration
                self._db.execute(
                    "UPDATE executions SET state='stopped',finished_at=?,duration_seconds=? WHERE execution_id=?",
                    (item["finished_at"], duration, execution_id),
                )
        elif event_type == "execution_released":
            if assignment["state"] == "released":
                return
            memory_free = payload.get("memory_free_mib")
            if isinstance(memory_free, bool) or not isinstance(memory_free, (int, float)) or memory_free < 0 or memory_free > pool["memory_total_mib"]:
                raise SchedulerError("invalid_resource", "execution_released requires valid memory_free_mib")
            if payload.get("resource_pool_id") != assignment["resource_pool_id"]:
                raise SchedulerError("identity_mismatch", "resource pool does not match assignment", 409)
            active = set(json.loads(pool["active_json"]))
            active.discard(execution_id)
            memory_stable = (
                item["state"] != ItemState.STOPPED.value
                and payload.get("final_state") != ItemState.STOPPED.value
            )
            mixed, barrier = self._mixed_resource_barrier(assignment["node_id"], assignment["resource_pool_id"],
                                                          excluded=(execution_id,))
            if mixed and barrier is not None:
                memory_stable = False
            self._db.execute("UPDATE pools SET observed_at=?,memory_free_mib=?,memory_stable=?,active_json=?,"
                             "stabilizing_execution_id=? WHERE resource_pool_id=?",
                             (payload.get("observed_at") or now, float(memory_free), int(memory_stable),
                              json.dumps(sorted(active)), barrier, assignment["resource_pool_id"]))
            self._db.execute("UPDATE workstations SET state=CASE WHEN availability_reason IS NULL THEN 'idle' ELSE 'error' END,"
                             "current_execution_id=NULL WHERE workstation_id=? AND current_execution_id=?",
                             (assignment["workstation_id"], execution_id))
            self._db.execute("UPDATE assignments SET state='released' WHERE execution_id=?", (execution_id,))
            request = self._db.execute("SELECT request_id FROM manual_requests WHERE item_id=? AND batch_id=? AND state='reserved'",
                                       (assignment["item_id"], assignment["batch_id"])).fetchone()
            if request:
                self._db.execute("UPDATE manual_requests SET state='completed' WHERE request_id=?", (request["request_id"],))
            batch_state = self._batch_row(assignment["batch_id"])["state"]
            if batch_state == BatchState.STOPPING.value and item["state"] not in {
                ItemState.SUCCEEDED.value, ItemState.FAILED.value, ItemState.EXCEPTION.value,
            }:
                item["state"] = ItemState.STOPPED.value
                item["finished_at"] = item.get("finished_at") or now
                self._db.execute(
                    "UPDATE executions SET state='stopped',finished_at=COALESCE(finished_at,?) WHERE execution_id=?",
                    (item["finished_at"], execution_id),
                )
        self._save_item(item_row["item_id"], item)
        if event_type == "execution_released":
            self._finish_stopping_batch(assignment["batch_id"])
        self._refresh_batch_state(assignment["batch_id"])

    def _update_execution(self, node_id: str, payload: dict[str, Any], stage: str) -> None:
        execution_id = payload.get("execution_id")
        if not execution_id:
            return
        assignment = self._db.execute("SELECT * FROM assignments WHERE execution_id=? AND node_id=?", (execution_id, node_id)).fetchone()
        if assignment is None:
            raise SchedulerError("execution_not_found", "command execution is missing", 404)
        self._db.execute("UPDATE assignments SET state=CASE WHEN state='reserved' THEN 'accepted' ELSE state END WHERE execution_id=?",
                         (execution_id,))
        self._db.execute("UPDATE executions SET state='accepted' WHERE execution_id=? AND state='reserved'", (execution_id,))

    def _quarantine_resource_failure(
        self, pool: sqlite3.Row, category: str, message: str, batch_id: str | None = None,
    ) -> None:
        pool_id = pool["resource_pool_id"]
        stations = self._db.execute(
            "SELECT workstation_id,availability_reason FROM workstations "
            "WHERE resource_pool_id=? ORDER BY workstation_id",
            (pool_id,),
        ).fetchall()
        default, overrides = self._workstation_limits()
        configured = overrides.get(pool_id, default)
        eligible = [row["workstation_id"] for row in stations
                    if self._workstation_index(row["workstation_id"]) <= configured
                    and row["availability_reason"] is None]
        if category == "gpu_memory_exhausted":
            blocked_count = min(1, max(0, len(eligible) - 1))
            blocked_ids = eligible[-blocked_count:] if blocked_count else []
            reason = "显存不足，暂时停用该工位"
            reserve = self.default_safety_reserve_mib
            if batch_id:
                batch_config = json.loads(self._batch_row(batch_id)["config_json"])
                reserve = max(reserve, float(batch_config.get("gpu_safety_reserve_mib", 0)))
            self._db.execute(
                "UPDATE pools SET degraded_slots=?,degraded_reason=?,healthy_samples=0,"
                "recovery_reserve_mib=MAX(recovery_reserve_mib,?) WHERE resource_pool_id=?",
                (int(pool["degraded_slots"]) + len(blocked_ids), f"显存不足：{message}", reserve, pool_id),
            )
        else:
            blocked_ids = eligible
            reason = f"GPU/NVML 不可用：{message}"
            self._db.execute(
                "UPDATE pools SET gpu_available=0,degraded_slots=0,degraded_reason=?,healthy_samples=0 "
                "WHERE resource_pool_id=?", (reason, pool_id),
            )
        for workstation_id in blocked_ids:
            self._db.execute(
                "UPDATE workstations SET availability_reason=?,state=CASE "
                "WHEN current_execution_id IS NULL THEN 'error' ELSE state END "
                "WHERE workstation_id=?", (reason, workstation_id),
            )

    def _pause_for_resource_failure(self, batch_id: str, category: str, message: str) -> None:
        batch = self._batch_row(batch_id)
        config = json.loads(batch["config_json"])
        config["pause_reason"] = {"code": category, "message": message}
        self._db.execute("UPDATE batches SET config_json=? WHERE batch_id=?",
                         (json.dumps(config), batch_id))
        if batch["state"] in {BatchState.QUEUED.value, BatchState.RUNNING.value}:
            self._set_batch_state(batch_id, BatchState.PAUSED.value)

    @staticmethod
    def _retryable_start_failure(result: dict[str, Any]) -> bool:
        error = result.get("error")
        return isinstance(error, dict) and error.get("code") == "execution_wave_error"

    def _dispatch_locked(self, *, reclaim_node: str | None = None) -> dict[str, Any] | None:
        batches = self._db.execute("SELECT * FROM batches WHERE state='queued' OR state='running' ORDER BY created_at").fetchall()
        # A wait owns no workstation or policy session. Drop the intent when a
        # batch is stopped/paused or its item has already found another GPU.
        default_limit, pool_limits = self._workstation_limits()
        for scene_key, item_id in list(self._scene_drains.items()):
            pool_id = scene_key.removeprefix("custom10:")
            pool = self._db.execute("SELECT p.gpu_available,n.state,n.observed_at FROM pools p "
                                    "JOIN nodes n ON n.node_id=p.node_id WHERE resource_pool_id=?", (pool_id,)).fetchone()
            if (not pool or not pool["gpu_available"] or pool["state"] != "online" or not self._fresh(pool["observed_at"])
                    or not pool_limits.get(pool_id, default_limit)
                    or not self._db.execute("SELECT 1 FROM items i JOIN batches b USING(batch_id) "
                                    "WHERE i.item_id=? AND i.state='queued' AND b.state IN ('queued','running')",
                                    (item_id,)).fetchone()):
                del self._scene_drains[scene_key]
        opening_pools = set()
        drain_requests = {}
        reclaimable = {}
        wave_commands: dict[tuple, list[str]] = {}
        commands_created = False
        for batch in batches:
            config = json.loads(batch["config_json"])
            batch_id = batch["batch_id"]
            while True:
                blocked_workers = {}
                selection = self._next_candidate(batch_id, config["allocation_mode"], opening_pools, drain_requests,
                                                 reclaim_node, blocked_workers)
                if selection is None:
                    # Only consider eviction for demand still unsatisfied after normal placement.
                    reclaimable.update(blocked_workers)
                    # Also reconcile batches persisted by older schedulers with
                    # stopped items but a queued batch state. No new execution
                    # event will arrive to make those batches resumable.
                    self._refresh_batch_state(batch_id)
                    break
                item_row, station, pool = selection
                item = json.loads(item_row["item_json"])
                execution_id = _id("exec")
                run_id = _id("sim")
                assignment_id = _id("assignment")
                node_id = station["node_id"]
                now = utc_now()
                item.update({
                    "state": ItemState.ASSIGNED.value,
                    "attempt_number": item["attempt_number"] + 1,
                    "execution_id": execution_id,
                    "simulation_run_id": run_id,
                    "node_id": node_id,
                    "resource_pool_id": pool["resource_pool_id"],
                    "workstation_id": station["workstation_id"],
                    "process_id": station["process_id"],
                    "gpu_id": pool["gpu_id"],
                    "policy_id": config["policy_id"],
                    "policy_instance_id": None,
                    "policy_session_id": None,
                    "step_limit": (_task_limit(item) if benchmark_key(config) != ("robodojo", "legacy") else None),
                    "sim_step": None, "sim_step_source": None, "progress_phase": None, "progress_updated_at": None,
                    "started_at": None, "finished_at": None, "duration_seconds": None,
                    "result": None, "blocked_reason": None, "retry_pending": False,
                    "last_error": None,
                })
                assignment = {
                    "assignment_id": assignment_id, "batch_id": batch_id, "item_id": item["item_id"],
                    **benchmark_identity(config),
                    "execution_id": execution_id, "simulation_run_id": run_id, "node_id": node_id,
                    "workstation_id": station["workstation_id"], "resource_pool_id": pool["resource_pool_id"],
                    "process_id": station["process_id"], "gpu_id": pool["gpu_id"],
                    "policy_id": config["policy_id"],
                    "policy_instance_id": None, "policy_session_id": None,
                    "config_version": config["config_version"],
                    "state": "reserved", "reserved_at": now,
                }
                command_id = _id("cmd")
                command_payload = {
                    "command_id": command_id, "command_type": "start_execution", "node_id": node_id,
                    "created_at": now, "payload": {
                        "batch_id": batch_id, "item_id": item["item_id"], "task_name": item["task_name"],
                        **benchmark_identity(config),
                        "seed": item["seed"], "execution_id": execution_id, "simulation_run_id": run_id,
                        "workstation_id": station["workstation_id"], "resource_pool_id": pool["resource_pool_id"],
                        "node_id": node_id, "process_id": station["process_id"], "gpu_id": pool["gpu_id"],
                        "policy_id": config["policy_id"], "policy_instance_id": None,
                        "policy_session_id": None, "attempt_number": item["attempt_number"],
                        "config_version": config["config_version"],
                    },
                }
                if "layout_id" in item:
                    command_payload["payload"]["layout_id"] = item["layout_id"]
                runtime = execution_runtime(json.loads(station["node_metadata"] or "{}").get("runtime"), config)
                independent_mixed_worker = (runtime.get("mixed_benchmark_slots") is True
                                            and runtime.get("worker_per_execution") is True)
                if independent_mixed_worker:
                    command_payload["payload"]["target_wave_size"] = 1
                self._save_item(item_row["item_id"], item)
                self._db.execute("UPDATE workstations SET state='reserved',current_execution_id=? WHERE workstation_id=? AND state='idle'",
                                 (execution_id, station["workstation_id"]))
                self._db.execute("UPDATE pools SET memory_stable=0,stabilizing_execution_id=? WHERE resource_pool_id=?",
                                 (execution_id, pool["resource_pool_id"]))
                self._db.execute("INSERT INTO assignments VALUES(?,?,?,?,?,?,?,?,?)", (
                    assignment_id, execution_id, batch_id, item["item_id"], node_id,
                    station["workstation_id"], pool["resource_pool_id"], "reserved", json.dumps(assignment),
                ))
                self._db.execute(
                    "INSERT INTO executions(execution_id,batch_id,item_id,attempt_number,simulation_run_id,"
                    "workstation_id,state,policy_id,policy_instance_id,policy_session_id,node_id,resource_pool_id,"
                    "process_id,gpu_id,config_version,benchmark_id,benchmark_version) VALUES(?,?,?,?,?,?,'reserved',?,?,?,?,?,?,?,?,?,?)",
                    (execution_id, batch_id, item["item_id"], item["attempt_number"], run_id,
                     station["workstation_id"], config["policy_id"], None, None, node_id,
                     pool["resource_pool_id"], station["process_id"], pool["gpu_id"], config["config_version"], *benchmark_key(config)),
                )
                self._db.execute("INSERT INTO commands VALUES(?,?,?,'pending',?,NULL,?)", (
                    command_id, node_id, "start_execution", now, json.dumps(command_payload),
                ))
                commands_created = True
                if not independent_mixed_worker:
                    wave_key = (*benchmark_key(config), batch_id, node_id, pool["resource_pool_id"], config["policy_id"])
                    wave_commands.setdefault(wave_key, []).append(command_id)
                self._set_batch_state(batch_id, BatchState.RUNNING.value)
        # Let already queued, compatible work fill free slots across all batches
        # in this pass. Then protect one GPU from new arrivals so a swap can finish.
        for item_id, (pool_id, pinned) in drain_requests.items():
            if not any(k.startswith("custom10:") == pool_id.startswith("custom10:") for k in self._scene_drains) or pinned:
                self._scene_drains.setdefault(pool_id, item_id)
        for command_ids in wave_commands.values():
            target_size = len(command_ids)
            for command_id in command_ids:
                row = self._db.execute(
                    "SELECT payload_json FROM commands WHERE command_id=? AND state='pending'", (command_id,),
                ).fetchone()
                if row is None:
                    continue
                envelope = json.loads(row[0])
                envelope["payload"]["target_wave_size"] = target_size
                self._db.execute(
                    "UPDATE commands SET payload_json=? WHERE command_id=? AND state='pending'",
                    (json.dumps(envelope), command_id),
                )
        # Empty long polls also run dispatch. Notifying without new work makes
        # concurrent pollers wake each other continuously while holding the
        # scheduler lock, starving heartbeat and console requests.
        if commands_created:
            self._commands_changed.notify_all()
        if reclaim_node and reclaimable:
            return self._idle_reclaim_hint(reclaim_node, reclaimable)
        return None

    def _idle_reclaim_hint(self, node_id, reclaimable):
        # Give the last GPU time to report stable memory and take queued work
        # before evicting another scene. A lost response must not block retries.
        now = time.monotonic()
        previous, sent = self._last_reclaim.get(node_id, (None, 0))
        if previous and now - sent < 30:
            row = self._db.execute("SELECT memory_stable FROM pools WHERE resource_pool_id=?",
                                   (previous,)).fetchone()
            if row and not row["memory_stable"]:
                return None
            reclaimable.pop(previous, None)
        for pool_id, hint in reclaimable.items():
            occupied = self._db.execute(
                "SELECT 1 FROM assignments WHERE resource_pool_id=? AND state!='released' "
                "UNION ALL SELECT 1 FROM workstations WHERE resource_pool_id=? "
                "AND (state!='idle' OR current_execution_id IS NOT NULL) LIMIT 1", (pool_id, pool_id),
            ).fetchone()
            if occupied:
                state = self._db.execute("SELECT p.active_json,n.metadata_json FROM pools p JOIN nodes n USING(node_id) "
                                         "WHERE p.resource_pool_id=?", (pool_id,)).fetchone()
                runtime = json.loads(state["metadata_json"] or "{}").get("runtime") or {}
                assignments = self._db.execute("SELECT data_json FROM assignments WHERE resource_pool_id=? AND state!='released'",
                                                (pool_id,)).fetchall()
                observed = set(json.loads(state["active_json"] or "[]"))
                if not _mixed_legacy_idle(runtime, assignments, observed):
                    continue
                known = {json.loads(assignment["data_json"])["execution_id"] for assignment in assignments}
                if any(row[0] not in known for row in self._db.execute(
                        "SELECT current_execution_id FROM workstations WHERE resource_pool_id=? "
                        "AND (state!='idle' OR current_execution_id IS NOT NULL)", (pool_id,))):
                    continue
            self._db.execute("UPDATE pools SET memory_stable=0 WHERE resource_pool_id=?", (pool_id,))
            self._last_reclaim[node_id] = (pool_id, now)
            return hint
        return None

    def _next_candidate(self, batch_id: str, mode: str, opening_pools, drain_requests,
                        reclaim_node=None, blocked_workers=None):
        if mode == AllocationMode.AUTO.value:
            items = self._db.execute("SELECT * FROM items WHERE batch_id=? AND state='queued' ORDER BY ordinal", (batch_id,)).fetchall()
            requests = None
        else:
            requests = self._db.execute("SELECT * FROM manual_requests WHERE batch_id=? AND state='pending' ORDER BY requested_at LIMIT 1", (batch_id,)).fetchall()
            items = [self._item_row(batch_id, requests[0]["item_id"])] if requests else []
        if not items:
            return None
        request = requests[0] if requests else None
        requested_station = request["workstation_id"] if request else None
        config = json.loads(self._batch_row(batch_id)["config_json"])
        # Keep layouts together even when the submitted plan interleaves tasks.
        # Use the original task order so placing one item cannot reorder its peers.
        values = {row["item_id"]: json.loads(row["item_json"]) for row in items}
        task_order = {}
        for entry in config.get("task_plan", ()):
            task_order.setdefault(entry["task_name"], len(task_order))
        items.sort(key=lambda row: task_order.get(values[row["item_id"]]["task_name"], len(task_order)))
        queued_layouts = {}
        for row in items:
            value = values[row["item_id"]]
            queued_layouts.setdefault(value["task_name"], []).append(_layout_name(value))
        rows = self._db.execute(
            "SELECT w.*,p.resource_pool_id,p.gpu_id,p.observed_at,p.memory_total_mib,p.memory_free_mib,"
            "p.memory_stable,p.active_json,p.stabilizing_execution_id,p.gpu_available,p.degraded_slots,"
            "n.state AS node_state,n.observed_at AS node_observed,n.metadata_json AS node_metadata "
            "FROM workstations w JOIN pools p USING(resource_pool_id) JOIN nodes n ON n.node_id=w.node_id "
            "WHERE w.state='idle' AND w.availability_reason IS NULL AND p.gpu_available=1 "
            "AND n.state='online' ORDER BY w.workstation_id"
        ).fetchall()
        default, overrides = self._workstation_limits()
        rows = [row for row in rows if self._workstation_index(row["workstation_id"])
                <= overrides.get(row["resource_pool_id"], default)]
        blocker = "no_online_workstation"
        if rows:
            blocker = "no_stable_resource_pool"
        if requested_station:
            station_row = self._db.execute(
                "SELECT w.state,w.availability_reason,p.memory_free_mib,p.memory_stable,p.observed_at,"
                "p.stabilizing_execution_id,p.gpu_available,"
                "n.state AS node_state,n.observed_at AS node_observed FROM workstations w "
                "JOIN pools p USING(resource_pool_id) JOIN nodes n ON n.node_id=w.node_id "
                "WHERE w.workstation_id=?", (requested_station,),
            ).fetchone()
            if station_row is None:
                blocker = "requested_workstation_missing"
            elif station_row["availability_reason"]:
                blocker = station_row["availability_reason"]
            elif station_row["state"] != "idle":
                blocker = "requested_workstation_busy"
            elif not station_row["gpu_available"]:
                blocker = "gpu_unavailable"
            elif station_row["node_state"] != "online" or not self._fresh(station_row["node_observed"]):
                blocker = "requested_node_offline"
            elif not self._fresh(station_row["observed_at"]):
                blocker = "resource_sample_stale"
            elif not station_row["memory_stable"] or station_row["stabilizing_execution_id"]:
                blocker = "resource_stabilizing"
            elif station_row["memory_free_mib"] < config["gpu_safety_reserve_mib"]:
                blocker = "gpu_safety_reserve"
        elif rows and all(row["memory_stable"] and not row["stabilizing_execution_id"]
                          and row["memory_free_mib"] < config["gpu_safety_reserve_mib"] for row in rows):
            blocker = "gpu_safety_reserve"
        candidates = []
        free_slots = {}
        pool_tasks = {}
        pool_items = {}
        pool_assignments = {}
        pool_profiles = {}
        node_runtimes = {}
        custom_assignments = {}
        for station in rows:
            if requested_station and station["workstation_id"] != requested_station:
                continue
            if not self._fresh(station["node_observed"]) or not self._fresh(station["observed_at"]):
                continue
            pool_id = station["resource_pool_id"]
            if station["node_id"] not in node_runtimes:
                node_runtimes[station["node_id"]] = json.loads(station["node_metadata"] or "{}").get("runtime") or {}
            runtime = execution_runtime(node_runtimes[station["node_id"]], config)
            mixed = runtime.get("mixed_benchmark_slots") is True
            if (benchmark_key(config)[0] == "custom10" or benchmark_key(config) == BEYOND) and runtime.get("custom_memory"):
                node_id = station["node_id"]
                if node_id not in custom_assignments:
                    custom_assignments[node_id] = self._db.execute(
                        "SELECT a.execution_id,a.resource_pool_id FROM assignments a "
                        "JOIN executions e ON e.execution_id=a.execution_id "
                        "WHERE a.node_id=? AND a.state!='released' AND e.benchmark_id IN ('custom10', ?)",
                        (node_id, BEYOND[0]),
                    ).fetchall()
                reason = _custom_ram_blocker(runtime["custom_memory"], custom_assignments[node_id], pool_id)
                if reason:
                    blocker = reason
                    continue
            if pool_id not in pool_assignments:
                pool_assignments[pool_id] = self._db.execute(
                    "SELECT a.state,a.batch_id,a.data_json,i.item_json FROM assignments a "
                    "JOIN items i ON i.item_id=a.item_id "
                    "WHERE a.resource_pool_id=? AND a.state!='released' ORDER BY a.rowid", (pool_id,),
                ).fetchall()
                pool_items[pool_id] = [json.loads(a["item_json"]) for a in pool_assignments[pool_id]
                                       if not mixed or benchmark_key(json.loads(a["item_json"])) == benchmark_key(config)]
                pool_tasks[pool_id] = {item["task_name"] for item in pool_items[pool_id]}
            active_assignments = [assignment for assignment in pool_assignments[pool_id]
                                  if not mixed or benchmark_key(json.loads(assignment["item_json"])) == benchmark_key(config)]
            active_execution_ids = set(json.loads(station["active_json"] or "[]"))
            legacy_idle = _mixed_legacy_idle(runtime, pool_assignments[pool_id], active_execution_ids)
            pending_groups = set()
            for assignment in active_assignments:
                assignment_data = json.loads(assignment["data_json"])
                if assignment_data.get("execution_id") in active_execution_ids:
                    continue
                active_item = json.loads(assignment["item_json"])
                pending_groups.add((active_item.get("task_name"), int(active_item.get("seed", 0))))
            resident = runtime.get("resident_stations") is True
            per_execution = runtime.get("worker_per_execution") is True
            if per_execution:
                # Each independent container consumes a startup footprint, even
                # when several executions share task/seed and are dispatched together.
                pending_groups = {json.loads(assignment["data_json"])["execution_id"]
                                  for assignment in active_assignments
                                  if json.loads(assignment["data_json"])["execution_id"] not in active_execution_ids}
            if resident and pool_id not in pool_profiles:
                # Include reservations made earlier in this dispatch, before the
                # next heartbeat can advertise the worker's actual scene.
                pool_profiles[pool_id] = {_task_profile(item) for item in pool_items[pool_id]}
            pending_wave = False
            if active_assignments:
                station_capacity = self._db.execute(
                    "SELECT COUNT(*) FROM workstations WHERE resource_pool_id=? AND availability_reason IS NULL",
                    (station["resource_pool_id"],),
                ).fetchone()[0]
                effective_capacity = min(overrides.get(station["resource_pool_id"], default), station_capacity)
                pending_wave = (
                    all(assignment["state"] == "reserved"
                        and assignment["batch_id"] == batch_id
                        and json.loads(assignment["data_json"]).get("policy_id") == config["policy_id"]
                        for assignment in active_assignments)
                    and len(active_assignments) < effective_capacity
                )
                if resident:
                    pending_wave = len(active_assignments) < effective_capacity
                if not pending_wave and not per_execution:
                    continue
            # A single dispatch may reserve both backends before either worker
            # is observed. The aggregate startup budget below covers that window;
            # accepted/preparing workers still require a stable memory sample.
            pending_mixed_wave = mixed and bool(pool_assignments[pool_id]) and all(
                assignment["state"] == "reserved"
                and json.loads(assignment["data_json"])["execution_id"] not in active_execution_ids
                for assignment in pool_assignments[pool_id])
            if mixed and any(assignment["state"] != "reserved"
                             and json.loads(assignment["data_json"]).get("resources_stable") is not True
                             and benchmark_key(json.loads(assignment["item_json"])) != benchmark_key(config)
                             for assignment in pool_assignments[pool_id]):
                pending_wave = False
                pending_mixed_wave = False
            if (not station["memory_stable"] or station["stabilizing_execution_id"]) and not (pending_wave or pending_mixed_wave):
                continue
            if station["memory_free_mib"] < config["gpu_safety_reserve_mib"]:
                blocker = "gpu_safety_reserve"
                if (station["node_id"] == reclaim_node and pool_id in runtime.get("warm_worker_pools", [])
                        and ((not pool_assignments[pool_id] and not active_execution_ids) or legacy_idle)):
                    world = runtime.get("scene_routing", {}).get(pool_id, {})
                    generation = world.get("generation")
                    if generation and world.get("phase") == "ready":
                        blocked_workers[pool_id] = {
                            "resource_pool_id": pool_id, "generation": generation,
                            "reserve_mib": config["gpu_safety_reserve_mib"],
                        }
                continue
            cohort_execution_ids = {json.loads(assignment["data_json"])["execution_id"] for assignment in active_assignments}
            busy = max(len(active_assignments), len(active_execution_ids & cohort_execution_ids)
                       if mixed else len(active_execution_ids))
            candidates.append((station, runtime, pending_groups, busy))
            free_slots.setdefault(pool_id, []).append(station["workstation_id"])

        # Fill an existing group with the smallest worst-case step-limit gap.
        # Unknown limits fall back to plan order and never block admission.
        step_limits = {
            pool: [limit for item in active if (limit := _task_limit(item)) is not None]
            for pool, active in pool_items.items()
        }
        profile_demand = {}
        if pool_profiles:
            for name, pending in queued_layouts.items():
                profile = _task_profile({**benchmark_identity(config), "task_name": name})
                profile_demand[profile] = profile_demand.get(profile, 0) + len(pending)
        selected = None
        considered = set()
        for item in items:
            item_value = values[item["item_id"]]
            task = item_value["task_name"]
            if task in considered:
                continue
            limit = _task_limit(item_value)
            profile = _task_profile(item_value) if pool_profiles else None
            seed = item_value.get("seed", 0)
            layout = _layout_name(item_value)
            layouts = queued_layouts[task]
            best = None
            wait = []
            reason = blocker
            for station, runtime, pending_groups, busy in candidates:
                pool_id = station["resource_pool_id"]
                if not supports_execution(runtime, station["workstation_id"], config, task):
                    reason = "benchmark_not_supported"
                    continue
                if runtime.get("mixed_benchmark_slots") is not True and any(
                        benchmark_key(active) != benchmark_key(config) for active in pool_items[pool_id]):
                    reason = "benchmark_pool_in_use"
                    continue
                resident = runtime.get("resident_stations") is True
                if runtime.get("mixed_benchmark_slots") is True:
                    startups = _mixed_startup_count(node_runtimes[station["node_id"]], pool_id,
                                                     pool_assignments[pool_id], item_value)
                elif resident:
                    startups = int(pool_id not in runtime.get("warm_worker_pools", []))
                elif runtime.get("worker_per_execution") is True:
                    startups = len(pending_groups) + 1
                else:
                    startups = len(pending_groups) + int((task, seed) not in pending_groups)
                if station["memory_free_mib"] - startups * GPU_STARTUP_BUDGET_MIB < config["gpu_safety_reserve_mib"]:
                    reason = "gpu_safety_reserve"
                    # A different benchmark's idle warm scene may be the reason
                    # a fresh container cannot fit. Reclaim only that idle scene,
                    # then wait for measured free memory before assigning work.
                    if (station["node_id"] == reclaim_node and pool_id in runtime.get("warm_worker_pools", [])
                            and ((not pool_assignments[pool_id] and not json.loads(station["active_json"] or "[]"))
                                 or _mixed_legacy_idle(runtime, pool_assignments[pool_id],
                                                       set(json.loads(station["active_json"] or "[]"))))):
                        world = runtime.get("scene_routing", {}).get(pool_id, {})
                        if world.get("generation") and world.get("phase") == "ready":
                            blocked_workers[pool_id] = {
                                "resource_pool_id": pool_id, "generation": world["generation"],
                                "reserve_mib": config["gpu_safety_reserve_mib"],
                            }
                    continue
                custom_shared = (benchmark_key(config)[0] == "custom10"
                                 and (runtime.get("custom_memory") or {}).get("shared"))
                # Legacy and custom scenes on the same physical GPU drain independently.
                scene_key = "custom10:" + pool_id if custom_shared else pool_id
                if resident and pool_profiles[pool_id] - {profile}:
                    wait.append((busy, scene_key))
                    reason = "waiting_for_scene_drain"
                    continue
                # Prefer a GPU that fits the group. A single compatible live
                # slot cannot take its neighbours unless they also match.
                fit = min(len(layouts), len(free_slots[pool_id]))
                rank = 1 if scene_key in opening_pools else 2
                if custom_shared:
                    # A custom scene has interchangeable slots. Group compatible
                    # jobs during dispatch. Later only refill a matching layout.
                    solvers = runtime.get("custom_solver_profiles", {})
                    incompatible = any(solvers.get(active["task_name"], active["task_name"]) != solvers.get(task, task)
                                       for active in pool_items[pool_id])
                    owner = self._scene_drains.get(scene_key)
                    if incompatible or (owner and owner != item["item_id"]):
                        if incompatible and not owner:
                            wait.append((busy, scene_key))
                        reason = "waiting_for_scene_drain"
                        continue
                    world = runtime.get("custom_scene_routing", {}).get(pool_id, {})
                    matching = list(world.get("layouts", [])).count(layout)
                    matching -= sum(_layout_name(active) == layout for active in pool_items[pool_id])
                    if scene_key not in opening_pools:
                        if world.get("phase") == "ready" and matching > 0:
                            rank = 0
                            fit = min(fit, matching)
                        elif busy or world.get("phase") == "draining":
                            wait.append((busy, scene_key))
                            reason = "waiting_for_scene_drain"
                            continue
                elif resident and "scene_routing" in runtime:
                    owner = self._scene_drains.get(pool_id)
                    if owner and owner != item["item_id"]:
                        reason = "waiting_for_scene_drain"
                        continue
                    world = runtime["scene_routing"].get(pool_id, {})
                    key = world.get("slots", {}).get(station["workstation_id"])
                    capacity = overrides.get(pool_id, default)
                    if (pool_id not in opening_pools and world.get("phase") == "ready" and world.get("capacity") == capacity and key
                            and layout in world.get("layouts", {}).get(key, ())):
                        rank = 0
                        fit = _reusable_group_size(world, free_slots[pool_id], station["workstation_id"], layout, layouts)
                    elif pool_id not in opening_pools and (busy or world.get("phase") == "draining"):
                        wait.append((busy, pool_id))
                        reason = "waiting_for_scene_drain"
                        continue
                # Finish filling the selected card before overflowing a large
                # task. For a new task, avoid splitting a pair across cards.
                gap = (max(abs(limit - other) for other in step_limits[pool_id])
                       if limit is not None and step_limits[pool_id] else float("inf"))
                # A rare hardware/render profile should not occupy a large
                # empty card when a smaller one can run its entire queue.
                unused = max(0, len(free_slots[pool_id]) - profile_demand[profile]) if resident else 0
                priority = (task not in pool_tasks[pool_id], -fit, gap, rank, unused)
                if custom_shared:
                    # Reuse matching scenes first, then group the same task.
                    # Spread distinct tasks to idle cards before mixing jobs.
                    priority = (rank != 0, task not in pool_tasks[pool_id], bool(busy), -fit, gap)
                if best is None or priority < best[0]:
                    best = (priority, station, busy, scene_key if resident and "scene_routing" in runtime else None,
                            rank, gap, task not in pool_tasks[pool_id] and not (custom_shared and rank == 0))
            if best is None:
                # Reserve one draining GPU, leaving other cards open for compatible work.
                if wait:
                    drain_requests[item["item_id"]] = min(wait)[1], requested_station is not None
                if item_value.get("blocked_reason") != reason:
                    item_value["blocked_reason"] = reason
                    self._save_item(item_value["item_id"], item_value)
                if request:
                    self._db.execute("UPDATE manual_requests SET message=? WHERE request_id=? AND state='pending'",
                                     (reason, request["request_id"]))
                continue
            _, station, busy, routing, rank, gap, different = best
            considered.add(task)
            order = (different, gap)
            if selected is None or order < selected[0]:
                selected = order, item, station, busy, routing, rank
            if not different or not any(pool_tasks.values()):
                break
        if selected is None:
            return None
        _, item, station, busy, routing, rank = selected
        item_value = values[item["item_id"]]
        drain_requests.pop(item["item_id"], None)
        self._scene_drains = {pool: owner for pool, owner in self._scene_drains.items() if owner != item["item_id"]}
        if routing and rank != 0 and not busy:
            opening_pools.add(routing)
        if request:
            self._db.execute("UPDATE manual_requests SET state='reserved',message=NULL WHERE request_id=?", (request["request_id"],))
        if item_value.get("blocked_reason") is not None:
            item_value["blocked_reason"] = None
            self._save_item(item_value["item_id"], item_value)
        return item, station, station

    @staticmethod
    def _workstation_index(workstation_id: str) -> int:
        match = re.search(r"-ws-(\d+)$", workstation_id)
        return int(match.group(1)) if match else 1

    def _fresh(self, timestamp: str) -> bool:
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except (AttributeError, ValueError):
            return False
        return time.time() - parsed.astimezone(timezone.utc).timestamp() <= self.node_timeout_s

    def execution_step_limit(self, identity):
        if not isinstance(identity, dict) or not all(isinstance(identity.get(k), str) and identity[k]
                for k in ("batch_id", "item_id", "execution_id", "simulation_run_id")):
            return None
        with self._lock:
            row = self._db.execute("SELECT item_json FROM items WHERE batch_id=? AND item_id=?",
                                   (identity["batch_id"], identity["item_id"])).fetchone()
            if row:
                item = json.loads(row["item_json"])
                if all(item.get(k) == identity[k] for k in ("execution_id", "simulation_run_id")):
                    try:
                        if benchmark_key(identity) != benchmark_key(item):
                            raise ValueError("result benchmark does not match execution")
                    except ValueError as exc:
                        raise SchedulerError("identity_mismatch", str(exc), 409) from exc
                    return item.get("step_limit")
        return None

    def get_batch(self, batch_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._batch_row(batch_id)
            items = [json.loads(item["item_json"]) for item in self._db.execute(
                "SELECT item_json FROM items WHERE batch_id=? ORDER BY ordinal", (batch_id,),
            ).fetchall()]
            now = datetime.now(timezone.utc)
            for item in items:
                item.update(benchmark_identity(item))
                if item.get("state") == ItemState.RUNNING.value and item.get("started_at"):
                    try:
                        started = datetime.fromisoformat(item["started_at"].replace("Z", "+00:00"))
                        item["duration_seconds"] = max(
                            0.0, (now - started.astimezone(timezone.utc)).total_seconds(),
                        )
                    except (AttributeError, TypeError, ValueError):
                        pass
                item["attempts"] = [dict(attempt) for attempt in self._db.execute(
                    "SELECT execution_id,attempt_number,simulation_run_id,node_id,resource_pool_id,workstation_id,"
                    "process_id,gpu_id,policy_id,policy_instance_id,policy_session_id,config_version,benchmark_id,benchmark_version,state,"
                    "started_at,finished_at,duration_seconds,result_json "
                    "FROM executions WHERE item_id=? ORDER BY attempt_number",
                    (item["item_id"],),
                ).fetchall()]
                for attempt in item["attempts"]:
                    if attempt["result_json"]:
                        attempt["result"] = json.loads(attempt.pop("result_json"))
                    else:
                        attempt.pop("result_json")
            config = json.loads(row["config_json"])
            config.update(benchmark_identity(config))
            config.pop("min_concurrency", None)
            config.pop("max_concurrency", None)
            if row["state"] != BatchState.PAUSED.value:
                config.pop("pause_reason", None)
            counts: dict[str, int] = {}
            for item in items:
                counts[item["state"]] = counts.get(item["state"], 0) + 1
            requests = [dict(request) for request in self._db.execute(
                "SELECT request_id,item_id,workstation_id,state,requested_at,message FROM manual_requests WHERE batch_id=? ORDER BY requested_at",
                (batch_id,),
            ).fetchall()]
            return {**config, "state": row["state"], "created_at": row["created_at"],
                    "updated_at": row["updated_at"], "items": items, "item_counts": counts,
                    "assignment_requests": requests}

    def list_batches(self, *, limit: int = 100, summary: bool = False) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise SchedulerError("invalid_request", "limit must be between 1 and 500")
        with self._lock:
            rows = self._db.execute(
                "SELECT batch_id,state,created_at,updated_at,config_json FROM batches "
                "ORDER BY updated_at DESC LIMIT ?", (limit,),
            ).fetchall()
            if summary:
                counts = self._item_counts_by_batch([row["batch_id"] for row in rows])
        if not summary:
            return [self.get_batch(row["batch_id"]) for row in rows]

        summaries = []
        for row in rows:
            config = json.loads(row["config_json"])
            summaries.append({
                "batch_id": row["batch_id"], "state": row["state"],
                "created_at": row["created_at"], "updated_at": row["updated_at"],
                "name": config.get("name"), "policy_id": config.get("policy_id"),
                "allocation_mode": config.get("allocation_mode"), **benchmark_identity(config),
                "item_counts": counts[row["batch_id"]],
            })
        return summaries

    def list_nodes(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT node_id FROM nodes ORDER BY node_id").fetchall()
        return [self.get_node(row["node_id"]) for row in rows]

    def list_policies(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT policy_id,state,updated_at,max_instances_per_gpu FROM policies ORDER BY policy_id",
            ).fetchall()
        return [dict(row) for row in rows]

    def get_node(self, node_id: str) -> dict[str, Any]:
        with self._lock:
            node = self._require_node(node_id)
            state = node["state"] if self._fresh(node["observed_at"]) else NodeState.OFFLINE.value
            pools = [dict(row) for row in self._db.execute("SELECT * FROM pools WHERE node_id=? ORDER BY gpu_id", (node_id,)).fetchall()]
            stations = [dict(row) for row in self._db.execute(
                "SELECT workstation_id,node_id,resource_pool_id,state,current_execution_id,process_id,availability_reason "
                "FROM workstations WHERE node_id=? ORDER BY workstation_id", (node_id,),
            ).fetchall()]
            return {"node_id": node_id, "state": state, "observed_at": node["observed_at"],
                    "metadata": json.loads(node["metadata_json"]),
                    "resource_pools": pools, "workstations": stations}

    def _refresh_batch_state(self, batch_id: str) -> None:
        rows = self._db.execute("SELECT state FROM items WHERE batch_id=?", (batch_id,)).fetchall()
        active = self._db.execute(
            "SELECT COUNT(*) FROM assignments WHERE batch_id=? AND state!='released'", (batch_id,),
        ).fetchone()[0]
        terminal = {ItemState.SUCCEEDED.value, ItemState.FAILED.value, ItemState.EXCEPTION.value}
        if rows and active == 0 and all(row["state"] in terminal for row in rows):
            self._set_batch_state(batch_id, BatchState.COMPLETED.value)
        elif rows and active == 0:
            current = self._batch_row(batch_id)["state"]
            if current in {BatchState.RUNNING.value, BatchState.QUEUED.value}:
                states = {row["state"] for row in rows}
                resumable = {ItemState.STOPPED.value, ItemState.INTERRUPTED.value}
                if ItemState.QUEUED.value in states:
                    if current != BatchState.QUEUED.value:
                        self._set_batch_state(batch_id, BatchState.QUEUED.value)
                elif states <= terminal | resumable and states & resumable:
                    # Stopped/interrupted attempts require an explicit resume;
                    # the dispatcher cannot select them as queued work. Keep
                    # active assignments (including cleanup) and explicit
                    # stopping/paused states under their existing lifecycle.
                    state = (BatchState.PAUSED.value if ItemState.INTERRUPTED.value in states
                             else BatchState.STOPPED.value)
                    self._set_batch_state(batch_id, state)

    def _finish_stopping_batch(self, batch_id: str) -> None:
        row = self._batch_row(batch_id)
        if row["state"] != BatchState.STOPPING.value:
            return
        active = self._db.execute(
            "SELECT COUNT(*) FROM assignments WHERE batch_id=? AND state!='released'", (batch_id,),
        ).fetchone()[0]
        if active == 0:
            self._set_batch_state(batch_id, BatchState.STOPPED.value)

    def _save_item(self, item_id: str, item: dict[str, Any]) -> None:
        self._db.execute("UPDATE items SET state=?,item_json=? WHERE item_id=?",
                         (item["state"], json.dumps(item), item_id))

    def _set_batch_state(self, batch_id: str, state: str) -> None:
        if state != BatchState.PAUSED.value:
            row = self._db.execute("SELECT config_json FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
            if row:
                config = json.loads(row["config_json"])
                if config.pop("pause_reason", None) is not None:
                    self._db.execute("UPDATE batches SET config_json=? WHERE batch_id=?",
                                     (json.dumps(config), batch_id))
        self._db.execute("UPDATE batches SET state=?,updated_at=? WHERE batch_id=?", (state, utc_now(), batch_id))

    def _batch_row(self, batch_id: str):
        row = self._db.execute("SELECT * FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
        if row is None:
            raise SchedulerError("batch_not_found", f"unknown batch: {batch_id}", 404)
        return row

    def _item_row(self, batch_id: str, item_id: str):
        row = self._db.execute("SELECT * FROM items WHERE batch_id=? AND item_id=?", (batch_id, item_id)).fetchone()
        if row is None:
            raise SchedulerError("item_not_found", f"unknown item: {item_id}", 404)
        return row

    def _require_node(self, node_id: str):
        row = self._db.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
        if row is None:
            raise SchedulerError("node_not_found", f"unknown node: {node_id}", 404)
        return row

    def _command_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        value = json.loads(row["payload_json"])
        value["accepted_at"] = row["accepted_at"]
        return value

    def _notify_commands(self) -> None:
        with self._commands_changed:
            self._commands_changed.notify_all()

    @staticmethod
    def _text(payload: dict[str, Any], field: str) -> str:
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            raise SchedulerError("invalid_request", f"{field} must be a non-empty string")
        return value

    @staticmethod
    def _integer(payload: dict[str, Any], field: str, default: int) -> int:
        value = payload.get(field, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise SchedulerError("invalid_request", f"{field} must be a positive integer")
        return value

    @staticmethod
    def _number(payload: dict[str, Any], field: str) -> float:
        value = payload.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise SchedulerError("invalid_request", f"{field} must be a non-negative number")
        return float(value)
