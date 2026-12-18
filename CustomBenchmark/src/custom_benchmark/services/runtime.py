"""Durable multi-GPU runtime API; resource allocation belongs to the host agent.

This service never registers a second GPU pool. Restarted in-flight executions
remain unresolved until explicitly stopped/reconciled; they are never replayed.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import uuid

from custom_benchmark import BENCHMARK_ID, BENCHMARK_VERSION
from custom_benchmark.registry import capabilities, get_task
from custom_benchmark.services.beyond import is_beyond
from custom_benchmark.simulation.config import solver_profile

IDENTIFIER = re.compile(r"[A-Za-z0-9_.-]{1,160}\Z")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def safe_id(value):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value) or value in {".", ".."}:
        raise ValueError("Invalid identifier")
    return value


def event_envelope(event_type, payload, *, owner_node_id, **fields):
    identity_keys = ("batch_id", "item_id", "execution_id", "simulation_run_id", "node_id", "resource_pool_id",
                     "workstation_id", "process_id", "gpu_id", "policy_id", "policy_instance_id",
                     "policy_session_id", "config_version", "benchmark_id", "benchmark_version")
    for key in identity_keys:
        if key in fields and payload.get(key) is not None and fields[key] != payload[key]:
            raise ValueError(f"Lifecycle event attempted to change identity field: {key}")
    event = {key: payload[key] for key in identity_keys if payload.get(key) is not None}
    event.update(fields)
    event.update(event_type=event_type, event_id=f"evt_{uuid.uuid4().hex}", node_id=owner_node_id, occurred_at=utc_now())
    return event


@dataclass(frozen=True)
class RuntimeConfig:
    node_id: str
    gpu_index: str
    state_path: Path
    results_root: Path
    enabled: bool = False
    gpu_indices: tuple[str, ...] = ()
    workstations_per_gpu: int = 1

    def __post_init__(self):
        safe_id(self.node_id)
        gpus = self.gpus
        if (not gpus or len(set(gpus)) != len(gpus)
                or any(not re.fullmatch(r"0|[1-9][0-9]*", gpu) for gpu in gpus)):
            raise ValueError("GPU indices must be unique canonical nonnegative integers")
        if type(self.workstations_per_gpu) is not int or not 1 <= self.workstations_per_gpu <= 30:
            raise ValueError("workstations_per_gpu must be between 1 and 30")

    @property
    def gpus(self):
        return tuple(str(gpu) for gpu in (self.gpu_indices or (self.gpu_index,)))

    def pool_for(self, gpu):
        return f"{self.node_id}-gpu-{gpu}"

    def station_for(self, gpu, slot):
        return f"{self.pool_for(gpu)}-ws-{slot:02d}"

    def station_identity(self, payload):
        station = payload.get("workstation_id")
        match = re.fullmatch(re.escape(self.node_id) + r"-gpu-(0|[1-9][0-9]*)-ws-([0-9]{2})", station or "")
        if match is None or match[1] not in self.gpus or not 1 <= int(match[2]) <= 30:
            raise ValueError("Wrong workstation")
        gpu, slot = match[1], int(match[2])
        if payload.get("node_id") not in (None, self.node_id):
            raise ValueError("Wrong node")
        if payload.get("resource_pool_id") not in (None, self.pool_for(gpu)):
            raise ValueError("Wrong GPU resource pool")
        if payload.get("gpu_index") is not None and str(payload["gpu_index"]) != gpu:
            raise ValueError("GPU index conflicts with workstation")
        return gpu, slot

    @property
    def station_id(self):
        return self.station_for(self.gpus[0], 1)

    @property
    def pool_id(self):
        return self.pool_for(self.gpus[0])


def config_from_environment(*, enabled=None):
    root = Path(os.environ.get("CUSTOM_BENCHMARK_DATA_ROOT", "/data2/skylar/custom-benchmark"))
    plural = os.environ.get("CUSTOM_BENCHMARK_GPUS")
    gpus = tuple(value.strip() for value in plural.split(",")) if plural is not None else ()
    return RuntimeConfig(node_id=os.environ["CUSTOM_BENCHMARK_NODE_ID"],
                         gpu_index=os.environ.get("CUSTOM_BENCHMARK_GPU", gpus[0] if gpus else "3"),
                         gpu_indices=gpus,
                         workstations_per_gpu=int(os.environ.get("CUSTOM_BENCHMARK_WORKSTATIONS_PER_GPU", "1")),
                         state_path=Path(os.environ.get("CUSTOM_BENCHMARK_STATE_PATH", str(root / "state/runtime.sqlite3"))),
                         results_root=root / "results",
                         enabled=(os.environ.get("CUSTOM_BENCHMARK_ENABLED") == "1") if enabled is None else enabled)


class RuntimeService:
    def __init__(self, config: RuntimeConfig, backend):
        self.config, self.backend = config, backend
        safe_id(config.node_id)
        config.state_path.parent.mkdir(parents=True, exist_ok=True)
        config.results_root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(config.state_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS commands(id TEXT PRIMARY KEY, digest TEXT NOT NULL, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS executions(id TEXT PRIMARY KEY, payload TEXT NOT NULL, state TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY, body TEXT NOT NULL, acked INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS configuration(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(commands)")}
        if "response" not in columns:
            self.db.execute("ALTER TABLE commands ADD COLUMN response TEXT")
        execution_columns = {row[1] for row in self.db.execute("PRAGMA table_info(executions)")}
        if "result_json" not in execution_columns:
            self.db.execute("ALTER TABLE executions ADD COLUMN result_json TEXT")
        self.db.execute("UPDATE executions SET state='unresolved' WHERE state IN ('preparing','running','stopping')")
        self.db.commit()
        self.active = {}
        self.retiring = set()
        self.retired = set()

    def _namespace(self, payload):
        pair = payload.get("benchmark_id"), payload.get("benchmark_version")
        if pair == (BENCHMARK_ID, BENCHMARK_VERSION):
            return pair
        if is_beyond(payload) and getattr(self.backend, "beyond", None) is not None:
            return pair
        raise ValueError("Unsupported benchmark version")

    def _task(self, payload):
        self._namespace(payload)
        name = payload.get("task_name")
        return self.backend.beyond.task(name) if is_beyond(payload) else get_task(name)

    def _retire(self, gpu):
        # Docker can take seconds. Never block the heartbeat or claim a GPU
        # has been released until the previous container is gone.
        try:
            released = self.backend.retire_idle(gpu)
        except Exception:
            released = False
        with self.lock:
            self.retiring.discard(gpu)
            if released:
                self.retired.add(gpu)

    def _capacity(self):
        row = self.db.execute("SELECT value FROM configuration WHERE key='capacity'").fetchone()
        if row:
            value = json.loads(row[0])
            # New GPUs start with their configured default; removed GPUs are not silently accepted.
            value["pool_sizes"] = {self.config.pool_for(gpu): value["pool_sizes"].get(self.config.pool_for(gpu), self.config.workstations_per_gpu)
                                   for gpu in self.config.gpus}
            return value
        return {"workstations_per_gpu": self.config.workstations_per_gpu,
                "pool_sizes": {self.config.pool_for(gpu): self.config.workstations_per_gpu for gpu in self.config.gpus},
                "revision": None}

    def _occupied(self):
        return self.db.execute("SELECT * FROM executions WHERE state IN ('preparing','running','stopping','unresolved')").fetchall()

    def status(self):
        with self.lock:
            occupied = self._occupied()
            available = bool(self.config.enabled and self.backend.ready())
            supported = capabilities()
            beyond = getattr(self.backend, "beyond", None)
            beyond_layouts = {}
            if available and beyond is not None and self.backend.beyond_ready():
                supported = [*supported, beyond.capability]
                beyond_layouts = {name: item["layouts"] for name, item in beyond.tasks.items()}
            capacity = self._capacity()
            stations, pools, processes, draining = [], [], [], []
            by_station = {}
            blocked_gpus = set()
            shared = bool(getattr(self.backend, "shared", False))
            guard = getattr(self.backend, "memory_guard", None)
            routing = {}
            for row in occupied:
                payload = json.loads(row["payload"])
                gpu, slot = self.config.station_identity(payload)
                station_id = payload["workstation_id"]
                if station_id in by_station:
                    raise RuntimeError("Multiple live executions claim the same workstation")
                by_station[station_id] = row, payload
                if row["state"] == "unresolved":
                    blocked_gpus.add(gpu)
            for gpu in self.config.gpus:
                pool_id = self.config.pool_for(gpu)
                size = capacity["pool_sizes"][pool_id]
                selected = {station: value for station, value in by_station.items()
                            if self.config.station_identity(value[1])[0] == gpu}
                active_ids = [value[1]["execution_id"] for value in selected.values()]
                if size or active_ids:
                    self.retired.discard(gpu)
                elif shared and gpu not in self.retiring and gpu not in self.retired:
                    self.retiring.add(gpu)
                    threading.Thread(target=self._retire, args=(gpu,), daemon=True).start()
                enabled = available and gpu not in blocked_gpus and gpu not in self.retiring
                if shared and enabled and size:
                    layouts = self.backend.scene_layouts(gpu)
                    if layouts:
                        routing[pool_id] = {"phase": "ready", "layouts": layouts}
                pools.append({"resource_pool_id": pool_id, "gpu_index": gpu,
                              "gpu_available": enabled and size > 0, "active_execution_ids": active_ids})
                processes.append({"process_id": f"custom10-{gpu}", "gpu_index": gpu,
                                  "state": "cleaning" if gpu in self.retiring else "unhealthy" if gpu in blocked_gpus else
                                  "running" if active_ids or size and available else "stopped" if size == 0 else "error"})
                ids = {self.config.station_for(gpu, slot) for slot in range(1, size + 1)} | set(selected)
                for station_id in sorted(ids):
                    slot = self.config.station_identity({"workstation_id": station_id})[1]
                    station = {"workstation_id": station_id, "resource_pool_id": pool_id, "gpu_index": gpu,
                               "process_id": f"custom10-{gpu}", "state": "idle" if enabled else "error",
                               "benchmark_capabilities": supported if enabled and slot <= size else []}
                    if station_id in selected:
                        row, payload = selected[station_id]
                        station.update(payload)
                        station["state"] = {"unresolved": "unhealthy", "stopping": "cleaning"}.get(row["state"], row["state"])
                    if slot > size:
                        station["draining"] = True
                        draining.append(station_id)
                    stations.append(station)
            return {"ready": available and len(blocked_gpus) < len(self.config.gpus), "runtime_version": BENCHMARK_VERSION,
                    "benchmark_capabilities": supported, "resident_stations": shared,
                    **({"custom_beyond_layouts": beyond_layouts} if beyond_layouts else {}),
                    "custom_memory": guard.snapshot() if guard is not None else {},
                    "custom_scene_routing": routing,
                    "custom_solver_profiles": {name: solver_profile(name) for name in capabilities()[0]["task_ids"]},
                    "workstations_per_gpu": capacity["workstations_per_gpu"], "pool_sizes": capacity["pool_sizes"],
                    "capacity_revision": capacity["revision"], "draining_workstations": draining,
                    "processes": processes, "resource_pools": pools, "workstations": stations}

    def emit(self, event_type, payload, **fields):
        event = event_envelope(event_type, payload, owner_node_id=self.config.node_id, **fields)
        with self.lock, self.db:
            self.db.execute("INSERT INTO events(id,body) VALUES(?,?)", (event["event_id"], json.dumps(event)))

    def events(self):
        with self.lock:
            return [json.loads(r[0]) for r in self.db.execute("SELECT body FROM events WHERE acked=0 ORDER BY rowid LIMIT 500")]

    def acknowledge(self, event_ids):
        if not isinstance(event_ids, list) or not all(isinstance(v, str) for v in event_ids):
            raise ValueError("event_ids must be a list of strings")
        with self.lock, self.db:
            self.db.executemany("UPDATE events SET acked=1 WHERE id=?", ((v,) for v in event_ids))

    def _validate(self, command):
        if not isinstance(command, dict):
            raise ValueError("command must be an object")
        safe_id(command.get("command_id"))
        if command.get("node_id") != self.config.node_id:
            raise ValueError("Wrong node")
        kind = command.get("command_type")
        if kind not in {"start_execution", "stop_execution", "reconcile_node", "configure_workstations"}:
            raise ValueError("Unsupported command")
        payload = command.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        if kind == "configure_workstations":
            self._validate_capacity(payload)
            return
        if kind == "reconcile_node":
            requested = payload.get("executions", [])
            if not isinstance(requested, list) or any(not isinstance(item, dict) for item in requested):
                raise ValueError("executions must be a list of objects")
            for item in requested:
                safe_id(item.get("execution_id"))
                self._namespace(item)
                if item.get("workstation_id") is not None:
                    self.config.station_identity(item)
            return
        safe_id(payload.get("execution_id"))
        gpu, _ = self.config.station_identity(payload)
        self._namespace(payload)
        if kind == "start_execution":
            if payload.get("resource_pool_id") != self.config.pool_for(gpu):
                raise ValueError("Wrong GPU resource pool")
            for field in ("batch_id", "item_id", "simulation_run_id", "policy_id"):
                safe_id(payload.get(field))
            task = self._task(payload)
            seed, layout = payload.get("seed", 0), payload.get("layout_id", 0)
            if type(seed) is not int or type(layout) is not int or layout not in task["layouts"].get(str(seed), []):
                raise ValueError("Unknown seed/layout")
            if payload.get("policy_session_id"):
                raise ValueError("A policy session must be created by this runtime")

    def _validate_capacity(self, payload):
        default, pools = payload.get("workstations_per_gpu"), payload.get("pool_sizes", {})
        if type(default) is not int or not 1 <= default <= 30 or not isinstance(pools, dict):
            raise ValueError("Invalid workstation capacity")
        allowed = {self.config.pool_for(gpu) for gpu in self.config.gpus}
        if any(pool not in allowed or type(size) is not int or not 0 <= size <= 30 for pool, size in pools.items()):
            raise ValueError("Invalid or foreign GPU pool capacity")
        if not isinstance(payload.get("revision"), str) or not payload["revision"]:
            raise ValueError("Capacity revision is required")
        return {"workstations_per_gpu": default, "pool_sizes": {pool: pools.get(pool, default) for pool in sorted(allowed)},
                "revision": payload["revision"]}

    def command(self, command):
        self._validate(command)
        raw = json.dumps(command, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(raw.encode()).hexdigest()
        kind, payload = command["command_type"], dict(command["payload"])
        with self.lock:
            prior = self.db.execute("SELECT digest,response FROM commands WHERE id=?", (command["command_id"],)).fetchone()
            if prior and prior[0] != digest:
                raise ValueError("command_id already belongs to a different command")
            if prior:
                if kind == "configure_workstations" and self._capacity() != self._validate_capacity(payload):
                    return {"accepted": False, "duplicate": True, "message": "Capacity command was superseded; use a fresh command_id",
                            "pool_sizes": self._capacity()["pool_sizes"]}
                return {**(json.loads(prior[1]) if prior[1] else {"accepted": True}), "duplicate": True}
            def record(response):
                self.db.execute("INSERT INTO commands(id,digest,body,response) VALUES(?,?,?,?)",
                                (command["command_id"], digest, raw, json.dumps(response)))
                return response
            if kind == "configure_workstations":
                capacity = self._validate_capacity(payload)
                with self.db:
                    self.db.execute("INSERT OR REPLACE INTO configuration VALUES('capacity',?)", (json.dumps(capacity),))
                    status = self.status()
                    return record({"accepted": True, "command_id": command["command_id"], **capacity,
                                   "draining_workstations": status["draining_workstations"]})
            if kind == "reconcile_node":
                with self.db:
                    return record({"command_id": command["command_id"], "executions": self.reconcile(payload.get("executions", []))})
            if kind == "start_execution":
                status = self.status()
                station = next((row for row in status["workstations"] if row["workstation_id"] == payload["workstation_id"]), None)
                if not status["ready"] or station is None or station["state"] != "idle" or station.get("draining"):
                    # A temporary rejection must not poison retries of the same queued start command.
                    return {"accepted": False, "message": "Runtime disabled, busy, capacity zero, or requires recovery"}
                if is_beyond(payload) and not any(is_beyond(c) and payload["task_name"] in c["task_ids"]
                                                  for c in station["benchmark_capabilities"]):
                    return {"accepted": False, "message": "CustomBeyond worker unavailable"}
                if self.db.execute("SELECT 1 FROM executions WHERE id=?", (payload["execution_id"],)).fetchone():
                    raise ValueError("Execution identity already used")
                gpu, _ = self.config.station_identity(payload)
                payload.update(node_id=self.config.node_id, gpu_index=gpu)
                payload.setdefault("process_id", f"custom10-{gpu}")
                with self.db:
                    record({"accepted": True})
                    self.db.execute("INSERT INTO executions(id,payload,state) VALUES(?,?,'preparing')", (payload["execution_id"], json.dumps(payload)))
                cancel = threading.Event()
                self.active[payload["execution_id"]] = cancel
                thread = threading.Thread(target=self._run, args=(command["command_id"], payload, cancel), daemon=True)
                thread.start()
            else:
                row = self.db.execute("SELECT payload,state FROM executions WHERE id=?", (payload["execution_id"],)).fetchone()
                if row:
                    stored = json.loads(row["payload"])
                    for key in ("workstation_id", "resource_pool_id", "node_id", "simulation_run_id",
                                "benchmark_id", "benchmark_version"):
                        if payload.get(key) is not None and payload[key] != stored.get(key):
                            raise ValueError(f"Stop command has conflicting {key}")
                    cancel = self.active.get(payload["execution_id"])
                    if cancel:
                        cancel.set()
                        with self.db:
                            self.db.execute("UPDATE executions SET state='stopping' WHERE id=?", (payload["execution_id"],))
                    elif row["state"] == "unresolved":
                        recovered = json.loads(row["payload"])
                        try:
                            confirmed = self.backend.stop(recovered)
                        except Exception:
                            confirmed = False
                        if not confirmed:
                            return {"accepted": False, "message": "Worker termination not confirmed"}
                        self.emit("execution_stopped", recovered, command_id=command["command_id"])
                        self.emit("execution_released", recovered, final_state="stopped")
                        with self.db:
                            self.db.execute("UPDATE executions SET state='stopped' WHERE id=?", (payload["execution_id"],))
                with self.db:
                    record({"accepted": True})
            return {"accepted": True}

    def reconcile(self, requested):
        reports = []
        for item in requested:
            execution_id = safe_id(item.get("execution_id"))
            row = self.db.execute("SELECT state,payload,result_json FROM executions WHERE id=?", (execution_id,)).fetchone()
            state = row[0] if row else "absent"
            report = {"execution_id": execution_id, "benchmark_id": item.get("benchmark_id", BENCHMARK_ID),
                      "benchmark_version": item.get("benchmark_version", BENCHMARK_VERSION),
                      "state": {"unresolved": "unknown", "stopping": "running", "stopped": "absent"}.get(state, state),
                      "cleaned": state in {"absent", "succeeded", "failed", "exception", "stopped"}}
            if row:
                stored_payload = json.loads(row[1])
                for key in ("workstation_id", "resource_pool_id", "node_id", "simulation_run_id",
                            "benchmark_id", "benchmark_version"):
                    if item.get(key) is not None and item[key] != stored_payload.get(key):
                        raise ValueError(f"Reconciliation has conflicting {key}")
                report.update(benchmark_id=stored_payload["benchmark_id"], benchmark_version=stored_payload["benchmark_version"])
                if stored_payload.get("started_at"):
                    report["started_at"] = stored_payload["started_at"]
                if state in {"succeeded", "failed", "exception"}:
                    if row[2]:
                        report["result"] = json.loads(row[2])
                        report.update({key: report["result"][key] for key in ("finished_at", "duration_seconds")
                                       if report["result"].get(key) is not None})
                    else:
                        report.update(state="unknown", cleaned=False)
            reports.append(report)
        return reports

    def _run(self, command_id, payload, cancel):
        self.emit("execution_preparing", payload, command_id=command_id)
        final_state = "exception"
        result = None
        def event(name, fields):
            fields = dict(fields)
            if name == "policy_session_bound":
                if set(fields) - {"policy_session_id", "policy_instance_id"}:
                    raise ValueError("Policy binding event contains unrelated identity fields")
                payload.update(fields)
            if name == "execution_started":
                fields["started_at"] = fields.get("started_at") or fields.get("timestamp") or utc_now()
                fields["step_limit"] = self._task(payload)["step_limit"]
                payload["started_at"] = fields["started_at"]
            with self.lock, self.db:
                if name == "execution_started":
                    self.db.execute("UPDATE executions SET payload=?,state=CASE WHEN state='preparing' THEN 'running' ELSE state END WHERE id=?",
                                    (json.dumps(payload), payload["execution_id"]))
                else:
                    self.db.execute("UPDATE executions SET payload=? WHERE id=?", (json.dumps(payload), payload["execution_id"]))
            self.emit(name, payload, command_id=command_id, **fields)
        try:
            result = self.backend.run(payload, event, cancel)
            for key in ("benchmark_id", "benchmark_version", "execution_id", "simulation_run_id", "workstation_id"):
                if result.get(key) is not None and result[key] != payload.get(key):
                    raise ValueError(f"Worker result identity mismatch: {key}")
            timing = {key: result[key] for key in ("finished_at", "duration_seconds") if result.get(key) is not None}
            timing.setdefault("finished_at", utc_now())
            if cancel.is_set() or result.get("status") in {"cancelled", "stopped"}:
                final_state = "stopped"
                self.emit("execution_stopped", payload, command_id=command_id, **timing)
            elif result.get("error") or result.get("status") == "exception":
                result["error"] = result.get("error") or {"code": "worker_exception", "message": result.get("reason", "Worker exception")}
                self.emit("execution_failed", payload, command_id=command_id, result=result,
                          error=result["error"], **timing)
            else:
                final_state = "succeeded" if result.get("success") is True else "failed"
                self.emit("execution_finished", payload, command_id=command_id, result=result, **timing)
        except Exception as exc:
            result = {"success": False, "status": "exception", "error": {"code": "runtime_error", "message": str(exc)},
                      "finished_at": utc_now()}
            self.emit("execution_failed", payload, command_id=command_id,
                      result=result, error=result["error"], finished_at=result["finished_at"])
        finally:
            try:
                clean = bool(self.backend.stop(payload))
            except Exception as exc:
                clean = False
                self.emit("execution_cleanup_failed", payload, error={"code": "cleanup_unconfirmed", "message": str(exc)})
            with self.lock, self.db:
                self.db.execute("UPDATE executions SET state=?,payload=?,result_json=? WHERE id=?",
                                (final_state if clean else "unresolved", json.dumps(payload), json.dumps(result), payload["execution_id"]))
            if clean:
                self.emit("execution_released", payload, final_state=final_state)
            with self.lock:
                self.active.pop(payload["execution_id"], None)


def create_http_server(service, host="127.0.0.1", port=25610, token=""):
    if host not in {"127.0.0.1", "localhost", "::1"} and not token:
        raise ValueError("A token is required for a non-loopback runtime")
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, value):
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def handle_request(self):
            if token and not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                return self.respond(401, {"error": "unauthorized"})
            try:
                route = self.path.split("?", 1)[0]
                if self.command == "GET" and route == "/v1/runtime/status":
                    return self.respond(200, service.status())
                if self.command == "GET" and route == "/v1/runtime/events":
                    return self.respond(200, {"events": service.events()})
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    raise ValueError("Invalid request length")
                body = json.loads(self.rfile.read(length))
                if self.command == "POST" and route == "/v1/runtime/commands":
                    return self.respond(202, service.command(body))
                if self.command == "POST" and route == "/v1/runtime/events/ack":
                    service.acknowledge(body.get("event_ids"))
                    return self.respond(200, {"accepted": True})
                return self.respond(404, {"error": "not_found"})
            except (ValueError, KeyError, TypeError) as exc:
                return self.respond(400, {"error": str(exc)})
        do_GET = handle_request
        do_POST = handle_request
    return ThreadingHTTPServer((host, port), Handler)


def main():
    from .docker_backend import DockerBackend
    config = config_from_environment()
    service = RuntimeService(config, DockerBackend(config))
    server = create_http_server(service, port=int(os.environ.get("CUSTOM_BENCHMARK_RUNTIME_PORT", "25610")),
                                token=os.environ.get("CUSTOM_BENCHMARK_RUNTIME_TOKEN", ""))
    server.serve_forever()


if __name__ == "__main__":
    main()
