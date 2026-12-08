"""One host agent, one physical GPU registry, two benchmark runtimes.

No scheduler registration is performed here. Enabling the router is a separate,
explicit deployment operation; merely starting it does not stop a container.
"""
from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request

from custom_benchmark import BENCHMARK_ID, BENCHMARK_VERSION
from custom_benchmark.registry import capabilities
from .runtime import safe_id

LEGACY = ("robodojo", "legacy")
CUSTOM = (BENCHMARK_ID, BENCHMARK_VERSION)


def namespace(value):
    bid, version = value.get("benchmark_id"), value.get("benchmark_version")
    if bid is None and version is None:
        return LEGACY
    if bid == LEGACY[0] and version is None:
        version = LEGACY[1]
    if (bid, version) not in {LEGACY, CUSTOM}:
        raise ValueError("Unsupported benchmark namespace")
    return bid, version


class BackendError(RuntimeError):
    pass


class HttpBackend:
    def __init__(self, url, token="", timeout=15):
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("Backend must be an HTTP(S) URL without embedded credentials")
        self.url, self.token, self.timeout = url.rstrip("/"), token, timeout

    def request(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        req = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                result = json.load(response)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            # Do not include tokens, request bodies or response payloads in errors.
            raise BackendError(f"Runtime {method} {path} failed: {type(exc).__name__}") from exc
        if not isinstance(result, dict):
            raise BackendError("Runtime response must be an object")
        return result

    def status(self):
        return self.request("GET", "/v1/runtime/status")

    def command(self, value):
        return self.request("POST", "/v1/runtime/commands", value)

    def events(self):
        result = self.request("GET", "/v1/runtime/events?timeout_s=0").get("events")
        if not isinstance(result, list):
            raise BackendError("Runtime events must be an array")
        return result

    def acknowledge(self, ids):
        return self.request("POST", "/v1/runtime/events/ack", {"event_ids": ids})


@dataclass(frozen=True)
class RouterConfig:
    node_id: str
    state_path: Path
    custom_gpu: str = "3"
    enabled: bool = False
    shared_gpus: tuple[str, ...] = ()

    @property
    def pool_id(self):
        return f"{self.node_id}-gpu-{self.custom_gpu}"

    @property
    def station_id(self):
        return self.pool_id + "-ws-01"


class RouterService:
    def __init__(self, config: RouterConfig, legacy, custom):
        safe_id(config.node_id)
        if not str(config.custom_gpu).isdigit():
            raise ValueError("custom_gpu must be a numeric GPU index")
        self.config = config
        self.backends = {"legacy": legacy, "custom": custom}
        self.lock = threading.RLock()
        config.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(config.state_path, check_same_thread=False)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS configuration(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS commands(id TEXT PRIMARY KEY,digest TEXT NOT NULL,response TEXT NOT NULL);
        """)
        self.db.commit()

    def close(self):
        self.db.close()

    def _configured(self):
        row = self.db.execute("SELECT value FROM configuration WHERE key='capacity'").fetchone()
        return json.loads(row[0]) if row else None

    def _gpu(self, row):
        if row.get("gpu_index") is not None:
            return str(row["gpu_index"])
        station = str(row.get("workstation_id", ""))
        prefix = self.config.node_id + "-gpu-"
        if station.startswith(prefix) and "-ws-" in station:
            return station[len(prefix):].split("-ws-", 1)[0]
        pool = str(row.get("resource_pool_id", ""))
        if pool.startswith(prefix):
            return pool[len(prefix):]
        return None

    def _selected(self, rows):
        return [row for row in rows if isinstance(row, dict) and self._gpu(row) == self.config.custom_gpu]

    def _idle(self, status):
        stations = self._selected(status.get("workstations", []))
        pools = self._selected(status.get("resource_pools", []))
        return (all(row.get("state") == "idle" and not row.get("execution_id") for row in stations)
                and all(not row.get("active_execution_ids") for row in pools))

    def _occupied(self, status):
        # Health is not occupancy. A disabled/error station with no execution
        # must not be advertised as draining an imaginary trial.
        return (any(row.get("execution_id") for row in self._selected(status.get("workstations", [])))
                or any(row.get("active_execution_ids") for row in self._selected(status.get("resource_pools", []))))

    def _handoff_ready(self, legacy):
        # Capacity zero alone is insufficient: the old container may still be
        # draining or its worker may own GPU resources after the last action.
        return (legacy.get("pool_sizes", {}).get(self.config.pool_id) == 0
                and not self._selected(legacy.get("workstations", []))
                and all(row.get("state") in {"stopped", "absent"}
                        for row in self._selected(legacy.get("processes", [])))
                and self.config.pool_id not in legacy.get("warm_worker_pools", []))

    def _validate_custom_status(self, status):
        rows = status.get("workstations", [])
        if (len(rows) != 1 or rows[0].get("workstation_id") != self.config.station_id
                or self._gpu(rows[0]) != self.config.custom_gpu):
            raise BackendError("Custom runtime station does not match the existing node/GPU identity")
        if any(self._gpu(row) != self.config.custom_gpu for row in status.get("processes", [])):
            raise BackendError("Custom runtime advertises a different GPU")

    def status(self):
        legacy = self.backends["legacy"].status()
        if not self.config.enabled:
            return {**legacy, "router_enabled": False}
        with self.lock:
            configured = self._configured()
        capacity = configured.get("custom_capacity", 0) if configured else 0
        handoff = bool(configured and self._handoff_ready(legacy))
        result = deepcopy(legacy)
        if not handoff:
            # Until the old worker is fully gone, its actual occupancy remains
            # authoritative. Never replace it with a new station of the same ID.
            for station in self._selected(result.get("workstations", [])):
                station["benchmark_capabilities"] = []
            result.update(router_enabled=True, handoff_ready=False, ready=False)
            return result
        custom = self.backends["custom"].status()
        self._validate_custom_status(custom)
        occupied = self._occupied(custom)
        for field in ("processes", "resource_pools", "workstations"):
            result[field] = [row for row in result.get(field, []) if self._gpu(row) != self.config.custom_gpu]
        if capacity or occupied:
            for field in ("processes", "resource_pools", "workstations"):
                result[field].extend(deepcopy(custom.get(field, [])))
            for station in self._selected(result["workstations"]):
                station["benchmark_capabilities"] = capabilities() if handoff and capacity else []
            for pool in self._selected(result["resource_pools"]):
                pool["gpu_available"] = bool(handoff and custom.get("ready"))
        # A disabled custom pool remains explicitly visible as unavailable; the
        # host agent continues owning its one physical GPU registration.
        if not self._selected(result["resource_pools"]):
            result["resource_pools"].append({"gpu_index": self.config.custom_gpu, "gpu_available": False})
        result["pool_sizes"] = dict(configured.get("pool_sizes", {}) if configured else legacy.get("pool_sizes", {}))
        result["pool_sizes"][self.config.pool_id] = capacity
        if configured:
            result["workstations_per_gpu"] = configured["workstations_per_gpu"]
        result["warm_worker_pools"] = [pool for pool in result.get("warm_worker_pools", []) if pool != self.config.pool_id]
        result["scene_routing"] = {pool: row for pool, row in result.get("scene_routing", {}).items() if pool != self.config.pool_id}
        result.update(router_enabled=True, handoff_ready=handoff,
                      ready=bool(legacy.get("ready") and handoff and (not capacity or custom.get("ready"))))
        return result

    def _route(self, payload, *, start=False):
        selected = "custom" if namespace(payload) == CUSTOM else "legacy"
        station, pool = payload.get("workstation_id"), payload.get("resource_pool_id")
        station_gpu = self._gpu({"workstation_id": station})
        if selected == "custom":
            if not self.config.enabled:
                raise ValueError("Custom routing has not been explicitly enabled")
            if (station != self.config.station_id or pool not in {None, self.config.pool_id}
                    or (payload.get("gpu_index") is not None and str(payload["gpu_index"]) != self.config.custom_gpu)):
                raise ValueError("Custom execution must use its existing node/GPU workstation")
        elif start and self.config.enabled and (station_gpu == self.config.custom_gpu or pool == self.config.pool_id):
            raise ValueError("The custom GPU cannot start a legacy execution while router is enabled")
        if start and selected == "custom":
            current = self.status()
            if not current.get("handoff_ready") or current["pool_sizes"].get(self.config.pool_id) != 1:
                raise ValueError("Custom GPU handoff is incomplete or its capacity is zero")
            if pool != self.config.pool_id:
                raise ValueError("Custom resource_pool_id does not match GPU")
        return selected

    @staticmethod
    def _derived_id(command, suffix):
        raw = json.dumps(command, sort_keys=True, separators=(",", ":"))
        return "router_" + suffix + "_" + hashlib.sha256(raw.encode()).hexdigest()[:40]

    def command(self, command):
        if not isinstance(command, dict) or command.get("node_id") != self.config.node_id:
            raise ValueError("Command must target the existing host node")
        safe_id(command.get("command_id"))
        payload = command.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("Command payload must be an object")
        kind = command.get("command_type")
        if kind == "configure_workstations":
            return self._configure(command)
        if kind == "reconcile_node":
            return self._reconcile(command)
        if kind == "reclaim_idle_worker":
            if self.config.enabled and payload.get("resource_pool_id") == self.config.pool_id:
                return {"accepted": False, "message": "Custom runtime has no resident worker to reclaim"}
            return self.backends["legacy"].command(command)
        if kind not in {"start_execution", "stop_execution"}:
            raise ValueError("Unsupported router command")
        return self.backends[self._route(payload, start=kind == "start_execution")].command(command)

    def _configure(self, command):
        if not self.config.enabled:
            return self.backends["legacy"].command(command)
        payload = command["payload"]
        capacity, pools = payload.get("workstations_per_gpu"), payload.get("pool_sizes", {})
        if type(capacity) is not int or not 1 <= capacity <= 30 or not isinstance(pools, dict):
            raise ValueError("Invalid workstation capacity")
        if any(not isinstance(k, str) or not k.startswith(self.config.node_id + "-gpu-")
               or type(v) is not int or not 0 <= v <= 30 for k, v in pools.items()):
            raise ValueError("Invalid pool capacities")
        if self.config.pool_id not in pools:
            raise ValueError("Set an explicit custom GPU capacity override of 1 or 0 in the console")
        custom_capacity = pools[self.config.pool_id]
        if custom_capacity not in {0, 1}:
            raise ValueError("Set an explicit custom GPU capacity override of 1 or 0 in the console")
        if not isinstance(payload.get("revision"), str):
            raise ValueError("Capacity revision is required")
        digest = hashlib.sha256(json.dumps(command, sort_keys=True).encode()).hexdigest()
        with self.lock:
            prior = self.db.execute("SELECT digest,response FROM commands WHERE id=?", (command["command_id"],)).fetchone()
            if prior:
                if prior[0] != digest:
                    raise ValueError("command_id reused with different content")
                return {**json.loads(prior[1]), "duplicate": True}
            legacy = self.backends["legacy"].status()
            if not self._idle(legacy):
                return {"accepted": False, "message": "Legacy GPU is busy or unresolved; no capacity was changed"}
            custom = self.backends["custom"].status()
            self._validate_custom_status(custom)
            forwarded = deepcopy(command)
            forwarded["payload"]["pool_sizes"] = {**pools, self.config.pool_id: 0}
            forwarded["command_id"] = self._derived_id(forwarded, "capacity")
            response = self.backends["legacy"].command(forwarded)
            if response.get("accepted") is not True or response.get("pool_sizes", {}).get(self.config.pool_id) != 0:
                return {"accepted": False, "message": "Legacy runtime did not confirm custom GPU capacity zero"}
            draining = list(response.get("draining_workstations", []))
            if custom_capacity == 0 and self._occupied(custom):
                draining.append(self.config.station_id)
            config = {"workstations_per_gpu": capacity, "pool_sizes": pools,
                      "custom_capacity": custom_capacity, "revision": payload["revision"]}
            response = {"accepted": True, "command_id": command["command_id"],
                        "workstations_per_gpu": capacity, "pool_sizes": pools,
                        "draining_workstations": sorted(set(draining))}
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO configuration VALUES('capacity',?)", (json.dumps(config),))
                self.db.execute("INSERT INTO commands VALUES(?,?,?)", (command["command_id"], digest, json.dumps(response)))
            return response

    def _reconcile(self, command):
        requested = command["payload"].get("executions", [])
        if not isinstance(requested, list) or any(not isinstance(row, dict) for row in requested):
            raise ValueError("Reconciliation requires an execution array")
        by_backend = {"legacy": [], "custom": []}
        seen = set()
        for row in requested:
            identity = safe_id(row.get("execution_id"))
            if identity in seen:
                raise ValueError("Duplicate reconciliation execution")
            seen.add(identity)
            by_backend[self._route(row)].append(row)
        reports = []
        for name, rows in by_backend.items():
            if not rows:
                continue
            forwarded = {**command, "payload": {"executions": rows}}
            forwarded["command_id"] = self._derived_id(forwarded, "reconcile_" + name)
            response = self.backends[name].command(forwarded)
            expected = {row["execution_id"]: namespace(row) for row in rows}
            received = set()
            for report in response.get("executions", []):
                if not isinstance(report, dict) or report.get("execution_id") not in expected or report["execution_id"] in received:
                    raise BackendError("Reconciliation backend returned an unexpected execution")
                received.add(report["execution_id"])
                bid, version = expected[report["execution_id"]]
                if any(report.get(k) not in {None, v} for k, v in (("benchmark_id", bid), ("benchmark_version", version))):
                    raise BackendError("Reconciliation backend returned a conflicting namespace")
                reports.append({**report, "benchmark_id": bid, "benchmark_version": version})
            if received != set(expected):
                raise BackendError("Reconciliation backend omitted an execution")
        return {"command_id": command["command_id"], "executions": reports}

    def events(self):
        merged = []
        for name, backend in self.backends.items():
            if name == "custom" and not self.config.enabled:
                continue
            for event in backend.events():
                if not isinstance(event, dict) or not isinstance(event.get("event_id"), str):
                    raise BackendError("Runtime event has no stable event_id")
                raw = event["event_id"].encode()
                if not raw or len(raw) > 4096:
                    raise BackendError("Runtime event ID is invalid")
                key = base64.urlsafe_b64encode(raw).decode().rstrip("=")
                merged.append({**event, "event_id": f"router_{name}_{key}"})
        return merged

    def acknowledge(self, event_ids):
        if not isinstance(event_ids, list):
            raise ValueError("event_ids must be an array")
        grouped = {"legacy": [], "custom": []}
        for event_id in event_ids:
            if not isinstance(event_id, str):
                raise ValueError("Invalid router event ID")
            name = next((name for name in grouped if event_id.startswith(f"router_{name}_")), None)
            if name is None:
                raise ValueError("Unknown router event prefix")
            encoded = event_id[len("router_" + name + "_"):]
            try:
                raw = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True).decode()
            except (ValueError, UnicodeError) as exc:
                raise ValueError("Invalid encoded event ID") from exc
            if not raw or base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=") != encoded:
                raise ValueError("Non-canonical event ID")
            grouped[name].append(raw)
        for name, ids in grouped.items():
            if ids:
                self.backends[name].acknowledge(ids)


def create_http_server(service, host="127.0.0.1", port=25620, token=""):
    if host not in {"127.0.0.1", "localhost", "::1"} and not token:
        raise ValueError("Non-loopback router requires authentication")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, value):
            raw = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def handle_request(self):
            if token and not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                return self.respond(401, {"error": "unauthorized"})
            try:
                route = self.path.split("?", 1)[0]
                if self.command == "GET" and route == "/v1/runtime/status":
                    return self.respond(200, service.status())
                if self.command == "GET" and route == "/v1/runtime/events":
                    return self.respond(200, {"events": service.events()})
                length = int(self.headers.get("Content-Length", 0))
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
            except BackendError as exc:
                return self.respond(502, {"error": str(exc)})

        do_GET = handle_request
        do_POST = handle_request

    return ThreadingHTTPServer((host, port), Handler)


def main():
    mode = os.environ.get("CUSTOM_BENCHMARK_ROUTER_MODE", "fixed")
    if mode not in {"fixed", "shared", "mixed"}:
        raise ValueError("Router mode must be fixed, shared or mixed")
    shared_gpus = tuple(part.strip() for part in os.environ.get("CUSTOM_BENCHMARK_GPUS", "0,1,2,3").split(",")) if mode in {"shared", "mixed"} else ()
    config = RouterConfig(node_id=os.environ["CUSTOM_BENCHMARK_NODE_ID"],
                          state_path=Path(os.environ.get("CUSTOM_BENCHMARK_ROUTER_STATE", "/data2/skylar/custom-benchmark/state/router.sqlite3")),
                          custom_gpu=os.environ.get("CUSTOM_BENCHMARK_GPU", "3"),
                          enabled=os.environ.get("CUSTOM_BENCHMARK_ROUTER_ENABLED") == "1", shared_gpus=shared_gpus)
    service_type = RouterService
    if mode == "shared":
        from .shared_router import SharedRouterService
        service_type = SharedRouterService
    elif mode == "mixed":
        from .mixed_router import MixedRouterService
        service_type = MixedRouterService
    service = service_type(config,
        HttpBackend(os.environ.get("CUSTOM_BENCHMARK_LEGACY_URL", "http://127.0.0.1:25600"), os.environ.get("CUSTOM_BENCHMARK_LEGACY_TOKEN", "")),
        HttpBackend(os.environ.get("CUSTOM_BENCHMARK_RUNTIME_URL", "http://127.0.0.1:25610"), os.environ.get("CUSTOM_BENCHMARK_RUNTIME_TOKEN", "")))
    server = create_http_server(service, port=int(os.environ.get("CUSTOM_BENCHMARK_ROUTER_PORT", "25620")),
                                token=os.environ.get("CUSTOM_BENCHMARK_ROUTER_TOKEN", ""))
    try:
        server.serve_forever()
    finally:
        server.server_close()
        service.close()


if __name__ == "__main__":
    main()
