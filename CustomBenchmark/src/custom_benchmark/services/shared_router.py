"""Share existing GPU pools without running two benchmark engines on one GPU.

The scheduler owns reservations. This router persists GPU ownership and switches
an idle GPU by closing its source admission, confirming physical release, then
opening the target. Pending commands keep their identities across retries.
"""
from copy import deepcopy
import hashlib
import json
import re
import uuid

from custom_benchmark.registry import capabilities
from .router import BackendError, CUSTOM, LEGACY, RouterService, namespace
from .runtime import event_envelope, safe_id


LEGACY_CAPABILITY = {"benchmark_id": LEGACY[0], "benchmark_version": LEGACY[1], "all_tasks": True}


class SharedRouterService(RouterService):
    def __init__(self, config, legacy, custom):
        if not config.shared_gpus or len(set(config.shared_gpus)) != len(config.shared_gpus):
            raise ValueError("Shared routing requires distinct GPU indices")
        if any(not re.fullmatch(r"0|[1-9][0-9]*", gpu) for gpu in config.shared_gpus):
            raise ValueError("Invalid shared GPU index")
        super().__init__(config, legacy, custom)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS shared_starts(id TEXT PRIMARY KEY,command TEXT NOT NULL,state TEXT NOT NULL,response TEXT);
            CREATE TABLE IF NOT EXISTS shared_events(id TEXT PRIMARY KEY,body TEXT NOT NULL,acked INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS shared_command_ids(id TEXT PRIMARY KEY,body TEXT NOT NULL);
        """)
        self.db.commit()

    def _pool(self, gpu):
        return f"{self.config.node_id}-gpu-{gpu}"

    def _station(self, gpu, slot):
        return f"{self._pool(gpu)}-ws-{slot:02d}"

    def _identity(self, payload):
        station = payload.get("workstation_id", "")
        match = re.fullmatch(re.escape(self.config.node_id) + r"-gpu-(0|[1-9][0-9]*)-ws-([0-9]{2})", station)
        if not match or match[1] not in self.config.shared_gpus or not 1 <= int(match[2]) <= 30:
            raise ValueError("Workstation is outside the shared GPU pools")
        gpu, slot = match[1], int(match[2])
        if payload.get("resource_pool_id") not in {None, self._pool(gpu)}:
            raise ValueError("Resource pool does not match workstation")
        if payload.get("gpu_index") is not None and str(payload["gpu_index"]) != gpu:
            raise ValueError("GPU index does not match workstation")
        return gpu, slot

    def _route(self, payload, *, start=False):
        selected = "custom" if namespace(payload) == CUSTOM else "legacy"
        if payload.get("workstation_id") is not None:
            self._identity(payload)
        if selected == "custom" and not self.config.enabled:
            raise ValueError("Custom routing is disabled")
        return selected

    @staticmethod
    def _same_execution(saved, supplied, *, identify=namespace):
        if identify(saved) != identify(supplied):
            raise ValueError('Execution benchmark identity conflicts with persisted command')
        for key in ('execution_id', 'workstation_id', 'resource_pool_id', 'node_id', 'batch_id', 'item_id',
                    'simulation_run_id', 'policy_id', 'config_version', 'task_name', 'seed', 'layout_id'):
            if supplied.get(key) is not None and saved.get(key) is not None and supplied[key] != saved[key]:
                raise ValueError('Execution identity conflicts with persisted command: ' + key)

    def _routes(self):
        row = self.db.execute("SELECT value FROM configuration WHERE key='shared_routes'").fetchone()
        return json.loads(row[0]) if row else {}

    def _save_routes(self, routes):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO configuration VALUES('shared_routes',?)", (json.dumps(routes),))

    def _snapshots(self):
        result = {}
        for name, backend in self.backends.items():
            try:
                result[name] = {**backend.status(), "_reachable": True}
            except BackendError:
                result[name] = {"ready": False, "_reachable": False}
        return result

    def _rows(self, status, gpu, field="workstations"):
        return [row for row in status.get(field, []) if isinstance(row, dict) and self._gpu(row) == gpu]

    def _busy(self, status, gpu):
        return (any(row.get("execution_id") for row in self._rows(status, gpu))
                or any(row.get("active_execution_ids") for row in self._rows(status, gpu, "resource_pools")))

    def _released(self, status, gpu, backend):
        if (not status.get("_reachable") or status.get("pool_sizes", {}).get(self._pool(gpu)) != 0
                or self._rows(status, gpu) or self._busy(status, gpu)
                or self._pool(gpu) in status.get("warm_worker_pools", [])):
            return False
        processes = self._rows(status, gpu, "processes")
        if backend == "legacy":
            # A Docker probe failure is not evidence that the old worker exited.
            return bool(processes) and all(row.get("release_confirmed") is True for row in processes)
        return all(row.get("state") in {"stopped", "absent"} for row in processes)

    def _caps(self, name, configured, routes):
        sizes = dict(configured["pool_sizes"])
        for gpu in self.config.shared_gpus:
            route = routes[gpu]
            selected = route.get("target") if route.get("phase") == "activating" else route["owner"] if not route.get("target") else None
            sizes[self._pool(gpu)] = configured["pool_sizes"][self._pool(gpu)] if selected == name else 0
        return sizes

    def _apply_capacities(self, key, configured, routes):
        # Source admission must be closed first. Never open a target during drain.
        for name in ("legacy", "custom"):
            sizes = self._caps(name, configured, routes)
            payload = {"workstations_per_gpu": configured["workstations_per_gpu"], "pool_sizes": sizes,
                       "revision": configured["revision"] + ":" + key + ":" + name}
            command = {"node_id": self.config.node_id, "command_type": "configure_workstations", "payload": payload}
            command["command_id"] = "shared_capacity_" + hashlib.sha256((key + json.dumps(command, sort_keys=True)).encode()).hexdigest()[:40]
            reply = self.backends[name].command(command)
            if reply.get("accepted") is not True or any(reply.get("pool_sizes", {}).get(pool) != size for pool, size in sizes.items()):
                raise BackendError(f"{name} did not confirm shared GPU capacity")

    def _drive(self, gpu, configured, routes):
        route = routes[gpu]
        if not route.get("target"):
            return
        self._apply_capacities(route["transition_id"] + ":" + route["phase"], configured, routes)
        snapshots = self._snapshots()
        if route["phase"] == "draining":
            if not self._released(snapshots[route["owner"]], gpu, route["owner"]):
                return
            if self._busy(snapshots[route["target"]], gpu):
                raise BackendError("Target GPU already has an unrelated execution")
            route["phase"] = "activating"
            self._save_routes(routes)
            self._apply_capacities(route["transition_id"] + ":activating", configured, routes)
            snapshots = self._snapshots()
        target = snapshots[route["target"]]
        wanted = configured["pool_sizes"][self._pool(gpu)]
        if not wanted or (target.get("_reachable") and target.get("pool_sizes", {}).get(self._pool(gpu)) == wanted
                          and len(self._rows(target, gpu)) >= wanted
                          and all(row.get("state") == "idle" for row in self._rows(target, gpu))):
            routes[gpu] = {"owner": route["target"]}
            self._save_routes(routes)

    def _configure(self, command):
        if not self.config.enabled:
            return self.backends["legacy"].command(command)
        payload = command["payload"]
        default, overrides = payload.get("workstations_per_gpu"), payload.get("pool_sizes", {})
        if type(default) is not int or not 1 <= default <= 30 or not isinstance(overrides, dict):
            raise ValueError("Invalid shared workstation capacity")
        allowed = {self._pool(gpu) for gpu in self.config.shared_gpus}
        if (set(overrides) - allowed or any(type(size) is not int or not 0 <= size <= 30 for size in overrides.values())
                or not isinstance(payload.get("revision"), str)):
            raise ValueError("Invalid shared pool capacities/revision")
        configured = {"workstations_per_gpu": default, "pool_sizes": {pool: overrides.get(pool, default) for pool in allowed},
                      "revision": payload["revision"], "mode": "shared"}
        digest = hashlib.sha256(json.dumps(command, sort_keys=True).encode()).hexdigest()
        with self.lock:
            prior = self.db.execute("SELECT digest,response FROM commands WHERE id=?", (command["command_id"],)).fetchone()
            if prior:
                if prior[0] != digest:
                    raise ValueError("command_id reused with different content")
                current = self._configured()
                if current != configured:
                    return {'accepted': False, 'duplicate': True, 'message': 'Capacity command was superseded; submit a new operation ID',
                            'pool_sizes': (current or {}).get('pool_sizes', {})}
                return {**json.loads(prior[1]), "duplicate": True}
            snapshots = self._snapshots()
            if not all(s.get("_reachable") for s in snapshots.values()):
                return {"accepted": False, "message": "Both runtimes must be reachable to configure shared pools"}
            routes = self._routes()
            for gpu in self.config.shared_gpus:
                if self._busy(snapshots["legacy"], gpu) and self._busy(snapshots["custom"], gpu):
                    return {"accepted": False, "message": "Conflicting GPU occupancy; no capacity changed"}
                if gpu not in routes:
                    custom_owns = self._busy(snapshots["custom"], gpu) or (
                        snapshots["legacy"].get("pool_sizes", {}).get(self._pool(gpu)) == 0
                        and snapshots["custom"].get("pool_sizes", {}).get(self._pool(gpu), 0) > 0)
                    routes[gpu] = {"owner": "custom" if custom_owns else "legacy"}
            self._save_routes(routes)
            # Persist intent before side effects so restart cannot reopen an old owner.
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO configuration VALUES('capacity',?)", (json.dumps(configured),))
            self._apply_capacities(command["command_id"], configured, routes)
            draining = [row["workstation_id"] for snapshot in snapshots.values() for row in snapshot.get("workstations", [])
                        if row.get("execution_id") and self._identity(row)[1] > configured["pool_sizes"][self._pool(self._identity(row)[0])]]
            reply = {"accepted": True, "command_id": command["command_id"],
                     "workstations_per_gpu": default, "pool_sizes": configured["pool_sizes"], "draining_workstations": draining}
            with self.db:
                self.db.execute("INSERT INTO commands VALUES(?,?,?)", (command["command_id"], digest, json.dumps(reply)))
            return reply

    def status(self):
        if not self.config.enabled:
            return {**self.backends["legacy"].status(), "router_enabled": False}
        with self.lock:
            configured, routes = self._configured(), self._routes()
            if not configured or configured.get("mode") != "shared":
                return {**self.backends["legacy"].status(), "ready": False, "router_enabled": True, "routing_mode": "shared"}
            for gpu in self.config.shared_gpus:
                try:
                    self._drive(gpu, configured, routes)
                except BackendError:
                    pass  # Persisted transition remains closed until a later retry.
            snapshots = self._snapshots()
            legacy = snapshots["legacy"]
            shared = snapshots["custom"].get("resident_stations") is True
            result = {**deepcopy(legacy), "workstations": [], "processes": [], "resource_pools": [],
                      "custom_memory": snapshots["custom"].get("custom_memory", {}),
                      "custom_scene_routing": snapshots["custom"].get("custom_scene_routing", {}),
                      "custom_solver_profiles": snapshots["custom"].get("custom_solver_profiles", {}),
                      "pool_sizes": configured["pool_sizes"], "workstations_per_gpu": configured["workstations_per_gpu"],
                      "router_enabled": True, "routing_mode": "shared", "ready": any(s.get("_reachable") for s in snapshots.values()),
                      "handoff_ready": all(not r.get("target") for r in routes.values()), "gpu_routes": deepcopy(routes),
                      "benchmark_execution_profiles": [{"benchmark_id": CUSTOM[0], "benchmark_version": CUSTOM[1],
                                                        "resident_stations": shared, "worker_per_execution": not shared}]}
            pending = [json.loads(row[0])["payload"] for row in self.db.execute("SELECT command FROM shared_starts WHERE state IN ('pending','forwarding')")]
            for gpu in self.config.shared_gpus:
                route, pool = routes[gpu], self._pool(gpu)
                owner, transitioning = route["owner"], bool(route.get("target"))
                snapshot = snapshots[owner]
                conflict = self._busy(snapshots["legacy"], gpu) and self._busy(snapshots["custom"], gpu)
                occupied = self._busy(snapshot, gpu)
                count = configured["pool_sizes"][pool]
                active = {row["workstation_id"]: row for row in self._rows(snapshot, gpu) if row.get("execution_id")}
                gpu_pending = [item for item in pending if self._identity(item)[0] == gpu]
                names = {self._station(gpu, slot) for slot in range(1, count + 1)} | set(active) | {item['workstation_id'] for item in gpu_pending}
                logical_process = "benchmark-router-gpu-" + gpu
                selected = route.get("target") or owner
                caps = ([LEGACY_CAPABILITY] if selected == "legacy" else capabilities()) if (transitioning or occupied) else (
                    ([LEGACY_CAPABILITY] if snapshots["legacy"].get("_reachable") else [])
                    + (capabilities() if snapshots["custom"].get("ready") else []))
                unhealthy = any(row.get('state') in {'unhealthy', 'error', 'unresolved'} for row in self._rows(snapshot, gpu) if row.get('execution_id'))
                pool_ready = any(row.get('gpu_available') is True for row in self._rows(snapshot, gpu, 'resource_pools'))
                available = bool(count and not transitioning and not conflict and not unhealthy and snapshot.get("_reachable") and pool_ready)
                result["processes"].append({"process_id": logical_process, "gpu_index": gpu, "state": "running" if names else "stopped"})
                result["resource_pools"].append({"gpu_index": gpu, "gpu_available": available,
                                                "active_execution_ids": sorted({row["execution_id"] for row in active.values()})})
                for station in sorted(names):
                    row = {"workstation_id": station, "gpu_index": gpu, "process_id": logical_process,
                           "state": "preparing" if transitioning else "idle" if available else "error",
                           "benchmark_capabilities": deepcopy(caps), **deepcopy(active.get(station, {}))}
                    if conflict:
                        row.update(state="unhealthy", benchmark_capabilities=[])
                    for item in gpu_pending:
                        if item["workstation_id"] == station and station not in active:
                            row.update(**item, state="preparing", benchmark_capabilities=deepcopy(caps))
                    result["workstations"].append(row)
            legacy_pools = {self._pool(gpu) for gpu, route in routes.items() if route["owner"] == "legacy" and not route.get("target")}
            result["warm_worker_pools"] = [pool for pool in legacy.get("warm_worker_pools", []) if pool in legacy_pools]
            result["scene_routing"] = {pool: value for pool, value in legacy.get("scene_routing", {}).items() if pool in legacy_pools}
            result.pop("_reachable", None)
            return result

    def _emit_local(self, name, payload, **fields):
        event = event_envelope(name, payload, owner_node_id=self.config.node_id, **fields)
        # Caller commits the execution transition and its complete event batch.
        self.db.execute("INSERT INTO shared_events(id,body) VALUES(?,?)", (event["event_id"], json.dumps(event)))

    def command(self, command):
        kind, payload = command.get("command_type"), command.get("payload")
        if command.get("node_id") != self.config.node_id or not isinstance(payload, dict):
            raise ValueError("Invalid shared command identity")
        safe_id(command.get("command_id"))
        raw_command = json.dumps(command, sort_keys=True, separators=(',', ':'))
        with self.lock, self.db:
            seen = self.db.execute('SELECT body FROM shared_command_ids WHERE id=?', (command['command_id'],)).fetchone()
            if seen and seen[0] != raw_command:
                raise ValueError('command_id reused with different content')
            if not seen:
                self.db.execute('INSERT INTO shared_command_ids VALUES(?,?)', (command['command_id'], raw_command))
        if kind in {"configure_workstations", "reconcile_node"}:
            return self._configure(command) if kind == "configure_workstations" else self._reconcile(command)
        if kind == "reclaim_idle_worker":
            pool = payload.get("resource_pool_id")
            gpu = next((gpu for gpu in self.config.shared_gpus if self._pool(gpu) == pool), None)
            with self.lock:
                route = self._routes().get(gpu, {})
                if route.get("owner") != "legacy" or route.get("target"):
                    return {"accepted": False, "message": "No idle legacy worker owns this pool"}
                return self.backends["legacy"].command(command)
        if kind not in {"start_execution", "stop_execution"}:
            raise ValueError("Unsupported shared command")
        selected = self._route(payload)
        gpu, slot = self._identity(payload)
        execution_id = safe_id(payload.get("execution_id"))
        with self.lock:
            prior = self.db.execute("SELECT command,state,response FROM shared_starts WHERE id=?", (execution_id,)).fetchone()
            if prior:
                self._same_execution(json.loads(prior[0])['payload'], payload)
            if kind == "stop_execution":
                if prior and prior[1] in {"pending", "cancelled"}:
                    saved = json.loads(prior[0])
                    if namespace(saved["payload"]) != namespace(payload) or saved["payload"]["workstation_id"] != payload["workstation_id"]:
                        raise ValueError("Stop identity does not match pending execution")
                    if prior[1] != "cancelled":
                        with self.db:
                            self.db.execute("UPDATE shared_starts SET state='cancelled' WHERE id=?", (execution_id,))
                            self._emit_local("command_accepted", saved["payload"], command_id=saved["command_id"])
                            self._emit_local("execution_stopped", saved["payload"], command_id=command["command_id"])
                            self._emit_local("execution_released", saved["payload"], final_state="stopped")
                    return {"accepted": True}
                if not prior or prior[1] == 'forwarding':
                    probe = {**command, 'command_type': 'reconcile_node', 'payload': {'executions': [payload]}}
                    probe['command_id'] = self._derived_id(probe, 'stop_probe')
                    report = self.backends[selected].command(probe).get('executions', [])
                    if len(report) == 1 and report[0].get('execution_id') == execution_id and report[0].get('state') == 'absent' and report[0].get('cleaned') is True:
                        with self.db:
                            if prior:
                                self.db.execute("UPDATE shared_starts SET state='cancelled' WHERE id=?", (execution_id,))
                            else:
                                self.db.execute("INSERT INTO shared_starts VALUES(?,?,'cancelled',NULL)", (execution_id, json.dumps(command)))
                            self._emit_local('execution_stopped', payload, command_id=command['command_id'])
                            self._emit_local('execution_released', payload, final_state='stopped')
                        return {'accepted': True}
                response = self.backends[selected].command(command)
                if prior and prior[1] == 'forwarding' and response.get('accepted') is True:
                    with self.db:
                        self.db.execute("UPDATE shared_starts SET state='stopping' WHERE id=?", (execution_id,))
                return response
            if not self.config.enabled:
                return self.backends[selected].command(command)
            if prior:
                if prior[1] == 'cancelled' and json.loads(prior[0]).get('command_type') == 'stop_execution':
                    saved = json.loads(prior[0])['payload']
                    if namespace(saved) != namespace(payload) or saved['workstation_id'] != payload['workstation_id']:
                        raise ValueError('Cancelled execution identity does not match')
                    return {'accepted': True, 'duplicate': True, 'cancelled': True}
                if json.loads(prior[0]) != command:
                    raise ValueError("Execution identity was already used by another command")
                if prior[1] == "forwarded":
                    return {**json.loads(prior[2]), "duplicate": True}
                if prior[1] in {"cancelled", "stopping"}:
                    return {"accepted": True, "duplicate": True, "cancelled": True}
            configured, routes = self._configured(), self._routes()
            if not configured or configured.get("mode") != "shared" or slot > configured["pool_sizes"].get(self._pool(gpu), 0):
                return {"accepted": False, "message": "Shared workstation is not enabled"}
            snapshots, route = self._snapshots(), routes[gpu]
            for row in self.db.execute("SELECT command FROM shared_starts WHERE state IN ('pending','forwarding')"):
                other = json.loads(row[0])['payload']
                if other['execution_id'] != execution_id and other['workstation_id'] == payload['workstation_id']:
                    return {'accepted': False, 'message': 'Workstation is reserved by another pending execution'}
            if any(row.get('execution_id') not in (None, execution_id) and row.get('workstation_id') == payload['workstation_id']
                   for snapshot in snapshots.values() for row in self._rows(snapshot, gpu)):
                return {'accepted': False, 'message': 'Workstation is occupied by another execution'}
            if self._busy(snapshots["legacy"], gpu) and self._busy(snapshots["custom"], gpu):
                return {"accepted": False, "message": "GPU has conflicting backend ownership"}
            if route.get("target") and route["target"] != selected:
                return {"accepted": False, "message": "GPU is switching to another benchmark"}
            if route["owner"] != selected and self._busy(snapshots[route["owner"]], gpu):
                return {"accepted": False, "message": "GPU is still running another benchmark"}
            if not prior:
                with self.db:
                    self.db.execute("INSERT INTO shared_starts VALUES(?,?,'pending',NULL)", (execution_id, json.dumps(command)))
            if route["owner"] != selected and not route.get("target"):
                route.update(target=selected, phase="draining", transition_id=uuid.uuid4().hex)
                self._save_routes(routes)
            if route.get("target"):
                try:
                    self._drive(gpu, configured, routes)
                except BackendError as exc:
                    return {"accepted": False, "message": str(exc)}
                if routes[gpu].get("target"):
                    return {"accepted": False, "message": "Waiting for GPU release and target runtime readiness"}
            # Persist the uncertain-delivery boundary before the network call.
            # A timeout may happen after the backend has already started a worker.
            with self.db:
                self.db.execute("UPDATE shared_starts SET state='forwarding' WHERE id=?", (execution_id,))
            response = self.backends[selected].command(command)
            if response.get("accepted") is True:
                with self.db:
                    self.db.execute("UPDATE shared_starts SET state='forwarded',response=? WHERE id=?", (json.dumps(response), execution_id))
            else:
                with self.db:
                    self.db.execute("UPDATE shared_starts SET state='pending' WHERE id=?", (execution_id,))
            return response

    def _reconcile(self, command):
        requested = command['payload'].get('executions', [])
        if not isinstance(requested, list) or any(not isinstance(row, dict) for row in requested):
            raise ValueError('Reconciliation requires an execution array')
        local, forwarded, seen = [], [], set()
        with self.lock:
            for item in requested:
                execution_id = safe_id(item.get('execution_id'))
                if execution_id in seen:
                    raise ValueError('Duplicate reconciliation execution')
                seen.add(execution_id)
                row = self.db.execute('SELECT command,state FROM shared_starts WHERE id=?', (execution_id,)).fetchone()
                if row:
                    self._same_execution(json.loads(row[0])['payload'], item)
                if row and row[1] in {'pending', 'forwarding', 'cancelled'}:
                    saved = json.loads(row[0])['payload']
                    if namespace(item) != namespace(saved) or item.get('workstation_id') not in (None, saved['workstation_id']):
                        raise ValueError('Reconciliation identity conflicts with pending execution')
                    bid, version = namespace(saved)
                    local.append({'execution_id': execution_id, 'benchmark_id': bid, 'benchmark_version': version,
                                  'state': 'running' if row[1] != 'cancelled' else 'absent', 'cleaned': row[1] == 'cancelled'})
                else:
                    forwarded.append(item)
            if forwarded:
                local.extend(super()._reconcile({**command, 'payload': {'executions': forwarded}})['executions'])
        return {'command_id': command['command_id'], 'executions': local}

    def events(self):
        # A temporarily unavailable backend must not suppress the other's events.
        merged = []
        for name, backend in self.backends.items():
            try:
                events = backend.events()
            except BackendError:
                continue
            import base64
            for event in events:
                raw = event.get("event_id")
                if not isinstance(raw, str) or not raw or len(raw.encode()) > 4096:
                    raise BackendError("Invalid backend event ID")
                if event.get('execution_id') and event.get('event_type') in {
                    'execution_preparing', 'policy_session_bound', 'scene_ready', 'execution_started',
                    'execution_progress', 'execution_finished', 'execution_failed', 'execution_stopped', 'execution_released'
                }:
                    with self.lock, self.db:
                        row = self.db.execute("SELECT command FROM shared_starts WHERE id=? AND state='forwarding'", (event['execution_id'],)).fetchone()
                        if row:
                            saved = json.loads(row[0])['payload']
                            if self._route(saved) != name:
                                raise BackendError('Execution event came from the wrong backend')
                            self._same_execution(saved, event)
                            # Event delivery proves receipt even if the start HTTP response was lost.
                            self.db.execute("UPDATE shared_starts SET state='forwarded',response=? WHERE id=?",
                                            (json.dumps({'accepted': True}), event['execution_id']))
                key = base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")
                merged.append({**event, "event_id": f"router_{name}_{key}"})
        with self.lock:
            merged.extend({**json.loads(row[1]), "event_id": "shared_" + row[0]}
                          for row in self.db.execute("SELECT id,body FROM shared_events WHERE acked=0 ORDER BY rowid LIMIT 500"))
        return merged

    def acknowledge(self, event_ids):
        if not isinstance(event_ids, list) or any(not isinstance(value, str) for value in event_ids):
            raise ValueError("Invalid event IDs")
        super().acknowledge([value for value in event_ids if not value.startswith("shared_")])
        with self.lock, self.db:
            self.db.executemany("UPDATE shared_events SET acked=1 WHERE id=?", [(value[7:],) for value in event_ids if value.startswith("shared_")])
