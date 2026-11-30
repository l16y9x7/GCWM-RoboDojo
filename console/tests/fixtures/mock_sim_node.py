"""Test-only simulator-free node fixture for scheduler API tests."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

from datetime import datetime, timezone


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class HTTPClient:
    def __init__(self, base_url: str, token: str | None = None, timeout_s: float = 35):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout_s = timeout_s

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        return json.loads(raw) if raw else {}


class MockSimNode:
    def __init__(
        self,
        *,
        base_url: str,
        node_id: str = "mock-node-63",
        gpus: tuple[str, ...] = ("2", "3"),
        workstations_per_gpu: int = 2,
        memory_total_mib: float = 81920,
        initial_free_mib: float = 70000,
        memory_per_execution_mib: float = 6000,
        duration_s: float = 0.5,
        fail_tasks: tuple[str, ...] = (),
        token: str | None = None,
        policy_url: str | None = None,
        policy_token: str | None = None,
    ):
        self.client = HTTPClient(base_url, token)
        self.policy_client = HTTPClient(policy_url, policy_token) if policy_url else None
        self.node_id = node_id
        self.gpus = tuple(gpus)
        self.workstations_per_gpu = workstations_per_gpu
        self.memory_total_mib = memory_total_mib
        self.memory_per_execution_mib = memory_per_execution_mib
        self.duration_s = duration_s
        self.fail_tasks = set(fail_tasks)
        self._memory_free = {gpu: initial_free_mib for gpu in self.gpus}
        self._active: dict[str, set[str]] = {gpu: set() for gpu in self.gpus}
        self._stabilizing: dict[str, set[str]] = {gpu: set() for gpu in self.gpus}
        self.max_active_per_gpu: dict[str, int] = {gpu: 0 for gpu in self.gpus}
        self._workstation_gpu: dict[str, str] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._stop_events: dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()

    def register(self) -> None:
        pools = []
        workstations = []
        for gpu in self.gpus:
            pool_id = f"{self.node_id}-gpu-{gpu}"
            pools.append({
                "resource_pool_id": pool_id, "gpu_id": gpu,
                "memory_total_mib": self.memory_total_mib,
                "memory_free_mib": self._memory_free[gpu], "memory_stable": True,
            })
            for index in range(1, self.workstations_per_gpu + 1):
                workstation_id = f"{self.node_id}-gpu-{gpu}-ws-{index:02d}"
                self._workstation_gpu[workstation_id] = gpu
                workstations.append({"workstation_id": workstation_id, "resource_pool_id": pool_id})
        self.client.request("POST", "/v1/nodes", {
            "node_id": self.node_id, "resource_pools": pools, "workstations": workstations,
            "metadata": {"agent": "mock-sim-node", "simulator": None},
        })

    def run(self, *, poll_timeout_s: float = 5) -> None:
        self.register()
        while not self._stop.is_set():
            query = urllib.parse.urlencode({"timeout_s": poll_timeout_s})
            try:
                self._heartbeat()
                response = self.client.request("GET", f"/v1/nodes/{self.node_id}/commands?{query}")
                for command in response.get("commands", []):
                    command_type = command.get("command_type")
                    execution_id = command.get("payload", {}).get("execution_id")
                    if command_type == "stop_execution":
                        with self._lock:
                            stop_event = self._stop_events.get(execution_id)
                        self._event("command_accepted", command_id=command["command_id"],
                                    execution_id=execution_id, _command_payload=command["payload"])
                        if stop_event:
                            stop_event.set()
                        continue
                    if command_type != "start_execution":
                        continue
                    with self._lock:
                        if execution_id in self._threads:
                            continue
                        gpu = self._workstation_gpu[command["payload"]["workstation_id"]]
                        self._stabilizing[gpu].add(execution_id)
                        self._stop_events[execution_id] = threading.Event()
                        thread = threading.Thread(target=self._run_execution, args=(command,), daemon=True)
                        self._threads[execution_id] = thread
                        thread.start()
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"mock sim_node communication error: {exc}", flush=True)
                self._stop.wait(1)

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            threads = list(self._threads.values())
        for thread in threads:
            thread.join(timeout=max(self.duration_s + 2, 3))

    def _heartbeat(self) -> None:
        pools = []
        with self._lock:
            for gpu in self.gpus:
                pools.append({
                    "resource_pool_id": f"{self.node_id}-gpu-{gpu}",
                    "memory_free_mib": self._memory_free[gpu],
                    "memory_stable": not self._stabilizing[gpu],
                    "stabilizing_execution_id": next(iter(self._stabilizing[gpu]), None),
                    "active_execution_ids": sorted(self._active[gpu]),
                })
        self.client.request("POST", f"/v1/nodes/{self.node_id}/heartbeat", {"resource_pools": pools})

    def _event(self, event_type: str, **payload: Any) -> None:
        context = payload.pop("_command_payload", {})
        identity_fields = (
            "batch_id", "item_id", "execution_id", "simulation_run_id",
            "node_id", "resource_pool_id", "workstation_id", "process_id", "gpu_id",
            "policy_id", "policy_instance_id", "policy_session_id", "config_version",
        )
        body = {
            "event_id": "evt_" + uuid.uuid4().hex, "event_type": event_type,
            **{name: context[name] for name in identity_fields if context.get(name) is not None},
            **payload,
        }
        self.client.request("POST", f"/v1/nodes/{self.node_id}/events", body)

    def _run_execution(self, command: dict[str, Any]) -> None:
        command_payload = command["payload"]
        execution_id = command_payload["execution_id"]
        gpu = self._workstation_gpu[command_payload["workstation_id"]]
        context = {"_command_payload": command_payload}
        self._event("command_accepted", command_id=command["command_id"], execution_id=execution_id, **context)
        self._event("execution_preparing", execution_id=execution_id, **context)
        with self._lock:
            self._memory_free[gpu] = max(0, self._memory_free[gpu] - self.memory_per_execution_mib)
            self._active[gpu].add(execution_id)
            self._stabilizing[gpu].discard(execution_id)
            self.max_active_per_gpu[gpu] = max(self.max_active_per_gpu[gpu], len(self._active[gpu]))
            memory_free = self._memory_free[gpu]
            active = sorted(self._active[gpu])
        self._event(
            "resource_stable", execution_id=execution_id,
            resource_pool_id=command_payload["resource_pool_id"],
            memory_free_mib=memory_free, active_execution_ids=active,
            observed_at=utc_now(), **context,
        )
        started = utc_now()
        self._event("execution_started", execution_id=execution_id, started_at=started, **context)
        policy_error = None
        if self.policy_client:
            try:
                self._exercise_policy(command_payload)
            except (OSError, RuntimeError, ValueError) as exc:
                policy_error = str(exc)
                print(f"policy mock exchange failed for {command_payload['item_id']}: {exc}", flush=True)
        stop_event = self._stop_events[execution_id]
        stopped = stop_event.wait(self.duration_s)
        if stopped:
            self._event("execution_stopped", execution_id=execution_id, finished_at=utc_now(), **context)
        else:
            success = command_payload["task_name"] not in self.fail_tasks and policy_error is None
            result = {"success": success, "source": "mock_sim_node", "task_name": command_payload["task_name"]}
            if policy_error:
                result["error"] = {"code": "policy_mock_exchange_failed", "message": policy_error}
            self._event(
                "execution_finished", execution_id=execution_id,
                finished_at=utc_now(), duration_seconds=self.duration_s,
                result=result,
                **context,
            )
        with self._lock:
            self._active[gpu].discard(execution_id)
            self._memory_free[gpu] = min(self.memory_total_mib, self._memory_free[gpu] + self.memory_per_execution_mib)
            memory_free = self._memory_free[gpu]
            active = sorted(self._active[gpu])
        self._event(
            "execution_released", execution_id=execution_id,
            resource_pool_id=command_payload["resource_pool_id"],
            memory_free_mib=memory_free, active_execution_ids=active,
            observed_at=utc_now(), **context,
        )
        with self._lock:
            self._stop_events.pop(execution_id, None)
        outcome = "stopped" if stopped else ("succeeded" if success else "failed")
        print(f"{command_payload['item_id']} {command_payload['task_name']} {outcome} on GPU {gpu}", flush=True)

    def _exercise_policy(self, payload: dict[str, Any]) -> None:
        run_id = payload["simulation_run_id"]
        session_id = payload.get("policy_session_id") or f"policy_session_{payload['execution_id']}"
        workstation_id = payload["workstation_id"]
        policy_instance_id = payload.get("policy_instance_id") or "policy_instance_mock"
        identity = {
            "batch_id": payload["batch_id"], "item_id": payload["item_id"],
            "execution_id": payload["execution_id"], "simulation_run_id": run_id,
            "node_id": self.node_id, "workstation_id": workstation_id,
            "resource_pool_id": payload["resource_pool_id"],
            "policy_id": payload["policy_id"], "policy_instance_id": policy_instance_id,
            "policy_session_id": session_id,
        }
        self.policy_client.request("POST", "/v1/mock-sessions", {"identity": identity})
        observation = {
            "schema_version": "v1", "identity": identity, "sequence": 1,
            "observed_at": utc_now(), "observation": {"state": {
                "left_arm_joint_state": [0.0] * 6, "left_ee_joint_state": [0.0],
                "right_arm_joint_state": [0.0] * 6, "right_ee_joint_state": [0.0],
            }, "vision": {}},
        }
        self.policy_client.request(
            "POST", f"/v1/policy-sessions/{session_id}/observations", observation,
        )
        action = self.policy_client.request(
            "GET", f"/v1/policy-sessions/{session_id}/actions?timeout_s=5",
        )
        action_identity = action.get("identity", {}) if action else {}
        if (
            not action
            or action_identity.get("simulation_run_id") != run_id
            or action_identity.get("workstation_id") != workstation_id
            or action_identity.get("policy_session_id") != session_id
        ):
            raise RuntimeError(f"policy action missing or identity mismatch for {run_id}")
        self.policy_client.request(
            "POST", f"/v1/policy-sessions/{session_id}/end", {"result": {"status": "mock_step_complete"}},
        )
        print(f"policy action received for {payload['item_id']} ({run_id})", flush=True)
