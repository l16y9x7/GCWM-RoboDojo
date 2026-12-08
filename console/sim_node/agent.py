"""63-side node agent. Docker and Isaac lifecycle stay behind RuntimeClient."""
from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from typing import Any

from core.models import NodeState, ProcessState, WorkstationState, utc_now
from core.benchmark_registry import benchmark_key, supports_execution

from .config import SimNodeConfig
from .http_client import HttpApiError, RuntimeClient, SchedulerClient
from .journal import NodeJournal
from .logging import log_event
from .resource_probe import GPUProcessReading, GPUReading, NvidiaSmiProbe, host_snapshot
from .tunnel import TunnelSupervisor


class SimNodeAgent:
    OUTBOX_BATCH_SIZE = 10
    OUTBOX_MAX_BACKOFF_S = 30.0
    SCHEDULER_EVENTS = {
        "command_accepted", "execution_preparing", "scene_ready", "execution_started", "execution_progress", "resource_stable",
        "execution_finished", "execution_failed", "execution_stopped", "execution_released", "policy_session_bound",
        "node_reconciled",
        "result_registered", "result_artifact_retry", "artifacts_published", "videos_published",
        "result_artifact_publish_exhausted",
    }
    COMMAND_TYPES = {"start_execution", "stop_execution", "reconcile_node"}
    WORKSTATION_STATES = {
        "creating": WorkstationState.ERROR.value, "idle": WorkstationState.IDLE.value,
        "reserved": WorkstationState.RESERVED.value, "preparing": WorkstationState.PREPARING.value,
        "running": WorkstationState.RUNNING.value, "releasing": WorkstationState.CLEANING.value,
        "cleaning": WorkstationState.CLEANING.value, "unhealthy": WorkstationState.ERROR.value,
        "removed": WorkstationState.ERROR.value, "error": WorkstationState.ERROR.value,
    }

    def __init__(
        self,
        config: SimNodeConfig,
        *,
        logger: logging.Logger | None = None,
        scheduler: SchedulerClient | None = None,
        runtime: RuntimeClient | None = None,
        gpu_probe: NvidiaSmiProbe | None = None,
        tunnel: TunnelSupervisor | None = None,
        journal: NodeJournal | None = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("sim_node")
        self.scheduler = scheduler or SchedulerClient(
            config.scheduler_url, token=config.scheduler_token, timeout_s=config.request_timeout_s,
        )
        self.runtime = runtime or RuntimeClient(
            config.runtime_url, token=config.runtime_token, timeout_s=config.request_timeout_s,
        )
        self.gpu_probe = gpu_probe or NvidiaSmiProbe()
        self.tunnel = tunnel or TunnelSupervisor(config, self.logger)
        self.journal = journal or NodeJournal(config.state_path)
        self._stop = threading.Event()
        self._snapshot_lock = threading.RLock()
        self._heartbeat_thread: threading.Thread | None = None
        self._tunnel_thread: threading.Thread | None = None
        self._registered = False
        self._last_runtime_poll = 0.0
        self._runtime_status: dict[str, Any] = {}
        self._gpu_readings: tuple[GPUReading, ...] = ()
        self._gpu_processes: tuple[GPUProcessReading, ...] = ()
        self._gpu_stable: dict[str, bool] = {index: False for index in config.gpu_indices}
        self._gpu_history: dict[str, list[float]] = {index: [] for index in config.gpu_indices}
        self._runtime_error: str | None = None
        self._gpu_error: str | None = None
        self._last_runtime_poll_error_log = 0.0
        self._last_gpu_probe_error_log = 0.0
        self._last_runtime_success = 0.0
        self._last_host_sample = 0.0
        self._host_snapshot: dict[str, Any] = {}
        self._outbox_retry_at = 0.0
        self._outbox_failures = 0
        self._capacity_revision: str | None = None
        self._capacity_command: dict[str, Any] | None = None
        self._reclaiming: set[str] = set()
        self._refresh_after_reclaim: set[str] = set()

    def request_stop(self, *_: Any) -> None:
        self._stop.set()

    def run(self) -> None:
        log_event(self.logger, logging.INFO, "sim_node_starting", node_id=self.config.node_id,
                  scheduler_url=self.config.scheduler_url, runtime_url=self.config.runtime_url)
        try:
            while not self._stop.is_set() and not self._registered:
                if not self.tunnel.ensure_running():
                    self._stop.wait(1)
                    continue
                self._sample_host()
                try:
                    self._refresh_runtime(force=True)
                    self._register()
                except HttpApiError as exc:
                    log_event(self.logger, logging.WARNING, "node_register_failed", node_id=self.config.node_id,
                              reason=str(exc))
                    self._stop.wait(2)
            if self._stop.is_set():
                return
            self._tunnel_thread = threading.Thread(
                target=self._maintain_tunnel, name="sim-node-tunnel", daemon=True,
            )
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop, name="sim-node-heartbeat", daemon=True,
            )
            self._tunnel_thread.start()
            self._heartbeat_thread.start()
            while not self._stop.is_set():
                self._sample_host()
                self._refresh_runtime(force=False)
                self._sync_workstation_capacity()
                self._flush_outbox()
                self._poll_runtime_events()
                try:
                    commands = self.scheduler.poll_commands(
                        self.config.node_id,
                        min(self.config.command_poll_timeout_s, self.config.heartbeat_interval_s),
                    )
                    for command in commands:
                        self._dispatch_command(command)
                except HttpApiError as exc:
                    self._registered = False
                    log_event(self.logger, logging.WARNING, "scheduler_poll_failed", node_id=self.config.node_id,
                              reason=str(exc))
                    self._stop.wait(1)
        finally:
            self._stop.set()
            for thread in (self._heartbeat_thread, self._tunnel_thread):
                if thread is not None and thread is not threading.current_thread():
                    thread.join(timeout=2)
            self.tunnel.stop()
            self.journal.close()
            log_event(self.logger, logging.INFO, "sim_node_stopped", node_id=self.config.node_id)

    def _maintain_tunnel(self) -> None:
        while not self._stop.is_set():
            try:
                self.tunnel.ensure_running()
            except Exception:
                log_event(self.logger, logging.WARNING, "tunnel_supervision_failed", node_id=self.config.node_id)
                self.logger.exception("sim_node tunnel supervision failed")
            self._stop.wait(1)

    def _heartbeat_loop(self) -> None:
        interval = self.config.heartbeat_interval_s
        timeout = min(3.0, interval, self.config.request_timeout_s)
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                if not self._registered:
                    self._register(timeout_s=timeout)
                else:
                    self._heartbeat(timeout_s=timeout)
            except HttpApiError as exc:
                self._registered = False
                log_event(self.logger, logging.WARNING, "node_heartbeat_failed", node_id=self.config.node_id,
                          reason=str(exc))
            elapsed = time.monotonic() - started
            self._stop.wait(max(0.0, interval - elapsed))

    def _sample_host(self) -> None:
        readings = self.gpu_probe.sample(self.config.gpu_indices)
        sample_processes = getattr(self.gpu_probe, "sample_processes", None)
        processes = sample_processes(tuple(reading.gpu_id for reading in readings)) if sample_processes else ()
        host = host_snapshot()
        present = set()
        with self._snapshot_lock:
            self._gpu_readings = readings
            self._gpu_processes = processes
            self._host_snapshot = host
            self._last_host_sample = time.monotonic()
            for reading in readings:
                present.add(reading.gpu_index)
                history = self._gpu_history[reading.gpu_index]
                history.append(reading.memory_free_mib)
                del history[:-self.config.memory_stable_samples]
                stable_window = len(history) >= self.config.memory_stable_samples
                stable_range = max(history) - min(history) if stable_window else float("inf")
                self._gpu_stable[reading.gpu_index] = (
                    stable_window and stable_range <= self.config.memory_stable_delta_mib
                )
            for gpu_index in self.config.gpu_indices:
                if gpu_index not in present:
                    self._gpu_stable[gpu_index] = False
                    self._gpu_history[gpu_index].clear()
            self._gpu_error = "nvidia-smi returned no configured GPUs" if not readings else None
        if not readings:
            if time.monotonic() - self._last_gpu_probe_error_log > 10:
                log_event(self.logger, logging.ERROR, "gpu_probe_unavailable", node_id=self.config.node_id,
                          gpu_indices=list(self.config.gpu_indices))
                self._last_gpu_probe_error_log = time.monotonic()

    def _refresh_runtime(self, *, force: bool) -> None:
        now = time.monotonic()
        if not force and now - self._last_runtime_poll < self.config.runtime_poll_interval_s:
            return
        self._last_runtime_poll = now
        with self._snapshot_lock:
            refresh = self._refresh_after_reclaim.copy()
        try:
            status = self.runtime.status()
            if not isinstance(status.get("workstations", []), list):
                raise HttpApiError("runtime status workstations must be an array")
            if not isinstance(status.get("processes", []), list):
                raise HttpApiError("runtime status processes must be an array")
            for process in status.get("processes", []):
                if not isinstance(process, dict) or process.get("state") not in {state.value for state in ProcessState}:
                    raise HttpApiError("runtime process state is invalid")
            with self._snapshot_lock:
                self._runtime_status = status
                self._refresh_after_reclaim.difference_update(refresh)
                self._runtime_error = None
                self._last_runtime_success = time.monotonic()
        except HttpApiError as exc:
            with self._snapshot_lock:
                self._runtime_error = str(exc)
            if now - self._last_runtime_poll_error_log > 10:
                log_event(self.logger, logging.WARNING, "runtime_status_unavailable", node_id=self.config.node_id,
                          runtime_url=self.config.runtime_url, reason=str(exc))
                self._last_runtime_poll_error_log = now

    def _sync_workstation_capacity(self) -> None:
        try:
            config = self.scheduler.workstation_config(self.config.node_id)
            capacity = config.get("workstations_per_gpu")
            revision = config.get("revision")
            overrides = config.get("pool_sizes", {})
            if (isinstance(capacity, bool) or not isinstance(capacity, int)
                    or not 1 <= capacity <= 30 or not isinstance(revision, str) or not isinstance(overrides, dict)
                    or any(type(size) is not int or not 0 <= size <= 30 for size in overrides.values())):
                raise HttpApiError("scheduler workstation config is invalid")
            configured_pools = {f"{self.config.node_id}-gpu-{gpu}" for gpu in self.config.gpu_indices}
            pool_sizes = {key: size for key, size in overrides.items() if key in configured_pools}
            expected_sizes = {pool: pool_sizes.get(pool, capacity) for pool in configured_pools}

            def effective_sizes(snapshot, default):
                sizes = snapshot.get("pool_sizes", {})
                if not isinstance(sizes, dict):
                    raise HttpApiError("runtime pool capacities are invalid")
                return {pool: sizes.get(pool, default) for pool in configured_pools}

            effective_capacity = self._runtime_status.get("workstations_per_gpu")
            if (revision == self._capacity_revision and effective_capacity == capacity
                    and effective_sizes(self._runtime_status, effective_capacity) == expected_sizes):
                self._capacity_command = None
                return
            payload = {"workstations_per_gpu": capacity, "revision": revision}
            if pool_sizes:
                payload["pool_sizes"] = pool_sizes
            # A recurring value is a new operation (0 -> 1 -> 0). Reusing its
            # content hash replays a cached response instead of applying it.
            # Preserve the ID for retries of this operation until observation
            # confirms it; an agent restart may safely reapply a configuration.
            if self._capacity_command is None or self._capacity_command["payload"] != payload:
                self._capacity_command = {
                    "command_id": f"cmd_capacity_{uuid.uuid4().hex}",
                    "command_type": "configure_workstations",
                    "node_id": self.config.node_id,
                    "payload": payload,
                }
            command = self._capacity_command
            response = self.runtime.command(command)
            if response.get("accepted") is not True:
                raise HttpApiError("runtime did not accept workstation capacity")
            if effective_sizes(response, response.get("workstations_per_gpu", capacity)) != expected_sizes:
                raise HttpApiError("runtime did not apply per-GPU workstation capacities")
            self._capacity_revision = revision
            log_event(self.logger, logging.INFO, "runtime_capacity_synchronized",
                      node_id=self.config.node_id, workstations_per_gpu=capacity, pool_sizes=pool_sizes,
                      revision=revision, draining=response.get("draining_workstations", []))
        except HttpApiError as exc:
            log_event(self.logger, logging.WARNING, "runtime_capacity_sync_failed",
                      node_id=self.config.node_id, reason=str(exc))

    def _runtime_ready(self) -> bool:
        with self._snapshot_lock:
            if (self._runtime_error or self._gpu_error or not self._gpu_readings
                    or not self._runtime_snapshot_fresh() or not self._host_snapshot_fresh()):
                return False
            sampled_indices = {reading.gpu_index for reading in self._gpu_readings}
            if not set(self.config.gpu_indices).issubset(sampled_indices):
                return False
            process_indices = {
                str(item.get("gpu_index"))
                for item in self._runtime_status.get("processes", [])
                if isinstance(item, dict) and item.get("state") in {ProcessState.READY.value, ProcessState.RUNNING.value}
            }
            pool_sizes = self._runtime_status.get("pool_sizes", {})
            return self._runtime_status.get("ready") is True and all(
                pool_sizes.get(f"{self.config.node_id}-gpu-{gpu}") == 0
                or (gpu in process_indices and self._station_ids(gpu))
                for gpu in self.config.gpu_indices
            )

    def _runtime_snapshot_fresh(self) -> bool:
        max_age = max(
            self.config.runtime_poll_interval_s * 3,
            self.config.heartbeat_interval_s * 3,
        )
        return self._last_runtime_success > 0 and time.monotonic() - self._last_runtime_success <= max_age

    def _host_snapshot_fresh(self) -> bool:
        max_age = max(self.config.heartbeat_interval_s * 3, 10.0)
        return self._last_host_sample > 0 and time.monotonic() - self._last_host_sample <= max_age

    def _station_ids(self, gpu_index: str) -> tuple[str, ...]:
        return tuple(sorted(
            str(item["workstation_id"])
            for item in self._runtime_status.get("workstations", [])
            if isinstance(item, dict) and str(item.get("gpu_index")) == str(gpu_index)
            and isinstance(item.get("workstation_id"), str) and item["workstation_id"]
        ))

    def _register(self, *, timeout_s: float | None = None) -> None:
        pools, stations = self._snapshot_payload()
        state = NodeState.ONLINE.value if self._runtime_ready() else NodeState.DEGRADED.value
        response = self.scheduler.register({
            "node_id": self.config.node_id,
            "state": state,
            "resource_pools": pools,
            "workstations": stations,
            "metadata": self._metadata(),
        }, **({"timeout_s": timeout_s} if timeout_s is not None else {}))
        self._registered = True
        log_event(self.logger, logging.INFO, "node_registered", node_id=self.config.node_id,
                  state=response.get("state", state), gpu_count=len(pools), workstation_count=len(stations))

    def _heartbeat(self, *, timeout_s: float | None = None) -> None:
        pools, stations = self._snapshot_payload()
        ready = self._runtime_ready()
        state = NodeState.ONLINE.value if ready else NodeState.DEGRADED.value
        payload = {
            "state": state,
            "resource_pools": pools,
            "metadata": self._metadata(),
        }
        if self._runtime_snapshot_fresh() and not self._runtime_error:
            payload["workstations"] = stations
        response = self.scheduler.heartbeat(self.config.node_id, payload,
                                             **({"timeout_s": timeout_s} if timeout_s is not None else {}))
        hint = response.get("reclaim_idle_worker")
        if isinstance(hint, dict):
            self._request_reclaim(hint)
        log_event(self.logger, logging.DEBUG, "node_heartbeat_sent", node_id=self.config.node_id,
                  state=response.get("state", state), gpu_count=len(pools), workstation_count=len(stations))

    def _request_reclaim(self, hint):
        pool = hint.get("resource_pool_id")
        gpu = next((g for g in self.config.gpu_indices if pool == f"{self.config.node_id}-gpu-{g}"), None)
        with self._snapshot_lock:
            if gpu is None or gpu in self._reclaiming or gpu in self._refresh_after_reclaim:
                return
            self._reclaiming.add(gpu)
        # Docker shutdown must not block heartbeats or other GPUs' command delivery.
        threading.Thread(target=self._reclaim_idle_worker, args=(gpu, hint), daemon=True).start()

    def _reclaim_idle_worker(self, gpu, hint):
        try:
            response = self.runtime.command({
                "command_id": f"cmd_reclaim_{gpu}", "command_type": "reclaim_idle_worker",
                "node_id": self.config.node_id, "payload": hint,
            })
            log_event(self.logger, logging.INFO, "idle_worker_reclaim", gpu_index=gpu,
                      generation=hint.get("generation"), accepted=response.get("accepted"),
                      reason=response.get("message"))
        except HttpApiError as exc:
            log_event(self.logger, logging.WARNING, "idle_worker_reclaim_failed", gpu_index=gpu, reason=str(exc))
        finally:
            # Require fresh cold/warm metadata and a new stable memory window,
            # even if the HTTP response was lost during shutdown.
            with self._snapshot_lock:
                self._gpu_history[gpu].clear()
                self._gpu_stable[gpu] = False
                self._refresh_after_reclaim.add(gpu)
                self._reclaiming.discard(gpu)

    def _snapshot_payload(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        with self._snapshot_lock:
            return self._snapshot_payload_locked()

    def _snapshot_payload_locked(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        runtime_pools = {}
        for item in self._runtime_status.get("resource_pools", []):
            if isinstance(item, dict):
                # The runtime uses the host GPU index. Older snapshots may supply only a UUID.
                for key in ("gpu_index", "gpu_id"):
                    if item.get(key) is not None:
                        runtime_pools[str(item[key])] = item
        runtime_stations = {item.get("workstation_id"): item for item in self._runtime_status.get("workstations", [])
                            if isinstance(item, dict)}
        runtime_processes = {str(item.get("gpu_index")): item for item in self._runtime_status.get("processes", [])
                             if isinstance(item, dict) and item.get("gpu_index") is not None}
        ready = self._runtime_ready()
        pools = []
        stations = []
        active_by_gpu: dict[str, set[str]] = {gpu: set() for gpu in self.config.gpu_indices}
        for station_id, station in runtime_stations.items():
            gpu_index = str(station.get("gpu_index", ""))
            if gpu_index in active_by_gpu and station.get("execution_id"):
                active_by_gpu[gpu_index].add(str(station["execution_id"]))
        for reading in self._gpu_readings:
            pool_id = reading.resource_pool_id(self.config.node_id)
            runtime_pool = runtime_pools.get(reading.gpu_index) or runtime_pools.get(reading.gpu_id, {})
            active_ids = set(active_by_gpu.get(reading.gpu_index, set()))
            pool_execution_ids = runtime_pool.get("active_execution_ids", [])
            if isinstance(pool_execution_ids, list):
                active_ids.update(value for value in pool_execution_ids if isinstance(value, str) and value)
            stable = self._gpu_stable.get(reading.gpu_index, False) and ready
            if (runtime_pool.get("memory_stable") is False or reading.gpu_index in self._reclaiming
                    or reading.gpu_index in self._refresh_after_reclaim):
                stable = False
            pool_payload = {
                "resource_pool_id": pool_id, "gpu_id": reading.gpu_id,
                "memory_total_mib": reading.memory_total_mib,
                "memory_used_mib": reading.memory_used_mib,
                "memory_free_mib": reading.memory_free_mib,
                "utilization_percent": reading.utilization_percent,
                "observed_at": reading.observed_at,
                "memory_stable": stable,
                "active_execution_ids": sorted(active_ids),
                "gpu_available": runtime_pool.get("gpu_available", True) is True,
            }
            if runtime_pool.get("gpu_error"):
                pool_payload["gpu_error"] = str(runtime_pool["gpu_error"])[:1000]
            stabilizing_execution_id = runtime_pool.get("stabilizing_execution_id")
            if stabilizing_execution_id is not None:
                pool_payload["stabilizing_execution_id"] = stabilizing_execution_id
            pools.append(pool_payload)
            for station_id in self._station_ids(reading.gpu_index):
                runtime_station = runtime_stations.get(station_id)
                state = self.WORKSTATION_STATES.get(runtime_station.get("state"), "error") if runtime_station else "error"
                process = runtime_processes.get(str(reading.gpu_index))
                process_ready = self._runtime_snapshot_fresh() and not self._runtime_error \
                    and process is not None and process.get("state") in {
                    ProcessState.READY.value, ProcessState.RUNNING.value,
                }
                if not process_ready:
                    state = WorkstationState.ERROR.value
                station_payload: dict[str, Any] = {
                    "workstation_id": station_id,
                    "resource_pool_id": pool_id,
                    "state": state,
                }
                if runtime_station:
                    station_payload["process_id"] = runtime_station.get("process_id")
                    station_payload["execution_id"] = runtime_station.get("execution_id")
                stations.append(station_payload)
        return pools, stations

    def _metadata(self) -> dict[str, Any]:
        with self._snapshot_lock:
            return {
                "agent": "robodojo-go-sim-node",
                "agent_version": "0.1.0",
                "runtime_ready": self._runtime_ready(),
                "runtime_error": self._runtime_error,
                "gpu_error": self._gpu_error,
                "runtime": self._runtime_status,
                "host": self._host_snapshot,
                "gpu_samples": [
                    {
                        "gpu_id": reading.gpu_id,
                        "gpu_index": reading.gpu_index,
                        "memory_total_mib": reading.memory_total_mib,
                        "memory_used_mib": reading.memory_used_mib,
                        "memory_free_mib": reading.memory_free_mib,
                        "utilization_percent": reading.utilization_percent,
                        "observed_at": reading.observed_at,
                    }
                    for reading in self._gpu_readings
                ],
                "gpu_processes": [
                    {
                        "gpu_id": process.gpu_id,
                        "pid": process.pid,
                        "process_name": process.process_name,
                        "used_memory_mib": process.used_memory_mib,
                    }
                    for process in self._gpu_processes
                ],
                "gpu_indices": list(self.config.gpu_indices),
            }

    def _dispatch_command(self, command: dict[str, Any]) -> None:
        command_id = command.get("command_id")
        command_type = command.get("command_type")
        payload = command.get("payload")
        if not isinstance(command_id, str) or not isinstance(command_type, str) or not isinstance(payload, dict):
            log_event(self.logger, logging.ERROR, "command_rejected", node_id=self.config.node_id,
                      reason="invalid scheduler command envelope")
            return
        reason = self._command_validation_error(command, command_id, command_type, payload)
        if reason:
            log_event(self.logger, logging.ERROR, "command_rejected", node_id=self.config.node_id,
                      command_id=command_id, command_type=command_type, reason=reason)
            return
        self.journal.record_command(command, utc_now())
        prior = self.journal.command(command_id)
        if prior and prior["payload"] != command:
            log_event(self.logger, logging.ERROR, "command_id_collision", node_id=self.config.node_id,
                      command_id=command_id, command_type=command_type)
            return
        if prior and prior["state"] in {"accepted", "completed"}:
            return
        try:
            response = self.runtime.command(command)
        except HttpApiError as exc:
            self.journal.set_command_state(command_id, "waiting_runtime", None, utc_now())
            log_event(self.logger, logging.WARNING, "runtime_command_unavailable", node_id=self.config.node_id,
                      command_id=command_id, command_type=command_type, reason=str(exc))
            return
        if command_type != "reconcile_node" and response.get("accepted") is not True:
            self.journal.set_command_state(command_id, "waiting_runtime", response, utc_now())
            log_event(self.logger, logging.WARNING, "runtime_command_rejected", node_id=self.config.node_id,
                      command_id=command_id, command_type=command_type,
                      reason=response.get("message", "runtime did not accept command"))
            return
        self.journal.set_command_state(command_id, "accepted", response, utc_now())
        log_event(self.logger, logging.INFO, "runtime_command_accepted", node_id=self.config.node_id,
                  command_id=command_id, command_type=command_type,
                  execution_id=payload.get("execution_id"))
        if command_type == "reconcile_node":
            self._reconciliation_event(command, response)
        elif response.get("accepted") is True:
            self._queue_event({
                "event_id": f"evt_command_accepted_{command_id}",
                "event_type": "command_accepted", "command_id": command_id,
                "execution_id": payload.get("execution_id"), **self._identity_fields(payload),
            })

    def _command_validation_error(
        self, command: dict[str, Any], command_id: str, command_type: str, payload: dict[str, Any],
    ) -> str | None:
        if not command_id.strip():
            return "command_id must be non-empty"
        if command.get("node_id") != self.config.node_id:
            return "command node_id does not match this node"
        if command_type not in self.COMMAND_TYPES:
            return f"unsupported command_type: {command_type}"
        if command_type == "reconcile_node":
            executions = payload.get("executions", [])
            if not isinstance(executions, list) or any(not isinstance(item, dict) for item in executions):
                return "reconcile_node executions must be an array of objects"
            return None

        required = ("execution_id", "workstation_id")
        if command_type == "start_execution":
            required += (
                "batch_id", "item_id", "simulation_run_id", "resource_pool_id",
                "task_name", "policy_id",
            )
        missing = [
            name for name in required
            if not isinstance(payload.get(name), str) or not payload[name].strip()
        ]
        if missing:
            return f"missing command identity: {', '.join(missing)}"
        workstation_id = payload["workstation_id"]
        stations_by_gpu = {gpu: self._station_ids(gpu) for gpu in self.config.gpu_indices}
        configured = {station for stations in stations_by_gpu.values() for station in stations}
        if workstation_id not in configured:
            return "workstation_id is not configured on this node"
        if command_type == "start_execution":
            gpu_index = next(
                gpu for gpu in self.config.gpu_indices
                if workstation_id in stations_by_gpu[gpu]
            )
            expected_pool_id = f"{self.config.node_id}-gpu-{gpu_index}"
            if payload["resource_pool_id"] != expected_pool_id:
                return "resource_pool_id does not match workstation GPU"
            try:
                benchmark_key(payload)
                if not supports_execution(self._runtime_status, workstation_id, payload, payload["task_name"]):
                    return "runtime does not support this benchmark version and task"
            except ValueError as exc:
                return str(exc)
        return None

    def _poll_runtime_events(self) -> None:
        try:
            events = self.runtime.poll_events()
        except HttpApiError as exc:
            if self._runtime_error is None:
                log_event(self.logger, logging.DEBUG, "runtime_event_poll_failed", node_id=self.config.node_id,
                          reason=str(exc))
            return
        acknowledged: list[str] = []
        for event in events:
            if not isinstance(event, dict):
                continue
            event_id = event.get("event_id")
            if not isinstance(event_id, str) or not event_id:
                log_event(self.logger, logging.ERROR, "runtime_event_missing_id", node_id=self.config.node_id,
                          observed_event_type=event.get("event_type"))
                continue
            event_type = event.get("event_type")
            if event_type not in self.SCHEDULER_EVENTS:
                log_event(self.logger, logging.DEBUG, "runtime_event_observed", node_id=self.config.node_id,
                          observed_event_type=event_type, event_id=event_id)
                acknowledged.append(event_id)
                continue
            payload = dict(event)
            payload.setdefault("node_id", self.config.node_id)
            self._queue_event(payload)
            acknowledged.append(event_id)
        try:
            self.runtime.acknowledge_events(acknowledged)
        except HttpApiError as exc:
            log_event(self.logger, logging.WARNING, "runtime_event_ack_failed", node_id=self.config.node_id,
                      event_ids=acknowledged, reason=str(exc))

    def _reconciliation_event(self, command: dict[str, Any], response: dict[str, Any]) -> None:
        payload = command["payload"]
        executions = response.get("executions", [])
        if not isinstance(executions, list):
            log_event(self.logger, logging.ERROR, "reconcile_result_invalid", node_id=self.config.node_id,
                      command_id=command["command_id"])
            return
        pools, _ = self._snapshot_payload()
        self._queue_event({
            "event_id": f"evt_reconciled_{command['command_id']}",
            "event_type": "node_reconciled", "command_id": command["command_id"],
            "executions": executions, "resource_pools": pools,
        })
        self.journal.set_command_state(command["command_id"], "completed", response, utc_now())
        log_event(self.logger, logging.INFO, "node_reconciliation_queued", node_id=self.config.node_id,
                  command_id=command["command_id"], execution_count=len(executions))

    @staticmethod
    def _identity_fields(payload: dict[str, Any]) -> dict[str, Any]:
        names = (
            "batch_id", "item_id", "execution_id", "simulation_run_id", "workstation_id",
            "resource_pool_id", "process_id", "gpu_id", "policy_id", "policy_instance_id",
            "policy_session_id", "benchmark_id", "benchmark_version",
        )
        return {name: payload[name] for name in names if payload.get(name) is not None}

    def _queue_event(self, event: dict[str, Any]) -> None:
        event.setdefault("node_id", self.config.node_id)
        event.setdefault("occurred_at", utc_now())
        self.journal.enqueue(event, utc_now())
        log_event(self.logger, logging.DEBUG, "node_event_queued", node_id=self.config.node_id,
                  queued_event_type=event.get("event_type"), event_id=event.get("event_id"))

    def _flush_outbox(self) -> None:
        if time.monotonic() < self._outbox_retry_at:
            return
        events = self.journal.pending(limit=self.OUTBOX_BATCH_SIZE)
        for event in events:
            event = self._release_event_with_gpu_sample(event)
            if event is None:
                self._defer_outbox_retry()
                return
            try:
                result = self.scheduler.event(self.config.node_id, event)
            except HttpApiError as exc:
                if exc.status is not None and 400 <= exc.status < 500 and exc.status not in {408, 425, 429}:
                    self.journal.reject_event(event["event_id"], str(exc), utc_now())
                    log_event(self.logger, logging.ERROR, "node_event_dead_lettered",
                              node_id=self.config.node_id, failed_event_type=event.get("event_type"),
                              event_id=event.get("event_id"), status=exc.status, reason=str(exc))
                    continue
                log_event(self.logger, logging.WARNING, "node_event_delivery_failed", node_id=self.config.node_id,
                          failed_event_type=event.get("event_type"), event_id=event.get("event_id"), reason=str(exc))
                self._defer_outbox_retry()
                return
            if result.get("accepted"):
                self.journal.mark_delivered(event["event_id"])
                log_event(self.logger, logging.DEBUG, "node_event_delivered", node_id=self.config.node_id,
                          delivered_event_type=event.get("event_type"), event_id=event.get("event_id"))
                if event.get("event_type") == "node_reconciled":
                    log_event(self.logger, logging.INFO, "node_reconciliation_acknowledged",
                              node_id=self.config.node_id, event_id=event["event_id"],
                              command_id=event.get("command_id"))
            else:
                self.journal.reject_event(event["event_id"], "scheduler did not confirm event", utc_now())
                log_event(
                    self.logger, logging.ERROR, "node_event_dead_lettered", node_id=self.config.node_id,
                    failed_event_type=event.get("event_type"), event_id=event.get("event_id"),
                    reason=str(result),
                )
        if events:
            self._outbox_failures = 0
            self._outbox_retry_at = 0.0

    def _release_event_with_gpu_sample(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """Complete cleanup events with measured host memory before delivery.

        Some runtimes own worker cleanup but have no host GPU probe. Their
        durable release events can omit memory telemetry; a cached heartbeat
        from before cleanup is not a valid replacement for a fresh sample.
        """
        memory_free = event.get("memory_free_mib")
        if event.get("event_type") != "execution_released" or (
            not isinstance(memory_free, bool) and isinstance(memory_free, (int, float))
            and math.isfinite(memory_free) and memory_free >= 0
        ):
            return event
        gpu_index = next((index for index in self.config.gpu_indices
                          if event.get("resource_pool_id") == f"{self.config.node_id}-gpu-{index}"), None)
        if gpu_index is None:
            # Unknown identities still go through scheduler validation. Never
            # repair a pool identity by choosing another GPU's memory reading.
            return event
        try:
            readings = self.gpu_probe.sample((gpu_index,))
            for reading in readings:
                if reading.resource_pool_id(self.config.node_id) != event["resource_pool_id"]:
                    continue
                free, total = reading.memory_free_mib, reading.memory_total_mib
                if (isinstance(free, bool) or isinstance(total, bool)
                        or not isinstance(free, (int, float)) or not isinstance(total, (int, float))
                        or not math.isfinite(free) or not math.isfinite(total) or not 0 <= free <= total):
                    continue
                return {**event, "memory_free_mib": free, "observed_at": reading.observed_at}
        except Exception as exc:
            reason = str(exc)
        else:
            reason = "no valid reading for the released execution's GPU"
        log_event(self.logger, logging.WARNING, "release_gpu_sample_unavailable",
                  node_id=self.config.node_id, event_id=event.get("event_id"),
                  resource_pool_id=event.get("resource_pool_id"), reason=reason)
        # Keep the original journal entry pending, even after runtime ack. A
        # retry (including after node restart) samples again before forwarding.
        return None

    def _defer_outbox_retry(self) -> None:
        delay = min(2 ** self._outbox_failures, self.OUTBOX_MAX_BACKOFF_S)
        self._outbox_failures += 1
        self._outbox_retry_at = time.monotonic() + delay
        log_event(self.logger, logging.INFO, "node_outbox_retry_scheduled", node_id=self.config.node_id,
                  delay_s=delay, consecutive_failures=self._outbox_failures)
