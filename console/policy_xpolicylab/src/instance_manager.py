"""Lifecycle management for 211-side XPolicyLab policy processes."""

from __future__ import annotations

import errno
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock
from typing import Callable, Mapping

from core.models import PolicyInstance, PolicyInstanceState, utc_now

_LOG = logging.getLogger(__name__)
_MAX_PORT_ATTEMPTS = 3


def _owns_listener(group: int, host: str, port: int) -> bool:
    """A TCP connection alone can succeed against a competing server."""
    address = socket.inet_aton(socket.gethostbyname(host))
    local = int.from_bytes(address, sys.byteorder)
    listeners = set()
    with open("/proc/net/tcp", encoding="ascii") as sockets:
        for line in sockets:
            fields = line.split()
            if fields[3] != "0A":  # TCP_LISTEN
                continue
            ip, number = fields[1].split(":")
            if int(number, 16) == port and int(ip, 16) in (0, local):
                listeners.add(f"socket:[{fields[9]}]")
    if not listeners:
        return False
    # A wrapper can launch the actual listener as a child in the same group.
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if os.getpgid(int(entry.name)) != group:
                continue
            for fd in (entry / "fd").iterdir():
                try:
                    if os.readlink(fd) in listeners:
                        return True
                except FileNotFoundError:
                    continue
        except (ProcessLookupError, FileNotFoundError, PermissionError):
            continue
    return False


def _port_collision(spec: PolicyLaunchSpec, log_start: int) -> bool:
    # The competing socket may already be gone when the failed child exits.
    try:
        with socket.socket() as probe:
            probe.bind((spec.host, spec.port))
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            return True
    if spec.log_path:
        try:
            with open(spec.log_path, "rb") as log:
                log.seek(max(log_start, os.fstat(log.fileno()).st_size - 16384))
                return any(b"address already in use" in line.lower()
                           and re.search(rb"\b%d\b" % spec.port, line) for line in log)
        except OSError:
            pass
    return False


class PolicyLaunchError(RuntimeError):
    """Raised when a policy process cannot reach the ready state."""

    def __init__(self, instance: PolicyInstance):
        self.instance = instance
        message = instance.error.get("message", "policy launch failed") if instance.error else "policy launch failed"
        super().__init__(message)


@dataclass(frozen=True)
class PolicyLaunchSpec:
    """Explicit command and endpoint information for one policy instance."""

    command: tuple[str, ...]
    port: int
    host: str = "127.0.0.1"
    cwd: str | None = None
    env: Mapping[str, str] | None = None
    log_path: str | None = None
    ready_timeout_s: float = 30.0
    poll_interval_s: float = 0.1
    environment_id: str | None = None
    port_count: int = 1
    max_instances: int = 1

    def __post_init__(self) -> None:
        if not self.command or not all(isinstance(item, str) and item for item in self.command):
            raise ValueError("command must contain non-empty strings")
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        if isinstance(self.port_count, bool) or self.port_count < 1 or self.port + self.port_count > 65536:
            raise ValueError("port_count must describe a valid port range")
        if isinstance(self.max_instances, bool) or not isinstance(self.max_instances, int) or self.max_instances < 1:
            raise ValueError("max_instances must be a positive integer")
        if self.port_count > 1 and not any("{policy_port}" in part for part in self.command):
            raise ValueError("a multi-port launch command must contain the {policy_port} placeholder")
        if not self.host:
            raise ValueError("host is required")
        if self.ready_timeout_s < 0 or self.poll_interval_s <= 0:
            raise ValueError("invalid readiness timing")
        if self.environment_id is not None and (
            not isinstance(self.environment_id, str) or not self.environment_id.strip()
        ):
            raise ValueError("environment_id cannot be empty")


@dataclass
class _ManagedProcess:
    instance: PolicyInstance
    process: subprocess.Popen[bytes]
    log_handle: object | None = None


ReadyProbe = Callable[[PolicyInstance], bool]


class PolicyInstanceManager:
    """Start, probe, stop and account for policy processes owned by 211.

    Processes are launched without a shell in their own process group. This
    prevents a policy wrapper from surviving after the instance is stopped and
    avoids treating unrelated processes as resources owned by the platform.
    """

    def __init__(self, *, ready_probe: ReadyProbe | None = None) -> None:
        self._ready_probe = ready_probe
        self._instances: dict[str, _ManagedProcess] = {}
        self._reserved_ports: set[int] = set()
        self._lock = RLock()

    def start(self, policy_id: str, spec: PolicyLaunchSpec) -> PolicyInstance:
        if not policy_id:
            raise ValueError("policy_id is required")
        attempted: set[int] = set()
        deadline = time.monotonic() + spec.ready_timeout_s
        while True:
            with self._lock:
                port = self._select_port(spec, attempted)
                self._reserved_ports.add(port)
            attempted.add(port)
            try:
                return self._start_on_port(policy_id, spec, port, deadline)
            except PolicyLaunchError as exc:
                if (exc.instance.error["code"] != "port_collision"
                        or len(attempted) >= min(spec.port_count, _MAX_PORT_ATTEMPTS)
                        or time.monotonic() >= deadline):
                    raise
                _LOG.warning("Policy %s lost port %s during startup, trying another port", policy_id, port)

    def _start_on_port(self, policy_id: str, spec: PolicyLaunchSpec, port: int,
                       deadline: float) -> PolicyInstance:
        instance_id = f"policy_instance_{uuid.uuid4().hex}"
        spec = replace(
            spec,
            command=tuple(part.replace("{policy_port}", str(port)) for part in spec.command),
            port=port,
            port_count=1,
        )
        instance = PolicyInstance(
            policy_instance_id=instance_id,
            policy_id=policy_id,
            state=PolicyInstanceState.STARTING,
            started_at=utc_now(),
            host=spec.host,
            port=spec.port,
            environment_id=spec.environment_id,
        )
        log_handle = None
        log_start = 0
        try:
            if spec.cwd is not None and not Path(spec.cwd).is_dir():
                raise FileNotFoundError(f"policy cwd does not exist: {spec.cwd}")
            environment = os.environ.copy()
            if spec.env:
                environment.update({str(key): str(value) for key, value in spec.env.items()})
            if spec.log_path:
                log_path = Path(spec.log_path)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_handle = log_path.open("ab", buffering=0)
                log_start = log_handle.tell()
            process = subprocess.Popen(
                list(spec.command),
                cwd=spec.cwd,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log_handle if log_handle is not None else subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception as exc:
            if log_handle is not None:
                log_handle.close()
            failed = self._failed(instance, "launch_error", str(exc))
            with self._lock:
                self._reserved_ports.discard(spec.port)
                self._instances[instance_id] = _ManagedProcess(failed, _dead_process(), None)
            raise PolicyLaunchError(failed) from exc

        managed = _ManagedProcess(instance, process, log_handle)
        with self._lock:
            self._instances[instance_id] = managed
        failure = None
        try:
            ready = self._wait_ready(managed, spec, deadline)
        except OSError as exc:
            ready = False
            code = "port_collision" if exc.errno == errno.EADDRINUSE else "readiness_error"
            failure = self._failed(instance, code, str(exc))
        except Exception as exc:
            ready = False
            failure = self._failed(instance, "readiness_error", str(exc))
        if not ready:
            if failure is None:
                status = managed.process.poll()
                if status is not None and _port_collision(spec, log_start):
                    failure = self._failed(instance, "port_collision", f"policy port {port} already in use")
                elif status is not None:
                    failure = self._failed(instance, "process_exit", f"policy exited with code {status} on port {port}")
                else:
                    failure = self._failed(instance, "readiness_timeout",
                                           f"policy did not become ready on {spec.host}:{spec.port}")
            self._terminate(managed, timeout=2.0)
            with self._lock:
                managed.instance = failure
                self._close_log(managed)
                self._reserved_ports.discard(spec.port)
            raise PolicyLaunchError(failure)

        ready_instance = replace(instance, state=PolicyInstanceState.READY)
        with self._lock:
            managed.instance = ready_instance
        return ready_instance

    def _wait_ready(self, managed: _ManagedProcess, spec: PolicyLaunchSpec, deadline: float) -> bool:
        while True:
            if managed.process.poll() is not None:
                return False
            if self._ready_probe is not None:
                ready = self._ready_probe(managed.instance)
            else:
                ready = self._tcp_ready(spec.host, spec.port)
                if ready and sys.platform.startswith("linux") and not _owns_listener(
                    managed.process.pid, spec.host, spec.port
                ):
                    raise OSError(errno.EADDRINUSE, f"port {spec.port} is not listening in the policy process group")
            if ready:
                return managed.process.poll() is None
            if time.monotonic() >= deadline:
                return False
            time.sleep(spec.poll_interval_s)

    @staticmethod
    def _tcp_ready(host: str, port: int) -> bool:
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return True
        except OSError:
            return False

    def _select_port(self, spec: PolicyLaunchSpec, attempted: set[int]) -> int:
        """Choose the first unused port in the configured policy port pool."""
        for port in range(spec.port, spec.port + spec.port_count):
            if port in self._reserved_ports or port in attempted:
                continue
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    probe.bind((spec.host, port))
            except OSError:
                continue
            return port
        raise ValueError(
            f"no free policy port in {spec.host}:{spec.port}-{spec.port + spec.port_count - 1}"
        )

    @staticmethod
    def _failed(instance: PolicyInstance, code: str, message: str) -> PolicyInstance:
        return replace(
            instance,
            state=PolicyInstanceState.ERROR,
            stopped_at=utc_now(),
            error={"code": code, "message": message, "source": "policy_instance_manager", "occurred_at": utc_now()},
        )

    def get(self, instance_id: str) -> PolicyInstance:
        with self._lock:
            managed = self._instances.get(instance_id)
            if managed is None:
                raise KeyError(instance_id)
            self._refresh_locked(managed)
            return managed.instance

    def list(self, *, policy_id: str | None = None) -> tuple[PolicyInstance, ...]:
        with self._lock:
            values = []
            for managed in self._instances.values():
                self._refresh_locked(managed)
                if policy_id is None or managed.instance.policy_id == policy_id:
                    values.append(managed.instance)
            return tuple(values)

    def owned_process_ids(self) -> set[int]:
        """Return live PIDs in process groups started by this manager."""
        with self._lock:
            groups = {managed.process.pid for managed in self._instances.values()
                      if managed.process.poll() is None}
        if not groups:
            return set()
        owned = set(groups)
        try:
            entries = Path("/proc").iterdir()
        except OSError:
            return owned
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text(encoding="ascii")
                fields = stat[stat.rfind(")") + 2:].split()
                pid = int(entry.name)
                process_group = int(fields[2])
            except (OSError, ValueError, IndexError):
                continue
            if process_group in groups:
                owned.add(pid)
        return owned

    def mark_running(self, instance_id: str) -> PolicyInstance:
        with self._lock:
            managed = self._require(instance_id)
            self._refresh_locked(managed)
            if managed.instance.state is not PolicyInstanceState.READY:
                raise RuntimeError(f"policy instance is not ready: {managed.instance.state.value}")
            managed.instance = replace(managed.instance, state=PolicyInstanceState.RUNNING)
            return managed.instance

    def mark_ready(self, instance_id: str) -> PolicyInstance:
        """Release an instance after its active session has ended."""

        with self._lock:
            managed = self._require(instance_id)
            self._refresh_locked(managed)
            if managed.instance.state not in {PolicyInstanceState.READY, PolicyInstanceState.RUNNING}:
                raise RuntimeError(f"policy instance is not reusable: {managed.instance.state.value}")
            managed.instance = replace(managed.instance, state=PolicyInstanceState.READY)
            return managed.instance

    def stop(self, instance_id: str, *, timeout_s: float = 10.0) -> PolicyInstance:
        with self._lock:
            managed = self._require(instance_id)
            if managed.instance.state in {PolicyInstanceState.STOPPED, PolicyInstanceState.ERROR}:
                self._close_log(managed)
                return managed.instance
            managed.instance = replace(managed.instance, state=PolicyInstanceState.STOPPING)
        self._terminate(managed, timeout=timeout_s)
        with self._lock:
            managed.instance = replace(
                managed.instance,
                state=PolicyInstanceState.STOPPED,
                stopped_at=utc_now(),
            )
            if managed.instance.port is not None:
                self._reserved_ports.discard(managed.instance.port)
            self._close_log(managed)
            return managed.instance

    def close(self) -> None:
        for instance in self.list():
            if instance.state not in {PolicyInstanceState.STOPPED, PolicyInstanceState.ERROR}:
                self.stop(instance.policy_instance_id)

    def _require(self, instance_id: str) -> _ManagedProcess:
        managed = self._instances.get(instance_id)
        if managed is None:
            raise KeyError(instance_id)
        return managed

    def _refresh_locked(self, managed: _ManagedProcess) -> None:
        returncode = managed.process.poll()
        if returncode is None or managed.instance.state in {
            # The launching thread owns the reservation until it classifies the
            # failure. Releasing it here could free a later launch's reservation.
            PolicyInstanceState.STARTING,
            PolicyInstanceState.STOPPING,
            PolicyInstanceState.STOPPED,
            PolicyInstanceState.ERROR,
        }:
            return
        managed.instance = self._failed(
            managed.instance,
            "process_exit",
            f"policy process exited with code {returncode}",
        )
        if managed.instance.port is not None:
            self._reserved_ports.discard(managed.instance.port)
        self._close_log(managed)

    @staticmethod
    def _terminate(managed: _ManagedProcess, *, timeout: float) -> None:
        process = managed.process
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            process.terminate()
        try:
            process.wait(timeout=max(timeout, 0.0))
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            process.kill()
        process.wait(timeout=5.0)

    @staticmethod
    def _close_log(managed: _ManagedProcess) -> None:
        if managed.log_handle is not None:
            managed.log_handle.close()
            managed.log_handle = None


def _dead_process() -> subprocess.Popen[bytes]:
    """Return a harmless completed process for failed launch bookkeeping."""

    process = subprocess.Popen(["true"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    process.wait()
    return process
