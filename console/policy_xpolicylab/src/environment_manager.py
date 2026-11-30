"""Registration and preparation of policy runtime environments.

The manager deliberately stops at validation and an explicit preparation
command.  It does not infer a package manager, install dependencies, or use a
shell.  A caller can therefore reuse a known environment without allowing an
Agent package to modify an unrelated runtime.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock, RLock
from typing import Callable, Mapping

from core.models import (
    EnvironmentRuntime,
    EnvironmentState,
    PolicyEnvironment,
    utc_now,
)


class EnvironmentError(RuntimeError):
    """Raised when a policy environment cannot be registered or prepared."""


@dataclass(frozen=True)
class PolicyEnvironmentSpec:
    """Declarative input for one policy runtime.

    ``prepare_command`` is optional because an already installed runtime only
    needs validation.  When present it is executed as an argv sequence with
    ``shell=False`` and the declared working directory.
    """

    runtime_type: EnvironmentRuntime | str
    executable: str
    working_dir: str | None = None
    dependency_lock_path: str | None = None
    prepare_command: tuple[str, ...] = ()
    env: Mapping[str, str] | None = None
    prepare_timeout_s: float = 300.0

    def __post_init__(self) -> None:
        try:
            runtime = EnvironmentRuntime(self.runtime_type)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unsupported environment runtime: {self.runtime_type!r}") from exc
        object.__setattr__(self, "runtime_type", runtime)
        if not isinstance(self.executable, str) or not self.executable.strip():
            raise ValueError("environment executable is required")
        if self.working_dir is not None and (
            not isinstance(self.working_dir, str) or not self.working_dir.strip()
        ):
            raise ValueError("working_dir cannot be empty")
        if self.dependency_lock_path is not None and (
            not isinstance(self.dependency_lock_path, str) or not self.dependency_lock_path.strip()
        ):
            raise ValueError("dependency_lock_path cannot be empty")
        if not isinstance(self.prepare_command, (tuple, list)) or not all(
            isinstance(item, str) and item for item in self.prepare_command
        ):
            raise ValueError("prepare_command must contain non-empty strings")
        if self.prepare_timeout_s <= 0:
            raise ValueError("prepare_timeout_s must be positive")
        if self.env is not None and not all(
            isinstance(key, str) and key and isinstance(value, str)
            for key, value in self.env.items()
        ):
            raise ValueError("environment variables must be string key/value pairs")


PrepareRunner = Callable[..., subprocess.CompletedProcess[str]]


class EnvironmentManager:
    """Keep validated, reusable environments and their preparation state."""

    def __init__(self, *, prepare_runner: PrepareRunner | None = None) -> None:
        self._prepare_runner = prepare_runner or subprocess.run
        self._environments: dict[str, PolicyEnvironment] = {}
        self._specs: dict[str, PolicyEnvironmentSpec] = {}
        self._by_fingerprint: dict[str, str] = {}
        self._prepare_locks: dict[str, Lock] = {}
        self._lock = RLock()

    def register(self, spec: PolicyEnvironmentSpec) -> PolicyEnvironment:
        """Register a spec, reusing the environment with the same fingerprint."""

        self._validate_paths(spec)
        fingerprint = self.fingerprint(spec)
        with self._lock:
            existing_id = self._by_fingerprint.get(fingerprint)
            if existing_id is not None:
                return self._environments[existing_id]
            environment = PolicyEnvironment(
                environment_id=f"policy_env_{uuid.uuid4().hex}",
                runtime_type=spec.runtime_type,
                executable=spec.executable,
                dependency_fingerprint=fingerprint,
                state=EnvironmentState.REGISTERED,
                created_at=utc_now(),
                working_dir=spec.working_dir,
                dependency_lock_path=spec.dependency_lock_path,
            )
            self._environments[environment.environment_id] = environment
            self._specs[environment.environment_id] = spec
            self._by_fingerprint[fingerprint] = environment.environment_id
            self._prepare_locks[environment.environment_id] = Lock()
            return environment

    def prepare(self, environment_id: str) -> PolicyEnvironment:
        """Validate or run the explicit preparation command for an environment."""

        with self._lock:
            self._require(environment_id)
            prepare_lock = self._prepare_locks[environment_id]
        with prepare_lock:
            return self._prepare_once(environment_id)

    def _prepare_once(self, environment_id: str) -> PolicyEnvironment:
        with self._lock:
            current = self._require(environment_id)
            if current.state is EnvironmentState.READY:
                return current
            spec = self._specs[environment_id]
            preparing = replace(current, state=EnvironmentState.PREPARING, error=None)
            self._environments[environment_id] = preparing

        try:
            if spec.prepare_command:
                environment = os.environ.copy()
                if spec.env:
                    environment.update(spec.env)
                result = self._prepare_runner(
                    list(spec.prepare_command),
                    cwd=spec.working_dir,
                    env=environment,
                    shell=False,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=spec.prepare_timeout_s,
                )
                if result.returncode != 0:
                    # Command output may contain credentials or model arguments;
                    # keep it out of the shared error model and regular logs.
                    raise EnvironmentError(f"preparation command exited with {result.returncode}")
            ready = replace(preparing, state=EnvironmentState.READY, prepared_at=utc_now())
        except Exception as exc:
            failed = replace(
                preparing,
                state=EnvironmentState.ERROR,
                error={
                    "code": "environment_prepare_failed",
                    "message": str(exc),
                    "source": "environment_manager",
                    "occurred_at": utc_now(),
                },
            )
            with self._lock:
                self._environments[environment_id] = failed
            return failed

        with self._lock:
            self._environments[environment_id] = ready
        return ready

    def require_ready(self, environment_id: str) -> PolicyEnvironment:
        with self._lock:
            environment = self._require(environment_id)
            if environment.state is not EnvironmentState.READY:
                raise EnvironmentError(
                    f"policy environment is not ready: {environment_id} ({environment.state.value})"
                )
            return environment

    def get(self, environment_id: str) -> PolicyEnvironment:
        with self._lock:
            return self._require(environment_id)

    def list(self) -> tuple[PolicyEnvironment, ...]:
        with self._lock:
            return tuple(self._environments.values())

    @staticmethod
    def fingerprint(spec: PolicyEnvironmentSpec) -> str:
        lock_digest = None
        if spec.dependency_lock_path:
            lock_digest = hashlib.sha256(Path(spec.dependency_lock_path).read_bytes()).hexdigest()
        payload = {
            "runtime_type": spec.runtime_type.value,
            "executable": (
                str(Path(spec.executable).resolve())
                if Path(spec.executable).is_absolute()
                else shutil.which(spec.executable) or spec.executable
            ),
            "working_dir": str(Path(spec.working_dir).resolve()) if spec.working_dir else None,
            "dependency_lock_digest": lock_digest,
            "prepare_command": list(spec.prepare_command),
            "environment": dict(sorted((spec.env or {}).items())),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _validate_paths(spec: PolicyEnvironmentSpec) -> None:
        if spec.working_dir is not None and not Path(spec.working_dir).is_dir():
            raise EnvironmentError(f"environment working directory does not exist: {spec.working_dir}")
        if spec.dependency_lock_path is not None and not Path(spec.dependency_lock_path).is_file():
            raise EnvironmentError(f"dependency lock file does not exist: {spec.dependency_lock_path}")
        if spec.runtime_type is EnvironmentRuntime.CONTAINER:
            return
        executable = Path(spec.executable)
        if executable.is_absolute():
            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise EnvironmentError(f"environment executable is not executable: {spec.executable}")
        elif shutil.which(spec.executable) is None:
            raise EnvironmentError(f"environment executable was not found: {spec.executable}")

    def _require(self, environment_id: str) -> PolicyEnvironment:
        environment = self._environments.get(environment_id)
        if environment is None:
            raise EnvironmentError(f"unknown policy environment: {environment_id}")
        return environment
