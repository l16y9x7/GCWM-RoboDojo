"""Versioned, transport-neutral domain models shared by platform modules.

The models deliberately contain no database, HTTP or simulator code.  Modules
exchange their instances as JSON-compatible dictionaries through ``to_dict``;
the same identity and enum values are therefore used by the scheduler,
policy access layer, sim_node and result storage.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping
import math
import uuid


SCHEMA_VERSION = "v1"


class ModelValidationError(ValueError):
    """Raised when a shared model would violate the platform contract."""


class _ValueEnum(str, Enum):
    def __str__(self) -> str:
        return self.value


class NodeState(_ValueEnum):
    OFFLINE = "offline"
    ONLINE = "online"
    DEGRADED = "degraded"
    STOPPING = "stopping"


class ProcessState(_ValueEnum):
    ABSENT = "absent"
    STARTING = "starting"
    READY = "ready"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


class WorkstationState(_ValueEnum):
    IDLE = "idle"
    RESERVED = "reserved"
    PREPARING = "preparing"
    RUNNING = "running"
    CLEANING = "cleaning"
    ERROR = "error"


class PolicyInstanceState(_ValueEnum):
    REGISTERED = "registered"
    STARTING = "starting"
    READY = "ready"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


class EnvironmentState(_ValueEnum):
    REGISTERED = "registered"
    PREPARING = "preparing"
    READY = "ready"
    ERROR = "error"


class EnvironmentRuntime(_ValueEnum):
    PYTHON = "python"
    CONDA = "conda"
    VENV = "venv"
    UV = "uv"
    CONTAINER = "container"


class PolicySessionState(_ValueEnum):
    CREATED = "created"
    READY = "ready"
    RUNNING = "running"
    WAITING = "waiting"
    FINISHED = "finished"
    STOPPED = "stopped"
    ERROR = "error"


class TaskState(_ValueEnum):
    QUEUED = "queued"
    RESERVED = "reserved"
    PREPARING = "preparing"
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"
    STOPPED = "stopped"
    ABNORMAL = "abnormal"


class SampleKind(_ValueEnum):
    RESOURCE = "resource"
    SCORE = "score"
    PROGRESS = "progress"
    FRAME = "frame"
    METRIC = "metric"


def utc_now() -> str:
    """Return the platform timestamp format: UTC RFC3339 with milliseconds."""

    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _require_text(name: str, value: str | None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelValidationError(f"{name} must be a non-empty string")
    return value


def _require_timestamp(name: str, value: str) -> str:
    _require_text(name, value)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ModelValidationError(f"{name} must be RFC3339") from exc
    if parsed.tzinfo is None:
        raise ModelValidationError(f"{name} must include a timezone")
    return value


def _require_nonnegative(name: str, value: int | float | None) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ModelValidationError(f"{name} must be a non-negative number")
    return value


def _require_sequence(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelValidationError(f"{name} must be a positive integer")
    return value


def _encode(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {field.name: _encode(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    return value


class ModelMixin:
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, **_encode(self)}


@dataclass(frozen=True)
class ExecutionIdentity(ModelMixin):
    """Cross-module identity.  Empty fields are valid for node-only events."""

    batch_id: str | None = None
    item_id: str | None = None
    execution_id: str | None = None
    simulation_run_id: str | None = None
    node_id: str | None = None
    resource_pool_id: str | None = None
    workstation_id: str | None = None
    process_id: str | None = None
    gpu_id: str | None = None
    policy_id: str | None = None
    policy_instance_id: str | None = None
    policy_session_id: str | None = None
    config_version: str | None = None
    benchmark_id: str | None = None
    benchmark_version: str | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None:
                _require_text(field.name, value)

    def require(self, *names: str) -> "ExecutionIdentity":
        for name in names:
            if not getattr(self, name, None):
                raise ModelValidationError(f"identity requires {name}")
        return self


@dataclass(frozen=True)
class GPUResourceSample(ModelMixin):
    node_id: str
    gpu_id: str
    observed_at: str
    memory_total_mib: float
    memory_used_mib: float
    memory_free_mib: float
    utilization_percent: float | None = None

    def __post_init__(self) -> None:
        _require_text("node_id", self.node_id)
        _require_text("gpu_id", self.gpu_id)
        _require_timestamp("observed_at", self.observed_at)
        for name in ("memory_total_mib", "memory_used_mib", "memory_free_mib"):
            _require_nonnegative(name, getattr(self, name))
        if self.memory_used_mib > self.memory_total_mib or self.memory_free_mib > self.memory_total_mib:
            raise ModelValidationError("GPU memory values cannot exceed memory_total_mib")
        if self.utilization_percent is not None and not 0 <= self.utilization_percent <= 100:
            raise ModelValidationError("utilization_percent must be between 0 and 100")


@dataclass(frozen=True)
class NodeSnapshot(ModelMixin):
    node_id: str
    state: NodeState
    observed_at: str
    gpus: tuple[GPUResourceSample, ...] = ()
    agent_version: str | None = None
    config_version: str | None = None

    def __post_init__(self) -> None:
        _require_text("node_id", self.node_id)
        _require_timestamp("observed_at", self.observed_at)
        if not isinstance(self.state, NodeState):
            raise ModelValidationError("state must be NodeState")
        if any(sample.node_id != self.node_id for sample in self.gpus):
            raise ModelValidationError("GPU samples must belong to node_id")


@dataclass(frozen=True)
class WorkstationSnapshot(ModelMixin):
    workstation_id: str
    node_id: str
    gpu_id: str
    state: WorkstationState
    observed_at: str
    process_id: str | None = None
    simulation_run_id: str | None = None
    memory_used_mib: float | None = None
    message: str | None = None

    def __post_init__(self) -> None:
        for name in ("workstation_id", "node_id", "gpu_id"):
            _require_text(name, getattr(self, name))
        _require_timestamp("observed_at", self.observed_at)
        if not isinstance(self.state, WorkstationState):
            raise ModelValidationError("state must be WorkstationState")
        if self.process_id is not None:
            _require_text("process_id", self.process_id)
        if self.simulation_run_id is not None:
            _require_text("simulation_run_id", self.simulation_run_id)
        if self.memory_used_mib is not None:
            _require_nonnegative("memory_used_mib", self.memory_used_mib)


@dataclass(frozen=True)
class PolicyDefinition(ModelMixin):
    policy_id: str
    policy_name: str
    interface_name: str = "xpolicylab.robodojo"
    interface_version: str = "v1"
    entrypoint: str = ""
    config_ref: str = ""
    environment_ref: str | None = None

    def __post_init__(self) -> None:
        for name in ("policy_id", "policy_name", "interface_name", "interface_version"):
            _require_text(name, getattr(self, name))
        if self.environment_ref is not None:
            _require_text("environment_ref", self.environment_ref)


@dataclass(frozen=True)
class PolicyEnvironment(ModelMixin):
    """A prepared runtime that can host one or more policy instances."""

    environment_id: str
    runtime_type: EnvironmentRuntime
    executable: str
    dependency_fingerprint: str
    state: EnvironmentState
    created_at: str
    working_dir: str | None = None
    dependency_lock_path: str | None = None
    prepared_at: str | None = None
    error: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in ("environment_id", "executable", "dependency_fingerprint"):
            _require_text(name, getattr(self, name))
        if not isinstance(self.runtime_type, EnvironmentRuntime):
            raise ModelValidationError("runtime_type must be EnvironmentRuntime")
        if not isinstance(self.state, EnvironmentState):
            raise ModelValidationError("state must be EnvironmentState")
        _require_timestamp("created_at", self.created_at)
        for name in ("working_dir", "dependency_lock_path"):
            value = getattr(self, name)
            if value is not None:
                _require_text(name, value)
        if self.prepared_at is not None:
            _require_timestamp("prepared_at", self.prepared_at)
        if self.error is not None and not isinstance(self.error, dict):
            raise ModelValidationError("error must be an object")


@dataclass(frozen=True)
class PolicyInstance(ModelMixin):
    policy_instance_id: str
    policy_id: str
    state: PolicyInstanceState
    started_at: str | None = None
    stopped_at: str | None = None
    host: str | None = None
    port: int | None = None
    error: dict[str, Any] | None = None
    environment_id: str | None = None

    def __post_init__(self) -> None:
        _require_text("policy_instance_id", self.policy_instance_id)
        _require_text("policy_id", self.policy_id)
        if not isinstance(self.state, PolicyInstanceState):
            raise ModelValidationError("state must be PolicyInstanceState")
        for name in ("started_at", "stopped_at"):
            if getattr(self, name) is not None:
                _require_timestamp(name, getattr(self, name))
        if self.port is not None and not 1 <= self.port <= 65535:
            raise ModelValidationError("port must be between 1 and 65535")
        if self.environment_id is not None:
            _require_text("environment_id", self.environment_id)


@dataclass(frozen=True)
class PolicySession(ModelMixin):
    policy_session_id: str
    policy_instance_id: str
    state: PolicySessionState
    identity: ExecutionIdentity
    created_at: str
    ended_at: str | None = None
    policy_code: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        _require_text("policy_session_id", self.policy_session_id)
        _require_text("policy_instance_id", self.policy_instance_id)
        self.identity.require(
            "policy_id", "policy_instance_id", "simulation_run_id",
            "workstation_id", "policy_session_id",
        )
        if self.identity.policy_session_id != self.policy_session_id:
            raise ModelValidationError("identity.policy_session_id does not match session")
        if self.identity.policy_instance_id != self.policy_instance_id:
            raise ModelValidationError("identity.policy_instance_id does not match session")
        if not isinstance(self.state, PolicySessionState):
            raise ModelValidationError("state must be PolicySessionState")
        _require_timestamp("created_at", self.created_at)
        if self.ended_at is not None:
            _require_timestamp("ended_at", self.ended_at)


@dataclass(frozen=True)
class TaskExecution(ModelMixin):
    identity: ExecutionIdentity
    task_name: str
    seed: int
    state: TaskState
    started_at: str | None = None
    finished_at: str | None = None
    duration_seconds: float | None = None
    result_id: str | None = None
    video_manifest_id: str | None = None

    def __post_init__(self) -> None:
        self.identity.require(
            "item_id", "execution_id", "simulation_run_id", "workstation_id",
            "policy_id", "policy_instance_id", "policy_session_id",
        )
        _require_text("task_name", self.task_name)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ModelValidationError("seed must be an integer")
        if not isinstance(self.state, TaskState):
            raise ModelValidationError("state must be TaskState")
        for name in ("started_at", "finished_at"):
            if getattr(self, name) is not None:
                _require_timestamp(name, getattr(self, name))
        if self.duration_seconds is not None:
            _require_nonnegative("duration_seconds", self.duration_seconds)


@dataclass(frozen=True)
class ObservationMessage(ModelMixin):
    identity: ExecutionIdentity
    sequence: int
    observed_at: str
    observation: dict[str, Any]

    def __post_init__(self) -> None:
        self.identity.require(
            "policy_id", "policy_instance_id", "simulation_run_id", "workstation_id", "policy_session_id",
        )
        _require_sequence("sequence", self.sequence)
        _require_timestamp("observed_at", self.observed_at)
        if not isinstance(self.observation, dict):
            raise ModelValidationError("observation must be an object")


@dataclass(frozen=True)
class ActionMessage(ModelMixin):
    identity: ExecutionIdentity
    sequence: int
    action_type: str
    action: dict[str, Any]
    created_at: str
    available_at: str | None = None
    source: str = "policy_service"

    def __post_init__(self) -> None:
        self.identity.require(
            "policy_id", "policy_instance_id", "simulation_run_id", "workstation_id", "policy_session_id",
        )
        _require_sequence("sequence", self.sequence)
        _require_text("action_type", self.action_type)
        _require_timestamp("created_at", self.created_at)
        if self.available_at is not None:
            _require_timestamp("available_at", self.available_at)
        _require_text("source", self.source)
        if not isinstance(self.action, dict):
            raise ModelValidationError("action must be an object")


@dataclass(frozen=True)
class SampleEnvelope(ModelMixin):
    sample_id: str
    kind: SampleKind
    identity: ExecutionIdentity
    sampled_at: str
    data: dict[str, Any]
    sequence: int | None = None

    def __post_init__(self) -> None:
        _require_text("sample_id", self.sample_id)
        if not isinstance(self.kind, SampleKind):
            raise ModelValidationError("kind must be SampleKind")
        _require_timestamp("sampled_at", self.sampled_at)
        if not isinstance(self.data, dict):
            raise ModelValidationError("data must be an object")
        if self.sequence is not None:
            _require_sequence("sequence", self.sequence)


@dataclass(frozen=True)
class EventEnvelope(ModelMixin):
    event_id: str
    event_type: str
    source: str
    occurred_at: str
    identity: ExecutionIdentity
    payload: dict[str, Any]
    received_at: str | None = None

    def __post_init__(self) -> None:
        _require_text("event_id", self.event_id)
        _require_text("event_type", self.event_type)
        _require_text("source", self.source)
        _require_timestamp("occurred_at", self.occurred_at)
        if self.received_at is not None:
            _require_timestamp("received_at", self.received_at)
        if not isinstance(self.payload, dict):
            raise ModelValidationError("payload must be an object")

    @classmethod
    def create(
        cls,
        event_type: str,
        source: str,
        identity: ExecutionIdentity,
        payload: dict[str, Any] | None = None,
    ) -> "EventEnvelope":
        return cls(
            event_id="evt_" + uuid.uuid4().hex,
            event_type=event_type,
            source=source,
            occurred_at=utc_now(),
            identity=identity,
            payload=payload or {},
        )
