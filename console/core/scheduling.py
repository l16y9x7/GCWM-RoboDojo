"""Shared, transport-neutral models for batch scheduling."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from .models import ModelMixin, ModelValidationError, _require_nonnegative, _require_text, _require_timestamp


class AllocationMode(str, Enum):
    AUTO = "auto"
    MANUAL = "manual"


class BatchState(str, Enum):
    DRAFT = "draft"
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ItemState(str, Enum):
    QUEUED = "queued"
    ASSIGNED = "assigned"
    PREPARING = "preparing"
    SCENE_READY = "scene_ready"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    EXCEPTION = "exception"
    STOPPED = "stopped"
    INTERRUPTED = "interrupted"
    CANCELLED = "cancelled"


class AssignmentState(str, Enum):
    RESERVED = "reserved"
    ACCEPTED = "accepted"
    RELEASED = "released"
    EXPIRED = "expired"
    ERROR = "error"


@dataclass(frozen=True)
class TaskPlanItem(ModelMixin):
    task_name: str
    seed: int
    repeat_count: int = 1
    layout_id: int | None = None

    def __post_init__(self) -> None:
        _require_text("task_name", self.task_name)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ModelValidationError("seed must be an integer")
        if isinstance(self.repeat_count, bool) or not isinstance(self.repeat_count, int) or self.repeat_count < 1:
            raise ModelValidationError("repeat_count must be a positive integer")
        if self.layout_id is not None and (type(self.layout_id) is not int or self.layout_id < 0):
            raise ModelValidationError("layout_id must be a nonnegative integer")


@dataclass(frozen=True)
class Batch(ModelMixin):
    batch_id: str
    name: str
    policy_id: str | None
    allocation_mode: AllocationMode
    state: BatchState
    created_at: str
    task_plan: tuple[TaskPlanItem, ...]
    gpu_safety_reserve_mib: float
    updated_at: str
    config_version: str | None = None
    benchmark_id: str = "robodojo"
    benchmark_version: str = "legacy"

    def __post_init__(self) -> None:
        for name in ("batch_id", "name"):
            _require_text(name, getattr(self, name))
        if self.policy_id is not None:
            _require_text("policy_id", self.policy_id)
        if not isinstance(self.allocation_mode, AllocationMode):
            raise ModelValidationError("allocation_mode must be AllocationMode")
        if not isinstance(self.state, BatchState):
            raise ModelValidationError("state must be BatchState")
        if not self.task_plan:
            raise ModelValidationError("task_plan must not be empty")
        _require_nonnegative("gpu_safety_reserve_mib", self.gpu_safety_reserve_mib)
        _require_timestamp("created_at", self.created_at)
        _require_timestamp("updated_at", self.updated_at)
        if self.config_version is not None:
            _require_text("config_version", self.config_version)
        _require_text("benchmark_id", self.benchmark_id)
        _require_text("benchmark_version", self.benchmark_version)


@dataclass(frozen=True)
class TaskItem(ModelMixin):
    batch_id: str
    item_id: str
    task_name: str
    policy_id: str | None
    seed: int
    repeat_index: int
    state: ItemState
    created_at: str
    execution_id: str | None = None
    simulation_run_id: str | None = None
    node_id: str | None = None
    resource_pool_id: str | None = None
    workstation_id: str | None = None
    process_id: str | None = None
    gpu_id: str | None = None
    policy_instance_id: str | None = None
    policy_session_id: str | None = None
    config_version: str | None = None
    attempt_number: int = 0
    requested_workstation_id: str | None = None
    benchmark_id: str = "robodojo"
    benchmark_version: str = "legacy"

    def __post_init__(self) -> None:
        for name in ("batch_id", "item_id", "task_name", "benchmark_id", "benchmark_version"):
            _require_text(name, getattr(self, name))
        if self.policy_id is not None:
            _require_text("policy_id", self.policy_id)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ModelValidationError("seed must be an integer")
        if isinstance(self.repeat_index, bool) or not isinstance(self.repeat_index, int) or self.repeat_index < 1:
            raise ModelValidationError("repeat_index must be a positive integer")
        if isinstance(self.attempt_number, bool) or not isinstance(self.attempt_number, int) or self.attempt_number < 0:
            raise ModelValidationError("attempt_number must be a non-negative integer")
        if not isinstance(self.state, ItemState):
            raise ModelValidationError("state must be ItemState")
        for name in (
            "execution_id", "simulation_run_id", "node_id", "resource_pool_id", "workstation_id",
            "process_id", "gpu_id", "requested_workstation_id", "policy_instance_id",
            "policy_session_id", "config_version",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_text(name, value)
        _require_timestamp("created_at", self.created_at)


@dataclass(frozen=True)
class ResourcePoolSnapshot(ModelMixin):
    resource_pool_id: str
    node_id: str
    gpu_id: str
    observed_at: str
    memory_total_mib: float
    memory_free_mib: float
    memory_stable: bool
    active_execution_ids: tuple[str, ...] = ()
    stabilizing_execution_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("resource_pool_id", "node_id", "gpu_id"):
            _require_text(name, getattr(self, name))
        _require_timestamp("observed_at", self.observed_at)
        _require_nonnegative("memory_total_mib", self.memory_total_mib)
        _require_nonnegative("memory_free_mib", self.memory_free_mib)
        if self.memory_free_mib > self.memory_total_mib:
            raise ModelValidationError("memory_free_mib cannot exceed memory_total_mib")
        if not isinstance(self.memory_stable, bool):
            raise ModelValidationError("memory_stable must be boolean")
        if self.stabilizing_execution_id is not None:
            _require_text("stabilizing_execution_id", self.stabilizing_execution_id)


@dataclass(frozen=True)
class AssignmentRequest(ModelMixin):
    request_id: str
    batch_id: str
    item_id: str
    workstation_id: str
    requested_at: str
    state: str = "pending"
    message: str | None = None

    def __post_init__(self) -> None:
        for name in ("request_id", "batch_id", "item_id", "workstation_id", "state"):
            _require_text(name, getattr(self, name))
        _require_timestamp("requested_at", self.requested_at)


@dataclass(frozen=True)
class WorkstationAssignment(ModelMixin):
    assignment_id: str
    batch_id: str
    item_id: str
    execution_id: str
    simulation_run_id: str
    node_id: str
    workstation_id: str
    resource_pool_id: str
    policy_id: str
    state: AssignmentState
    reserved_at: str
    released_at: str | None = None
    policy_instance_id: str | None = None
    policy_session_id: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "assignment_id", "batch_id", "item_id", "execution_id", "simulation_run_id",
            "node_id", "workstation_id", "resource_pool_id", "policy_id",
        ):
            _require_text(name, getattr(self, name))
        for name in ("policy_instance_id", "policy_session_id"):
            value = getattr(self, name)
            if value is not None:
                _require_text(name, value)
        if not isinstance(self.state, AssignmentState):
            raise ModelValidationError("state must be AssignmentState")
        _require_timestamp("reserved_at", self.reserved_at)
        if self.released_at is not None:
            _require_timestamp("released_at", self.released_at)


@dataclass(frozen=True)
class NodeCommand(ModelMixin):
    command_id: str
    command_type: str
    node_id: str
    created_at: str
    payload: dict[str, Any]
    accepted_at: str | None = None

    def __post_init__(self) -> None:
        for name in ("command_id", "command_type", "node_id"):
            _require_text(name, getattr(self, name))
        _require_timestamp("created_at", self.created_at)
        if not isinstance(self.payload, dict):
            raise ModelValidationError("payload must be an object")
        if self.accepted_at is not None:
            _require_timestamp("accepted_at", self.accepted_at)
