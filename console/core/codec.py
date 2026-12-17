"""JSON boundary helpers for the shared core models."""
from __future__ import annotations

from typing import Any, Type

from .models import (
    ActionMessage,
    ExecutionIdentity,
    EventEnvelope,
    GPUResourceSample,
    NodeSnapshot,
    NodeState,
    ObservationMessage,
    EnvironmentRuntime,
    EnvironmentState,
    PolicyInstance,
    PolicySession,
    PolicySessionState,
    ProcessState,
    SampleEnvelope,
    SampleKind,
    PolicyDefinition,
    PolicyEnvironment,
    PolicyInstanceState,
    TaskExecution,
    TaskState,
    WorkstationSnapshot,
    WorkstationState,
    SCHEMA_VERSION,
)


def _object(payload: Any, *, top_level: bool = True) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("model payload must be a JSON object")
    value = dict(payload)
    if top_level and value.pop("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError("unsupported model schema_version")
    return value


def _enum(enum_type: Type, value: Any, name: str):
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name}: {value!r}") from exc


def decode_identity(payload: Any) -> ExecutionIdentity:
    value = _object(payload, top_level=False)
    names = {field.name for field in ExecutionIdentity.__dataclass_fields__.values()}
    return ExecutionIdentity(**{name: value.get(name) for name in names if name in value})


def decode_gpu_resource_sample(payload: Any) -> GPUResourceSample:
    value = _object(payload)
    return GPUResourceSample(**{name: value[name] for name in (
        "node_id", "gpu_id", "observed_at", "memory_total_mib",
        "memory_used_mib", "memory_free_mib", "utilization_percent",
    ) if name in value})


def decode_node_snapshot(payload: Any) -> NodeSnapshot:
    value = _object(payload)
    gpus = tuple(decode_gpu_resource_sample(item) for item in value.get("gpus", []))
    return NodeSnapshot(value["node_id"], _enum(NodeState, value["state"], "node state"),
                        value["observed_at"], gpus, value.get("agent_version"), value.get("config_version"))


def decode_workstation_snapshot(payload: Any) -> WorkstationSnapshot:
    value = _object(payload)
    return WorkstationSnapshot(
        value["workstation_id"], value["node_id"], value["gpu_id"],
        _enum(WorkstationState, value["state"], "workstation state"), value["observed_at"],
        value.get("process_id"), value.get("simulation_run_id"), value.get("memory_used_mib"),
        value.get("message"),
    )


def decode_policy_definition(payload: Any) -> PolicyDefinition:
    value = _object(payload)
    return PolicyDefinition(**{name: value[name] for name in (
        "policy_id", "policy_name", "interface_name", "interface_version",
        "entrypoint", "config_ref", "environment_ref",
    ) if name in value})


def decode_policy_environment(payload: Any) -> PolicyEnvironment:
    value = _object(payload)
    return PolicyEnvironment(
        value["environment_id"],
        _enum(EnvironmentRuntime, value["runtime_type"], "environment runtime"),
        value["executable"], value["dependency_fingerprint"],
        _enum(EnvironmentState, value["state"], "environment state"),
        value["created_at"], value.get("working_dir"),
        value.get("dependency_lock_path"), value.get("prepared_at"),
        value.get("error"),
    )


def decode_policy_instance(payload: Any) -> PolicyInstance:
    value = _object(payload)
    return PolicyInstance(
        value["policy_instance_id"], value["policy_id"],
        _enum(PolicyInstanceState, value["state"], "policy instance state"), value.get("started_at"),
        value.get("stopped_at"), value.get("host"), value.get("port"), value.get("error"),
        value.get("environment_id"),
    )


def decode_policy_session(payload: Any) -> PolicySession:
    value = _object(payload)
    return PolicySession(
        value["policy_session_id"], value["policy_instance_id"],
        _enum(PolicySessionState, value["state"], "policy session state"),
        decode_identity(value["identity"]), value["created_at"], value.get("ended_at"),
        value.get("policy_code"),
    )


def decode_task_execution(payload: Any) -> TaskExecution:
    value = _object(payload)
    return TaskExecution(
        decode_identity(value["identity"]), value["task_name"], value["seed"],
        _enum(TaskState, value["state"], "task state"), value.get("started_at"),
        value.get("finished_at"), value.get("duration_seconds"), value.get("result_id"),
        value.get("video_manifest_id"),
    )


def decode_observation(payload: Any) -> ObservationMessage:
    value = _object(payload)
    return ObservationMessage(
        decode_identity(value["identity"]), value["sequence"], value["observed_at"],
        value["observation"],
    )


def decode_action(payload: Any) -> ActionMessage:
    value = _object(payload)
    return ActionMessage(
        decode_identity(value["identity"]), value["sequence"], value["action_type"],
        value["action"], value["created_at"], value.get("available_at"),
        value.get("source", "policy_service"),
    )


def decode_sample(payload: Any) -> SampleEnvelope:
    value = _object(payload)
    return SampleEnvelope(
        value["sample_id"], _enum(SampleKind, value["kind"], "sample kind"),
        decode_identity(value["identity"]), value["sampled_at"], value["data"],
        value.get("sequence"),
    )


def decode_event(payload: Any) -> EventEnvelope:
    value = _object(payload)
    return EventEnvelope(
        value["event_id"], value["event_type"], value["source"], value["occurred_at"],
        decode_identity(value["identity"]), value["payload"], value.get("received_at"),
    )
