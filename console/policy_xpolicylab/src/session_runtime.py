"""Session adapter for XPolicyLab's separate observation and action calls."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from threading import RLock
from time import monotonic, perf_counter
from typing import Any

from core.models import ActionMessage, ObservationMessage, PolicySession, utc_now
from .action_queue import ActionQueue


@dataclass(frozen=True)
class ActionPollResult:
    """One poll outcome; policy completion is distinct from simulation completion."""

    kind: str
    action: ActionMessage | None = None

class PolicySessionRuntime:
    """Adapt XPolicyLab calls to one episode's observation/action queue."""

    def __init__(self, session: PolicySession, model: Any,
                 control_protocol: Mapping[str, Any] | None = None) -> None:
        self.session = session
        self.model = model
        self.queue = ActionQueue(session.policy_session_id)
        self._last_observation_sequence = 0
        self._last_action_sequence = 0
        self._last_observation: ObservationMessage | None = None
        self._accepted_observation_digest: bytes | None = None
        self._policy_done = False
        self._session_ended = False
        self._call_lock = RLock()
        self._control_protocol = dict(control_protocol or {})

    def reset(self) -> Any:
        return self.model.reset()

    def handle_observation(self, message: ObservationMessage, *, replay_digest: bytes | None = None) -> bool:
        identity = message.identity
        lock_started = perf_counter()
        with self._call_lock:
            lock_wait_ms = round((perf_counter() - lock_started) * 1000)
            if identity.policy_session_id != self.session.policy_session_id:
                raise ValueError("observation belongs to another policy session")
            if identity.simulation_run_id != self.session.identity.simulation_run_id:
                raise ValueError("observation belongs to another simulation run")
            if self._policy_done or self._session_ended:
                raise PolicySessionStateError("policy session no longer accepts observations")
            if message.sequence <= self._last_observation_sequence:
                if replay_digest is not None:
                    if (message.sequence == self._last_observation_sequence
                            and replay_digest == self._accepted_observation_digest):
                        _event("observation_replay_acknowledged", identity, observation_sequence=message.sequence)
                        return False
                    raise PolicySessionStateError("observation sequence is stale or its payload differs")
                raise ValueError("observation sequence must increase within a session")
            self._last_observation_sequence = message.sequence
            self._accepted_observation_digest = None
            self._last_observation = message
            _event("observation_received", message.identity, observation_sequence=message.sequence)
            observation = message.observation
            if isinstance(observation, dict):
                observation = dict(observation)
                additional_info = observation.get("additional_info")
                additional_info = dict(additional_info) if isinstance(additional_info, Mapping) else {}
                additional_info["robodojo_go_identity"] = self.session.identity.to_dict()
                observation["additional_info"] = additional_info
            started = perf_counter()
            try:
                self.model.update_obs(observation)
            except Exception as exc:
                _event("observation_forward_failed", message.identity,
                       observation_sequence=message.sequence,
                       duration_ms=round((perf_counter() - started) * 1000),
                       error_type=type(exc).__name__)
                raise
            self._accepted_observation_digest = replay_digest
            _event("observation_forwarded", message.identity,
                   observation_sequence=message.sequence,
                   duration_ms=round((perf_counter() - started) * 1000),
                   session_lock_wait_ms=lock_wait_ms)
            return True

    def get_action(self) -> ActionPollResult:
        """Poll once, preserving RoboDojo eval's repeated-get_action semantics.

        The caller repeats this operation after ``wait``. A wait token is never
        converted into a robot action. An empty result means there are no more
        policy actions; the simulator still owns the task verdict.
        """
        lock_started = perf_counter()
        with self._call_lock:
            lock_wait_ms = round((perf_counter() - lock_started) * 1000)
            _event("policy_action_lock_acquired", self._last_observation.identity if self._last_observation else self.session.identity,
                   observation_sequence=self._last_observation_sequence,
                   session_lock_wait_ms=lock_wait_ms)
            return self._get_action_locked()

    def wait_for_action(self, timeout_s: float | None = None) -> ActionPollResult:
        """Repeat XPolicyLab get_action while it reports wait, as RoboDojo eval does."""
        deadline = None if timeout_s is None else monotonic() + max(0.0, timeout_s)
        lock_started = perf_counter()
        with self._call_lock:
            lock_wait_ms = round((perf_counter() - lock_started) * 1000)
            if self._last_observation is not None:
                _event("policy_action_lock_acquired", self._last_observation.identity,
                       observation_sequence=self._last_observation_sequence,
                       session_lock_wait_ms=lock_wait_ms)
            while True:
                result = self._get_action_locked()
                if result.kind != "wait":
                    return result
                if deadline is not None and monotonic() >= deadline:
                    return result

    def _get_action_locked(self) -> ActionPollResult:
        observation = self._last_observation
        if observation is None:
            raise RuntimeError("cannot request an action before the first observation")
        if self._policy_done or self._session_ended:
            return ActionPollResult("policy_done")

        _event("policy_action_poll_started", observation.identity,
               observation_sequence=observation.sequence)
        started = perf_counter()
        try:
            result = self.model.get_action()
        except Exception as exc:
            _event("policy_action_poll_failed", observation.identity,
                   observation_sequence=observation.sequence,
                   duration_ms=round((perf_counter() - started) * 1000),
                   error_type=type(exc).__name__)
            raise
        duration_ms = round((perf_counter() - started) * 1000)
        if result is None or (isinstance(result, list) and not result):
            self._policy_done = True
            _event("policy_done", observation.identity,
                   observation_sequence=observation.sequence, return_kind="empty",
                   duration_ms=duration_ms)
            self.queue.close()
            return ActionPollResult("policy_done")
        if not isinstance(result, list):
            raise InvalidPolicyActionError("XPolicyLab get_action must return a list of action objects")
        if _is_wait(result, self._control_protocol):
            _event("policy_wait", observation.identity,
                   observation_sequence=observation.sequence, return_kind="wait",
                   duration_ms=duration_ms)
            return ActionPollResult("wait")
        try:
            normalized = _validate_action_chunk(result, self._control_protocol)
        except InvalidPolicyActionError as exc:
            _event("policy_action_rejected", observation.identity,
                   observation_sequence=observation.sequence,
                   duration_ms=duration_ms, error=str(exc))
            raise

        if len(normalized) == 1:
            action = normalized[0]
            action_type = "joint"
        else:
            action = {"actions": normalized}
            action_type = "joint_chunk"
        available_at = utc_now()
        self._last_action_sequence += 1
        message_out = ActionMessage(
            identity=observation.identity,
            sequence=self._last_action_sequence,
            action_type=action_type,
            action=action,
            created_at=available_at,
            available_at=available_at,
            source="policy_service",
        )
        self.queue.put(message_out)
        _event("action_enqueued", observation.identity,
               observation_sequence=observation.sequence,
               action_sequence=message_out.sequence,
               action_type=message_out.action_type,
               duration_ms=duration_ms,
               queue_depth=len(self.queue))
        delivered = self.queue.get(timeout=0)
        if delivered is None:  # Defensive: put/get occur under this serialized poll.
            raise RuntimeError("action queue did not return the action just enqueued")
        _event("action_dequeued", observation.identity,
               observation_sequence=observation.sequence,
               action_sequence=delivered.sequence,
               action_type=delivered.action_type,
               queue_depth=len(self.queue))
        return ActionPollResult("action", delivered)

    def end(self, result: dict[str, Any] | None = None) -> Any:
        with self._call_lock:
            callback = getattr(self.model, "on_trial_end", None)
            outcome = callback(result) if callable(callback) else None
            self._session_ended = True
            self._policy_done = True
            self.queue.close()
            return outcome


class PolicySessionStateError(RuntimeError):
    """A request that conflicts with the current policy-session lifecycle."""


class InvalidPolicyActionError(ValueError):
    """The policy returned neither a declared control reply nor robot actions."""


def _is_wait(result: list[Any], control_protocol: Mapping[str, Any] | None = None) -> bool:
    if len(result) != 1 or not isinstance(result[0], dict):
        return False
    marker = (control_protocol or {}).get("wait")
    if not isinstance(marker, Mapping):
        return False
    key = marker.get("key")
    value = marker.get("value")
    return (
        isinstance(key, str) and isinstance(value, str)
        and set(result[0]) == {key}
        and isinstance(result[0][key], str) and result[0][key] == value
    )


_ACTION_FIELDS = {
    prefix + field
    for prefix in ("", "left_", "right_")
    for field in ("arm_joint_state", "ee_joint_state", "ee_pose", "tcp_pose", "delta_ee_pose")
}


def _validate_action_chunk(
    result: list[Any], control_protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Validate every item before the chunk can acquire a sequence or be queued.

    Robot-specific joint dimensions and required arms belong to the simulator.
    Here we enforce the shared action vocabulary and numeric wire format, so a
    missing/mismatched control declaration cannot become a robot command.
    """
    normalized = []
    for index, action in enumerate(result):
        location = f"XPolicyLab action chunk[{index}]"
        if not isinstance(action, dict) or not action:
            raise InvalidPolicyActionError(f"{location} must be a non-empty action object")
        if _is_wait([action], control_protocol):
            raise InvalidPolicyActionError(
                f"{location}: control_protocol.wait must be the only item in the reply"
            )
        unknown = [key for key in action if key not in _ACTION_FIELDS]
        if unknown:
            raise InvalidPolicyActionError(
                f"{location} has unknown action fields {unknown!r}; a wait/control reply "
                "must exactly match the registered control_protocol.wait and be the only item"
            )
        converted = _json_compatible(action)
        for key, values in converted.items():
            field_location = f"{location}.{key}"
            if not isinstance(values, list) or not values:
                raise InvalidPolicyActionError(
                    f"{field_location} must be a non-empty 1D numeric array"
                )
            for value in values:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise InvalidPolicyActionError(
                        f"{field_location} must contain only finite numbers in a 1D array"
                    )
                try:
                    finite = math.isfinite(value)
                except OverflowError:
                    finite = False
                if not finite:
                    raise InvalidPolicyActionError(f"{field_location} must contain only finite numbers")
            if key.endswith("_pose") and len(values) != 7:
                raise InvalidPolicyActionError(f"{field_location} must contain 7 pose values")
        normalized.append(converted)
    return normalized


def _event(name: str, identity: Any, **fields: Any) -> None:
    payload = {
        "event": name,
        "timestamp": utc_now(),
        "simulation_run_id": identity.simulation_run_id,
        "policy_session_id": identity.policy_session_id,
        "workstation_id": identity.workstation_id,
        **fields,
    }
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), flush=True)


def _json_compatible(value: Any) -> Any:
    """Convert NumPy-like action values without importing NumPy in core code."""

    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_compatible(tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return value
