"""Policy registration, instance binding and session orchestration."""

from __future__ import annotations

import uuid
import os
import sys
import json
from dataclasses import dataclass, field, replace
from threading import Lock, RLock
from typing import Any, Callable

from core.models import (
    ExecutionIdentity,
    EnvironmentState,
    ObservationMessage,
    PolicyInstance,
    PolicySession,
    PolicySessionState,
    PolicyEnvironment,
    PolicyDefinition,
    PolicyInstanceState,
    utc_now,
)

from .environment_manager import EnvironmentError, EnvironmentManager, PolicyEnvironmentSpec
from .instance_manager import PolicyInstanceManager, PolicyLaunchSpec
from .session_runtime import ActionPollResult, PolicySessionRuntime, PolicySessionStateError
from .validator import ValidationReport, validate_policy_package
from .xpolicylab_client import XPolicyLabClient, XPolicyLabClientConfig


class PolicyAccessError(RuntimeError):
    """Raised when an access-layer operation cannot be completed."""


class PolicyExecutionError(PolicyAccessError):
    """Raised after an Agent/model failure during an observation exchange."""


class PolicySessionConflict(PolicyAccessError):
    """Raised when a request arrives after its policy session has moved on."""


def _log_event(name: str, identity: ExecutionIdentity, **fields: Any) -> None:
    payload = {
        "event": name,
        "simulation_run_id": identity.simulation_run_id,
        "policy_session_id": identity.policy_session_id,
        "workstation_id": identity.workstation_id,
        **fields,
    }
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), flush=True)


@dataclass
class _SessionHandle:
    session: PolicySession
    runtime: PolicySessionRuntime
    client: Any
    instance_id: str
    end_lock: Lock = field(default_factory=Lock)


ClientBuilder = Callable[[ExecutionIdentity, PolicyInstance], Any]


class PolicyAccessService:
    """Coordinate policy definitions, instances and live sessions."""

    def __init__(
        self,
        *,
        instance_manager: PolicyInstanceManager | None = None,
        environment_manager: EnvironmentManager | None = None,
        client_builder: ClientBuilder | None = None,
    ) -> None:
        try:
            instances_per_gpu = int(os.environ.get("POLICY_INSTANCES_PER_GPU", "30"))
        except ValueError as exc:
            raise ValueError("POLICY_INSTANCES_PER_GPU must be an integer between 1 and 30") from exc
        if not 1 <= instances_per_gpu <= 30:
            raise ValueError("POLICY_INSTANCES_PER_GPU must be between 1 and 30")
        self.instances_per_gpu = instances_per_gpu
        self.instance_manager = instance_manager or PolicyInstanceManager()
        self.environment_manager = environment_manager or EnvironmentManager()
        self._policies: dict[str, PolicyDefinition] = {}
        self._launch_specs: dict[str, PolicyLaunchSpec] = {}
        self._control_protocols: dict[str, dict[str, Any]] = {}
        self._launch_locks: dict[str, RLock] = {}
        self._sessions: dict[str, _SessionHandle] = {}
        self._active_instances: set[str] = set()
        self._client_builder = client_builder
        self._lock = RLock()

    def register_policy(
        self,
        definition: PolicyDefinition,
        *,
        package_dir: str | None = None,
        environment_spec: PolicyEnvironmentSpec | None = None,
        prepare_environment: bool = False,
        launch_spec: PolicyLaunchSpec | None = None,
        validation_report: ValidationReport | None = None,
        control_protocol: dict[str, Any] | None = None,
    ) -> ValidationReport | None:
        report = validation_report or (validate_policy_package(package_dir) if package_dir is not None else None)
        if report is not None and report.package != definition.policy_name:
            raise PolicyAccessError("policy name does not match policy package")
        if environment_spec is not None:
            environment = self.register_environment(environment_spec, prepare=prepare_environment)
            if definition.environment_ref is not None and definition.environment_ref != environment.environment_id:
                raise PolicyAccessError("policy environment_ref does not match environment_spec")
            definition = replace(definition, environment_ref=environment.environment_id)
        elif definition.environment_ref is not None:
            try:
                self.environment_manager.get(definition.environment_ref)
            except EnvironmentError as exc:
                raise PolicyAccessError(str(exc)) from exc
        with self._lock:
            if definition.policy_id in self._policies:
                raise PolicyAccessError(f"policy already registered: {definition.policy_id}")
            self._policies[definition.policy_id] = definition
            self._launch_locks[definition.policy_id] = RLock()
            if launch_spec is not None:
                self._launch_specs[definition.policy_id] = launch_spec
            if control_protocol is not None:
                self._control_protocols[definition.policy_id] = dict(control_protocol)
        return report

    def list_policies(self) -> tuple[PolicyDefinition, ...]:
        with self._lock:
            return tuple(self._policies[key] for key in sorted(self._policies))

    def max_instances_per_gpu(self, policy_id: str) -> int:
        return self.instances_per_gpu

    def register_environment(
        self,
        spec: PolicyEnvironmentSpec,
        *,
        prepare: bool = False,
    ) -> PolicyEnvironment:
        try:
            environment = self.environment_manager.register(spec)
            if prepare:
                environment = self.environment_manager.prepare(environment.environment_id)
                if environment.state is EnvironmentState.ERROR:
                    message = (
                        environment.error.get("message", "environment preparation failed")
                        if environment.error
                        else "environment preparation failed"
                    )
                    raise EnvironmentError(message)
            return environment
        except EnvironmentError as exc:
            raise PolicyAccessError(str(exc)) from exc

    def prepare_environment(self, environment_id: str) -> PolicyEnvironment:
        try:
            return self.environment_manager.prepare(environment_id)
        except EnvironmentError as exc:
            raise PolicyAccessError(str(exc)) from exc

    def start_instance(self, policy_id: str, spec: PolicyLaunchSpec) -> PolicyInstance:
        with self._lock:
            definition = self._policies.get(policy_id)
            if definition is None:
                raise PolicyAccessError(f"unknown policy: {policy_id}")
            launch_lock = self._launch_locks.setdefault(policy_id, RLock())
        environment_id = definition.environment_ref or spec.environment_id
        if definition.environment_ref and spec.environment_id and definition.environment_ref != spec.environment_id:
            raise PolicyAccessError("launch environment does not match policy environment_ref")
        if environment_id is not None:
            try:
                environment = self.environment_manager.require_ready(environment_id)
            except EnvironmentError as exc:
                raise PolicyAccessError(str(exc)) from exc
            spec = self._bind_environment(spec, environment)
        # Serialize capacity checks and starts per policy. This closes the race
        # where two session requests both observe no READY instance and launch
        # duplicate policy servers.
        with launch_lock:
            with self._lock:
                self._ensure_capacity_locked(policy_id, self.instances_per_gpu)
            return self.instance_manager.start(policy_id, spec)

    def _ensure_capacity_locked(self, policy_id: str, max_instances: int) -> None:
        live_states = {
            PolicyInstanceState.STARTING,
            PolicyInstanceState.READY,
            PolicyInstanceState.RUNNING,
            PolicyInstanceState.STOPPING,
        }
        live = sum(
            instance.state in live_states
            for instance in self.instance_manager.list(policy_id=policy_id)
        )
        if live >= max_instances:
            raise PolicyAccessError(
                f"policy instance limit reached for {policy_id}: "
                f"{live}/{max_instances} instance(s) are still active"
            )

    @staticmethod
    def _bind_environment(
        spec: PolicyLaunchSpec,
        environment: PolicyEnvironment,
    ) -> PolicyLaunchSpec:
        """Bind identity and replace an implicit Python command when possible.

        Custom launch wrappers remain untouched; their explicit command is the
        source of truth.  Direct ``python`` commands use the validated
        executable from the environment so the current shell cannot silently
        select a different interpreter.
        """

        command = spec.command
        executable_name = os.path.basename(command[0])
        python_command = (
            command[0] == sys.executable
            or executable_name == "python"
            or executable_name.startswith("python3")
        )
        if environment.runtime_type.value != "container" and python_command:
            command = (environment.executable, *command[1:])
        return replace(
            spec,
            command=command,
            cwd=spec.cwd or environment.working_dir,
            environment_id=environment.environment_id,
        )

    def create_session(
        self,
        policy_id: str,
        identity: ExecutionIdentity,
        *,
        client: Any | None = None,
        client_builder: ClientBuilder | None = None,
        client_config: XPolicyLabClientConfig | None = None,
    ) -> PolicySession:
        identity.require("simulation_run_id", "workstation_id")
        with self._lock:
            if policy_id not in self._policies:
                raise PolicyAccessError(f"unknown policy: {policy_id}")
            launch_spec = self._launch_specs.get(policy_id)
            launch_lock = self._launch_locks.setdefault(policy_id, RLock())
        # Reserve an available instance before constructing the session so two
        # concurrent requests cannot bind to the same READY process.
        with launch_lock:
            with self._lock:
                instance = self._find_available_instance(policy_id)
            if instance is None:
                if launch_spec is None:
                    raise PolicyAccessError(f"no ready policy instance for policy: {policy_id}")
                with self._lock:
                    instance = self._find_available_instance(policy_id)
                if instance is None:
                    try:
                        instance = self.start_instance(policy_id, launch_spec)
                    except Exception as exc:
                        raise PolicyAccessError(f"policy instance startup failed: {exc}") from exc
            with self._lock:
                if identity.policy_id not in (None, policy_id):
                    raise PolicyAccessError("execution policy_id does not match requested policy")
                if identity.policy_instance_id not in (None, instance.policy_instance_id):
                    raise PolicyAccessError("execution policy_instance_id does not match selected instance")
                session_id = identity.policy_session_id or f"policy_session_{uuid.uuid4().hex}"
                identity = replace(
                    identity,
                    policy_id=policy_id,
                    policy_instance_id=instance.policy_instance_id,
                    policy_session_id=session_id,
                )
                session = PolicySession(
                    session_id,
                    instance.policy_instance_id,
                    PolicySessionState.CREATED,
                    identity,
                    utc_now(),
                )
                if client is not None and client_builder is not None:
                    raise PolicyAccessError("provide client or client_builder, not both")
                if client is None:
                    builder = client_builder or self._client_builder
                    if builder is not None:
                        client = builder(identity, instance)
                    else:
                        if not instance.host or instance.port is None:
                            raise PolicyAccessError("policy instance has no websocket endpoint")
                        client = XPolicyLabClient(
                            identity,
                            client_config or XPolicyLabClientConfig(
                                url=f"ws://{instance.host}:{instance.port}"
                            ),
                        )
                runtime = PolicySessionRuntime(
                    session,
                    client,
                    self._control_protocols.get(policy_id),
                )
                handle = _SessionHandle(session, runtime, client, instance.policy_instance_id)
                self._sessions[session_id] = handle
                self._active_instances.add(instance.policy_instance_id)
        try:
            runtime.reset()
        except Exception as exc:
            self._fail_session(session_id, exc)
            raise PolicyAccessError(f"policy reset failed: {exc}") from exc
        with self._lock:
            handle.session = replace(handle.session, state=PolicySessionState.READY)
            self.instance_manager.mark_running(instance.policy_instance_id)
            _log_event("policy_session_ready", handle.session.identity,
                       policy_instance_id=instance.policy_instance_id)
            return handle.session

    def handle_observation(self, message: ObservationMessage):
        handle = self._require_session(message.identity.policy_session_id)
        if handle.session.state in {
            PolicySessionState.FINISHED,
            PolicySessionState.STOPPED,
            PolicySessionState.ERROR,
        }:
            raise PolicySessionConflict("policy session is already terminal")
        try:
            handle.runtime.handle_observation(message)
        except PolicySessionStateError as exc:
            raise PolicySessionConflict(str(exc)) from exc
        except Exception as exc:
            self._fail_session(message.identity.policy_session_id, exc)
            raise PolicyExecutionError(f"policy observation failed: {exc}") from exc
        with self._lock:
            if handle.session.state not in {
                PolicySessionState.FINISHED,
                PolicySessionState.STOPPED,
                PolicySessionState.ERROR,
            }:
                handle.session = replace(handle.session, state=PolicySessionState.WAITING)
        return {"status": "observation_accepted", "sequence": message.sequence}

    def poll_action(self, policy_session_id: str, *, timeout_s: float | None = None):
        handle = self._require_session(policy_session_id)
        if handle.session.state in {
            PolicySessionState.FINISHED,
            PolicySessionState.STOPPED,
            PolicySessionState.ERROR,
        }:
            return ActionPollResult("policy_done")
        try:
            result: ActionPollResult = handle.runtime.wait_for_action(timeout_s)
        except Exception as exc:
            self._fail_session(policy_session_id, exc)
            raise PolicyExecutionError(f"policy action polling failed: {exc}") from exc
        with self._lock:
            if handle.session.state not in {
                PolicySessionState.FINISHED,
                PolicySessionState.STOPPED,
                PolicySessionState.ERROR,
            }:
                if result.kind == "action":
                    state = PolicySessionState.RUNNING
                else:
                    # The policy has no more actions. Simulation owns the verdict.
                    state = PolicySessionState.WAITING
                handle.session = replace(handle.session, state=state)
        return result

    def get_session(self, policy_session_id: str) -> PolicySession:
        with self._lock:
            return self._require_session(policy_session_id).session

    def get_session_control_protocol(self, policy_session_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._require_session(policy_session_id).session
            return dict(self._control_protocols.get(session.identity.policy_id or "", {}))

    def end_session(self, policy_session_id: str, result: dict[str, Any] | None = None) -> PolicySession:
        handle = self._require_session(policy_session_id)
        _log_event("policy_session_end_requested", handle.session.identity,
                   result_status=(result or {}).get("status"),
                   result_success=(result or {}).get("success"))
        return self._finish_session(policy_session_id, PolicySessionState.FINISHED, result)

    def stop_session(self, policy_session_id: str) -> PolicySession:
        return self._finish_session(policy_session_id, PolicySessionState.STOPPED, None)

    def stop_instance(self, instance_id: str) -> PolicyInstance:
        with self._lock:
            session_ids = [sid for sid, handle in self._sessions.items() if handle.instance_id == instance_id]
        for session_id in session_ids:
            self.stop_session(session_id)
        return self.instance_manager.stop(instance_id)

    def close(self) -> None:
        with self._lock:
            session_ids = list(self._sessions)
        for session_id in session_ids:
            self.stop_session(session_id)
        self.instance_manager.close()

    def _find_available_instance(self, policy_id: str) -> PolicyInstance | None:
        for instance in self.instance_manager.list(policy_id=policy_id):
            if instance.state is PolicyInstanceState.READY and instance.policy_instance_id not in self._active_instances:
                return instance
        return None

    def _require_session(self, session_id: str | None) -> _SessionHandle:
        if not session_id:
            raise PolicyAccessError("policy_session_id is required")
        with self._lock:
            handle = self._sessions.get(session_id)
            if handle is None:
                raise PolicyAccessError(f"unknown policy session: {session_id}")
            return handle

    def _finish_session(
        self,
        session_id: str,
        state: PolicySessionState,
        result: dict[str, Any] | None,
    ) -> PolicySession:
        handle = self._require_session(session_id)
        with handle.end_lock:
            if handle.session.state in {
                PolicySessionState.FINISHED,
                PolicySessionState.STOPPED,
                PolicySessionState.ERROR,
            }:
                return handle.session
            try:
                if state is PolicySessionState.FINISHED:
                    handle.runtime.end(result)
                else:
                    handle.runtime.end({"status": "stopped"})
            finally:
                close = getattr(handle.client, "close", None)
                if callable(close):
                    close()
                with self._lock:
                    handle.session = replace(handle.session, state=state, ended_at=utc_now())
                    self._active_instances.discard(handle.instance_id)
                    try:
                        self.instance_manager.mark_ready(handle.instance_id)
                    except RuntimeError:
                        # A process that exited while ending remains in error state.
                        pass
                    _log_event("policy_session_ended", handle.session.identity,
                               state=state.value, policy_instance_id=handle.instance_id)
                    return handle.session

    def _fail_session(self, session_id: str, error: Exception) -> None:
        handle = self._require_session(session_id)
        try:
            handle.runtime.queue.close()
            close = getattr(handle.client, "close", None)
            if callable(close):
                close()
        finally:
            with self._lock:
                if handle.session.state in {
                    PolicySessionState.FINISHED,
                    PolicySessionState.STOPPED,
                    PolicySessionState.ERROR,
                }:
                    return
                handle.session = replace(handle.session, state=PolicySessionState.ERROR, ended_at=utc_now())
                self._active_instances.discard(handle.instance_id)
                try:
                    self.instance_manager.mark_ready(handle.instance_id)
                except RuntimeError:
                    pass
                _log_event("policy_session_failed", handle.session.identity,
                           error_type=type(error).__name__, error=str(error),
                           policy_instance_id=handle.instance_id)
