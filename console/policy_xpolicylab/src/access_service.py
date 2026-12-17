"""Policy registration, instance binding and session orchestration."""

from __future__ import annotations

import uuid
import os
import sys
import json
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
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
from .catalog import REPOSITORY_ROOT, load_launch_profile, load_policy_manifest
from .package_revision import PackageRevision, package_revision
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
        results_root: str | Path | None = None,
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
        self._package_dirs: dict[str, Path] = {}
        self._package_revisions: dict[str, PackageRevision] = {}
        self._instance_codes: dict[str, dict] = {}
        self._results_root = Path(results_root).expanduser().resolve() if results_root else None
        self._launch_locks: dict[str, RLock] = {}
        self._sessions: dict[str, _SessionHandle] = {}
        self._active_instances: set[str] = set()
        self._connecting_sessions: set[str] = set()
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
        if package_dir is not None:
            package_path = Path(package_dir).resolve()
            revision = package_revision(package_path)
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
            if package_dir is not None:
                self._package_dirs[definition.policy_id] = package_path
                self._package_revisions[definition.policy_id] = revision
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

    def instance_code(self, instance_id: str) -> dict | None:
        with self._lock:
            return deepcopy(self._instance_codes.get(instance_id))

    def _launch_lock(self, policy_id: str) -> RLock:
        with self._lock:
            if policy_id not in self._policies:
                raise PolicyAccessError(f"unknown policy: {policy_id}")
            return self._launch_locks[policy_id]

    def start_instance(self, policy_id: str, spec: PolicyLaunchSpec) -> PolicyInstance:
        with self._launch_lock(policy_id):
            self._refresh_changed_package(policy_id)
            return self._start_instance(policy_id, spec)

    def _start_instance(self, policy_id: str, spec: PolicyLaunchSpec) -> PolicyInstance:
        # Both explicit starts and automatic allocation hold the per-policy lock.
        definition = self._policies[policy_id]
        environment_id = definition.environment_ref or spec.environment_id
        if definition.environment_ref and spec.environment_id and definition.environment_ref != spec.environment_id:
            raise PolicyAccessError("launch environment does not match policy environment_ref")
        if environment_id is not None:
            try:
                environment = self.environment_manager.require_ready(environment_id)
            except EnvironmentError as exc:
                raise PolicyAccessError(str(exc)) from exc
            spec = self._bind_environment(spec, environment)
        with self._lock:
            self._ensure_capacity_locked(policy_id, self.instances_per_gpu)
        package = self._package_dirs.get(policy_id)
        revision = self._package_revisions.get(policy_id)
        if package is None or revision is None:
            return self.instance_manager.start(policy_id, spec)
        code = revision.launch_code(package)
        # CPython's default pyc validation can miss equal-size edits within one
        # second. Share bytecode only between workers of the same revision.
        env = dict(spec.env or {})
        cache = (env.get("PYTHONPYCACHEPREFIX") or os.getenv("PYTHONPYCACHEPREFIX")
                 or REPOSITORY_ROOT / "var" / "policy_pycache")
        env["PYTHONPYCACHEPREFIX"] = str(Path(cache) / revision.revision)
        spec = replace(spec, env=env)
        instance = self.instance_manager.start(policy_id, spec)
        # A pull during slow startup can leave a process with mixed imports.
        try:
            if package_revision(package) != revision:
                raise PolicyAccessError("policy code changed during startup; retry with the new version")
        except (OSError, ValueError, PolicyAccessError) as exc:
            self.instance_manager.stop(instance.policy_instance_id)
            raise PolicyAccessError(f"could not verify policy startup: {exc}") from exc
        with self._lock:
            self._instance_codes[instance.policy_instance_id] = code
        return instance

    def _refresh_changed_package(self, policy_id: str) -> None:
        # Hashing files and stopping old processes must not stall unrelated policies.
        package_dir = self._package_dirs.get(policy_id)
        if package_dir is None:
            return
        try:
            revision = package_revision(package_dir)
        except (OSError, ValueError) as exc:
            raise PolicyAccessError(f"cannot read policy package: {exc}") from exc
        if revision != self._package_revisions.get(policy_id):
            manifest = load_policy_manifest(package_dir)
            if self._package_revisions[policy_id].has_launch_profile and not revision.has_launch_profile:
                raise PolicyAccessError("policy launch.json was removed")
            if revision.has_launch_profile:
                profile = load_launch_profile(package_dir)
                self._launch_specs[policy_id] = PolicyLaunchSpec(
                    command=tuple(profile["command"]),
                    port=profile["port"],
                    port_count=profile.get("port_count", 1),
                    host=profile.get("host", "127.0.0.1"),
                    cwd=profile.get("cwd"),
                    env=profile.get("env"),
                    log_path=profile.get("log_path"),
                    ready_timeout_s=profile.get("ready_timeout_s", 30.0),
                    poll_interval_s=profile.get("poll_interval_s", 0.1),
                )
            self._control_protocols[policy_id] = dict(manifest.get("control_protocol") or {})
            self._package_revisions[policy_id] = revision

        with self._lock:
            stale = [
                i.policy_instance_id for i in self.instance_manager.list(policy_id=policy_id)
                if i.state is PolicyInstanceState.READY and i.policy_instance_id not in self._active_instances
                and not self._matches_revision(i)
            ]
        for instance_id in stale:
            self.instance_manager.stop(instance_id)

    def _matches_revision(self, instance: PolicyInstance) -> bool:
        expected = self._package_revisions.get(instance.policy_id)
        code = self._instance_codes.get(instance.policy_instance_id)
        return expected is None or (code is not None and code["revision"] == expected.revision)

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
        # Reserve an available instance before constructing the session so two
        # concurrent requests cannot bind to the same READY process.
        with self._launch_lock(policy_id):
            self._refresh_changed_package(policy_id)
            with self._lock:
                launch_spec = self._launch_specs.get(policy_id)
                instance = self._find_available_instance(policy_id)
            if instance is None:
                if launch_spec is None:
                    raise PolicyAccessError(f"no ready policy instance for policy: {policy_id}")
                try:
                    instance = self._start_instance(policy_id, launch_spec)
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
                    policy_code=self.instance_code(instance.policy_instance_id),
                )
                if client is not None and client_builder is not None:
                    raise PolicyAccessError("provide client or client_builder, not both")
                previous = self._sessions.get(session_id)
                if session_id in self._connecting_sessions or (previous and not previous.session.ended_at):
                    raise PolicySessionConflict(f"policy session already exists: {session_id}")
                protocol = self._control_protocols.get(policy_id)
                self._connecting_sessions.add(session_id)
                self._active_instances.add(instance.policy_instance_id)
        # Opening the WebSocket can block. Reserve the instance first, then
        # connect outside both locks so unrelated sessions can keep polling.
        if self._results_root and identity.batch_id and identity.execution_id and session.policy_code:
            try:
                from result_store.policy_code import write_policy_code
                write_policy_code(self._results_root, identity.to_dict(), session.policy_code)
            except Exception as exc:
                # A storage failure says nothing about the health of the policy server.
                with self._lock:
                    self._active_instances.discard(instance.policy_instance_id)
                    self._connecting_sessions.discard(session_id)
                _log_event("policy_code_write_failed", identity, error_type=type(exc).__name__)
                raise PolicyAccessError(f"could not record policy code: {exc}") from exc
        builder = client_builder or self._client_builder
        managed_endpoint = client is None and builder is None and client_config is None
        try:
            if client is None:
                if builder is not None:
                    client = builder(identity, instance)
                else:
                    if not instance.host or instance.port is None:
                        raise PolicyAccessError("policy instance has no websocket endpoint")
                    client = XPolicyLabClient(
                        identity,
                        client_config or XPolicyLabClientConfig(url=f"ws://{instance.host}:{instance.port}"),
                    )
            runtime = PolicySessionRuntime(session, client, protocol)
            with self._lock:
                handle = _SessionHandle(session, runtime, client, instance.policy_instance_id)
                self._sessions[session_id] = handle
        except Exception as exc:
            try:
                if managed_endpoint:
                    self.instance_manager.stop(instance.policy_instance_id, timeout_s=1.0)
                close = getattr(client, "close", None)
                if callable(close):
                    close()
            finally:
                with self._lock:
                    self._active_instances.discard(instance.policy_instance_id)
            _log_event("policy_connect_failed", identity, port=instance.port, error_type=type(exc).__name__)
            raise PolicyAccessError(f"policy connection failed on port {instance.port}: {exc}") from exc
        finally:
            with self._lock:
                self._connecting_sessions.discard(session_id)
        try:
            runtime.reset()
        except Exception as exc:
            self._fail_session(session_id, exc)
            raise PolicyAccessError(f"policy reset failed: {exc}") from exc
        with self._lock:
            handle.session = replace(handle.session, state=PolicySessionState.READY)
            self.instance_manager.mark_running(instance.policy_instance_id)
            _log_event("policy_session_ready", handle.session.identity,
                       policy_instance_id=instance.policy_instance_id, policy_code=session.policy_code)
            return handle.session

    def handle_observation(self, message: ObservationMessage, *, replay_digest: bytes | None = None):
        handle = self._require_session(message.identity.policy_session_id)
        if handle.session.state in {
            PolicySessionState.FINISHED,
            PolicySessionState.STOPPED,
            PolicySessionState.ERROR,
        }:
            raise PolicySessionConflict("policy session is already terminal")
        try:
            forwarded = handle.runtime.handle_observation(message, replay_digest=replay_digest)
        except PolicySessionStateError as exc:
            raise PolicySessionConflict(str(exc)) from exc
        except Exception as exc:
            self._fail_session(message.identity.policy_session_id, exc)
            raise PolicyExecutionError(f"policy observation failed: {exc}") from exc
        with self._lock:
            if forwarded and handle.session.state not in {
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
            if (instance.state is PolicyInstanceState.READY
                    and instance.policy_instance_id not in self._active_instances
                    and self._matches_revision(instance)):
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
