"""HTTP JSON API used by 63 sim_node to exchange observations and actions."""

from __future__ import annotations

import hmac
import json
import subprocess
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from core.codec import decode_identity, decode_observation, decode_policy_definition
from .access_service import (
    PolicyAccessError, PolicyAccessService, PolicyExecutionError, PolicySessionConflict,
)
from .catalog import load_launch_profile, policy_root, validate_package_in_runtime
from .instance_manager import PolicyLaunchSpec
from .validator import ValidationReport


class PolicyAccessHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, service: PolicyAccessService, token: str | None = None):
        super().__init__(address, _PolicyAccessHandler)
        self.service = service
        self.token = token


class _PolicyAccessHandler(BaseHTTPRequestHandler):
    server: PolicyAccessHTTPServer
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler contract
        if not self._authorized():
            return
        path, query = self._path_query()
        if path == "/v1/policies":
            policies = []
            for definition in self.server.service.list_policies():
                instances = self.server.service.instance_manager.list(policy_id=definition.policy_id)
                policies.append({
                    "policy": definition.to_dict(),
                    "instances": [instance.to_dict() for instance in instances],
                    "max_instances_per_gpu": self.server.service.max_instances_per_gpu(definition.policy_id),
                })
            self._json_response(HTTPStatus.OK, {"policies": policies})
            return
        if path == "/v1/resources":
            observed_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            try:
                output = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,memory.free,utilization.gpu",
                     "--format=csv,noheader,nounits"],
                    text=True, timeout=3,
                )
                gpus = []
                for line in output.splitlines():
                    fields = [part.strip() for part in line.split(",")]
                    if len(fields) != 5:
                        continue
                    index, total, used, free, utilization = fields

                    def number(value: str) -> float | None:
                        try:
                            return float(value)
                        except ValueError:
                            return None

                    gpus.append({
                        "gpu_index": index,
                        "memory_total_mib": number(total),
                        "memory_used_mib": number(used),
                        "memory_free_mib": number(free),
                        "utilization_percent": number(utilization),
                        "observed_at": observed_at,
                    })
                owned_pids = self.server.service.instance_manager.owned_process_ids()
                if owned_pids:
                    try:
                        process_output = subprocess.check_output(
                            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                             "--format=csv,noheader,nounits"],
                            text=True, timeout=3,
                        )
                        uuid_output = subprocess.check_output(
                            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                            text=True, timeout=3,
                        )
                        uuid_by_index = {}
                        for line in uuid_output.splitlines():
                            fields = [part.strip() for part in line.split(",", 1)]
                            if len(fields) == 2:
                                uuid_by_index[fields[1]] = fields[0]
                        owned_memory = {}
                        for line in process_output.splitlines():
                            fields = [part.strip() for part in line.split(",")]
                            if len(fields) != 3:
                                continue
                            gpu_uuid, pid_text, memory_text = fields
                            try:
                                if int(pid_text) not in owned_pids:
                                    continue
                                index = uuid_by_index.get(gpu_uuid)
                                if index is None or memory_text.upper() == "N/A":
                                    continue
                                owned_memory[index] = owned_memory.get(index, 0.0) + max(0.0, float(memory_text))
                            except ValueError:
                                continue
                        for gpu in gpus:
                            gpu["policy_memory_used_mib"] = owned_memory.get(str(gpu["gpu_index"]), 0.0)
                    except (OSError, subprocess.SubprocessError, ValueError):
                        for gpu in gpus:
                            gpu["policy_memory_used_mib"] = None
                else:
                    for gpu in gpus:
                        gpu["policy_memory_used_mib"] = 0.0
                self._json_response(HTTPStatus.OK, {"available": True, "gpus": gpus, "observed_at": observed_at})
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self._json_response(HTTPStatus.OK, {
                    "available": False, "gpus": [], "observed_at": observed_at, "error": str(exc),
                })
            return
        policy_parts = self._policy_parts(path)
        if policy_parts is not None:
            policy_id, suffix = policy_parts
            if suffix == "instances":
                try:
                    instances = self.server.service.instance_manager.list(policy_id=policy_id)
                    self._json_response(HTTPStatus.OK, {
                        "policy_id": policy_id,
                        "instances": [instance.to_dict() for instance in instances],
                    })
                except (KeyError, ValueError) as exc:
                    self._json_error(HTTPStatus.NOT_FOUND, "policy_not_found", str(exc))
                return
        parts = self._session_parts(path)
        if parts is None:
            self._json_error(HTTPStatus.NOT_FOUND, "not_found", "unknown endpoint")
            return
        session_id, suffix = parts
        try:
            if suffix == "actions":
                timeout = self._timeout(query)
                if timeout is None:
                    timeout = 20.0
                result = self.server.service.poll_action(session_id, timeout_s=timeout)
                if result.kind == "wait":
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if result.kind == "policy_done":
                    self._json_response(HTTPStatus.OK, {
                        "kind": "policy_done",
                        "policy_session_id": session_id,
                    })
                    return
                self._json_response(HTTPStatus.OK, result.action.to_dict())
                return
            if suffix == "":
                self._json_response(HTTPStatus.OK, self.server.service.get_session(session_id).to_dict())
                return
        except PolicyAccessError as exc:
            self._json_error(HTTPStatus.NOT_FOUND, "session_not_found", str(exc))
            return
        self._json_error(HTTPStatus.NOT_FOUND, "not_found", "unknown endpoint")

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler contract
        if not self._authorized():
            return
        path, _query = self._path_query()
        body = self._read_json()
        if body is None:
            return
        if path == "/v1/policies":
            try:
                definition = decode_policy_definition(body)
                package_dir = policy_root() / definition.policy_id
                launch_spec = None
                validation_report = None
                if (package_dir / "manifest.json").is_file():
                    profile = load_launch_profile(package_dir)
                    checked = validate_package_in_runtime(package_dir, profile["python"])
                    if checked["package"] != definition.policy_name or checked["entrypoint"] != definition.entrypoint:
                        raise ValueError("registered policy metadata does not match the validated package")
                    validation_report = ValidationReport(
                        package=checked["package"],
                        entrypoint=checked["entrypoint"],
                        checks=tuple(checked["checks"]),
                    )
                    launch_spec = PolicyLaunchSpec(
                        command=tuple(profile["command"]),
                        port=profile["port"],
                        port_count=profile.get("port_count", 1),
                        max_instances=profile.get("max_instances", 1),
                        host=profile.get("host", "127.0.0.1"),
                        cwd=profile.get("cwd"),
                        env=profile.get("env"),
                        log_path=profile.get("log_path"),
                        ready_timeout_s=profile.get("ready_timeout_s", 30.0),
                        poll_interval_s=profile.get("poll_interval_s", 0.1),
                    )
                report = self.server.service.register_policy(
                    definition,
                    package_dir=str(package_dir) if (package_dir / "manifest.json").is_file() else None,
                    launch_spec=launch_spec,
                    validation_report=validation_report,
                )
                self._json_response(HTTPStatus.CREATED, {
                    "policy": definition.to_dict(),
                    "validation": {
                        "package": report.package,
                        "entrypoint": report.entrypoint,
                        "checks": list(report.checks),
                        "max_instances_per_gpu": self.server.service.max_instances_per_gpu(definition.policy_id),
                    } if report else None,
                })
            except (PolicyAccessError, ValueError, KeyError, TypeError) as exc:
                self._json_error(HTTPStatus.BAD_REQUEST, "invalid_policy", str(exc))
            return
        policy_parts = self._policy_parts(path)
        if policy_parts is not None:
            policy_id, suffix = policy_parts
            if suffix == "instances":
                try:
                    command = body.get("command")
                    if not isinstance(command, list) or not all(isinstance(value, str) for value in command):
                        raise ValueError("command must be an array of strings")
                    spec = PolicyLaunchSpec(
                        command=tuple(command),
                        port=body.get("port"),
                        port_count=body.get("port_count", 1),
                        max_instances=body.get("max_instances", 1),
                        host=body.get("host", "127.0.0.1"),
                        cwd=body.get("cwd"),
                        env=body.get("env"),
                        log_path=body.get("log_path"),
                        ready_timeout_s=body.get("ready_timeout_s", 30.0),
                        poll_interval_s=body.get("poll_interval_s", 0.1),
                        environment_id=body.get("environment_id"),
                    )
                    instance = self.server.service.start_instance(policy_id, spec)
                    self._json_response(HTTPStatus.CREATED, instance.to_dict())
                except (PolicyAccessError, ValueError, KeyError, TypeError) as exc:
                    self._json_error(HTTPStatus.BAD_REQUEST, "instance_start_failed", str(exc))
                return
            if suffix.startswith("stop/"):
                instance_id = suffix.removeprefix("stop/")
                try:
                    instance = self.server.service.stop_instance(instance_id)
                    self._json_response(HTTPStatus.OK, instance.to_dict())
                except (KeyError, PolicyAccessError, RuntimeError) as exc:
                    self._json_error(HTTPStatus.NOT_FOUND, "instance_not_found", str(exc))
                return
        if path == "/v1/policy-sessions":
            try:
                identity_data = body.get("identity")
                if not isinstance(identity_data, dict):
                    raise ValueError("identity object is required")
                identity = decode_identity(identity_data)
                policy_id = body.get("policy_id") or identity.policy_id
                if not isinstance(policy_id, str) or not policy_id.strip():
                    raise ValueError("policy_id is required")
                session = self.server.service.create_session(policy_id, identity)
                instance = self.server.service.instance_manager.get(session.policy_instance_id)
                response = session.to_dict()
                response["policy_instance"] = instance.to_dict()
                self._json_response(HTTPStatus.CREATED, response)
            except (PolicyAccessError, ValueError, KeyError, TypeError) as exc:
                self._json_error(HTTPStatus.CONFLICT, "session_create_failed", str(exc))
            return
        parts = self._session_parts(path)
        if parts is None:
            self._json_error(HTTPStatus.NOT_FOUND, "not_found", "unknown endpoint")
            return
        session_id, suffix = parts
        try:
            if suffix == "observations":
                observation = decode_observation(body)
                if observation.identity.policy_session_id != session_id:
                    raise PolicyAccessError("path and observation policy_session_id differ")
                self.server.service.handle_observation(observation)
                self._json_response(
                    HTTPStatus.ACCEPTED,
                    {"accepted": True},
                )
                return
            if suffix == "end":
                result = body.get("result") if isinstance(body, dict) else None
                session = self.server.service.end_session(session_id, result)
                self._json_response(HTTPStatus.OK, session.to_dict())
                return
        except PolicyExecutionError as exc:
            self._json_error(HTTPStatus.BAD_GATEWAY, "policy_execution_failed", str(exc))
            return
        except PolicySessionConflict as exc:
            self._json_error(HTTPStatus.CONFLICT, "policy_session_conflict", str(exc))
            return
        except (PolicyAccessError, ValueError) as exc:
            self._json_error(HTTPStatus.BAD_REQUEST, "invalid_request", str(exc))
            return
        self._json_error(HTTPStatus.NOT_FOUND, "not_found", "unknown endpoint")

    def log_message(self, format: str, *args: Any) -> None:
        # Access-layer callers use structured platform logs; avoid stderr noise.
        return

    def _authorized(self) -> bool:
        expected = self.server.token
        if expected is None:
            return True
        value = self.headers.get("Authorization", "")
        prefix = "Bearer "
        if not value.startswith(prefix) or not hmac.compare_digest(value[len(prefix):], expected):
            self._json_error(HTTPStatus.UNAUTHORIZED, "unauthorized", "invalid node token")
            return False
        return True

    def _path_query(self) -> tuple[str, dict[str, list[str]]]:
        parsed = urlsplit(self.path)
        return parsed.path.rstrip("/"), parse_qs(parsed.query)

    @staticmethod
    def _session_parts(path: str) -> tuple[str, str] | None:
        prefix = "/v1/policy-sessions/"
        if not path.startswith(prefix):
            return None
        remainder = path[len(prefix):]
        segments = [segment for segment in remainder.split("/") if segment]
        if not segments or len(segments) > 2:
            return None
        return segments[0], segments[1] if len(segments) == 2 else ""

    @staticmethod
    def _policy_parts(path: str) -> tuple[str, str] | None:
        prefix = "/v1/policies/"
        if not path.startswith(prefix):
            return None
        segments = [segment for segment in path[len(prefix):].split("/") if segment]
        if not segments or len(segments) not in {2, 4}:
            return None
        if segments[1] != "instances":
            return None
        if len(segments) == 2:
            return segments[0], "instances"
        if segments[3] != "stop":
            return None
        return segments[0], f"stop/{segments[2]}"

    @staticmethod
    def _timeout(query: dict[str, list[str]]) -> float | None:
        values = query.get("timeout_s")
        if not values:
            return None
        try:
            timeout = float(values[0])
        except ValueError as exc:
            raise PolicyAccessError("timeout_s must be a number") from exc
        if timeout < 0:
            raise PolicyAccessError("timeout_s must be non-negative")
        return timeout

    def _read_json(self) -> dict[str, Any] | None:
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length or "0")
        except ValueError:
            self._json_error(HTTPStatus.BAD_REQUEST, "invalid_request", "invalid Content-Length")
            return None
        if length < 0 or length > 16 * 1024 * 1024:
            self._json_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request_too_large", "request body is too large")
            return None
        try:
            value = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._json_error(HTTPStatus.BAD_REQUEST, "invalid_json", str(exc))
            return None
        if not isinstance(value, dict):
            self._json_error(HTTPStatus.BAD_REQUEST, "invalid_json", "request body must be an object")
            return None
        return value

    def _json_response(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _json_error(self, status: HTTPStatus, code: str, message: str) -> None:
        self._json_response(status, {"error": {"code": code, "message": message}})


def create_http_server(
    host: str,
    port: int,
    service: PolicyAccessService,
    *,
    token: str | None = None,
) -> PolicyAccessHTTPServer:
    """Create a threaded API server; caller owns ``serve_forever``/shutdown."""

    return PolicyAccessHTTPServer((host, port), service, token)
