"""HTTP mock policy endpoint backed by the real session runtime and queue."""
from __future__ import annotations

import hmac
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from core.codec import decode_observation
from core.models import ExecutionIdentity, PolicySession, PolicySessionState, utc_now
from policy_xpolicylab.package.thin_smoke.model import Model
from policy_xpolicylab.src.session_runtime import PolicySessionRuntime


class _Session:
    def __init__(self, identity: ExecutionIdentity):
        self.policy_session_id = identity.policy_session_id
        self.runtime = PolicySessionRuntime(
            PolicySession(identity.policy_session_id, "policy_instance_mock", PolicySessionState.CREATED, identity, utc_now()),
            Model({"action_type": "joint"}),
        )
        self.runtime.reset()


class MockPolicyHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, token: str | None = None):
        super().__init__(address, _Handler)
        self.token = token
        self.sessions: dict[str, _Session] = {}
        self.sessions_lock = threading.RLock()

    def session(self, session_id: str) -> _Session:
        with self.sessions_lock:
            value = self.sessions.get(session_id)
        if value is None:
            raise KeyError(session_id)
        return value


class _Handler(BaseHTTPRequestHandler):
    server: MockPolicyHTTPServer
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        if not self._authorized():
            return
        path = urlsplit(self.path)
        parts = [part for part in path.path.split("/") if part]
        if len(parts) == 4 and parts[:2] == ["v1", "policy-sessions"] and parts[3] == "actions":
            try:
                result = self.server.session(parts[2]).runtime.get_action()
            except (ValueError, KeyError) as exc:
                self._json(404, {"error": {"code": "session_not_found", "message": str(exc)}})
                return
            if result.kind == "wait":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif result.kind == "policy_done":
                self._json(200, {"kind": "policy_done", "policy_session_id": parts[2]})
            else:
                self._json(200, result.action.to_dict())
            return
        self._json(404, {"error": {"code": "not_found", "message": "unknown endpoint"}})

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            return
        try:
            body = self._body()
            path = urlsplit(self.path)
            parts = [part for part in path.path.split("/") if part]
            if parts == ["v1", "mock-sessions"]:
                identity_data = body.get("identity")
                if not isinstance(identity_data, dict):
                    raise ValueError("identity object is required")
                identity_data = {key: value for key, value in identity_data.items() if key != "schema_version"}
                identity = ExecutionIdentity(**identity_data).require(
                    "policy_id", "policy_instance_id", "simulation_run_id",
                    "workstation_id", "policy_session_id",
                )
                session_id = identity.policy_session_id
                with self.server.sessions_lock:
                    existing = self.server.sessions.get(session_id)
                    if existing and existing.runtime.session.identity != identity:
                        raise ValueError("policy_session_id already belongs to another identity")
                    self.server.sessions.setdefault(session_id, _Session(identity))
                self._json(201, {"policy_session_id": session_id, "state": "ready"})
                return
            if len(parts) == 4 and parts[:2] == ["v1", "policy-sessions"]:
                session_id, action = parts[2], parts[3]
                session = self.server.session(session_id)
                if action == "observations":
                    message = decode_observation(body)
                    session.runtime.handle_observation(message)
                    self._json(202, {"accepted": True})
                    return
                if action == "end":
                    session.runtime.end(body.get("result"))
                    self._json(200, {"policy_session_id": session_id, "state": "finished"})
                    return
            self._json(404, {"error": {"code": "not_found", "message": "unknown endpoint"}})
        except (KeyError, TypeError, ValueError) as exc:
            self._json(400, {"error": {"code": "invalid_request", "message": str(exc)}})

    def _authorized(self) -> bool:
        token = self.server.token
        if token is None:
            return True
        value = self.headers.get("Authorization", "")
        if value.startswith("Bearer ") and hmac.compare_digest(value[7:], token):
            return True
        self._json(401, {"error": {"code": "unauthorized", "message": "invalid access token"}})
        return False

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > 16 * 1024 * 1024:
            raise ValueError("request body is too large")
        value = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("JSON body must be an object")
        return value

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:
        return
