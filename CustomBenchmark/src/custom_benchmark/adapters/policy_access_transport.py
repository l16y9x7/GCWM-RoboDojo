"""XPolicyLab model-client adapter over the 211 policy action-queue API."""
from __future__ import annotations

import base64
from datetime import UTC, datetime
from http.client import IncompleteRead
import json
import math
import os
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

try:
    import requests
except ImportError:
    requests = None


CONTROL_KEY = "__robodojo_control__"
_CONNECTION_ERRORS = (TimeoutError, ConnectionError, IncompleteRead)
if requests is not None:
    _CONNECTION_ERRORS += (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError)
_REQUEST_ERRORS = _CONNECTION_ERRORS + (urllib.error.URLError,)


def _policy_observation(observation: Any, *, compact: bool = False) -> Any:
    """Compress camera RGB images without changing their geometry or availability."""
    if not isinstance(observation, dict):
        return observation
    vision = observation.get("vision")
    if not isinstance(vision, dict):
        return observation

    encoded_vision = {}
    for name, camera in vision.items():
        if isinstance(camera, dict):
            encoded_camera = dict(camera)
            if camera.get("color") is not None:
                jpeg = _policy_image(camera["color"], name, "color")
                encoded_camera["color"] = (
                    {"xpl_image_base64": base64.b64encode(jpeg).decode("ascii")}
                    if compact else list(jpeg)
                )
            encoded_vision[name] = encoded_camera
        else:
            encoded_vision[name] = camera
    return {**observation, "vision": encoded_vision}


def _policy_image(value: Any, camera: str, field: str) -> bytes:
    """Use XPolicyLab's RGB codec for raw frames and existing encoded buffers."""
    import numpy as np
    from XPolicyLab.utils.process_data import decode_image_bit, encode_image_bit

    try:
        detach = getattr(value, "detach", None)
        if callable(detach):
            value = detach().cpu().numpy()
        if isinstance(value, (list, tuple)):
            value = np.asarray(value)
            if np.issubdtype(value.dtype, np.integer):
                if value.size and (value.min() < 0 or value.max() > 255):
                    raise ValueError("image values must be in [0, 255]")
                value = value.astype(np.uint8)
        if isinstance(value, np.ndarray) and value.ndim == 2 and 1 in value.shape:
            value = value.reshape(-1)
        if isinstance(value, (bytes, bytearray, memoryview, str)) and not value:
            raise ValueError("camera image must not be empty")
        if isinstance(value, np.ndarray) and not value.size:
            raise ValueError("camera image must not be empty")
        # The official decoder handles both legacy and marked RGB JPEGs, and
        # leaves decoded arrays alone. Re-encoding also normalizes legacy buffers.
        image = decode_image_bit(value)
        if not isinstance(image, np.ndarray) or image.ndim != 3:
            raise ValueError("camera image must contain one (H, W, 3) RGB frame")
        return bytes(encode_image_bit(image, quality=85))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Cannot encode vision[{camera!r}][{field!r}]: {exc}") from exc


def _timing_event(event: str, **fields: Any) -> None:
    payload = {"event": event, "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"), **fields}
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), file=sys.stderr, flush=True)


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("observation contains a non-finite number")
        return value
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach().cpu()
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _json_value(item())
        except (ValueError, RuntimeError):
            pass
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_value(tolist())
    raise TypeError(f"unsupported observation value: {type(value).__name__}")


class PolicyAccessModelClient:
    """Preserve XPolicyLab's ``call(func_name=..., obs=...)`` interface."""

    _http = None
    _compact = False
    _observation_replay = False

    def __init__(self, base_url: str, session_id: str, token: str = "", timeout_s: float = 300.0):
        if not base_url or not session_id:
            raise ValueError("policy access URL and session ID are required")
        self.base_url = base_url.rstrip("/")
        self.session_id = urllib.parse.quote(session_id, safe="")
        self.token = token
        self.timeout_s = timeout_s
        self.identity: dict[str, Any] | None = None
        self.on_observation_submitted = None
        self.sequence = 0
        self.closed = False
        session = self._request("GET", f"/v1/policy-sessions/{self.session_id}")
        self.identity = session.get("identity")
        wait = (session.get("control_protocol") or {}).get("wait")
        self.wait_marker = (
            {wait["key"]: wait["value"]}
            if isinstance(wait, dict)
            and isinstance(wait.get("key"), str)
            and isinstance(wait.get("value"), str)
            else None
        )
        if not isinstance(self.identity, dict):
            raise RuntimeError("policy access API returned a session without identity")
        if self.identity.get("policy_session_id") != session_id:
            raise RuntimeError("policy access API returned an identity for a different session")
        self._compact = "xpl_image_base64" in (session.get("observation_encodings") or [])
        self._observation_replay = session.get("observation_replay") is True
        # Reuse connections across observations and long polls. Minimal deployments
        # without requests can still use the compact format over the stdlib client.
        if requests is not None:
            self._http = requests.Session()
        _timing_event("policy_transport", policy_session_id=session_id,
                      encoding="base64" if self._compact else "byte_list",
                      connection_pool=self._http is not None)

    def call(self, func_name: str, *args: Any, **kwargs: Any) -> Any:
        if self.closed:
            raise RuntimeError("policy access model client is closed")
        if func_name == "reset":
            return {"status": "ready"}
        if func_name == "update_obs":
            observation = kwargs.get("obs", args[0] if args else None)
            if observation is None:
                raise ValueError("update_obs requires obs")
            encode_started = time.perf_counter()
            observation = _policy_observation(observation, compact=self._compact)
            conversion_started = time.perf_counter()
            self.sequence += 1
            body = {
                "schema_version": "v1",
                "identity": self.identity,
                "sequence": self.sequence,
                "observed_at": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                "observation": _json_value(observation),
            }
            conversion_ms = round((time.perf_counter() - conversion_started) * 1000, 3)
            _timing_event(
                "policy_observation_conversion_timing",
                policy_session_id=(self.identity or {}).get("policy_session_id"),
                simulation_run_id=(self.identity or {}).get("simulation_run_id"),
                execution_id=(self.identity or {}).get("execution_id"),
                workstation_id=(self.identity or {}).get("workstation_id"),
                observation_sequence=self.sequence,
                image_encode_ms=round((conversion_started - encode_started) * 1000, 3),
                conversion_ms=conversion_ms,
            )
            response = self._post_observation(body)
            callback = getattr(self, "on_observation_submitted", None)
            if callback:
                callback()
            return response
        if func_name == "get_action":
            timeout = min(self.timeout_s, 300.0)
            path = f"/v1/policy-sessions/{self.session_id}/actions?timeout_s={timeout:g}"
            message = self._request("GET", path, request_timeout_s=timeout + 10, allow_empty=True)
            if message is None:
                return [self.wait_marker or {CONTROL_KEY: "wait"}]
            if message.get("kind") == "policy_done":
                if message.get("policy_session_id") != self.identity["policy_session_id"]:
                    raise RuntimeError("policy access API completed a different session")
                # Keep the established single-environment deploy.py contract:
                # an empty action list stops its local loop. WaveModelClient
                # converts this to an explicit per-slot policy_done marker.
                return []
            action_identity = message.get("identity")
            if not isinstance(action_identity, dict):
                raise RuntimeError("policy access API returned an action without identity")
            for field in ("policy_session_id", "execution_id", "simulation_run_id", "workstation_id"):
                if action_identity.get(field) != self.identity.get(field):
                    raise RuntimeError(f"policy access API returned an action for a different {field}")
            action_type = message.get("action_type")
            action = message.get("action")
            if action_type == "joint":
                return [action]
            if action_type == "joint_chunk" and isinstance(action, dict):
                actions = action.get("actions")
                if isinstance(actions, list):
                    return actions
            raise RuntimeError(f"unsupported policy action type: {action_type!r}")
        if func_name in {"trial_end", "on_trial_end"}:
            result = kwargs.get("result")
            if result is None:
                result = kwargs.get("obs")
            if result is None and args:
                result = args[0]
            response = self._request(
                "POST", f"/v1/policy-sessions/{self.session_id}/end", {"result": result or {}},
            )
            return response.get("state")
        raise NotImplementedError(f"unsupported XPolicyLab model call: {func_name}")

    def close(self) -> None:
        self.closed = True
        if self._http is not None:
            self._http.close()
            self._http = None

    def _post_observation(self, body: dict[str, Any]) -> dict[str, Any] | None:
        path = f"/v1/policy-sessions/{self.session_id}/observations"
        if not self._observation_replay:
            return self._request("POST", path, body)
        # Leave time to recover a lost upload or acknowledgement within the
        # original timeout. A retry must send the identical sequence and bytes.
        deadline = time.monotonic() + self.timeout_s
        try:
            return self._request("POST", path, body, request_timeout_s=min(30.0, self.timeout_s / 2))
        except _REQUEST_ERRORS as exc:
            if isinstance(exc, urllib.error.URLError) and not isinstance(exc.reason, _CONNECTION_ERRORS):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            _timing_event("policy_observation_retry", simulation_run_id=(self.identity or {}).get("simulation_run_id"),
                          observation_sequence=body["sequence"], reason=type(exc).__name__)
            if self._http is not None:
                self._http.close()
                self._http = requests.Session()
            return self._request("POST", path, body, request_timeout_s=remaining)

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        request_timeout_s: float | None = None,
        allow_empty: bool = False,
    ) -> dict[str, Any] | None:
        serialize_started = time.perf_counter()
        raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8") if body is not None else None
        serialize_ms = round((time.perf_counter() - serialize_started) * 1000, 3)
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        url = self.base_url + path
        timeout = request_timeout_s or self.timeout_s
        started = time.perf_counter()
        status = 0
        response_bytes = 0
        outcome = "ok"
        try:
            if self._http is None:
                request = urllib.request.Request(url, data=raw, headers=headers, method=method)
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    status = response.status
                    response_body = response.read()
            else:
                # Retrying is scoped to negotiated observation replay. An action
                # poll consumes an action and must never be retried here.
                with self._http.request(method, url, data=raw, headers=headers,
                                        timeout=timeout, allow_redirects=False) as response:
                    status = response.status_code
                    response_body = response.content
                    if not 200 <= status < 300:
                        detail = response_body.decode("utf-8", errors="replace").strip()
                        raise RuntimeError(
                            f"policy access {method} {path} returned HTTP {status}: {detail or response.reason}"
                        )
            response_bytes = len(response_body)
            if status == 204 and allow_empty:
                return None
            payload = json.loads(response_body.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            status = exc.code
            outcome = "http_error"
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"policy access {method} {path} returned HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except Exception as exc:
            outcome = "http_error" if status >= 300 else type(exc).__name__
            raise
        finally:
            session_identity = self.identity if isinstance(self.identity, dict) else {}
            parts = path.split("?", 1)[0].strip("/").split("/")
            if "policy-sessions" in parts:
                session_part = parts.index("policy-sessions")
                operation = parts[session_part + 2] if len(parts) > session_part + 2 else "session"
            else:
                operation = parts[-1] if parts else "unknown"
            _timing_event(
                "policy_http_request_timing",
                operation=operation,
                policy_session_id=session_identity.get("policy_session_id"),
                simulation_run_id=session_identity.get("simulation_run_id"),
                execution_id=session_identity.get("execution_id"),
                workstation_id=session_identity.get("workstation_id"),
                observation_sequence=(body or {}).get("sequence") if isinstance(body, dict) else None,
                method=method, request_bytes=len(raw) if raw is not None else 0,
                response_bytes=response_bytes, serialize_ms=serialize_ms,
                http_roundtrip_ms=round((time.perf_counter() - started) * 1000, 3),
                timeout_s=request_timeout_s or self.timeout_s,
                http_status=status, outcome=outcome,
            )
        if not isinstance(payload, dict):
            raise RuntimeError("policy access API returned a non-object response")
        return payload
