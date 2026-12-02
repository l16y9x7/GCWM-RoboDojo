"""XPolicyLab model-client adapter over the 211 policy action-queue API."""
from __future__ import annotations

from datetime import UTC, datetime
import json
import math
import os
import sys
import time
from typing import Any
import urllib.parse
import urllib.request


def _policy_observation(observation: Any) -> Any:
    """Keep only a smaller head-camera image on the policy transport path."""
    if not isinstance(observation, dict):
        return observation
    vision = observation.get("vision")
    if not isinstance(vision, dict):
        return observation

    head_camera = vision.get("cam_head")
    if not isinstance(head_camera, dict):
        return {**observation, "vision": {}}

    head_camera = dict(head_camera)
    color = head_camera.get("color")
    if color is not None:
        try:
            import cv2
            import numpy as np

            detach = getattr(color, "detach", None)
            if callable(detach):
                color = detach().cpu().numpy()
            image = np.asarray(color)
            if image.ndim == 3 and image.shape[2] in (3, 4):
                height, width = image.shape[:2]
                if height > 1 and width > 1:
                    image = cv2.resize(
                        image,
                        (max(1, width // 2), max(1, height // 2)),
                        interpolation=cv2.INTER_AREA,
                    )
                if image.dtype == np.uint8:
                    encoded, buffer = cv2.imencode(
                        ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85],
                    )
                    if encoded:
                        head_camera["color"] = buffer.reshape(-1).tolist()
                    else:
                        head_camera["color"] = image
        except Exception:
            pass

    return {**observation, "vision": {"cam_head": head_camera}}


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
        if not isinstance(self.identity, dict):
            raise RuntimeError("policy access API returned a session without identity")
        if self.identity.get("policy_session_id") != session_id:
            raise RuntimeError("policy access API returned an identity for a different session")

    def call(self, func_name: str, *args: Any, **kwargs: Any) -> Any:
        if self.closed:
            raise RuntimeError("policy access model client is closed")
        if func_name == "reset":
            return {"status": "ready"}
        if func_name == "update_obs":
            observation = kwargs.get("obs", args[0] if args else None)
            if observation is None:
                raise ValueError("update_obs requires obs")
            observation = _policy_observation(observation)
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
                conversion_ms=conversion_ms,
            )
            response = self._request(
                "POST", f"/v1/policy-sessions/{self.session_id}/observations", body,
            )
            callback = getattr(self, "on_observation_submitted", None)
            if callback:
                callback()
            return response
        if func_name == "get_action":
            timeout = min(self.timeout_s, 300.0)
            path = f"/v1/policy-sessions/{self.session_id}/actions?timeout_s={timeout:g}"
            message = self._request("GET", path, request_timeout_s=timeout + 10, allow_empty=True)
            if message is None:
                return [{"roboskylar": "wait"}]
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
        request = urllib.request.Request(self.base_url + path, data=raw, headers=headers, method=method)
        started = time.perf_counter()
        status = 0
        response_bytes = 0
        outcome = "ok"
        try:
            with urllib.request.urlopen(request, timeout=request_timeout_s or self.timeout_s) as response:
                status = response.status
                if response.status == 204 and allow_empty:
                    return None
                response_body = response.read()
                response_bytes = len(response_body)
                payload = json.loads(response_body.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            status = exc.code
            outcome = "http_error"
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"policy access {method} {path} returned HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except Exception as exc:
            outcome = type(exc).__name__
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
