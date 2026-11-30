"""HTTP JSON clients for the 211 scheduler and local RoboDojo runtime."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class HttpApiError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


class JsonHttpClient:
    def __init__(self, base_url: str, *, token: str | None = None, timeout_s: float = 8):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout_s = timeout_s

    def request(
        self, method: str, path: str, body: dict[str, Any] | None = None, *, timeout_s: float | None = None,
    ) -> dict[str, Any]:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout_s or self.timeout_s) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise HttpApiError(f"HTTP {exc.code}: {detail}", status=exc.code) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise HttpApiError(str(exc)) from exc
        if not raw:
            return {}
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HttpApiError("API returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise HttpApiError("API response must be a JSON object")
        return payload


class SchedulerClient(JsonHttpClient):
    def register(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        return self.request("POST", "/v1/nodes", payload, timeout_s=timeout_s)

    def heartbeat(
        self, node_id: str, payload: dict[str, Any], *, timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return self.request(
            "POST", f"/v1/nodes/{urllib.parse.quote(node_id, safe='')}/heartbeat", payload,
            timeout_s=timeout_s,
        )

    def poll_commands(self, node_id: str, timeout_s: float) -> list[dict[str, Any]]:
        query = urllib.parse.urlencode({"timeout_s": max(0, min(30, timeout_s))})
        response = self.request("GET", f"/v1/nodes/{urllib.parse.quote(node_id, safe='')}/commands?{query}")
        commands = response.get("commands")
        if not isinstance(commands, list):
            raise HttpApiError("scheduler commands response must contain an array")
        return commands

    def workstation_config(self, node_id: str) -> dict[str, Any]:
        return self.request(
            "GET", f"/v1/nodes/{urllib.parse.quote(node_id, safe='')}/workstation-config",
        )

    def event(self, node_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", f"/v1/nodes/{urllib.parse.quote(node_id, safe='')}/events", payload)


class RuntimeClient(JsonHttpClient):
    """Adapter to the RoboDojo execution layer's localhost control API."""

    def status(self) -> dict[str, Any]:
        return self.request("GET", "/v1/runtime/status")

    def command(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/v1/runtime/commands", payload)

    def poll_events(self) -> list[dict[str, Any]]:
        response = self.request("GET", "/v1/runtime/events?timeout_s=0")
        events = response.get("events", [])
        if not isinstance(events, list):
            raise HttpApiError("runtime events response must contain an array")
        return events

    def acknowledge_events(self, event_ids: list[str]) -> None:
        if event_ids:
            self.request("POST", "/v1/runtime/events/ack", {"event_ids": event_ids})
