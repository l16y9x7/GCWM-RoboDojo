"""Thin adapter around the official XPolicyLab WebSocket client."""

from __future__ import annotations

import base64
from dataclasses import dataclass, replace
from collections.abc import Mapping
from typing import Any, Callable

from core.models import ExecutionIdentity


@dataclass(frozen=True)
class XPolicyLabClientConfig:
    url: str
    request_timeout_s: float = 300.0
    connect_timeout_s: float = 30.0
    max_connect_attempts: int = 180
    connect_retry_delay_s: float = 5.0
    max_connect_seconds: float = 900.0


ClientFactory = Callable[..., Any]


def _byte_buffer(value: Any) -> bytes | None:
    """Convert a JSON representation of one encoded image to bytes."""
    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) and 0 <= item <= 255
        for item in value
    ):
        return None
    return bytes(value)


def _normalize_observation_images(observation: dict[str, Any]) -> dict[str, Any]:
    """Restore raw RGB arrays that the sim_node JSON hop turned into lists.

    XPolicyLab's image decoder accepts decoded numeric ndarrays, but interprets
    nested JSON lists as encoded image sequences. Convert HxWx3 numeric camera
    colors to uint8 arrays. Restore tagged base64 and legacy encoded-byte lists
    to bytes, preserving the original XPolicyLab camera payload.
    """
    vision = observation.get("vision")
    if not isinstance(vision, Mapping):
        return observation
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - policy runtime requires numpy
        raise RuntimeError("NumPy is required to restore JSON RGB image observations") from exc

    for camera in vision.values():
        if not isinstance(camera, dict) or "color" not in camera:
            continue
        color = camera["color"]
        if isinstance(color, dict) and "xpl_image_base64" in color:
            encoded = color["xpl_image_base64"]
            if not isinstance(encoded, str) or not encoded:
                raise ValueError("xpl_image_base64 must be a nonempty base64 string")
            # Preserve the XPL RGB marker and JPEG bytes for the official decoder.
            camera["color"] = base64.b64decode(encoded, validate=True)
            continue
        if not isinstance(color, list):
            continue
        encoded = _byte_buffer(color)
        if encoded is not None:
            camera["color"] = encoded
            continue
        # A JSON hop turns ``list[bytes]`` into ``list[list[int]]``. Restore
        # each frame so the official decoder receives its supported sequence
        # representation instead of recursively treating every integer as a
        # separate image.
        if color and all(_byte_buffer(frame) is not None for frame in color):
            camera["color"] = [_byte_buffer(frame) for frame in color]
            continue
        try:
            array = np.asarray(color)
        except ValueError:
            continue
        if array.ndim == 3 and array.shape[-1] == 3 and array.dtype.kind in "ui":
            if array.size and (int(array.min()) < 0 or int(array.max()) > 255):
                continue
            # Keep the existing nested observation shape and only replace the
            # JSON representation at the XPolicyLab transport boundary.
            camera["color"] = np.ascontiguousarray(array, dtype=np.uint8)
    return observation


class XPolicyLabClient:
    """Expose only the RoboDojo model calls used by the access layer.

    The official ``WsModelClient`` owns framing, image decoding, keepalive and
    reconnect behavior. This adapter only binds its evaluation/trial identity
    to the platform execution identity and keeps the platform independent from
    the XPolicyLab import path during package validation.
    """

    def __init__(
        self,
        identity: ExecutionIdentity,
        config: XPolicyLabClientConfig,
        *,
        client: Any | None = None,
        client_factory: ClientFactory | None = None,
    ) -> None:
        identity.require("simulation_run_id", "policy_session_id")
        if not config.url:
            raise ValueError("XPolicyLab websocket url is required")
        self.identity = identity
        self.config = config
        if client is not None and client_factory is not None:
            raise ValueError("provide client or client_factory, not both")
        if client is not None:
            self._client = client
        else:
            factory = client_factory or self._default_factory
            self._client = factory(
                url=config.url,
                evaluation_id=identity.simulation_run_id,
                trial_id=identity.policy_session_id,
                request_timeout_s=config.request_timeout_s,
                connect_timeout_s=config.connect_timeout_s,
                max_connect_attempts=config.max_connect_attempts,
                connect_retry_delay_s=config.connect_retry_delay_s,
                max_connect_seconds=config.max_connect_seconds,
            )
        self._closed = False

    @staticmethod
    def _default_factory(**kwargs: Any) -> Any:
        try:
            from client_server.ws.model_client import WsModelClient
            from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
        except ImportError as exc:
            raise RuntimeError(
                "XPolicyLab is not importable; install/activate the policy environment"
            ) from exc
        # The instance manager has already waited for the listener. A refused
        # socket here usually means the process died between readiness and HELLO.
        # Limit this initial handshake without shortening slow inference calls
        # or changing how the official client reconnects an established session.
        trial_id = kwargs.pop("trial_id")
        normal = PolicyEvalClientConfig(**kwargs)
        startup = replace(
            normal,
            connect_timeout_s=min(normal.connect_timeout_s, 1.0),
            handshake_timeout_s=min(normal.handshake_timeout_s, 1.0),
            close_timeout_s=min(normal.close_timeout_s, 0.5),
            max_connect_attempts=min(normal.max_connect_attempts, 3),
            connect_retry_delay_s=min(normal.connect_retry_delay_s, 0.2),
            max_connect_seconds=min(normal.max_connect_seconds or 3.0, 3.0),
        )
        protocol = PolicyEvalClient(startup)
        client = WsModelClient(
            url=normal.url, evaluation_id=normal.evaluation_id, trial_id=trial_id, client=protocol,
        )
        protocol.config = normal
        return client

    def reset(self) -> Any:
        self._ensure_open()
        return self._client.call("reset")

    def update_obs(self, observation: dict[str, Any]) -> Any:
        self._ensure_open()
        return self._client.call("update_obs", _normalize_observation_images(observation))

    def get_action(self) -> Any:
        self._ensure_open()
        return self._client.call("get_action")

    def on_trial_end(self, result: dict[str, Any] | None = None) -> Any:
        self._ensure_open()
        return self._client.call("trial_end", result)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._client.close()

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("XPolicyLab client is closed")
