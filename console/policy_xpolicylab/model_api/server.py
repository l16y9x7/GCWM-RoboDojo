from __future__ import annotations

import base64
import io
import json
import os
import time
import uuid
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from PIL import Image


def _timing_event(**fields: Any) -> None:
    print(json.dumps({
        "event": "sam3_api_timing",
        "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        **fields,
    }, ensure_ascii=False, separators=(",", ":")), flush=True)


def _decode_image(value: str) -> np.ndarray:
    try:
        raw = base64.b64decode(value, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError("image_png must contain a valid base64-encoded PNG") from exc


def _encode_mask(mask: np.ndarray | None) -> str | None:
    if mask is None:
        return None
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255, mode="L").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def make_server(backend: Any, host: str = "127.0.0.1", port: int = 25552) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        server_version = "RoboDojoModelAPI/1.0"

        def log_message(self, _format: str, *_args: object) -> None:
            return

        def _json(self, status: int, payload: dict[str, Any]) -> int:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return len(body)

        def do_GET(self) -> None:
            if self.path != "/health":
                self._json(404, {"error": "not_found"})
                return
            self._json(200, {"ready": True, "model": "sam3"})

        def do_POST(self) -> None:
            if self.path != "/v1/sam3/segment":
                self._json(404, {"error": "not_found"})
                return
            request_id = self.headers.get("X-Request-ID") or uuid.uuid4().hex
            started = time.perf_counter()
            decode_ms = backend_ms = encode_ms = 0.0
            request_bytes = response_bytes = 0
            status = 500
            outcome = "error"
            request: dict[str, Any] = {}
            image: np.ndarray | None = None
            identity = {
                "simulation_run_id": self.headers.get("X-Robodojo-Simulation-Run-Id"),
                "execution_id": self.headers.get("X-Robodojo-Execution-Id"),
                "policy_session_id": self.headers.get("X-Robodojo-Policy-Session-Id"),
                "workstation_id": self.headers.get("X-Robodojo-Workstation-Id"),
            }
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 16 * 1024 * 1024:
                    raise ValueError("request body must be between 1 byte and 16 MiB")
                request_bytes = length
                decode_started = time.perf_counter()
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("request body must be a JSON object")
                image = _decode_image(request.get("image_png", ""))
                decode_ms = round((time.perf_counter() - decode_started) * 1000, 3)
                backend_started = time.perf_counter()
                result = backend.segment(
                    image,
                    text_prompt=request.get("text_prompt"),
                    point=request.get("point"),
                    min_score=request.get("min_score", 0.2),
                    request_id=request_id,
                )
                backend_ms = round((time.perf_counter() - backend_started) * 1000, 3)
                encode_started = time.perf_counter()
                response_bytes = self._json(200, {
                    "found": bool(result.found),
                    "score": result.score,
                    "box": result.box,
                    "mask_png": _encode_mask(result.mask),
                    "reason": result.reason,
                })
                encode_ms = round((time.perf_counter() - encode_started) * 1000, 3)
                status = 200
                outcome = "ok"
            except ValueError as exc:
                status = 400
                response_bytes = self._json(status, {"error": "invalid_request", "message": str(exc)})
                outcome = "invalid_request"
            except Exception as exc:  # the caller must see inference failures, not a fake miss
                status = 500
                response_bytes = self._json(status, {"error": "inference_failed", "message": str(exc)})
                outcome = type(exc).__name__
            finally:
                _timing_event(
                    request_id=request_id, prompt_kind=("text" if isinstance(request, dict)
                                                       and isinstance(request.get("text_prompt"), str)
                                                       and request.get("text_prompt", "").strip()
                                                       else "point"),
                    **identity,
                    image_width=int(image.shape[1]) if image is not None else None,
                    image_height=int(image.shape[0]) if image is not None else None,
                    request_bytes=request_bytes, response_bytes=response_bytes,
                    decode_ms=decode_ms, backend_ms=backend_ms, response_encode_ms=encode_ms,
                    total_ms=round((time.perf_counter() - started) * 1000, 3),
                    status=status, outcome=outcome,
                )

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    return Server((host, port), Handler)


def main() -> None:
    from robodojo.hosts.sam3_local import LocalSam3

    checkpoint = os.environ.get("SAM3_CHECKPOINT_PATH", "")
    if not checkpoint:
        raise RuntimeError("SAM3_CHECKPOINT_PATH is required")
    backend = LocalSam3(checkpoint)
    host = os.environ.get("ROBODOJO_SAM3_API_HOST", "127.0.0.1")
    port = int(os.environ.get("ROBODOJO_SAM3_API_PORT", "25552"))
    server = make_server(backend, host, port)
    print(f"SAM3 loaded once from {checkpoint}; API listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
