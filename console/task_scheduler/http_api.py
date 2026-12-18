"""HTTP JSON API for the 211 scheduler control plane."""
from __future__ import annotations

import hmac
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from result_store import ResultStore, ResultStoreError
from result_store.official_summary import official_summary_zip
from .service import SchedulerError, SchedulerService


class SchedulerHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, service: SchedulerService, token: str | None = None,
                 result_store: ResultStore | None = None):
        super().__init__(address, _Handler)
        self.service = service
        self.token = token
        self.result_store = result_store


class _Handler(BaseHTTPRequestHandler):
    server: SchedulerHTTPServer
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        if not self._authorized():
            return
        parsed = urlsplit(self.path)
        parts = [part for part in parsed.path.split("/") if part]
        try:
            if parts == ["health"]:
                self._json(200, {"status": "ok"})
            elif parts == ["v1", "nodes"]:
                self._json(200, {"nodes": self.server.service.list_nodes()})
            elif parts == ["v1", "workstation-pool"]:
                self._json(200, self.server.service.workstation_pool())
            elif len(parts) == 4 and parts[:2] == ["v1", "nodes"] and parts[3] == "workstation-config":
                self._json(200, self.server.service.workstation_pool_config(parts[2]))
            elif parts == ["v1", "policies"]:
                self._json(200, {"policies": self.server.service.list_policies()})
            elif parts == ["v1", "batches"]:
                query = parse_qs(parsed.query)
                limit = int(query.get("limit", ["100"])[0])
                summary = query.get("summary") == ["1"]
                batches = self.server.service.list_batches(limit=limit, summary=summary)
                if not summary:
                    batches = [self._batch_with_policy_errors(batch) for batch in batches]
                self._json(200, {"batches": batches})
            elif parts == ["v1", "results"]:
                limit = int(parse_qs(parsed.query).get("limit", ["500"])[0])
                self._json(200, self._result_store().list_all(limit=limit))
            elif parts == ["v1", "agent-result-directories"]:
                self._json(200, {"directories": self._result_store().list_agent_result_directories()})
            elif len(parts) == 5 and parts[:2] == ["v1", "results"] and parts[4] == "replay":
                self._json(200, self._result_store().replay(parts[2], parts[3]))
            elif (len(parts) == 6 and parts[:2] == ["v1", "results"] and
                  parts[4] == "frames" and parts[5].isdigit()):
                self._json(200, self._result_store().simulation_frames(parts[2], parts[3], int(parts[5])))
            elif (len(parts) == 6 and parts[:2] == ["v1", "results"] and
                  parts[4] == "artifacts"):
                self._send_artifact(parts[2], parts[3], unquote(parts[5]))
            elif len(parts) == 4 and parts[:2] == ["v1", "nodes"] and parts[3] == "commands":
                timeout = float(parse_qs(parsed.query).get("timeout_s", ["20"])[0])
                if timeout < 0 or timeout > 30:
                    raise SchedulerError("invalid_request", "timeout_s must be between 0 and 30")
                self._json(200, {"commands": self.server.service.poll_commands(parts[2], timeout)})
            elif len(parts) == 3 and parts[:2] == ["v1", "nodes"]:
                self._json(200, self.server.service.get_node(parts[2]))
            elif len(parts) == 3 and parts[:2] == ["v1", "batches"]:
                self._json(200, self._batch_with_policy_errors(self.server.service.get_batch(parts[2])))
            elif len(parts) == 4 and parts[:2] == ["v1", "batches"] and parts[3] == "results":
                self._json(200, self._result_store().list_batch(parts[2]))
            elif len(parts) == 4 and parts[:2] == ["v1", "batches"] and parts[3] == "official-summary.zip":
                batch = self.server.service.get_batch(parts[2])
                data = official_summary_zip(batch, self._result_store())
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{parts[2]}-official-summary.zip"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif len(parts) == 4 and parts[:2] == ["v1", "batches"] and parts[3] == "metrics":
                batch = self._batch_with_policy_errors(self.server.service.get_batch(parts[2]))
                self._json(200, self._result_store().batch_metrics(parts[2], batch))
            elif len(parts) == 4 and parts[:2] == ["v1", "batches"] and parts[3] == "status":
                self._json(200, self.server.service.batch_status(parts[2]))
            elif len(parts) == 4 and parts[:2] == ["v1", "results"]:
                self._json(200, self._result_store().get(parts[2], parts[3]))
            else:
                self._json(404, {"error": {"code": "not_found", "message": "unknown endpoint"}})
        except ResultStoreError as exc:
            self._json(exc.status, {"error": {"code": exc.code, "message": str(exc)}})
        except (SchedulerError, ValueError) as exc:
            self._error(exc)

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            return
        try:
            body = self._read_json()
            parsed = urlsplit(self.path)
            parts = [part for part in parsed.path.split("/") if part]
            if parts == ["v1", "results"]:
                limit = self.server.service.execution_step_limit(body.get("identity"))
                self._json(201, self._result_store().create(body, runtime_limit=limit))
            elif parts == ["v1", "workstation-pool", "profiles"]:
                self._json(200, self.server.service.save_workstation_profile(body.get("name")))
            elif parts == ["v1", "workstation-pool"]:
                if "resource_pool_id" in body and ("size" not in body or not isinstance(body["resource_pool_id"], str)):
                    raise SchedulerError("invalid_workstation_pool", "provide size and an optional GPU resource pool ID")
                self._json(200, self.server.service.workstation_pool(body.get("size"), body.get("resource_pool_id")))
            elif len(parts) == 5 and parts[:2] == ["v1", "videos"] and parts[4] == "finalize":
                self._json(200, self._result_store().finalize_video(parts[2], parts[3], body))
            elif len(parts) == 5 and parts[:2] == ["v1", "results"] and parts[4] == "finalize":
                self._json(200, self._result_store().finalize(parts[2], parts[3], body))
            elif parts == ["v1", "policies"]:
                result = self.server.service.register_policy(
                    body.get("policy_id", ""), ready=body.get("ready", True),
                    max_instances_per_gpu=body.get("max_instances_per_gpu", 30),
                )
                self._json(201, result)
            elif parts == ["v1", "nodes"]:
                self._json(200, self.server.service.register_node(body))
            elif len(parts) == 4 and parts[:2] == ["v1", "nodes"] and parts[3] == "heartbeat":
                self._json(200, self.server.service.heartbeat(parts[2], body))
            elif len(parts) == 4 and parts[:2] == ["v1", "nodes"] and parts[3] == "events":
                self._json(202, self.server.service.node_event(parts[2], body))
            elif parts == ["v1", "batches"]:
                self._json(201, self.server.service.create_batch(body))
            elif parts == ["v1", "records", "clear"]:
                if body.get("confirm") is not True:
                    raise SchedulerError("confirmation_required", "confirm must be true to clear local records", 400)
                cleared = self.server.service.clear_batch_records()
                result_count = self._result_store().clear_records() if self.server.result_store else 0
                self._json(200, {"cleared": {**cleared, "result_directories": result_count}})
            elif len(parts) == 6 and parts[:2] == ["v1", "batches"] and parts[3] == "items" and parts[5] == "retry":
                self._json(200, self.server.service.retry_item(parts[2], parts[4]))
            elif len(parts) == 4 and parts[:2] == ["v1", "batches"] and parts[3] == "start":
                self._json(200, self.server.service.start_batch(parts[2], body.get("policy_id")))
            elif len(parts) == 4 and parts[:2] == ["v1", "batches"] and parts[3] == "stop":
                self._json(200, self.server.service.stop_batch(parts[2]))
            elif len(parts) == 4 and parts[:2] == ["v1", "batches"] and parts[3] == "resume":
                self._json(200, self.server.service.resume_batch(parts[2]))
            elif len(parts) == 4 and parts[:2] == ["v1", "batches"] and parts[3] == "restart":
                overwrite_existing = body.get("overwrite_existing", False)
                if not isinstance(overwrite_existing, bool):
                    raise SchedulerError("invalid_request", "overwrite_existing must be a boolean", 400)
                store = self._result_store() if overwrite_existing else None
                delete_artifacts = (
                    (lambda: store.delete_batch(parts[2])) if store is not None else None
                )
                self._json(200, self.server.service.restart_batch(
                    parts[2], overwrite_existing=overwrite_existing,
                    delete_artifacts=delete_artifacts,
                ))
            elif len(parts) == 4 and parts[:2] == ["v1", "batches"] and parts[3] == "cancel":
                self._json(200, self.server.service.cancel_batch(parts[2]))
            elif len(parts) == 4 and parts[:2] == ["v1", "batches"] and parts[3] == "assignments":
                self._json(202, self.server.service.request_assignment(parts[2], body))
            else:
                self._json(404, {"error": {"code": "not_found", "message": "unknown endpoint"}})
        except ResultStoreError as exc:
            self._json(exc.status, {"error": {"code": exc.code, "message": str(exc)}})
        except (SchedulerError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self._error(exc)

    def do_PUT(self) -> None:  # noqa: N802
        if not self._authorized():
            return
        parts = [part for part in urlsplit(self.path).path.split("/") if part]
        video_route = len(parts) == 6 and parts[:2] == ["v1", "videos"]
        artifact_route = len(parts) == 6 and parts[:2] == ["v1", "results"] and parts[4] == "artifacts"
        if not video_route and not artifact_route:
            return self._json(404, {"error": {"code": "not_found", "message": "unknown endpoint"}})
        try:
            length = int(self.headers.get("Content-Length", "-1"))
            if length < 0:
                raise ResultStoreError("invalid_request", "Content-Length is required")
            if video_route:
                if parts[5] != self.headers.get("X-Video-Filename", parts[5]):
                    raise ResultStoreError("invalid_video_filename", "video filename in path and header differ")
                filename = parts[5]
                artifact = self._result_store().put_artifact(
                    parts[2], parts[3], filename, self.rfile, length,
                    kind="video", content_type=self.headers.get("Content-Type", "video/mp4"),
                    source_name=self.headers.get("X-Artifact-Source-Name") or filename,
                    camera=self.headers.get("X-Video-Camera") or parts[4],
                )
                self._json(200, artifact)
                return
            artifact = self._result_store().put_artifact(
                parts[2], parts[3], parts[5], self.rfile, length,
                kind=self.headers.get("X-Artifact-Kind", "other"),
                content_type=self.headers.get("Content-Type", "application/octet-stream"),
                source_name=self.headers.get("X-Artifact-Source-Name"),
                camera=self.headers.get("X-Video-Camera"),
            )
            self._json(200, artifact)
        except ResultStoreError as exc:
            self.close_connection = True
            self._json(exc.status, {"error": {"code": exc.code, "message": str(exc)}})
        except (ValueError, OSError) as exc:
            self.close_connection = True
            self._error(exc)

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._authorized():
            return
        parts = [part for part in urlsplit(self.path).path.split("/") if part]
        try:
            if len(parts) == 3 and parts[:2] == ["v1", "batches"]:
                batch_id = parts[2]
                store = self._result_store()
                result = self.server.service.delete_batch(
                    batch_id, delete_artifacts=lambda: store.delete_batch(batch_id),
                )
                self._json(200, result)
            elif len(parts) == 4 and parts[:2] == ["v1", "results"]:
                batch_id, result_id = parts[2], parts[3]
                store = self._result_store()
                record = store.get(batch_id, result_id)
                item_id = (record.get("identity") or {}).get("item_id")
                removed = self.server.service.delete_result_artifacts(
                    batch_id, item_id,
                    lambda: store.delete_record(batch_id, result_id),
                )
                self._json(200, {"batch_id": batch_id, "result_id": result_id,
                                 "status": "deleted", "artifacts": removed})
            else:
                self._json(404, {"error": {"code": "not_found", "message": "unknown endpoint"}})
        except ResultStoreError as exc:
            self._json(exc.status, {"error": {"code": exc.code, "message": str(exc)}})
        except (SchedulerError, ValueError) as exc:
            self._error(exc)

    def _batch_with_policy_errors(self, batch):
        store = self.server.result_store
        return store.batch_with_policy_errors(batch) if store else batch

    def _result_store(self) -> ResultStore:
        if self.server.result_store is None:
            raise SchedulerError("result_store_unavailable", "result storage is not configured", 503)
        return self.server.result_store

    def _send_artifact(self, batch_id: str, result_id: str, filename: str) -> None:
        path, artifact = self._result_store().artifact_path(batch_id, result_id, filename)
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        header = self.headers.get("Range", "")
        if header:
            if not header.startswith("bytes=") or "," in header:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            try:
                first, last = header[6:].split("-", 1)
                if not first:
                    suffix = int(last)
                    if suffix <= 0:
                        raise ValueError
                    start = max(0, size - suffix)
                else:
                    start = int(first)
                    end = min(int(last), size - 1) if last else size - 1
                if start < 0 or start >= size or end < start:
                    raise ValueError
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = 206
        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", artifact.get("content_type") or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Disposition", f'inline; filename="{path.name}"')
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as source:
            source.seek(start)
            remaining = length
            while remaining:
                chunk = source.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _authorized(self) -> bool:
        expected = self.server.token
        if expected is None:
            return True
        value = self.headers.get("Authorization", "")
        if not value.startswith("Bearer ") or not hmac.compare_digest(value[7:], expected):
            self._json(401, {"error": {"code": "unauthorized", "message": "invalid access token"}})
            return False
        return True

    def _read_json(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise SchedulerError("invalid_request", "invalid Content-Length") from exc
        if length < 0 or length > 1024 * 1024:
            raise SchedulerError("request_too_large", "request body exceeds 1 MiB", 413)
        try:
            value = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SchedulerError("invalid_json", str(exc)) from exc
        if not isinstance(value, dict):
            raise SchedulerError("invalid_json", "request body must be an object")
        return value

    def _error(self, exc: Exception) -> None:
        if isinstance(exc, SchedulerError):
            self._json(exc.status, {"error": {"code": exc.code, "message": str(exc)}})
        else:
            self._json(400, {"error": {"code": "invalid_request", "message": str(exc)}})

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def create_http_server(host: str, port: int, service: SchedulerService, *, token: str | None = None,
                       result_store: ResultStore | None = None):
    return SchedulerHTTPServer((host, port), service, token, result_store)
