"""Idempotent result manifests and streamed artifact files.

Records use the legacy batch layout: ``<root>/<batch_id>/results/<result_id>``.
The native RoboDojo verdict is copied to ``result.json`` and identity metadata
to ``robodojo.json`` so existing result readers can inspect the same records.
"""
from __future__ import annotations

from datetime import datetime, timezone
from bisect import bisect_right
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any, BinaryIO
from urllib.parse import quote

from core.task_catalog import ALL_TASK_GROUPS
from core.benchmark_registry import benchmark_identity, benchmark_key, get_benchmark

from .history import HistoryCatalog, contained, deletion_records, read_json, step_usage
from .policy_code import POLICY_CODE_FILE, read_policy_code


_SAFE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_FILENAME = re.compile(r"^[A-Za-z0-9_.-]{1,200}$")
_IDENTITY_FIELDS = ("batch_id", "item_id", "execution_id", "simulation_run_id")
_OPTIONAL_IDENTITY_FIELDS = (
    "node_id", "resource_pool_id", "workstation_id", "process_id", "gpu_id",
    "policy_id", "policy_instance_id", "policy_session_id", "config_version",
    "benchmark_id", "benchmark_version",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class ResultStoreError(ValueError):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.status = status


class ResultStore:
    def __init__(self, root: str | Path, max_artifact_bytes: int = 16 * 1024**3, *,
                 history_root: str | Path | None = None, video_root: str | Path | None = None,
                 agent_results_root: str | Path | None = None):
        self.root = Path(root).expanduser().resolve()
        self.max_artifact_bytes = max_artifact_bytes
        self._lock = threading.RLock()
        self.shared_archive = bool(history_root and self.root == Path(history_root).expanduser().resolve())
        self.history = (HistoryCatalog(history_root or self.root, video_root,
                                       agent_results_root=agent_results_root)
                        if history_root or video_root or agent_results_root else None)
        if self.history and self.root != self.history.root and (
                self.root in self.history.root.parents or self.history.root in self.root.parents):
            raise ValueError("results and history roots may be shared, but must not nest")

    @staticmethod
    def _component(value: Any, name: str) -> str:
        if not isinstance(value, str) or value in {".", ".."} or not _SAFE.fullmatch(value):
            raise ResultStoreError("invalid_identity", f"{name} must be a safe non-empty identifier")
        return value

    def record_dir(self, batch_id: str, result_id: str) -> Path:
        batch = self._component(batch_id, "batch_id")
        result = self._component(result_id, "result_id")
        return self.root / batch / "results" / result

    def _record_steps(self, record, runtime_limit=None):
        identity = record["identity"]
        agent = None
        if self.history:
            agent = self.history.live_directory(identity["batch_id"], identity["simulation_run_id"], identity=identity)
        record.update(step_usage(record.get("task_name"), saved=record, runtime_limit=runtime_limit,
                                 result=record.get("result"), directory=agent))
        return agent

    def create(self, body: dict[str, Any], *, runtime_limit=None) -> dict[str, Any]:
        identity = body.get("identity")
        if not isinstance(identity, dict):
            raise ResultStoreError("invalid_result", "identity object is required")
        for name in _IDENTITY_FIELDS:
            self._component(identity.get(name), name)
        identity_document = {key: identity[key] for key in _IDENTITY_FIELDS}
        for name in _OPTIONAL_IDENTITY_FIELDS:
            if identity.get(name) is not None:
                identity_document[name] = self._component(identity[name], name)
        try:
            namespace = benchmark_identity(identity)
            if any(field in body and body[field] != value for field, value in namespace.items()):
                raise ValueError("result benchmark fields disagree with identity")
        except ValueError as exc:
            raise ResultStoreError("identity_conflict", str(exc), 409) from exc
        identity_document.update(namespace)
        result_id = self._component(body.get("result_id") or identity["simulation_run_id"], "result_id")
        if result_id != identity["simulation_run_id"]:
            raise ResultStoreError("invalid_result", "result_id must equal simulation_run_id")
        task_name = self._component(body.get("task_name"), "task_name")
        policy_id = self._component(body.get("policy_id"), "policy_id")
        if identity_document.get("policy_id", policy_id) != policy_id:
            raise ResultStoreError("identity_conflict", "identity.policy_id does not match policy_id")
        seed = body.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ResultStoreError("invalid_result", "seed must be an integer")
        result = body.get("result")
        if result is not None and (not isinstance(result, dict) or not isinstance(result.get("success"), bool)):
            raise ResultStoreError("invalid_result", "result must contain a boolean success field")

        metadata = {
            "schema_version": "v1",
            "owner": "robodojo_go",
            "result_id": result_id,
            "identity": identity_document,
            **namespace,
            "task_name": task_name,
            "policy_id": policy_id,
            "seed": seed,
            "created_at": body.get("created_at") or utc_now(),
            "updated_at": utc_now(),
            "report_path": "",
            "simulation_status": "finished" if result is not None else "unknown",
            "result": result,
            "artifact_status": "pending",
            "artifacts": [],
        }
        if "layout_id" in body:
            layout_id = body["layout_id"]
            if type(layout_id) is not int or layout_id < 0:
                raise ResultStoreError("invalid_result", "layout_id must be a nonnegative integer")
            metadata["layout_id"] = layout_id
        directory = self.record_dir(identity["batch_id"], result_id)
        metadata["report_path"] = str(directory / "_result.json")
        metadata["source_report_path"] = str(body.get("report_path") or "")
        with self._lock:
            directory.mkdir(parents=True, exist_ok=True)
            manifest_path = directory / "manifest.json"
            current = self._read_json(manifest_path)
            if current:
                old_identity = current.get("identity") or {}
                if (current.get("policy_id", policy_id) != policy_id or
                        {**old_identity, **benchmark_identity(old_identity)} != metadata["identity"]):
                    raise ResultStoreError("identity_conflict", "result_id is already bound to another execution", 409)
                if "layout_id" in current or "layout_id" in metadata:
                    if current["seed"] != seed or (
                        "layout_id" in metadata and "layout_id" in current and current["layout_id"] != layout_id
                    ):
                        raise ResultStoreError("identity_conflict", "result_id is already bound to another seed or layout", 409)
                # The simulation result is immutable once present. A duplicate
                # create may enrich metadata but cannot change its verdict.
                old_result = current.get("result")
                if old_result is not None and result is not None and old_result != result:
                    raise ResultStoreError("result_conflict", "result_id already has a different verdict", 409)
                metadata["created_at"] = current.get("created_at") or metadata["created_at"]
                existing_artifacts = current.get("artifacts", [])
                preserved_status = {
                    key: current[key]
                    for key in ("artifact_status", "artifact_error", "video_status", "started_at", "finished_at", "duration_seconds")
                    if key in current
                }
                current.update({key: value for key, value in metadata.items() if value is not None})
                current["artifacts"] = existing_artifacts
                current.update(preserved_status)
                current["result"] = old_result if old_result is not None else result
                current["report_path"] = str(directory / "_result.json")
                current["source_report_path"] = str(body.get("report_path") or current.get("source_report_path", ""))
                current["simulation_status"] = "finished" if current["result"] is not None else "unknown"
                metadata = current
            # Provenance comes only from the policy host. Never trust a node's
            # request body or look up the policy's current checkout here.
            if "policy_code" not in metadata:
                code = read_policy_code(self.root, {**identity_document, "policy_id": policy_id})
                if code:
                    metadata["policy_code"] = code
            self._record_steps(metadata, runtime_limit)
            self._write_json(manifest_path, metadata)
            execution_document = {
                **metadata["identity"], "evaluation_id": result_id, "run_id": result_id,
                "task_name": task_name, "policy_id": policy_id,
                "seed": seed, "result_id": result_id,
                **({"layout_id": metadata["layout_id"]} if "layout_id" in metadata else {}),
            }
            self._write_json(directory / "execution.json", execution_document)
            if benchmark_key(namespace) == ("robodojo", "legacy"):
                self._write_json(directory / "robodojo.json", execution_document)
            if metadata.get("result") is not None:
                self._write_json(directory / "result.json", metadata["result"])
        return self._public(metadata, directory)

    def put_artifact(
        self,
        batch_id: str,
        result_id: str,
        filename: str,
        source: BinaryIO,
        length: int,
        *,
        kind: str,
        content_type: str,
        source_name: str | None = None,
        camera: str | None = None,
    ) -> dict[str, Any]:
        if not _FILENAME.fullmatch(filename) or filename.rstrip(".").lower() in {
            "", "manifest.json", "robodojo.json", "execution.json", POLICY_CODE_FILE,
        }:
            raise ResultStoreError("invalid_filename", "artifact filename is invalid")
        if kind not in {"result", "video", "log", "sample", "other"}:
            raise ResultStoreError("invalid_artifact", "unsupported artifact kind")
        if length < 0 or length > self.max_artifact_bytes:
            raise ResultStoreError("artifact_too_large", "artifact exceeds the configured size limit", 413)
        directory = self.record_dir(batch_id, result_id)
        with self._lock:
            manifest_path = directory / "manifest.json"
            manifest = self._read_json(manifest_path)
            if not manifest:
                raise ResultStoreError("result_not_found", "result record must be registered before upload", 404)
            if kind == "video":
                if camera not in {"head", "left_wrist", "right_wrist"}:
                    raise ResultStoreError(
                        "invalid_video_camera", "video camera must be head, left_wrist, or right_wrist",
                    )
                if not self.history or not self.history.video_root:
                    raise ResultStoreError("video_storage_unavailable", "VIDEO_STORAGE_DIR is not configured", 503)
                identity = manifest.get("identity") or {}
                task = self._component(manifest.get("task_name"), "task_name")
                group = self._task_group(task, **benchmark_identity(identity))
                if Path(filename).suffix.lower() not in {".mp4", ".webm", ".mov", ".mkv"}:
                    raise ResultStoreError("invalid_video_filename", "video artifact must use a supported video extension")
                video_relative = Path(group) / task / result_id / filename
                if benchmark_key(identity) != ("robodojo", "legacy"):
                    namespace = benchmark_identity(identity)
                    video_relative = Path("benchmarks") / namespace["benchmark_id"] / namespace["benchmark_version"] / video_relative
                destination = self.history.video_root / video_relative
                storage_root = self.history.video_root
            else:
                identity = manifest.get("identity") or {}
                task = manifest.get("task_name")
                group = None
                video_relative = None
                destination = directory / filename
                storage_root = self.root
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.{os.getpid()}.uploading")
            digest = hashlib.sha256()
            written = 0
            try:
                with temporary.open("wb") as output:
                    while written < length:
                        chunk = source.read(min(1024 * 1024, length - written))
                        if not chunk:
                            raise ResultStoreError("incomplete_upload", "request ended before Content-Length bytes")
                        output.write(chunk)
                        digest.update(chunk)
                        written += len(chunk)
                    output.flush()
                    os.fsync(output.fileno())
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
            sha256 = digest.hexdigest()
            previous = next((item for item in manifest["artifacts"] if item.get("filename") == filename), None)
            if previous and previous.get("kind") != kind:
                temporary.unlink(missing_ok=True)
                raise ResultStoreError("artifact_conflict", "filename is already registered with another kind", 409)
            if kind == "video":
                previous_camera = next((item for item in manifest["artifacts"]
                                        if item.get("kind") == "video" and item.get("camera") == camera), None)
                if previous_camera and previous_camera.get("filename") != filename:
                    temporary.unlink(missing_ok=True)
                    raise ResultStoreError("artifact_conflict", "camera already has a different video filename", 409)
            if previous and previous.get("sha256") == sha256 and destination.is_file():
                temporary.unlink(missing_ok=True)
                if kind == "video":
                    self._write_video_manifest(
                        storage_root, video_relative, identity=identity,
                        task=task, group=group, artifact=previous,
                    )
                return previous
            if previous and previous.get("sha256") != sha256:
                temporary.unlink(missing_ok=True)
                raise ResultStoreError("artifact_conflict", "filename already contains different artifact data", 409)
            os.replace(temporary, destination)
            artifact = {
                "artifact_id": f"art_{sha256[:20]}", "kind": kind,
                "filename": filename, "source_filename": source_name or filename,
                "relative_path": video_relative.as_posix() if video_relative else filename,
                "content_type": content_type or "application/octet-stream",
                "size_bytes": written, "sha256": sha256, "uploaded_at": utc_now(),
            }
            if camera:
                artifact["camera"] = camera
            manifest["artifacts"].append(artifact)
            if kind == "video":
                manifest["video_status"] = "uploading"
                self._write_video_manifest(
                    storage_root, video_relative, identity=identity,
                    task=task, group=group, artifact=artifact,
                )
            else:
                manifest["artifact_status"] = "uploading"
            manifest["updated_at"] = utc_now()
            self._write_json(manifest_path, manifest)
            return artifact

    def finalize(self, batch_id: str, result_id: str, body: dict[str, Any]) -> dict[str, Any]:
        directory = self.record_dir(batch_id, result_id)
        with self._lock:
            manifest_path = directory / "manifest.json"
            manifest = self._read_json(manifest_path)
            if not manifest:
                raise ResultStoreError("result_not_found", "result record does not exist", 404)
            status = body.get("artifact_status", "complete")
            if status not in {"complete", "partial", "pending", "failed", "disabled"}:
                raise ResultStoreError("invalid_artifact_status", "unsupported artifact_status")
            video_status = body.get("video_status", manifest.get("video_status", "none"))
            if video_status not in {"complete", "partial", "failed", "pending", "none"}:
                raise ResultStoreError("invalid_video_status", "unsupported video_status")
            if "result" in body:
                result = body["result"]
                if not isinstance(result, dict) or not isinstance(result.get("success"), bool):
                    raise ResultStoreError("invalid_result", "result must contain a boolean success field")
                if manifest.get("result") not in (None, result):
                    raise ResultStoreError("result_conflict", "final result conflicts with registered result", 409)
                manifest["result"] = result
                manifest["simulation_status"] = "finished"
            manifest["artifact_status"] = status
            manifest["video_status"] = video_status
            manifest["artifact_error"] = str(body.get("artifact_error") or "")[:2000]
            manifest["started_at"] = body.get("started_at") or manifest.get("started_at")
            manifest["finished_at"] = body.get("finished_at") or manifest.get("finished_at") or utc_now()
            manifest["duration_seconds"] = body.get("duration_seconds")
            manifest["updated_at"] = utc_now()
            self._record_steps(manifest)
            self._write_json(manifest_path, manifest)
            if manifest.get("result") is not None:
                self._write_json(directory / "result.json", manifest["result"])
            self._write_json(directory / "batch_runtime.json", {
                **manifest["identity"], "result_id": result_id,
                "simulation_run_id": result_id,
                "episode_started_at": body.get("started_at"),
                "episode_finished_at": manifest.get("finished_at"),
                "duration_seconds": manifest.get("duration_seconds"),
                "episode_duration_seconds": manifest.get("duration_seconds"),
                "episode_timing_source": "robodojo_lifecycle",
                "video_status": video_status,
            })
            return self._public(manifest, directory)

    def finalize_video(self, batch_id: str, result_id: str, body: dict[str, Any]) -> dict[str, Any]:
        directory = self.record_dir(batch_id, result_id)
        with self._lock:
            manifest_path = directory / "manifest.json"
            manifest = self._read_json(manifest_path)
            if not manifest:
                raise ResultStoreError("result_not_found", "result record does not exist", 404)
            status = body.get("video_status")
            if status not in {"complete", "partial", "failed", "pending", "none"}:
                raise ResultStoreError("invalid_video_status", "unsupported video_status")
            manifest["video_status"] = status
            manifest["video_error"] = str(body.get("video_error") or "")[:2000]
            manifest["updated_at"] = utc_now()
            self._write_json(manifest_path, manifest)
            return self._public(manifest, directory)

    def get(self, batch_id: str, result_id: str, *, include_all_artifacts: bool = False) -> dict[str, Any]:
        record, _ = self._get_record(batch_id, result_id, include_all_artifacts)
        return record

    def _get_record(self, batch_id, result_id, include_all_artifacts):
        directory = self.record_dir(batch_id, result_id)
        manifest = self._read_json(directory / "manifest.json")
        if not manifest:
            historical = self.history.get(batch_id, result_id) if self.history else None
            if historical is not None:
                if include_all_artifacts:
                    return self.history.get_all(batch_id, result_id) or historical, {}
                return historical, {}
            raise ResultStoreError("result_not_found", "result record does not exist", 404)
        result = self._public(manifest, directory)
        files = {}
        if include_all_artifacts:
            if self.history:
                identity = result.get("identity") or {}
                run = identity.get("simulation_run_id")
                if run:
                    agent_artifacts, paths = self.history.agent_artifacts(batch_id, run, identity=identity)
                    existing = {row.get("filename") for row in result.get("artifacts", [])}
                    files = {name: path for name, path in paths.items() if name not in existing}
                    result["artifacts"].extend(
                        artifact for name, artifact in agent_artifacts.items() if name not in existing
                    )
        else:
            result = self._summary(result)
        return result, files

    def list_batch(self, batch_id: str) -> dict[str, Any]:
        batch = self._component(batch_id, "batch_id")
        root = self.root / batch / "results"
        items = []
        if root.is_dir():
            for entry in sorted(root.iterdir()):
                if entry.is_dir():
                    manifest = self._read_json(entry / "manifest.json")
                    if manifest:
                        items.append(self._summary(self._public(manifest, entry)))
        if self.history:
            known = {row["result_id"] for row in items}
            items.extend(row for row in self.history.list()
                         if row["identity"]["batch_id"] == batch and row["result_id"] not in known)
        return {"batch_id": batch, "results": items, "count": len(items)}

    def list_all(self, limit: int = 500) -> dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 2000:
            raise ResultStoreError("invalid_limit", "limit must be between 1 and 2000")
        items = []
        if self.root.is_dir():
            for batch_dir in self.root.iterdir():
                if not batch_dir.is_dir() or batch_dir.is_symlink():
                    continue
                results_dir = batch_dir / "results"
                if not results_dir.is_dir() or results_dir.is_symlink():
                    continue
                for entry in results_dir.iterdir():
                    if not entry.is_dir() or entry.is_symlink():
                        continue
                    manifest = self._read_json(entry / "manifest.json")
                    if manifest:
                        items.append(self._summary(self._public(manifest, entry)))
        if self.history:
            known = {(row["identity"]["batch_id"], row["result_id"]) for row in items}
            items.extend(row for row in self.history.list()
                         if (row["identity"]["batch_id"], row["result_id"]) not in known)
        items.sort(key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""), reverse=True)
        return {"results": items[:limit], "count": len(items), "has_more": len(items) > limit}

    def list_agent_result_directories(self):
        if not self.history:
            return []
        return self.history.agent_result_directories()

    def batch_with_policy_errors(self, batch):
        snapshots = {}
        for item in batch.get("items", []):
            for record in (item, *item.get("attempts", [])):
                if record.get("simulation_run_id"):
                    code = read_policy_code(self.root, {
                        **record, "batch_id": batch["batch_id"], "item_id": item.get("item_id"),
                    }, snapshots=snapshots)
                    if code:
                        record["policy_code"] = code
                if self.history:
                    result = record.get("result")
                    enriched = self.history.with_provider_error(batch["batch_id"], record, result)
                    if enriched is not result:
                        record["result"] = enriched
                        if record is item:
                            item["last_error"] = enriched["error"]
        return batch

    def batch_metrics(self, batch_id: str, batch: dict[str, Any]) -> dict[str, Any]:
        from .analytics import batch_metrics

        return batch_metrics(self, self._component(batch_id, "batch_id"), batch)

    def delete_record(self, batch_id: str, result_id: str) -> dict[str, int]:
        """Permanently remove a result record and its run-associated video files."""
        metadata = self.get(batch_id, result_id)
        identity = metadata.get("identity") or {}
        runs = [identity.get(key) for key in ("simulation_run_id", "evaluation_id", "run_id")
                if identity.get(key)]
        directory = self.record_dir(batch_id, result_id)
        with self._lock:
            removed_results = 0
            if directory.is_dir() and not directory.is_symlink():
                try:
                    directory.resolve().relative_to(self.root)
                except ValueError as exc:
                    raise ResultStoreError("invalid_result_path", "result path is outside configured storage", 400) from exc
                shutil.rmtree(directory)
                removed_results = 1
            for parent in (directory.parent, directory.parent.parent):
                if parent.is_dir() and not parent.is_symlink():
                    try:
                        parent.resolve().relative_to(self.root)
                        parent.rmdir()
                    except (OSError, ValueError):
                        pass
            legacy = self.history.delete_record(batch_id, result_id, simulation_run_ids=runs) if self.history else {}
        return {"result_directories": removed_results + legacy.get("result_directories", 0),
                "video_directories": legacy.get("video_directories", 0)}

    def delete_batch(self, batch_id: str) -> dict[str, int]:
        """Permanently remove all stored records and videos for one batch."""
        batch = self._component(batch_id, "batch_id")
        directory = self.root / batch
        with self._lock:
            # Deletion needs identities, not replay artifacts. Building the public
            # catalog here scans every historical run and image before clearing
            # one batch, and can wait for a global history refresh.
            records = deletion_records(self.root, batch)
            historical = (deletion_records(self.history.root, batch)
                          if self.history and self.history.root != self.root else {})
            runs = set().union(*records.values(), *historical.values())
            record_ids = records.keys() | historical.keys()
            removed_results = 0
            if directory.is_dir() and not directory.is_symlink():
                try:
                    directory.resolve().relative_to(self.root)
                except ValueError as exc:
                    raise ResultStoreError("invalid_result_path", "batch path is outside configured storage", 400) from exc
                shutil.rmtree(directory)
                removed_results = 1
            legacy = self.history.delete_batch(batch, simulation_run_ids=runs) if self.history else {}
        return {"records": len(record_ids),
                "result_directories": removed_results + legacy.get("result_directories", 0),
                "video_directories": legacy.get("video_directories", 0)}

    def artifact_path(self, batch_id: str, result_id: str, filename: str) -> tuple[Path, dict[str, Any]]:
        if not _FILENAME.fullmatch(filename) or filename in {".", ".."}:
            raise ResultStoreError("invalid_filename", "artifact filename is invalid")
        directory = self.record_dir(batch_id, result_id)
        manifest = self._read_json(directory / "manifest.json")
        if not manifest:
            historical = self.history.artifact_path(batch_id, result_id, filename) if self.history else None
            if historical is not None:
                return historical
            raise ResultStoreError("artifact_not_found", "artifact file is missing or not registered", 404)
        artifact = next((row for row in manifest.get("artifacts", []) if row.get("filename") == filename), None)
        if artifact is None:
            if self.history:
                identity = manifest.get("identity") or {}
                run = identity.get("simulation_run_id")
                if run:
                    agent_artifacts, agent_files = self.history.agent_artifacts(batch_id, run, identity=identity)
                    artifact = agent_artifacts.get(filename)
                    path = agent_files.get(filename)
                    if artifact and path and path.is_file() and contained(path, self.history.agent_results_root):
                        return path, artifact
            raise ResultStoreError("artifact_not_found", "artifact is not registered", 404)
        root = self.history.video_root if artifact.get("kind") == "video" and self.history else directory
        path = (root / artifact.get("relative_path", filename)).resolve()
        try:
            path.relative_to(root.resolve())
        except ValueError as exc:
            raise ResultStoreError("invalid_artifact", "artifact path is invalid", 400) from exc
        if not path.is_file():
            raise ResultStoreError("artifact_not_found", "artifact file is missing", 404)
        return path, artifact

    def replay(self, batch_id: str, result_id: str) -> dict[str, Any]:
        manifest, files = self._get_record(batch_id, result_id, True)

        def resolve(name):
            path = files.get(name)
            if path and contained(path, self.history.agent_results_root):
                return path
            return self.artifact_path(batch_id, result_id, name)[0]

        return self._build_replay(batch_id, result_id, manifest, resolve,
                                  lambda name: f"/api/results/{batch_id}/{result_id}/artifacts/{name}")

    def _live_context(self, batch_id, item):
        run = item["simulation_run_id"]
        current = {key: item.get(key) for key in ("task_name", "seed", "layout_id", "state", "workstation_id",
                                                   "simulation_run_id", "execution_id", "last_error")}
        response = {"item": current}
        directory = self.history.live_directory(batch_id, run) if self.history else None
        if not directory:
            return response, None
        metadata = read_json(directory / "batch_runtime.json")
        if any(metadata.get(key) != item.get(key) for key in ("item_id", "execution_id")):
            return response, None
        return response, directory

    def live_frames(self, batch_id, item, since=""):
        """Read only the frame manifests. The writer can still extend its newest observation."""
        response, directory = self._live_context(batch_id, item)
        if not directory:
            return response
        steps = directory / "steps"
        if steps.is_symlink() or not steps.is_dir():
            return response
        names = sorted((p.name for p in steps.iterdir() if p.name.isdecimal()
                        and not p.is_symlink() and p.is_dir()), key=int)
        if not names:
            return response

        # Include the prefix hash so a reset or change in an earlier observation
        # invalidates the client's cached prefix. Never use a cursor as a path.
        version = hashlib.sha256(f"{item.get('execution_id')}:{steps.stat().st_ino}".encode())
        start = 0
        for index, name in enumerate(names):
            cursor = f"{name}-{version.hexdigest()[:24]}-"
            if since.startswith(cursor):
                start = index
            folder = steps / name
            for path in (folder, folder / "frames.json", folder / "final"):
                if path.is_symlink() or not path.exists():
                    continue
                stat = path.stat()
                version.update(f"{name}/{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        response["revision"] = cursor + version.hexdigest()[:24]
        if response["revision"] == since:
            return response

        run = item["simulation_run_id"]

        def image_url(relative):
            path = directory / relative
            if not path.parent.is_symlink() and not path.is_symlink() and path.is_file():
                return f"/api/batches/{batch_id}/live-progress/{run}/images/{quote(relative)}"

        response["replace_from"] = int(names[start]) if start else 0
        response["frames"] = self._live_timeline(directory, names[start:], image_url)
        return response

    def live_replay(self, batch_id, item, since=""):
        response, directory = self._live_context(batch_id, item)
        if not directory:
            return response
        run = item["simulation_run_id"]
        latest = max((directory / "model_io").glob("request_*/attempt_*/metadata.json"), default=None)
        if latest and contained(latest, directory):
            request = read_json(latest)
            if item.get("state") == "running" and request.get("state") == "pending":
                response["pending_request"] = {k: request.get(k) for k in ("request", "attempt", "started_at")}
        version = hashlib.sha256()
        # Steps are append-only. Poll the active writers before indexing older images.
        watched = [directory / name for name in ("messages.json", "openai_events.jsonl", "calls.live.jsonl",
                   "calls.jsonl", "tool_turns.json", "workspace", "images", "prompt.txt", "card", "steps")]
        steps = directory / "steps"
        if steps.is_dir() and contained(steps, directory):
            newest = max((p for p in steps.iterdir() if p.name.isdecimal()), key=lambda p: int(p.name), default=None)
            if newest:
                watched.extend((newest, newest / "frames.json", newest / "final"))
        for path in watched:
            if contained(path, directory) and path.exists():
                stat = path.stat()
                version.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        response["revision"] = version.hexdigest()
        if since == response["revision"]:
            return response
        artifacts, files = self.history.live_artifacts(directory)

        def image_url(name):
            relative = files[name].relative_to(directory).as_posix()
            return f"/api/batches/{batch_id}/live-progress/{run}/images/{quote(relative)}"

        manifest = {"artifacts": artifacts, "record_path": str(directory), "task_name": item.get("task_name")}
        response["replay"] = self._build_replay(batch_id, run, manifest, files.__getitem__, image_url, live=True)
        # A step can already have intermediate head-camera frames before the
        # primitive returns its final observations. Show both in recording order.
        images = {a["source_relative_path"]: image_url(a["filename"]) for a in artifacts if a["kind"] == "image"}
        names = sorted({p.split("/")[1] for p in images if re.match(r"^steps/\d+/", p)}, key=int)
        response["frames"] = self._live_timeline(directory, names, images.get)
        return response

    @staticmethod
    def _live_timeline(directory, names, image_url):
        timeline = []
        for step in names:
            folder = directory / "steps" / step
            def add_frame(relative, sim_step=None):
                cameras = {}
                for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                    url = image_url(f"steps/{step}/{relative}{camera}.png")
                    if url:
                        cameras[camera] = url
                if cameras:
                    timeline.append({"observation_step": int(step), "sim_step": sim_step, "images": cameras})
            entries = folder / "frames.json"
            if contained(entries, directory):
                try:
                    rows = json.loads(entries.read_bytes())
                except (OSError, ValueError):
                    rows = []
                for frame in rows if isinstance(rows, list) else []:
                    if isinstance(frame, dict) and re.fullmatch(r"sim_\d+", str(frame.get("name", ""))):
                        add_frame(frame["name"] + "/", frame.get("sim_step"))
            add_frame("final/" if (folder / "final").is_dir() else "")
        return timeline

    def _build_replay(self, batch_id, result_id, manifest, artifact_path, artifact_url, *, live=False):
        registered = {row.get("filename") for row in manifest.get("artifacts", [])}

        def read_json_artifact(filename: str, default: Any) -> Any:
            if filename not in registered:
                return default
            path = artifact_path(filename)
            try:
                if path.stat().st_size > 8 * 1024 * 1024:
                    return default
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                return default

        messages = read_json_artifact("messages.json", [])
        turns = read_json_artifact("tool_turns.json", [])
        runtime_events: list[dict[str, Any]] = []
        if "openai_events.jsonl" in registered:
            path = artifact_path("openai_events.jsonl")
            try:
                with path.open(encoding="utf-8") as stream:
                    runtime_events = [
                        row for row in (
                            self._json_line(line)
                            for line in stream
                        ) if row
                    ]
            except (OSError, UnicodeError):
                runtime_events = []
        calls: Any = []
        calls_name = "calls.jsonl" if "calls.jsonl" in registered else "calls.live.jsonl"
        if calls_name in registered:
            path = artifact_path(calls_name)
            try:
                with path.open(encoding="utf-8") as stream:
                    calls = [self._json_line(line) for line in stream]
                if calls_name == "calls.live.jsonl":
                    # Start and end carry the same primitive index.
                    calls = list({c["index"]: c for c in calls if isinstance(c.get("index"), int)}.values())
            except (OSError, UnicodeError):
                calls = []
        if not isinstance(messages, list):
            messages = []
        if not isinstance(turns, list):
            turns = []
        if not isinstance(calls, list):
            calls = []
        turn_by_index = {row.get("index", i): row for i, row in enumerate(turns) if isinstance(row, dict)}
        usage_by_index = {
            index: row.get("usage")
            for index, row in enumerate(row for row in runtime_events if row.get("type") == "assistant")
            if isinstance(row.get("usage"), dict)
        }
        tool_by_index = {
            index: row
            for index, row in enumerate(row for row in runtime_events if row.get("type") == "tool")
        }
        steps_by_index = self._group_calls(calls, runtime_events)
        cell_files = sorted(name for name in registered
                            if isinstance(name, str) and re.fullmatch(r'cell_\d+\.py', name))

        def cell_code(index: int) -> str:
            if index >= len(cell_files):
                return ''
            try:
                path = artifact_path(cell_files[index])
                return path.read_text(encoding='utf-8') if path.stat().st_size <= 1024 * 1024 else ''
            except (ResultStoreError, OSError, UnicodeError):
                return ''

        image_urls: dict[str, str] = {}
        image_names: dict[str, list[str]] = {}
        record_root = Path(manifest.get("record_path") or self.record_dir(batch_id, result_id)).resolve()
        for artifact in manifest.get("artifacts", []):
            if artifact.get("kind") != "image":
                continue
            filename = artifact.get("filename")
            if not isinstance(filename, str):
                continue
            try:
                image_path = artifact_path(filename)
            except (ResultStoreError, ValueError, OSError):
                continue
            url = artifact_url(filename)
            references = [str(image_path)]
            try:
                relative = image_path.relative_to(record_root).as_posix()
                references.extend((relative, f"/{relative}"))
            except ValueError:
                source_relative = artifact.get("source_relative_path")
                if isinstance(source_relative, str):
                    references.extend((source_relative, f"/{source_relative}"))
            for reference in references:
                image_urls[reference.replace("\\", "/")] = url
            image_names.setdefault(image_path.name, []).append(url)

        def image_url(source: str) -> str | None:
            value = source.strip().replace("\\", "/")
            if value.startswith(("data:image/", "https://", "http://")):
                return value
            if value in image_urls:
                return image_urls[value]
            normalized = value.lstrip("./")
            if normalized in image_urls:
                return image_urls[normalized]
            name = Path(value).name
            matches = image_names.get(name, [])
            return matches[0] if len(matches) == 1 else None

        def image_refs(value: Any) -> list[dict[str, str]]:
            found: list[dict[str, str]] = []

            def add_source(source: Any, alt: str) -> None:
                if isinstance(source, list):
                    for child in source:
                        add_source(child, alt)
                    return
                if isinstance(source, dict):
                    source = source.get("src") or source.get("url") or source.get("path") or source.get("data")
                if isinstance(source, str):
                    resolved = image_url(source)
                    if resolved:
                        found.append({"src": resolved, "alt": alt})

            def visit(item: Any) -> None:
                if isinstance(item, list):
                    for child in item:
                        if isinstance(child, str):
                            add_source(child, "原语结果图片")
                        else:
                            visit(child)
                    return
                if not isinstance(item, dict):
                    return
                kind = item.get("type")
                if kind in {"image", "image_url"}:
                    source = item.get("image_url", item.get("image", item.get("url")))
                    add_source(source, str(item.get("alt") or "策略输入图片"))
                for key in ("image_url", "image", "screenshot", "image_ref", "images", "observation_images"):
                    if key in item:
                        add_source(item[key], str(item.get("alt") or "原语结果图片"))
                for key, child in item.items():
                    if key not in {"image_url", "image", "screenshot", "image_ref", "images", "observation_images"}:
                        visit(child)

            visit(value)
            unique, seen = [], set()
            for image in found:
                if image["src"] not in seen:
                    seen.add(image["src"])
                    unique.append(image)
            return unique

        events = []
        call_index = 0
        observation_index = 0

        def replay_steps(index: int) -> list[dict[str, Any]]:
            nonlocal observation_index
            output = []
            for step in steps_by_index.get(index, []):
                row = dict(step)
                if row.get("stateful"):
                    observation_index += 1
                    row["observation_step"] = observation_index
                    references = row.get("observation_images") or [
                        f"steps/{observation_index:04d}/{subdir}{camera}.png"
                        for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                        for subdir in ("final/", "")
                    ]
                    row["observation_images"] = image_refs(references)
                row["images"] = image_refs(row)
                output.append(row)
            return output

        first = next((m for m in messages if isinstance(m, dict)
                      and m.get("role") in {"user", "assistant", "tool"}), {})
        if first.get("role") != "user" and "prompt.txt" in registered:
            try:
                prompt = artifact_path("prompt.txt").read_text(encoding="utf-8")
            except (OSError, UnicodeError, ResultStoreError):
                prompt = ""
            if prompt.strip():
                paths = [a.get("source_relative_path", "") for a in manifest["artifacts"]
                         if a.get("kind") == "image"]
                overview = [p for p in paths if re.fullmatch(r"images/\d+_step_0000_overview\.jpg", p or "")]
                opening = sorted(overview)[:1] or [p for p in paths if (p or "").startswith("steps/0000/")]
                events.append({"type": "user", "text": prompt, "images": image_refs(opening),
                               "source": "prompt.txt"})

        # Keep the first task and its images in one event for live updates and previews.
        opening_rules = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            if role == "user" or (role == "system" and not events):
                content = message.get("content") or []
                text = "\n".join(
                    item.get("text", "") for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ).strip() if isinstance(content, list) else str(content)
                if role == "system":
                    if text:
                        opening_rules.append(text)
                    continue
                images = image_refs(message)
                if text or images:
                    event = {"type": "user", "text": text, "images": images}
                    if not events and opening_rules:
                        event["system_text"] = "\n\n".join(opening_rules)
                    events.append(event)
            elif role == "assistant":
                tool_calls = message.get("tool_calls") or []
                if not tool_calls and message.get("content"):
                    events.append({"type": "assistant", "text": str(message["content"]),
                                   "reasoning": message.get("reasoning_content") or message.get("reasoning") or ""})
                for tool_call in tool_calls:
                    if not isinstance(tool_call, dict):
                        continue
                    function = tool_call.get("function") or {}
                    try:
                        arguments = json.loads(function.get("arguments", "{}"))
                    except (TypeError, json.JSONDecodeError):
                        arguments = {}
                    turn = dict(turn_by_index.get(call_index, {}))
                    runtime_turn = tool_by_index.get(call_index, {})
                    if call_index in usage_by_index:
                        turn["usage"] = usage_by_index[call_index]
                    if runtime_turn.get("elapsed_s") is not None:
                        turn.setdefault("elapsed_s", runtime_turn["elapsed_s"])
                    if runtime_turn.get("ok") is not None:
                        turn.setdefault("ok", runtime_turn["ok"])
                    events.append({
                        "type": "function_call", "index": call_index,
                        "tool": function.get("name", "python"),
                        "code": (arguments.get("code", "") if isinstance(arguments, dict) else "") or cell_code(call_index),
                        "text": message.get('content') or '',
                        "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
                        "call_id": tool_call.get("id"), "turn": turn,
                        "steps": replay_steps(call_index),
                        "images": image_refs([step for step in steps_by_index.get(call_index, [])
                                              if not step.get("stateful")]),
                    })
                    call_index += 1
            elif role == "tool":
                try:
                    payload = json.loads(message.get("content", "{}"))
                except (TypeError, json.JSONDecodeError):
                    payload = {"stdout": str(message.get("content", ""))}
                if not isinstance(payload, dict):
                    payload = {"stdout": str(payload)}
                text = payload.get("stdout") or payload.get("stderr") or payload.get("error") or ""
                cell = payload.get("cell")
                turn_index = int(cell) - 1 if str(cell).isdigit() else None
                turn = dict(turn_by_index.get(turn_index, {})) if turn_index is not None else {}
                runtime_turn = tool_by_index.get(turn_index, {}) if turn_index is not None else {}
                if runtime_turn.get("elapsed_s") is not None:
                    turn.setdefault("elapsed_s", runtime_turn["elapsed_s"])
                events.append({"type": "tool_output", "index": cell, "text": str(text), "turn": turn,
                               "images": image_refs(payload)})

        if not messages:
            fallback_call_index = 0
            result_call_ids = {row.get('call_id') for row in runtime_events
                               if row.get('type') == 'tool_result' and row.get('call_id')}
            assistant = {}
            for row in runtime_events:
                if live and row.get("type") == "request":
                    assistant = {}
                    exchange = row.get("model_io") or ""
                    if row.get("ok") and re.fullmatch(r"model_io/request_\d+/attempt_\d+", exchange):
                        path = record_root / exchange / "response.json"
                        if contained(path, record_root):
                            choices = read_json(path).get("choices") or []
                            if choices and isinstance(choices[0], dict):
                                assistant = choices[0].get("message") or {}
                    elif not row.get("ok"):
                        events.append({"type": "request_error", "reason": str(row.get("error") or row.get("status_code"))})
                elif row.get("type") == "assistant":
                    tool_calls = assistant.get("tool_calls") or row.get("tool_calls") or []
                    content = assistant.get("content") or row.get("content") or ""
                    if not tool_calls and content:
                        events.append({"type": "assistant", "text": content, "reasoning": row.get("reasoning_content")})
                    for offset, tool_call in enumerate(tool_calls):
                        if isinstance(tool_call, str):
                            ids = row.get('tool_call_ids') or []
                            tool_call = {'function': {'name': tool_call},
                                         'id': ids[offset] if offset < len(ids) else None}
                        if not isinstance(tool_call, dict):
                            continue
                        function = tool_call.get("function") or {}
                        try:
                            arguments = json.loads(function.get("arguments", "{}"))
                        except (TypeError, json.JSONDecodeError):
                            arguments = {}
                        steps = replay_steps(fallback_call_index)
                        events.append({
                            "type": "function_call", "index": fallback_call_index,
                            "tool": function.get("name", "python"),
                            "text": content if offset == 0 else "",
                            "code": (arguments.get("code", "") if isinstance(arguments, dict) else "") or cell_code(fallback_call_index),
                            "reasoning": row.get("reasoning_content") or row.get("reasoning") or "",
                            "call_id": tool_call.get("id"),
                            "turn": {
                                **turn_by_index.get(fallback_call_index, {}),
                                **({"usage": row["usage"]} if isinstance(row.get("usage"), dict) else {}),
                            },
                            "steps": steps,
                            "images": image_refs([step for step in steps if not step.get("stateful")]),
                        })
                        fallback_call_index += 1
                elif row.get("type") in {"tool", "tool_result"}:
                    if row.get('type') == 'tool' and row.get('call_id') in result_call_ids:
                        continue
                    content = row.get("content") or ""
                    try:
                        payload = json.loads(content) if isinstance(content, str) else content
                    except json.JSONDecodeError:
                        payload = {"stdout": content}
                    if not isinstance(payload, dict):
                        payload = {"stdout": str(payload)}
                    text = payload.get("stdout") or payload.get("stderr") or payload.get("error") or content
                    turn = {key: row[key] for key in ('elapsed_s', 'ok', 'env_steps', 'terminated') if key in row}
                    events.append({
                        "type": "tool_output", "index": fallback_call_index,
                        "text": str(text), "turn": turn, "images": image_refs(payload),
                    })
                elif row.get("type") == "context_refresh":
                    events.append({"type": "context_refresh", "text": row.get("text", "环境信息已更新")})

        result = manifest.get("result")
        if isinstance(result, dict):
            error = result.get("error")
            reason = result.get("reason")
            if not reason and isinstance(error, dict):
                reason = error.get("message") or error.get("type")
            events.append({
                "type": "episode_result", "success": result.get("success") is True,
                "status": result.get("status"), "reason": reason or "",
                "elapsed_s": result.get("total_wall_s") or manifest.get("duration_seconds"),
                "env_steps": result.get("env_steps_total", result.get("env_steps")),
            })
        return {
            "task": manifest.get("task_name"),
            "available": any(event['type'] != 'episode_result' for event in events),
            "reason": "" if any(event["type"] != "episode_result" for event in events) else "结果目录尚未登记策略交互记录；当前运行日志和已登记产物仍可查看。",
            "events": events, "turns": turns,
        }

    def simulation_frames(self, batch_id: str, result_id: str, observation_index: int) -> dict[str, Any]:
        if (isinstance(observation_index, bool) or not isinstance(observation_index, int) or
                not 1 <= observation_index <= 100000):
            raise ResultStoreError("invalid_observation_step", "observation step must be between 1 and 100000")
        manifest = self.get(batch_id, result_id, include_all_artifacts=True)
        record_root = Path(manifest.get("record_path") or self.record_dir(batch_id, result_id)).resolve()
        allowed_roots = [record_root]
        if self.history and self.history.agent_results_root:
            allowed_roots.append(self.history.agent_results_root)
        frame_dir = f"{observation_index:04d}"
        frames_path = None
        image_urls: dict[tuple[str, str], str] = {}
        for artifact in manifest.get("artifacts", []):
            filename = artifact.get("filename")
            if artifact.get("kind") != "image" or not isinstance(filename, str):
                continue
            source = artifact.get("source_relative_path") or artifact.get("storage_path")
            if not isinstance(source, str):
                continue
            source_path = Path(source.replace("\\", "/"))
            if (source_path.parent.name == "." or
                    source_path.parent.name == frame_dir or
                    source_path.parent.parent.name != frame_dir or
                    not source_path.parent.name.startswith("sim_")):
                continue
            try:
                image_path, _ = self.artifact_path(batch_id, result_id, filename)
            except (ResultStoreError, OSError, ValueError):
                continue
            if (image_path.parent.name.startswith("sim_") and
                    image_path.parent.parent.name == frame_dir and
                    any(contained(image_path, root) for root in allowed_roots)):
                frames_path = image_path.parent.parent / "frames.json"
                image_urls[(image_path.parent.name, image_path.stem)] = (
                    f"/api/results/{batch_id}/{result_id}/artifacts/{filename}"
                )
        if (not frames_path or not frames_path.is_file() or
                not any(contained(frames_path, root) for root in allowed_roots)):
            return {"observation_step": observation_index, "frames": []}
        try:
            if frames_path.stat().st_size > 1024 * 1024:
                return {"observation_step": observation_index, "frames": []}
            entries = json.loads(frames_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return {"observation_step": observation_index, "frames": []}
        if not isinstance(entries, list):
            return {"observation_step": observation_index, "frames": []}
        resolved = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            sim_step = entry.get("sim_step")
            name = entry.get("name")
            if (isinstance(sim_step, bool) or not isinstance(sim_step, int) or
                    not re.fullmatch(r"sim_[A-Za-z0-9_-]{1,64}", name or "")):
                continue
            cameras = entry.get("cameras")
            if not isinstance(cameras, list):
                continue
            images = {}
            for camera in cameras:
                if (isinstance(camera, str) and
                        re.fullmatch(r"cam_[A-Za-z0-9_-]{1,64}", camera) and
                        (url := image_urls.get((name, camera)))):
                    images[camera] = url
            if images:
                resolved.append({"sim_step": sim_step, "images": images})
        return {"observation_step": observation_index, "frames": resolved}

    @staticmethod
    def _json_line(line: str) -> dict[str, Any]:
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _group_calls(calls: list[Any], runtime_events: list[dict]) -> dict[int, list[dict]]:
        """Use cell IDs or recorded wall-clock windows; never guess by task name."""
        result: dict[int, list[dict]] = {}
        starts = {row.get('call_id'): row.get('wall_time') for row in runtime_events
                  if row.get('type') == 'tool_start' and row.get('call_id')}
        windows = []
        for index, row in enumerate(r for r in runtime_events if r.get('type') == 'tool'):
            try:
                end = float(row['wall_time'])
                start = float(starts.get(row.get('call_id')) or (end - float(row['elapsed_s'])))
                windows.append((start, end, index))
            except (KeyError, TypeError, ValueError):
                continue
        windows.sort()
        beginnings = [window[0] for window in windows]
        for row in calls:
            if not isinstance(row, dict):
                continue
            try:
                if row.get('cell') is not None:
                    index = max(0, int(row['cell']) - 1)
                elif row.get('cell_index', row.get('turn_index')) is not None:
                    index = int(row.get('cell_index', row.get('turn_index')))
                else:
                    at = float(row['started_at'])
                    pos = bisect_right(beginnings, at) - 1
                    if pos < 0 or at > windows[pos][1] + 0.01:
                        continue
                    index = windows[pos][2]
            except (KeyError, TypeError, ValueError):
                continue
            result.setdefault(index, []).append(row)
        return result

    def clear_records(self) -> int:
        """Delete records and uploaded artifacts under the configured results root."""
        removed = 0
        with self._lock:
            if self.shared_archive and self.history:
                owned = []
                if self.root.is_dir():
                    for batch_dir in self.root.iterdir():
                        results_dir = batch_dir / "results"
                        if not batch_dir.is_dir() or batch_dir.is_symlink() or not results_dir.is_dir():
                            continue
                        for record_dir in results_dir.iterdir():
                            if not record_dir.is_dir() or record_dir.is_symlink():
                                continue
                            metadata = self._read_json(record_dir / "manifest.json")
                            if metadata.get("owner") == "robodojo_go" or metadata.get("schema_version") == "v1":
                                owned.append((batch_dir.name, record_dir.name))
                for batch_id, result_id in owned:
                    self.delete_record(batch_id, result_id)
                    removed += 1
                video_root = self.history.video_root
                if video_root and video_root.is_dir():
                    for video_manifest in (*video_root.glob("*/*/*/manifest.json"),
                                           *video_root.glob("benchmarks/*/*/*/*/*/manifest.json")):
                        if self._read_json(video_manifest).get("owner") != "robodojo_go":
                            continue
                        directory = video_manifest.parent
                        if directory.is_symlink():
                            continue
                        try:
                            directory.resolve().relative_to(video_root.resolve())
                        except ValueError:
                            continue
                        if directory.is_dir():
                            shutil.rmtree(directory)
                            removed += 1
                self.history.invalidate()
                return removed
            self.root.mkdir(parents=True, exist_ok=True)
            for entry in self.root.iterdir():
                if entry.is_symlink() or entry.is_file():
                    entry.unlink()
                    removed += 1
                elif entry.is_dir():
                    shutil.rmtree(entry)
                    removed += 1
        return removed

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _write_json(path: Path, value: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)

    @staticmethod
    def _summary(value: dict[str, Any]) -> dict[str, Any]:
        return {**value, "artifacts": [artifact for artifact in value.get("artifacts", [])
                                       if artifact.get("kind") in {"video", "result", "log"}]}

    @staticmethod
    def _task_group(task_name: str, benchmark_id="robodojo", benchmark_version="legacy") -> str:
        try:
            return get_benchmark(benchmark_id, benchmark_version).tasks.get(task_name, {}).get("group", "open")
        except ValueError:
            return "open"  # Historical results need not retain a live registration.

    @staticmethod
    def _write_video_manifest(video_root: Path, relative: Path, *, identity: dict[str, Any],
                              task: str, group: str, artifact: dict[str, Any]) -> None:
        directory = (video_root / relative).parent
        manifest_path = directory / "manifest.json"
        current = ResultStore._read_json(manifest_path)
        camera = artifact["camera"]
        videos = [row for row in current.get("videos", [])
                  if isinstance(row, dict) and row.get("camera") != camera]
        videos.append({"camera": camera, "filename": artifact["filename"],
                       "sha256": artifact["sha256"]})
        current.update({
            **benchmark_identity(identity),
            "run_id": identity.get("simulation_run_id"),
            "simulation_run_id": identity.get("simulation_run_id"),
            "robodojo_run_id": identity.get("simulation_run_id"),
            "batch_id": identity.get("batch_id"),
            "item_id": identity.get("item_id"),
            "execution_id": identity.get("execution_id"),
            "owner": "robodojo_go",
            "group": group,
            "task": task,
            "record": identity.get("simulation_run_id"),
            "videos": videos,
        })
        ResultStore._write_json(manifest_path, current)

    def _public(self, manifest: dict[str, Any], directory: Path) -> dict[str, Any]:
        value = dict(manifest)
        identity = value.get("identity") or {}
        namespace = benchmark_identity(identity)
        value.update(namespace)
        value["identity"] = {**identity, **namespace}
        run_id = identity.get("simulation_run_id")
        agent = self._record_steps(value) if run_id else None
        if self.history and run_id:
            value["result"] = self.history.with_provider_error(identity.get("batch_id"), identity, value.get("result"))
            if agent:
                value["agent_result_dir"] = agent.relative_to(self.history.agent_results_root).as_posix()
        public_artifacts = []
        for artifact in value.get("artifacts", []):
            filename = artifact.get("filename")
            if not filename:
                continue
            root = self.history.video_root if artifact.get("kind") == "video" and self.history else directory
            path = (root / artifact.get("relative_path", filename)).resolve()
            try:
                path.relative_to(root.resolve())
            except ValueError:
                path = directory / filename
            public_artifacts.append({**artifact, "storage_path": str(path)})
        value["artifacts"] = public_artifacts
        runtime = ResultStore._read_json(directory / "batch_runtime.json")
        if not value.get("started_at"):
            value["started_at"] = runtime.get("episode_started_at")
        if value.get("duration_seconds") is None:
            value["duration_seconds"] = runtime.get("episode_duration_seconds")
        return {**value, "record_path": str(directory)}
