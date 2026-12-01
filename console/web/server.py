"""Same-origin web API that keeps internal service credentials server-side."""
from __future__ import annotations

import json
import os
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from zipfile import BadZipFile
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from core.task_catalog import TASK_NAMES, official_standard_episode_count, official_standard_plan, task_catalog
from policy_xpolicylab.src.catalog import discover_packages
from result_store import ResultStore, ResultStoreError
from result_store.command_archive import CommandArchive
from result_store.store import archive_path
from result_store.command_history import result_commands, simulation_run


ROOT = Path(__file__).resolve().parent
_BATCH_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_ITEM_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_POLICY_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


class WebHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, *, scheduler_url: str, scheduler_token: str,
                 policy_url: str, policy_token: str):
        self.archive_stop = Event()
        super().__init__(address, _Handler)
        self.scheduler_url = scheduler_url.rstrip("/")
        self.scheduler_token = scheduler_token
        self.policy_url = policy_url.rstrip("/")
        self.policy_token = policy_token
        results_root = os.getenv("BATCH_RESULTS_ROOT", str(ROOT.parent / "var/results"))
        self.result_store = ResultStore(
            results_root,
            max_artifact_bytes=int(os.getenv("RESULT_ARTIFACT_MAX_BYTES", str(16 * 1024**3))),
            history_root=os.getenv("RESULT_HISTORY_ROOT") or results_root,
            video_root=os.getenv("VIDEO_STORAGE_DIR") or None,
            agent_results_root=os.getenv("AGENT_RESULTS_ROOT") or ROOT.parent / "results",
        )
        archive_root = CommandArchive.configured_root(self.result_store)
        self.command_archive = CommandArchive(archive_root, self.result_store)
        Thread(target=self._collect_commands, name="command-archive", daemon=True).start()

    def _collect_commands(self):
        # Policy step counts and simulator uploads can arrive in either order.
        while not self.archive_stop.is_set():
            for path in archive_path(self.result_store.root).glob("*/results/*/command_frames-*.pending"):
                if self.archive_stop.is_set():
                    return
                try:
                    self.command_archive.import_frames(path)
                    path.with_suffix(".done").touch()
                    path.unlink(missing_ok=True)
                except (ValueError, KeyError, TypeError, OSError, BadZipFile, RuntimeError, EOFError) as exc:
                    print(f"[command-archive] {path.parent.name}: {exc}", flush=True)
            self.archive_stop.wait(5)

    def server_close(self):
        self.archive_stop.set()
        super().server_close()


class _Handler(BaseHTTPRequestHandler):
    server: WebHTTPServer
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path)
        if path.path == "/api/command-snapshots/history":
            self._json(200, {"jobs": self.server.command_archive.history()})
            return
        match = re.fullmatch(r"/api/command-snapshots/(jobs|archive)/([a-f0-9]{32})(/state)?", path.path)
        if match:
            self._command_job(match[2], bool(match[3]), archive_only=match[1] == "archive")
            return
        match = re.fullmatch(r"/api/command-snapshots/results/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", path.path)
        if match:
            batch, record_id = match.groups()
            try:
                run = simulation_run(self.server.result_store, batch, record_id)
            except ResultStoreError as exc:
                if exc.status != 404:
                    self._json(exc.status, {"error": {"message": str(exc)}})
                    return
                run = record_id  # The archived command may outlive its task record.
            try:
                directory = self.server.result_store.record_dir(batch, run)
            except ResultStoreError as exc:
                self._json(400, {"error": {"message": str(exc)}})
                return
            try:
                data = result_commands(self.server.result_store, batch, run)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                data = {"commands": [], "reason": str(exc)}
            commands = {cmd["cell"]: cmd for cmd in data["commands"]}
            for row in self.server.command_archive.history():
                if (row["batch"], row["run"]) == (batch, run):
                    commands.setdefault(row["cell"], {**row["command"], "archive_only": True})
            data["commands"] = [commands[cell] for cell in sorted(commands)]
            data["simulation_run_id"] = run
            data["capture_pending"] = any(archive_path(directory).glob("command_frames-*.pending"))
            self._json(200, data)
            return
        if path.path == "/api/health":
            scheduler = self._upstream("scheduler", "GET", "/health")
            policy = self._upstream("policy", "GET", "/v1/policies")
            ok = scheduler[0] == 200 and policy[0] == 200
            self._json(200 if ok else 503, {
                "status": "ok" if ok else "degraded",
                "scheduler": self._health_status(scheduler),
                "policy_access": self._health_status(policy),
            })
            return
        if path.path == "/api/nodes":
            self._proxy("scheduler", "GET", "/v1/nodes")
            return
        if path.path == "/api/workstation-pool":
            self._proxy("scheduler", "GET", "/v1/workstation-pool")
            return
        if path.path == "/api/policies":
            self._list_policies()
            return
        if path.path == "/api/policy-resources":
            self._proxy("policy", "GET", "/v1/resources")
            return
        if path.path == "/api/policy-catalog":
            self._json(200, {"packages": discover_packages(force="refresh=1" in path.query)})
            return
        if path.path == "/api/tasks":
            self._json(200, {
                "groups": task_catalog(),
                "canonical_count": len(TASK_NAMES),
                "official_standard": {
                    "task_plan": official_standard_plan(),
                    "episode_count": official_standard_episode_count(),
                },
            })
            return
        if path.path == "/api/results":
            self._proxy("scheduler", "GET", f"/v1/results?{path.query or 'limit=500'}")
            return
        if path.path == "/api/agent-result-directories":
            self._proxy("scheduler", "GET", "/v1/agent-result-directories")
            return
        if path.path == "/api/batches":
            limit = urlsplit(self.path).query
            suffix = f"?{limit}" if limit else ""
            self._proxy("scheduler", "GET", f"/v1/batches{suffix}")
            return
        parts = [part for part in path.path.split("/") if part]
        if (len(parts) == 5 and parts[:2] == ["api", "results"] and
                _BATCH_ID.fullmatch(parts[2]) and _ITEM_ID.fullmatch(parts[3]) and parts[4] == "replay"):
            self._proxy("scheduler", "GET", f"/v1/results/{parts[2]}/{parts[3]}/replay")
            return
        if (len(parts) == 6 and parts[:2] == ["api", "results"] and
                _BATCH_ID.fullmatch(parts[2]) and _ITEM_ID.fullmatch(parts[3]) and
                parts[4] == "frames" and parts[5].isdigit()):
            self._proxy("scheduler", "GET", f"/v1/results/{parts[2]}/{parts[3]}/frames/{parts[5]}")
            return
        if (len(parts) == 6 and parts[:2] == ["api", "results"] and
                _BATCH_ID.fullmatch(parts[2]) and _ITEM_ID.fullmatch(parts[3]) and parts[4] == "artifacts"):
            self._proxy_artifact(f"/v1/results/{parts[2]}/{parts[3]}/artifacts/{parts[5]}")
            return
        if (len(parts) == 4 and parts[:2] == ["api", "results"] and
                _BATCH_ID.fullmatch(parts[2]) and _ITEM_ID.fullmatch(parts[3])):
            self._proxy("scheduler", "GET", f"/v1/results/{parts[2]}/{parts[3]}")
            return
        if len(parts) == 3 and parts[:2] == ["api", "batches"] and _BATCH_ID.fullmatch(parts[2]):
            self._proxy("scheduler", "GET", f"/v1/batches/{parts[2]}")
            return
        if (len(parts) == 4 and parts[:2] == ["api", "batches"] and
                _BATCH_ID.fullmatch(parts[2]) and parts[3] == "status"):
            self._proxy("scheduler", "GET", f"/v1/batches/{parts[2]}/status")
            return
        if (len(parts) == 4 and parts[:2] == ["api", "batches"] and
                _BATCH_ID.fullmatch(parts[2]) and parts[3] == "results"):
            self._proxy("scheduler", "GET", f"/v1/batches/{parts[2]}/results")
            return
        if (len(parts) == 4 and parts[:2] == ["api", "batches"] and
                _BATCH_ID.fullmatch(parts[2]) and parts[3] == "metrics"):
            self._batch_metrics(parts[2])
            return
        self._serve_static(path.path)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        parts = [part for part in parsed.path.split("/") if part]
        try:
            body = self._read_json()
        except ValueError as exc:
            self._json(400, {"error": {"code": "invalid_json", "message": str(exc)}})
            return
        if parts == ["api", "command-snapshots", "batches"]:
            self._proxy("scheduler", "POST", "/v1/snapshot-batches", body)
            return
        if parts[:2] == ["api", "command-snapshots"] and parts[2:] in (["jobs"], ["scheduled-jobs"]):
            if "result_id" in body:
                try:
                    if type(body.get("cell")) is not int:
                        raise ValueError("命令编号无效")
                    run = simulation_run(self.server.result_store, body["batch_id"], body["result_id"])
                    snapshot = result_commands(self.server.result_store, body["batch_id"], run, body["cell"])
                    body = {"mode": "replay", "snapshot": snapshot}
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    self._json(400, {"error": {"message": str(exc)}})
                    return
            elif isinstance(body.get("saved_job"), str):
                entry = self.server.command_archive.entry(body["saved_job"])
                if entry:
                    file, _ = entry
                    try:
                        state = json.loads(file.read_bytes())["state"]
                    except (ValueError, OSError) as exc:
                        self._json(500, {"error": {"message": str(exc)}})
                        return
                    body = {"snapshot": state, "mode": body.get("mode")}
                else:
                    job = body["saved_job"]
                    if not re.fullmatch("[0-9a-f]{32}", job):
                        self._json(400, {"error": {"message": "无效的恢复任务编号"}})
                        return
                    status, state, error = self._upstream("scheduler", "GET", f"/v1/snapshot-jobs/{job}/state")
                    if status != 200:
                        self._json(status or 503, state or {"error": {"message": error}})
                        return
                    body = {"snapshot": state, "mode": body.get("mode")}
            self._proxy("scheduler", "POST", "/v1/snapshot-jobs", body)
            return
        if parts == ["api", "records", "clear"]:
            self._proxy("scheduler", "POST", "/v1/records/clear", body)
            return
        if parts == ["api", "workstation-pool"]:
            self._proxy("scheduler", "POST", "/v1/workstation-pool", body)
            return
        if parts == ["api", "batches"]:
            policy_id = body.get("policy_id")
            if policy_id and not self._prepare_batch_policy(policy_id):
                return
            self._proxy("scheduler", "POST", "/v1/batches", body)
            return
        if len(parts) == 4 and parts[:2] == ["api", "batches"] and _BATCH_ID.fullmatch(parts[2]):
            actions = {"start", "stop", "resume", "restart"}
            if parts[3] in actions:
                if parts[3] in {"start", "resume", "restart"}:
                    batch_status, batch, batch_error = self._upstream(
                        "scheduler", "GET", f"/v1/batches/{parts[2]}",
                    )
                    existing_policy = batch.get("policy_id") if batch_status == 200 and batch else None
                    requested_policy = body.get("policy_id")
                    if existing_policy and requested_policy and existing_policy != requested_policy:
                        self._proxy("scheduler", "POST", f"/v1/batches/{parts[2]}/{parts[3]}", body)
                        return
                    policy_id = requested_policy or existing_policy
                    if policy_id and not self._prepare_batch_policy(policy_id):
                        return
                self._proxy("scheduler", "POST", f"/v1/batches/{parts[2]}/{parts[3]}", body)
                return
        if (len(parts) == 6 and parts[:2] == ["api", "batches"] and
                _BATCH_ID.fullmatch(parts[2]) and parts[3] == "items" and
                _ITEM_ID.fullmatch(parts[4]) and parts[5] == "retry"):
            self._proxy("scheduler", "POST", f"/v1/batches/{parts[2]}/items/{parts[4]}/retry", body)
            return
        if (len(parts) == 4 and parts[:2] == ["api", "batches"] and
                _BATCH_ID.fullmatch(parts[2]) and parts[3] == "assignments"):
            self._proxy("scheduler", "POST", f"/v1/batches/{parts[2]}/assignments", body)
            return
        if parts == ["api", "policies"]:
            self._register_policy(body)
            return
        self._json(404, {"error": {"code": "not_found", "message": "unknown endpoint"}})

    def do_PUT(self) -> None:  # noqa: N802
        self._json(405, {"error": {"code": "method_not_allowed", "message": "artifact uploads are not available from the browser API"}})

    def do_DELETE(self) -> None:  # noqa: N802
        parts = [part for part in urlsplit(self.path).path.split("/") if part]
        if (len(parts) == 3 and parts[:2] == ["api", "batches"] and
                _BATCH_ID.fullmatch(parts[2])):
            self._proxy("scheduler", "DELETE", f"/v1/batches/{parts[2]}")
            return
        if (len(parts) == 4 and parts[:2] == ["api", "results"] and
                _BATCH_ID.fullmatch(parts[2]) and _ITEM_ID.fullmatch(parts[3])):
            self._proxy("scheduler", "DELETE", f"/v1/results/{parts[2]}/{parts[3]}")
            return
        self._json(404, {"error": {"code": "not_found", "message": "unknown endpoint"}})

    def _command_job(self, job, state, *, archive_only):
        archive = self.server.command_archive
        try:
            entry = archive.entry(job)
            if entry:
                data = json.loads(entry[0].read_bytes())["state" if state else "outcome"]
                if not state:
                    data["archived"] = True
                    data["source"] = entry[1]["source"]
                self._json(200, data)
                return
            if archive_only:
                self._json(404, {"error": {"message": "未找到该指令的归档版本"}})
                return
            self._proxy("scheduler", "GET", "/v1/snapshot-jobs/" + job + ("/state" if state else ""))
        except (ValueError, KeyError, OSError) as exc:
            self._json(503, {"error": {"message": "读取或归档指令快照失败：" + str(exc)}})

    def _list_policies(self) -> None:
        scheduler_status, scheduler_payload, scheduler_error = self._upstream("scheduler", "GET", "/v1/policies")
        policy_status, policy_payload, policy_error = self._upstream("policy", "GET", "/v1/policies")
        if scheduler_status != 200 and policy_status != 200:
            self._json(503, {"error": {"code": "upstream_unavailable", "message": scheduler_error or policy_error}})
            return
        if scheduler_status == 200 and policy_status == 200:
            access_ids = {
                item.get("policy", {}).get("policy_id")
                for item in (policy_payload or {}).get("policies", [])
            }
            for item in (scheduler_payload or {}).get("policies", []):
                policy_id = item.get("policy_id")
                if item.get("state") == "ready" and policy_id not in access_ids:
                    self._recover_policy_access(policy_id)
            policy_status, policy_payload, policy_error = self._upstream("policy", "GET", "/v1/policies")
        scheduler_entries = {
            item.get("policy_id"): item for item in (scheduler_payload or {}).get("policies", [])
        }
        access_entries = {
            item.get("policy", {}).get("policy_id"): item
            for item in (policy_payload or {}).get("policies", [])
        }
        for policy_id, access_entry in access_entries.items():
            capacity = access_entry.get("max_instances_per_gpu")
            if isinstance(capacity, int) and not isinstance(capacity, bool):
                self._upstream("scheduler", "POST", "/v1/policies", {
                    "policy_id": policy_id, "ready": True, "max_instances_per_gpu": capacity,
                })
        rows = []
        for policy_id in sorted(set(scheduler_entries) | set(access_entries)):
            scheduler_entry = scheduler_entries.get(policy_id, {})
            access_entry = access_entries.get(policy_id, {})
            definition = access_entry.get("policy", {})
            instances = access_entry.get("instances", [])
            rows.append({
                "policy_id": policy_id,
                "policy_name": definition.get("policy_name", policy_id),
                "entrypoint": definition.get("entrypoint", ""),
                "config_ref": definition.get("config_ref", ""),
                "environment_ref": definition.get("environment_ref"),
                "scheduler_state": scheduler_entry.get("state", "unregistered"),
                "access_registered": bool(definition),
                "instances": instances,
                "updated_at": scheduler_entry.get("updated_at"),
            })
        self._json(200, {
            "policies": rows,
            "upstream_status": {"scheduler": scheduler_status, "policy_access": policy_status},
        })

    def _recover_policy_access(self, policy_id: Any) -> tuple[bool, str | None]:
        if not isinstance(policy_id, str) or not _POLICY_ID.fullmatch(policy_id):
            return False, "policy_id 无效"
        scheduler_status, scheduler_payload, scheduler_error = self._upstream(
            "scheduler", "GET", "/v1/policies",
        )
        if scheduler_status != 200:
            return False, scheduler_error or "无法读取调度器策略状态"
        scheduler_entry = next(
            (item for item in (scheduler_payload or {}).get("policies", [])
             if item.get("policy_id") == policy_id),
            None,
        )
        if not scheduler_entry or scheduler_entry.get("state") != "ready":
            return False, f"调度器未将策略标记为就绪: {policy_id}"

        access_status, access_payload, access_error = self._upstream(
            "policy", "GET", "/v1/policies",
        )
        if access_status != 200:
            return False, access_error or "无法读取策略接入层状态"
        if any(
            item.get("policy", {}).get("policy_id") == policy_id
            for item in (access_payload or {}).get("policies", [])
        ):
            return True, None

        package = next(
            (item for item in discover_packages()
             if item.get("policy_id") == policy_id and item.get("available")),
            None,
        )
        if package is None:
            return False, f"策略接入层未登记，且本地策略包不存在或检查未通过: {policy_id}"
        definition = {
            "policy_id": policy_id,
            "policy_name": package.get("policy_name", policy_id),
            "entrypoint": package.get("entrypoint", ""),
            "config_ref": f"package:{policy_id}",
            "interface_name": package.get("interface_name", "xpolicylab.robodojo"),
            "interface_version": package.get("interface_version", "v1"),
        }
        status, payload, error = self._upstream("policy", "POST", "/v1/policies", definition)
        if status < 200 or status >= 300:
            message = (payload or {}).get("error", {}).get("message") if payload else None
            reason = message or error or f"HTTP {status}"
            print(f"[web-api] policy_access_recovery_failed policy_id={policy_id} reason={reason}", flush=True)
            return False, f"策略接入层恢复登记失败: {reason}"
        print(f"[web-api] policy_access_recovered policy_id={policy_id}", flush=True)
        return True, None

    def _register_policy(self, body: dict[str, Any]) -> None:
        policy_id = body.get("policy_id")
        if not isinstance(policy_id, str) or not _POLICY_ID.fullmatch(policy_id):
            self._json(400, {"error": {"code": "invalid_policy", "message": "policy_id is required and must be a safe identifier"}})
            return
        existing_status, existing_payload, existing_error = self._upstream("policy", "GET", "/v1/policies")
        existing = next((item for item in (existing_payload or {}).get("policies", [])
                         if item.get("policy", {}).get("policy_id") == policy_id), None)
        if existing:
            existing_definition = existing.get("policy", {})
            for key in ("policy_name", "entrypoint", "config_ref", "interface_name", "interface_version"):
                if body.get(key, "") != existing_definition.get(key, ""):
                    self._json(409, {"error": {"code": "policy_conflict", "message": f"registered policy differs in {key}"}})
                    return
            payload = {"policy": existing_definition, "already_registered": True}
        else:
            status, payload, error = self._upstream("policy", "POST", "/v1/policies", body)
            if status < 200 or status >= 300:
                self._json(status, payload or {"error": {"code": "policy_registration_failed", "message": error}})
                return
        synced, sync_error = self._sync_policy_capacity(policy_id)
        scheduler_status, scheduler_payload, scheduler_error = (
            (200, {"policy_id": policy_id, "state": "ready"}, None)
            if synced else (503, {}, sync_error)
        )
        if scheduler_status >= 400 and scheduler_status != 0:
            scheduler_policies_status, scheduler_policies, _ = self._upstream("scheduler", "GET", "/v1/policies")
            synchronized = any(
                item.get("policy_id") == policy_id and item.get("state") == "ready"
                for item in (scheduler_policies or {}).get("policies", [])
            ) if scheduler_policies_status == 200 else False
            if synchronized:
                scheduler_status, scheduler_payload, scheduler_error = 200, {"policy_id": policy_id, "state": "ready"}, None
        if scheduler_status < 200 or scheduler_status >= 300:
            self._json(502, {
                "error": {
                    "code": "policy_sync_failed",
                    "message": "策略接入层已登记，但调度器同步失败；刷新后可检查状态并重试同步。",
                    "details": scheduler_payload or scheduler_error,
                },
                "policy": payload,
            })
            return
        self._json(201, {"policy": payload, "scheduler": scheduler_payload})

    def _sync_policy_capacity(self, policy_id: str) -> tuple[bool, str | None]:
        status, payload, error = self._upstream("policy", "GET", "/v1/policies")
        if status != 200:
            return False, error or "策略接入层不可用"
        entry = next((item for item in (payload or {}).get("policies", [])
                      if item.get("policy", {}).get("policy_id") == policy_id), None)
        capacity = entry.get("max_instances_per_gpu") if entry else None
        if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= 30:
            return False, f"策略接入层未提供有效的每 GPU 实例上限: {policy_id}"
        status, result, error = self._upstream("scheduler", "POST", "/v1/policies", {
            "policy_id": policy_id, "ready": True, "max_instances_per_gpu": capacity,
        })
        if status < 200 or status >= 300:
            return False, error or str((result or {}).get("error", {}).get("message") or f"HTTP {status}")
        return True, None

    def _prepare_batch_policy(self, policy_id: str) -> bool:
        recovered, recovery_error = self._recover_policy_access(policy_id)
        if not recovered:
            self._json(409, {
                "error": {
                    "code": "policy_access_unavailable",
                    "message": recovery_error or f"策略接入层尚未登记: {policy_id}",
                },
            })
            return False
        synced, capacity_error = self._sync_policy_capacity(policy_id)
        if not synced:
            self._json(503, {
                "error": {
                    "code": "policy_capacity_unavailable",
                    "message": capacity_error or "无法读取策略端并发上限",
                },
            })
            return False
        return True

    def _proxy(self, service: str, method: str, path: str, body: dict[str, Any] | None = None) -> None:
        status, payload, error = self._upstream(service, method, path, body)
        if status == 0:
            self._json(503, {"error": {"code": "upstream_unavailable", "message": error or f"{service} unavailable"}})
            return
        self._json(status, payload or {})

    def _batch_metrics(self, batch_id: str) -> None:
        path = f"/v1/batches/{batch_id}/metrics"
        status, payload, error = self._upstream("scheduler", "GET", path)
        if status == 200:
            self._json(200, payload or {})
            return
        if status != 404:
            self._json(status or 503, payload or {
                "error": {"code": "upstream_unavailable", "message": error or "scheduler unavailable"},
            })
            return

        batch_status, batch, batch_error = self._upstream(
            "scheduler", "GET", f"/v1/batches/{batch_id}",
        )
        if batch_status != 200 or not batch:
            self._json(batch_status or 503, batch or {
                "error": {"code": "upstream_unavailable", "message": batch_error or "scheduler unavailable"},
            })
            return
        try:
            self._json(200, self.server.result_store.batch_metrics(batch_id, batch))
        except ResultStoreError as exc:
            self._json(exc.status, {"error": {"code": exc.code, "message": str(exc)}})

    def _proxy_artifact(self, path: str) -> None:
        headers = {"Authorization": f"Bearer {self.server.scheduler_token}"}
        byte_range = self.headers.get("Range")
        if byte_range:
            headers["Range"] = byte_range
        request = Request(self.server.scheduler_url + path, headers=headers)
        try:
            response = urlopen(request, timeout=30)
        except HTTPError as exc:
            raw = exc.read()
            try:
                payload = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                payload = {"error": {"code": "artifact_unavailable", "message": raw.decode("utf-8", "replace")[:500]}}
            self._json(exc.code, payload)
            return
        except (URLError, TimeoutError, OSError) as exc:
            self._json(503, {"error": {"code": "upstream_unavailable", "message": str(exc)}})
            return
        with response:
            self.send_response(response.status)
            for name in ("Content-Type", "Content-Length", "Content-Range", "Accept-Ranges", "Content-Disposition"):
                value = response.headers.get(name)
                if value:
                    self.send_header(name, value)
            self.end_headers()
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def _upstream(self, service: str, method: str, path: str,
                  body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any] | None, str | None]:
        if service == "scheduler":
            base, token = self.server.scheduler_url, self.server.scheduler_token
        else:
            base, token = self.server.policy_url, self.server.policy_token
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(base + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=8 if method == "GET" else 30) as response:
                raw = response.read()
                payload = json.loads(raw) if raw else {}
                return response.status, payload, None
        except HTTPError as exc:
            raw = exc.read()
            try:
                payload = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                payload = {"error": {"code": "upstream_error", "message": raw.decode("utf-8", "replace")[:500]}}
            return exc.code, payload, None
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            return 0, None, str(exc)

    @staticmethod
    def _health_status(result: tuple[int, dict[str, Any] | None, str | None]) -> dict[str, Any]:
        status, payload, error = result
        return {"ok": 200 <= status < 300, "status_code": status or None, "error": error}

    def _read_json(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        limit = 96 if urlsplit(self.path).path in {
            "/api/command-snapshots/jobs", "/api/command-snapshots/scheduled-jobs"
        } else 1
        if not 0 <= length <= limit * 1024 * 1024:
            raise ValueError(f"request body exceeds {limit} MiB")
        try:
            value = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(str(exc)) from exc
        if not isinstance(value, dict):
            raise ValueError("request body must be an object")
        return value

    def _serve_static(self, path: str) -> None:
        relative = "index.html" if path in {"", "/"} else path.lstrip("/")
        candidate = (ROOT / relative).resolve()
        try:
            candidate.relative_to(ROOT.resolve())
        except ValueError:
            self._json(404, {"error": {"code": "not_found", "message": "not found"}})
            return
        if not candidate.is_file():
            self._json(404, {"error": {"code": "not_found", "message": "not found"}})
            return
        content_types = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
        }
        content_type = content_types.get(candidate.suffix, "application/octet-stream")
        data = candidate.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if candidate.suffix in {".html", ".js"}:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep request logging useful without ever logging credentials or bodies.
        print(f"[web-api] {self.address_string()} {format % args}", flush=True)


def create_http_server(host: str, port: int, *, scheduler_url: str, scheduler_token: str,
                       policy_url: str, policy_token: str) -> WebHTTPServer:
    if not scheduler_token or not policy_token:
        raise ValueError("SCHEDULER_TOKEN and POLICY_ACCESS_TOKEN are required")
    return WebHTTPServer(
        (host, port), scheduler_url=scheduler_url, scheduler_token=scheduler_token,
        policy_url=policy_url, policy_token=policy_token,
    )


def main() -> None:
    scheduler_port = os.getenv("SCHEDULER_PORT", "25560")
    policy_port = os.getenv("POLICY_ACCESS_PORT", "25551")
    server = create_http_server(
        os.getenv("WEB_HOST", "0.0.0.0"), int(os.getenv("WEB_PORT", "25541")),
        scheduler_url=os.getenv("SCHEDULER_URL", f"http://127.0.0.1:{scheduler_port}"),
        scheduler_token=os.getenv("SCHEDULER_TOKEN", ""),
        policy_url=os.getenv("POLICY_ACCESS_URL", f"http://127.0.0.1:{policy_port}"),
        policy_token=os.getenv("POLICY_ACCESS_TOKEN", ""),
    )
    print(f"RoboDojoGo web listening on http://{server.server_address[0]}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
