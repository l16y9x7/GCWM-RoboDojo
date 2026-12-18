"""Same-origin web API that keeps internal service credentials server-side."""
from __future__ import annotations

import gzip
import hmac
import http.client
import json
import os
import re
import shutil
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.request import Request, urlopen

from core.task_catalog import OFFICIAL_TASK_NAMES, TASK_NAMES, official_standard_episode_count, official_standard_plan, task_catalog
from core.benchmark_registry import benchmarks, get_benchmark
from policy_xpolicylab.src.catalog import discover_packages
from result_store import ResultStore, ResultStoreError
from result_store.command_history import result_commands
from result_store.history import contained, read_json


ROOT = Path(__file__).resolve().parent
_BATCH_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_ITEM_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_POLICY_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def _pick(row, names):
    return {key: row[key] for key in names.split() if key in row}


def _verdict(result):
    if not isinstance(result, dict):
        return result
    compact = _pick(result, "state success score source error")
    if isinstance(compact.get("error"), dict):
        compact["error"] = _pick(compact["error"], "type code message")
    return compact


def _summary(payload):
    """Project public list rows only. Older schedulers ignore the summary query."""
    if "batches" in payload:
        fields = "batch_id name benchmark_id benchmark_version policy_id allocation_mode state created_at updated_at item_counts"
        return {**payload, "batches": [_pick(row, fields) for row in payload["batches"]]}
    if "results" in payload:
        rows = []
        for row in payload["results"]:
            short = _pick(row, "identity result_id task_name seed layout_id finished_at updated_at created_at "
                               "sim_step sim_step_source step_limit step_limit_source python_calls python_call_limit "
                               "python_budget_exhausted policy_id policy_code simulation_status video_status")
            short["result"] = _verdict(row.get("result"))
            short["artifacts"] = [_pick(a, "filename kind") for a in row.get("artifacts") or []]
            rows.append(short)
        return {**payload, "results": rows}
    if "items" in payload:
        # The selected batch needs per-run grades and version tags, not diagnostic bodies.
        for item in payload["items"]:
            item["result"] = _verdict(item.get("result"))
            item["attempts"] = [_pick(a, "attempt_number policy_code") for a in item.get("attempts") or []]
        return {k: v for k, v in payload.items() if k not in ("task_plan", "assignment_requests")}
    return payload


def _accepts_gzip(header):
    for entry in header.lower().split(","):
        coding, *params = entry.strip().split(";")
        if coding.strip() != "gzip":
            continue
        for param in params:
            key, _, value = param.partition("=")
            if key.strip() == "q":
                try:
                    return 0 < float(value) <= 1
                except ValueError:
                    return False
        return True
    return False


class WebHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, *, scheduler_url: str, scheduler_token: str,
                 policy_url: str, policy_token: str):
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


class _Handler(BaseHTTPRequestHandler):
    server: WebHTTPServer
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path)
        if path.path.startswith("/_node/"):
            self._proxy_node_scheduler(
                "GET", path.path.removeprefix("/_node") + (f"?{path.query}" if path.query else ""),
            )
            return
        if path.path == "/api/command-snapshots/history":
            self._proxy("replay", "GET", "/history")
            return
        if path.path == "/api/command-snapshots/inventory":
            self._proxy("replay", "GET", "/inventory")
            return
        if path.path == "/api/command-snapshots/source":
            self._proxy("replay", "GET", "/source?" + path.query)
            return
        if path.path == "/api/command-snapshots/catalog":
            self._proxy("replay", "GET", "/catalog?" + path.query)
            return
        match = re.fullmatch(r"/api/command-snapshots/jobs/([a-f0-9]{32})(/state)?", path.path)
        if match:
            self._proxy("replay", "GET", "/jobs/" + match[1] + (match[2] or ""))
            return
        match = re.fullmatch(r"/api/command-snapshots/results/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", path.path)
        if match:
            try:
                self._json(200, result_commands(self.server.result_store, *match.groups()))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self._json(200, {"commands": [], "reason": str(exc)})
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
            packages = discover_packages(force="refresh=1" in path.query)
            self._json(200, {
                "packages": [
                    {key: value for key, value in package.items() if key != "max_instances"}
                    for package in packages
                ],
            })
            return
        if path.path in {"/api/benchmarks", "/api/tasks"}:
            try:
                if path.path == "/api/benchmarks":
                    self._json(200, {"benchmarks": [
                        {**benchmark.identity, "name": benchmark.name,
                         "ready_task_count": sum(t["status"] == "ready" for t in benchmark.tasks.values()),
                         "draft_task_count": sum(t["status"] == "draft" for t in benchmark.tasks.values())}
                        for benchmark in benchmarks()
                    ]})
                    return
                query = parse_qs(path.query)
                benchmark = get_benchmark(query.get("benchmark_id", [None])[0], query.get("benchmark_version", [None])[0])
                document = {**benchmark.identity, "name": benchmark.name,
                            "groups": benchmark.groups(), "layouts": benchmark.layouts(),
                            "task_specs": [task for task in benchmark.tasks.values() if task["status"] == "ready"],
                            "canonical_count": len(OFFICIAL_TASK_NAMES) if benchmark.legacy else 0,
                            "available_count": sum(task["status"] == "ready" for task in benchmark.tasks.values())}
                if benchmark.legacy:
                    document["official_standard"] = {"task_plan": official_standard_plan(),
                                                       "episode_count": official_standard_episode_count()}
                self._json(200, document)
            except (ValueError, OSError) as exc:
                self._json(400, {"error": {"code": "invalid_benchmark", "message": str(exc)}})
            return
        if path.path == "/api/results":
            self._index(f"/v1/results?{path.query or 'limit=500'}", path.query)
            return
        if path.path == "/api/agent-result-directories":
            self._proxy("scheduler", "GET", "/v1/agent-result-directories")
            return
        if path.path == "/api/batches":
            limit = urlsplit(self.path).query
            suffix = f"?{limit}" if limit else ""
            self._index(f"/v1/batches{suffix}", path.query)
            return
        parts = [part for part in path.path.split("/") if part]
        if (len(parts) >= 5 and parts[:2] == ["api", "batches"] and parts[3] == "live-progress"
                and _BATCH_ID.fullmatch(parts[2]) and _ITEM_ID.fullmatch(parts[4])):
            batch_id, run = parts[2], parts[4]
            if len(parts) == 5:
                status, batch, error = self._upstream("scheduler", "GET", f"/v1/batches/{batch_id}")
                if status != 200:
                    self._json(status or 503, batch or {"error": {"message": error or "scheduler unavailable"}})
                    return
                item = next((row for row in batch.get("items", []) if row.get("simulation_run_id") == run), None)
                if not item:
                    self._json(404, {"error": {"message": "run not found in batch"}})
                    return
                store = self.server.result_store
                try:
                    query = parse_qs(path.query)
                    live = store.live_frames if query.get("view") == ["frames"] else store.live_replay
                    detail = live(batch_id, item, query.get("since", [""])[0])
                except FileNotFoundError:
                    # An agent can rename its output while the snapshot is being read.
                    self._json(503, {"error": {"message": "运行记录正在归档，请稍后刷新"}})
                    return
                manifest = read_json(store.record_dir(batch_id, run) / "manifest.json")
                detail["video_status"] = manifest.get("video_status")
                detail["registered"] = bool(manifest)
                self._json(200, detail)
                return
            if parts[5] == "images":
                self._live_image(batch_id, run, [unquote(component) for component in parts[6:]])
                return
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
            self._index(f"/v1/batches/{parts[2]}", path.query)
            return
        if (len(parts) == 4 and parts[:2] == ["api", "batches"] and
                _BATCH_ID.fullmatch(parts[2]) and parts[3] == "live-progress"):
            batch_id = parts[2]
            status, batch, error = self._upstream("scheduler", "GET", f"/v1/batches/{batch_id}")
            if status != 200:
                self._json(status or 503, batch or {"error": {"message": error or "scheduler unavailable"}})
                return
            items = self.server.result_store.history.live_items(batch_id, batch.get("items", []))
            self._json(200, {"batch_id": batch_id, "items": items})
            return
        if (len(parts) == 4 and parts[:2] == ["api", "batches"] and
                _BATCH_ID.fullmatch(parts[2]) and parts[3] == "status"):
            self._proxy("scheduler", "GET", f"/v1/batches/{parts[2]}/status")
            return
        if (len(parts) == 4 and parts[:2] == ["api", "batches"] and
                _BATCH_ID.fullmatch(parts[2]) and parts[3] == "results"):
            self._index(f"/v1/batches/{parts[2]}/results", path.query)
            return
        if (len(parts) == 4 and parts[:2] == ["api", "batches"] and
                _BATCH_ID.fullmatch(parts[2]) and parts[3] == "official-summary.zip"):
            self._proxy_artifact(f"/v1/batches/{parts[2]}/official-summary.zip", timeout=120)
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
        if parsed.path.startswith("/_node/"):
            self._proxy_node_scheduler(
                "POST", parsed.path.removeprefix("/_node") + (f"?{parsed.query}" if parsed.query else ""), body,
            )
            return
        if parts == ["api", "command-snapshots", "jobs"]:
            if "result_id" in body:
                try:
                    if type(body.get("cell")) is not int:
                        raise ValueError("命令编号无效")
                    snapshot = result_commands(self.server.result_store, body["batch_id"], body["result_id"], body["cell"])
                    body = {"mode": "replay", "snapshot": snapshot,
                            "origin": {"batch": body["batch_id"], "run": body["result_id"]}}
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    self._json(400, {"error": {"message": str(exc)}})
                    return
            self._proxy("replay", "POST", "/jobs", body)
            return
        if parts == ["api", "records", "clear"]:
            self._proxy("scheduler", "POST", "/v1/records/clear", body)
            return
        if parts == ["api", "workstation-pool"]:
            self._proxy("scheduler", "POST", "/v1/workstation-pool", body)
            return
        if parts == ["api", "workstation-pool", "profiles"]:
            self._proxy("scheduler", "POST", "/v1/workstation-pool/profiles", body)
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
        path = urlsplit(self.path)
        if path.path.startswith("/_node/"):
            self._proxy_node_upload(path.path.removeprefix("/_node") + (f"?{path.query}" if path.query else ""))
            return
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

    def _node_authorized(self) -> bool:
        expected = f"Bearer {self.server.scheduler_token}"
        supplied = self.headers.get("Authorization", "")
        if self.server.scheduler_token and hmac.compare_digest(supplied, expected):
            return True
        self._json(401, {"error": {"code": "unauthorized", "message": "invalid node API token"}})
        return False

    def _proxy_node_scheduler(self, method: str, path: str, body: dict[str, Any] | None = None) -> None:
        parsed = urlsplit(path)
        valid = (
            parsed.path == "/health"
            or parsed.path == "/v1/nodes"
            or re.fullmatch(
                r"/v1/nodes/[A-Za-z0-9_.-]+(?:/(?:commands|workstation-config|heartbeat|events))?",
                parsed.path,
            )
            or parsed.path == "/v1/results"
            or re.fullmatch(r"/v1/(?:results|videos)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/finalize", parsed.path)
        )
        if not valid:
            self._json(404, {"error": {"code": "not_found", "message": "unknown node API endpoint"}})
            return
        if not self._node_authorized():
            return
        status, payload, error = self._upstream("scheduler", method, path, body)
        if status:
            self._json(status, payload or {})
        else:
            self._json(503, {"error": {"code": "upstream_unavailable", "message": error or "scheduler unavailable"}})

    def _proxy_node_upload(self, path: str) -> None:
        parsed = urlsplit(path)
        valid = (
            re.fullmatch(
                r"/v1/results/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/artifacts/[A-Za-z0-9_.%~-]+",
                parsed.path,
            )
            or re.fullmatch(
                r"/v1/videos/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/(?:head|left_wrist|right_wrist)/[A-Za-z0-9_.%~-]+",
                parsed.path,
            )
        )
        if not valid:
            self._json(404, {"error": {"code": "not_found", "message": "unknown artifact upload endpoint"}})
            return
        if not self._node_authorized():
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
            if length < 0:
                raise ValueError("Content-Length is required")
            target = urlsplit(self.server.scheduler_url)
            connection_type = http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
            connection = connection_type(target.hostname, target.port, timeout=1800)
            try:
                headers = {
                    "Authorization": f"Bearer {self.server.scheduler_token}",
                    "Content-Length": str(length),
                    "Content-Type": self.headers.get("Content-Type", "application/octet-stream"),
                }
                for name in ("X-Artifact-Kind", "X-Artifact-Source-Name", "X-Video-Camera", "X-Video-Filename"):
                    value = self.headers.get(name)
                    if value:
                        headers[name] = value
                upstream_path = target.path.rstrip("/") + path
                connection.putrequest("PUT", upstream_path)
                for name, value in headers.items():
                    connection.putheader(name, value)
                connection.endheaders()
                remaining = length
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ConnectionError("client closed upload before Content-Length bytes were received")
                    connection.send(chunk)
                    remaining -= len(chunk)
                response = connection.getresponse()
                raw = response.read()
                self._json(response.status, json.loads(raw) if raw else {})
            finally:
                connection.close()
        except (OSError, ValueError, json.JSONDecodeError, http.client.HTTPException, ConnectionError) as exc:
            self.close_connection = True
            self._json(502, {"error": {"code": "artifact_proxy_failed", "message": str(exc)}})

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
        # A status refresh must not queue one 30-second write per policy when
        # the scheduler is unavailable, or rewrite every ready registration.
        if scheduler_status == 200:
            for policy_id in access_entries:
                if scheduler_entries.get(policy_id, {}).get("state") == "ready":
                    continue
                sync_status, _, _ = self._upstream("scheduler", "POST", "/v1/policies", {
                    "policy_id": policy_id, "ready": True,
                })
                if not 200 <= sync_status < 300:
                    break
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
        synced, sync_error = self._sync_policy_ready(policy_id)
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

    def _sync_policy_ready(self, policy_id: str) -> tuple[bool, str | None]:
        status, payload, error = self._upstream("policy", "GET", "/v1/policies")
        if status != 200:
            return False, error or "策略接入层不可用"
        entry = next((item for item in (payload or {}).get("policies", [])
                      if item.get("policy", {}).get("policy_id") == policy_id), None)
        if entry is None:
            return False, f"策略接入层尚未登记: {policy_id}"
        status, result, error = self._upstream("scheduler", "POST", "/v1/policies", {
            "policy_id": policy_id, "ready": True,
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
        synced, sync_error = self._sync_policy_ready(policy_id)
        if not synced:
            self._json(503, {
                "error": {
                    "code": "policy_sync_unavailable",
                    "message": sync_error or "无法同步策略就绪状态",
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

    def _index(self, path: str, query: str) -> None:
        if parse_qs(query).get("summary") != ["1"]:
            self._proxy("scheduler", "GET", path)
            return
        status, payload, error = self._upstream("scheduler", "GET", path)
        if status == 200:
            self._json(200, _summary(payload))
        else:
            self._json(status or 503, payload or {"error": {"message": error or "scheduler unavailable"}})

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

    def _proxy_artifact(self, path: str, *, timeout: int = 30) -> None:
        headers = {"Authorization": f"Bearer {self.server.scheduler_token}"}
        byte_range = self.headers.get("Range")
        if byte_range:
            headers["Range"] = byte_range
        request = Request(self.server.scheduler_url + path, headers=headers)
        try:
            response = urlopen(request, timeout=timeout)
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
        timeout = 8 if method == "GET" else 30
        if service == "replay":
            base = os.getenv("COMMAND_REPLAY_URL", "").rstrip("/")
            token = os.getenv("COMMAND_REPLAY_TOKEN")
            if not base or not token:
                return 0, None, "此控制台尚未连接独立仿真回放服务"
            timeout = 90
        elif service == "scheduler":
            base, token = self.server.scheduler_url, self.server.scheduler_token
            if method == "GET" and urlsplit(path).path.endswith("/commands"):
                # The scheduler can hold a command poll open for up to 30 seconds.
                timeout = 35
        else:
            base, token = self.server.policy_url, self.server.policy_token
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(base + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=timeout) as response:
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
        limit = 96 if urlsplit(self.path).path == "/api/command-snapshots/jobs" else 1
        if not 0 <= length <= limit * 1024 * 1024:
            raise ValueError(f"request body exceeds {limit} MiB")
        try:
            value = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(str(exc)) from exc
        if not isinstance(value, dict):
            raise ValueError("request body must be an object")
        return value

    def _live_image(self, batch_id, run, components):
        directory = self.server.result_store.history.live_directory(batch_id, run)
        if (directory and len(components) >= 2 and components[0] in {"steps", "card", "images"}
                and all(part not in {".", ".."} and re.fullmatch(r"[\w.-]+", part) for part in components)):
            path = directory.joinpath(*components)
            mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                    ".webp": "image/webp", ".gif": "image/gif"}.get(path.suffix.lower())
            if mime and contained(path, directory) and not path.is_symlink() and path.is_file():
                try:
                    with path.open("rb") as stream:
                        self.send_response(200)
                        self.send_header("Content-Type", mime)
                        self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                        self.send_header("Cache-Control", "private, max-age=60")
                        self.end_headers()
                        shutil.copyfileobj(stream, self.wfile)
                    return
                except (BrokenPipeError, ConnectionResetError):
                    return
                except FileNotFoundError:
                    pass
        self._json(404, {"error": {"message": "camera image unavailable"}})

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
        if candidate.suffix in content_types:
            data = self._compress(data)
        self.send_header("Content-Length", str(len(data)))
        if candidate.suffix in {".html", ".js"}:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _compress(self, data: bytes) -> bytes:
        if len(data) >= 1024:
            self.send_header("Vary", "Accept-Encoding")
            if _accepts_gzip(self.headers.get("Accept-Encoding", "")):
                self.send_header("Content-Encoding", "gzip")
                return gzip.compress(data, compresslevel=1)
        return data

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if status == 200 and self.command == "GET" and self.path.startswith("/api/"):
            encoded = self._compress(encoded)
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
    policy_port = os.getenv("POLICY_ACCESS_PORT", "25542")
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
