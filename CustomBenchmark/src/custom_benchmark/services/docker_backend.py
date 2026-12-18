"""Execute only this benchmark's image; no mounts into the previous project."""
from __future__ import annotations

import json
import hashlib
import logging
import math
import os
from pathlib import Path
import subprocess
import shutil
import time
import urllib.request
import urllib.parse
import uuid

from .result_publisher import ResultPublisher, result_files
from .runtime import safe_id
from .startup_gate import StartupGate
from .memory_guard import MemoryGuard
from .shared_docker import SharedDocker
from .beyond import IMAGE_ID, BeyondRelease, end_verdict, is_beyond, policy_link
from custom_benchmark.simulation.recording import save_json


PACKING_V2_SHA256 = "3b20788cd249893bccf8e9414cd6f5b7e08474dededd850826f44f63e7b47c48"
PACKING_DEST = "/opt/CustomBenchmark/src/custom_benchmark/tasks/memory_packing.py"


class DockerBackend:
    def __init__(self, config):
        self.config = config
        self.docker = ["docker", "-H", os.environ.get("CUSTOM_BENCHMARK_DOCKER_HOST", "unix:///run/robodojo-docker/docker.sock")]
        self.image = os.environ.get("CUSTOM_BENCHMARK_IMAGE", "custom-benchmark:0.1.0")
        self.packing_v2 = os.environ.get("CUSTOM_BENCHMARK_PACKING_V2", "0") == "1"
        if self.packing_v2:
            self.packing_mount()
        self.gpu_mode = os.environ.get("CUSTOM_BENCHMARK_GPU_MODE", "cdi")
        if self.gpu_mode not in {"cdi", "nvidia"}:
            raise ValueError("CUSTOM_BENCHMARK_GPU_MODE must be cdi or nvidia")
        self.assets = Path(os.environ.get("CUSTOM_BENCHMARK_ASSETS_ROOT", "/data2/skylar/custom-benchmark/assets/releases/custom10-v0.1.0/Assets"))
        dependencies = Path(os.environ.get("CUSTOM_BENCHMARK_DEPENDENCIES_ROOT", "/data2/skylar/custom-benchmark/runtime/dependencies/custom10-v0.1.0"))
        self.extensions, self.material_cache = dependencies / "extensions", dependencies / "material_cache"
        self.policy_url = os.environ.get("CUSTOM_BENCHMARK_POLICY_ACCESS_URL", "")
        self.policy_token = os.environ.get("CUSTOM_BENCHMARK_POLICY_ACCESS_TOKEN", "")
        self.result_url = os.environ.get("CUSTOM_BENCHMARK_RESULT_URL", "")
        self.result_token = os.environ.get("CUSTOM_BENCHMARK_RESULT_TOKEN", "")
        self.dependencies = dependencies
        mode = os.environ.get("CUSTOM_BENCHMARK_WORKER_MODE", "independent")
        if mode not in {"independent", "shared"}:
            raise ValueError("CUSTOM_BENCHMARK_WORKER_MODE must be independent or shared")
        self.shared = mode == "shared"
        self.memory_guard = MemoryGuard(self.docker, shared=self.shared)
        self.quarantined = {}
        self.residents = SharedDocker(self)
        self._readiness_cache = None
        beyond_root = os.environ.get("CUSTOM_BEYOND_ROOT")
        self.beyond = None
        if beyond_root:
            try:
                self.beyond = BeyondRelease(beyond_root, self.assets)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                logging.getLogger(__name__).exception("CustomBeyond verification failed, disabling this suite")
        self.startup_gate = StartupGate(
            int(os.environ.get("CUSTOM_BENCHMARK_STARTUP_CONCURRENCY", "2")),
            int(os.environ.get("CUSTOM_BENCHMARK_STARTUP_PER_GPU", "1")))
        self.camera_startup_timeout = float(os.environ.get("CUSTOM_BENCHMARK_CAMERA_STARTUP_TIMEOUT_S", "600"))
        self.startup_timeout = float(os.environ.get("CUSTOM_BENCHMARK_WORKER_STARTUP_TIMEOUT_S", "900"))
        if not (math.isfinite(self.camera_startup_timeout) and math.isfinite(self.startup_timeout)
                and 0 < self.camera_startup_timeout < self.startup_timeout < 4200):
            raise ValueError("Require 0 < camera startup timeout < worker startup timeout < 4200")

    def packing_mount(self):
        """Opt in for custom10 only. Keep the independently pinned X5 image intact."""
        if not self.packing_v2:
            return []
        path = Path(__file__).resolve().parents[1] / "tasks" / "memory_packing.py"
        if path.is_symlink() or "," in str(path) or hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest() != PACKING_V2_SHA256:
            raise ValueError("Invalid partition_pack_close_box.v2 scorer")
        return ["--mount", f"type=bind,src={path},dst={PACKING_DEST},readonly"]

    def ready(self):
        if (not self.assets.is_dir() or not self.extensions.is_dir() or not self.material_cache.is_dir()
                or not self.policy_url or not self.result_url):
            return False
        try:
            from .release_integrity import verify_release
            self.packing_mount()
            self._readiness_cache = verify_release(self.assets, self.dependencies, self._readiness_cache)
            result = subprocess.run(self.docker + ["image", "inspect", self.image], capture_output=True, timeout=10)
            if result.returncode:
                return False
            inspected = json.loads(result.stdout)[0]
            labels = inspected.get("Config", {}).get("Labels") or {}
            expected_id = os.environ.get("CUSTOM_BENCHMARK_IMAGE_ID")
            valid = (labels.get("org.custombenchmark.id") == "custom10"
                    and labels.get("org.custombenchmark.version") == "0.1.0"
                    and (not expected_id or inspected.get("Id") == expected_id))
            if valid:
                self.residents.watch_existing()
            return valid
        except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
            return False

    def beyond_ready(self):
        if self.beyond is None or os.environ.get("CUSTOM_BENCHMARK_IMAGE_ID") != IMAGE_ID:
            return False
        try:
            self.beyond.verify()
            return True
        except (OSError, ValueError):
            return False

    def _policy(self, path, body, timeout=180):
        req = urllib.request.Request(self.policy_url.rstrip("/") + path,
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.policy_token})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)

    def container_name(self, payload):
        if is_beyond(payload):
            return "custom-beyond-" + safe_id(payload["execution_id"])
        if self.shared:
            return self.residents.name(self.config.station_identity(payload)[0])
        return "custom10-" + payload["execution_id"]

    def retire_idle(self, gpu):
        return self.residents.retire_idle(str(gpu))

    def scene_layouts(self, gpu):
        return self.residents.layouts(str(gpu)) if self.shared else []

    def stop(self, payload):
        stopped = self._stop(payload)
        if stopped:
            permit = self.quarantined.pop(payload["execution_id"], None)
            if permit is not None:
                permit.release()
        return stopped

    def _stop(self, payload):
        if not is_beyond(payload) and self.residents.owns(payload):
            return self.residents.stop(payload)
        # Recovery must also work after changing modes.
        name = self.container_name(payload) if is_beyond(payload) else "custom10-" + payload["execution_id"]
        inspected = subprocess.run(self.docker + ["inspect", name], capture_output=True, text=True, timeout=15)
        if inspected.returncode:
            # A daemon failure must not masquerade as a confirmed release.
            return "No such object" in inspected.stderr or "No such container" in inspected.stderr
        container = json.loads(inspected.stdout)[0]
        if container["Config"].get("Labels", {}).get("custom-benchmark.execution") != payload["execution_id"]:
            return False
        if container["State"]["Running"]:
            result = subprocess.run(self.docker + ["stop", "--time", "15", name], capture_output=True, timeout=25)
            if result.returncode:
                return False
        inspected = subprocess.run(self.docker + ["inspect", name], capture_output=True, text=True, timeout=15)
        return ((inspected.returncode != 0 and ("No such object" in inspected.stderr or "No such container" in inspected.stderr))
                or (inspected.returncode == 0 and not json.loads(inspected.stdout)[0]["State"]["Running"]))

    def worker_stopped(self, payload):
        """Read-only confirmation used by recovery; it must never stop a live trial."""
        if not is_beyond(payload) and self.residents.owns(payload):
            return self.residents.stopped(payload)
        name = self.container_name(payload) if is_beyond(payload) else "custom10-" + payload["execution_id"]
        inspected = subprocess.run(self.docker + ["inspect", name], capture_output=True, text=True, timeout=15)
        if inspected.returncode:
            return "No such object" in inspected.stderr or "No such container" in inspected.stderr
        container = json.loads(inspected.stdout)[0]
        return (container["Config"].get("Labels", {}).get("custom-benchmark.execution") == payload["execution_id"]
                and not container["State"]["Running"])

    @staticmethod
    def journal_identity(payload):
        keys = {"batch_id", "item_id", "execution_id", "simulation_run_id", "node_id", "resource_pool_id",
                "workstation_id", "process_id", "gpu_id", "policy_id", "policy_instance_id", "policy_session_id",
                "config_version", "benchmark_id", "benchmark_version", "task_name", "seed", "layout_id",
                "gpu_index", "started_at", "finished_at", "duration_seconds"}
        return {key: value for key, value in payload.items() if key in keys}

    def close_session(self, run_dir, session_id, result):
        pending = run_dir / "session_cleanup_pending.json"
        if session_id.startswith("custom_beyond_session_"):
            result = end_verdict(result)
        try:
            self._policy("/v1/policy-sessions/" + urllib.parse.quote(session_id, safe="") + "/end",
                         {"result": result}, timeout=15)
        except Exception as exc:
            save_json(pending, {"policy_session_id": session_id, "status": "pending", "error": str(exc)[:2000]})
            return False
        save_json(run_dir / "session_cleanup.json", {"policy_session_id": session_id, "status": "complete"})
        pending.unlink(missing_ok=True)
        return True

    def publish_result(self, run_dir, payload, result, on_event):
        """Idempotent result/artifact delivery; partial API responses remain retryable."""
        pending = run_dir / "publication_pending.json"
        prior = json.loads(pending.read_text(encoding="utf-8")) if pending.exists() else {}
        journal = {"identity": self.journal_identity(payload), "status": "pending", "attempts": prior.get("attempts", 0) + 1,
                   "report_sha256": hashlib.sha256((run_dir / "result.json").read_bytes()).hexdigest()}
        save_json(pending, journal)
        publisher = ResultPublisher(self.result_url, self.result_token)
        try:
            registered = publisher.register(payload, result, str(run_dir / "result.json"))
            if registered.get("result_id") != payload["simulation_run_id"]:
                raise RuntimeError("Result store returned a different result identity")
            on_event("result_registered", {"result_id": registered["result_id"], "record_path": registered.get("record_path")})
            files = result_files(str(run_dir / "result.json"), str(run_dir / "worker.log"))
            timing = {**payload, **{key: result[key] for key in ("started_at", "finished_at", "duration_seconds") if result.get(key) is not None}}
            artifacts = publisher.publish_files(timing, [item for item in files if item[1] != "video"])
            videos = publisher.publish_videos(timing, [item for item in files if item[1] == "video"])
            journal.update(artifacts=artifacts, videos=videos)
            on_event("artifacts_published", {"artifact_status": artifacts["status"], "artifact_error": "; ".join(artifacts.get("errors", []))})
            on_event("videos_published", {"video_status": videos["video_status"], "video_errors": videos.get("errors", [])})
            if artifacts.get("errors") or videos.get("errors") or artifacts.get("status") in {"failed", "partial"} or videos.get("video_status") == "failed":
                raise RuntimeError("One or more result artifacts were not delivered; retry the saved publication")
            journal["status"] = "complete"
            save_json(run_dir / "publication.json", journal)
            pending.unlink(missing_ok=True)
            return True
        except Exception as exc:
            journal["error"] = str(exc)[:2000]
            save_json(pending, journal)
            on_event("result_artifact_retry", {"artifact_status": "pending", "message": journal["error"]})
            return False

    def recover(self, run_dir, on_event):
        """Retry cleanup/publication only; never create a session or container."""
        run_dir = Path(run_dir).resolve(strict=True)
        if not run_dir.is_relative_to(self.config.results_root.resolve()):
            raise ValueError("Recovery path escapes results_root")
        payload = json.loads((run_dir / "identity.json").read_text(encoding="utf-8"))
        self.config.station_identity(payload)
        safe_id(payload.get("execution_id"))
        safe_id(payload.get("simulation_run_id"))
        if ((not is_beyond(payload) and
             (payload.get("benchmark_id"), payload.get("benchmark_version")) != ("custom10", "0.1.0"))
                or payload.get("node_id") != self.config.node_id):
            raise ValueError("Recovery identity does not belong to this runtime")
        if run_dir != self._run_directory(payload).resolve():
            raise ValueError("Recovery directory and identity disagree")
        if not self.worker_stopped(payload):
            return {"recovered": False, "reason": "Worker termination is not confirmed; recovery made no changes"}
        pending = run_dir / "session_cleanup_pending.json"
        result_path = run_dir / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {"success": False, "status": "exception"}
        session_ok = True
        if pending.exists():
            session_id = json.loads(pending.read_text(encoding="utf-8"))["policy_session_id"]
            if session_id != payload.get("policy_session_id"):
                raise ValueError("Cleanup journal session identity mismatch")
            session_ok = self.close_session(run_dir, session_id, result)
        publication_ok = True
        if (run_dir / "publication_pending.json").exists():
            journal = json.loads((run_dir / "publication_pending.json").read_text(encoding="utf-8"))
            if hashlib.sha256(result_path.read_bytes()).hexdigest() != journal["report_sha256"]:
                raise ValueError("Completed report changed since publication was queued")
            publication_ok = self.publish_result(run_dir, payload, result, on_event)
        return {"recovered": session_ok and publication_ok, "session_cleanup_complete": session_ok,
                "publication_complete": publication_ok}

    def _run_directory(self, payload):
        base = self.config.results_root
        if is_beyond(payload):
            base = base / "custom_beyond"
        return base / safe_id(payload["benchmark_version"]) / safe_id(payload["simulation_run_id"])

    def run(self, payload, on_event, cancel):
        self.config.station_identity(payload)
        if cancel.is_set():
            return {"status": "cancelled", "success": False, "reason": "cancelled_before_launch"}
        run_dir = self._run_directory(payload)
        run_dir.mkdir(parents=True, exist_ok=False)
        if not run_dir.resolve().is_relative_to(self.config.results_root.resolve()):
            raise RuntimeError("Result directory escapes the independent results root")
        session_identity = {key: value for key, value in payload.items() if key in {
            "batch_id", "item_id", "execution_id", "simulation_run_id", "node_id", "resource_pool_id", "workstation_id",
            "process_id", "gpu_id", "policy_id", "config_version", "benchmark_id", "benchmark_version"}}
        # The access API accepts caller-assigned session IDs. Persist it before
        # POST so even a timeout/crash or malformed response has a known cleanup target.
        session_id = ("custom_beyond_session_" if is_beyond(payload) else "custom10_session_") + uuid.uuid4().hex
        session_identity["policy_session_id"] = session_id
        save_json(run_dir / "identity.json", self.journal_identity({**payload, "policy_session_id": session_id}))
        save_json(run_dir / "session_cleanup_pending.json", {"policy_session_id": session_id, "status": "creation_pending"})
        result = None
        try:
            session = self._policy("/v1/policy-sessions", {"identity": session_identity})
            identity = session.get("identity") or {}
            for key, value in session_identity.items():
                if not is_beyond(payload) and key in {"benchmark_id", "benchmark_version"} and identity.get(key) in (None, ""):
                    continue  # Transitional access service: namespace must never contradict the request.
                if identity.get(key) != value:
                    raise RuntimeError(f"Policy session identity mismatch: {key}")
            if not identity.get("policy_instance_id"):
                raise RuntimeError("Policy session identity incomplete")
            payload.update(policy_session_id=session_id, policy_instance_id=identity["policy_instance_id"])
            save_json(run_dir / "identity.json", self.journal_identity(payload))
            on_event("policy_session_bound", {key: payload[key] for key in ("policy_session_id", "policy_instance_id")})
            return self._run_session(run_dir, payload, on_event, cancel)
        finally:
            result_path = run_dir / "result.json"
            try:
                result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else None
            except (OSError, ValueError):
                result = None
            self.close_session(run_dir, session_id, result or {"status": "execution_stopped" if cancel.is_set() else "exception"})

    def _run_session(self, run_dir, payload, on_event, cancel):
        gpu_index, _ = self.config.station_identity(payload)
        queued = time.monotonic()
        def record(state, **fields):
            save_json(run_dir / "startup.json", {"state": state, "gpu_index": gpu_index, **fields})
        record("waiting_for_memory")
        token = self.memory_guard.acquire(gpu_index, payload["execution_id"], self.container_name(payload), cancel)
        if token is None:
            record("cancelled_before_launch")
            return {"status": "cancelled", "success": False, "reason": "cancelled_before_launch"}
        token.quarantined = False
        try:
            if is_beyond(payload):
                token.ephemeral = True
            elif self.shared:
                result = self.residents.run(run_dir, self._job(payload), cancel, token, record, on_event)
                if result is not None:
                    return result
                return self._finish(run_dir, payload, on_event, cancel)
            return self._cold_session(run_dir, payload, on_event, cancel, token, record, queued)
        finally:
            if token.quarantined:
                self.quarantined[payload["execution_id"]] = token
            else:
                token.release()
            token.record(run_dir)

    def _cold_session(self, run_dir, payload, on_event, cancel, token, record, queued):
        gpu_index, _ = self.config.station_identity(payload)
        if not is_beyond(payload) and not self.retire_idle(gpu_index):
            raise RuntimeError("Drain the shared GPU worker before switching to independent mode")
        record("queued")
        lease = self.startup_gate.acquire(gpu_index, cancel)
        if lease is None:
            record("cancelled_before_launch")
            return {"status": "cancelled", "success": False, "reason": "cancelled_before_launch"}
        queue_seconds = time.monotonic() - queued
        admitted = time.monotonic()
        def ready():
            record("ready", queue_seconds=queue_seconds, startup_seconds=time.monotonic() - admitted)
            token.ready()
            lease.release()
        try:
            if not token.recheck(cancel):
                return {"status": "cancelled", "success": False, "reason": "cancelled_before_launch"}
            record("admitted", queue_seconds=queue_seconds)
            return self._run_admitted_session(run_dir, payload, on_event, cancel, lease, ready)
        finally:
            try:
                if not lease.released:
                    record("cleanup_unconfirmed" if lease.quarantined else "ended_before_ready",
                           queue_seconds=queue_seconds, startup_seconds=time.monotonic() - admitted)
            finally:
                if lease.quarantined:
                    token.quarantined = True
                lease.release()

    def _job(self, payload):
        return {"identity": payload, "task_id": payload["task_name"], "seed": payload.get("seed", 0),
                "layout_id": payload.get("layout_id", 0), "assets_root": "/assets", "output_dir": "/output",
                "benchmark_id": payload["benchmark_id"], "benchmark_version": payload["benchmark_version"],
                "policy_access_url": self.policy_url, "policy_session_id": payload["policy_session_id"],
                "wall_timeout_s": 3600.0}

    def _run_admitted_session(self, run_dir, payload, on_event, cancel, lease, ready):
        gpu_index, _ = self.config.station_identity(payload)
        if cancel.is_set():
            return {"status": "cancelled", "success": False, "reason": "cancelled_before_launch"}
        if is_beyond(payload):
            if not self.beyond_ready():
                raise RuntimeError("CustomBeyond release is not available")
            command = self.beyond.command(self, payload, run_dir)
            # Do not copy policy endpoints, credentials or hidden case data into the job.
            request = run_dir / "request.json"
            save_json(request, {"identity": self.journal_identity(payload)})
            # The service runs with UMask=0077. The cap-dropped worker has the
            # service GID, not the host UID. Share only this sanitized request.
            request.chmod(0o640)
            with policy_link(run_dir, self.policy_url, self.policy_token, payload["policy_session_id"]):
                return self._monitor_session(run_dir, payload, on_event, cancel, lease, ready,
                                             command, None)
        # Cache copying is also admitted: ten cold workers must not saturate storage.
        client_cache = run_dir / "cache/ov/client"
        shutil.copytree(self.material_cache, client_cache, symlinks=False)
        job = self._job(payload)
        (run_dir / "request.json").write_text(json.dumps(job), encoding="utf-8")
        gpu_options = (["--device", "nvidia.com/gpu=" + gpu_index] if self.gpu_mode == "cdi"
                       else ["--gpus", "device=" + gpu_index])
        # Carbonite uses per-process shared names; separate PID namespaces reuse IDs.
        # Private IPC keeps concurrent Kit apps from sharing those names.
        command = self.docker + ["run", "--rm", "--name", self.container_name(payload),
            "--label", "custom-benchmark.execution=" + payload["execution_id"],
            *gpu_options, "--network", "host", "--ipc", "private", "--shm-size", "4g",
            "--env", "CUSTOM_BENCHMARK_POLICY_ACCESS_TOKEN", "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--env", f"CUSTOM_BENCHMARK_CAMERA_STARTUP_TIMEOUT_S={self.camera_startup_timeout}",
            "--env", "CUSTOM_BENCHMARK_ASSETS_ROOT=/assets",
            "--env", "CUSTOM_BENCHMARK_EXTENSION_ROOT=/benchmark-dependencies/extensions",
            "--mount", f"type=bind,src={self.assets.resolve()},dst=/assets,readonly",
            "--mount", f"type=bind,src={self.extensions.resolve()},dst=/benchmark-dependencies/extensions,readonly",
            "--mount", f"type=bind,src={(run_dir / 'cache').resolve()},dst=/root/.cache",
            "--mount", f"type=bind,src={run_dir.resolve()},dst=/output",
            *self.packing_mount(),
            self.image, "python", "-B", "-m", "custom_benchmark.services.worker", "/output/request.json"]
        environment = {**os.environ, "CUSTOM_BENCHMARK_POLICY_ACCESS_TOKEN": self.policy_token}
        return self._monitor_session(run_dir, payload, on_event, cancel, lease, ready,
                                     command, environment)

    def _monitor_session(self, run_dir, payload, on_event, cancel, lease, ready, command, environment):
        cursor = 0
        started = time.monotonic()
        scene_ready = False
        def drain_events():
            nonlocal cursor, scene_ready
            lifecycle = run_dir / "lifecycle.jsonl"
            if not lifecycle.exists():
                return
            with lifecycle.open(encoding="utf-8") as stream:
                stream.seek(cursor)
                while True:
                    position = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith("\n"):
                        cursor = position
                        break
                    event = json.loads(line)
                    name = event.get("event") or event.get("event_type")
                    if name == "scene_ready" and not scene_ready:
                        scene_ready = True
                        ready()
                    if name in {"scene_ready", "execution_started", "execution_progress"}:
                        on_event(name, {k: v for k, v in event.items() if k not in {"event", "event_type"}})
        with (run_dir / "worker.log").open("wb") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
            try:
                while process.poll() is None:
                    drain_events()
                    if cancel.is_set():
                        break
                    elapsed = time.monotonic() - started
                    if not scene_ready and elapsed > self.startup_timeout:
                        raise TimeoutError(f"Worker startup exceeded {self.startup_timeout:g}s before scene_ready; see worker.log")
                    if elapsed > 4200:
                        raise TimeoutError("Worker exceeded its total wall-clock budget")
                    cancel.wait(0.5)
                drain_events()
                if process.returncode != 0 and not cancel.is_set():
                    raise RuntimeError(f"Worker exited with code {process.returncode}; see worker.log")
            finally:
                if process.poll() is None or process.returncode != 0:
                    (run_dir / "cancel").touch()
                    # This host watchdog can stop a container blocked inside native render.
                    # Keep its startup slot quarantined if cleanup cannot be confirmed.
                    try:
                        if not self.stop(payload):
                            raise RuntimeError("Worker cleanup unconfirmed")
                        process.wait(timeout=30)
                    except Exception:
                        lease.quarantined = True
                        raise
        return self._finish(run_dir, payload, on_event, cancel)

    def _finish(self, run_dir, payload, on_event, cancel):
        if cancel.is_set() and not (run_dir / "result.json").is_file():
            return {"status": "cancelled", "success": False, "reason": "worker_stopped"}
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        for key in ("benchmark_id", "benchmark_version", "execution_id", "simulation_run_id", "workstation_id"):
            if result.get(key) is not None and result[key] != payload.get(key):
                raise ValueError(f"Worker result identity mismatch: {key}")
        result.update(benchmark_id=payload["benchmark_id"], benchmark_version=payload["benchmark_version"],
                      source="benchmark_result", simulation_run_id=payload["simulation_run_id"])
        save_json(run_dir / "result.json", result)
        save_json(run_dir / "identity.json", self.journal_identity(payload))
        self.publish_result(run_dir, payload, result, on_event)
        return result

