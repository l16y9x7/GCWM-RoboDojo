"""Catalog for demo_web_batch results and separately stored videos.

Reads preserve the archive layout. Explicit record and batch deletion removes
the selected result tree and video directories matched by native run IDs.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import mimetypes
from pathlib import Path
import re
import shutil
import threading
import time

from core.task_catalog import configured_step_limit
from core.benchmark_registry import benchmark_identity, benchmark_key, get_benchmark

_RECORD = re.compile(r"(.+)_l(\d+)_s(-?\d+)-(\d+)(?:-([A-Za-z0-9_.-]+))?$")
_SAFE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_RUN_FIELDS = ("simulation_run_id", "evaluation_id", "robodojo_run_id", "run_id")
_FILES = {
    "result.json", "_result.json", "execution.json", "robodojo.json", "batch_runtime.json",
    "messages.json", "tool_turns.json", "calls.jsonl", "openai_events.jsonl",
    "prompt.txt", "openai_stderr.txt", "last_message.md",
}
_VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".mkv"}
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def timestamp(value) -> str | None:
    if value in (None, ""):
        return None
    try:
        dt = datetime.fromtimestamp(float(value), timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        try:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                return None
        except (TypeError, ValueError):
            return None
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def contained(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError, RuntimeError):
        return False


def deletion_records(root: Path, batch_id: str, result_id: str | None = None) -> dict[str, set[str]]:
    """Read identities only in the selected batch, without building its replay catalog."""
    if any(not isinstance(value, str) or value in {".", ".."} or not _SAFE.fullmatch(value)
           for value in (batch_id, *((result_id,) if result_id is not None else ()))):
        raise ValueError("invalid result identity")
    batch = root / batch_id
    results = batch / "results"
    if (batch.is_symlink() or results.is_symlink() or not contained(results, root)
            or not results.is_dir()):
        return {}
    entries = (results / result_id,) if result_id is not None else results.iterdir()
    records = {}
    for directory in entries:
        if (not directory.is_dir() or directory.is_symlink() or not contained(directory, root)
                or directory.name in {".", ".."} or not _SAFE.fullmatch(directory.name)):
            continue
        names = ("manifest.json", "batch_runtime.json", "execution.json", "robodojo.json", "result.json")
        documents = [read_json(directory / name) for name in names
                     if not (directory / name).is_symlink()]
        if not any(documents) and not any((directory / name).is_file() for name in
                                        ("result.json", "messages.json", "openai_events.jsonl", "batch_runtime.json")):
            continue
        runs = set()
        for document in documents:
            for source in (document, document.get("identity"), document.get("robodojo")):
                if isinstance(source, dict):
                    runs.update(str(source[key]) for key in _RUN_FIELDS if source.get(key))
        records[directory.name] = runs
    return records


@lru_cache(maxsize=4096)
def _agent_provider_error(result_path: Path, mtime_ns: int) -> dict | None:
    """Read a finished policy verdict once per file version."""
    policy = read_json(result_path)
    error = policy.get("error")
    if policy.get("environment_success") is True or not isinstance(error, dict):
        return None
    if (policy.get("status") == "planner_error" and error.get("type") == "provider_error"
            and error.get("code") and error.get("message")):
        return error

    # Old planners could fail while reopening their first request directory. Attribute
    # that failure to billing only when the archived response was the sole attempt.
    suffix = "/model_io/request_0001/attempt_01"
    if (policy.get("status") != "boot_error" or error.get("type") != "FileExistsError"
            or policy.get("tool_turns") != 0
            or not str(error.get("message")).replace("\\", "/").rstrip("'\"").endswith(suffix)):
        return None
    directory = result_path.parent
    attempt = directory / "model_io" / "request_0001" / "attempt_01"
    if ((attempt.parent / "attempt_02").exists() or (attempt.parent.parent / "request_0002").exists()
            or not contained(attempt / "response.json", directory)
            or not contained(attempt / "metadata.json", directory)):
        return None
    response = read_json(attempt / "response.json")
    if (response.get("reason") == "NOT_ENOUGH_BALANCE"
            and read_json(attempt / "metadata.json").get("status_code") == 403):
        return {"type": "provider_error", "code": "NOT_ENOUGH_BALANCE", "http_status": 403,
                "message": str(response.get("message") or "not enough balance"), "retryable": False}
    return None


def _with_provider_error(result, directory, execution_id):
    if not execution_id or not isinstance(result, dict) or result.get("success") is not False:
        return result
    previous = result.get("error")
    if result.get("source") == "robodojo_runtime" or (
            previous and not (isinstance(previous, dict)
                              and previous.get("code") == "policy_ended_before_task_success")):
        return result
    result_path = directory / "result.json"
    if result_path.is_symlink():
        return result
    try:
        error = _agent_provider_error(result_path, result_path.stat().st_mtime_ns)
    except OSError:
        return result
    if not error or read_json(directory / "batch_runtime.json").get("execution_id") != execution_id:
        return result
    return {**result, "status": "exception", "error": error, "reason": error["message"]}


def _last_frame(directory: Path) -> dict:
    steps = directory / "steps"
    if steps.is_dir() and contained(steps, directory):
        folders = sorted((p for p in steps.iterdir() if p.name.isdecimal()),
                         key=lambda p: int(p.name), reverse=True)
        for folder in folders:
            path = folder / "frames.json"
            if not contained(path, directory):
                continue
            try:
                frames = json.loads(path.read_bytes())
            except (OSError, ValueError):
                continue
            if isinstance(frames, list):
                last = next((f for f in reversed(frames) if isinstance(f, dict)
                             and type(f.get("sim_step")) is int and f["sim_step"] >= 0), None)
                if last:
                    return {"sim_step": last["sim_step"], "tool": last.get("tool")}
    return {}


def _live_trace(directory: Path) -> dict:
    progress = _last_frame(directory)
    calls = directory / "calls.live.jsonl"
    if contained(calls, directory) and calls.is_file():
        with calls.open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - 65536))
            for line in reversed(stream.read().splitlines()):
                try:
                    call = json.loads(line)
                except ValueError:
                    continue
                if isinstance(call, dict) and isinstance(call.get("tool"), str):
                    progress.update(tool=call["tool"], tool_phase=call.get("phase"))
                    break
    return progress


def _step_count(result):
    for key in ("env_steps_total", "env_steps", "sim_step"):
        value = result.get(key)
        if type(value) is int and value >= 0:
            return value
    return None


@lru_cache(maxsize=4096)
def _policy_usage(path, mtime_ns):
    """Cache counters only. tool_turns includes rejected calls and finish."""
    result = read_json(path)
    budget = {}
    limit = result.get("max_turns")
    if result.get("budget_mode") == "calls" and type(limit) is int and limit > 0:
        # GCWM writes one numbered cell for each admitted Python call.
        workspace = path.parent / "workspace"
        if workspace.is_dir() and contained(workspace, path.parent):
            used = max((int(p.stem[5:]) for p in workspace.glob("cell_*.py")
                        if p.stem[5:].isdecimal()), default=None)
            if used is not None:
                budget = {"python_calls": used, "python_call_limit": limit,
                          "python_budget_exhausted": result.get("status") == "call_budget"}
    return _step_count(result), budget


def step_budget(task_name, runtime_limit=None, saved=None):
    # max_episode_steps belongs to the policy and can differ from the simulator.
    if type(runtime_limit) is int and runtime_limit > 0:
        return {"step_limit": runtime_limit, "step_limit_source": "runtime"}
    limit = (saved or {}).get("step_limit")
    if type(limit) is int and limit > 0:
        return {"step_limit": limit, "step_limit_source": saved.get("step_limit_source") or "runtime"}
    namespace = (saved or {}).get("identity") or saved or {}
    if benchmark_key(namespace) == ("robodojo", "legacy"):
        limit = configured_step_limit(task_name)
    else:
        try:
            limit = get_benchmark(*benchmark_key(namespace)).step_limit(task_name)
        except ValueError:
            limit = None
    return {"step_limit": limit, "step_limit_source": "task" if limit else None}


def step_usage(task_name, *, saved=None, runtime_limit=None, result=None, directory=None):
    """Keep each run's final counter. A crash may leave only a lower bound."""
    saved = saved or {}
    result = result or {}
    # The runtime splits multi-slot reports before publication. Never attribute
    # the first slot's counters to a whole, unsplit legacy report.
    details = result.get("details")
    detail = next(iter(details.values())) if isinstance(details, dict) and len(details) == 1 else {}
    if not isinstance(detail, dict):
        detail = {}
    usage = step_budget(task_name, detail.get("step_limit") or runtime_limit, saved)
    usage.update({key: saved[key] for key in ("python_calls", "python_call_limit", "python_budget_exhausted")
                  if key in saved})
    recorded = None
    if directory is not None and ("python_calls" not in usage or saved.get("sim_step_source") in (None, "frame")):
        path = directory / "result.json"
        try:
            if not path.is_symlink() and path.is_file():
                recorded, budget = _policy_usage(path, path.stat().st_mtime_ns)
                usage.update(budget)
        except OSError:
            pass
    final = _step_count(detail)
    if final is not None:
        return {**usage, "sim_step": final, "sim_step_source": "runtime"}
    previous = _step_count(saved)
    if previous is not None and saved.get("sim_step_source") != "frame":
        return {**usage, "sim_step": previous, "sim_step_source": saved.get("sim_step_source")}
    count = _step_count(result)
    if count is None:
        count = recorded
    if count is not None:
        return {**usage, "sim_step": count, "sim_step_source": "policy"}
    if directory is not None:
        try:
            frame = _last_frame(directory).get("sim_step")
            if frame is not None:
                previous = max(previous or 0, frame)
        except OSError:
            pass  # Files may move during finalization.
    return {**usage, "sim_step": previous, "sim_step_source": "frame" if previous is not None else None}


class HistoryCatalog:
    def __init__(self, root: str | Path, video_root: str | Path | None = None, *,
                 agent_results_root: str | Path | None = None, cache_seconds=10):
        self.root = Path(root).expanduser().resolve()
        self.video_root = Path(video_root).expanduser().resolve() if video_root else None
        self.agent_results_root = Path(agent_results_root).expanduser().resolve() if agent_results_root else None
        self.cache_seconds = cache_seconds
        self._lock = threading.RLock()
        self._refresh_lock = threading.Lock()
        self._generation = 0
        self._loaded = False
        self._expires = 0.0
        self._records: dict[tuple[str, str], dict] = {}
        self._files: dict[tuple[str, str], dict[str, Path]] = {}
        self._agent_runs: dict[tuple[str, str], tuple[dict[str, dict], dict[str, Path]]] = {}
        self._agent_result_dirs: dict[tuple[str, str], str] = {}
        self._details = {}
        self._live_dirs = {}
        self._live_index_at = 0.0

    def _video_index(self):
        index = {}
        if not self.video_root or not self.video_root.is_dir():
            return index
        for manifest in (*self.video_root.glob("*/*/*/manifest.json"),
                         *self.video_root.glob("benchmarks/*/*/*/*/*/manifest.json")):
            if not contained(manifest, self.video_root):
                continue
            value = read_json(manifest)
            for run in {str(value.get(key)) for key in _RUN_FIELDS if value.get(key)}:
                index.setdefault(run, []).append((manifest.parent, value))
        return index

    def invalidate(self):
        with self._lock:
            self._generation += 1
            self._expires = 0

    @staticmethod
    def _artifact(path, name, kind, camera=None):
        return {
            "artifact_id": "history_" + hashlib.sha256(str(path).encode()).hexdigest()[:20],
            "filename": name, "source_filename": path.name, "kind": kind,
            "storage_path": str(path.resolve()),
            "content_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            "size_bytes": path.stat().st_size, **({"camera": camera} if camera else {}),
        }

    def _refresh(self):
        with self._lock:
            if time.monotonic() < self._expires:
                return
            stale_available = self._loaded
        if stale_available:
            # Keep history reads off the slow directory scan after the first snapshot.
            if self._refresh_lock.acquire(blocking=False):
                thread = threading.Thread(target=self._refresh_background, daemon=True)
                try:
                    thread.start()
                except RuntimeError:
                    self._refresh_lock.release()
            return
        with self._refresh_lock:
            with self._lock:
                if time.monotonic() < self._expires:
                    return
            self._rebuild()

    def _refresh_background(self):
        try:
            self._rebuild()
        except Exception:
            with self._lock:
                self._expires = time.monotonic() + min(self.cache_seconds, 1)
        finally:
            self._refresh_lock.release()

    def _rebuild(self):
        with self._lock:
            generation = self._generation
        records, filemaps, agent_runs, agent_result_dirs = {}, {}, {}, {}
        videos = self._video_index()
        agent_index = self._agent_run_index()
        for key, directory in agent_index.items():
            agent_result_dirs[key] = directory.relative_to(self.agent_results_root).as_posix()
        if self.root.is_dir():
            for directory in self.root.glob("*/results/*"):
                batch = directory.parent.parent.name
                if (not directory.is_dir() or directory.is_symlink() or
                        not contained(directory, self.root) or
                        not _SAFE.fullmatch(batch) or not _SAFE.fullmatch(directory.name)):
                    continue
                if not any((directory / name).is_file() for name in
                           ("result.json", "messages.json", "openai_events.jsonl", "batch_runtime.json")):
                    continue
                try:
                    row, files = self._record(directory, batch, videos, include_replay_artifacts=False)
                except OSError:
                    continue
                run = row.get("identity", {}).get("simulation_run_id")
                agent_directory = agent_index.get((batch, str(run))) if run else None
                if agent_directory is not None:
                    self._attach_agent_run(row, files, agent_directory, include_replay_artifacts=False)
                    if self.same_execution(row["identity"], read_json(agent_directory / "batch_runtime.json")):
                        row.update(step_usage(row["task_name"], saved=row, directory=agent_directory))
                    row["result"] = _with_provider_error(
                        row.get("result"), agent_directory, row["identity"].get("execution_id"))
                key = (batch, directory.name)
                records[key], filemaps[key] = row, files
        with self._lock:
            if generation != self._generation:
                return
            self._records, self._files = records, filemaps
            self._agent_runs = agent_runs
            self._agent_result_dirs = agent_result_dirs
            self._details.clear()
            self._loaded = True
            self._expires = time.monotonic() + self.cache_seconds

    def _valid_agent_directory(self, directory):
        root = self.agent_results_root
        if (not root or directory.parent.name == ".workspaces"
                or directory.parent.is_symlink() or not contained(directory, root)):
            return False
        if directory.is_symlink():
            # Only generated aliases to an opaque workspace inside this root are allowed.
            target = directory.resolve()
            return (target.parent == root.resolve() / ".workspaces"
                    and re.fullmatch(r"[a-f0-9]{32}", target.name) is not None)
        return True

    def agent_run_directories(self, batch_id=None):
        """Find legacy flat runs and nested runs without walking image artifacts."""
        root = self.agent_results_root
        if not root or not root.is_dir():
            return
        # The dashboard polls frequently. For scheduler-generated IDs only scan
        # the matching v2 batch folders. Callers still check the metadata.
        parent = f"*__{batch_id}" if re.fullmatch(r"batch_[0-9a-f]{16}", batch_id or "") else "*"
        for pattern in ("*/batch_runtime.json", f"{parent}/*/batch_runtime.json"):
            for path in sorted(root.glob(pattern)):
                if not path.is_symlink() and self._valid_agent_directory(path.parent):
                    yield path.parent

    def _agent_run_index(self):
        index = {}
        # Nested runs come last so imported legacy copies cannot shadow them.
        for directory in self.agent_run_directories():
            metadata = read_json(directory / "batch_runtime.json")
            batch = metadata.get("batch_id")
            run = metadata.get("simulation_run_id")
            if batch and run and _SAFE.fullmatch(str(batch)) and _SAFE.fullmatch(str(run)):
                index[(str(batch), str(run))] = directory
        return index

    def live_items(self, batch_id, items):
        fields = ("item_id", "task_name", "layout_id", "seed", "state", "workstation_id",
                  "simulation_run_id", "execution_id", "step_limit", "step_limit_source",
                  "benchmark_id", "benchmark_version", "sim_step", "sim_step_source", "progress_phase")
        active = [{key: item.get(key) for key in fields} for item in items
                  if item.get("state") in {"assigned", "preparing", "scene_ready", "running"}]
        for row in active:
            row.update(step_budget(row["task_name"], saved=row))
        tracing = [row for row in active if row["simulation_run_id"] and row["state"] in {"running", "scene_ready"}]
        if not tracing:
            return active
        for row in tracing:
            directory = self.live_directory(batch_id, row["simulation_run_id"])
            if not directory:
                continue
            metadata = read_json(directory / "batch_runtime.json")
            if any(metadata.get(key) != row[key] for key in ("item_id", "execution_id", "simulation_run_id")):
                continue
            try:
                trace = _live_trace(directory)
                if type(row.get("sim_step")) is int and row.get("sim_step_source") == "runtime":
                    trace.pop("sim_step", None)
                row.update(trace)
            except OSError:
                continue  # Artifacts can move while a run is being finalized.
        return active

    @staticmethod
    def same_execution(identity, runtime):
        return all(not identity.get(key) or not runtime.get(key) or identity[key] == runtime[key]
                   for key in ("item_id", "execution_id", "simulation_run_id"))

    def live_directory(self, batch_id, run_id, *, identity=None):
        key = (batch_id, run_id)
        with self._lock:
            if (key not in self._live_dirs or not self._live_dirs[key].is_dir()) and time.monotonic() - self._live_index_at >= 2:
                self._live_dirs = self._agent_run_index()
                self._live_index_at = time.monotonic()
            directory = self._live_dirs.get(key)
        if directory and self.agent_results_root and contained(directory, self.agent_results_root):
            metadata = read_json(directory / "batch_runtime.json")
            if (metadata.get("batch_id") == batch_id and metadata.get("simulation_run_id") == run_id
                    and (identity is None or self.same_execution(identity, metadata))):
                return directory
        return None

    def live_artifacts(self, directory):
        row, files = {"artifacts": []}, {}
        self._attach_agent_run(row, files, directory)
        path = directory / "calls.live.jsonl"
        if path.is_file() and contained(path, directory):
            files[path.name] = path
            row["artifacts"].append(self._artifact(path, path.name, "log"))
        return row["artifacts"], files

    def _attach_agent_run(self, row, files, directory, *, include_replay_artifacts=True):
        root = self.agent_results_root
        if not self._valid_agent_directory(directory):
            return
        row["agent_result_dir"] = directory.relative_to(root).as_posix()
        artifacts = row["artifacts"]

        def add(path, name, kind, relative):
            if name in files or not path.is_file() or not contained(path, root):
                return
            files[name] = path
            artifact = self._artifact(path, name, kind)
            artifact["source_relative_path"] = relative
            artifacts.append(artifact)

        for name in sorted(_FILES | {"result.json", "batch_runtime.json"}):
            path = directory / name
            if path.is_file():
                kind = "result" if name == "result.json" else "other"
                add(path, name, kind, name)
        if not include_replay_artifacts:
            return
        for path in sorted((directory / "workspace").glob("cell_*.py")):
            add(path, path.name, "other", path.relative_to(directory).as_posix())
        for folder in ("images", "card", "steps"):
            image_root = directory / folder
            if not image_root.is_dir() or image_root.is_symlink():
                continue
            for path in sorted(image_root.rglob("*")):
                if path.suffix.lower() not in _IMAGE_SUFFIXES or path.is_symlink():
                    continue
                relative = path.relative_to(directory).as_posix()
                token = "agent_image_" + hashlib.sha256(relative.encode()).hexdigest()[:20] + path.suffix.lower()
                add(path, token, "image", relative)

    def _record(self, directory, batch, video_index, *, include_replay_artifacts=True):
        raw = read_json(directory / "result.json")
        runtime = read_json(directory / "batch_runtime.json")
        native = read_json(directory / "execution.json") or read_json(directory / "robodojo.json")
        embedded = raw.get("robodojo") if isinstance(raw.get("robodojo"), dict) else {}
        identity = {}
        for source in (runtime, native, embedded):
            for key, value in source.items():
                if value is not None and value != "" and key not in identity:
                    identity[key] = value
        identity = {k: identity[k] for k in ("item_id", "execution_id", "node_id",
                    "resource_pool_id", "workstation_id", "gpu_id", "benchmark_id", "benchmark_version", *_RUN_FIELDS) if k in identity}
        identity.update(benchmark_identity(identity))
        identity["batch_id"] = batch
        run = next((identity[k] for k in _RUN_FIELDS if identity.get(k)), None)
        if run:
            identity["simulation_run_id"] = run
        match = _RECORD.fullmatch(directory.name)
        task = raw.get("task") or runtime.get("task") or native.get("task_name") or (match[1] if match else directory.name)
        # Policy seed is often the layout; the directory encodes the eval seed.
        seed = runtime.get("eval_seed", int(match[3]) if match else raw.get("seed"))
        verdict = raw.get("environment_success", raw.get("success"))
        result = {k: raw[k] for k in ("status", "reason", "error", "total_wall_s", "env_steps", "tool_turns") if k in raw}
        if isinstance(verdict, bool):
            result.update(success=verdict, environment_success=verdict)
        start = timestamp(runtime.get("episode_started_at"))
        finish = timestamp(runtime.get("episode_finished_at"))
        created = timestamp(match[4] if match else raw.get("created_at"))
        duration = runtime.get("episode_duration_seconds", runtime.get("duration_seconds"))
        if duration is None:
            duration = raw.get("total_wall_s")
        files, artifacts = {}, []

        def add(path, name, kind, root, camera=None):
            if name in files or not path.is_file() or not contained(path, root):
                return
            files[name] = path
            artifacts.append(self._artifact(path, name, kind, camera))

        for path in sorted(directory.iterdir()):
            if path.name in _FILES or path.suffix in {".log", *_VIDEO_SUFFIXES}:
                kind = ("video" if path.suffix in _VIDEO_SUFFIXES else
                        "result" if path.name in {"result.json", "_result.json"} else
                        "log" if path.suffix in {".log", ".txt"} else "other")
                add(path, path.name, kind, directory)
        # Cell code is a documented replay source when messages omit arguments.
        for path in sorted((directory / "workspace").glob("cell_*.py")) if include_replay_artifacts else ():
            add(path, path.name, "other", directory)
        for folder in ("images", "card", "steps") if include_replay_artifacts else ():
            image_root = directory / folder
            if not image_root.is_dir() or image_root.is_symlink():
                continue
            for path in sorted(image_root.rglob("*")):
                if path.suffix.lower() not in _IMAGE_SUFFIXES or path.is_symlink():
                    continue
                if not contained(path, directory):
                    continue
                relative = path.relative_to(directory).as_posix()
                token = "image_" + hashlib.sha256(relative.encode()).hexdigest()[:20] + path.suffix.lower()
                add(path, token, "image", directory)
        seen = set()
        for vdir, metadata in video_index.get(str(run), []) if run else []:
            if vdir in seen or (metadata.get("batch_id") and metadata["batch_id"] != batch):
                continue
            if metadata.get("task") and metadata["task"] != task:
                continue
            if benchmark_key(metadata) != benchmark_key(identity):
                continue
            seen.add(vdir)
            for video in metadata.get("videos", []):
                if not isinstance(video, dict):
                    continue
                filename = video.get("filename")
                if not isinstance(filename, str) or Path(filename).name != filename:
                    continue
                path = vdir / filename
                if path.suffix.lower() not in _VIDEO_SUFFIXES:
                    continue
                token = "video_" + hashlib.sha256(str(path).encode()).hexdigest()[:20] + path.suffix.lower()
                add(path, token, "video", self.video_root, video.get("camera"))
        return {
            **benchmark_identity(identity),
            "schema_version": "v1", "source": "legacy_batch", "read_only": True,
            "result_id": directory.name, "identity": identity, "task_name": task,
            **step_usage(task, saved={"identity": identity}, result=raw, directory=directory, runtime_limit=runtime.get("step_limit")),
            "policy_id": runtime.get("policy_id") or raw.get("system") or "unknown",
            "seed": seed, "created_at": created, "updated_at": finish or created,
            "started_at": start, "finished_at": finish, "duration_seconds": duration,
            "simulation_status": "finished" if raw else "unknown", "result": result or None,
            "artifact_status": "complete" if raw else "partial",
            "video_status": "complete" if any(a["kind"] == "video" for a in artifacts) else "none",
            "record_path": str(directory), "artifacts": artifacts,
        }, files

    def list(self):
        self._refresh()
        with self._lock:
            # Polling the catalog must not transfer every cell source entry.
            # Full artifacts are loaded only when opening an Episode.
            return [{**row, 'artifacts': [a for a in row['artifacts']
                                         if a['kind'] in {'video', 'result', 'log'}]}
                    for row in self._records.values()]

    def get(self, batch_id, result_id):
        self._refresh()
        with self._lock:
            row = self._records.get((batch_id, result_id))
            if not row:
                return None
            return {**row, 'artifacts': [artifact for artifact in row['artifacts']
                                        if artifact['kind'] in {'video', 'result', 'log'}]}

    def get_all(self, batch_id, result_id):
        row, _ = self._full_record(batch_id, result_id)
        return row

    def _full_record(self, batch_id, result_id):
        """Enumerate images only for an opened replay, with a bounded detail cache."""
        self._refresh()
        key = (batch_id, result_id)
        with self._lock:
            generation = self._generation
            row = self._records.get(key)
            cached = self._details.get(key)
            if cached and cached[0] > time.monotonic() and cached[1] == generation:
                return dict(cached[2]), dict(cached[3])
            if not row:
                return None, {}
            detail = dict(row)
        directory = Path(detail["record_path"])
        if directory.is_symlink() or not directory.is_dir() or not contained(directory, self.root):
            return None, {}
        full, files = self._record(directory, batch_id, self._video_index())
        detail["artifacts"] = full["artifacts"]
        identity = detail.get("identity", {})
        agent = self.live_directory(batch_id, identity.get("simulation_run_id"), identity=identity)
        if agent is not None:
            self._attach_agent_run(detail, files, agent)
        with self._lock:
            # A deletion/invalidated refresh during enumeration cannot resurrect
            # a removed record or publish a stale artifact map.
            if generation != self._generation or key not in self._records:
                return None, {}
            self._details.pop(key, None)
            self._details[key] = (time.monotonic() + self.cache_seconds, generation, detail, files)
            while len(self._details) > 16:
                self._details.pop(next(iter(self._details)))
        return dict(detail), dict(files)

    def agent_artifacts(self, batch_id, simulation_run_id, *, identity=None):
        # A run can finish while the global history scan still has its live file list.
        # Check the selected run directly so the final transcript is visible immediately.
        directory = self.live_directory(batch_id, str(simulation_run_id), identity=identity)
        if directory is None or not self._valid_agent_directory(directory):
            return {}, {}
        def stamp(path):
            try:
                stat = path.stat()
                return stat.st_ino, stat.st_mtime_ns, stat.st_size
            except OSError:
                return None
        revision = tuple(stamp(directory / name) for name in (
            ".", "messages.json", "prompt.txt", "result.json", "workspace", "images", "card", "steps"
        ))
        artifacts, files = self._run_files(directory, revision)
        return dict(artifacts), dict(files)

    @lru_cache(maxsize=16)
    def _run_files(self, directory, revision):
        artifacts, files = self.live_artifacts(directory)
        return {a["filename"]: a for a in artifacts}, files

    def agent_result_directory(self, batch_id, simulation_run_id):
        directory = self.live_directory(batch_id, simulation_run_id)
        return directory.relative_to(self.agent_results_root).as_posix() if directory else None

    def with_provider_error(self, batch_id, identity, result):
        if not isinstance(result, dict) or result.get("success") is not False:
            return result
        directory = self.live_directory(batch_id, identity.get("simulation_run_id"))
        return _with_provider_error(result, directory, identity.get("execution_id")) if directory else result

    def agent_result_directories(self):
        self._refresh()
        with self._lock:
            return [
                {"batch_id": batch_id, "simulation_run_id": run_id, "result_dir": directory,
                 "updated_at": timestamp((self.agent_results_root / directory).stat().st_mtime)
                 if self.agent_results_root and (self.agent_results_root / directory).is_dir() else None}
                for (batch_id, run_id), directory in self._agent_result_dirs.items()
            ]

    def artifact_path(self, batch_id, result_id, filename):
        record, files = self._full_record(batch_id, result_id)
        path = files.get(filename)
        if path is None:
            return None
        valid_root = (contained(path, self.root) or
                      (self.video_root and contained(path, self.video_root)) or
                      (self.agent_results_root and contained(path, self.agent_results_root)))
        if not valid_root or not path.is_file():
            return None
        artifact = next((a for a in (record or {}).get("artifacts", []) if a["filename"] == filename), None)
        return (path, dict(artifact)) if artifact else None

    def delete_record(self, batch_id, result_id, *, simulation_run_ids=()):
        """Permanently remove one legacy record and only its run-matched videos."""
        records = deletion_records(self.root, batch_id, result_id)
        with self._lock:
            runs = {str(value) for value in simulation_run_ids if value}
            runs.update(records.get(result_id, ()))
            directory = self.root / batch_id / "results" / result_id
            removed_results = 0
            if directory.is_dir() and not directory.is_symlink() and contained(directory, self.root):
                shutil.rmtree(directory)
                removed_results = 1
            for parent in (directory.parent, directory.parent.parent):
                if parent.is_dir() and not parent.is_symlink() and contained(parent, self.root):
                    try:
                        parent.rmdir()
                    except OSError:
                        pass
            videos = self._matching_video_dirs(runs, batch_id=batch_id)
            for directory in videos:
                shutil.rmtree(directory)
            self._expires = 0
            self._generation += 1
            self._records.pop((batch_id, result_id), None)
            self._files.pop((batch_id, result_id), None)
            return {"result_directories": removed_results, "video_directories": len(videos)}

    def delete_batch(self, batch_id, *, simulation_run_ids=()):
        """Permanently remove one batch tree and videos tied to its run IDs."""
        records = deletion_records(self.root, batch_id)
        with self._lock:
            runs = {str(value) for value in simulation_run_ids if value}
            for record_runs in records.values():
                runs.update(record_runs)
            batch_dir = self.root / batch_id
            removed_results = 0
            if batch_dir.is_dir() and not batch_dir.is_symlink() and contained(batch_dir, self.root):
                shutil.rmtree(batch_dir)
                removed_results = 1
            videos = self._matching_video_dirs(runs, batch_id=batch_id, all_batch=True)
            for directory in videos:
                shutil.rmtree(directory)
            for key in [key for key in self._records if key[0] == batch_id]:
                self._records.pop(key, None)
                self._files.pop(key, None)
            self._expires = 0
            self._generation += 1
            return {"result_directories": removed_results, "video_directories": len(videos),
                    "records": len(records)}

    def _matching_video_dirs(self, runs, *, batch_id, all_batch=False):
        if not self.video_root or not self.video_root.is_dir():
            return []
        matches = []
        for manifest in (*self.video_root.glob("*/*/*/manifest.json"),
                         *self.video_root.glob("benchmarks/*/*/*/*/*/manifest.json")):
            directory = manifest.parent
            if directory.is_symlink() or not contained(manifest, self.video_root):
                continue
            metadata = read_json(manifest)
            observed = {str(metadata.get(key)) for key in _RUN_FIELDS if metadata.get(key)}
            if metadata.get("batch_id") and metadata["batch_id"] != batch_id:
                continue
            if observed.intersection(runs) or (all_batch and metadata.get("batch_id") == batch_id):
                matches.append(directory)
        return list(dict.fromkeys(matches))
