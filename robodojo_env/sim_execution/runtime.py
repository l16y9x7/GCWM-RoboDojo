from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Thread

from env.reward_manager.diagnostics import score_diagnostics_path
from .result_publisher import ResultPublisher, result_files

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("robodojo_sim_execution")
IDENTIFIER = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
SESSION_POLICY_CLI_PLACEHOLDER = "ws://policy-session.invalid:1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _safe(value: str, name: str) -> str:
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError(f"{name} must contain only letters, digits, dot, underscore, or hyphen")
    return value


class _CompositeProcess:
    """Present task-specific Eval workers as one scheduler wave process."""

    def __init__(self) -> None:
        self.processes: list[subprocess.Popen] = []
        self.sealed = False

    @property
    def pid(self) -> int:
        return self.processes[0].pid if self.processes else 0

    def add(self, process: subprocess.Popen) -> None:
        self.processes.append(process)

    def seal(self) -> None:
        self.sealed = True

    def poll(self) -> int | None:
        if not self.processes and not self.sealed:
            return None
        codes = [process.poll() for process in self.processes]
        if any(code is None for code in codes):
            return None
        return next((code for code in codes if code), 0)

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + timeout
        for process in self.processes:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                raise subprocess.TimeoutExpired("task-group wave", timeout) from None
        return self.poll() or 0


def _additional_info(payload: dict[str, Any]) -> str:
    """Return the compact result-directory suffix passed to RoboDojo eval.

    ``EvalEnv`` appends ``additional_info`` to a single directory component.
    The scheduler payload contains several long UUIDs, so embedding the full
    identity there can exceed Linux's 255-byte component limit before
    ``_result.json`` is written.  ``simulation_run_id`` is already unique for
    an execution; the complete identity remains in the scheduler payload,
    runtime journal, and published result metadata.
    """
    simulation_run_id = payload.get("simulation_run_id")
    if not isinstance(simulation_run_id, str) or not IDENTIFIER.fullmatch(simulation_run_id):
        raise ValueError("simulation_run_id must contain only letters, digits, dot, underscore, or hyphen")
    return f"run_id={simulation_run_id}"


def _simulator_failure(log_path: str | Path, fallback_code: str, fallback_message: str) -> dict[str, str]:
    try:
        with Path(log_path).open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 2 * 1024 * 1024))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        text = ""
    text += "\n" + fallback_message
    lines = text.splitlines()
    memory_markers = ("error_out_of_device_memory", "out of gpu memory", "cuda out of memory",
                      "out of device memory", "failed to allocate gpu memory")
    gpu_markers = ("nvml_error", "could not initialize nvml", "failed to initialize nvml",
                   "no cuda gpus are available", "no cuda-capable device is detected",
                   "no suitable cuda gpu was found", "error_incompatible_driver",
                   "failed to create any gpu devices")
    for code, markers in (("gpu_memory_exhausted", memory_markers), ("gpu_unavailable", gpu_markers)):
        matching = [line.strip() for line in lines if any(marker in line.lower() for marker in markers)]
        if matching:
            message = "; ".join(dict.fromkeys(matching[-4:]))
            return {"code": code, "message": message[:1200]}
    return {"code": fallback_code, "message": fallback_message[:1200]}


def _env_path(name: str, default: str) -> Path:
    path = Path(os.environ.get(name, default)).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _env_mount_path(name: str, default: str) -> Path:
    path = Path(os.environ.get(name, default)).expanduser()
    return path if path.is_absolute() else ROOT / path


class Settings:
    def __init__(self) -> None:
        self.node_id = os.environ.get("SIM_NODE_ID", "sim-node-63")
        self.host = os.environ.get("SIM_EXEC_HOST", "127.0.0.1")
        self.port = int(os.environ.get("SIM_EXEC_PORT", "25600"))
        self.token = os.environ.get("SIM_EXEC_TOKEN", "")
        self.gpus = tuple(
            part.strip()
            for part in os.environ.get("SIM_EXEC_GPU_INDICES", "3").split(",")
            if part.strip()
        )
        # The 211 scheduler is authoritative. The node agent synchronizes this
        # bootstrap capacity over the outbound control channel after startup.
        self.workstations_per_gpu = 1
        self.pool_sizes: dict[str, int] = {}
        self.image = os.environ.get("SIM_EXEC_IMAGE", "robodojo-go-sim:local")
        self.resident_workers = os.environ.get("SIM_EXEC_RESIDENT_WORKER", "1").lower() in {"1", "true", "yes"}
        self.scene_prep_mode = os.environ.get("SIM_EXEC_SCENE_PREP_MODE", "fast")
        if self.scene_prep_mode not in {"fast", "official"}:
            raise ValueError("SIM_EXEC_SCENE_PREP_MODE must be fast or official")
        self.gpu_device_mode = os.environ.get("SIM_EXEC_GPU_DEVICE_MODE", "gpus")
        if self.gpu_device_mode not in {"gpus", "cdi"}:
            raise ValueError("SIM_EXEC_GPU_DEVICE_MODE must be gpus or cdi")
        self.asset_path = _env_mount_path("SIM_EXEC_ASSETS_PATH", str(ROOT / "Assets"))
        self.asset_mount_path = _env_path("SIM_EXEC_ASSETS_SOURCE", str(self.asset_path))
        asset_compat_path = os.environ.get("SIM_EXEC_ASSETS_COMPAT_PATH", "").strip()
        self.asset_compat_path = Path(asset_compat_path).expanduser() if asset_compat_path else None
        if self.asset_compat_path is not None and not self.asset_compat_path.is_absolute():
            raise ValueError("SIM_EXEC_ASSETS_COMPAT_PATH must be an absolute container path")
        self.results_path = _env_path("SIM_EXEC_RESULTS_PATH", str(ROOT / "eval_result"))
        self.cache_path = _env_path("SIM_EXEC_CACHE_PATH", str(Path.home() / ".cache" / "robodojo-sim"))
        self.state_path = _env_path("SIM_EXEC_STATE_PATH", str(ROOT / "var" / "sim_execution.sqlite3"))
        self.log_path = _env_path("SIM_EXEC_LOG_PATH", str(ROOT / "var" / "sim_execution.log"))
        self.policy_access_url = os.environ.get("SIM_EXEC_POLICY_ACCESS_URL", "").rstrip("/")
        self.policy_access_token = os.environ.get("SIM_EXEC_POLICY_ACCESS_TOKEN", "")
        self.policy_start_timeout_s = float(os.environ.get("SIM_EXEC_POLICY_START_TIMEOUT_S", "1250"))
        self.result_api_url = os.environ.get("SIM_EXEC_RESULT_API_URL", "http://127.0.0.1:25542")
        self.result_api_token = os.environ.get("SIM_EXEC_RESULT_API_TOKEN", os.environ.get("SCHEDULER_TOKEN", ""))
        self.result_api_timeout_s = float(os.environ.get("SIM_EXEC_RESULT_API_TIMEOUT_S", "30"))
        self.policy_name = os.environ.get("SIM_EXEC_POLICY_NAME", "")
        self.env_cfg = os.environ.get("SIM_EXEC_ENV_CFG", "arx_x5")
        self.action_type = os.environ.get("SIM_EXEC_ACTION_TYPE", "ee")
        self.container_prefix = os.environ.get("SIM_EXEC_CONTAINER_PREFIX", "robodojo-go-sim")
        self.startup_wait_s = float(os.environ.get("SIM_EXEC_STARTUP_WAIT_S", "10"))
        self.wave_collect_timeout_s = float(os.environ.get("SIM_EXEC_WAVE_COLLECT_TIMEOUT_S", "120"))
        self.memory_stable_samples = int(os.environ.get("SIM_EXEC_MEMORY_STABLE_SAMPLES", "3"))
        self.memory_stable_delta_mib = float(os.environ.get("SIM_EXEC_MEMORY_STABLE_DELTA_MIB", "256"))
        self.memory_sample_interval_s = float(os.environ.get("SIM_EXEC_MEMORY_SAMPLE_INTERVAL_S", "3"))
        self.memory_stable_timeout_s = float(os.environ.get("SIM_EXEC_MEMORY_STABLE_TIMEOUT_S", "180"))
        if not self.gpus:
            raise ValueError("SIM_EXEC_GPU_INDICES must list at least one GPU index")
        if self.memory_stable_samples < 2:
            raise ValueError("SIM_EXEC_MEMORY_STABLE_SAMPLES must be at least 2")
        if self.port < 1 or self.port > 65535:
            raise ValueError("SIM_EXEC_PORT must be between 1 and 65535")
        if self.policy_start_timeout_s <= 0:
            raise ValueError("SIM_EXEC_POLICY_START_TIMEOUT_S must be positive")
        if self.wave_collect_timeout_s < 0:
            raise ValueError("SIM_EXEC_WAVE_COLLECT_TIMEOUT_S cannot be negative")
        for gpu in self.gpus:
            _safe(gpu, "GPU index")

    def workstation_id(self, gpu: str, slot: int = 1) -> str:
        return f"{self.node_id}-gpu-{gpu}-ws-{slot:02d}"

    def workstation_capacity(self, gpu: str) -> int:
        return self.pool_sizes.get(f"{self.node_id}-gpu-{gpu}", self.workstations_per_gpu)

    def workstation_ids(self, gpu: str) -> tuple[str, ...]:
        return tuple(self.workstation_id(gpu, slot) for slot in range(1, self.workstation_capacity(gpu) + 1))

    def workstation_gpu(self, workstation_id: str) -> str | None:
        for gpu in self.gpus:
            prefix = f"{self.node_id}-gpu-{gpu}-ws-"
            suffix = workstation_id.removeprefix(prefix) if workstation_id.startswith(prefix) else ""
            if suffix.isdigit() and 1 <= int(suffix) <= 30:
                return gpu
        return None

    def container_name(self, gpu: str) -> str:
        return f"{self.container_prefix}-gpu-{gpu}"


class Journal:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.db:
            self.db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS commands (
                    command_id TEXT PRIMARY KEY, payload_hash TEXT NOT NULL,
                    command_type TEXT NOT NULL, state TEXT NOT NULL,
                    response_json TEXT NOT NULL, received_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY, event_json TEXT NOT NULL,
                    created_at TEXT NOT NULL, acknowledged INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS executions (
                    execution_id TEXT PRIMARY KEY, command_id TEXT NOT NULL,
                    gpu_index TEXT NOT NULL, workstation_id TEXT NOT NULL,
                    identity_json TEXT NOT NULL, state TEXT NOT NULL,
                    started_at TEXT, finished_at TEXT, result_json TEXT,
                    log_path TEXT, pid INTEGER, wave_id TEXT
                );
                """
            )
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(executions)")}
            if "wave_id" not in columns:
                self.db.execute("ALTER TABLE executions ADD COLUMN wave_id TEXT")

    def accept(self, command: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        command_id = command["command_id"]
        payload_hash = hashlib.sha256(json.dumps(command, sort_keys=True).encode()).hexdigest()
        with self.lock, self.db:
            old = self.db.execute("SELECT * FROM commands WHERE command_id=?", (command_id,)).fetchone()
            if old:
                if old["payload_hash"] != payload_hash:
                    raise ValueError("command_id was already used with a different payload")
                return json.loads(old["response_json"]), False
            response = {"accepted": True, "command_id": command_id, "state": "accepted"}
            self.db.execute(
                "INSERT INTO commands VALUES(?,?,?,?,?,?)",
                (
                    command_id,
                    payload_hash,
                    command["command_type"],
                    "accepted",
                    json.dumps(response),
                    utc_now(),
                ),
            )
            return response, True

    def command_state(self, command_id: str, state: str, response: dict[str, Any] | None = None) -> None:
        with self.lock, self.db:
            self.db.execute(
                "UPDATE commands SET state=?,response_json=? WHERE command_id=?",
                (
                    state,
                    json.dumps(response or {"accepted": True, "command_id": command_id, "state": state}),
                    command_id,
                ),
            )

    def add_event(self, event: dict[str, Any]) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO events(event_id,event_json,created_at) VALUES(?,?,?)",
                (event["event_id"], json.dumps(event, ensure_ascii=False), utc_now()),
            )

    def pending_events(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute("SELECT event_json FROM events WHERE acknowledged=0 ORDER BY created_at").fetchall()
            return [json.loads(row[0]) for row in rows]

    def ack_events(self, event_ids: list[str]) -> None:
        with self.lock, self.db:
            self.db.executemany(
                "UPDATE events SET acknowledged=1 WHERE event_id=?",
                [(event_id,) for event_id in event_ids],
            )

    def executions(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM executions ORDER BY started_at").fetchall()
            return [dict(row) for row in rows]

    def close(self) -> None:
        self.db.close()


class DockerRuntime:
    OWNER_LABEL = "com.robodojo-go-sim.managed"

    def __init__(self, settings: Settings):
        self.settings = settings

    @staticmethod
    def _run(args: list[str], *, check: bool = True, timeout: int = 30) -> str:
        result = subprocess.run(args, text=True, capture_output=True, timeout=timeout)
        if check and result.returncode:
            raise RuntimeError(result.stderr.strip() or f"command failed: {args[0]}")
        return result.stdout.strip()

    def ensure_containers(self) -> None:
        if not self.settings.asset_mount_path.is_dir():
            raise RuntimeError(f"assets directory is not mounted or does not exist: {self.settings.asset_mount_path}")
        self.settings.results_path.mkdir(parents=True, exist_ok=True)
        self.settings.cache_path.mkdir(parents=True, exist_ok=True)
        for gpu in self.settings.gpus:
            self.ensure_container(gpu)

    def ensure_container(self, gpu: str) -> None:
        if gpu not in self.settings.gpus:
            raise ValueError(f"GPU index is not configured: {gpu}")
        if not self.settings.asset_mount_path.is_dir():
            raise RuntimeError(f"assets directory is not mounted or does not exist: {self.settings.asset_mount_path}")
        self.settings.results_path.mkdir(parents=True, exist_ok=True)
        self.settings.cache_path.mkdir(parents=True, exist_ok=True)
        name = self.settings.container_name(gpu)
        found = self._run(
            [
                "docker", "ps", "-aq", "--filter", f"name=^{name}$",
                "--filter", f"label={self.OWNER_LABEL}=true",
            ],
            check=False,
        )
        if found:
            labels = self._run([
                "docker", "inspect", "--format",
                f'{{{{index .Config.Labels "{self.OWNER_LABEL}"}}}}|'
                f'{{{{index .Config.Labels "com.robodojo-go-sim.gpu"}}}}',
                name,
            ])
            if labels != f"true|{gpu}":
                raise RuntimeError(f"managed container labels do not match configured GPU: {name}")
            if self.settings.asset_compat_path is not None:
                destinations = self._run([
                    "docker", "inspect", "--format",
                    '{{range .Mounts}}{{println .Destination}}{{end}}',
                    name,
                ]).splitlines()
                if str(self.settings.asset_compat_path) not in destinations:
                    raise RuntimeError(
                        f"managed simulator container {name} is missing asset compatibility mount "
                        f"{self.settings.asset_compat_path}; stop sim_execution, remove this managed "
                        "container, then start sim_execution again to recreate it"
                    )
            if os.environ.get("SIM_EXEC_ASSETS_SOURCE"):
                mounts = json.loads(self._run(["docker", "inspect", "--format", "{{json .Mounts}}", name]))
                sources = {m["Destination"]: Path(m["Source"]).resolve() for m in mounts}
                expected = {"/workspace/RoboDojo/Assets": self.settings.asset_mount_path,
                            "/root/.cache": self.settings.cache_path}
                if any(sources.get(dest) != path for dest, path in expected.items()):
                    raise RuntimeError(f"{name} has stale data mounts; recreate the idle managed container")
            self._run(["docker", "start", name], check=False)
            return
        mounts = [
            "-v", f"{self.settings.asset_mount_path}:/workspace/RoboDojo/Assets:ro",
            "-v", f"{self.settings.asset_mount_path}:{self.settings.asset_path}:ro",
        ]
        if self.settings.asset_compat_path is not None:
            mounts.extend([
                "-v", f"{self.settings.asset_mount_path}:{self.settings.asset_compat_path}:ro",
            ])
        device = ["--device", f"nvidia.com/gpu={gpu}"] if self.settings.gpu_device_mode == "cdi" else ["--gpus", f"device={gpu}"]
        self._run([
                "docker", "run", "-d", "--name", name,
                "--label", f"{self.OWNER_LABEL}=true", "--label", f"com.robodojo-go-sim.gpu={gpu}",
                *device, "--network", "host", "--ipc", "host", "--shm-size", "16g",
                "-e", "OMNI_KIT_ACCEPT_EULA=YES", "-e", "ACCEPT_EULA=Y", "-e", "PRIVACY_CONSENT=Y",
                *mounts,
                "-v", f"{self.settings.results_path}:/workspace/RoboDojo/eval_result",
                "-v", f"{self.settings.cache_path}:/root/.cache",
                self.settings.image, "bash", "-lc", "while :; do sleep 3600; done",
            ])

    def container_status(self, gpu: str) -> dict[str, Any]:
        name = self.settings.container_name(gpu)
        result = self._run([
            "docker", "inspect", "--format",
            f'{{{{.Id}}}}|{{{{.State.Running}}}}|{{{{.State.Status}}}}|'
            f'{{{{index .Config.Labels "{self.OWNER_LABEL}"}}}}|'
            '{{index .Config.Labels "com.robodojo-go-sim.gpu"}}',
            name,
        ], check=False)
        if not result:
            # Recovery must distinguish a genuinely absent container from an unreachable daemon.
            try:
                found = self._run(["docker", "ps", "-aq", "--filter", f"name=^{name}$"])
                state = "unknown" if found else "missing"
            except (OSError, RuntimeError, subprocess.SubprocessError):
                state = "unavailable"
            return {"container_id": name, "state": state, "running": False}
        parts = result.split("|", 4)
        if len(parts) != 5 or parts[3] != "true" or parts[4] != gpu:
            return {"container_id": name, "state": "unmanaged_name_conflict", "running": False}
        return {"container_id": parts[0][:16], "running": parts[1] == "true", "state": parts[2]}

    def gpu_access_status(self, gpu: str) -> tuple[bool, str | None]:
        name = self.settings.container_name(gpu)
        try:
            result = subprocess.run(
                ["docker", "exec", name, "nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                text=True, capture_output=True, timeout=8,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, str(exc)
        gpu_ids = [line.strip() for line in result.stdout.splitlines() if line.strip().startswith("GPU-")]
        if result.returncode or not gpu_ids:
            detail = (result.stderr or result.stdout or "nvidia-smi returned no GPU devices").strip()
            return False, detail[:1000]
        return True, None

    def stop_container(self, gpu: str) -> None:
        name = self.settings.container_name(gpu)
        labels = self._run(
            ["docker", "inspect", "--format",
             f'{{{{index .Config.Labels "{self.OWNER_LABEL}"}}}}|'
             '{{index .Config.Labels "com.robodojo-go-sim.gpu"}}', name],
            check=False,
        )
        expected = f"true|{gpu}"
        if labels == expected:
            self._run(["docker", "stop", "--time", "20", name], check=False, timeout=30)

    def remove_container(self, gpu: str) -> None:
        name = self.settings.container_name(gpu)
        labels = self._run(
            ["docker", "inspect", "--format",
             f'{{{{index .Config.Labels "{self.OWNER_LABEL}"}}}}|'
             '{{index .Config.Labels "com.robodojo-go-sim.gpu"}}', name],
            check=False,
        )
        if not labels:
            return
        if labels != f"true|{gpu}":
            raise RuntimeError(f"refusing to remove unmanaged container or GPU label mismatch: {name}")
        self._run(["docker", "rm", "-f", name], timeout=60)

    def recreate_containers(self) -> None:
        for gpu in self.settings.gpus:
            self.stop_container(gpu)
            self.remove_container(gpu)
            self.ensure_container(gpu)

    def start_eval(self, gpu: str, payload: dict[str, Any], log_path: Path) -> subprocess.Popen:
        access_url = self.settings.policy_access_url
        if not access_url or not payload.get("policy_session_id"):
            raise RuntimeError("Policy Access URL and session ID are required for execution")
        parsed = urllib.parse.urlparse(SESSION_POLICY_CLI_PLACEHOLDER)
        if parsed.scheme != "ws" or not parsed.hostname or not parsed.port:
            raise ValueError("invalid internal policy CLI placeholder")
        task = _safe(payload["task_name"], "task_name")
        policy = _safe(
            payload.get("policy_name") or self.settings.policy_name or payload["policy_id"],
            "policy_name",
        )
        seed = str(int(payload.get("seed", 0)))
        simulation_run_id = _safe(payload["simulation_run_id"], "simulation_run_id")
        additional_info = _additional_info(payload)
        pid_file = f"/tmp/robodojo-exec-{simulation_run_id}.pid"
        lifecycle_file = f"/workspace/RoboDojo/eval_result/_runtime/{simulation_run_id}.json"
        scene_ready_file = f"/workspace/RoboDojo/eval_result/_runtime/{simulation_run_id}.scene_ready.json"
        progress_file = f"/workspace/RoboDojo/eval_result/_runtime/{simulation_run_id}.progress"
        session_env = ""
        if payload.get("policy_session_id"):
            session_id = _safe(payload["policy_session_id"], "policy_session_id")
            access_env = ""
            if access_url:
                access_env = (
                    f"ROBODOJO_POLICY_ACCESS_URL={shlex.quote(access_url)} "
                    f"ROBODOJO_POLICY_ACCESS_TOKEN={shlex.quote(self.settings.policy_access_token)} "
                )
            session_env = f"ROBODOJO_POLICY_SESSION_ID={shlex.quote(session_id)} {access_env}"
        host_lifecycle = self.settings.results_path / "_runtime" / f"{simulation_run_id}.json"
        host_lifecycle.parent.mkdir(parents=True, exist_ok=True)
        host_lifecycle.unlink(missing_ok=True)
        (host_lifecycle.parent / f"{simulation_run_id}.scene_ready.json").unlink(missing_ok=True)
        (host_lifecycle.parent / f"{simulation_run_id}.progress").unlink(missing_ok=True)
        command_line = " ".join(shlex.quote(value) for value in (
            "bash", "scripts/robodojo.sh", "client", "--task", task, "--policy-name", policy,
            "--policy-host", parsed.hostname, "--policy-port", str(parsed.port), "--env-cfg", self.settings.env_cfg,
            "--env-gpu", "0", "--seed", seed, "--ckpt", "external", "--action-type", self.settings.action_type,
            "--eval-num", "1", "--connect-timeout", "10", "--additional-info", additional_info,
        ))
        command = [
            "docker", "exec", "-i", self.settings.container_name(gpu),
            "bash", "-lc",
            "source /root/miniconda3/etc/profile.d/conda.sh && conda activate RoboDojo && "
            f"echo $$ > {shlex.quote(pid_file)} && exec env "
            f"ROBODOJO_RUN_ID={shlex.quote(simulation_run_id)} "
            f"ROBODOJO_SCENE_PREP_MODE={self.settings.scene_prep_mode} "
            f"ROBODOJO_LIFECYCLE_PATH={shlex.quote(lifecycle_file)} "
            f"ROBODOJO_SCENE_READY_PATH={shlex.quote(scene_ready_file)} "
            f"ROBODOJO_PROGRESS_PATH={shlex.quote(progress_file)} {session_env}{command_line}",
        ]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = log_path.open("ab", buffering=0)
        try:
            return subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            log.close()

    def start_eval_wave(
        self, gpu: str, wave_id: str, members: list[dict[str, Any]], log_path: Path,
    ) -> subprocess.Popen:
        if not members:
            raise ValueError("an execution wave must contain at least one member")
        task_names = {member["payload"]["task_name"] for member in members}
        policy_ids = {member["payload"].get("policy_id") for member in members}
        session_ids = [member["payload"].get("policy_session_id") for member in members]
        if len(task_names) != 1 or len(policy_ids) != 1 or None in policy_ids:
            raise ValueError("each task-group worker must use one task and policy")
        if any(not isinstance(session_id, str) or not session_id for session_id in session_ids):
            raise ValueError("every execution in a wave must have a policy session")
        if len(set(session_ids)) != len(session_ids):
            raise ValueError("policy sessions in a wave must be unique")
        if not self.settings.policy_access_url:
            raise RuntimeError("SIM_EXEC_POLICY_ACCESS_URL is required for wave execution")
        base = members[0]["payload"]
        parsed = urllib.parse.urlparse(SESSION_POLICY_CLI_PLACEHOLDER)
        if parsed.scheme != "ws" or not parsed.hostname or not parsed.port:
            raise ValueError("invalid internal policy CLI placeholder")
        wave_id = _safe(wave_id, "wave_id")
        manifest_host = self.settings.results_path / "_runtime" / "waves" / f"{wave_id}.json"
        manifest_host.parent.mkdir(parents=True, exist_ok=True)
        manifest_container = f"/workspace/RoboDojo/eval_result/_runtime/waves/{wave_id}.json"
        manifest = {
            "wave_id": wave_id,
            "task_name": base["task_name"],
            "items": [
                {
                    "execution_id": member["payload"]["execution_id"],
                    "simulation_run_id": member["payload"]["simulation_run_id"],
                    "workstation_id": member["payload"]["workstation_id"],
                    "policy_session_id": member["payload"]["policy_session_id"],
                    "seed": int(member["payload"].get("seed", 0)),
                    "layout_id": member["payload"].get("layout_id"),
                    "cancel_path": (
                        f"/workspace/RoboDojo/eval_result/_runtime/cancel/"
                        f"{member['payload']['simulation_run_id']}.json"
                    ),
                    "marker_path": (
                        f"/workspace/RoboDojo/eval_result/_runtime/"
                        f"{member['payload']['simulation_run_id']}.json"
                    ),
                    "scene_ready_path": (
                        f"/workspace/RoboDojo/eval_result/_runtime/"
                        f"{member['payload']['simulation_run_id']}.scene_ready.json"
                    ),
                    "progress_path": (
                        f"/workspace/RoboDojo/eval_result/_runtime/"
                        f"{member['payload']['simulation_run_id']}.progress"
                    ),
                }
                for member in members
            ],
        }
        temporary = manifest_host.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, manifest_host)

        task = _safe(base["task_name"], "task_name")
        policy = _safe(
            base.get("policy_name") or self.settings.policy_name or base["policy_id"], "policy_name",
        )
        seed = str(int(base.get("seed", 0)))
        pid_file = f"/tmp/robodojo-wave-{wave_id}.pid"
        command_line = " ".join(shlex.quote(value) for value in (
            "bash", "scripts/robodojo.sh", "client", "--task", task, "--policy-name", policy,
            "--policy-host", parsed.hostname, "--policy-port", str(parsed.port), "--env-cfg",
            self.settings.env_cfg, "--env-gpu", "0", "--seed", seed, "--ckpt", "external",
            "--action-type", self.settings.action_type, "--eval-num", str(len(members)),
            "--connect-timeout", "10", "--additional-info", f"run_id={wave_id}",
        ))
        command = [
            "docker", "exec", "-i", self.settings.container_name(gpu), "bash", "-lc",
            "source /root/miniconda3/etc/profile.d/conda.sh && conda activate RoboDojo && "
            f"echo $$ > {shlex.quote(pid_file)} && exec env "
            "-u ROBODOJO_POLICY_SESSION_ID "
            f"ROBODOJO_RUN_ID={shlex.quote(wave_id)} "
            f"ROBODOJO_SCENE_PREP_MODE={self.settings.scene_prep_mode} "
            f"ROBODOJO_NUM_ENVS={len(members)} "
            f"ROBODOJO_WAVE_MANIFEST_PATH={shlex.quote(manifest_container)} "
            f"ROBODOJO_LIFECYCLE_PATH=/workspace/RoboDojo/eval_result/_runtime/waves/{wave_id}.lifecycle.json "
            f"ROBODOJO_POLICY_ACCESS_URL={shlex.quote(self.settings.policy_access_url)} "
            f"ROBODOJO_POLICY_ACCESS_TOKEN={shlex.quote(self.settings.policy_access_token)} "
            f"EVAL_NUM={len(members)} "
            f"{command_line}",
        ]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = log_path.open("ab", buffering=0)
        try:
            return subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        finally:
            log.close()

    def signal_execution(self, gpu: str, simulation_run_id: str, sig: str = "TERM") -> None:
        simulation_run_id = _safe(simulation_run_id, "simulation_run_id")
        pid_file = f"/tmp/robodojo-exec-{simulation_run_id}.pid"
        self._run([
            "docker", "exec", self.settings.container_name(gpu), "bash", "-lc",
            """
            pid_file="$1"
            expected_run="$2"
            signal_name="$3"
            test -s "$pid_file" || exit 0
            root_pid="$(cat "$pid_file")"
            test -r "/proc/$root_pid/environ" || exit 0
            tr '\\0' '\\n' <"/proc/$root_pid/environ" | grep -Fxq "ROBODOJO_RUN_ID=$expected_run" || exit 0
            signal_tree() {
              local parent="$1" child
              while read -r child; do
                test -n "$child" && signal_tree "$child"
              done < <(pgrep -P "$parent" 2>/dev/null || true)
              kill -"$signal_name" "$parent" 2>/dev/null || true
            }
            signal_tree "$root_pid"
            if [ "$signal_name" = "KILL" ]; then
              rm -f "$pid_file"
            fi
            """,
            "runtime-signal", pid_file, simulation_run_id, sig,
        ], check=False)

    def signal_wave(self, gpu: str, wave_id: str, sig: str = "TERM") -> None:
        """Signal the single EvalEnv process that owns a multi-workstation wave."""
        wave_id = _safe(wave_id, "wave_id")
        pid_file = f"/tmp/robodojo-wave-{wave_id}.pid"
        self._run([
            "docker", "exec", self.settings.container_name(gpu), "bash", "-lc",
            """
            pid_file="$1"
            expected_run="$2"
            signal_name="$3"
            test -s "$pid_file" || exit 0
            root_pid="$(cat "$pid_file")"
            test -r "/proc/$root_pid/environ" || exit 0
            tr '\\0' '\\n' <"/proc/$root_pid/environ" | grep -Fxq "ROBODOJO_RUN_ID=$expected_run" || exit 0
            signal_tree() {
              local parent="$1" child
              while read -r child; do
                test -n "$child" && signal_tree "$child"
              done < <(pgrep -P "$parent" 2>/dev/null || true)
              kill -"$signal_name" "$parent" 2>/dev/null || true
            }
            signal_tree "$root_pid"
            if [ "$signal_name" = "KILL" ]; then
              rm -f "$pid_file"
            fi
            """,
            "runtime-signal-wave", pid_file, wave_id, sig,
        ], check=False)

    def terminate_execution(self, gpu: str, simulation_run_id: str, grace_s: float = 3.0) -> bool:
        """Stop only the process tree still owned by this run and confirm it exited."""
        self._terminate_marked_process(gpu, f"exec-{_safe(simulation_run_id, 'simulation_run_id')}",
                                       simulation_run_id, grace_s)
        return True

    def terminate_wave(self, gpu: str, wave_id: str, grace_s: float = 3.0) -> bool:
        """Stop a wave once, using its run identity marker as the ownership check."""
        self._terminate_marked_process(gpu, f"wave-{_safe(wave_id, 'wave_id')}", wave_id, grace_s)
        return True

    def _terminate_marked_process(self, gpu: str, marker_suffix: str, run_id: str, grace_s: float) -> None:
        if gpu not in self.settings.gpus:
            raise ValueError(f"GPU index is not configured: {gpu}")
        marker = f"/tmp/robodojo-{marker_suffix}.pid"
        self._run([
            "docker", "exec", self.settings.container_name(gpu), "bash", "-lc",
            """
            marker="$1" expected_run="$2" grace="$3"
            test -s "$marker" || exit 0
            root_pid="$(cat "$marker")"
            if ! test -r "/proc/$root_pid/environ" || ! tr '\\0' '\\n' <"/proc/$root_pid/environ" | grep -Fxq "ROBODOJO_RUN_ID=$expected_run"; then
              rm -f "$marker"
              exit 0
            fi
            signal_tree() {
              local parent="$1" signal="$2" child
              while read -r child; do test -n "$child" && signal_tree "$child" "$signal"; done < <(pgrep -P "$parent" 2>/dev/null || true)
              kill -"$signal" "$parent" 2>/dev/null || true
            }
            signal_tree "$root_pid" TERM
            deadline=$((SECONDS + grace))
            while kill -0 "$root_pid" 2>/dev/null && (( SECONDS < deadline )); do sleep 0.2; done
            if kill -0 "$root_pid" 2>/dev/null; then signal_tree "$root_pid" KILL; fi
            deadline=$((SECONDS + 5))
            while kill -0 "$root_pid" 2>/dev/null && (( SECONDS < deadline )); do sleep 0.2; done
            if kill -0 "$root_pid" 2>/dev/null; then exit 2; fi
            rm -f "$marker"
            """,
            "runtime-terminate", marker, run_id, str(max(0, int(grace_s))),
        ], check=True, timeout=max(15, int(grace_s) + 10))

    def clear_execution_marker(self, gpu: str, simulation_run_id: str) -> None:
        simulation_run_id = _safe(simulation_run_id, "simulation_run_id")
        self._run([
            "docker", "exec", self.settings.container_name(gpu), "rm", "-f",
            f"/tmp/robodojo-exec-{simulation_run_id}.pid",
        ], check=False)

    def clear_wave_marker(self, gpu: str, wave_id: str) -> None:
        wave_id = _safe(wave_id, "wave_id")
        self._run([
            "docker", "exec", self.settings.container_name(gpu), "rm", "-f",
            f"/tmp/robodojo-wave-{wave_id}.pid",
        ], check=False)


class RuntimeService:
    def __init__(self, settings: Settings, docker: DockerRuntime | None = None, journal: Journal | None = None):
        self.settings = settings
        self.docker = docker or DockerRuntime(settings)
        self.station_workers = None
        if isinstance(self.docker, DockerRuntime) and getattr(settings, "resident_workers", False):
            from .station_worker import StationWorkers
            self.station_workers = StationWorkers(self.docker)
        self.journal = journal or Journal(settings.state_path)
        self.result_publisher = ResultPublisher(
            settings.result_api_url, settings.result_api_token, settings.result_api_timeout_s,
        )
        self.lock = threading.RLock()
        self.active: dict[str, dict[str, Any]] = {}
        self.unresolved: dict[str, dict[str, Any]] = {}
        self._reclaiming: set[str] = set()
        self._capacity_configured = False
        self._ready_containers: set[str] = set()
        self._container_wakeup = threading.Event()
        self._container_thread: Thread | None = None
        self._release_recovery_stop = threading.Event()
        self._release_recovery_thread: Thread | None = None
        for row in self.journal.executions():
            if row["state"] in {
                "accepted", "preparing", "scene_ready", "running", "stopping", "unhealthy",
                "succeeded_unreleased", "failed_unreleased", "exception_unreleased", "stopped_unreleased",
            }:
                self.unresolved[row["execution_id"]] = {**row, "state": "unknown"}

    def start(self) -> None:
        self._recover_interrupted_executions()
        if self._container_thread is None:
            self._container_thread = Thread(target=self._container_loop, name="sim-gpu-containers", daemon=True)
            self._container_thread.start()
        if self._release_recovery_thread is None:
            self._release_recovery_thread = Thread(
                target=self._release_recovery_loop, name="sim-release-recovery", daemon=True,
            )
            self._release_recovery_thread.start()

    def _recover_interrupted_executions(self) -> None:
        """Reconcile journaled work after a manager restart before advertising readiness."""
        states = {"accepted", "preparing", "scene_ready", "running", "stopping", "unhealthy"}
        for row in self.journal.executions():
            if row["state"] not in states:
                continue
            execution_id = row["execution_id"]
            payload = self._payload_from_unresolved(execution_id, row, row)
            gpu = row["gpu_index"]
            run_id = payload.get("simulation_run_id")
            if not run_id:
                LOG.error("execution_recovery_missing_run_id execution_id=%s", execution_id)
                continue
            try:
                container = self.docker.container_status(gpu)
                if not container["running"] and container["state"] not in {"missing", "exited", "created", "dead"}:
                    raise RuntimeError(f"cannot confirm managed container state for GPU {gpu}")
                wave_id = row.get("wave_id") or self._find_wave_id(execution_id)
                if container["running"] and wave_id:
                    if not row.get("wave_id"):
                        with self.journal.lock, self.journal.db:
                            self.journal.db.execute(
                                "UPDATE executions SET wave_id=? WHERE execution_id=?",
                                (wave_id, execution_id),
                            )
                    terminate_wave = getattr(self.docker, "terminate_wave", None)
                    if terminate_wave is None:
                        raise RuntimeError("Docker runtime cannot verify and stop an orphaned wave")
                    terminate_wave(gpu, wave_id)
                    clear_wave = getattr(self.docker, "clear_wave_marker", None)
                    if clear_wave:
                        clear_wave(gpu, wave_id)
                elif container["running"]:
                    terminate = getattr(self.docker, "terminate_execution", None)
                    if terminate is None:
                        raise RuntimeError("Docker runtime cannot verify and stop an orphaned execution")
                    if terminate(gpu, run_id) is False:
                        raise RuntimeError("execution process exit was not confirmed")
                clear_marker = getattr(self.docker, "clear_execution_marker", None)
                if container["running"] and clear_marker:
                    clear_marker(gpu, run_id)
                marker = self._episode_terminal_event(run_id)
                if wave_id and wave_id.startswith("resident_") and marker and marker["event_type"] == "episode_finished":
                    finished_at = marker["occurred_at"]
                    started_at = marker.get("episode_started_at") or row.get("started_at")
                    duration = self._duration(started_at, finished_at)
                    report = self._read_result(payload) if payload.get("task_name") else None
                    result = {"success": bool(marker["success"]), "score": marker.get("score"),
                              "source": "robodojo_result", "simulation_run_id": run_id,
                              "started_at": started_at, "finished_at": finished_at, "duration_seconds": duration}
                    final_state = "succeeded" if result["success"] else "failed"
                    self.emit("execution_finished", payload, command_id=row["command_id"], result=result,
                              finished_at=finished_at, duration_seconds=duration,
                              event_id=f"evt_execution_finished_{execution_id}")
                    if report:
                        self._publish_result(payload, {**report, **result}, row["log_path"])
                    self.journal.command_state(row["command_id"], "completed")
                    with self.journal.lock, self.journal.db:
                        self.journal.db.execute(
                            "UPDATE executions SET state=?,finished_at=?,result_json=? WHERE execution_id=?",
                            (final_state + "_unreleased", finished_at, json.dumps(result), execution_id),
                        )
                    self._end_policy_session(payload)
                    self._remember_unresolved(execution_id, payload, {**row, "state": final_state + "_unreleased"})
                    continue
                finished_at = utc_now()
                result = {"success": False, "source": "robodojo_runtime",
                          "error": {"code": "runtime_restarted", "message": "runtime restarted before execution completed"},
                          "finished_at": finished_at}
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute(
                        "UPDATE executions SET state='stopped_unreleased',finished_at=?,result_json=? WHERE execution_id=?",
                        (finished_at, json.dumps(result), execution_id),
                    )
                    self.journal.db.execute(
                        "UPDATE commands SET state='completed' WHERE command_id=?", (row["command_id"],),
                    )
                self._end_policy_session(payload, status="execution_stopped")
                self.emit("execution_stopped", payload, command_id=row["command_id"],
                          finished_at=finished_at, duration_seconds=self._duration(row.get("started_at"), finished_at),
                          event_id=f"evt_execution_stopped_{execution_id}")
                self._remember_unresolved(execution_id, payload, {**row, "state": "stopped_unreleased"})
                LOG.warning("execution_recovered_as_stopped execution_id=%s wave_id=%s",
                            execution_id, wave_id)
            except Exception:
                LOG.exception("execution_recovery_failed execution_id=%s", execution_id)

    def _find_wave_id(self, execution_id: str) -> str | None:
        manifests = self.settings.results_path / "_runtime" / "waves"
        if not manifests.is_dir():
            return None
        for path in manifests.glob("wave_*.json"):
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if any(isinstance(item, dict) and item.get("execution_id") == execution_id
                   for item in document.get("items", [])):
                return document.get("wave_id")
        return None

    def close(self) -> None:
        self._release_recovery_stop.set()
        self._container_wakeup.set()
        if self._container_thread is not None:
            self._container_thread.join(timeout=5)
        if self._release_recovery_thread is not None:
            self._release_recovery_thread.join(timeout=5)
        self.journal.close()

    def _container_loop(self) -> None:
        while not self._release_recovery_stop.is_set():
            self._container_wakeup.clear()
            self._sync_containers()
            self._container_wakeup.wait(5)

    def _sync_containers(self) -> None:
        if not self._capacity_configured:
            return
        for gpu in self.settings.gpus:
            if self._release_recovery_stop.is_set():
                return
            try:
                running = self.docker.container_status(gpu)["running"]
                with self.lock:
                    enabled = self.settings.workstation_capacity(gpu) > 0
                    if enabled and running and (gpu in self._ready_containers or not os.environ.get("SIM_EXEC_ASSETS_SOURCE")):
                        self._ready_containers.add(gpu)
                        continue
                    self._ready_containers.discard(gpu)
                    if not enabled and (not running or gpu in self.active or any(
                        row.get("gpu_index") == gpu for row in self.unresolved.values()
                    )):
                        continue
                # Docker calls may take seconds. Heartbeats and other GPUs must stay responsive.
                if enabled:
                    self.docker.ensure_container(gpu)
                    if self.docker.container_status(gpu)["running"]:
                        with self.lock:
                            if self.settings.workstation_capacity(gpu) > 0:
                                self._ready_containers.add(gpu)
                else:
                    self.docker.stop_container(gpu)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                LOG.exception("container_capacity_sync_failed gpu_index=%s", gpu)

    def _release_recovery_loop(self) -> None:
        while not self._release_recovery_stop.is_set():
            self._retry_unreleased_executions()
            if self._release_recovery_stop.wait(10):
                return

    def _retry_unreleased_executions(self) -> None:
        unreleased_states = {"succeeded_unreleased", "failed_unreleased", "exception_unreleased", "stopped_unreleased"}
        for row in self.journal.executions():
            if self._release_recovery_stop.is_set():
                return
            if row["state"] not in unreleased_states:
                continue
            with self.lock:
                active = self.active.get(row["gpu_index"])
                active_ids = {member["identity"]["execution_id"] for member in active.get("members", [])} \
                    if active and "members" in active else (
                        {active["identity"]["execution_id"]} if active else set()
                    )
                if row["execution_id"] in active_ids:
                    continue
            try:
                final_state = row["state"].removesuffix("_unreleased")
                memory_free = (
                    self._gpu_free_memory(row["gpu_index"])
                    if final_state == "stopped"
                    else self._wait_for_stable_gpu_free(
                        row["gpu_index"], cancel=self._release_recovery_stop,
                    )
                )
            except Exception:
                LOG.exception("execution_release_retry_failed execution_id=%s", row["execution_id"])
                continue
            if memory_free is None:
                if not self._release_recovery_stop.is_set():
                    LOG.warning("execution_release_retry_waiting execution_id=%s gpu_index=%s",
                                row["execution_id"], row["gpu_index"])
                continue
            identity = json.loads(row["identity_json"])
            payload = {
                **identity,
                "execution_id": row["execution_id"],
                "workstation_id": row["workstation_id"],
                "resource_pool_id": identity.get("resource_pool_id"),
            }
            if not self._complete_release(payload, final_state, memory_free):
                continue
            LOG.info("execution_release_retry_completed execution_id=%s state=%s gpu_index=%s",
                     row["execution_id"], final_state, row["gpu_index"])

    def _complete_release(
        self, payload: dict[str, Any], final_state: str, memory_free: float, *, allow_active: bool = False,
    ) -> bool:
        execution_id = payload["execution_id"]
        gpu = self.settings.workstation_gpu(payload["workstation_id"])
        if gpu is None:
            return False
        unreleased_state = f"{final_state}_unreleased"
        with self.lock:
            active = self.active.get(gpu)
            active_ids = {member["identity"]["execution_id"] for member in active.get("members", [])} \
                if active and "members" in active else ({active["identity"]["execution_id"]} if active else set())
            if execution_id in active_ids and not allow_active:
                return False
            if active and active.get("state") != "resident" and active_ids and execution_id not in active_ids:
                return False
            with self.journal.lock:
                row = self.journal.db.execute(
                    "SELECT state FROM executions WHERE execution_id=?", (execution_id,),
                ).fetchone()
            if row is None or row["state"] != unreleased_state:
                return False
            self.emit(
                "execution_released", payload,
                resource_pool_id=payload["resource_pool_id"], memory_free_mib=memory_free,
                observed_at=utc_now(), final_state=final_state,
                event_id=f"evt_execution_released_{execution_id}_{final_state}",
            )
            with self.journal.lock, self.journal.db:
                self.journal.db.execute(
                    "UPDATE executions SET state=? WHERE execution_id=? AND state=?",
                    (final_state, execution_id, unreleased_state),
                )
            if active and active.get("state") == "resident":
                active["members"][:] = [m for m in active["members"] if m["identity"]["execution_id"] != execution_id]
            if not active or not active.get("members"):
                self.active.pop(gpu, None)
            self.unresolved.pop(execution_id, None)
            return True

    def _payload_from_unresolved(self, execution_id: str, entry: dict[str, Any], row: dict[str, Any] | None = None) -> dict[str, Any]:
        """Rebuild the event payload for an execution recovered after a restart.

        ``active`` contains the original command payload, while ``unresolved``
        entries created during startup only contain the durable journal row.
        Stop/reconcile must therefore use the identity persisted in
        ``identity_json`` instead of silently treating the execution as gone.
        """
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
        identity = entry.get("identity") if isinstance(entry.get("identity"), dict) else {}
        if not identity:
            raw_identity = entry.get("identity_json")
            if isinstance(raw_identity, str):
                try:
                    parsed = json.loads(raw_identity)
                    if isinstance(parsed, dict):
                        identity = parsed
                except json.JSONDecodeError:
                    LOG.warning("unresolved_identity_invalid execution_id=%s", execution_id)
        if row:
            identity = {**identity, **{
                key: row.get(key) for key in ("execution_id", "workstation_id")
                if row.get(key) is not None
            }}
        payload = {**identity, **payload}
        payload.setdefault("execution_id", execution_id)
        if row:
            payload.setdefault("workstation_id", row.get("workstation_id"))
        return payload

    def _remember_unresolved(self, execution_id: str, payload: dict[str, Any], row: dict[str, Any] | None = None) -> None:
        entry = {**payload, "payload": payload, "execution_id": execution_id, "state": "unknown"}
        if row:
            entry.update(row)
        entry["payload"] = payload
        with self.lock:
            self.unresolved[execution_id] = entry

    def _try_release_unresolved(self, payload: dict[str, Any], final_state: str) -> bool:
        """Release a terminal orphan when the GPU has a stable free-memory sample."""
        gpu = self.settings.workstation_gpu(payload["workstation_id"])
        if gpu is None:
            return False
        memory_free = self._gpu_free_memory(gpu) if final_state == "stopped" else self._wait_for_stable_gpu_free(gpu)
        if memory_free is None:
            LOG.warning("execution_release_deferred execution_id=%s terminal_state=%s",
                        payload.get("execution_id"), final_state)
            return False
        return self._complete_release(payload, final_state, memory_free, allow_active=True)

    def status(self) -> dict[str, Any]:
        processes = []
        pools = []
        stations = []
        with self.lock:
            configured = self._capacity_configured
            all_ready = configured
            default_capacity = self.settings.workstations_per_gpu if configured else None
            pool_sizes = self.settings.pool_sizes.copy()
            configured_ids = {gpu: self.settings.workstation_ids(gpu) if configured else () for gpu in self.settings.gpus}
            ready_containers = self._ready_containers.copy()
        for gpu in self.settings.gpus:
            container = self.docker.container_status(gpu)
            with self.lock:
                active = self.active.get(gpu)
                reclaiming = gpu in self._reclaiming
                unknowns = {item.get("workstation_id"): item for item in self.unresolved.values()
                            if item.get("gpu_index") == gpu}
            # A failed Docker probe must never be proof that another runtime
            # can acquire this GPU. Preserve the physical container verdict.
            release_confirmed = (container.get("running") is False
                                 and container.get("state") in {"exited", "dead", "missing"}
                                 and not active and not unknowns)
            if not active and not unknowns and (not configured_ids[gpu] or gpu not in ready_containers):
                if not configured or configured_ids[gpu]:
                    state = "starting"
                    all_ready = False
                else:
                    state = "stopping" if container["running"] else "stopped" if release_confirmed else "error"
                    if state == "error":
                        all_ready = False
                processes.append({"process_id": f"container-{container['container_id']}", "gpu_index": gpu,
                                  "state": state, "runtime_kind": "managed_container", "container_id": container["container_id"],
                                  "container_state": container.get("state"), "release_confirmed": release_confirmed})
                pools.append({"gpu_id": f"host-gpu-{gpu}", "gpu_index": gpu})
                continue
            gpu_probe = getattr(self.docker, "gpu_access_status", None)
            gpu_available, gpu_error = gpu_probe(gpu) if gpu_probe and container["running"] else (
                bool(container["running"]), None if container["running"] else "managed container is not running",
            )
            process_id = f"container-{container['container_id']}"
            state = "error" if not container["running"] or not gpu_available or unknowns else (
                "running" if active else "ready"
            )
            all_ready = all_ready and container["running"] and gpu_available and not unknowns and (
                not configured_ids[gpu] or gpu in ready_containers
            )
            processes.append({"process_id": process_id, "gpu_index": gpu, "state": state,
                              "runtime_kind": "managed_container", "container_id": container["container_id"],
                              "container_state": container.get("state"), "release_confirmed": release_confirmed,
                              "gpu_available": gpu_available, "gpu_error": gpu_error})
            pools.append({"gpu_id": f"host-gpu-{gpu}", "gpu_index": gpu,
                          "gpu_available": gpu_available, "gpu_error": gpu_error,
                          **({"memory_stable": False} if reclaiming else {})})
            active_members = {
                member["identity"].get("workstation_id"): member
                for member in active.get("members", [])
            } if active and "members" in active else (
                {active["identity"].get("workstation_id"): active} if active else {}
            )
            visible_ids = set(configured_ids[gpu]) | set(active_members) | set(unknowns)
            for workstation_id in sorted(visible_ids):
                member = active_members.get(workstation_id)
                unknown = unknowns.get(workstation_id)
                station = {"workstation_id": workstation_id, "gpu_index": gpu,
                           "process_id": process_id,
                           "state": (member.get("workstation_state", "preparing") if member else
                                     "unhealthy" if unknown else
                                     "idle" if container["running"] and gpu_available else "error")}
                if member:
                    station.update(member["identity"])
                elif unknown:
                    station.update({"execution_id": unknown.get("execution_id"), "state": "unhealthy"})
                stations.append(station)
        return {"ready": all_ready, "workstations_per_gpu": default_capacity, "pool_sizes": pool_sizes,
                "processes": processes, "resource_pools": pools,
                "workstations": stations, "runtime_version": "0.1.0",
                "resident_stations": self.station_workers is not None,
                **({"scene_routing": self.station_workers.scene_routing()} if self.station_workers is not None else {}),
                "warm_worker_pools": self.station_workers.ready_pools() if self.station_workers is not None else []}

    def _reclaim_idle_worker(self, payload):
        gpu = next((g for g in self.settings.gpus
                    if payload.get("resource_pool_id") == f"{self.settings.node_id}-gpu-{g}"), None)
        generation = payload.get("generation")
        reserve = payload.get("reserve_mib")
        if (gpu is None or not isinstance(generation, str) or not re.fullmatch(r"resident_[0-9a-f]{32}", generation)
                or type(reserve) not in (int, float) or not math.isfinite(reserve) or reserve <= 0):
            return {"error": {"code": "invalid_command", "message": "invalid idle worker request"}}, 400
        with self.lock:
            if (self.station_workers is None or gpu in self._reclaiming or gpu in self.active
                    or any(row.get("gpu_index") == gpu for row in self.unresolved.values())):
                return {"accepted": False, "message": "worker is busy or unavailable"}, 200
            self._reclaiming.add(gpu)
        try:
            free = self._gpu_free_memory(gpu)
            if free is None or not 0 <= free < reserve:
                return {"accepted": False, "message": "memory pressure no longer confirmed"}, 200
            if not self.station_workers.reclaim_idle(gpu, generation):
                return {"accepted": False, "message": "idle worker no longer matches"}, 200
            LOG.info("idle_worker_reclaimed gpu_index=%s generation=%s free_mib=%s reserve_mib=%s",
                     gpu, generation, free, reserve)
            return {"accepted": True}, 200
        except Exception as exc:
            LOG.exception("idle_worker_reclaim_failed gpu_index=%s generation=%s", gpu, generation)
            return {"accepted": False, "message": str(exc)}, 200
        finally:
            with self.lock:
                self._reclaiming.discard(gpu)

    def command(self, command: dict[str, Any]) -> tuple[dict[str, Any], int]:
        if not isinstance(command, dict):
            return {"error": {"code": "invalid_command", "message": "JSON object required"}}, 400
        command_id = command.get("command_id")
        command_type = command.get("command_type")
        payload = command.get("payload")
        if not isinstance(command_id, str) or not IDENTIFIER.fullmatch(command_id):
            return {"error": {"code": "invalid_command", "message": "valid command_id required"}}, 400
        if command_type == "reclaim_idle_worker":
            if command.get("node_id") != self.settings.node_id or not isinstance(payload, dict):
                return {"error": {"code": "invalid_command", "message": "invalid reclaim envelope"}}, 400
            return self._reclaim_idle_worker(payload)
        if command_type == "configure_workstations":
            if command.get("node_id") != self.settings.node_id or not isinstance(payload, dict):
                return {"error": {"code": "invalid_command", "message": "invalid capacity envelope"}}, 400
            capacity = payload.get("workstations_per_gpu")
            if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= 30:
                return {"error": {"code": "invalid_command", "message": "capacity must be between 1 and 30"}}, 400
            pool_sizes = payload.get("pool_sizes", {})
            known_pools = {f"{self.settings.node_id}-gpu-{gpu}" for gpu in self.settings.gpus}
            if not isinstance(pool_sizes, dict) or any(
                pool_id not in known_pools or type(size) is not int or not 0 <= size <= 30
                for pool_id, size in pool_sizes.items()
            ):
                return {"error": {"code": "invalid_command", "message": "invalid per-GPU workstation capacity"}}, 400
            if not isinstance(payload.get("revision"), str):
                return {"error": {"code": "invalid_command", "message": "capacity revision is required"}}, 400
            with self.lock:
                try:
                    self.journal.accept(command)
                except ValueError as exc:
                    return {"error": {"code": "invalid_command", "message": str(exc)}}, 400
                self.settings.workstations_per_gpu = capacity
                self.settings.pool_sizes = pool_sizes.copy()
                self._capacity_configured = True
                self._ready_containers.intersection_update(gpu for gpu in self.settings.gpus
                                                          if self.settings.workstation_capacity(gpu) > 0)
                self._container_wakeup.set()
                active_ids = {
                    member["identity"].get("workstation_id")
                    for active in self.active.values()
                    for member in (active.get("members", []) if "members" in active else [active])
                }
                draining = sorted(
                    workstation_id for workstation_id in active_ids
                    if (gpu := self.settings.workstation_gpu(workstation_id)) is not None
                    and workstation_id not in self.settings.workstation_ids(gpu)
                )
            response = {"accepted": True, "command_id": command_id,
                        "workstations_per_gpu": capacity, "pool_sizes": pool_sizes, "draining_workstations": draining}
            self.journal.command_state(command_id, "completed", response)
            return response, 200
        if command_type == "reconcile_node":
            if command.get("node_id") != self.settings.node_id or not isinstance(payload, dict):
                return {"error": {"code": "invalid_command", "message": "invalid reconcile envelope"}}, 400
            return self.reconcile(command_id, payload), 200
        if command_type not in {"start_execution", "stop_execution"} or not isinstance(payload, dict):
            return {
                "error": {"code": "unsupported_command", "message": "start_execution or stop_execution required"}
            }, 400
        try:
            with self.lock:
                self._validate(command, payload)
                if command_type == "start_execution":
                    gpu = self.settings.workstation_gpu(payload["workstation_id"])
                    if gpu is None or payload["workstation_id"] not in self.settings.workstation_ids(gpu):
                        raise ValueError("workstation_id is outside the configured capacity")
                    if gpu not in self._ready_containers:
                        return {"accepted": False, "message": "GPU container is waiting for capacity or startup"}, 200
                    if gpu in self._reclaiming:
                        return {"accepted": False, "message": "idle GPU worker is exiting"}, 200
                    active = self.active.get(gpu)
                    member_ids = {item["identity"].get("workstation_id") for item in active.get("members", [])} \
                        if active and "members" in active else (
                            {active["identity"].get("workstation_id")} if active else set()
                        )
                    capacity = self.settings.workstation_capacity(gpu)
                    can_join_wave = bool(active and capacity > 1
                                         and active.get("state") == "collecting"
                                         and len(active.get("members", [])) < capacity
                                         and all(member["payload"].get("policy_id") == payload.get("policy_id")
                                                 for member in active.get("members", [])))
                    unresolved_gpu = any(item.get("gpu_index") == gpu for item in self.unresolved.values())
                    busy = (payload["workstation_id"] in member_ids or unresolved_gpu
                            or (active is not None and not can_join_wave))
                    if self.station_workers is not None:
                        busy = payload["workstation_id"] in member_ids or unresolved_gpu
                    if busy:
                        with self.journal.lock:
                            recorded = self.journal.db.execute(
                                "SELECT 1 FROM commands WHERE command_id=?", (command_id,)
                            ).fetchone()
                        if recorded:
                            response, _ = self.journal.accept(command)
                            return response, 200
                        return {"accepted": False, "message": "workstation is occupied or unresolved"}, 200
                response, fresh = self.journal.accept(command)
                if not fresh and command_type == "start_execution":
                    return response, 200
                if command_type == "start_execution":
                    if fresh:
                        self._start(command, payload)
            if command_type == "stop_execution":
                self._stop(command, payload)
        except (ValueError, KeyError) as exc:
            return {"error": {"code": "invalid_command", "message": str(exc)}}, 400
        return response, 202

    def _validate(self, command: dict[str, Any], payload: dict[str, Any]) -> None:
        if command.get("node_id") != self.settings.node_id:
            raise ValueError("command node_id does not match this runtime")
        required = ("execution_id", "workstation_id")
        if command["command_type"] == "start_execution":
            required += ("batch_id", "item_id", "simulation_run_id", "resource_pool_id", "task_name", "policy_id")
        for field in required:
            _safe(payload.get(field), field)
        gpu = self.settings.workstation_gpu(payload["workstation_id"])
        if gpu is None:
            raise ValueError("workstation_id does not belong to this node")
        if command["command_type"] == "start_execution":
            if payload["workstation_id"] not in self.settings.workstation_ids(gpu):
                raise ValueError("workstation_id is outside the configured capacity")
            if payload["resource_pool_id"] != f"{self.settings.node_id}-gpu-{gpu}":
                raise ValueError("resource_pool_id does not match workstation GPU")
            policy = payload.get("policy_name") or self.settings.policy_name or payload["policy_id"]
            _safe(policy, "policy_name")
            _safe(payload["task_name"], "task_name")
            target_wave_size = payload.get("target_wave_size", 1)
            if (isinstance(target_wave_size, bool) or not isinstance(target_wave_size, int)
                    or not 1 <= target_wave_size <= self.settings.workstation_capacity(gpu)):
                raise ValueError("target_wave_size must be between 1 and configured workstation capacity")

    def _start(self, command: dict[str, Any], payload: dict[str, Any]) -> None:
        gpu = self.settings.workstation_gpu(payload["workstation_id"])
        if gpu is None:
            raise ValueError("workstation_id does not belong to this node")
        resident = self.station_workers is not None
        if not resident and self.settings.workstation_capacity(gpu) > 1:
            self._queue_wave_member(gpu, command, payload)
            return
        with self.lock:
            if not resident and gpu in self.active:
                self.journal.command_state(
                    command["command_id"], "rejected",
                    {"accepted": False, "reason": "workstation_busy"},
                )
                self.emit("command_rejected", payload, command_id=command["command_id"], reason="workstation_busy")
                return
            if any(item.get("gpu_index") == gpu for item in self.unresolved.values()):
                self.journal.command_state(
                    command["command_id"], "rejected",
                    {"accepted": False, "reason": "workstation_unresolved"},
                )
                self.emit(
                    "command_rejected", payload, command_id=command["command_id"],
                    reason="workstation_unresolved",
                )
                return
            identity = {key: payload[key] for key in (
                "batch_id", "item_id", "execution_id", "simulation_run_id", "node_id",
                "workstation_id", "resource_pool_id", "gpu_id", "process_id", "policy_id",
                "policy_instance_id", "policy_session_id", "config_version",
                "task_name", "policy_name", "seed", "layout_id",
            ) if payload.get(key) is not None}
            log_path = self.settings.log_path.parent / "executions" / f"{payload['simulation_run_id']}.log"
            execution = {"gpu_index": gpu, "command_id": command["command_id"], "identity": identity,
                         "started_at": utc_now(), "cancel": threading.Event(), "log_path": str(log_path),
                         "workstation_state": "preparing"}
            if resident:
                execution["payload"] = payload
                active = self.active.setdefault(gpu, {"state": "resident", "members": []})
                active["members"].append(execution)
            else:
                self.active[gpu] = execution
            with self.journal.lock, self.journal.db:
                self.journal.db.execute(
                    "INSERT OR REPLACE INTO executions("
                    "execution_id,command_id,gpu_index,workstation_id,identity_json,state,started_at,log_path"
                    ") VALUES(?,?,?,?,?,?,?,?)",
                    (payload["execution_id"], command["command_id"], gpu, payload["workstation_id"],
                     json.dumps(identity), "preparing", execution["started_at"], str(log_path)),
                )
            self.journal.command_state(command["command_id"], "running")
        self.emit("execution_preparing", payload, command_id=command["command_id"])
        threading.Thread(target=self._run_execution, args=(gpu, execution, payload), daemon=True).start()

    def _queue_wave_member(self, gpu: str, command: dict[str, Any], payload: dict[str, Any]) -> None:
        workstation_id = payload["workstation_id"]
        target_wave_size = payload.get("target_wave_size", 1)
        with self.lock:
            wave = self.active.get(gpu)
            if wave is None:
                wave = {
                    "wave_id": f"wave_{uuid.uuid4().hex}", "gpu_index": gpu,
                    "state": "collecting", "members": [], "process": None,
                    "started_at": utc_now(), "cancel": threading.Event(),
                    "target_wave_size": target_wave_size,
                }
                self.active[gpu] = wave
            if wave.get("state") != "collecting":
                self.journal.command_state(command["command_id"], "rejected",
                                           {"accepted": False, "reason": "wave_already_running"})
                return
            if wave.get("target_wave_size") != target_wave_size:
                self.journal.command_state(command["command_id"], "rejected",
                                           {"accepted": False, "reason": "wave_target_mismatch"})
                return
            if any(member["identity"].get("workstation_id") == workstation_id
                   for member in wave["members"]):
                self.journal.command_state(command["command_id"], "rejected",
                                           {"accepted": False, "reason": "workstation_busy"})
                return
            identity = {key: payload[key] for key in (
                "batch_id", "item_id", "execution_id", "simulation_run_id", "node_id",
                "workstation_id", "resource_pool_id", "gpu_id", "process_id", "policy_id",
                "policy_instance_id", "policy_session_id", "config_version",
            ) if payload.get(key) is not None}
            log_path = self.settings.log_path.parent / "executions" / f"{payload['simulation_run_id']}.log"
            runtime_dir = self.settings.results_path / "_runtime"
            (runtime_dir / "cancel" / f"{payload['simulation_run_id']}.json").unlink(missing_ok=True)
            (runtime_dir / f"{payload['simulation_run_id']}.json").unlink(missing_ok=True)
            (runtime_dir / f"{payload['simulation_run_id']}.scene_ready.json").unlink(missing_ok=True)
            (runtime_dir / f"{payload['simulation_run_id']}.progress").unlink(missing_ok=True)
            member = {"gpu_index": gpu, "command_id": command["command_id"], "identity": identity,
                      "payload": payload, "started_at": None, "cancel": threading.Event(),
                      "log_path": str(log_path), "workstation_state": "preparing",
                      "wave_id": wave["wave_id"]}
            wave["members"].append(member)
            with self.journal.lock, self.journal.db:
                self.journal.db.execute(
                    "INSERT OR REPLACE INTO executions(execution_id,command_id,gpu_index,workstation_id,"
                    "identity_json,state,started_at,log_path,wave_id) VALUES(?,?,?,?,?,?,?,?,?)",
                    (payload["execution_id"], command["command_id"], gpu, workstation_id,
                     json.dumps(identity), "preparing", wave["started_at"], str(log_path), wave["wave_id"]),
                )
            self.journal.command_state(command["command_id"], "running")
            count = len(wave["members"])
            should_launch = count >= target_wave_size
            if should_launch:
                wave["state"] = "launching"
        self.emit("execution_preparing", payload, command_id=command["command_id"],
                  wave_id=wave["wave_id"], wave_size=count)
        LOG.info("wave_member_queued wave_id=%s gpu_index=%s workstation_id=%s wave_size=%d target=%d capacity=%d",
                 wave["wave_id"], gpu, workstation_id, count, target_wave_size,
                 self.settings.workstation_capacity(gpu))
        if should_launch:
            Thread(target=self._run_wave, args=(gpu, wave), name=wave["wave_id"], daemon=True).start()
        elif count == 1:
            Thread(target=self._flush_wave_after_timeout, args=(gpu, wave["wave_id"]), daemon=True).start()

    def _flush_wave_after_timeout(self, gpu: str, wave_id: str) -> None:
        if self._release_recovery_stop.wait(self.settings.wave_collect_timeout_s):
            return
        with self.lock:
            wave = self.active.get(gpu)
            if not wave or wave.get("wave_id") != wave_id or wave.get("state") != "collecting":
                return
            wave["state"] = "launching"
        LOG.info("wave_collect_timeout wave_id=%s gpu_index=%s wave_size=%d",
                 wave_id, gpu, len(wave["members"]))
        Thread(target=self._run_wave, args=(gpu, wave), name=wave_id, daemon=True).start()

    def _run_wave(self, gpu: str, wave: dict[str, Any]) -> None:
        members = list(wave["members"])
        wave_id = wave["wave_id"]
        process: subprocess.Popen | None = None
        final_states: dict[str, str] = {}
        try:
            target_wave_size = int(wave.get("target_wave_size", len(members)))
            if len(members) != target_wave_size:
                raise RuntimeError(
                    f"wave collection timed out: received {len(members)} of {target_wave_size} executions"
                )
            task_names = {member["payload"]["task_name"] for member in members}
            policy_ids = {member["payload"]["policy_id"] for member in members}
            if len(task_names) > 1:
                process = self._run_mixed_wave(gpu, wave, members)
                return
            if len(task_names) != 1 or len(policy_ids) != 1:
                raise RuntimeError("a wave may contain only one task type and policy")
            wave["state"] = "preparing"
            gpu_probe = getattr(self.docker, "gpu_access_status", None)
            if gpu_probe:
                gpu_available, gpu_error = gpu_probe(gpu)
                if not gpu_available:
                    raise RuntimeError(f"GPU/NVML unavailable inside simulator container: {gpu_error}")
            for member in members:
                self._create_policy_session(gpu, member, member["payload"])
            container = self.docker.container_status(gpu)
            if not container["running"]:
                raise RuntimeError(f"managed simulator container is not running on GPU {gpu}")
            log_path = Path(members[0]["log_path"]).parent / f"{wave_id}.log"
            start_wave = getattr(self.docker, "start_eval_wave", None)
            if start_wave is None:
                raise RuntimeError("Docker runtime does not support multi-environment waves")
            process = start_wave(gpu, wave_id, members, log_path)
            wave["process"] = process
            wave["workstation_state"] = "preparing"
            with self.journal.lock, self.journal.db:
                for member in members:
                    member["process"] = process
                    self.journal.db.execute("UPDATE executions SET state='preparing',pid=? WHERE execution_id=?",
                                            (process.pid, member["identity"]["execution_id"]))
            self._wait_and_emit_started(process, members, wave["cancel"], wave_id)
            self._emit_wave_resource_stable(gpu, members, process, wave["cancel"])
            return_code = process.wait()
            lifecycle_events = [
                self._episode_terminal_event(member["identity"]["simulation_run_id"])
                for member in members
            ]
            finished_at = next((event["occurred_at"] for event in lifecycle_events if event), None) or utc_now()
            native = self._read_wave_report(members[0]["payload"], wave_id)
            details = (native or {}).get("details") or {}
            if log_path.is_file():
                import shutil
                for member in members:
                    destination = Path(member["log_path"])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(log_path, destination)
            for index, member in enumerate(members):
                payload = member["payload"]
                execution_id = member["identity"]["execution_id"]
                cancelled = member["cancel"].is_set()
                detail = details.get(str(index), {})
                marker_success = (lifecycle_events[index] or {}).get("success")
                reported_success = (
                    marker_success if isinstance(marker_success, bool) else
                    detail["success"] if isinstance(detail, dict) and isinstance(detail.get("success"), bool)
                    else False
                )
                member_completed = (
                    return_code == 0 and lifecycle_events[index]
                    and lifecycle_events[index].get("event_type") == "episode_finished"
                )
                success = bool(member_completed and reported_success)
                report_path = self._split_wave_report(payload, wave_id, native, index)
                split_native = None
                if report_path is not None:
                    split_native = json.loads(report_path.read_text(encoding="utf-8"))
                result = {
                    "success": success and not cancelled,
                    "score": detail.get("score") if isinstance(detail, dict) else None,
                    "source": "robodojo_result" if member_completed else "robodojo_runtime",
                    "return_code": return_code,
                    "simulation_run_id": payload["simulation_run_id"],
                    "started_at": member.get("started_at"), "finished_at": finished_at,
                    "duration_seconds": self._duration(member.get("started_at"), finished_at),
                    "report_path": str(report_path) if report_path else None,
                    "result_dir": str(report_path.parent) if report_path else None,
                    "native_result": split_native,
                }
                if not cancelled and not member_completed:
                    fallback_message = (
                        "wave process exited unsuccessfully"
                        if return_code != 0 else "episode_finished marker missing for one or more wave members"
                    )
                    lifecycle_error = lifecycle_events[index] or {}
                    result["error"] = {
                        "code": "simulation_lifecycle_incomplete",
                        "message": str(lifecycle_error.get("reason") or fallback_message),
                    }
                if cancelled:
                    self.emit("execution_stopped", payload, command_id=member["command_id"],
                              finished_at=finished_at, duration_seconds=result["duration_seconds"], wave_id=wave_id)
                    self.journal.command_state(member["command_id"], "completed")
                    final_state = "stopped"
                else:
                    self._publish_result(payload, result, member["log_path"])
                    result.pop("native_result", None)
                    result.pop("result_dir", None)
                    result.pop("report_path", None)
                    event_type = "execution_finished" if member_completed else "execution_failed"
                    self.emit(event_type, payload, command_id=member["command_id"], result=result,
                              error=result.get("error"), finished_at=finished_at,
                              duration_seconds=result["duration_seconds"], wave_id=wave_id)
                    self.journal.command_state(member["command_id"], "completed")
                    final_state = "succeeded" if success else ("failed" if member_completed else "exception")
                final_states[execution_id] = final_state
                member["workstation_state"] = "cleaning"
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute(
                        "UPDATE executions SET state=?,finished_at=?,result_json=? WHERE execution_id=?",
                        (f"{final_state}_unreleased", finished_at, json.dumps(result), execution_id),
                    )
            if process.poll() is None:
                raise RuntimeError("wave process has not exited")
            memory_free = (
                self._gpu_free_memory(gpu)
                if all(state == "stopped" for state in final_states.values())
                else self._wait_for_stable_gpu_free(gpu)
            )
            if memory_free is None:
                raise RuntimeError("GPU memory did not stabilize after the wave process exited")
            for member in members:
                payload = member["payload"]
                self._end_policy_session(
                    payload,
                    status="execution_stopped" if final_states[payload["execution_id"]] == "stopped"
                    else ("execution_failed" if final_states[payload["execution_id"]] == "exception"
                          else "execution_finished"),
                )
                clear_marker = getattr(self.docker, "clear_execution_marker", None)
                if clear_marker:
                    clear_marker(gpu, payload["simulation_run_id"])
                self._complete_release(payload, final_states[payload["execution_id"]], memory_free,
                                       allow_active=True)
        except Exception as exc:
            LOG.exception("execution_wave_failed wave_id=%s gpu_index=%s", wave_id, gpu)
            if process is not None and process.poll() is None:
                try:
                    self.docker.signal_wave(gpu, wave_id, "TERM")
                    process.wait(timeout=10)
                except Exception:
                    try:
                        self.docker.signal_wave(gpu, wave_id, "KILL")
                        process.wait(timeout=10)
                    except Exception:
                        LOG.error("execution_wave_exit_unconfirmed wave_id=%s", wave_id, exc_info=True)
            finished_at = utc_now()
            for member in members:
                payload = member["payload"]
                execution_id = member["identity"]["execution_id"]
                self._end_policy_session(payload, status="execution_stopped" if member["cancel"].is_set()
                                         else "execution_failed")
                if execution_id in final_states:
                    continue
                result = {"success": False, "source": "robodojo_runtime",
                          "error": _simulator_failure(
                              member["log_path"], "execution_wave_error", str(exc),
                          )}
                if member["cancel"].is_set():
                    result["error"] = {"code": "execution_stopped", "message": "execution stopped by request"}
                    self.emit("execution_stopped", payload, command_id=member["command_id"],
                              finished_at=finished_at, wave_id=wave_id)
                    self.journal.command_state(member["command_id"], "completed")
                    final_states[execution_id] = "stopped"
                else:
                    self.emit("execution_failed", payload, command_id=member["command_id"], result=result,
                              error=result["error"], finished_at=finished_at, wave_id=wave_id)
                    self.journal.command_state(member["command_id"], "failed",
                                               {"accepted": True, "error": str(exc)})
                    final_states[execution_id] = "exception"
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute(
                        "UPDATE executions SET state=?,finished_at=?,result_json=? WHERE execution_id=?",
                        (f"{final_states[execution_id]}_unreleased", finished_at,
                         json.dumps(result), execution_id),
                    )
            try:
                memory_free = self._wait_for_stable_gpu_free(gpu)
            except Exception:
                memory_free = None
            process_exited = process is None or process.poll() is not None
            if memory_free is not None and process_exited:
                for member in members:
                    execution_id = member["identity"]["execution_id"]
                    if final_states.get(execution_id):
                        self._complete_release(member["payload"], final_states[execution_id], memory_free,
                                               allow_active=True)
        finally:
            if process is not None:
                clear_wave_marker = getattr(self.docker, "clear_wave_marker", None)
                if clear_wave_marker:
                    try:
                        clear_wave_marker(gpu, wave_id)
                    except Exception:
                        LOG.warning("wave_marker_cleanup_failed wave_id=%s", wave_id, exc_info=True)
                for member in members:
                    clear_marker = getattr(self.docker, "clear_execution_marker", None)
                    if clear_marker:
                        try:
                            clear_marker(gpu, member["payload"]["simulation_run_id"])
                        except Exception:
                            LOG.warning("wave_marker_cleanup_failed wave_id=%s", wave_id, exc_info=True)
            with self.lock:
                for member in members:
                    execution_id = member["identity"]["execution_id"]
                    with self.journal.lock:
                        row = self.journal.db.execute(
                            "SELECT state FROM executions WHERE execution_id=?", (execution_id,),
                        ).fetchone()
                    if row and row["state"].endswith("_unreleased"):
                        self.unresolved[execution_id] = {
                            **member, "execution_id": execution_id, "state": "unknown",
                        }
                if self.active.get(gpu) is wave:
                    self.active.pop(gpu, None)

    def _run_mixed_wave(
        self, gpu: str, wave: dict[str, Any], members: list[dict[str, Any]],
    ) -> _CompositeProcess:
        wave_id = wave["wave_id"]
        processes = _CompositeProcess()
        final_states: dict[str, str] = {}
        groups: dict[tuple[str, int], dict[str, Any]] = {}
        try:
            policy_ids = {member["payload"]["policy_id"] for member in members}
            if len(policy_ids) != 1:
                raise RuntimeError("a mixed-task wave must use one policy")
            gpu_probe = getattr(self.docker, "gpu_access_status", None)
            if gpu_probe:
                gpu_available, gpu_error = gpu_probe(gpu)
                if not gpu_available:
                    raise RuntimeError(f"GPU/NVML unavailable inside simulator container: {gpu_error}")
            for member in members:
                self._create_policy_session(gpu, member, member["payload"])
            container = self.docker.container_status(gpu)
            if not container["running"]:
                raise RuntimeError(f"managed simulator container is not running on GPU {gpu}")

            for member in members:
                payload = member["payload"]
                key = (payload["task_name"], int(payload.get("seed", 0)))
                group = groups.setdefault(key, {
                    "wave_id": f"{wave_id}_g{len(groups):02d}", "members": [],
                    "process": None, "log_path": Path(member["log_path"]).parent /
                    f"{wave_id}_g{len(groups):02d}.log",
                })
                member["worker_wave_id"] = group["wave_id"]
                group["members"].append(member)
            wave["group_runs"] = list(groups.values())
            wave["process"] = processes
            wave["state"] = "launching"
            start_wave = getattr(self.docker, "start_eval_wave", None)
            if start_wave is None:
                raise RuntimeError("Docker runtime does not support multi-environment waves")

            for group in groups.values():
                group_members = group["members"]
                if all(member["cancel"].is_set() for member in group_members):
                    continue
                process = start_wave(gpu, group["wave_id"], group_members, group["log_path"])
                group["process"] = process
                processes.add(process)
                with self.journal.lock, self.journal.db:
                    for member in group_members:
                        member["process"] = process
                        self.journal.db.execute(
                            "UPDATE executions SET state='preparing',pid=? WHERE execution_id=?",
                            (process.pid, member["identity"]["execution_id"]),
                        )
            processes.seal()

            started_groups = [group for group in groups.values() if group["process"] is not None]
            with ThreadPoolExecutor(max_workers=max(1, len(started_groups))) as pool:
                def wait_group(group):
                    try:
                        self._wait_and_emit_started(
                            group["process"], group["members"], wave["cancel"], group["wave_id"],
                        )
                        return self._wait_for_group_progress(group, wave["cancel"]), None
                    except Exception as exc:
                        try:
                            self.docker.signal_wave(gpu, group["wave_id"], "TERM")
                            group["process"].wait(timeout=10)
                        except Exception:
                            try:
                                self.docker.signal_wave(gpu, group["wave_id"], "KILL")
                                group["process"].wait(timeout=10)
                            except Exception:
                                LOG.warning("stalled_group_kill_failed wave_id=%s", group["wave_id"], exc_info=True)
                        return group["process"].poll(), str(exc)

                group_futures = {pool.submit(wait_group, group): group for group in started_groups}
                for future in as_completed(group_futures):
                    group = group_futures[future]
                    return_code, group_error = future.result()
                    group_members = group["members"]
                    lifecycle = [
                        self._episode_terminal_event(member["identity"]["simulation_run_id"])
                        for member in group_members
                    ]
                    finished_at = next((event["occurred_at"] for event in lifecycle if event), None) or utc_now()
                    native = self._read_wave_report(group_members[0]["payload"], group["wave_id"])
                    details = (native or {}).get("details") or {}
                    if group["log_path"].is_file():
                        import shutil
                        for member in group_members:
                            destination = Path(member["log_path"])
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(group["log_path"], destination)
                    for index, member in enumerate(group_members):
                        payload = member["payload"]
                        execution_id = member["identity"]["execution_id"]
                        member_finished_at = (
                            lifecycle[index].get("occurred_at") if lifecycle[index] else None
                        ) or finished_at
                        cancelled = member["cancel"].is_set()
                        detail = details.get(str(index), {})
                        marker_success = (lifecycle[index] or {}).get("success")
                        reported_success = (
                            marker_success if isinstance(marker_success, bool) else
                            detail["success"] if isinstance(detail, dict) and isinstance(detail.get("success"), bool)
                            else False
                        )
                        member_completed = (
                            return_code == 0 and group_error is None and lifecycle[index]
                            and lifecycle[index].get("event_type") == "episode_finished"
                        )
                        success = bool(member_completed and reported_success)
                        report_path = self._split_wave_report(payload, group["wave_id"], native, index)
                        split_native = json.loads(report_path.read_text(encoding="utf-8")) if report_path else None
                        result = {
                            "success": success and not cancelled,
                            "score": detail.get("score") if isinstance(detail, dict) else None,
                            "source": "robodojo_result" if member_completed else "robodojo_runtime",
                            "return_code": return_code,
                            "simulation_run_id": payload["simulation_run_id"],
                            "started_at": member.get("started_at"), "finished_at": member_finished_at,
                            "duration_seconds": self._duration(member.get("started_at"), member_finished_at),
                            "report_path": str(report_path) if report_path else None,
                            "result_dir": str(report_path.parent) if report_path else None,
                            "native_result": split_native,
                        }
                        if not cancelled and not member_completed:
                            reason = group_error or (
                                "task-group process exited unsuccessfully" if return_code != 0 else
                                "episode_finished marker missing for one or more task-group members"
                            )
                            result["error"] = {
                                "code": "simulation_lifecycle_incomplete",
                                "message": str((lifecycle[index] or {}).get("reason") or reason),
                            }
                        if cancelled:
                            self.emit("execution_stopped", payload, command_id=member["command_id"],
                                      finished_at=member_finished_at, duration_seconds=result["duration_seconds"],
                                      wave_id=wave_id)
                            self.journal.command_state(member["command_id"], "completed")
                            final_state = "stopped"
                        else:
                            self._publish_result(payload, result, member["log_path"])
                            result.pop("native_result", None)
                            result.pop("result_dir", None)
                            result.pop("report_path", None)
                            event_type = "execution_finished" if member_completed else "execution_failed"
                            self.emit(event_type, payload, command_id=member["command_id"],
                                      result=result, error=result.get("error"), finished_at=member_finished_at,
                                      duration_seconds=result["duration_seconds"], wave_id=wave_id)
                            self.journal.command_state(member["command_id"], "completed")
                            final_state = "succeeded" if success else ("failed" if member_completed else "exception")
                        final_states[execution_id] = final_state
                        member["workstation_state"] = "cleaning"
                        with self.journal.lock, self.journal.db:
                            self.journal.db.execute(
                                "UPDATE executions SET state=?,finished_at=?,result_json=? WHERE execution_id=?",
                                (f"{final_state}_unreleased", member_finished_at, json.dumps(result), execution_id),
                            )

            if any(group["process"].poll() is None for group in started_groups):
                raise RuntimeError("one or more task-group processes have not exited")
            wave["workstation_state"] = "running"
            self._emit_wave_resource_stable(gpu, members, processes, wave["cancel"])
            memory_free = (
                self._gpu_free_memory(gpu)
                if all(state == "stopped" for state in final_states.values())
                else self._wait_for_stable_gpu_free(gpu)
            )
            if memory_free is None:
                raise RuntimeError("GPU memory did not stabilize after mixed-task wave processes exited")
            for member in members:
                payload = member["payload"]
                final_state = final_states.get(payload["execution_id"], "stopped")
                self._end_policy_session(
                    payload, status=("execution_stopped" if final_state == "stopped" else
                                     "execution_failed" if final_state == "exception" else "execution_finished"),
                )
                self._complete_release(payload, final_state, memory_free, allow_active=True)
        except Exception as exc:
            LOG.exception("mixed_execution_wave_failed wave_id=%s gpu_index=%s", wave_id, gpu)
            for group in groups.values():
                if group["process"] is not None:
                    try:
                        self.docker.signal_wave(gpu, group["wave_id"], "TERM")
                    except Exception:
                        LOG.warning("mixed_wave_termination_failed wave_id=%s", group["wave_id"], exc_info=True)
            try:
                processes.seal()
                processes.wait(timeout=10)
            except Exception:
                for group in groups.values():
                    if group["process"] is not None:
                        try:
                            self.docker.signal_wave(gpu, group["wave_id"], "KILL")
                        except Exception:
                            LOG.warning("mixed_wave_kill_failed wave_id=%s", group["wave_id"], exc_info=True)
                try:
                    processes.wait(timeout=10)
                except Exception:
                    LOG.error("mixed_wave_exit_unconfirmed wave_id=%s", wave_id, exc_info=True)
            finished_at = utc_now()
            for member in members:
                payload = member["payload"]
                execution_id = member["identity"]["execution_id"]
                self._end_policy_session(payload, status="execution_stopped" if member["cancel"].is_set()
                                         else "execution_failed")
                if execution_id in final_states:
                    continue
                result = {"success": False, "source": "robodojo_runtime",
                          "error": _simulator_failure(member["log_path"], "execution_wave_error", str(exc))}
                if member["cancel"].is_set():
                    result["error"] = {"code": "execution_stopped", "message": "execution stopped by request"}
                    self.emit("execution_stopped", payload, command_id=member["command_id"],
                              finished_at=finished_at, wave_id=wave_id)
                    self.journal.command_state(member["command_id"], "completed")
                    final_states[execution_id] = "stopped"
                else:
                    self.emit("execution_failed", payload, command_id=member["command_id"], result=result,
                              error=result["error"], finished_at=finished_at, wave_id=wave_id)
                    self.journal.command_state(member["command_id"], "failed",
                                               {"accepted": True, "error": str(exc)})
                    final_states[execution_id] = "exception"
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute(
                        "UPDATE executions SET state=?,finished_at=?,result_json=? WHERE execution_id=?",
                        (f"{final_states[execution_id]}_unreleased", finished_at,
                         json.dumps(result), execution_id),
                    )
            try:
                memory_free = self._wait_for_stable_gpu_free(gpu)
            except Exception:
                memory_free = None
            processes_exited = all(
                group["process"] is None or group["process"].poll() is not None
                for group in groups.values()
            )
            if memory_free is not None and processes_exited:
                for member in members:
                    state = final_states.get(member["identity"]["execution_id"])
                    if state:
                        self._complete_release(member["payload"], state, memory_free, allow_active=True)
        finally:
            clear_wave_marker = getattr(self.docker, "clear_wave_marker", None)
            if clear_wave_marker:
                for group in groups.values():
                    try:
                        clear_wave_marker(gpu, group["wave_id"])
                    except Exception:
                        LOG.warning("mixed_wave_marker_cleanup_failed wave_id=%s", group["wave_id"], exc_info=True)
        return processes

    @staticmethod
    def _duration(started_at: str | None, finished_at: str) -> float | None:
        if not started_at:
            return None
        return max(0.0, (datetime.fromisoformat(finished_at.replace("Z", "+00:00")) -
                         datetime.fromisoformat(started_at.replace("Z", "+00:00"))).total_seconds())

    def _read_wave_report(self, payload: dict[str, Any], wave_id: str) -> dict[str, Any] | None:
        info = f"run_id={wave_id}"
        path = (self.settings.results_path / "RoboDojo" / payload["task_name"] /
                (payload.get("policy_name") or self.settings.policy_name or payload["policy_id"]) /
                self.settings.env_cfg / f"{payload.get('seed', 0)}_{info}" / wave_id / "_result.json")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        data["_report_path"] = str(path)
        return data

    def _split_wave_report(
        self, payload: dict[str, Any], wave_id: str, native: dict[str, Any] | None, index: int,
    ) -> Path | None:
        if not native:
            return None
        details = native.get("details") or {}
        detail = details.get(str(index))
        if not isinstance(detail, dict):
            return None
        source_path = Path(native["_report_path"])
        split_dir = self.settings.results_path / "_runtime" / "waves" / wave_id / payload["simulation_run_id"]
        split_dir.mkdir(parents=True, exist_ok=True)
        split_report = split_dir / "_result.json"
        document = {key: value for key, value in native.items() if not key.startswith("_")}
        document["details"] = {"0": detail}
        document["eval_time"] = 1
        document["success_rate"] = 1.0 if detail.get("success") else 0.0
        document["score"] = float(detail.get("score") or 0.0) * 100
        split_report.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
        import shutil
        for source_video in sorted(source_path.parent.glob(f"episode_{index:07d}_cam_*.mp4")):
            if source_video.is_file():
                shutil.copy2(source_video, split_dir / source_video.name)
        return split_report

    def _emit_wave_resource_stable(
        self, gpu: str, members: list[dict[str, Any]], process: subprocess.Popen, cancel: threading.Event,
    ) -> None:
        if cancel.is_set():
            return
        time.sleep(max(0.0, self.settings.startup_wait_s))
        memory_free = self._wait_for_stable_gpu_free(gpu, process=process, cancel=cancel)
        if memory_free is not None:
            for member in members:
                self.emit("resource_stable", member["payload"],
                          resource_pool_id=member["payload"]["resource_pool_id"],
                          memory_free_mib=memory_free, observed_at=utc_now(), wave_id=member.get("wave_id"))

    def _run_execution(self, gpu: str, execution: dict[str, Any], payload: dict[str, Any]) -> None:
        identity = execution["identity"]
        process: subprocess.Popen | None = None
        started_at = utc_now()
        episode_start: str | None = None
        final_state = "failed"
        try:
            if execution["cancel"].is_set():
                finished_at = utc_now()
                self.emit("execution_stopped", payload, command_id=execution["command_id"],
                          finished_at=finished_at, duration_seconds=None)
                self.journal.command_state(execution["command_id"], "completed")
                final_state = "stopped"
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute(
                        "UPDATE executions SET state='stopped_unreleased',finished_at=? WHERE execution_id=?",
                        (finished_at, identity["execution_id"]),
                    )
                return
            gpu_probe = getattr(self.docker, "gpu_access_status", None)
            if gpu_probe:
                gpu_available, gpu_error = gpu_probe(gpu)
                if not gpu_available:
                    raise RuntimeError(f"GPU/NVML unavailable inside simulator container: {gpu_error}")
            if payload.get("batch_id"):
                self._create_policy_session(gpu, execution, payload)
            container = self.docker.container_status(gpu)
            if not container["running"]:
                raise RuntimeError(f"managed simulator container is not running on GPU {gpu}")
            if self.station_workers is not None:
                def record_generation(generation):
                    with self.journal.lock, self.journal.db:
                        self.journal.db.execute("UPDATE executions SET wave_id=? WHERE execution_id=?",
                                                (generation, identity["execution_id"]))
                process = self.station_workers.submit(gpu, payload, Path(execution["log_path"]), record_generation)
            else:
                process = self.docker.start_eval(gpu, payload, Path(execution["log_path"]))
            execution["process"] = process
            if execution["cancel"].is_set():
                if self.station_workers is not None:
                    self.station_workers.cancel(identity["simulation_run_id"])
                else:
                    self.docker.signal_execution(gpu, identity["simulation_run_id"])
            with self.journal.lock, self.journal.db:
                self.journal.db.execute("UPDATE executions SET state='preparing',pid=? WHERE execution_id=?",
                                        (process.pid, identity["execution_id"]))
            self.journal.command_state(execution["command_id"], "running")
            def emit_scene_ready(occurred_at):
                self.emit("scene_ready", payload, command_id=execution["command_id"],
                          occurred_at=occurred_at)
                execution["workstation_state"] = "scene_ready"
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute(
                        "UPDATE executions SET state='scene_ready' WHERE execution_id=?",
                        (identity["execution_id"],),
                    )

            start_info = self._wait_episode_started(
                process, payload["simulation_run_id"], execution["cancel"],
                on_scene_ready=emit_scene_ready,
            )
            if start_info:
                episode_start, step_limit = start_info
                started_at = episode_start
                execution["started_wall_time"] = time.time()
                execution["workstation_state"] = "running"
                self.emit("execution_started", payload, command_id=execution["command_id"],
                          started_at=started_at, step_limit=step_limit)
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute("UPDATE executions SET state='running',started_at=? WHERE execution_id=?",
                                            (started_at, identity["execution_id"]))
            if self.station_workers is None:
                self._emit_resource_stable(gpu, payload, execution["cancel"])
            elif episode_start:
                free = self._gpu_free_memory(gpu)
                if free is not None:
                    self.emit("resource_stable", payload, resource_pool_id=payload["resource_pool_id"],
                              memory_free_mib=free, observed_at=utc_now())
            if self.station_workers is not None:
                return_code = process.wait_result(
                    self._episode_terminal_event, cancel=execution["cancel"],
                    abort_cancelled_build=lambda: self._abort_cancelled_build(gpu, execution),
                )
            else:
                return_code = self._wait_for_group_progress(
                    {"process": process, "members": [execution]}, execution["cancel"],
                )
            with self.lock:
                execution["process_finished"] = True
                was_cancelled = execution["cancel"].is_set()
                execution["workstation_state"] = "cleaning"
            if was_cancelled:
                finished_at = utc_now()
                duration = None
                if episode_start:
                    duration = max(0.0, (datetime.fromisoformat(finished_at.replace("Z", "+00:00")) -
                                          datetime.fromisoformat(episode_start.replace("Z", "+00:00"))).total_seconds())
                self.emit("execution_stopped", payload, command_id=execution["command_id"],
                          finished_at=finished_at, duration_seconds=duration)
                self.journal.command_state(execution["command_id"], "completed")
                final_state = "stopped"
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute(
                        "UPDATE executions SET state='stopped_unreleased',finished_at=? WHERE execution_id=?",
                        (finished_at, identity["execution_id"]),
                    )
            else:
                result = self._read_result(payload)
                terminal_event = self._episode_terminal_event(payload["simulation_run_id"])
                runtime_error = (
                    return_code != 0
                    or not terminal_event
                    or terminal_event.get("event_type") != "episode_finished"
                )
                if result is None:
                    result = {
                        "success": bool(terminal_event.get("success")) if terminal_event else False,
                        "source": "robodojo_runtime" if runtime_error else "robodojo_result",
                    }
                    if runtime_error:
                        result["error"] = {
                            "code": "result_missing",
                            "message": (terminal_event or {}).get("reason") or f"eval exited with code {return_code} without a terminal result",
                        }
                elif terminal_event and terminal_event.get("event_type") in {"execution_failed", "episode_incomplete"}:
                    result["error"] = {
                        "code": "execution_failed",
                        "message": str(terminal_event.get("reason") or "episode reported a runtime failure"),
                    }
                    result["success"] = False
                elif terminal_event and terminal_event.get("event_type") == "episode_finished":
                    marker_success = terminal_event.get("success")
                    if isinstance(marker_success, bool):
                        result["success"] = marker_success
                result["source"] = "robodojo_runtime" if runtime_error else "robodojo_result"
                result["return_code"] = return_code
                result["simulation_run_id"] = identity["simulation_run_id"]
                if not result.get("success") and result.get("error"):
                    failure = _simulator_failure(
                        execution["log_path"],
                        str((result.get("error") or {}).get("code") or "simulation_failed"),
                        str((result.get("error") or {}).get("message") or "simulation failed"),
                    )
                    if failure["code"] in {"gpu_memory_exhausted", "gpu_unavailable"}:
                        result["error"] = failure
                        runtime_error = True
                finished_at = (
                    terminal_event.get("occurred_at") if terminal_event else None
                ) or utc_now()
                duration = None
                if episode_start:
                    duration = max(0.0, (datetime.fromisoformat(finished_at.replace("Z", "+00:00")) -
                                          datetime.fromisoformat(started_at.replace("Z", "+00:00"))).total_seconds())
                result["started_at"] = started_at if episode_start else None
                result["finished_at"] = finished_at
                result["duration_seconds"] = duration
                artifact_result = result.copy()
                for field in ("native_result", "result_dir", "report_path"):
                    result.pop(field, None)
                event_type = "execution_failed" if runtime_error else "execution_finished"
                self.emit(event_type, payload, command_id=execution["command_id"], result=result,
                          event_id=f"evt_{event_type}_{identity['execution_id']}",
                          error=result.get("error"), finished_at=finished_at, duration_seconds=duration)
                if self.station_workers is not None:
                    # Video encoders and the policy end callback finish after the grade is visible.
                    process.wait()
                try:
                    self._publish_result(payload, artifact_result, execution["log_path"])
                except Exception:
                    LOG.exception("result_publication_failed execution_id=%s", identity["execution_id"])
                self.journal.command_state(execution["command_id"], "completed")
                final_state = ("exception" if runtime_error or (result.get("error") or {}).get("code")
                               in {"gpu_memory_exhausted", "gpu_unavailable"}
                               else "succeeded" if result["success"] else "failed")
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute(
                        "UPDATE executions SET state=?,finished_at=?,result_json=? WHERE execution_id=?",
                        (f"{final_state}_unreleased", finished_at, json.dumps(result), identity["execution_id"]),
                    )
        except Exception as exc:
            LOG.exception("execution_failed execution_id=%s", identity["execution_id"])
            if process is not None and process.poll() is None:
                try:
                    if self.station_workers is not None:
                        self.station_workers.cancel(identity["simulation_run_id"])
                    else:
                        self.docker.signal_execution(gpu, identity["simulation_run_id"], "TERM")
                    process.wait(timeout=10)
                except Exception:
                    try:
                        if self.station_workers is None:
                            self.docker.signal_execution(gpu, identity["simulation_run_id"], "KILL")
                        process.wait(timeout=10)
                    except Exception:
                        LOG.warning("execution_timeout_kill_failed execution_id=%s",
                                    identity["execution_id"], exc_info=True)
            finished_at = utc_now()
            duration = None
            if episode_start:
                duration = max(0.0, (datetime.fromisoformat(finished_at.replace("Z", "+00:00")) -
                                      datetime.fromisoformat(episode_start.replace("Z", "+00:00"))).total_seconds())
            if execution["cancel"].is_set():
                result = {"success": False, "source": "robodojo_runtime",
                          "error": {"code": "execution_stopped", "message": "execution stopped by request"}}
                self.emit("execution_stopped", payload, command_id=execution["command_id"],
                          finished_at=finished_at, duration_seconds=duration)
                self.journal.command_state(execution["command_id"], "completed")
                final_state = "stopped"
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute(
                        "UPDATE executions SET state='stopped_unreleased',finished_at=?,result_json=? "
                        "WHERE execution_id=?", (finished_at, json.dumps(result), identity["execution_id"]),
                    )
            else:
                result = {
                    "success": False,
                    "source": "robodojo_runtime",
                    "error": _simulator_failure(execution["log_path"], "execution_error", str(exc)),
                }
                self.emit("execution_failed", payload, command_id=execution["command_id"], result=result,
                          error=result["error"], finished_at=finished_at, duration_seconds=duration)
                self.journal.command_state(execution["command_id"], "failed", {"accepted": True, "error": str(exc)})
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute(
                        "UPDATE executions SET state='exception_unreleased',finished_at=?,result_json=? WHERE execution_id=?",
                        (finished_at, json.dumps(result), identity["execution_id"]),
                    )
                final_state = "exception"
        finally:
            self._end_policy_session(
                payload, status=("execution_stopped" if final_state == "stopped" else
                                 "execution_failed" if final_state == "exception" else "execution_finished"),
            )
            if self.station_workers is None and process is not None and process.poll() is not None:
                clear_marker = getattr(self.docker, "clear_execution_marker", None)
                if clear_marker:
                    try:
                        clear_marker(gpu, identity["simulation_run_id"])
                    except Exception:
                        LOG.warning("execution_marker_cleanup_failed execution_id=%s",
                                    identity["execution_id"], exc_info=True)
            process_exited = process is None or process.poll() is not None
            try:
                released = self._emit_release(payload, final_state) if process_exited else False
            except Exception:
                LOG.exception("execution_release_sample_failed execution_id=%s", identity["execution_id"])
                released = False
            if not released:
                with self.lock:
                    active = self.active.get(gpu)
                    if active and active.get("state") == "resident":
                        if execution in active["members"]:
                            active["members"].remove(execution)
                        if not active["members"]:
                            self.active.pop(gpu, None)
                    elif active and active["identity"].get("execution_id") == identity["execution_id"]:
                        self.active.pop(gpu, None)
                    execution["runtime_state"] = "unhealthy"
                    self.unresolved[identity["execution_id"]] = {
                        **execution, "execution_id": identity["execution_id"], "state": "unknown",
                    }
                    LOG.warning("execution_release_deferred execution_id=%s terminal_state=%s",
                                identity["execution_id"], final_state)

    def _create_policy_session(self, gpu: str, execution: dict[str, Any], payload: dict[str, Any]) -> None:
        if not self.settings.policy_access_url:
            raise RuntimeError("SIM_EXEC_POLICY_ACCESS_URL is required for batch executions")
        if payload.get("policy_session_id"):
            raise RuntimeError("scheduler must not preassign policy_session_id")
        container = self.docker.container_status(gpu)
        physical_process_id = f"container-{container['container_id']}"
        # A shared router assigns a stable logical process before an idle GPU
        # changes backend. Keep that assignment identity across session/events.
        process_id = payload.get("process_id") or physical_process_id
        execution.update(container_id=container["container_id"], physical_process_id=physical_process_id)
        LOG.info("policy_session_process execution_id=%s process_id=%s container_id=%s",
                 payload["execution_id"], process_id, container["container_id"])
        identity = {
            key: value for key, value in {
                "batch_id": payload.get("batch_id"), "item_id": payload.get("item_id"),
                "execution_id": payload.get("execution_id"),
                "simulation_run_id": payload.get("simulation_run_id"),
                "node_id": self.settings.node_id,
                "resource_pool_id": payload.get("resource_pool_id"),
                "workstation_id": payload.get("workstation_id"),
                "process_id": process_id, "gpu_id": payload.get("gpu_id") or str(gpu),
                "policy_id": payload.get("policy_id"),
                "config_version": payload.get("config_version"),
            }.items() if value is not None
        }
        LOG.info("policy_session_start_requested execution_id=%s timeout_s=%s",
                 payload["execution_id"], self.settings.policy_start_timeout_s)
        response = self._policy_request(
            "POST", "/v1/policy-sessions", {"identity": identity},
            timeout_s=self.settings.policy_start_timeout_s,
        )
        session_identity = response.get("identity")
        instance = response.get("policy_instance")
        if not isinstance(session_identity, dict) or not isinstance(instance, dict):
            raise RuntimeError("policy access API returned an incomplete session")
        for field in ("simulation_run_id", "execution_id", "item_id", "workstation_id", "policy_id"):
            if session_identity.get(field) != identity.get(field):
                raise RuntimeError(f"policy session identity mismatch for {field}")
        for field in ("policy_instance_id", "policy_session_id"):
            value = session_identity.get(field)
            if not isinstance(value, str) or not value:
                raise RuntimeError(f"policy access API omitted {field}")
            payload[field] = value
            execution["identity"][field] = value
        payload.update({"node_id": self.settings.node_id, "process_id": process_id,
                        "gpu_id": payload.get("gpu_id") or str(gpu), "policy_instance": instance})
        execution["identity"].update({key: payload[key] for key in ("node_id", "process_id", "gpu_id")})
        with self.journal.lock, self.journal.db:
            self.journal.db.execute(
                "UPDATE executions SET identity_json=? WHERE execution_id=?",
                (json.dumps(execution["identity"]), payload["execution_id"]),
            )
        self.emit("policy_session_bound", payload)
        LOG.info("policy_session_bound execution_id=%s policy_instance_id=%s policy_session_id=%s",
                 payload["execution_id"], payload["policy_instance_id"], payload["policy_session_id"])

    def _end_policy_session(self, payload: dict[str, Any], *, status: str = "execution_finished") -> None:
        session_id = payload.get("policy_session_id")
        if not session_id or not self.settings.policy_access_url:
            return
        path = f"/v1/policy-sessions/{urllib.parse.quote(session_id, safe='')}/end"
        stopping = status == "execution_stopped"
        attempts = 1 if stopping else 3
        timeout_s = 3 if stopping else 30
        for attempt in range(attempts):
            try:
                self._policy_request(
                    "POST", path, {"result": {"status": status}}, timeout_s=timeout_s,
                )
                LOG.info("policy_session_end_confirmed execution_id=%s policy_session_id=%s",
                         payload.get("execution_id"), session_id)
                return
            except Exception:
                if attempt == attempts - 1:
                    LOG.exception("policy_session_end_failed execution_id=%s policy_session_id=%s",
                                  payload.get("execution_id"), session_id)
                else:
                    LOG.warning("policy_session_end_retry execution_id=%s policy_session_id=%s attempt=%d",
                                payload.get("execution_id"), session_id, attempt + 1)
                    time.sleep(0.5 * (attempt + 1))

    def _policy_request(
        self, method: str, path: str, body: dict[str, Any] | None = None, *, timeout_s: float = 30,
    ) -> dict[str, Any]:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"}
        if self.settings.policy_access_token:
            headers["Authorization"] = f"Bearer {self.settings.policy_access_token}"
        request = urllib.request.Request(self.settings.policy_access_url + path, data=raw,
                                         headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            detail = detail[:2048]
            reason = detail or str(exc.reason)
            raise RuntimeError(
                f"policy access API {method} {path} returned HTTP {exc.code}: {reason}"
            ) from exc
        if not isinstance(result, dict):
            raise RuntimeError("policy access API returned a non-object response")
        return result

    def _read_result(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        path = self._result_path(payload)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        details = data.get("details") or {}
        first = next(iter(details.values()), {})
        if not isinstance(first, dict) or not isinstance(first.get("success"), bool):
            return None
        return {"success": first["success"], "score": first.get("score"),
                "eval_time": data.get("eval_time"), "success_rate": data.get("success_rate"),
                "report_path": str(path), "result_dir": str(path.parent), "native_result": data}

    def _result_path(self, payload: dict[str, Any]) -> Path:
        policy = payload.get("policy_name") or self.settings.policy_name or payload["policy_id"]
        info = _additional_info(payload)
        return (
            self.settings.results_path / "RoboDojo" / payload["task_name"] / policy / self.settings.env_cfg
            / f"{payload.get('seed', 0)}_{info}" / payload["simulation_run_id"] / "_result.json"
        )

    def _publish_result(self, payload: dict[str, Any], result: dict[str, Any], log_path: str) -> None:
        report_path = str(result.get("report_path") or self._result_path(payload))
        # Store a compatibility result object with the native per-episode
        # details and explicit verdict fields used by existing batch readers.
        result_document = dict(result.get("native_result") or {
            key: value for key, value in result.items()
            if key not in {"report_path", "result_dir", "native_result", "source", "return_code",
                           "simulation_run_id", "started_at", "finished_at", "duration_seconds"}
        })
        result_document.update({
            "success": bool(result.get("success")),
            "status": ("complete" if result.get("success") else
                       "exception" if result.get("error") else "failed"),
            "environment_success": bool(result.get("success")),
            "reason": ("" if result.get("success") else
                       str((result.get("error") or {}).get("message") or "")
                       if result.get("error") else "RoboDojo reported task failure"),
        })
        score_log = score_diagnostics_path(self.settings.results_path, payload["simulation_run_id"])
        files = result_files(report_path, log_path, score_log=score_log)
        video_files = [(path, kind) for path, kind in files if kind == "video"]
        result_files_only = [(path, kind) for path, kind in files if kind != "video"]
        artifact_context = {**payload, "started_at": result.get("started_at"),
                            "finished_at": result.get("finished_at"),
                            "duration_seconds": result.get("duration_seconds")}

        def publish() -> None:
            retry_delay = 1.0
            attempts = 0
            video_thread_started = False
            try:
                while True:
                    try:
                        attempts += 1
                        registered = self.result_publisher.register(payload, result_document, report_path)
                        self.emit("result_registered", payload, result_id=registered.get("result_id"),
                                  record_path=registered.get("record_path"),
                                  stored_report_path=(str(Path(registered["record_path"]) / "_result.json")
                                                      if registered.get("record_path") else ""))
                        if not video_thread_started:
                            video_thread_started = True
                            Thread(
                                target=self._publish_videos, args=(artifact_context, video_files),
                                name=f"videos-{payload['simulation_run_id']}", daemon=True,
                            ).start()
                        outcome = self.result_publisher.publish_files(
                            artifact_context, result_files_only,
                        )
                        if outcome["status"] == "complete" or not result_files_only:
                            self.emit("artifacts_published", payload, artifact_status=outcome["status"],
                                      artifact_count=len(outcome["uploaded"]), artifact_errors=outcome["errors"])
                            return
                        raise RuntimeError("artifact upload is incomplete: " + "; ".join(outcome["errors"]))
                    except Exception as exc:
                        if attempts >= 8:
                            self.emit("result_artifact_publish_exhausted", payload,
                                      artifact_status="pending", attempts=attempts, message=str(exc))
                            return
                        LOG.exception("result_artifact_retry simulation_run_id=%s retry_in_s=%.1f",
                                      payload.get("simulation_run_id"), retry_delay)
                        self.emit("result_artifact_retry", payload, retry_in_s=retry_delay, message=str(exc))
                        time.sleep(retry_delay)
                        retry_delay = min(retry_delay * 2, 60.0)
            except Exception:
                LOG.exception("result_artifact_publisher_stopped simulation_run_id=%s",
                              payload.get("simulation_run_id"))

        Thread(target=publish, name=f"artifacts-{payload['simulation_run_id']}", daemon=True).start()

    def _publish_videos(self, payload: dict[str, Any], files: list[tuple[Path, str]]) -> None:
        retry_delay = 1.0
        attempts = 0
        while True:
            try:
                attempts += 1
                outcome = self.result_publisher.publish_videos(payload, files)
                if outcome["video_status"] in {"complete", "none"}:
                    self.emit("videos_published", payload, video_status=outcome["video_status"],
                              video_count=len(outcome["uploaded"]), video_errors=outcome["errors"])
                    return
                if attempts >= 8:
                    self.emit("videos_published", payload, video_status=outcome["video_status"],
                              video_count=len(outcome["uploaded"]), video_errors=outcome["errors"])
                    return
                raise RuntimeError("video upload is incomplete: " + "; ".join(outcome["errors"]))
            except Exception as exc:
                if attempts >= 8:
                    LOG.exception("video_publish_exhausted simulation_run_id=%s", payload.get("simulation_run_id"))
                    self.emit("videos_published", payload, video_status="failed", video_count=0,
                              video_errors=[str(exc)])
                    return
                LOG.warning("video_publish_retry simulation_run_id=%s retry_in_s=%.1f error=%s",
                            payload.get("simulation_run_id"), retry_delay, exc)
                time.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, 60.0)

    def _wait_episode_started(self, process: subprocess.Popen, simulation_run_id: str,
                              cancel: threading.Event, on_scene_ready=None) -> tuple[str, int | None] | None:
        marker = self.settings.results_path / "_runtime" / f"{simulation_run_id}.json"
        scene_marker = self.settings.results_path / "_runtime" / f"{simulation_run_id}.scene_ready.json"
        scene_reported = False
        while not cancel.is_set():
            if not scene_reported:
                try:
                    event = json.loads(scene_marker.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    event = {}
                if event.get("event_type") == "scene_ready":
                    scene_reported = True
                    if on_scene_ready:
                        on_scene_ready(event.get("occurred_at") or utc_now())
            try:
                event = json.loads(marker.read_text(encoding="utf-8"))
                started_at = event.get("occurred_at") if event.get("event_type") == "episode_started" else None
                if started_at is None and event.get("event_type") in {
                    "episode_finished", "execution_failed", "episode_incomplete",
                }:
                    started_at = event.get("episode_started_at")
                if isinstance(started_at, str):
                    LOG.info("episode_started simulation_run_id=%s occurred_at=%s", simulation_run_id, started_at)
                    return started_at, event.get("step_limit")
                if event.get("event_type") in {"execution_failed", "episode_incomplete", "episode_finished"}:
                    return None
            except (OSError, json.JSONDecodeError):
                pass
            if process.poll() is not None:
                return None
            time.sleep(0.25)
        return None

    def _wait_and_emit_started(self, process: subprocess.Popen, members: list[dict[str, Any]],
                               cancel: threading.Event, wave_id: str) -> None:
        with ThreadPoolExecutor(max_workers=max(1, len(members))) as pool:
            def wait_for_member(member):
                def emit_scene_ready(occurred_at):
                    self.emit("scene_ready", member["payload"], command_id=member["command_id"],
                              occurred_at=occurred_at, wave_id=wave_id)
                    member["workstation_state"] = "scene_ready"
                    with self.journal.lock, self.journal.db:
                        self.journal.db.execute(
                            "UPDATE executions SET state='scene_ready' WHERE execution_id=?",
                            (member["identity"]["execution_id"],),
                        )
                return self._wait_episode_started(
                    process, member["identity"]["simulation_run_id"], cancel,
                    on_scene_ready=emit_scene_ready,
                )

            futures = {pool.submit(wait_for_member, member): member for member in members}
            for future in as_completed(futures):
                member = futures[future]
                episode_start = future.result()
                if not episode_start or member["cancel"].is_set():
                    continue
                started_at, step_limit = episode_start
                member["started_at"] = started_at
                member["started_monotonic"] = time.monotonic()
                member["started_wall_time"] = time.time()
                member["workstation_state"] = "running"
                self.emit("execution_started", member["payload"], command_id=member["command_id"],
                          started_at=started_at, step_limit=step_limit, wave_id=wave_id)
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute(
                        "UPDATE executions SET state='running',started_at=? WHERE execution_id=?",
                        (started_at, member["identity"]["execution_id"]),
                    )

    def _wait_for_group_progress(self, group: dict[str, Any], cancel: threading.Event) -> int:
        process = group["process"]
        cancel_deadline = None
        while process.poll() is None:
            now = time.time()
            all_cancelled = True
            for member in group["members"]:
                if not member["cancel"].is_set():
                    all_cancelled = False
            if all_cancelled:
                cancel_deadline = cancel_deadline or now + 10
                if now >= cancel_deadline:
                    raise TimeoutError("stopped task group did not exit within 10s")
                time.sleep(0.25)
                continue
            time.sleep(0.5)
        return process.wait()

    def _episode_finished_at(self, simulation_run_id: str) -> str | None:
        event = self._episode_terminal_event(simulation_run_id)
        if event and event.get("event_type") == "episode_finished":
            return event["occurred_at"]
        return None

    def _episode_terminal_event(self, simulation_run_id: str) -> dict[str, Any] | None:
        marker = self.settings.results_path / "_runtime" / f"{simulation_run_id}.json"
        try:
            event = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        occurred_at = event.get("occurred_at")
        if event.get("event_type") in {"episode_finished", "execution_failed", "episode_incomplete"} and isinstance(occurred_at, str):
            LOG.info("%s simulation_run_id=%s occurred_at=%s",
                     event["event_type"], simulation_run_id, occurred_at)
            return event
        return None

    def _emit_resource_stable(self, gpu: str, payload: dict[str, Any], cancel: threading.Event) -> None:
        if cancel.is_set():
            return
        time.sleep(max(0.0, self.settings.startup_wait_s))
        with self.lock:
            active = self.active.get(gpu)
            process = active.get("process") if active else None
        memory_free = self._wait_for_stable_gpu_free(gpu, process=process, cancel=cancel)
        if memory_free is not None:
            self.emit("resource_stable", payload, resource_pool_id=payload["resource_pool_id"],
                      memory_free_mib=memory_free, observed_at=utc_now())

    def _wait_for_stable_gpu_free(
        self,
        gpu: str,
        process: subprocess.Popen | None = None,
        cancel: threading.Event | None = None,
    ) -> float | None:
        readings: list[float] = []
        deadline = time.monotonic() + self.settings.memory_stable_timeout_s
        while time.monotonic() < deadline:
            if cancel and cancel.is_set():
                return None
            reading = self._gpu_free_memory(gpu)
            if reading is None:
                readings.clear()
            else:
                readings.append(reading)
                readings = readings[-self.settings.memory_stable_samples:]
                if (len(readings) == self.settings.memory_stable_samples and
                        max(readings) - min(readings) <= self.settings.memory_stable_delta_mib):
                    return readings[-1]
            if process is not None and process.poll() is not None:
                return None
            if cancel and cancel.wait(self.settings.memory_sample_interval_s):
                return None
            if cancel is None:
                time.sleep(self.settings.memory_sample_interval_s)
        LOG.warning("gpu_memory_stability_timeout gpu_index=%s", gpu)
        return None

    def _emit_release(self, payload: dict[str, Any], final_state: str) -> bool:
        gpu = self.settings.workstation_gpu(payload["workstation_id"])
        if gpu is None:
            return False
        memory_free = (
            self._gpu_free_memory(gpu)
            if final_state == "stopped" or self.station_workers is not None
            else self._wait_for_stable_gpu_free(gpu)
        )
        if memory_free is not None:
            return self._complete_release(payload, final_state, memory_free, allow_active=True)
        LOG.error("workstation_release_blocked execution_id=%s reason=gpu_memory_sample_unavailable",
                  payload.get("execution_id"))
        return False

    @staticmethod
    def _gpu_free_memory(gpu: str) -> float | None:
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--id", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True, timeout=5,
            ).strip().splitlines()[0]
            return float(output)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None

    def _abort_cancelled_build(self, gpu, member):
        with self.lock:
            group = self.active.get(gpu, {})
            ticket = member.get("process")
            if (group.get("state") != "resident" or not ticket or gpu in self._reclaiming
                    or not any(item is member for item in group["members"])
                    or any(row.get("gpu_index") == gpu for row in self.unresolved.values())):
                return
            for item in group["members"]:
                other_ticket = item.get("process")
                if (not item["cancel"].is_set() or item.get("workstation_state") != "preparing"
                        or other_ticket is None or other_ticket.worker is not ticket.worker):
                    return
            self._reclaiming.add(gpu)
        try:
            if self.station_workers.abort_build(gpu, ticket):
                LOG.info("cancelled_resident_build_stopped gpu_index=%s generation=%s", gpu, ticket.root.name)
        except (OSError, RuntimeError, subprocess.SubprocessError):
            LOG.exception("cancelled_resident_build_stop_failed gpu_index=%s", gpu)
        finally:
            with self.lock:
                self._reclaiming.discard(gpu)

    def _stop(self, command: dict[str, Any], payload: dict[str, Any]) -> None:
        execution_id = payload["execution_id"]
        found = None
        with self.lock:
            for gpu, active in self.active.items():
                members = active.get("members", []) if "members" in active else [active]
                member = next((item for item in members
                               if item["identity"].get("execution_id") == execution_id), None)
                if member:
                    if member["identity"].get("workstation_id") != payload.get("workstation_id"):
                        raise ValueError("stop workstation_id does not match execution")
                    process = member.get("process") if active.get("state") == "resident" else active.get("process")
                    found = (gpu, active, member)
                    graded = (active.get("state") == "resident"
                              and self._episode_terminal_event(member["identity"]["simulation_run_id"]))
                    if not graded and member.get("workstation_state") != "cleaning" and (process is None or process.poll() is None):
                        member["stop_requested"] = True
                        member["cancel"].set()
                    else:
                        member["stop_requested"] = False
                    break
        if found:
            gpu, active, member = found
            if not member.get("stop_requested", True):
                # The worker already exited and is finishing its own terminal
                # event.  Do not race it by rewriting a successful result as
                # stopped; the stop command is still idempotently completed.
                self.journal.command_state(command["command_id"], "completed")
                return
            if active.get("state") == "resident":
                self.station_workers.cancel(member["identity"]["simulation_run_id"])
            elif "members" in active:
                if active.get("state") == "collecting":
                    finished_at = utc_now()
                    result = {"success": False, "source": "robodojo_runtime",
                              "error": {"code": "execution_stopped", "message": "stopped before wave launch"},
                              "finished_at": finished_at}
                    with self.journal.lock, self.journal.db:
                        self.journal.db.execute(
                            "UPDATE executions SET state='stopped_unreleased',finished_at=?,result_json=? WHERE execution_id=?",
                            (finished_at, json.dumps(result), execution_id),
                        )
                    self.journal.command_state(member["command_id"], "completed")
                    self._end_policy_session(member["payload"], status="execution_stopped")
                    self.emit("execution_stopped", member["payload"], command_id=member["command_id"],
                              finished_at=finished_at, duration_seconds=None)
                    released = False
                    try:
                        released = self._try_release_unresolved(member["payload"], "stopped")
                    except Exception:
                        LOG.exception("queued_wave_stop_release_failed execution_id=%s", execution_id)
                    with self.lock:
                        if member in active["members"]:
                            active["members"].remove(member)
                        if not released:
                            self._remember_unresolved(execution_id, member["payload"])
                        if not active["members"] and self.active.get(gpu) is active:
                            self.active.pop(gpu, None)
                else:
                    cancel_path = (self.settings.results_path / "_runtime" / "cancel" /
                                   f"{member['identity']['simulation_run_id']}.json")
                    cancel_path.parent.mkdir(parents=True, exist_ok=True)
                    cancel_path.write_text(json.dumps({"cancelled_at": utc_now()}), encoding="utf-8")
                    if all(item["cancel"].is_set() for item in active.get("members", [])):
                        signal_wave = getattr(self.docker, "signal_wave", None)
                        wave_ids = [group["wave_id"] for group in active.get("group_runs", [])]
                        if not wave_ids:
                            wave_ids = [active["wave_id"]]
                        if signal_wave:
                            for wave_id in wave_ids:
                                signal_wave(gpu, wave_id, "TERM")
                        process = active.get("process")
                        if process and process.poll() is None:
                            try:
                                process.wait(timeout=3)
                            except subprocess.TimeoutExpired:
                                if signal_wave:
                                    for wave_id in wave_ids:
                                        signal_wave(gpu, wave_id, "KILL")
                                try:
                                    process.wait(timeout=3)
                                except subprocess.TimeoutExpired:
                                    LOG.error("execution_wave_stop_exit_unconfirmed wave_id=%s gpu_index=%s",
                                              active["wave_id"], gpu)
            else:
                self.docker.signal_execution(gpu, member["identity"]["simulation_run_id"])
                process = active.get("process")
                if process and process.poll() is None:
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.docker.signal_execution(gpu, member["identity"]["simulation_run_id"], "KILL")
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            LOG.error("execution_stop_exit_unconfirmed execution_id=%s gpu_index=%s",
                                      execution_id, gpu)
        else:
            # After a runtime restart the process is gone from ``active`` but
            # the durable execution row is deliberately retained in
            # ``unresolved``.  Treat stop as a recovery operation instead of
            # acknowledging a no-op and leaving the row/workstation running.
            with self.lock:
                entry = self.unresolved.get(execution_id)
            with self.journal.lock:
                row = self.journal.db.execute(
                    "SELECT * FROM executions WHERE execution_id=?", (execution_id,),
                ).fetchone()
            if entry is not None or row is not None:
                row_dict = dict(row) if row is not None else None
                recovered = self._payload_from_unresolved(execution_id, entry or {}, row_dict)
                if recovered.get("workstation_id") != payload.get("workstation_id"):
                    raise ValueError("stop workstation_id does not match execution")
                state = row_dict.get("state") if row_dict else None
                if state in {"succeeded_unreleased", "failed_unreleased", "exception_unreleased"}:
                    # The execution already reached a terminal state before a
                    # restart; the recovery loop finishes resource release.
                    pass
                elif state == "stopped_unreleased":
                    self.emit(
                        "execution_stopped", recovered, command_id=command["command_id"],
                        finished_at=row_dict.get("finished_at") if row_dict else utc_now(),
                        duration_seconds=None,
                        event_id=f"evt_execution_stopped_{execution_id}",
                    )
                elif state in {"succeeded", "failed", "exception", "stopped"}:
                    # Idempotent retry: the execution is already terminal.  A
                    # stale unreleased row is still allowed to finish cleanup.
                    if state == "stopped":
                        self.unresolved.pop(execution_id, None)
                else:
                    gpu_index = recovered.get("gpu_index") or row_dict.get("gpu_index")
                    wave_id = row_dict.get("wave_id") or self._find_wave_id(execution_id)
                    terminate = getattr(self.docker, "terminate_wave" if wave_id else "terminate_execution", None)
                    if terminate is None:
                        raise RuntimeError("runtime cannot verify and stop the recovered execution")
                    run_id = wave_id or recovered.get("simulation_run_id")
                    if terminate(gpu_index, run_id) is False:
                        raise RuntimeError("recovered execution exit was not confirmed")
                    finished_at = utc_now()
                    result = {"success": False, "source": "robodojo_runtime",
                              "error": {"code": "execution_stopped", "message": "stopped by operator"},
                              "finished_at": finished_at}
                    with self.journal.lock, self.journal.db:
                        self.journal.db.execute(
                            "UPDATE executions SET state='stopped_unreleased',finished_at=?,result_json=? "
                            "WHERE execution_id=? AND state NOT IN ('succeeded','failed','exception','stopped')",
                            (finished_at, json.dumps(result), execution_id),
                        )
                    self._end_policy_session(recovered, status="execution_stopped")
                    self.emit("execution_stopped", recovered, command_id=command["command_id"],
                              finished_at=finished_at,
                              duration_seconds=self._duration(row_dict.get("started_at") if row_dict else None,
                                                             finished_at),
                              event_id=f"evt_execution_stopped_{execution_id}")
            else:
                # A start is recorded in the runtime journal before its worker
                # or wave can launch. No row therefore means this assignment
                # never started on this runtime; persist a terminal stop so the
                # normal memory-stability recovery can release it durably.
                gpu = self.settings.workstation_gpu(payload["workstation_id"])
                if gpu is None:
                    raise ValueError("workstation_id does not belong to this node")
                identity = {key: payload[key] for key in (
                    "batch_id", "item_id", "execution_id", "simulation_run_id", "node_id",
                    "workstation_id", "resource_pool_id", "process_id", "gpu_id", "policy_id",
                    "policy_instance_id", "policy_session_id", "config_version",
                ) if payload.get(key) is not None}
                finished_at = utc_now()
                result = {"success": False, "source": "robodojo_runtime",
                          "error": {"code": "execution_stopped", "message": "stopped before runtime start"},
                          "finished_at": finished_at}
                with self.journal.lock, self.journal.db:
                    self.journal.db.execute(
                        "INSERT OR IGNORE INTO executions(execution_id,command_id,gpu_index,workstation_id,"
                        "identity_json,state,finished_at,result_json) VALUES(?,?,?,?,?,?,?,?)",
                        (execution_id, command["command_id"], gpu, payload["workstation_id"],
                         json.dumps(identity), "stopped_unreleased", finished_at, json.dumps(result)),
                    )
                recovered = {**identity, "execution_id": execution_id,
                             "workstation_id": payload["workstation_id"], "gpu_index": gpu}
                self._remember_unresolved(execution_id, recovered, recovered)
                self.emit("execution_stopped", recovered, command_id=command["command_id"],
                          finished_at=finished_at, duration_seconds=None,
                          event_id=f"evt_execution_stopped_{execution_id}")
        self.journal.command_state(command["command_id"], "completed")
        return

    def reconcile(self, command_id: str, payload: Any) -> dict[str, Any]:
        reports = []
        expected = payload.get("executions", []) if isinstance(payload, dict) else []
        if not isinstance(expected, list):
            return {"command_id": command_id, "executions": reports}
        rows = {row["execution_id"]: row for row in self.journal.executions()}
        with self.lock:
            for requested in expected:
                if not isinstance(requested, dict) or not isinstance(requested.get("execution_id"), str):
                    continue
                execution_id = requested["execution_id"]
                active = next((item for item in self.active.values()
                               if any(member["identity"].get("execution_id") == execution_id
                                      for member in (item.get("members", []) if "members" in item else [item]))), None)
                if active:
                    member = next(member for member in (active.get("members", []) if "members" in active else [active])
                                  if member["identity"].get("execution_id") == execution_id)
                    state = member.get("workstation_state", "preparing")
                    reports.append({"execution_id": execution_id,
                                    "state": state if state in {"preparing", "scene_ready", "running"} else "unknown",
                                    "cleaned": False, "started_at": member.get("started_at")})
                    continue
                row = rows.get(execution_id)
                if row and row["state"] in {
                    "succeeded", "failed", "exception", "succeeded_unreleased", "failed_unreleased",
                    "exception_unreleased",
                } and row["result_json"]:
                    state = row["state"].removesuffix("_unreleased")
                    reports.append({"execution_id": execution_id, "state": state,
                                    "cleaned": row["state"] in {"succeeded", "failed", "exception"},
                                    "result": json.loads(row["result_json"]), "started_at": row["started_at"],
                                    "finished_at": row["finished_at"]})
                elif row and row["state"] in {"stopped", "stopped_unreleased"}:
                    reports.append({"execution_id": execution_id, "state": "absent",
                                    "cleaned": row["state"] == "stopped",
                                    "started_at": row["started_at"], "finished_at": row["finished_at"]})
                elif row is None and execution_id not in self.unresolved:
                    # The runtime commits an execution row before queueing a
                    # worker or wave member. With no active member, no journal
                    # row means this execution was never launched here.
                    reports.append({"execution_id": execution_id, "state": "absent", "cleaned": True})
                else:
                    reports.append({"execution_id": execution_id, "state": "unknown", "cleaned": False})
        return {"command_id": command_id, "executions": reports}

    def emit(self, event_type: str, payload: dict[str, Any], **extra: Any) -> None:
        event = {key: payload[key] for key in (
            "batch_id", "item_id", "execution_id", "simulation_run_id", "node_id",
            "resource_pool_id", "workstation_id", "process_id", "gpu_id", "policy_id",
            "policy_instance_id", "policy_session_id", "config_version",
        ) if payload.get(key) is not None}
        event_id = extra.pop("event_id", None) or f"evt_{uuid.uuid4().hex}"
        event.update(extra)
        event.update({"event_id": event_id, "event_type": event_type,
                      "node_id": self.settings.node_id, "occurred_at": utc_now()})
        self.journal.add_event(event)
        LOG.info("runtime_event event_type=%s execution_id=%s event_id=%s", event_type,
                 event.get("execution_id"), event["event_id"])


def make_handler(service: RuntimeService, token: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "RoboDojoRuntime/0.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            LOG.info("http %s - %s", self.address_string(), fmt % args)

        def _auth(self) -> bool:
            if not token:
                return True
            return self.headers.get("Authorization") == f"Bearer {token}"

        def _json(self, status: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            value = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(value, dict):
                raise ValueError("JSON object required")
            return value

        def do_GET(self) -> None:
            if not self._auth():
                return self._json(401, {"error": {"code": "unauthorized", "message": "invalid runtime token"}})
            if self.path == "/healthz":
                return self._json(200, {"ok": True})
            if self.path == "/v1/runtime/status":
                return self._json(200, service.status())
            if self.path.startswith("/v1/runtime/events"):
                return self._json(200, {"events": service.journal.pending_events()})
            self._json(404, {"error": {"code": "not_found", "message": "unknown endpoint"}})

        def do_POST(self) -> None:
            if not self._auth():
                return self._json(401, {"error": {"code": "unauthorized", "message": "invalid runtime token"}})
            try:
                body = self._body()
                if self.path == "/v1/runtime/commands":
                    response, status = service.command(body)
                    return self._json(status, response)
                if self.path == "/v1/runtime/events/ack":
                    event_ids = body.get("event_ids")
                    if not isinstance(event_ids, list) or any(not isinstance(value, str) for value in event_ids):
                        return self._json(
                            400,
                            {"error": {"code": "invalid_ack", "message": "event_ids must be strings"}},
                        )
                    service.journal.ack_events(event_ids)
                    return self._json(200, {"acknowledged": len(event_ids)})
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return self._json(400, {"error": {"code": "invalid_request", "message": str(exc)}})
            self._json(404, {"error": {"code": "not_found", "message": "unknown endpoint"}})

    return Handler


def serve() -> None:
    settings = Settings()
    settings.log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=settings.log_path, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    service = RuntimeService(settings)
    service.start()
    server = ThreadingHTTPServer((settings.host, settings.port), make_handler(service, settings.token))
    LOG.info("runtime_started node_id=%s host=%s port=%s gpu_indices=%s", settings.node_id,
             settings.host, settings.port, ",".join(settings.gpus))
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        service.close()


def manage(action: str, gpu: str | None = None) -> None:
    settings = Settings()
    docker = DockerRuntime(settings)
    if action == "ensure":
        docker.ensure_containers()
        return
    if action == "stop":
        for gpu in settings.gpus:
            docker.stop_container(gpu)
        return
    if action == "recreate":
        docker.recreate_containers()
        return
    if action == "remove-containers":
        for gpu in settings.gpus:
            docker.remove_container(gpu)
        return
    if action in {"start-container", "restart-container", "stop-container"}:
        if gpu is None or gpu not in settings.gpus:
            raise SystemExit(f"GPU index must be one of: {', '.join(settings.gpus)}")
        if action == "stop-container":
            docker.stop_container(gpu)
        elif action == "restart-container":
            docker.stop_container(gpu)
            docker.remove_container(gpu)
            docker.ensure_container(gpu)
        else:
            docker.ensure_container(gpu)
        print(json.dumps({"gpu_index": gpu, **docker.container_status(gpu)}))
        return
    if action == "containers":
        for gpu in settings.gpus:
            info = docker.container_status(gpu)
            print(json.dumps({"gpu_index": gpu, **info}))
        return
    if action == "check":
        if not settings.asset_mount_path.is_dir():
            raise SystemExit(f"Assets path missing: {settings.asset_mount_path}")
        docker._run(["docker", "image", "inspect", settings.image])
        print(f"configuration OK; image={settings.image}; GPUs={','.join(settings.gpus)}")
        return
    raise SystemExit(f"unknown management action: {action}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) in {2, 3} and sys.argv[1] != "serve":
        manage(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
    else:
        serve()
