"""Launch one persistent Kit process per GPU, with an independent handle per run."""
from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import threading
import time
from uuid import uuid4

from src.eval_client.resident import now, read_json, write_json


class StationTicket:
    def __init__(self, worker, root, run):
        self.worker = worker
        self.pid = worker.pid
        self.root = root
        self.run = run

    def poll(self):
        if (self.root / "released" / (self.run + ".json")).is_file():
            return 0
        code = self.worker.poll()
        if code is None:
            return None
        failure = read_json(self.root / "failure.json")
        if failure:
            marker = self.root.parents[2] / (self.run + ".json")
            previous = read_json(marker) or {}
            if previous.get("event_type") not in {"episode_finished", "execution_failed"}:
                write_json(marker, {"event_type": "execution_failed", "simulation_run_id": self.run,
                                    "occurred_at": failure["at"], "reason": failure["reason"],
                                    "episode_started_at": previous.get("occurred_at")})
        return code or 1

    def wait_result(self, read_terminal):
        while True:
            if read_terminal(self.run):
                return 0
            code = self.poll()
            if code is not None:
                return code
            time.sleep(0.2)

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while (code := self.poll()) is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self.run, timeout)
            time.sleep(0.2)
        return code


class StationWorkers:
    def __init__(self, docker):
        self.docker = docker
        self.settings = docker.settings
        self.workers = {}
        self.lock = threading.Lock()

    def gpu_dir(self, gpu):
        return self.settings.results_path / "_runtime" / "workers" / gpu

    def ready_pools(self):
        with self.lock:
            workers = list(self.workers.items())
        return [f"{self.settings.node_id}-gpu-{gpu}" for gpu, (process, root) in workers
                if process.poll() is None and (root / "ready.json").is_file()]

    def stop_previous(self, gpu):
        state = read_json(self.gpu_dir(gpu) / "current.json")
        if state:
            self.docker.terminate_wave(gpu, state["generation"])
            (self.gpu_dir(gpu) / "current.json").unlink(missing_ok=True)

    def start(self, gpu):
        self.stop_previous(gpu)
        generation = "resident_" + uuid4().hex
        root = self.gpu_dir(gpu) / generation
        root.mkdir(parents=True)
        mounted = Path("/workspace/RoboDojo/eval_result/_runtime/workers") / gpu / generation
        marker = f"/tmp/robodojo-wave-{generation}.pid"
        settings = self.settings
        env = {**os.environ, "ROBODOJO_POLICY_ACCESS_URL": settings.policy_access_url,
               "ROBODOJO_POLICY_ACCESS_TOKEN": settings.policy_access_token,
               "ROBODOJO_RUN_ID": generation, "ROBODOJO_SCENE_PREP_MODE": settings.scene_prep_mode}
        command = ["docker", "exec"]
        for variable in ("ROBODOJO_POLICY_ACCESS_URL", "ROBODOJO_POLICY_ACCESS_TOKEN", "ROBODOJO_RUN_ID",
                         "ROBODOJO_SCENE_PREP_MODE", "SIM_EXEC_CPU_THREADS"):
            command.extend(["-e", variable])
        args = ["python", "-u", "-m", "src.eval_client.main", "--station-inbox", str(mounted),
                "--env_cfg_type", settings.env_cfg, "--device_id", "0", "--policy_name", "resident",
                "--port", "1", "--additional_info", generation, "--seed", "0",
                "--enable_cameras", "--headless", "--kit_args", "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"]
        script = ("source /root/miniconda3/etc/profile.d/conda.sh && conda activate RoboDojo && "
                  'cd /workspace/RoboDojo && export PYTHONPATH="$PWD:$PWD/XPolicyLab:${PYTHONPATH:-}" '
                  'CUDA_VISIBLE_DEVICES=0 && echo $$ > ' + shlex.quote(marker) + " && exec " + shlex.join(args))
        command.extend([settings.container_name(gpu), "bash", "-lc", script])
        # The generation is persisted before launch so an interrupted manager
        # can verify and reap its precise container process before reusing the GPU.
        write_json(self.gpu_dir(gpu) / "current.json", {"generation": generation})
        path = settings.log_path.parent / "executions" / (generation + ".log")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab", buffering=0) as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.workers[gpu] = process, root
        return process, root

    def submit(self, gpu, payload, log_path, record_generation):
        run = payload["simulation_run_id"]
        with self.lock:
            worker, root = self.workers.get(gpu, (None, None))
            if worker is None or worker.poll() is not None:
                worker, root = self.start(gpu)
            item = {field: payload[field] for field in
                    ("simulation_run_id", "execution_id", "workstation_id", "policy_session_id", "task_name")}
            seed = int(payload.get("seed", 0))
            layout = payload.get("layout_id")
            capacity = self.settings.workstation_capacity(gpu)
            slot = int(item["workstation_id"].rsplit("-ws-", 1)[1]) - 1
            if not 0 <= slot < capacity:
                raise ValueError(f"workstation {item['workstation_id']} is outside GPU {gpu} capacity {capacity}")
            item.update(slot_index=slot, seed=seed, layout_id=seed if layout is None else int(layout), env_cfg=self.settings.env_cfg,
                        policy_name=payload.get("policy_name") or self.settings.policy_name or payload["policy_id"],
                        queued_at=now(), capacity=capacity)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(f"GPU {gpu} worker log: {log_path.parent / (root.name + '.log')}\n", encoding="utf-8")
            record_generation(root.name)
            write_json(root / "pending" / (run + ".json"), item)
            return StationTicket(worker, root, run)

    def cancel(self, run):
        write_json(self.settings.results_path / "_runtime" / "cancel" / (run + ".json"), {"cancelled_at": now()})
