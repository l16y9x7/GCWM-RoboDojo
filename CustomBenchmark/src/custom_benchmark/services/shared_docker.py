"""Host side of the opt-in custom10 resident worker.

A new inbox per container generation prevents replay after a crash. Jobs keep
their original result directories, session IDs and independent stop files.
Only the host starts/stops containers; all Kit calls stay in the worker.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import threading
import time
import uuid

from .runtime import safe_id
from custom_benchmark.simulation.recording import save_json

LOG = logging.getLogger(__name__)
LABEL = "custom-benchmark.shared."
CANCELLED = {"status": "cancelled", "success": False, "reason": "cancelled_before_launch"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lifecycle(run_dir):
    """Tail complete records only. The worker may still be writing a line."""
    path, offset = run_dir / "lifecycle.jsonl", 0
    while True:
        events = []
        if path.exists():
            with path.open("rb") as stream:
                stream.seek(offset)
                while (line := stream.readline()).endswith(b"\n"):
                    events.append(json.loads(line))
                    offset = stream.tell()
        yield events


class SharedDocker:
    def __init__(self, backend):
        self.backend = backend
        self.root = backend.config.results_root.resolve()
        self.idle_s = float(os.environ.get("CUSTOM_BENCHMARK_SHARED_IDLE_S", "300"))
        if not math.isfinite(self.idle_s) or self.idle_s <= 0:
            raise ValueError("CUSTOM_BENCHMARK_SHARED_IDLE_S must be positive")
        self.locks = {gpu: threading.RLock() for gpu in backend.config.gpus}
        self.watch_lock = threading.Lock()
        self.watching = set()
        self.starting = {}
        self.live = {}

    def layouts(self, gpu):
        resident = self.live.get(gpu)
        if not resident:
            return []
        try:
            layouts = read(resident["control"] / "layouts.json")
            return [x for x in layouts if isinstance(x, str)] if isinstance(layouts, list) else []
        except (OSError, ValueError):
            return []

    @staticmethod
    def name(gpu):
        return f"custom10-shared-gpu-{gpu}"

    def base(self, gpu):
        return self.root / ".shared" / ("gpu-" + gpu)

    def directory(self, payload):
        path = self.root / safe_id(payload["benchmark_version"]) / safe_id(payload["simulation_run_id"])
        if path.resolve() != path:
            raise ValueError("Unexpected shared result path")
        return path

    def owns(self, payload):
        return (self.directory(payload) / "shared_owner.json").is_file()

    @contextmanager
    def locked(self, gpu):
        # Serialize submission and retirement even across service restarts.
        with self.locks[gpu]:
            base = self.base(gpu)
            base.mkdir(parents=True, exist_ok=True)
            with (base / "host.lock").open("a") as handle:
                if os.name == "posix":
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX)
                yield

    def docker(self, *args, timeout=20):
        return subprocess.run(self.backend.docker + list(args), timeout=timeout, capture_output=True,
                              text=True, check=True,
                              env={**os.environ, "CUSTOM_BENCHMARK_POLICY_ACCESS_TOKEN": self.backend.policy_token})

    def inspect(self, gpu):
        try:
            info = json.loads(self.docker("container", "inspect", self.name(gpu)).stdout)[0]
        except subprocess.CalledProcessError as exc:
            if "No such object" in exc.stderr or "No such container" in exc.stderr:
                self.live.pop(gpu, None)
                return None
            raise
        labels = info["Config"].get("Labels") or {}
        generation = safe_id(labels.get(LABEL + "generation"))
        if (labels.get(LABEL + "node") != self.backend.config.node_id
                or labels.get(LABEL + "gpu") != gpu
                or labels.get(LABEL + "root") != str(self.root)):
            raise RuntimeError("Refusing to manage a foreign resident container")
        if not info["State"]["Running"]:
            self.live.pop(gpu, None)
            return None
        resident = {"id": info["Id"], "generation": generation, "image": info["Image"],
                    "profile": labels.get(LABEL + "profile"), "control": self.base(gpu) / generation}
        self.live[gpu] = resident
        return resident

    @staticmethod
    def done(directory, execution):
        path = directory / "shared_done.json"
        if not path.exists():
            return None
        result = read(path)
        if result.get("execution_id") != execution:
            raise RuntimeError("Resident completion identity mismatch")
        return result

    def active(self, resident):
        inbox = resident["control"] / "inbox"
        if not inbox.is_dir():
            raise RuntimeError("Resident inbox unavailable")
        for entry in inbox.glob("*.json"):
            payload = read(entry)["identity"]
            if self.done(self.directory(payload), payload["execution_id"]) is None:
                yield payload["execution_id"]
            else:
                # Keep an audit record without scanning the complete history
                # on each admission or depending on retained result archives.
                entry.rename(entry.with_suffix(".done"))

    def kill(self, gpu, resident):
        # Only called under the GPU lock, and only by immutable container ID.
        self.docker("stop", "--time", "15", resident["id"], timeout=30)
        current = self.inspect(gpu)
        return current is None or current["id"] != resident["id"]

    def retire_idle(self, gpu):
        if not self.base(gpu).exists():
            return True
        with self.locked(gpu):
            resident = self.inspect(gpu)
            return resident is None or (not any(self.active(resident)) and self.kill(gpu, resident))

    def watch_existing(self):
        for gpu in self.locks:
            if self.base(gpu).exists():
                self.watch(gpu)

    def watch(self, gpu):
        with self.watch_lock:
            if gpu not in self.watching:
                self.watching.add(gpu)
                threading.Thread(target=self.maintain, args=(gpu,), daemon=True,
                                 name=f"custom10-resident-{gpu}").start()

    def maintain(self, gpu):
        idle_since = None
        while True:
            try:
                with self.locked(gpu):
                    resident = self.inspect(gpu)
                    pending = self.starting.get(gpu)
                    if pending:
                        generation, permit, deadline = pending
                        if (not resident or resident["generation"] != generation
                                or (resident["control"] / "ready.json").exists()):
                            permit.release()
                            del self.starting[gpu]
                        elif time.monotonic() > deadline:
                            # No job could start before Kit became ready.
                            self.kill(gpu, resident)
                            continue
                    if resident is None or any(self.active(resident)):
                        idle_since = None
                    elif idle_since is None:
                        idle_since = time.monotonic()
                    elif time.monotonic() - idle_since >= self.idle_s:
                        self.kill(gpu, resident)
                        idle_since = None
            except Exception:
                LOG.exception("Resident maintenance failed on GPU %s", gpu)
            time.sleep(1 if gpu in self.starting else 15)

    def launch(self, gpu, runs, image, profile, cancel, token):
        b = self.backend
        # A just-exited generation can still own a permit until the next
        # maintenance tick. Never wait for that tick under the same GPU lock.
        previous = self.starting.pop(gpu, None)
        if previous:
            previous[1].release()
        permit = b.startup_gate.acquire(gpu, cancel)
        if permit is None:
            return None
        generation = uuid.uuid4().hex
        control = self.base(gpu) / generation
        try:
            if not token.recheck(cancel):
                return None
            (control / "inbox").mkdir(parents=True)
            cache_key = hashlib.sha256(str(b.material_cache.resolve()).encode()).hexdigest()
            cache = self.base(gpu) / ("cache-" + cache_key[:16])
            if not cache.exists():
                shutil.copytree(b.material_cache, control / "cache/ov/client")
                (control / "cache").rename(cache)
            if cancel.is_set():
                return None
            labels = {"generation": generation, "node": b.config.node_id, "gpu": gpu,
                      "root": str(self.root), "profile": profile}
            args = ["run", "--rm", "--detach", "--name", self.name(gpu),
                    "--network", "host", "--ipc", "private", "--shm-size", "4g",
                    "--log-driver", "local", "--env", "CUSTOM_BENCHMARK_POLICY_ACCESS_TOKEN",
                    "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "CUSTOM_BENCHMARK_ASSETS_ROOT=/assets",
                    "--env", "CUSTOM_BENCHMARK_EXTENSION_ROOT=/benchmark-dependencies/extensions",
                    "--env", f"CUSTOM_BENCHMARK_CAMERA_STARTUP_TIMEOUT_S={b.camera_startup_timeout}"]
            args.extend(["--device", "nvidia.com/gpu=" + gpu] if b.gpu_mode == "cdi"
                        else ["--gpus", "device=" + gpu])
            for key, value in labels.items():
                args.extend(["--label", LABEL + key + "=" + value])
            for src, dst in ((b.assets, "/assets,readonly"), (b.extensions, "/benchmark-dependencies/extensions,readonly"),
                             (cache, "/root/.cache"), (runs, "/runs"), (control, "/control")):
                args.extend(["--mount", f"type=bind,src={src.resolve()},dst={dst}"])
            args.extend(b.packing_mount())
            self.docker(*args, image, "python", "-B", "-m", "custom_benchmark.services.shared_worker",
                        "/control", timeout=120)
            self.starting[gpu] = (generation, permit, time.monotonic() + b.startup_timeout)
            permit = None
            resident = self.inspect(gpu)
            if not resident or resident["generation"] != generation:
                raise RuntimeError("Shared container exited during launch")
            return resident
        finally:
            if permit is not None:
                permit.release()

    def submit(self, gpu, directory, job, cancel, token):
        b = self.backend
        execution = safe_id(job["identity"]["execution_id"])
        if directory.resolve() != self.directory(job["identity"]):
            raise ValueError("Wrong shared result directory")
        job["output_dir"] = "/runs/" + directory.name
        image = self.docker("image", "inspect", "--format", "{{.Id}}", b.image).stdout.strip()
        expected = os.environ.get("CUSTOM_BENCHMARK_IMAGE_ID")
        if not image or (expected and image != expected):
            raise RuntimeError("Shared image does not match deployment")
        settings = [str(b.assets.resolve()), str(b.dependencies.resolve()), b.gpu_mode,
                    b.policy_url, b.policy_token, b.camera_startup_timeout, str(directory.parent.resolve())]
        # Never reuse a worker with the old in-image evaluator after a scorer rollout.
        settings.extend(b.packing_mount())
        profile = hashlib.sha256(json.dumps(settings).encode()).hexdigest()
        with self.locked(gpu):
            self.watch(gpu)
            resident = self.inspect(gpu)
            if resident and (resident["image"], resident["profile"]) != (image, profile):
                if any(self.active(resident)) or not self.kill(gpu, resident):
                    raise RuntimeError("Drain old shared worker before changing its image or configuration")
                resident = None
            if resident is None:
                resident = self.launch(gpu, directory.parent, image, profile, cancel, token)
                if not resident or cancel.is_set():
                    return None
                return self.enqueue(gpu, resident, directory, execution, job)
        # RAM may take time to free. Allow existing jobs to cancel or retire
        # while waiting. Never attach a request to a replacement generation.
        if not token.recheck(cancel):
            return None
        with self.locked(gpu):
            current = self.inspect(gpu)
            if cancel.is_set():
                return None
            if not current or current["id"] != resident["id"]:
                raise RuntimeError("Shared worker changed during RAM admission; retry the job")
            return self.enqueue(gpu, resident, directory, execution, job)

    @staticmethod
    def enqueue(gpu, resident, directory, execution, job):
        entry = resident["control"] / "inbox" / (execution + ".json")
        if entry.exists() or entry.with_suffix(".done").exists():
            raise RuntimeError("Duplicate shared execution")
        save_json(directory / "request.json", job)
        (directory / "worker.log").touch()
        save_json(directory / "shared_owner.json",
                  {"execution_id": execution, "generation": resident["generation"], "gpu": gpu})
        save_json(entry, job)
        return resident

    def owner(self, payload):
        directory = self.directory(payload)
        owner = read(directory / "shared_owner.json")
        gpu, _ = self.backend.config.station_identity(payload)
        if owner["gpu"] != gpu or owner["execution_id"] != payload["execution_id"]:
            raise RuntimeError("Resident ownership mismatch")
        return gpu, directory, safe_id(owner["generation"])

    def stopped(self, payload):
        gpu, directory, generation = self.owner(payload)
        execution = payload["execution_id"]
        if self.done(directory, execution) is not None:
            return True
        resident = self.inspect(gpu)
        return not resident or resident["generation"] != generation

    def stop(self, payload):
        gpu, directory, generation = self.owner(payload)
        if self.stopped(payload):
            return True
        (directory / "cancel").touch()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if self.done(directory, payload["execution_id"]) is not None:
                return True
            time.sleep(.25)
        with self.locked(gpu):
            resident = self.inspect(gpu)
            if not resident or resident["generation"] != generation:
                return True
            if self.done(directory, payload["execution_id"]) is not None:
                return True
            for entry in (resident["control"] / "inbox").glob("*.json"):
                other = read(entry)["identity"]
                path = self.directory(other)
                if not (path / "cancel").exists() and self.done(path, other["execution_id"]) is None:
                    return False
            return self.kill(gpu, resident)

    def run(self, directory, job, cancel, token, record, on_event):
        payload = job["identity"]
        gpu, _ = self.backend.config.station_identity(payload)
        record("admitted")
        try:
            resident = self.submit(gpu, directory, job, cancel, token)
            if resident is None:
                return dict(CANCELLED)
            start = phase_start = last_check = time.monotonic()
            waiting = ready = False
            events = lifecycle(directory)
            while True:
                done = self.done(directory, payload["execution_id"])
                now = time.monotonic()
                for event in next(events):
                    name = event.pop("event", None) or event.pop("event_type", None)
                    if name == "scene_waiting" and not waiting and not ready:
                        waiting = True
                        record("scene_waiting")
                    elif name == "scene_loading" and not ready:
                        waiting = False
                        phase_start = now
                        record("scene_loading")
                    elif name == "scene_ready" and not ready:
                        ready, waiting = True, False
                        phase_start = now
                        token.ready()
                        record("ready", startup_seconds=now - start)
                    if name in {"scene_ready", "execution_started", "execution_progress"}:
                        on_event(name, event)
                if done is not None:
                    if done.get("error") and not cancel.is_set():
                        raise RuntimeError(str(done["error"])[:2000])
                    return None
                if cancel.is_set():
                    return None
                if now - last_check >= 10:
                    live = self.inspect(gpu)
                    if not live or live["id"] != resident["id"]:
                        if self.done(directory, payload["execution_id"]) is not None:
                            continue
                        raise RuntimeError("Shared worker exited without completion; see resident logs")
                    last_check = now
                if waiting and now - start > 86400:
                    raise TimeoutError("Shared job waited over 24 hours for a compatible scene")
                if not waiting and now - phase_start > (4200 if ready else self.backend.startup_timeout):
                    raise TimeoutError("Shared worker exceeded its execution or scene startup deadline")
                cancel.wait(.25)
        finally:
            if self.owns(payload):
                clean = False
                try:
                    clean = self.stop(payload)
                finally:
                    if not clean:
                        token.quarantined = True
                        record("cleanup_unconfirmed")
                if not clean:
                    raise RuntimeError("Shared cleanup unconfirmed; sibling jobs protected")
