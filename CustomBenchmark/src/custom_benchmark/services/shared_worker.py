"""One Kit main thread per GPU. Network waits and recording stay in episode threads."""
from concurrent.futures import Future
from dataclasses import dataclass
import json
from pathlib import Path
import queue
import signal
import sys
import threading
import time
import traceback

from .worker import make_case
from ..simulation.bootstrap import asset_preflight
from ..simulation.episode import run_episode
from ..simulation.recording import save_json


@dataclass
class Pending:
    config: object
    event: object
    future: Future
    since: float
    loading: float | None = None


class Station:
    """Only the owning thread may touch the native scene or its clock."""
    def __init__(self, owner, native):
        self.owner = owner
        self.native = native
        self.actions_executed = 0
        self.closed = False

    def _invoke(self, method, *args):
        def perform():
            try:
                return getattr(self.native, method)(*args)
            finally:
                self.actions_executed = self.native.actions_executed
        return self.owner.call(perform)

    def observation(self):
        return self._invoke("observation")

    def physics_time(self):
        return self._invoke("physics_time")

    def diagnostics(self):
        return self._invoke("diagnostics")

    def shelf_record(self):
        return self._invoke("shelf_record")

    def finish_preview(self, seconds):
        return self._invoke("finish_preview", seconds)

    def apply_action(self, action):
        return self._invoke("apply_action", action)

    def close(self):
        def release():
            if self.closed:
                return
            self.closed = True
            try:
                self.native.close()
            except Exception as exc:
                self.owner.failure = f"Station cleanup failed: {exc}"
                raise
            finally:
                self.owner.active -= 1
        self.owner.call(release)


class Dispatcher:
    def __init__(self, world, profile, proof, gather_s=3.0, control=None):
        self.control = control
        self.world, self.profile, self.snapshot = world, profile, proof
        self.gather_s = gather_s
        self.requests = queue.Queue()
        self.pending = []
        self.active = 0
        self.local = threading.local()
        self.failure = None

    def proof(self, root):
        if Path(root).resolve() != Path(self.snapshot["assets_root"]):
            raise ValueError("Cannot switch asset roots in a live worker")
        return dict(self.snapshot)

    def call(self, function):
        future = Future()
        self.requests.put((function, future))
        return future.result()

    def acquire(self, config, event):
        ticket = Pending(config, event, Future(), time.monotonic())
        event("scene_waiting")
        self.call(lambda: self.pending.append(ticket))
        handle, elapsed = ticket.future.result()
        self.local.handle = handle
        return handle, elapsed

    def tick(self, timeout=0.02):
        try:
            function, future = self.requests.get(timeout=timeout)
        except queue.Empty:
            pass
        else:
            try:
                future.set_result(function())
            except Exception as exc:
                future.set_exception(exc)
        for p in list(self.pending):
            if Path(p.config.cancel_path).exists():
                self.pending.remove(p)
                p.future.set_result((None, time.monotonic() - p.since))
        if not self.pending:
            return
        try:
            self._admit()
        except Exception as exc:
            # A partial world construction must never be reused.
            self.failure = str(exc)
            for p in self.pending:
                if not p.future.done():
                    p.future.set_exception(RuntimeError(self.failure))
            self.pending.clear()

    def _admit(self):
        first = self.pending[0]
        if self.failure:
            raise RuntimeError(self.failure)
        # Drain for the oldest incompatible request. Never mutate an occupied stage.
        if self.active and not self.world.can_open(first.config):
            return
        if not self.active and time.monotonic() - first.since < self.gather_s:
            return
        group = [p for p in self.pending if self.profile(p.config) == self.profile(first.config)]
        if not self.active:
            # prepare() keeps an existing compatible stage, including on a
            # single-slot reset. It also checks multiplicity for repeated layouts.
            for p in group:
                p.event("scene_loading")
                p.loading = time.monotonic()
            if self.control:
                save_json(self.control / "layouts.json", [])
            self.world.prepare([p.config for p in group])
            if self.control:
                save_json(self.control / "layouts.json", [
                    f"{p.config.task_id}:{p.config.seed}:{p.config.identity['layout_id']}" for p in group
                ])
            if not self.world.can_open(first.config):
                raise RuntimeError("Prepared world has no matching slot")
        for p in group:
            if not self.world.can_open(p.config):
                continue
            if p.loading is None:
                p.event("scene_loading")
                p.loading = time.monotonic()
            handle = Station(self, self.world.open(p.config))
            self.active += 1
            self.pending.remove(p)
            p.future.set_result((handle, p.loading - p.since))


def execute(job, output, dispatcher):
    done = {"execution_id": job["identity"]["execution_id"]}
    try:
        config, policy = make_case(job)
        try:
            result = run_episode(config, policy, shared=dispatcher)
        finally:
            # Even a failed result write must release the slot on the main thread.
            handle = getattr(dispatcher.local, "handle", None)
            if handle is not None and not handle.closed:
                handle.close()
        if result.get("cleanup_error"):
            raise RuntimeError(result["cleanup_error"])
        message = result.get("traceback") or str(result["status"])
    except Exception as exc:
        done["error"] = str(exc)
        message = traceback.format_exc()
    with (output / "worker.log").open("a", encoding="utf-8") as log:
        print(message, file=log)
    save_json(output / "shared_done.json", done)


def serve(control, dispatcher, stopping, runs=Path("/runs")):
    inbox = control / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    seen, threads = set(), {}
    save_json(control / "ready.json", {"ready": True})
    scan_at = 0
    while True:
        dispatcher.tick()
        if time.monotonic() < scan_at:
            continue
        scan_at = time.monotonic() + .1
        for output, thread in list(threads.items()):
            if not thread.is_alive():
                del threads[output]
                if not (output / "shared_done.json").is_file():
                    dispatcher.failure = f"Missing completion marker in {output}"
        if dispatcher.failure and not threads:
            raise RuntimeError(dispatcher.failure)
        if stopping.is_set() or dispatcher.failure:
            if not threads:
                return
            continue
        for path in sorted(inbox.glob("*.json")):
            if path in seen:
                continue
            job = json.loads(path.read_text(encoding="utf-8"))
            identity = job["identity"]
            output = Path(job["output_dir"]).resolve(strict=True)
            if (output.parent != runs.resolve() or output.name != identity["simulation_run_id"]
                    or path.stem != identity["execution_id"]):
                raise ValueError("Shared job identity or output path mismatch")
            seen.add(path)
            if (output / "shared_done.json").exists():
                continue
            thread = threading.Thread(target=execute, args=(job, output, dispatcher),
                                      name=path.stem, daemon=True)
            threads[output] = thread
            thread.start()


def main():
    from ..simulation.config import launch_app
    control = Path(sys.argv[1])
    proof = asset_preflight("/assets")
    app = launch_app("cpu")
    from ..simulation.shared_native import SharedWorld, profile
    world = SharedWorld(app)
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    try:
        serve(control, Dispatcher(world, profile, proof, control=control), stopping)
    finally:
        world.close()
        app.close()


if __name__ == "__main__":
    main()
