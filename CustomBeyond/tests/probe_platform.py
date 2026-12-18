"""Opt-in GPU replay with a loopback-only policy/result double and fresh runtime DB.

Run with the CustomBenchmark release on PYTHONPATH. Never use the production
scheduler or result store. Requires a path to one independently recorded success.
"""

from __future__ import annotations
from base64 import b64decode
from collections import Counter
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import threading
import time
import traceback

from custom_benchmark.services.docker_backend import DockerBackend
from custom_benchmark.services.runtime import RuntimeConfig, RuntimeService
from custom_benchmark.services.beyond import BEYOND, IMAGE_ID


class Replay:
    def __init__(self, trace, early):
        self.actions = trace[:4] if early else trace
        self.frames = self.sent = self.polls = 0
        self.policy = None
        self.report = None
        self.end = None
        self.videos = {}
        self.files = {}
        self.errors = []
        self.final = {}
        self.policy_key = secrets.token_hex(16)
        self.result_key = secrets.token_hex(16)
        self.feedback = []
        self.initial_images = {}

    def receive(self, body):
        seq = body["sequence"]
        assert seq == self.frames + 1
        assert body["identity"] == self.policy["identity"]
        obs = body["observation"]
        assert set(obs) == {
            "state",
            "vision",
            "additional_info",
            "instruction",
            "extra_info",
            "data_format_version",
        }
        assert obs["extra_info"] == {"detailed_instruction": obs["instruction"]}
        info = obs["additional_info"]
        assert set(info) == {"frequency", "robodojo"} and info["frequency"] == 25
        assert set(info["robodojo"]) == {"step", "step_limit"}
        assert info["robodojo"]["step"] == self.frames
        assert set(obs["vision"]) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
        for k, view in obs["vision"].items():
            assert set(view) == {"color"}
            jpg = b64decode(view["color"]["xpl_image_base64"], validate=True)
            assert jpg.startswith(b"\xff\xd8") and b"XPL-RGB1" in jpg and len(jpg) > 1024
            if not self.frames:
                self.initial_images[k] = hashlib.sha256(jpg).hexdigest()
        state = obs["state"]
        assert len(state) == 6
        for side in ("left", "right"):
            for suffix, n in (("arm_joint_state", 6), ("ee_pose", 7), ("ee_joint_state", 1)):
                assert len(state[side + "_" + suffix]) == n
            key = side + "_ee_joint_state"
            assert 0 <= state[key][0] <= 1
        if self.frames:
            self.feedback.append({
                key: values[0] for key, values in state.items() if key.endswith("_ee_joint_state")
            })
        self.frames += 1
        return {"sequence": seq, "accepted": True}

    def handle(self, method, path, headers, data):
        is_policy = path.startswith("/v1/policy-sessions")
        key = self.policy_key if is_policy else self.result_key
        assert headers.get("Authorization") == "Bearer " + key
        if method == "PUT":
            assert data
            if path.startswith("/v1/videos/"):
                assert b"ftyp" in data[:50]
                self.videos[headers["X-Video-Camera"]] = len(data)
            else:
                assert path.startswith("/v1/results/") and "/artifacts/" in path
                self.files[path.split("/")[-1]] = len(data)
            return {"size": len(data), "status": "complete"}
        body = json.loads(data) if data else None
        if path == "/v1/policy-sessions":
            identity = body["identity"]
            assert (identity["benchmark_id"], identity["benchmark_version"]) == BEYOND
            assert not ({"task_name", "seed", "layout_id", "variant", "score"} & identity.keys())
            self.policy = dict(
                identity={**identity, "policy_instance_id": "offline_replay"},
                observation_encodings=["xpl_image_base64"],
                observation_replay=True,
            )
            return self.policy
        if is_policy:
            identity = self.policy["identity"]
            sid = identity["policy_session_id"]
            prefix = "/v1/policy-sessions/" + sid
            assert path.startswith(prefix)
            op = path[len(prefix) :]
            if not op and method == "GET":
                return self.policy
            if op == "/observations" and method == "POST":
                return self.receive(body)
            if op == "/actions?timeout_s=10" and method == "GET":
                self.polls += 1
                if self.polls == 1:
                    return None
                assert self.frames == self.sent + 1, (self.frames, self.sent)
                if self.sent >= len(self.actions):
                    return {"kind": "policy_done", "policy_session_id": sid}
                group = self.actions[self.sent : self.sent + (12 if self.sent else 1)]
                self.sent += len(group)
                if len(group) == 1:
                    return dict(identity=identity, action_type="joint", action=group[0])
                return dict(identity=identity, action_type="joint_chunk", action={"actions": group})
            if op == "/end" and method == "POST":
                self.end = body["result"]
                assert set(self.end) == {"status", "success", "step", "step_limit"}
                return {"state": "ended"}
        elif path == "/v1/results":
            self.report = body
            assert body["identity"]["policy_instance_id"] == "offline_replay"
            return {"result_id": body["result_id"]}
        elif path.endswith("/finalize"):
            self.final[path.split("/")[2]] = body
            return {"status": "complete"}
        raise RuntimeError("Unexpected replay operation")

    def server(self):
        replay = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def call(self):
                try:
                    answer = replay.handle(
                        self.command,
                        self.path,
                        self.headers,
                        self.rfile.read(int(self.headers.get("Content-Length", 0))),
                    )
                    data = json.dumps(answer).encode() if answer is not None else b""
                    self.send_response(200 if data else 204)
                except Exception:
                    replay.errors.append(traceback.format_exc())
                    data = b"{}"
                    self.send_response(400)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if data:
                    self.wfile.write(data)

            do_GET = do_POST = do_PUT = call

        return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def free_mib(gpu):
    return int(
        subprocess.check_output(
            ["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=10,
        )
        .decode()
        .strip()
    )


def check_trace(directory, replay, wire_only):
    """Check all commands and both feedback channels against their respective sources."""
    records = json.loads((directory / "actions.json").read_text())
    assert len(records) == len(replay.feedback) == len(replay.actions)
    if not wire_only:
        lines = (directory / "probe_targets.jsonl").read_text().splitlines()
        targets = [json.loads(line) for line in lines]
        assert len(targets) == len(records)
    distances, errors = [], []
    for step, (item, action, observed) in enumerate(
        zip(records, replay.actions, replay.feedback), 1
    ):
        assert item["step"] == step and item["status"] == "executed", step
        assert item["action"] == action, ("command changed", step)
        if wire_only:
            # The synthetic worker echoes its input without a physics controller.
            committed = {key: action[key][0] for key in observed}
        else:
            target = targets[step - 1]
            assert target["step"] == step
            committed = target["targets"]
        assert set(committed) == set(observed) == {"left_ee_joint_state", "right_ee_joint_state"}
        for key, value in observed.items():
            assert 0 <= value <= 1 and 0 <= committed[key] <= 1
            error = abs(value - committed[key])
            assert error < 1e-5, ("feedback mismatch", step, key, error)
            errors.append(error)
            distances.append((abs(value - action[key][0]), step, key))
    peak, at, hand = max(distances)
    return dict(
        commands_verified=len(records),
        feedback_verified=len(errors),
        max_feedback_error=max(errors),
        max_gripper_difference=peak,
        largest_command_difference_at=[at, hand],
        limited_values=sum(d >= 1e-5 for d, _, _ in distances),
    )


def run(a, replay):
    trace_dir = a.output.resolve()
    trace_dir.mkdir(mode=0o700, exist_ok=False)
    gpu = a.gpu
    start_free = 0 if a.wire_only else free_mib(gpu)
    if not a.wire_only and start_free < 13000:
        raise RuntimeError("Insufficient spare GPU memory for the probe")
    cfg = RuntimeConfig(
        "cb-replay", gpu, trace_dir / "db.sqlite3", trace_dir / "results", enabled=True
    )
    backend = DockerBackend(cfg)
    build = backend.beyond.command

    def probe_command(*args):
        argv = build(*args)
        index = argv.index("--gpus")
        filename = "loopback_worker.py" if a.wire_only else "probe_controller.py"
        worker = Path(__file__).resolve().with_name(filename)
        # Retain GPU access for real physics. Only the synthetic worker is CPU-only.
        argv[index : index + (2 if a.wire_only else 0)] = [
            "--mount",
            f"type=bind,src={worker},dst=/probe_worker.py,readonly",
        ]
        assert argv[-1] == "/beyond/platform_worker.py"
        argv[-1] = "/probe_worker.py"
        return argv

    backend.beyond.command = probe_command
    # Do not adopt, refresh or stop existing workers when replaying on an isolated DB.
    backend.residents.watch_existing = lambda: None
    backend.scene_layouts = lambda _: []

    def deny(*_):
        raise AssertionError("A replay must not touch resident workers")

    backend.retire_idle = backend.residents.run = deny
    svc = RuntimeService(cfg, backend)
    status = svc.status()
    assert status["ready"] and backend.beyond_ready()
    tag = secrets.token_hex(5)
    payload = dict(
        batch_id="replay_batch",
        item_id="replay_item",
        execution_id="cbprobe_" + tag,
        simulation_run_id="sim_" + tag,
        workstation_id=cfg.station_id,
        node_id=cfg.node_id,
        gpu_index=gpu,
        gpu_id=gpu,
        resource_pool_id=cfg.pool_id,
        process_id="custom10-" + gpu,
        policy_id="replay",
        config_version="vprobe",
        benchmark_id=BEYOND[0],
        benchmark_version=BEYOND[1],
        task_name=a.task,
        seed=a.seed,
        layout_id=a.layout,
    )
    directory = backend._run_directory(payload)
    assert len(bytes(directory / "policy.sock")) <= 107
    cmd = dict(
        node_id=cfg.node_id,
        command_type="start_execution",
        command_id="test_" + tag,
        payload=payload,
    )
    start = time.monotonic()
    minimum = start_free
    print(json.dumps(dict(directory=str(directory), gpu=gpu, free_mib=start_free)), flush=True)
    assert svc.command(cmd)["accepted"]
    tick = 0
    while svc.active:
        time.sleep(1)
        tick += 1
        if not a.wire_only:
            minimum = min(minimum, free_mib(gpu))
        if tick % 30 == 0:
            print("progress", tick, replay.frames, start_free - minimum, flush=True)
        if time.monotonic() - start > 1200:
            svc.command({**cmd, "command_type": "stop_execution", "command_id": "stop_" + tag})
            break
    deadline = time.monotonic() + 90
    while svc.active and time.monotonic() < deadline:
        time.sleep(0.5)
    assert not svc.active
    events = svc.events()
    counts = Counter(e["event_type"] for e in events)
    check = svc.reconcile([payload])[0]
    report = check["result"]
    summary = dict(
        test="synthetic_wire_only" if a.wire_only else "loopback_replay",
        task=a.task,
        seed=a.seed,
        layout_id=a.layout,
        status=report["status"],
        reason=report.get("reason"),
        error=report.get("error"),
        steps=report.get("executed_action_steps"),
        score=report.get("score"),
        gpu=gpu,
        free_delta_mib=start_free - minimum,
        elapsed_s=round(time.monotonic() - start, 2),
        events=counts,
        frames=replay.frames,
        first_frames=replay.initial_images,
        actions=replay.sent,
        polls=replay.polls,
        videos=replay.videos,
        files=replay.files,
        errors=replay.errors[:2],
        end=replay.end,
        cleaned=check["cleaned"],
    )
    (trace_dir / "probe.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    assert not replay.errors and check["cleaned"]
    assert report["status"] == ("failed" if a.early else "succeeded"), report.get("reason")
    assert report["success"] is (not a.early)
    summary["trace"] = check_trace(directory, replay, a.wire_only)
    (trace_dir / "probe.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["trace"]), flush=True)
    assert report["executed_action_steps"] == replay.frames - 1 == len(replay.actions)
    assert replay.report["result"]["status"] == report["status"] == replay.end["status"]
    assert replay.final["videos"]["video_status"] == "complete" and len(replay.videos) == 3
    assert replay.final["results"]["artifact_status"] == "complete" and replay.files
    assert counts["execution_progress"] == report["executed_action_steps"]
    for event in (
        "scene_ready",
        "execution_started",
        "execution_finished",
        "execution_released",
        "policy_session_bound",
        "artifacts_published",
        "videos_published",
        "result_registered",
    ):
        assert counts[event] == 1, event
    assert not (directory / "policy.sock").exists()
    assert (directory / "request.json").stat().st_mode & 0o777 == 0o640
    assert (directory / "identity.json").stat().st_mode & 0o777 == 0o600
    for key in ("publication", "session_cleanup"):
        assert json.loads((directory / (key + ".json")).read_text())["status"] == "complete"
    svc.acknowledge([e["event_id"] for e in events])
    assert not svc.events() and not backend.memory_guard.active
    svc.db.close()
    print("PASS: isolated CustomBeyond platform replay")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--task", default="tandem_ferry")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout", type=int, default=0)
    parser.add_argument("--early", action="store_true")
    parser.add_argument(
        "--wire-only", action="store_true", help="CPU synthetic frames, no Isaac or GPU"
    )
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Probe checks require Python assertions")
    # Match the systemd service before starting any threads in this standalone CLI.
    os.umask(0o077)
    if a.wire_only:
        a.early = True
    replay = Replay(json.loads(a.trajectory.read_text()), a.early)
    with replay.server() as httpd:
        url = "http://127.0.0.1:" + str(httpd.server_port)
        os.environ.update(
            CUSTOM_BENCHMARK_POLICY_ACCESS_URL=url,
            CUSTOM_BENCHMARK_RESULT_URL=url,
            CUSTOM_BENCHMARK_POLICY_ACCESS_TOKEN=replay.policy_key,
            CUSTOM_BENCHMARK_RESULT_TOKEN=replay.result_key,
            CUSTOM_BENCHMARK_IMAGE_ID=IMAGE_ID,
            CUSTOM_BENCHMARK_WORKER_MODE="shared",
            CUSTOM_BEYOND_ROOT=str(Path(__file__).resolve().parents[1]),
        )
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            run(a, replay)
        finally:
            httpd.shutdown()
            thread.join(3)


if __name__ == "__main__":
    main()
