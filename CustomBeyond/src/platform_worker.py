"""Network-isolated CustomBeyond worker used by the mixed console on node 63."""

from __future__ import annotations

from datetime import datetime, timezone
from http.client import HTTPConnection
import json
import math
from pathlib import Path
import socket
import time
import traceback

from registration import case
from suite import SUITE, VERSION

OUTPUT = Path("/output")
CHANNEL = OUTPUT / "policy.sock"
VIEWS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def task_for(identity):
    if (identity.get("benchmark_id"), identity.get("benchmark_version")) != (SUITE, VERSION):
        raise ValueError("Expected CustomBeyond 1.0.0")
    return case(identity["task_name"], identity.get("seed", 0), identity.get("layout_id", 0))


def policy_observation(env):
    """Expose only native RGB, X5 state, current instruction and time budget."""
    raw = env.get_obs(native_gripper=True)
    state = {}
    for side in ("left", "right"):
        for field, n in (("arm_joint_state", 6), ("ee_joint_state", 1), ("ee_pose", 7)):
            key = side + "_" + field
            value = [float(v) for v in raw["state"][key]]
            if len(value) != n or not all(math.isfinite(v) for v in value):
                raise ValueError("Invalid X5 observation: " + key)
            state[key] = value
    text = env.spec.instruction
    return {
        "instruction": text,
        "extra_info": {"detailed_instruction": text},
        "data_format_version": "v1.0",
        "state": state,
        "vision": {key: {"color": raw["vision"][key]["color"]} for key in VIEWS},
        "additional_info": {
            "frequency": 25,
            "robodojo": {"step": env.steps, "step_limit": env.spec.step_limit},
        },
    }


class LocalConnection(HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(CHANNEL))


def connect_policy(identity):
    from custom_benchmark.adapters.xpolicylab import XPolicyLabAdapter, enable_xpolicylab

    enable_xpolicylab(websocket=False)
    from custom_benchmark.adapters.policy_access_transport import (
        CONTROL_KEY,
        PolicyAccessModelClient,
    )

    class LocalClient(PolicyAccessModelClient):
        """Use the SDK's image codec, sequence, retry and action identity checks unchanged."""

        def _request(self, method, path, body=None, *, request_timeout_s=None, allow_empty=False):
            data = (
                None
                if body is None
                else json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
            )
            conn = LocalConnection("localhost", timeout=(request_timeout_s or self.timeout_s) + 2)
            try:
                conn.request(method, path, data, {"Content-Type": "application/json"})
                response = conn.getresponse()
                if response.status == 204 and allow_empty:
                    return None
                if not 200 <= response.status < 300:
                    raise RuntimeError(f"Policy session returned HTTP {response.status}")
                return json.loads(response.read())
            finally:
                conn.close()

    client = LocalClient("http://localhost", identity["policy_session_id"], timeout_s=10)
    for key in (
        "policy_session_id",
        "execution_id",
        "simulation_run_id",
        "workstation_id",
        "benchmark_id",
        "benchmark_version",
    ):
        if client.identity.get(key) != identity[key]:
            client.close()
            raise ValueError("Mismatched session field: " + key)
    return XPolicyLabAdapter(
        client,
        wait_marker=client.wait_marker or {CONTROL_KEY: "wait"},
        prepare_supported=False,
        observation_profile="native",
    )


def drive(env, policy, recorder, report, event, stop, validate_action):
    """Execute a whole episode. No additional sensor read or physics tick while waiting."""

    def observe():
        obs = policy_observation(env)
        recorder.capture(obs, env.steps)
        policy.update_obs(obs)

    policy.reset()
    observe()
    report.update(policy_adapter_executed=True, policy_executed=True, external_policy_executed=True)
    report["started_at"] = event("execution_started", step=0)
    while not env.done:
        reason = stop()
        if reason:
            report.update(status=reason, reason=reason)
            return
        response = policy.get_action()
        if response.kind == "wait":
            time.sleep(0.05)
            continue
        if response.kind == "done":
            report.update(status="failed", reason="policy_done_before_environment_success")
            return
        if response.kind != "actions" or not response.actions:
            raise ValueError("Expected a nonempty joint action list")
        chunk = [validate_action(action) for action in response.actions]
        for action in chunk:
            reason = stop()
            if reason:
                report.update(status=reason, reason=reason)
                return
            recorder.begin_action(action, env.steps + 1, env.steps / 25)
            env.advance(action)
            result = env.result()
            recorder.finish_action(result, env.steps / 25)
            report.update(executed_action_steps=env.steps, score=result["score"])
            event("execution_progress", step=env.steps, physics_time_seconds=env.steps / 25)
            observe()
            if env.done:
                if result["success"]:
                    report.update(status="succeeded", success=True, reason="environment_success")
                elif result["failure"]:
                    report.update(status="failed", reason=result["failure"])
                else:
                    report.update(status="step_limit", reason="step_limit")
                return


def run(identity, output=OUTPUT):
    from custom_benchmark.simulation.control import validate_action
    from custom_benchmark.simulation.recording import save_json
    from platform_recording import StreamRecorder

    spec = task_for(identity)
    public = {
        k: identity[k]
        for k in (
            "execution_id",
            "simulation_run_id",
            "workstation_id",
            "policy_session_id",
            "batch_id",
            "item_id",
            "benchmark_id",
            "benchmark_version",
            "task_name",
        )
    }
    started = time.monotonic()
    trial_started = None
    report = dict(
        **public,
        identity=public,
        seed=identity.get("seed", 0),
        layout_id=identity.get("layout_id", 0),
        step_limit=spec.step_limit,
        success=False,
        status="exception",
        reason="not_started",
        score=0,
        executed_action_steps=0,
        synthetic_fixture=False,
        probe=False,
        policy_executed=False,
        policy_adapter_executed=False,
        external_policy_executed=False,
        policy_backend="console",
    )

    def event(name, **fields):
        nonlocal trial_started
        if name == "execution_started":
            trial_started = time.monotonic()
        stamp = timestamp()
        with (output / "lifecycle.jsonl").open("a", encoding="utf8") as stream:
            entry = dict(**public, event=name, timestamp=stamp, **fields)
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
        return stamp

    def stop():
        if (output / "cancel").exists():
            return "cancelled"
        if time.monotonic() - started >= 3600:
            return "wall_timeout"
        return None

    app = env = recorder = policy = None
    try:
        from platform_x5 import verify_robot

        verify_robot()
        from custom_benchmark.simulation.config import launch_app

        app = launch_app(device="cpu")
        from station import Station

        env = Station(app, spec)
        env.start()
        if env.done or env.result()["success"]:
            raise RuntimeError("Unexpected initial completion")
        event("scene_ready", physics_time_seconds=0.0)
        recorder = StreamRecorder(output, fps=25)
        policy = connect_policy(identity)
        drive(env, policy, recorder, report, event, stop, validate_action)
    except Exception as exc:
        report.update(status="exception", success=False, reason=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        if env is not None and hasattr(env, "judge"):
            report["executed_action_steps"] = env.steps
            report["physics_time_seconds"] = env.steps / 25
            report["final_diagnostics"] = env.result()
            report["score"] = report["final_diagnostics"]["score"]
        if recorder is not None:
            try:
                report["artifacts"] = recorder.close()
            except Exception as exc:
                report["recording_error"] = str(exc)
        if policy is not None:
            policy.close()
        report["finished_at"] = timestamp()
        report["wall_seconds"] = time.monotonic() - started
        if trial_started is not None:
            report["duration_seconds"] = time.monotonic() - trial_started
        save_json(output / "result.json", report)
        event(
            "execution_finished",
            status=report["status"],
            success=report["success"],
            step=report["executed_action_steps"],
            result_file="result.json",
        )
        # The host sends the final minimal verdict and publishes the artifacts.
        # Persist everything before Kit closes because it can terminate the process.
        if env is not None:
            try:
                env.close()
            except Exception:
                traceback.print_exc()
        if app is not None:
            app.close()
    return report


if __name__ == "__main__":
    run(json.loads((OUTPUT / "request.json").read_text(encoding="utf-8"))["identity"])
