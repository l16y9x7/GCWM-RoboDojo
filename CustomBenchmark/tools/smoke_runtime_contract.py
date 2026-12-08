"""CPU-only contract checks. These are not a substitute for the Isaac smoke."""
from __future__ import annotations
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from custom_benchmark.simulation.bootstrap import RUNTIME_ROOT, activate, verify_snapshot
from custom_benchmark.simulation.control import validate_action
from custom_benchmark.simulation.episode import EpisodeConfig, run_episode
from custom_benchmark.simulation.protocols import PolicyResponse


def joint_action():
    return {"left_arm_joint_state": [0.] * 6, "left_ee_joint_state": [0.],
            "right_arm_joint_state": [0.] * 6, "right_ee_joint_state": [1.]}


class Policy:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.observations, self.ends = [], []
    def prepare_case(self, metadata): pass
    def reset(self): pass
    def update_obs(self, obs): self.observations.append(obs)
    def get_action(self): return next(self.responses)
    def on_trial_end(self, result): self.ends.append(result.copy())
    def close(self): pass


class Native:
    instance = None
    succeed_after = 1
    def __init__(self, config, app):
        Native.instance = self
        self.actions_executed = 0
        self.time = 2.0
    def physics_time(self): return self.time
    def diagnostics(self):
        success = self.actions_executed >= self.succeed_after
        return {"success": success, "score": 100.0 if success else 0.0}
    def observation(self): return {"step": self.actions_executed, "time": self.time}
    def apply_action(self, action):
        self.actions_executed += 1
        self.time += .04
        return self.diagnostics()
    def close(self): pass


class Recorder:
    def __init__(self, *args, **kwargs): pass
    def capture(self, *args): pass
    def begin_action(self, *args): pass
    def finish_action(self, *args): pass
    def close(self): return {}


class Contracts(unittest.TestCase):
    def run_fake(self, policy, *, step_limit=800, cancel=False, shutdown_exits=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            layout = root / "Eval_Layout/CustomBenchmark/arx_x5/0/task_0.json"
            layout.parent.mkdir(parents=True)
            layout.write_text("{}", encoding="utf-8")
            config = EpisodeConfig(root, layout, root / "result", step_limit=step_limit, record_video=False)
            module = types.ModuleType("custom_benchmark.simulation.native")
            module.NativeEpisode = Native
            class ClosingApp:
                def close(self):
                    raise SystemExit(0)
            with patch.dict(sys.modules, {module.__name__: module}), \
                 patch("custom_benchmark.simulation.episode.asset_preflight", return_value={"assets_root": str(root)}), \
                 patch("custom_benchmark.simulation.episode.EpisodeRecorder", Recorder), \
                 patch("custom_benchmark.simulation.config.launch_app", return_value=ClosingApp()):
                if shutdown_exits:
                    with self.assertRaises(SystemExit):
                        run_episode(config, policy, is_cancelled=lambda: cancel)
                    result = json.loads((root / "result/result.json").read_text())
                    events = [json.loads(line) for line in (root / "result/lifecycle.jsonl").read_text().splitlines()]
                    self.assertEqual(events[-1]["event"], "execution_finished")
                else:
                    result = run_episode(config, policy, app=object(), is_cancelled=lambda: cancel)
            persisted = json.loads((root / "result/result.json").read_text())
            self.assertEqual(result["success"], persisted["success"])
            return result

    def test_wait_does_not_step_or_duplicate_observation(self):
        Native.succeed_after = 1
        policy = Policy([PolicyResponse("wait"), PolicyResponse("wait"), PolicyResponse("actions", [joint_action()])])
        result = self.run_fake(policy)
        self.assertTrue(result["success"])
        self.assertEqual([obs["step"] for obs in policy.observations], [0, 1])
        self.assertAlmostEqual(Native.instance.time, 2.04)

    def test_budget_interrupts_chunk(self):
        Native.succeed_after = 100
        policy = Policy([PolicyResponse("actions", [joint_action()] * 4)])
        result = self.run_fake(policy, step_limit=2)
        self.assertEqual(result["status"], "step_limit")
        self.assertEqual(Native.instance.actions_executed, 2)

    def test_bad_chunk_is_rejected_before_first_action(self):
        policy = Policy([PolicyResponse("actions", [joint_action(), {"GCWM": "wait"}])])
        result = self.run_fake(policy)
        self.assertEqual(result["status"], "exception")
        self.assertEqual(Native.instance.actions_executed, 0)

    def test_cancel_before_policy_submission(self):
        policy = Policy([])
        result = self.run_fake(policy, cancel=True)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(policy.observations, [])

    def test_policy_done_is_not_environment_success(self):
        Native.succeed_after = 100
        result = self.run_fake(Policy([PolicyResponse("done")]))
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "failed")

    def test_probe_provenance_and_completion_survive_exit_during_app_close(self):
        Native.succeed_after = 100
        policy = Policy([PolicyResponse("actions", [joint_action()]), PolicyResponse("done")])
        policy.probe_kind = "deterministic_hold_probe"
        result = self.run_fake(policy, shutdown_exits=True)
        self.assertTrue(result["probe"])
        self.assertTrue(result["policy_adapter_executed"])
        self.assertFalse(result["policy_executed"])
        self.assertFalse(result["external_policy_executed"])
        self.assertEqual(result["llm_requests"], 0)
        self.assertEqual(result["executed_action_steps"], 1)
        self.assertEqual(result["policy_backend"], "deterministic_hold_probe")

    def test_reject_nonfinite_and_partial_commands(self):
        for action in [{"GCWM": "wait"}, {"left_arm_joint_state": [0] * 6}]:
            with self.assertRaises(ValueError): validate_action(action)
        for value in [float("nan"), float("inf"), 1.1, -0.1]:
            action = joint_action()
            action["left_ee_joint_state"] = [value]
            with self.assertRaises(ValueError): validate_action(action)

    def test_snapshot_and_private_imports(self):
        self.assertGreater(verify_snapshot()["verified_files"], 40)
        with tempfile.TemporaryDirectory() as temp:
            activate(temp)
            for package in ("env", "utils", "task", "env_cfg"):
                origin = importlib.util.find_spec(package).origin
                self.assertTrue(Path(origin).is_relative_to(RUNTIME_ROOT))

    def test_foreign_engine_module_fails_closed(self):
        foreign = types.ModuleType("env")
        foreign.__file__ = str(ROOT.parent / "other-project/env/__init__.py")
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {"env": foreign}):
            with self.assertRaises(RuntimeError): activate(temp)

    def test_all_runtime_source_parses(self):
        for path in [*RUNTIME_ROOT.rglob("*.py"), *(ROOT / "src/custom_benchmark/simulation").rglob("*.py")]:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
