from __future__ import annotations

import ast
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from src.eval_client.policy_access_client import PolicyAccessModelClient
from src.eval_client.session_eval import eval_session

ROOT = Path(__file__).resolve().parents[1]


class FakeEnv:
    num_envs = 1
    task_name = "test"
    env_seeds = [5]
    step_lim = 2

    def __init__(self):
        self.take_action_cnt = [0]
        self.success = [True]  # The simulator's initial flag is not a verdict.
        self.actions = []
        self.ended = False
        self.finish_env_from_policy = Mock(side_effect=self.finish)
        self.mark_runtime_episode_incomplete = Mock()

    def is_episode_end(self):
        return self.ended

    def get_obs(self):
        return {"state": {"left_ee_joint_state": [0.25]}, "additional_info": {"frequency": 30}}

    def take_action(self, action):
        self.actions.append(action)
        self.take_action_cnt[0] += 1
        if self.take_action_cnt[0] >= self.step_lim:
            self.success[0] = False
            self.ended = True

    def finish(self, env_idx):
        self.ended = True
        self.success[env_idx] = False


def session_client(responses):
    client = PolicyAccessModelClient.__new__(PolicyAccessModelClient)
    client.identity = {
        "policy_session_id": "session-1", "execution_id": "exec-1",
        "simulation_run_id": "run-1", "workstation_id": "station-1",
    }
    client.session_id = "session-1"
    client.timeout_s = 1
    client.sequence = 0
    client.closed = False
    replies = iter(responses)

    def request(method, path, *args, **kwargs):
        if path.endswith("/reset"):
            return {}
        if "/actions?" in path:
            return next(replies)
        return {}

    client._request = Mock(side_effect=request)
    return client


class SessionEvalTests(unittest.TestCase):
    def test_wait_chunk_and_budget_end_preserve_observations_and_verdict(self):
        env = FakeEnv()
        client = session_client([])
        messages = [None, {
            "kind": "action", "identity": client.identity, "action_type": "joint_chunk",
            "action": {"actions": [{"joint": 1}, {"joint": 2}, {"joint": 3}]},
        }]
        client = session_client(messages)

        eval_session(env, client)

        self.assertEqual(env.actions, [{"joint": 1}, {"joint": 2}])
        env.finish_env_from_policy.assert_not_called()
        env.mark_runtime_episode_incomplete.assert_not_called()
        observations = [c.args[2]["observation"] for c in client._request.call_args_list
                        if c.args[1].endswith("/observations")]
        self.assertEqual(len(observations), 1)  # Polling wait does not send a duplicate observation.
        self.assertEqual(observations[0]["state"]["left_ee_joint_state"], [0.25])
        self.assertNotIn("step_limit", observations[0]["additional_info"]["robodojo"])
        end = client._request.call_args_list[-1]
        self.assertTrue(end.args[1].endswith("/end"))
        self.assertEqual(end.args[2]["result"]["step"], 2)
        self.assertFalse(end.args[2]["result"]["success"])

    def test_explicit_policy_done_is_judged_by_the_simulator(self):
        env = FakeEnv()
        client = session_client([{"kind": "policy_done", "policy_session_id": "session-1"}])
        eval_session(env, client)
        env.finish_env_from_policy.assert_called_once_with(0)
        self.assertEqual(env.actions, [])
        self.assertFalse(client._request.call_args_list[-1].args[2]["result"]["success"])

    def test_exchange_error_does_not_report_the_initial_success_flag(self):
        env = FakeEnv()
        client = Mock()
        client.call.side_effect = [None, RuntimeError("observation rejected"), None]
        with self.assertRaisesRegex(RuntimeError, "observation rejected"):
            eval_session(env, client)
        env.mark_runtime_episode_incomplete.assert_called_once()
        self.assertFalse(client.call.call_args.kwargs["obs"]["success"])


class SessionConfigTests(unittest.TestCase):
    def test_api_mode_never_reads_local_policy_config(self):
        # main.py boots Isaac at import time; execute its pure config reader separately.
        path = ROOT / "src/eval_client/main.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "_eval_batch_from_deploy")
        load_yaml = Mock(return_value={"eval_batch": True})
        namespace = {"os": os, "ROOT_DIR": str(ROOT), "load_yaml": load_yaml}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        with patch.dict(os.environ, {"ROBODOJO_POLICY_ACCESS_URL": "http://policy.invalid"}):
            with patch("os.path.isfile", side_effect=AssertionError("policy lookup is forbidden")):
                self.assertFalse(namespace["_eval_batch_from_deploy"]("cloud_only_policy"))
        load_yaml.assert_not_called()
        with patch.dict(os.environ, {"ROBODOJO_POLICY_ACCESS_URL": ""}):
            with patch("os.path.isfile", return_value=True):
                self.assertTrue(namespace["_eval_batch_from_deploy"]("legacy_policy"))
        load_yaml.assert_called_once()


class ClientLaunchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        git_bash = Path("C:/Program Files/Git/bin/bash.exe")
        cls.bash = str(git_bash) if os.name == "nt" and git_bash.is_file() else shutil.which("bash")
        if cls.bash is None:
            raise unittest.SkipTest("Bash is required for client launch checks")

    def run_client(self, api_url, wave=False):
        with tempfile.TemporaryDirectory() as temporary:
            scripts = Path(temporary) / "scripts"
            scripts.mkdir()
            shutil.copyfile(ROOT / "scripts/robodojo.sh", scripts / "robodojo.sh")
            (scripts / "eval_policy.sh").write_text("#!/usr/bin/env bash\necho simulator-entry-reached\n")
            environment = {**os.environ, "ROBODOJO_POLICY_ACCESS_URL": api_url,
                           "ROBODOJO_POLICY_SESSION_ID": "" if wave else "session-1",
                           "ROBODOJO_WAVE_MANIFEST_PATH": "wave.json" if wave else ""}
            return subprocess.run([
                self.bash, str(scripts / "robodojo.sh"), "client", "--task", "stack_blocks",
                "--policy-name", "cloud_only_policy", "--policy-host", "policy-session.invalid",
                "--policy-port", "1", "--connect-timeout", "0.01",
            ], env=environment, capture_output=True, text=True, timeout=15)

    def test_session_and_wave_launch_with_no_policy_directory(self):
        for wave in (False, True):
            with self.subTest(wave=wave):
                result = self.run_client("http://policy.invalid", wave=wave)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("simulator-entry-reached", result.stdout)
                self.assertNotIn("could not reach", result.stderr)

    def test_direct_websocket_still_requires_the_adapter(self):
        result = self.run_client("")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("policy deploy adapter not found", result.stderr)
        self.assertNotIn("simulator-entry-reached", result.stdout)


if __name__ == "__main__":
    unittest.main()
