import os
from runpy import run_module
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from src.eval_client.policy_access_client import PolicyAccessModelClient
from src.eval_client.wave_model_client import WaveModelClient


class TwoStationTask:
    num_envs = 2
    env_seed_list = (0, 1)
    dt = 0.004
    step_lim = 10

    def __init__(self, config, app):
        self.scene_manager = Mock()
        self.robot_manager = Mock(robot_list=[])
        self.reward_manager = Mock()


def make_eval_env():
    # Load the real EvalEnv action/termination path without Isaac, assets or a policy server.
    modules = {name: Mock() for name in (
        "client_server.ws.model_client", "env.observation_manager.obs_manager",
        "env.seed_manager.seed_manager", "numpy", "transforms3d", "utils.cluttered_generator",
        "utils.pipeline_utils", "utils.save_file", "websockets",
    )}
    modules["task.RoboDojo.task_registry"] = SimpleNamespace(load_task_class=lambda name: (name, TwoStationTask))
    config = SimpleNamespace(
        eval_cfg={"task_name": "test", "policy_name": "test", "config_name": "test"},
        deploy_cfg={"port": 1},
    )
    environment = {"ROBODOJO_RUN_ID": "test", "ROBODOJO_POLICY_ACCESS_URL": "", "ROBODOJO_WAVE_MANIFEST_PATH": ""}
    with patch.dict(sys.modules, modules), patch.dict(os.environ, environment):
        factory = run_module("src.eval_client.eval_env")["create_eval_env"]
        env = factory(config, app=None)
    env.obs_manager.collect_interval = 0
    env.robot_manager.control_manager.get_empty.return_value = [0]
    env.validate_action_dict = Mock()
    env.get_action_type = Mock(return_value="joint")
    env.get_obs_batch = Mock()
    return env


class EpisodeEndTests(unittest.TestCase):
    def test_api_session_dispatch_does_not_import_a_policy_package(self):
        env = make_eval_env()
        env.deploy_cfg["policy_name"] = "cloud_only_policy_without_local_files"
        env.model_client = PolicyAccessModelClient.__new__(PolicyAccessModelClient)
        with patch("src.eval_client.session_eval.eval_session") as run:
            env.eval_one_episode()
            run.assert_called_once_with(env, env.model_client)
            run.reset_mock()
            env.eval_one_episode_batch()
            run.assert_called_once_with(env, env.model_client)

    def test_wave_dispatch_does_not_import_a_policy_package(self):
        env = make_eval_env()
        env.deploy_cfg["policy_name"] = "cloud_only_policy_without_local_files"
        env.model_client = WaveModelClient.__new__(WaveModelClient)
        with patch("src.eval_client.wave_eval.eval_wave") as run:
            env.eval_one_episode_batch()
        run.assert_called_once_with(env, env.model_client)

    def test_direct_websocket_still_uses_the_policy_deploy_module(self):
        env = make_eval_env()
        env.deploy_cfg["policy_name"] = "legacy_test_policy"
        env.model_client = object()
        deploy = SimpleNamespace(eval_one_episode=Mock(), eval_one_episode_batch=Mock())
        with patch.dict(sys.modules, {"XPolicyLab.policy.legacy_test_policy.deploy": deploy}):
            env.eval_one_episode()
            env.eval_one_episode_batch()
        deploy.eval_one_episode.assert_called_once_with(TASK_ENV=env, model_client=env.model_client)
        deploy.eval_one_episode_batch.assert_called_once_with(TASK_ENV=env, model_client=env.model_client)

    def test_episode_started_notification_is_idempotent_per_station(self):
        env = make_eval_env()
        env.runtime_started_envs = set()
        env._write_runtime_lifecycle = Mock()

        env._notify_runtime_episode_started(0)
        env._notify_runtime_episode_started(0)
        env._notify_runtime_episode_started(1)

        self.assertEqual(env._write_runtime_lifecycle.call_args_list, [
            call("episode_started", env_idx=0), call("episode_started", env_idx=1),
        ])

    def test_each_wave_physics_advance_refreshes_progress_for_active_stations(self):
        env = make_eval_env()
        env.robot_manager.control_manager.is_empty.side_effect = [False, False, True, True]
        env.step = Mock()
        env._notify_runtime_progress = Mock()
        env._finish_action_batch = Mock()
        env.physx_monitor_enabled = False

        completed = env.advance_action_batch([0, 1])

        self.assertEqual(completed, [0, 1])
        env.step.assert_called_once_with(env_idx_list=[0, 1], preserve_pending=True)
        self.assertEqual(env._notify_runtime_progress.call_args_list, [call(0), call(1)])

    def test_only_the_station_at_its_limit_gets_its_final_check(self):
        # Station 1 satisfies a terminal-only condition. Station 0 times out.
        def rewards(final_check, env_idx_list=None):
            check_station_one = env_idx_list is None or 1 in env_idx_list
            return [0.0, float(final_check and check_station_one)]

        for active, station_one_steps in (([0], 8), ([0, 1], 9)):
            with self.subTest(active=active):
                env = make_eval_env()
                env._initialize_station_world = Mock()
                env.take_action_cnt = [9, 8]
                env.reward_manager.get_reward.side_effect = rewards

                env.take_action_batch([{} for _ in active], env_idx_list=active)
                self.assertEqual(env.end_flag, [True, False])
                self.assertEqual(env.success, [False, True])
                self.assertEqual(env.take_action_cnt, [10, station_one_steps])
                env.get_obs_batch.assert_called_once_with(env_idx_list=[0], last_frame=True)

                for _ in range(env.step_lim - station_one_steps):
                    env.take_action_batch([{}], env_idx_list=[1])
                self.assertEqual(env.take_action_cnt, [10, 10])
                self.assertEqual(env.end_flag, [True, True])
                self.assertEqual(env.success, [False, True])
                self.assertEqual(env.get_obs_batch.call_args_list, [
                    call(env_idx_list=[0], last_frame=True), call(env_idx_list=[1], last_frame=True),
                ])

    def test_unscoped_episode_end_still_checks_the_whole_batch(self):
        env = make_eval_env()
        env.take_action_cnt = [10, 10]
        env.reward_manager.get_reward.return_value = [1.0, 0.0]
        self.assertTrue(env.is_episode_end())
        self.assertEqual(env.success, [True, False])
        env.get_obs_batch.assert_called_once_with(env_idx_list=[0, 1], last_frame=True)
