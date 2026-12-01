import os
from runpy import run_module
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch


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
