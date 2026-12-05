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


def make_eval_env(*, validate_actions=False):
    # Load the real EvalEnv action/termination path without Isaac, assets or a policy server.
    if validate_actions:
        # Import before patch.dict snapshots sys.modules; NumPy's native module
        # cannot be unloaded by that context and reimported on Python 3.14.
        import numpy  # noqa: F401
    modules = {name: Mock() for name in (
        "client_server.ws.model_client", "env.observation_manager.obs_manager",
        "env.seed_manager.seed_manager", "numpy", "transforms3d", "utils.cluttered_generator",
        "utils.pipeline_utils", "utils.save_file", "websockets",
    )}
    if validate_actions:
        del modules["numpy"]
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
    if not validate_actions:
        env.validate_action_dict = Mock()
        env.get_action_type = Mock(return_value="joint")
    env.get_obs_batch = Mock()
    return env


def make_action_env():
    env = make_eval_env(validate_actions=True)
    env.robot_action_dim_info = {"arm_dim": [2, 2], "ee_dim": [1, 1]}
    env.robot_manager.robot_list = [
        SimpleNamespace(type="target", arm_name=f"{side}_arm", gripper_name=f"{side}_ee", ee_type="hand")
        for side in ("left", "right")
    ]
    env.robot_manager.process_name.side_effect = lambda name: name + "_joint_state"
    env._notify_runtime_progress = Mock()
    return env


def joint_action():
    return {
        "left_arm_joint_state": [0.0, 0.1], "left_ee_joint_state": [0.0],
        "right_arm_joint_state": [0.0, 0.1], "right_ee_joint_state": [0.0],
    }


class ActionValidationTests(unittest.TestCase):
    def test_single_arm_robot_accepts_unprefixed_joint_actions(self):
        env = make_action_env()
        env.robot_action_dim_info = {"arm_dim": [2], "ee_dim": [1]}
        env.robot_manager.robot_list = [
            SimpleNamespace(type="target", arm_name="arm", gripper_name="ee", ee_type="hand"),
        ]

        queued = env._queue_action_batch([
            {"arm_joint_state": [0.0, 0.1], "ee_joint_state": [0.0]},
        ], env_idx_list=[0])

        self.assertEqual(queued, [0])
        self.assertEqual(env.take_action_cnt, [1, 0])

    def test_real_validator_accepts_joint_and_ee_without_solving_or_consuming_support(self):
        env = make_action_env()
        env.support_arm_action = [[{"support": "pending"}], []]
        actions = [joint_action(), {
            "left_ee_pose": [0.0] * 7, "left_ee_joint_state": [0.0],
            "right_ee_pose": [0.0] * 7, "right_ee_joint_state": [0.0],
        }]

        for action in actions:
            env.validate_action_dict(action)

        self.assertEqual(env.take_action_cnt, [0, 0])
        self.assertEqual(env.support_arm_action, [[{"support": "pending"}], []])
        env.robot_manager.solve_ik.assert_not_called()
        env.robot_manager.control_manager.push.assert_not_called()

    def test_support_arm_is_not_required_in_policy_action(self):
        env = make_action_env()
        env.robot_manager.robot_list[1].type = "support"
        env.support_arm_action = [[{"right_arm_joint_state": [0.5, 0.6]}], []]
        action = {key: value for key, value in joint_action().items() if key.startswith("left_")}

        env.validate_action_dict(action)
        queued = env._queue_action_batch([action], env_idx_list=[0])

        self.assertEqual(queued, [0])
        self.assertEqual(env.take_action_cnt, [1, 0])
        self.assertEqual(env.support_arm_action, [[{"right_arm_joint_state": [0.5, 0.6]}], []])

    def test_malformed_actions_are_rejected_before_control_work(self):
        env = make_action_env()
        missing = joint_action()
        del missing["right_ee_joint_state"]
        wrong_dimension = {**joint_action(), "left_arm_joint_state": [0.0]}
        for action in (
            None, {"GCWM": "wait"}, {}, missing, wrong_dimension,
            {**joint_action(), "left_arm_joint_state": ["bad", "data"]},
            {**joint_action(), "left_arm_joint_state": [float("nan"), 0.0]},
            {**joint_action(), "left_arm_joint_state": [float("inf"), 0.0]},
            {**joint_action(), "left_ee_pose": [0.0] * 7},
        ):
            with self.subTest(action=action), self.assertRaises((TypeError, ValueError)):
                env.validate_action_dict(action)
        self.assertEqual(env.take_action_cnt, [0, 0])
        env.robot_manager.control_manager.push.assert_not_called()

    def test_real_batch_preflight_prevents_partial_counters_or_control(self):
        env = make_action_env()

        with self.assertRaisesRegex(ValueError, "GCWM"):
            env._queue_action_batch([joint_action(), {"GCWM": "wait"}], env_idx_list=[0, 1])

        self.assertEqual(env.take_action_cnt, [0, 0])
        env.robot_manager.control_manager.push.assert_not_called()


class EpisodeEndTests(unittest.TestCase):
    def test_station_start_reports_each_slots_enforced_limit(self):
        env = make_eval_env()
        env.inbox = Mock()
        env.station_items = [{"simulation_run_id": "a"}, {"simulation_run_id": "b"}]
        env.station_step_limit = (800, 300).__getitem__
        env._notify_runtime_episode_started(0)
        env._notify_runtime_episode_started(1)
        self.assertEqual(env.inbox.marker.call_args_list, [
            call(env.station_items[0], "episode_started", step_limit=800),
            call(env.station_items[1], "episode_started", step_limit=300),
        ])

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
