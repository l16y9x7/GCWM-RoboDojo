"""Keep the tableware and procedural simulator contracts distinct from Gym.spec."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from custom_benchmark.simulation.native import NativeEpisode
from custom_benchmark.tasks.catalog import TASK_IDS, build_task


class GymLikeEnv(SimpleNamespace):
    # Gym's base environment exposes this even without a registered EnvSpec.
    spec = None


class NativeTaskContractTests(unittest.TestCase):
    def native(self, task_id='arrange_tableware_relations'):
        native = NativeEpisode.__new__(NativeEpisode)
        native.task_id = task_id
        native.seed = native.layout_id = native.actions_executed = 0
        native.env = GymLikeEnv(
            robot_manager=SimpleNamespace(robot_list=[]),
            _physics_time=lambda: 1.0,
            gen_instruction=Mock(), gen_detailed_instruction=Mock(),
        )
        payload = {
            'vision': {name: {} for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')},
            'state': {}, 'additional_info': {},
            'instruction': 'Public tableware instruction',
            'extra_info': {'detailed_instruction': 'Public tableware details'},
        }
        native.obs = SimpleNamespace(render_for_capture=Mock(), get_obs=lambda **kw: [deepcopy(payload)])
        return native

    def test_gym_spec_does_not_require_phase_or_replace_tableware_instructions(self):
        for gym_spec in (None, SimpleNamespace(id='registered-tableware-v0')):
            with self.subTest(spec=gym_spec):
                native = self.native()
                if gym_spec is not None:
                    native.env.spec = gym_spec
                observation = native.observation()
                self.assertEqual(observation['instruction'], 'Public tableware instruction')
                self.assertEqual(observation['extra_info']['detailed_instruction'], 'Public tableware details')
                self.assertNotIn('phase', observation['additional_info']['custom_benchmark'])
                native.env.gen_instruction.assert_not_called()
                native.env.gen_detailed_instruction.assert_not_called()

    def test_tableware_diagnostics_keep_reward_manager_score_and_success_gate(self):
        for gym_spec in (None, SimpleNamespace(id='registered-tableware-v0')):
            for stable, reward, success in ((True, 0.0, False), (False, 1.0, False), (True, 1.0, True)):
                with self.subTest(spec=gym_spec, stable=stable, reward=reward):
                    native = self.native()
                    native.env.spec = gym_spec
                    native.env._assess = Mock(return_value={'stable_complete': stable, 'score': -1})
                    native.env.reward_manager = SimpleNamespace(
                        get_reward=Mock(return_value=[reward]), get_score=Mock(return_value=[0.75]),
                    )
                    diagnosis = native.diagnostics()
                    self.assertEqual(diagnosis['reward'], reward)
                    self.assertEqual(diagnosis['score'], 0.75)
                    self.assertEqual(diagnosis['success'], success)
                    native.env.reward_manager.get_reward.assert_called_once_with(final_check=False, env_idx_list=[0])
                    native.env.reward_manager.get_score.assert_called_once_with(reward_lst=[reward])

    def test_all_nine_procedural_tasks_publish_only_current_phase_instruction(self):
        for task_id in TASK_IDS:
            native = self.native(task_id)
            spec = native.env.spec = build_task(task_id, 0, 0)
            phases = ('preview', 'execution') if spec.preview_instruction else ('execution',)
            for phase in phases:
                with self.subTest(task=task_id, phase=phase):
                    native.env.phase = phase
                    instruction = spec.preview_instruction if phase == 'preview' else spec.instruction
                    native.env.gen_instruction = Mock(return_value=[instruction])
                    native.env.gen_detailed_instruction = Mock(return_value=instruction)
                    observation = native.observation()
                    self.assertEqual(observation['instruction'], instruction)
                    self.assertEqual(observation['extra_info']['detailed_instruction'], instruction)
                    self.assertEqual(observation['additional_info']['custom_benchmark']['phase'], phase)
                    self.assertNotIn('metadata', observation)
                    self.assertNotIn('execution_poses', observation)

    def test_procedural_diagnostics_keep_evaluator_score_and_stable_completion(self):
        for task_id in TASK_IDS:
            for stable in (False, True):
                with self.subTest(task=task_id, stable=stable):
                    native = self.native(task_id)
                    native.env.spec = build_task(task_id, 0, 0)
                    native.env._assess = Mock(return_value={
                        'stable_complete': stable, 'score': 0.625, 'phase': 'execution',
                    })
                    native.env.reward_manager = Mock()
                    diagnosis = native.diagnostics()
                    self.assertEqual(diagnosis['score'], 0.625)
                    self.assertEqual(diagnosis['phase'], 'execution')
                    self.assertEqual(diagnosis['success'], stable)
                    self.assertEqual(diagnosis['reward'], float(stable))
                    self.assertEqual(native.env.reward_manager.mock_calls, [])


if __name__ == '__main__':
    unittest.main()
