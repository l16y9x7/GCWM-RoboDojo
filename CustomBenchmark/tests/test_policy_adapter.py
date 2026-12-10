import unittest
import copy
import subprocess
import sys
from pathlib import Path
from custom_benchmark.adapters.xpolicylab import XPolicyLabAdapter


class FakeClient:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def call(self, method, **kwargs):
        self.calls.append((method, kwargs))
        return next(self.replies) if method == "get_action" else None

    def close(self):
        self.closed = True


class PolicyAdapterTests(unittest.TestCase):
    def test_shared_worker_keeps_private_utils_after_transport_setup(self):
        root = Path(__file__).resolve().parents[1]
        for websocket in (False, True):
            with self.subTest(websocket=websocket):
                subprocess.run([sys.executable, "-B", "-c", """
import sys
from pathlib import Path
from importlib.util import find_spec
sys.path.insert(0, str(Path('src').resolve()))
from custom_benchmark.simulation.bootstrap import activate
from custom_benchmark.adapters.xpolicylab import enable_xpolicylab
activate('.')
enable_xpolicylab(websocket=sys.argv[1] == 'True')
assert Path(find_spec('utils.rotations').origin).resolve() == Path('runtime/utils/rotations.py').resolve()
assert Path(find_spec('XPolicyLab.utils.process_data').origin).resolve() == Path('XPolicyLab/utils/process_data.py').resolve()
""", str(websocket)], cwd=root, check=True)

    def custom_observation(self):
        return {"vision": {"cam_head": {"color": [1, 2, 3]}}, "state": {"left_ee_joint_state": [.2]},
                "additional_info": {"frequency": 25, "custom_benchmark": {
                    "benchmark_id": "custom10", "benchmark_version": "0.1.0", "task_id": "arrange_tableware_relations",
                    "seed": 2, "layout_id": 4, "executed_action_steps": 7, "pictures_behind": 0,
                    "physics_time_seconds": 2.28}}}

    def test_slimagent_status_maps_without_mutation_or_benchmark_rename(self):
        client = FakeClient([])
        adapter = XPolicyLabAdapter(client, wait_marker={"robodojo": "wait"})
        original = self.custom_observation()
        baseline = copy.deepcopy(original)
        adapter.update_obs(original)
        sent = client.calls[-1][1]["obs"]
        self.assertEqual(sent["additional_info"]["robodojo"], {
            "step": 7, "task_name": "arrange_tableware_relations", "layout": 4, "pictures_behind": 0})
        self.assertEqual(sent["additional_info"]["custom_benchmark"], baseline["additional_info"]["custom_benchmark"])
        self.assertEqual(original, baseline)
        self.assertIs(sent["vision"], original["vision"])
        self.assertEqual(sent["state"], baseline["state"])

    def test_slimagent_never_substitutes_seed_for_missing_layout(self):
        observation = self.custom_observation()
        del observation["additional_info"]["custom_benchmark"]["layout_id"]
        adapter = XPolicyLabAdapter(FakeClient([]), wait_marker={"robodojo": "wait"})
        with self.assertRaisesRegex(ValueError, "layout_id"):
            adapter.update_obs(observation)

    def test_slimagent_alias_is_allowlisted_and_native_can_opt_out(self):
        observation = self.custom_observation()
        observation["additional_info"]["custom_benchmark"].update(score=100, contacts={"secret": True}, step_limit=800)
        client = FakeClient([])
        adapter = XPolicyLabAdapter(client, observation_profile="slimagent_arx")
        adapter.update_obs(observation)
        alias = client.calls[-1][1]["obs"]["additional_info"]["robodojo"]
        self.assertEqual(set(alias), {"step", "task_name", "layout", "pictures_behind"})
        native = XPolicyLabAdapter(client, wait_marker={"robodojo": "wait"}, observation_profile="native")
        native.update_obs(observation)
        self.assertNotIn("robodojo", client.calls[-1][1]["obs"]["additional_info"])

    def test_wait_action_and_completion_are_distinct(self):
        marker = {"robodojo": "wait"}
        action = {"left_arm_joint_state": [0] * 6}
        client = FakeClient([[marker], [action], []])
        adapter = XPolicyLabAdapter(client, wait_marker=marker)
        adapter.prepare_case({"task_id": "arrange_tableware_relations"})
        adapter.reset()
        adapter.update_obs({"vision": {}})
        self.assertEqual(adapter.get_action().kind, "wait")
        result = adapter.get_action()
        self.assertEqual(result.kind, "actions")
        self.assertEqual(result.actions, [action])
        self.assertEqual(adapter.get_action().kind, "done")
        self.assertEqual(sum(call[0] == "update_obs" for call in client.calls), 1)
        adapter.on_trial_end({"success": False})
        adapter.close()
        self.assertTrue(client.closed)

    def test_wait_cannot_be_executed_as_a_joint_chunk(self):
        marker = {"GCWM": "wait"}
        adapter = XPolicyLabAdapter(FakeClient([[marker, {"joint": [0]}]]), wait_marker=marker)
        with self.assertRaisesRegex(ValueError, "mixed"):
            adapter.get_action()

    def test_none_is_not_silent_completion(self):
        with self.assertRaises(ValueError):
            XPolicyLabAdapter(FakeClient([None])).get_action()

