"""Offline reward regressions: geometry alone must not earn placement success."""
from dataclasses import replace
import importlib.util
from itertools import product
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from task.RoboDojo.tasks._tableware_relations import (
    LABELS, PlacementState, StableHold, assess_arrangement,
)

TABLE_Z = 0.765
TABLE_BOUNDS = np.array([[-0.7, -0.6], [0.7, 0.5]])


def box_vertices(size):
    return np.asarray(list(product((-1, 1), repeat=3)), dtype=float) * np.asarray(size) / 2


def yaw_quaternion(degrees):
    half = np.deg2rad(degrees) / 2
    return np.array([np.cos(half), 0, 0, np.sin(half)])


def valid_states():
    sizes = {"plate": (0.1296, 0.1295, 0.0357), "cup": (0.072, 0.072, 0.072),
             "fork": (0.0278654332, 0.22, 0.020387598), "spoon": (0.0562311023, 0.1715165241, 0.0298760159)}
    positions = {"plate": (0, -0.08), "cup": (0, -0.08 + 0.1295/2 + 0.072/2 + 0.04),
                 "fork": (-0.1296/2 - sizes["fork"][0]/2 - 0.03, -0.08),
                 "spoon": (0.1296/2 + sizes["spoon"][0]/2 + 0.03, -0.08)}
    return {name: PlacementState(np.array([*positions[name], TABLE_Z + size[2]/2]),
                                np.array([1., 0, 0, 0]), box_vertices(size), np.zeros(3), np.zeros(3), True, True)
            for name, size in sizes.items()}


def assess(states, **kwargs):
    return assess_arrangement(states, TABLE_Z, TABLE_BOUNDS, grippers_open=kwargs.pop("grippers_open", True), **kwargs)


class GeometryTests(unittest.TestCase):
    def test_complete_arrangement_at_actual_asset_sizes(self):
        result = assess(valid_states())
        self.assertTrue(result["complete"], result["reasons"])
        self.assertAlmostEqual(result["metrics"]["fork"]["edge_gap_m"], 0.03)

    def test_translating_whole_arrangement_on_table_is_allowed(self):
        states = {name: replace(state, position=state.position + [0.16, 0.10, 0]) for name, state in valid_states().items()}
        self.assertTrue(assess(states)["complete"])

    def test_non_centered_asset_origin_uses_actual_vertices(self):
        states = valid_states()
        shift = np.array([0.012, -0.018, 0.007])
        states["fork"] = replace(states["fork"], local_vertices=states["fork"].local_vertices + shift,
                                 position=states["fork"].position - shift)
        self.assertTrue(assess(states)["complete"])

    def test_left_right_and_back_are_not_interchangeable(self):
        for name, delta in (("fork", [0.4, 0, 0]), ("spoon", [-0.4, 0, 0]), ("cup", [0, -0.4, 0])):
            with self.subTest(name=name):
                states = valid_states()
                states[name] = replace(states[name], position=states[name].position + delta)
                self.assertFalse(assess(states)["complete"])

    def test_far_away_and_wrong_center_alignment_fail(self):
        for delta in ([-0.08, 0, 0], [0, 0.08, 0], [0.025, 0, 0]):
            with self.subTest(delta=delta):
                states = valid_states()
                states["fork"] = replace(states["fork"], position=states["fork"].position + delta)
                self.assertFalse(assess(states)["complete"])

    def test_handles_point_toward_robot_not_away(self):
        states = valid_states()
        for name in ("fork", "spoon"):
            states[name] = replace(states[name], quaternion=yaw_quaternion(180))
        self.assertFalse(assess(states)["complete"])

    def test_parallel_constraint_is_separate_from_heading(self):
        states = valid_states()
        # Keep valid edge gaps after rotating the long cutlery footprints.
        states["fork"] = replace(states["fork"], quaternion=yaw_quaternion(10),
                                 position=states["fork"].position + [-0.012, 0, 0])
        states["spoon"] = replace(states["spoon"], quaternion=yaw_quaternion(-10),
                                  position=states["spoon"].position + [0.012, 0, 0])
        result = assess(states)
        self.assertTrue(result["items"]["fork"])
        self.assertTrue(result["items"]["spoon"])
        self.assertFalse(result["complete"])
        self.assertIn("fork/spoon: not parallel", result["reasons"])

    def test_upside_down_plate_or_cup_or_cutlery_fails(self):
        for name in LABELS:
            with self.subTest(name=name):
                states = valid_states()
                states[name] = replace(states[name], quaternion=np.array([0., 1, 0, 0]))
                self.assertFalse(assess(states)["complete"])

    def test_xy_success_does_not_accept_hovering_submerged_or_stacked_items(self):
        for dz in (0.025, -0.020, 0.10):
            with self.subTest(dz=dz):
                states = valid_states()
                # Even a stale support flag must not turn an elevated pose into success.
                states["cup"] = replace(states["cup"], position=states["cup"].position + [0, 0, dz])
                self.assertFalse(assess(states)["complete"])

    def test_support_release_gripper_and_motion_are_required(self):
        for replacement in ({"supported": False}, {"released": False},
                            {"linear_velocity": np.array([0.03, 0, 0])},
                            {"angular_velocity": np.array([0, 0, 0.3])}):
            with self.subTest(replacement=replacement):
                states = valid_states()
                states["spoon"] = replace(states["spoon"], **replacement)
                self.assertFalse(assess(states)["complete"])
        self.assertFalse(assess(valid_states(), grippers_open=False)["complete"])

    def test_table_edge_checks_whole_footprint(self):
        states = {name: replace(state, position=state.position + [0.59, 0, 0]) for name, state in valid_states().items()}
        self.assertFalse(assess(states)["complete"])

    def test_invalid_missing_and_nan_states_fail_closed(self):
        states = valid_states()
        del states["cup"]
        self.assertFalse(assess(states)["complete"])
        for replacement in ({"quaternion": np.zeros(4)}, {"position": np.array([np.nan, 0, 0])},
                            {"local_vertices": np.empty((0, 3))}, {"linear_velocity": None}):
            with self.subTest(replacement=replacement):
                states = valid_states()
                states["plate"] = replace(states["plate"], **replacement)
                self.assertFalse(assess(states)["complete"])


class StabilityTests(unittest.TestCase):
    def test_requires_three_distinct_samples_and_physics_duration(self):
        hold, states = StableHold(), valid_states()
        self.assertFalse(hold.observe(1.0, states, True))
        for _ in range(20):
            self.assertFalse(hold.observe(1.0, states, True))
        self.assertEqual(hold.samples, 1)
        self.assertFalse(hold.observe(1.1, states, True))
        self.assertFalse(hold.observe(1.2, states, True))
        self.assertTrue(hold.observe(1.3, states, True))

    def test_release_loss_and_clock_reset_clear_stability(self):
        for failed_time, qualified in ((0.0, True), (1.31, False), (None, True)):
            hold, states = StableHold(), valid_states()
            for timestamp in (1., 1.15, 1.3):
                hold.observe(timestamp, states, True)
            self.assertTrue(hold.ready)
            self.assertFalse(hold.observe(failed_time, states, qualified))

    def test_cumulative_drift_restarts_window(self):
        hold, states = StableHold(), valid_states()
        hold.observe(0., states, True)
        for index in (1, 2):
            moved = dict(states)
            moved["plate"] = replace(states["plate"], position=states["plate"].position + [index * 0.0011, 0, 0])
            self.assertFalse(hold.observe(index * 0.2, moved, True))
        self.assertEqual(hold.samples, 1)

    def test_quaternion_sign_does_not_create_fake_rotation(self):
        hold, states = StableHold(), valid_states()
        hold.observe(0., states, True)
        hold.observe(0.15, states, True)
        flipped = {name: replace(state, quaternion=-state.quaternion) for name, state in states.items()}
        self.assertTrue(hold.observe(0.3, flipped, True))


def load_task_without_isaac():
    stubs = {}
    for name, members in {
        "env.environment.task_env": {"TaskEnv": type("TaskEnv", (), {})},
        "env.reward_manager.reward_manager": {"RewardManager": object},
        "env.scene_manager.contact_monitor": {"to_numpy": lambda value: np.asarray(value, dtype=float)},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(members)
        stubs[name] = module
    name = "task.RoboDojo.tasks._offline_arrange_tableware_test"
    spec = importlib.util.spec_from_file_location(name, ROOT / "task/RoboDojo/tasks/arrange_tableware_relations.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class RuntimeAdapterTests(unittest.TestCase):
    def test_station_layout_overrides_preserve_source_physics(self):
        module = load_task_without_isaac()
        self.assertEqual(set(module.PHYSICS_OVERRIDES), set(LABELS))
        for values in module.PHYSICS_OVERRIDES.values():
            self.assertEqual(values, {"collision": True, "contact_report": True})

    def make_task(self):
        module = load_task_without_isaac()
        task = object.__new__(module.arrange_tableware_relations)
        task.num_envs = 1
        task._reset_placement_state()
        states = valid_states()
        objects = {name: SimpleNamespace(local_collision_vertices=state.local_vertices,
                   get_linear_velocity=lambda: np.zeros(3), get_angular_velocity=lambda: np.zeros(3))
                   for name, state in states.items()}
        layout = SimpleNamespace(table_info=[{"height": TABLE_Z, "size": [-0.7, -0.55, 0.7, 0.55], "pos": [0, -0.05, 0.74]}],
                                 get_instance_name=lambda env_idx, label: label,
                                 get_scene_object=lambda env_idx, inst_name: objects[inst_name],
                                 get_instance_pose=lambda env_idx, inst_name: (states[inst_name].position, states[inst_name].quaternion))
        task.scene_manager = SimpleNamespace(layout_manager=layout)
        task.placement_monitor = SimpleNamespace(get_support_points=lambda env_idx, label, support: [[0, 0, TABLE_Z]],
                                                 is_held=lambda env_idx, label: False)
        task.reward_manager = SimpleNamespace(func_parser=SimpleNamespace(is_all_gripper_open=lambda args: 1.))
        task.robot_manager = SimpleNamespace(robot_list=[SimpleNamespace(type="target", gripper_scale=[0., 1.])],
                                              get_end_effector_real_val=lambda robot, env_idx_list: {0: 1.})
        # Resident stations own no sim clock; the world does.
        task.world = SimpleNamespace(sim=SimpleNamespace(_sim_step_counter=0, physics_dt=0.01))
        return task

    def test_resident_world_clock_and_duplicate_score_queries(self):
        task = self.make_task()
        for counter, expected in ((0, False), (15, False), (30, True)):
            task.world.sim._sim_step_counter = counter
            self.assertEqual(bool(task._complete(0)), expected)
            task._fork_placed(0)
            task._spoon_placed(0)
            task._cup_placed(0)
        self.assertEqual(task._holds[0].samples, 3)

    def test_no_contact_and_missing_clock_cannot_pass(self):
        task = self.make_task()
        task.placement_monitor.get_support_points = lambda *args: []
        for counter in (0, 15, 30, 100):
            task.world.sim._sim_step_counter = counter
            self.assertEqual(task._complete(0), 0.)
        task = self.make_task()
        del task.world.sim._sim_step_counter
        self.assertEqual(task._complete(0), 0.)
        self.assertIn("physics_clock_unavailable", task.tableware_diagnostics[0]["reasons"])

    def test_missing_or_nonfinite_gripper_data_fails_closed(self):
        for opening in (np.nan, [], 0.2):
            task = self.make_task()
            task.robot_manager.get_end_effector_real_val = lambda robot, env_idx_list: {0: opening}
            self.assertFalse(task._assess(0)["complete"])
        task = self.make_task()
        task.robot_manager.robot_list = []
        self.assertFalse(task._assess(0)["complete"])


if __name__ == "__main__":
    unittest.main()
