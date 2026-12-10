"""CPU-only tests for shared scene admission and physical station boundaries."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from custom_benchmark.simulation.shared_native import (
    SceneBusy,
    SharedWorld,
    _Handle,
    _key,
    _make_task,
    _Observation,
    _Robot,
    profile,
)
from custom_benchmark.simulation.shared_physics import Physics


class SharedNativeTests(TestCase):
    def case(self, index, *, category=1, x=0.0, task="retrieve_from_storage_rack"):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        p = Path(directory.name) / "0" / f"{task}_{index}.json"
        p.parent.mkdir()
        p.write_text(
            json.dumps(
                {
                    "Rigid": {
                        "block": [
                            {"category_idx": category, "default_pos": [x, 0, 0], "label": "item"}
                        ]
                    }
                }
            )
        )
        return NS(layout_path=p, task_id=task, seed=0, assets_root="assets", device="cpu")

    def test_reuse_checks_assets_solver_and_capacity(self):
        a = self.case(0)
        moved = self.case(1, x=0.2)
        changed = self.case(1, category=2)
        shelf = self.case(0, task="assemble_two_level_shelf")
        self.assertNotEqual(profile(a), profile(shelf))
        world = SharedWorld(None)
        world.keys = [_key(a)]
        self.assertTrue(world.can_open(moved))
        self.assertFalse(world.can_open(changed))
        self.assertFalse(world.fits([a, moved]))
        world.active.add(0)
        self.assertFalse(world.can_open(moved))
        with self.assertRaises(SceneBusy):
            world.open(changed)
        with self.assertRaises(SceneBusy):
            world.close()

    def test_only_requested_scene_advances_and_collects_contacts(self):
        events = []
        ctx = NS(
            physics_dt=0.01,
            cfg=NS(decimation=2),
            scene=NS(write_data_to_sim=lambda: None, update=lambda dt: None),
        )
        p = Physics(NS(num_envs=2, sim=NS(unwrapped=ctx)))
        p.ids = [40, 50]
        p.simulation = NS(
            simulate_scene=lambda s, dt, t: events.append((s, t)),
            fetch_results_scene=lambda s: events.append(s),
        )
        p.physics = NS(update_transformations=lambda *args: None)
        p.step(1, lambda: events.append(tuple(p.ticks)))
        self.assertEqual(events, [(50, 0.0), 50, (0, 1), (50, 0.01), 50, (0, 2)])
        p.step(0)
        self.assertEqual(p.ticks, [2, 2])

    def test_capture_detaches_buffers_and_removes_stage_offset(self):
        pose = np.eye(4)
        pose[:3, 3] = [10.0, -5.0, 2.0]
        data = {"vision": {"cam_head": {"rgb": np.ones((2, 2)), "extrinsic_matrix": pose}}}
        world = NS(
            obs=NS(get_obs=lambda env_idx_list: {env_idx_list[0]: data}),
            env=NS(scene_manager=NS(env_origins=[[0.0, 0.0, 0.0], [10.0, -5.0, 0.0]])),
        )
        image = _Observation(world, 1).get_obs([0])[0]["vision"]["cam_head"]
        data["vision"]["cam_head"]["rgb"][:] = 0
        np.testing.assert_equal(image["rgb"], np.ones((2, 2)))
        np.testing.assert_equal(image["extrinsic_matrix"][:3, 3], [0.0, 0.0, 2.0])
        np.testing.assert_equal(pose[:3, 3], [10.0, -5.0, 2.0])

    def test_commands_are_addressed_to_the_physical_slot(self):
        queued = []
        manager = NS(
            robot_list=[],
            process_name=str,
            get_joint=lambda r, env_idx_list: {env_idx_list[0]: [0.25]},
            control_manager=NS(
                push=lambda slots, commands: queued.append((slots, commands)),
                pop_selected=lambda slots: slots,
            ),
        )
        arm = _Robot(manager, 3)
        self.assertEqual(arm.get_joint(None, [0]), {0: [0.25]})
        arm.control_manager.push([0], ["move"])
        self.assertEqual(queued, [([3], ["move"])])
        self.assertEqual(arm.control_manager.pop([0]), [3])

    def test_released_handle_cannot_advance_reused_slot(self):
        world = NS(tasks=[NS(dt=0.01)], obs=NS(collect_freq=25), active={0})
        h = _Handle(world, 0, self.case(0))
        h.close()
        world.active.add(0)
        h.close()
        self.assertEqual(world.active, {0})
        with self.assertRaises(RuntimeError):
            h.apply_action({})
        with self.assertRaises(RuntimeError):
            h.finish_preview(3)

    def test_task_reset_and_clock_are_local_even_when_native_mixin_calls_super(self):
        class Base:
            def __init__(self, *args):
                raise AssertionError("must not create another simulator")

            def reset(self, *args, **kwargs):
                raise AssertionError("must not reset the shared simulator")

        class Native(Base):
            def __init__(self, cfg, app):
                super().__init__(cfg, app)
                self.scene_manager.set_physics_overrides({"piece": {"collision": True}})

            def reset(self, seed=None, options=None):
                super().reset(seed=seed, options=options)
                self.phase = "preview"

        modules = {
            "env.environment.task_env": NS(TaskEnv=Base),
            "task.CustomBenchmark.task_registry": NS(load_task_class=lambda task: (task, Native)),
        }
        scene = NS(layout_manager=None, env_roots=["a", "b"], station_physics_overrides={})
        env = NS(
            dt=0.004,
            sim=NS(unwrapped=NS(physics_dt=0.004)),
            scene_manager=scene,
            robot_manager=NS(robot_list=[], process_name=str),
            render=None,
            step=None,
        )
        ticks = [200, 400]

        def step(slot, callback, render):
            ticks[slot] += 1
            callback()

        world = NS(app=None, env=env, physics=NS(ticks=ticks, step=step))
        calls = []
        with patch.dict(sys.modules, modules):
            task = _make_task(world, 1, NS(eval_cfg=NS(task_name="test")))
        task.clock.post_physics_step_callback = lambda: calls.append(task._physics_time())
        task.reset()
        task.sim_step(render=False)
        self.assertEqual(task.phase, "preview")
        self.assertEqual(ticks, [200, 401])
        self.assertEqual(calls, [0.004])
        self.assertEqual(set(scene.station_physics_overrides), {1})
