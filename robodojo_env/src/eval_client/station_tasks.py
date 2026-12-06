"""Run each native RoboDojo task in its own slot of a shared Isaac world."""
from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
import json
import sys

from env.environment.task_env import TaskEnv
from env.global_configs import ASSETS_PATH, BENCHMARK
from env.seeding import seed_everywhere
from task.RoboDojo.task_registry import load_task_class
from .scene_reuse import reset_layout


class StationLayout:
    """Translate the single-environment indices used by native task code."""

    def __init__(self, layout, slot):
        self.layout = layout
        self.slot = slot

    @property
    def instance_type_by_env(self):
        return [self.layout.instance_type_by_env[self.slot]]

    @property
    def table_info(self):
        return [self.layout.table_info[self.slot]]

    def get_layout_records(self, env_idx, object_type):
        return self.layout.get_layout_records(self.slot, object_type)

    def get_instance_name(self, env_idx, label):
        return self.layout.get_instance_name(self.slot, label)

    def get_scene_object(self, env_idx, inst_name):
        return self.layout.get_scene_object(self.slot, inst_name)

    def get_labels_by_prefix(self, env_idx, prefix):
        return self.layout.get_labels_by_prefix(self.slot, prefix)

    def get_instance_metadata(self, env_idx, *args, **kwargs):
        return self.layout.get_instance_metadata(self.slot, *args, **kwargs)

    def get_instance_pose(self, env_idx, *args, **kwargs):
        return self.layout.get_instance_pose(self.slot, *args, **kwargs)

    def get_instance_bbox_vertices(self, inst_name, env_idx):
        return self.layout.get_instance_bbox_vertices(inst_name, self.slot)

    def get_functional_points(self, tag, type, config=None, ret="list", obj_name=None, env_idx=None):
        return self.layout.get_functional_points(tag, type, config, ret, obj_name, self.slot)

    def get_support_points(self, tag, type, config=None, ret="list", obj_name=None, env_idx=None, **kwargs):
        return self.layout.get_support_points(tag, type, config, ret, obj_name, self.slot, **kwargs)


class StationScene:
    """Expose station zero in the native task as its physical slot in the world."""

    def __init__(self, manager, slot):
        self.manager = manager
        self.slot = slot
        self.layout_manager = StationLayout(manager.layout_manager, slot)
        self.layout_manager.scene_manager = self

    @property
    def env_origins(self):
        return self.manager.env_origins[self.slot:self.slot + 1]

    @property
    def env_roots(self):
        return [self.manager.env_roots[self.slot]]

    @property
    def _tables(self):
        return self.manager._tables[self.slot:self.slot + 1]

    def set_physics_overrides(self, overrides):
        self.manager.station_physics_overrides[self.slot] = dict(overrides or {})


class StationRobot:
    def __init__(self, robot_manager, slot):
        self.manager = robot_manager
        self.slot = slot
        self.robot_list = robot_manager.robot_list
        self.get_robot_by_arm_name = robot_manager.get_robot_by_arm_name

    def get_real_endpose(self, robot, env_idx_list=None, is_relative=True):
        pose = self.manager.get_real_endpose(robot, [self.slot], is_relative=is_relative)
        return {0: pose[self.slot]}

    def get_end_effector_real_val(self, robot, env_idx_list=None):
        return {0: self.manager.get_end_effector_real_val(robot, [self.slot])[self.slot]}

    def plan_ee(self, env_idx, **kwargs):
        return self.manager.plan_ee(self.slot, **kwargs)

    def plan_endeffector_joint(self, env_idx, **kwargs):
        return self.manager.plan_endeffector_joint(self.slot, **kwargs)


class StationTaskBase(TaskEnv):
    """The task owns its logical state; the vector world owns all Isaac resources."""

    def __init__(self, config, app, *, world, slot, item):
        self.world = world
        self.slot = slot
        self.num_envs = 1
        self.eval_seed = item["seed"]
        self.layout_id = item["layout_id"]
        self.task_name = item["task_name"]
        self.success = [True]
        self.contact_monitor = self.placement_monitor = None
        # The official monitors install a PhysX step callback. Each slot owns
        # its callback so resetting one slot cannot detach another slot's sensor.
        self.monitor_clock = SimpleNamespace(post_physics_step_callback=None)
        self.scene_manager = StationScene(world.scene_manager, slot)
        self.robot_manager = StationRobot(world.robot_manager, slot)

    def attach_monitors(self):
        if self.contact_monitor is not None:
            self.contact_monitor.start(self.monitor_clock, self.scene_manager, self.world.dt, resolve=False)
        if self.placement_monitor is not None:
            self.placement_monitor.start(self.monitor_clock, self.scene_manager, self.robot_manager)

    def reset_monitors(self):
        for monitor in (self.contact_monitor, self.placement_monitor):
            if monitor is not None:
                monitor.reset()

    def stop_monitors(self):
        for monitor in (self.placement_monitor, self.contact_monitor):
            if monitor is not None:
                monitor.stop()

    def get_env_seed(self, env_id):
        return self.layout_id

    def _set_env_seed(self, env_id):
        seed_everywhere(self.layout_id)

    def reset(self, seed=None, options=None):
        self.success[0] = True

    def mark_env_unstable(self, env_idx):
        self.world.mark_env_unstable(self.slot)


def make_station_task(world, slot, item):
    _, native = load_task_class(item["task_name"])
    # Native task mixins call super() for scene construction and reset. Substitute
    # only TaskEnv's physical implementation, retaining native task hooks and state.
    station_class = type(native.__name__ + "Station", (native, StationTaskBase), {})
    return station_class(None, world.app, world=world, slot=slot, item=item)


class StationRewards:
    def __init__(self, world):
        self.world = world

    def init_state(self):
        for task in self.world.station_tasks:
            if task is not None:
                task.reward_manager.init_state()

    def step(self, env_idx_list):
        for slot in env_idx_list:
            task = self.world.station_tasks[slot]
            task.success[0] = self.world.success[slot]
            task.reward_manager.step(env_idx_list=[0])
            self.world.success[slot] = task.success[0]

    def get_reward(self, final_check=True, env_idx_list=None):
        rewards = [0.0] * self.world.num_envs
        slots = range(self.world.num_envs) if env_idx_list is None else env_idx_list
        for slot in slots:
            task = self.world.station_tasks[slot]
            if task is not None:
                task.success[0] = self.world.success[slot]
                rewards[slot] = task.reward_manager.get_reward(final_check=final_check, env_idx_list=[0])[0]
                self.world.success[slot] = task.success[0]
        return rewards

    def get_score(self):
        return [task.reward_manager.get_score()[0] if task and hasattr(task, "get_score") else 0.0
                for task in self.world.station_tasks]


class StationWorld(TaskEnv):
    def __init__(self, config, app, *, station_items, **kwargs):
        super().__init__(config, app, **kwargs)
        self.station_items = list(station_items)
        self.station_tasks = [make_station_task(self, i, item) if item else None
                              for i, item in enumerate(station_items)]
        self.reward_manager = StationRewards(self)
        self.interact = True

    def prepare_task(self, slot):
        task = self.station_tasks[slot]
        if task is None:
            return
        task.reward_manager.initialize(task)
        task.reset()

    def start_station_monitors(self, slots):
        for slot in slots:
            task = self.station_tasks[slot]
            if task is not None:
                task.reset_monitors()

    def close(self):
        for task in self.station_tasks:
            if task is not None:
                task.stop_monitors()
        super().close()

    def register_task_checks(self, slot):
        task = self.station_tasks[slot]
        task.run_reward()
        if hasattr(task, "get_score"):
            task.get_score()
        self.query_support_arm_traj(slot)

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        for slot in range(self.num_envs):
            self.prepare_task(slot)
            if self.station_tasks[slot] is not None:
                self.station_tasks[slot].attach_monitors()

    def gen_instruction(self, env_idx):
        task = self.station_tasks[env_idx]
        return task.gen_instruction(0) if task else [""]

    def gen_detailed_instruction(self, env_idx):
        task = self.station_tasks[env_idx]
        if task and hasattr(task, "gen_detailed_instruction"):
            return task.gen_detailed_instruction(0)
        return self.gen_instruction(env_idx)[0] or "Idle workstation."

    def query_support_arm_traj(self, env_idx):
        task = self.station_tasks[env_idx]
        if task and hasattr(task, "query_support_arm_traj"):
            task.query_support_arm_traj(0)

    def check_support_arm_stable(self, env_idx):
        task = self.station_tasks[env_idx]
        if task and hasattr(task, "check_support_arm_stable"):
            task.check_support_arm_stable(0)

    @property
    def support_arm_action(self):
        return [task.support_arm_action[0] if task and hasattr(task, "support_arm_action") else []
                for task in self.station_tasks]

    def station_name(self, slot):
        return self.station_tasks[slot].task_name

    def station_step_limit(self, slot):
        return self.station_tasks[slot].step_lim

    def station_layout(self, slot=None, *, item=None):
        if slot is not None:
            item = self.station_items[slot]
        template = item or next(i for i in self.station_items if i is not None)
        path = (Path(ASSETS_PATH) / "Eval_Layout" / BENCHMARK / template["env_cfg"]
                / str(template["seed"]) / f"{template['task_name']}_{template['layout_id']}.json")
        with path.open(encoding="utf-8") as stream:
            layout = json.load(stream)
        if item is None:
            return {k: v for k, v in layout.items() if k in {"Light", "Ground", "Room", "Table", "Background"}}
        # Scene reuse compares the effective physics of each instance, including
        # task-specific properties such as per-label contact reporting.
        _, native = load_task_class(item["task_name"])
        overrides = getattr(sys.modules[native.__module__], "PHYSICS_OVERRIDES", {})
        if overrides:
            for kind in ("Rigid", "Geometry", "Articulation", "Garment", "Fluid"):
                for records in layout.get(kind, {}).values():
                    for record in records:
                        values = overrides.get(record.get("label"))
                        if values:
                            record["physics"] = {**(record.get("physics") or {}), **values}
        return layout

    def reuse_station(self, slot, item, layout):
        self.station_tasks[slot].stop_monitors()
        self.scene_manager.station_physics_overrides.pop(slot, None)
        self.station_items[slot] = item
        task = self.station_tasks[slot] = make_station_task(self, slot, item)
        self.end_flag[slot], self.success[slot], self.take_action_cnt[slot] = False, True, 0
        self.runtime_incomplete_episodes.pop(slot, None)
        self.runtime_started_envs.discard(slot)
        self.unstable_envs.discard(slot)
        self.current_env_seed_map[slot] = self.env_seeds[slot] = item["layout_id"]
        self.scene_manager.update_env_seeds(self.env_seeds)
        self.camera_manager.update_env_seeds(self.env_seeds)
        self.robot_manager.update_env_seeds(self.env_seeds)
        with self._preparation_phase("reuse_station"), self._reset_station_physics(slot):
            restore_poses = reset_layout(self.scene_manager, slot, layout)
            self.robot_manager.reset_station(slot)
            self.prepare_task(slot)
            task.attach_monitors()
            self.settle_robot(self.sim_step, [slot])
            restore_poses()
            stable, _ = self.scene_manager.layout_manager.check_layout_stability(
                self, ready_window=20 if self.preparation_mode == "fast" else 0, env_ids=[slot],
            )
            if not stable or not self.scene_manager.layout_manager.layout_valid[slot]:
                self.success[slot], self.end_flag[slot] = False, True
                self.unstable_envs.add(slot)
                return
            self.camera_manager.init_camera_pose(env_ids=[slot])
            self.obs_manager.reset_station(slot)
            self.warmup_observations([slot])
            self.start_station_monitors([slot])
            self.robot_manager.set_origin_endpose([slot])
            self.robot_manager.set_robot_init_state([slot])
            task.reward_manager.init_state()
            self.register_task_checks(slot)
        self._write_runtime_lifecycle("scene_ready", env_idx=slot)
