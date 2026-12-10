"""Main-thread, CPU-only custom episodes sharing a single Isaac application.

A world has a fixed set of USD actors while occupied. Only matching rigid
layouts can reuse a slot. Each slot has its own physical clock, contact history,
evaluator and controller queue. Policy threads only receive detached observations.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .config import build_config, solver_profile
from .native import NativeEpisode
from .shared_physics import Physics


class SceneBusy(RuntimeError):
    """Wait until a matching slot is available or the world drains."""


def profile(config):
    # The shelf uses PGS. Never silently change its solver to batch it with TGS.
    # The renderer also has a single stage-wide dome texture.
    background = json.dumps(_layout(config).get("Background"), sort_keys=True)
    return (
        str(Path(config.assets_root).resolve()),
        config.device,
        solver_profile(config.task_id),
        background,
    )


def _layout_id(config):
    path = Path(config.layout_path)
    match = re.fullmatch(re.escape(config.task_id) + r"_(\d+)\.json", path.name)
    if not match or path.parent.name != str(config.seed):
        raise ValueError("Expected a saved layout for this task and seed")
    return int(match.group(1))


def _layout(config):
    _layout_id(config)
    path = Path(config.layout_path)
    return _read_layout(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=128)
def _read_layout(path, revision):
    # Pending admissions poll at 50 Hz. Never mutate this shared input.
    return json.loads(path.read_text(encoding="utf-8"))


def _key(config):
    # Only poses of labelled rigid bodies can change without replacing prims.
    # Keep every fixture, category/index, collision property and label in the key.
    path = Path(config.layout_path)
    return _actor_key(profile(config), config.task_id, config.seed, path, path.stat().st_mtime_ns)


@lru_cache(maxsize=128)
def _actor_key(world_profile, task_id, seed, path, revision):
    layout = deepcopy(_read_layout(path, revision))
    labels = set()
    for records in layout.get("Rigid", {}).values():
        for obj in records:
            label = obj.get("label")
            if label is None or label in labels:
                raise ValueError("Shared custom layouts require unique rigid labels")
            labels.add(label)
            obj.pop("default_pos", None)
            obj.pop("default_ori", None)
    return world_profile, task_id, seed, json.dumps(layout, sort_keys=True)


class _Layout:
    def __init__(self, manager, slot):
        self.manager, self.slot = manager, slot

    @property
    def table_info(self):
        return [self.manager.table_info[self.slot]]

    def get_layout_records(self, env_idx, object_type):
        return self.manager.get_layout_records(self.slot, object_type)

    def get_instance_name(self, env_idx, label):
        return self.manager.get_instance_name(self.slot, label)

    def get_scene_object(self, env_idx, inst_name):
        return self.manager.get_scene_object(self.slot, inst_name)

    def get_instance_pose(self, env_idx, **kwargs):
        return self.manager.get_instance_pose(self.slot, **kwargs)


class _Scene:
    def __init__(self, manager, slot):
        self.manager, self.slot = manager, slot
        self.layout_manager = _Layout(manager.layout_manager, slot)
        self.env_roots = [manager.env_roots[slot]]

    @property
    def env_origins(self):
        return self.manager.env_origins[self.slot : self.slot + 1]

    @property
    def _tables(self):
        return [self.manager._tables[self.slot]]

    def set_physics_overrides(self, overrides):
        self.manager.station_physics_overrides[self.slot] = overrides


class _Robot:
    """Expose one physical slot as index zero to the unmodified task and action code."""

    def __init__(self, manager, slot):
        self.manager, self.slot = manager, slot
        self.robot_list = manager.robot_list
        self.process_name = manager.process_name
        self.control_manager = self

    def get_real_endpose(self, robot, env_idx_list=None):
        return {0: self.manager.get_real_endpose(robot, [self.slot])[self.slot]}

    def get_joint(self, robot, env_idx_list=None):
        return {0: self.manager.get_joint(robot, [self.slot])[self.slot]}

    def get_end_effector_real_val(self, robot, env_idx_list=None):
        return {0: self.manager.get_end_effector_real_val(robot, [self.slot])[self.slot]}

    def push(self, indices, sequences):
        self.manager.control_manager.push([self.slot], sequences)

    def pop(self, indices):
        return self.manager.control_manager.pop_selected([self.slot])


class _Observation:
    def __init__(self, world, slot):
        self.world, self.slot = world, slot

    def render_for_capture(self):
        self.world.obs.render_for_capture()

    def get_obs(self, env_idx_list):
        data = deepcopy(self.world.obs.get_obs(env_idx_list=[self.slot])[self.slot])
        # Robot poses are already slot-local. Camera extrinsics are stage-world.
        origin = np.asarray(self.world.env.scene_manager.env_origins[self.slot], dtype=float)
        for camera in data["vision"].values():
            if "extrinsic_matrix" in camera:
                camera["extrinsic_matrix"][:3, 3] -= origin
        return {0: data}


def _make_task(world, slot, cfg):
    from env.environment.task_env import TaskEnv
    from task.CustomBenchmark.task_registry import load_task_class

    class LocalTask(TaskEnv):
        # The native task owns its reward/phase state. Redirect only TaskEnv's
        # simulator lifecycle and the clock read by the stability checks.
        def __init__(self, config, app, **kwargs):
            self.num_envs = 1
            self.dt = world.env.dt
            self.start_tick = world.physics.ticks[slot]
            self.success, self.end_flag = [True], [False]
            self.contact_monitor = self.placement_monitor = None
            self.scene_manager = _Scene(world.env.scene_manager, slot)
            self.robot_manager = _Robot(world.env.robot_manager, slot)
            self.render = world.env.render
            self.step = world.env.step
            self.clock = SimpleNamespace(post_physics_step_callback=None)

        def reset(self, seed=None, options=None):
            self.success, self.end_flag = [True], [False]

        def sim_step(self, render=True):
            world.physics.step(slot, self.clock.post_physics_step_callback, render)

        def close(self):
            if self.placement_monitor:
                self.placement_monitor.stop()

    _, native = load_task_class(cfg.eval_cfg.task_name)

    class Task(native, LocalTask):
        def _physics_time(self):
            elapsed = world.physics.ticks[slot] - self.start_tick
            return elapsed * world.env.sim.unwrapped.physics_dt

    return Task(cfg, world.app)


def _config(config):
    layout = _layout_id(config)
    cfg = build_config(config.task_id, config.seed, config.device, layout)
    cfg.eval_cfg.custom_layout_id = layout
    cfg.eval_cfg.observation["camera_startup_timeout_s"] = float(
        os.environ.get("CUSTOM_BENCHMARK_CAMERA_STARTUP_TIMEOUT_S", "600")
    )
    return cfg


class _Handle(NativeEpisode):
    def __init__(self, world, slot, config):
        self.world, self.slot = world, slot
        self.env = world.tasks[slot]
        self.obs = _Observation(world, slot)
        self.actions_executed = 0
        self._closed = False
        self.task_id, self.seed, self.layout_id = config.task_id, config.seed, _layout_id(config)
        period = 1.0 / (world.obs.collect_freq * self.env.dt)
        self.control_steps = int(round(period))
        if self.control_steps < 1 or not math.isclose(self.control_steps, period):
            raise ValueError("Observation frequency must divide the physics frequency")

    def physics_time(self):
        if self._closed:
            raise RuntimeError("Released station")
        return super().physics_time()

    def diagnostics(self):
        self.physics_time()
        result = deepcopy(super().diagnostics())
        monitor = self.env.placement_monitor
        result["station_contacts"] = {
            "physics_slot": self.slot,
            "contact_substeps": monitor.contact_substeps,
            "supports": {name: sorted(values) for name, values in monitor.contacts[0].items()},
        }
        return result

    def apply_action(self, action):
        self.physics_time()
        return super().apply_action(action)

    def finish_preview(self, seconds):
        self.physics_time()
        super().finish_preview(seconds)

    def close(self):
        if not self._closed:
            self._closed = True
            self.world.active.remove(self.slot)
            self.env = self.obs = None


class SharedWorld:
    def __init__(self, app):
        self.app = app
        self.env = self.obs = self.physics = None
        self.tasks = []
        self.keys = []
        self.used = set()
        self.active = set()
        self.broken = False

    def prepare(self, configs):
        from env.environment.task_env import TaskEnv
        from env.observation_manager.obs_manager import ObsManager

        if self.active:
            raise SceneBusy("Cannot rebuild an occupied world")
        configs = list(configs)
        if (
            not configs
            or {c.device for c in configs} != {"cpu"}
            or len(set(map(profile, configs))) != 1
        ):
            raise ValueError("A shared world requires one compatible CPU solver profile")
        keys = list(map(_key, configs))
        if self.env is not None and not self.broken and not (Counter(keys) - Counter(self.keys)):
            return
        self.close()
        cfgs = list(map(_config, configs))
        cfg = cfgs[0]
        seeds = [c.seed for c in configs]
        cfg.sim.scene.num_envs = len(configs)
        cfg.sim.seed = seeds
        self.env = env = TaskEnv(cfg, self.app)
        try:
            self.physics = Physics(env)
            for slot, (config, task_cfg) in enumerate(zip(configs, cfgs, strict=True)):
                env.scene_manager.layout_manager.set_saved_layout(slot, deepcopy(_layout(config)))
                task = _make_task(self, slot, task_cfg)
                self.tasks.append(task)
                # Enable contact processing before loading actors, as in the
                # independent backend. Each reset replaces only its own monitor.
                task.placement_monitor.start(task.clock, task.scene_manager, task.robot_manager)
            env.gen_instruction = lambda env_idx: self.tasks[env_idx].gen_instruction(0)
            env.gen_detailed_instruction = lambda env_idx: self.tasks[
                env_idx
            ].gen_detailed_instruction(0)
            with self.physics.constructing():
                env.reset(seed=seeds)
            self.obs = ObsManager(
                cfg.eval_cfg.observation, len(configs), env.dt, configs[0].task_id, {}, seeds
            )
            self.obs.initialize(env)
            self.keys = keys
        except BaseException:
            self.close()
            raise

    def _available(self, config):
        if self.broken or not self.keys:
            return None
        key = _key(config)
        return next(
            (i for i, saved in enumerate(self.keys) if i not in self.active and saved == key), None
        )

    def can_open(self, config):
        return self._available(config) is not None

    def fits(self, configs):
        """Count repeated layouts separately when sizing an idle world."""
        return not self.broken and not (Counter(map(_key, configs)) - Counter(self.keys))

    def open(self, config):
        slot = self._available(config)
        if slot is None:
            raise SceneBusy("No free station with matching actors")
        try:
            self._reset(slot, config)
            handle = _Handle(self, slot, config)
        except BaseException:
            # Never reuse partially reset state. Let peers drain first.
            self.broken = True
            raise
        self.active.add(slot)
        self.used.add(slot)
        return handle

    def _reset(self, slot, config):
        env = self.env
        robot = env.robot_manager
        scene = env.scene_manager
        self.tasks[slot].close()
        task = self.tasks[slot] = _make_task(self, slot, _config(config))
        # Always load the requested poses, even if a queued request was
        # cancelled after prepare and its slot has never been opened.
        layout = deepcopy(_layout(config))
        parked = 0
        for records in layout.get("Rigid", {}).values():
            for row in records:
                name = scene.layout_manager.get_instance_name(slot, row["label"])
                obj = scene.layout_manager.get_scene_object(slot, name)
                obj.default_pos = row.get("default_pos", [0, 0, 0])
                obj.default_ori = row.get("default_ori", [1, 0, 0, 0])
                if slot in self.used:
                    obj.set_local_pose(
                        translation=[1000.0 + 5 * parked, 1000.0, 1000.0],
                        orientation=obj.default_ori,
                    )
                    parked += 1
                    obj._apply_default_velocities()
        if slot in self.used:
            # Match cold-start settling with fixtures out of the robot's path.
            table = scene._tables[slot]
            if table is not None:
                table.set_local_pose(
                    translation=[900.0, 900.0, 900.0], orientation=table.orientation
                )
            for i, obj in enumerate(scene._geometry_objects[slot].values()):
                obj.set_local_pose(
                    translation=[800.0 + i * 5, 800.0, 800.0], orientation=obj.default_ori
                )
            robot.reset_station(slot)
            env.settle_robot(task.sim_step, env_ids=[slot])

        # Count episode time from the same point on cold and warm starts.
        # Keep the underlying PhysX clock monotonic across slot reuse.
        task.start_tick = self.physics.ticks[slot]
        # Restore rigid actors in place. Avoid re-authoring scale or topology
        # while peers own tensor views. Keep the native table/object settle order.
        table = scene._tables[slot]
        if table is not None:
            table.set_local_pose(translation=table.position, orientation=table.orientation)
            if not table.is_static:
                table._apply_default_velocities()
        for _ in range(20):
            task.sim_step(render=False)
        for obj in scene._rigid_and_dynamic_objects[slot].values():
            obj.set_local_pose(translation=obj.default_pos, orientation=obj.default_ori)
            obj._apply_default_velocities()
        for obj in scene._geometry_objects[slot].values():
            obj.set_local_pose(translation=obj.default_pos, orientation=obj.default_ori)
        for _ in range(20):
            task.sim_step(render=False)

        robot.set_origin_endpose([slot])
        robot.set_robot_init_state([slot])
        task.placement_monitor.start(task.clock, task.scene_manager, task.robot_manager)
        task.placement_monitor.subscribe_scene_reports(self.physics.simulation)
        task.reward_manager.initialize(task)
        task.reset(seed=[config.seed])
        task.reward_manager.init_state()
        task.placement_monitor.bind_scene()
        if not task.placement_monitor._bound:
            raise RuntimeError("Station contact monitor could not bind")
        task.run_reward()
        task.get_score()
        with task.reward_action_context([0]):
            for _ in range(math.ceil(config.settle_seconds / env.dt)):
                task.sim_step(render=False)
            task.reward_manager.step(env_idx_list=[0])
        # All custom layouts start with supported items. Catch a broken contact
        # stream before policy inference instead of scoring a blind station.
        if config.settle_seconds > 0 and not task.placement_monitor.contact_substeps:
            raise RuntimeError(f"No station contacts during initial settling (physics slot {slot})")
        self.obs.reset_station(slot)
        self.obs.warmup_cameras([slot])

    def close(self):
        if self.active:
            raise SceneBusy("Cannot close an occupied world")
        while self.tasks:
            self.tasks.pop().close()
        if self.env is not None:
            self.env.close()
        self.env = self.obs = self.physics = None
        self.keys.clear()
        self.used.clear()
        self.broken = False
        # Isaac managers, task callbacks and USD wrappers form reference cycles.
        # Release them before constructing the next stage.
        gc.collect()
