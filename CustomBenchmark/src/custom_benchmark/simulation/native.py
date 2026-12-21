"""One episode's simulator boundary, loaded only after AppLauncher starts."""
from __future__ import annotations
import json
import math
import os
import re
from pathlib import Path
import numpy as np
from ..tasks.common import SceneSpec
from .config import build_config
from .control import control_sequence


class NativeEpisode:
    def __init__(self, config, app):
        from task.CustomBenchmark.task_registry import load_task_class
        from env.observation_manager.obs_manager import ObsManager
        _, task_cls = load_task_class(config.task_id)
        saved_path = Path(config.layout_path)
        match = re.fullmatch(re.escape(config.task_id) + r"_(\d+)\.json", saved_path.name)
        if match is None or saved_path.parent.name != str(config.seed):
            raise ValueError("Saved layout must match the task, seed directory and explicit layout index")
        self.layout_id = int(match.group(1))
        cfg = build_config(config.task_id, config.seed, config.device, self.layout_id)
        cfg.eval_cfg.observation["camera_startup_timeout_s"] = float(
            os.environ.get("CUSTOM_BENCHMARK_CAMERA_STARTUP_TIMEOUT_S", "600"))
        cfg.eval_cfg.custom_layout_id = self.layout_id
        self.env = task_cls(cfg, app)
        self.actions_executed = 0
        self._closed = False
        try:
            self.env.success, self.env.end_flag = [True], [False]
            layout = json.loads(Path(config.layout_path).read_text(encoding="utf-8"))
            self.env.scene_manager.layout_manager.set_saved_layout(0, layout)
            self.env.reset(seed=[config.seed])
            self.env.scene_manager.apply_saved_poses(env_idx_list=[0])
            self.env.robot_manager.set_origin_endpose()
            self.env.robot_manager.set_robot_init_state()
            self.env.reward_manager.init_state()
            self.env.placement_monitor.bind_scene()
            self.env.run_reward()
            self.env.get_score()
            self.obs = ObsManager(cfg.eval_cfg.observation, 1, self.env.dt, config.task_id, {}, [config.seed])
            self.obs.initialize(self.env)
            # The initial scene is allowed to settle; policy network waits never advance physics.
            with self.env.reward_action_context([0]):
                for _ in range(math.ceil(config.settle_seconds / self.env.dt)):
                    self.env.sim_step(render=False)
                self.env.reward_manager.step(env_idx_list=[0])
            self.obs.warmup_cameras([0])
            self.task_id, self.seed = config.task_id, config.seed
            self.control_steps = int(round(1.0 / (self.obs.collect_freq * self.env.dt)))
            if self.control_steps < 1 or not math.isclose(self.control_steps * self.env.dt * self.obs.collect_freq, 1.0):
                raise ValueError("Observation frequency must divide the physics frequency")
        except BaseException:
            self.close()
            raise

    def shelf_record(self):
        from .assembly_record import shelf_record
        return shelf_record(self.env.scene_manager.layout_manager)

    def physics_time(self):
        stamp = self.env._physics_time()
        if stamp is None:
            raise RuntimeError("Physics clock is unavailable")
        return stamp

    def observation(self):
        before = self.physics_time()
        teleported=bool(getattr(self.env,'_teleport_render_pending',False))
        if teleported:
            # Teleports have no useful motion vectors: RTX temporal history can
            # otherwise preserve readable ghosts even after many renders. Reset
            # DLSS history explicitly before its first new frame. The installed
            # multi-camera renderer did not clear it with a context-level reset.
            # Do this
            # only for explicit scene teleports, not ordinary robot actions.
            import carb.settings
            from env.camera_manager.capture.render_sync import wait_for_latest_cameras
            settings=carb.settings.get_settings()
            reset_key='/rtx-transient/post/dlss/forceParamReset'
            settings.set(reset_key,True)
            self.env._last_teleport_history_reset=reset_key
            self.env._last_teleport_render_passes=wait_for_latest_cameras(
                self.env,min_passes=8,max_passes=24)
            self.env._last_teleport_history_reset_consumed=settings.get(reset_key) is False
        self.obs.render_for_capture()
        data = self.obs.get_obs(env_idx_list=[0])[0]
        if not math.isclose(before, self.physics_time(), abs_tol=1e-9):
            raise RuntimeError("Observation rendering unexpectedly advanced physics")
        required = {"cam_head", "cam_left_wrist", "cam_right_wrist"}
        if not required.issubset(data["vision"]):
            raise RuntimeError("All three camera views are required")
        if teleported:self.env._teleport_render_pending=False
        # Report measured articulation state. Previous commands are not contact/opening measurements.
        for robot in self.env.robot_manager.robot_list:
            if robot.type != "target":
                continue
            key = self.env.robot_manager.process_name(robot.gripper_name)
            measured = self.env.robot_manager.get_end_effector_real_val(robot, env_idx_list=[0])[0][0]
            lo, hi = robot.gripper_scale
            normalized = float((measured - lo) / (hi - lo))
            if robot.gripper_move["sign"] != 1:
                normalized = 1 - normalized
            data["state"][key] = [float(np.clip(normalized, 0, 1))]
        data["additional_info"]["custom_benchmark"] = {
            "benchmark_id": "custom10", "benchmark_version": "0.1.0", "task_id": self.task_id,
            "seed": self.seed, "layout_id": self.layout_id, "executed_action_steps": self.actions_executed,
            "physics_time_seconds": before, "pictures_behind": 0,
        }
        # Gym environments also expose ``spec`` (None or EnvSpec). Only our
        # procedural scene contract carries phase-specific instructions.
        if isinstance(getattr(self.env, 'spec', None), SceneSpec):
            # Expose only the currently visible phase's public instruction.
            data['instruction']=self.env.gen_instruction(0)[0]
            data.setdefault('extra_info',{})['detailed_instruction']=self.env.gen_detailed_instruction(0)
            data['additional_info']['custom_benchmark']['phase']=self.env.phase
        # Ground-truth object poses, contact verdicts and reward diagnostics stay server-side.
        return data

    def finish_preview(self, seconds):
        """Advance the stationary preview, then settle the newly revealed execution scene."""
        if self.env.phase != 'preview':
            raise RuntimeError('Memory preview has already ended')
        with self.env.reward_action_context([0]):
            for _ in range(math.ceil(seconds / self.env.dt)):
                self.env.sim_step(render=False)
            self.env.begin_execution()
            for _ in range(math.ceil(0.5 / self.env.dt)):
                self.env.sim_step(render=False)

    def apply_action(self, action):
        sequence = control_sequence(self.env.robot_manager, action, self.control_steps)
        manager = self.env.robot_manager.control_manager
        manager.push([0], [sequence])
        with self.env.reward_action_context([0]):
            for _ in sequence:
                self.env.step(meta_control_list=manager.pop([0]))
                self.env.sim_step(render=False)
            self.env.reward_manager.step(env_idx_list=[0])
            diagnostic = self.diagnostics()
        self.actions_executed += 1
        return diagnostic

    def diagnostics(self):
        assessment = dict(self.env._assess(0))
        if isinstance(getattr(self.env, 'spec', None), SceneSpec):
            assessment['success']=bool(assessment['stable_complete'])
            assessment['reward']=float(assessment['success'])
            return assessment
        reward = float(self.env.reward_manager.get_reward(final_check=False, env_idx_list=[0])[0])
        assessment["reward"] = reward
        assessment["score"] = float(self.env.reward_manager.get_score(reward_lst=[reward])[0])
        assessment["success"] = bool(assessment["stable_complete"] and reward == 1.0)
        return assessment

    def close(self):
        if not self._closed:
            self._closed = True
            self.env.close()
