from copy import deepcopy
from typing import List

import numpy as np

from env.description_manager.desc_manager import DescManager


class ObsManager:
    ANNOTATORS_TO_COLLECT = {
        "rgb": "color",
        "depth": "depth",
        "distance_to_image_plane": "distance_to_image_plane",
    }

    def __init__(
        self,
        obs_config,
        num_envs,
        dt,
        task_name,
        description_cfg,
        seeds_per_env: List[int] = None,
    ):
        self.obs_config = obs_config
        self.num_envs = num_envs
        self.dt = dt
        self.task_name = task_name
        self.description_cfg = description_cfg
        self.desc_manager = DescManager(
            num_envs=self.num_envs,
            description_cfg=self.description_cfg,
            desc_type="seen",
            seeds_per_env=seeds_per_env,
        )
        self.robot_cfg = obs_config.get("robot", {})
        self.collect_freq = self.obs_config.get("collect_freq", 0)
        # Frames the SDG dispatcher must deliver after the physics step before
        # images are read. One is exact with the zero-delay Kit settings that
        # the entrypoints enable; render_sync adds one more if they are absent.
        self.capture_render_passes = int(self.obs_config.get("capture_render_passes", 1))
        self.capture_render_max_passes = int(self.obs_config.get("capture_render_max_passes", 16))
        # Cold RTX/SDG initialization can take many more renders under concurrent
        # worker startup. Keep this separate from the normal per-observation fence.
        self.camera_startup_timeout_s = float(self.obs_config.get("camera_startup_timeout_s", 600.0))
        if self.collect_freq > 0:
            self.collect_interval = 1.0 / (self.dt * self.collect_freq)
        else:
            self.collect_interval = 0.0
        if not self.collect_interval.is_integer():
            raise ValueError("Collect Interval must be integer!")
        vision_cfg = self.obs_config.get("vision", {})
        self.collect_approximate_depth = vision_cfg.get("approximate_depth", True)
        self.collect_depth = vision_cfg.get("depth", False)
        self.collect_intrinsic_matrix = vision_cfg.get("intrinsic_matrix", False)
        self.collect_extrinsic_matrix = vision_cfg.get("extrinsic_matrix", False)
        self.collect_shape = vision_cfg.get("shape", True)

    def initialize(self, env):
        self.env = env
        if hasattr(env, "robot_manager"):
            self.robot_manager = env.robot_manager
        else:
            self.robot_manager = None
        if hasattr(env, "capture_manager"):
            self.capture_manager = env.capture_manager
        else:
            self.capture_manager = None
        if hasattr(env, "camera_manager"):
            self.camera_manager = env.camera_manager
        else:
            self.camera_manager = None

        self.initialize_instruction()

    def initialize_instruction(self):
        self.desc_manager.initialize(self.env)
        self.instruction, self.detailed_instruction = self.desc_manager.get_one_description_pair()

    def reset(self):
        self.desc_manager.reset()
        self.instruction, self.detailed_instruction = self.desc_manager.get_one_description_pair()

    def reset_station(self, slot):
        self.desc_manager.reset([slot])
        short, detailed = self.desc_manager.get_one_description_pair([slot])
        self.instruction[slot], self.detailed_instruction[slot] = short[0], detailed[0]

    def render_for_capture(self):
        """Render until the camera buffers hold the current physics state.

        Call this instead of a bare ``env.render()`` right before ``get_obs``.
        """
        from env.camera_manager.capture.render_sync import wait_for_latest_cameras

        wait_for_latest_cameras(
            self.env,
            capture_manager=self.capture_manager,
            min_passes=self.capture_render_passes,
            max_passes=self.capture_render_max_passes,
        )

    def warmup_cameras(self, env_ids):
        """Let RTX settle at the initial pose before either the policy or the recorder sees it."""
        from env.camera_manager.capture.render_sync import CameraFrameUnavailable, wait_for_latest_cameras

        capture = self.capture_manager
        if capture is None or not capture.num_cams:
            return 0

        buffer_error = None

        def read_exposure():
            nonlocal buffer_error
            buffer_error = None
            try:
                data = capture.step(env_ids=env_ids)
            except CameraFrameUnavailable as exc:
                buffer_error = str(exc)
                return None
            if len(data) != capture.num_cams or len(capture.annotator_type) != capture.num_cams:
                buffer_error = "configured camera buffers missing"
                return None
            exposure = []
            dim_or_gray = False
            for camera, annotators in enumerate(capture.annotator_type):
                if "rgb" not in annotators:
                    buffer_error = f"camera {camera}: RGB annotator missing"
                    return None
                width, height = capture.tiled_cameras[camera].camera_resolution
                for annotator in annotators:
                    frames = data[camera].get(annotator, [])
                    if len(frames) != len(env_ids):
                        buffer_error = f"camera {camera}/{annotator}: station buffers missing"
                        return None
                    for frame in frames:
                        pixels = frame["data"]
                        if pixels.shape[:2] != (height, width):
                            buffer_error = f"camera {camera}/{annotator}: unexpected shape {pixels.shape}"
                            return None
                        if annotator == "rgb":
                            if pixels.ndim != 3 or pixels.shape[2] < 3:
                                buffer_error = f"camera {camera}/rgb: unexpected shape {pixels.shape}"
                                return None
                            rgb = pixels[::max(1, height // 24), ::max(1, width // 32), :3]
                            if not rgb.any():
                                buffer_error = f"camera {camera}/rgb: empty image"
                                return None
                            luma = rgb @ (0.299, 0.587, 0.114)
                            # Compare exposure without requiring every noisy RTX pixel to match.
                            exposure.append((*rgb.mean(axis=(0, 1)), *np.percentile(luma, (50, 75))))
                            if luma.mean() < 35 or np.ptp(rgb, axis=2).mean() <= 3:
                                dim_or_gray = True
            return np.asarray(exposure), dim_or_gray

        valid_deliveries = 0
        stable_deliveries = 0
        reference = None
        dim_view_frames = 8

        def frames_ready():
            nonlocal valid_deliveries, stable_deliveries, reference
            reading = read_exposure()
            if reading is None:
                reference, stable_deliveries = None, 0
                return False
            valid_deliveries += 1
            exposure, dim_or_gray = reading
            if not exposure.size:
                return True
            # Compare each camera and station with the start of the stable window.
            # An underexposed material pass can already contain plenty of color.
            if reference is None or np.max(np.abs(exposure - reference)) > 6:
                reference, stable_deliveries = exposure, 0
            stable_deliveries += 1
            return stable_deliveries >= (dim_view_frames if dim_or_gray else 3)

        def buffer_diagnostics():
            # Inspect availability even if the dispatcher clock is absent/stalled.
            # These reads are diagnostic only: they never advance the stable window.
            reading = read_exposure()
            return {
                "ready": reading is not None, "camera_count": capture.num_cams,
                "error": buffer_error, "valid_deliveries": valid_deliveries,
                "stable_deliveries": stable_deliveries,
                "dim_or_gray": None if reading is None else reading[1],
            }

        passes = wait_for_latest_cameras(
            self.env, min_passes=self.capture_render_passes,
            max_passes=self.capture_render_max_passes + dim_view_frames, frame_ready=frames_ready,
            startup_timeout_s=self.camera_startup_timeout_s, diagnostics=buffer_diagnostics,
        )
        print(f"[camera_warmup] render_passes={passes} valid_deliveries={valid_deliveries} "
              f"stable_deliveries={stable_deliveries}", flush=True)
        return passes

    def get_obs(self, env_idx_list=None):  # batch
        if env_idx_list is None:
            env_idx_list = range(self.num_envs)
        obs = dict()
        for env_idx in env_idx_list:
            obs[env_idx] = dict()
            obs[env_idx]["vision"] = dict()
            obs[env_idx]["state"] = dict()
            obs[env_idx]["action"] = dict()
            obs[env_idx]["data_format_version"] = "v1.0"
            obs[env_idx]["additional_info"] = {
                "frequency": self.collect_freq,
            }
            obs[env_idx]["instruction"] = self.instruction[env_idx]
            obs[env_idx]["extra_info"] = {}
            if self.detailed_instruction[env_idx] is not None:
                obs[env_idx]["extra_info"]["detailed_instruction"] = self.detailed_instruction[env_idx]
        if self.camera_manager is not None and self.capture_manager is not None:
            try:
                data = self.capture_manager.step(env_ids=env_idx_list)
                for ith in range(self.camera_manager.num_cams):
                    cam_data = data[ith]
                    for annotator_name, env_list in cam_data.items():
                        collect_name = self.ANNOTATORS_TO_COLLECT[annotator_name]
                        for idx, env_idx in enumerate(env_idx_list):
                            camera_name = self.camera_manager.camera_names[env_idx][ith]
                            if camera_name not in obs[env_idx]["vision"]:
                                obs[env_idx]["vision"][camera_name] = dict()
                            obs[env_idx]["vision"][camera_name][collect_name] = env_list[idx]["data"]

                            if annotator_name == "rgb":
                                obs[env_idx]["vision"][camera_name][collect_name] = obs[env_idx]["vision"][camera_name][
                                    collect_name
                                ][:, :, :3]
                                if self.collect_shape:
                                    obs[env_idx]["vision"][camera_name]["shape"] = obs[env_idx]["vision"][camera_name][
                                        collect_name
                                    ].shape

            except Exception as e:
                import traceback

                stack_trace = traceback.format_exc()
                print(stack_trace)
                print("[get_obs] Camera observation capture failed.")
                raise e

            for env_idx in env_idx_list:
                for cam_data in obs[env_idx]["vision"].values():
                    if "distance_to_image_plane" in cam_data:
                        raw = cam_data.pop("distance_to_image_plane")
                        if hasattr(raw, "ndim") and raw.ndim >= 1 and raw.shape[-1] == 1:
                            raw = raw.squeeze(-1)
                        if self.collect_approximate_depth:
                            cam_data["approximate_depth"] = np.clip(raw * 1000, 0, 65535).astype(np.uint16)
                        if self.collect_depth:
                            cam_data["depth"] = raw.astype(np.float32)

            if self.collect_intrinsic_matrix or self.collect_extrinsic_matrix:
                for ith in range(self.camera_manager.num_cams):
                    for idx, env_idx in enumerate(env_idx_list):
                        camera_name = self.camera_manager.camera_names[env_idx][ith]
                        if self.collect_intrinsic_matrix:
                            obs[env_idx]["vision"][camera_name]["intrinsic_matrix"] = (
                                self.camera_manager.get_camera_intrinsics(ith, env_idx)
                            )
                        if self.collect_extrinsic_matrix:
                            obs[env_idx]["vision"][camera_name]["extrinsic_matrix"] = (
                                self.camera_manager.get_camera_extrinsics(ith, env_idx)
                            )

        if self.robot_manager is not None:
            try:
                for robot in self.robot_manager.robot_list:
                    if robot.type != "target":
                        continue
                    if self.robot_cfg["joint_states"]:
                        if robot.robot_type == "arm":
                            joints = self.robot_manager.get_joint(robot=robot, env_idx_list=env_idx_list)
                        for env_idx in env_idx_list:
                            if robot.robot_type == "arm":
                                obs[env_idx]["state"][f"{robot.arm_name}_joint_state"] = joints[env_idx]
                                obs[env_idx]["action"][f"{robot.arm_name}_joint_state"] = joints[env_idx]

                    if self.robot_cfg["world_ee_state"]:
                        endpose = self.robot_manager.get_real_endpose(robot=robot, env_idx_list=env_idx_list)
                        for env_idx in env_idx_list:
                            if self.robot_manager.target_arm_nums == 1:
                                obs[env_idx]["state"]["ee_pose"] = endpose[env_idx]
                            else:
                                name = robot.arm_name.split("_")[0]
                                obs[env_idx]["state"][f"{name}_ee_pose"] = endpose[env_idx]

                if hasattr(self.robot_manager, "control_manager"):
                    for env_idx in env_idx_list:
                        for (
                            key,
                            data,
                        ) in self.robot_manager.control_manager.prev_control[env_idx].items():
                            position = data["position"]
                            if key.endswith("ee_joint_state"):
                                end_effector_name = self.robot_manager.restore_name(deepcopy(key))
                                robot = self.robot_manager.get_robot_by_gripper_name(end_effector_name)
                                if robot.ee_type == "gripper":
                                    val = position[0]
                                    if robot.gripper_move["sign"] == 1:
                                        val = (val - robot.gripper_scale[0]) / (
                                            robot.gripper_scale[1] - robot.gripper_scale[0]
                                        )
                                    else:
                                        val = (robot.gripper_scale[1] - val) / (
                                            robot.gripper_scale[1] - robot.gripper_scale[0]
                                        )
                                    obs[env_idx]["action"][key] = [val]
                                    if self.robot_cfg["joint_states"]:
                                        obs[env_idx]["state"][key] = [val]
                                else:
                                    obs[env_idx]["action"][key] = position
                                    if self.robot_cfg["joint_states"]:
                                        obs[env_idx]["state"][key] = position

            except Exception as e:
                import traceback

                stack_trace = traceback.format_exc()
                print(stack_trace)
                print("[get_obs] Robot observation capture failed.")
                raise e
        return obs
