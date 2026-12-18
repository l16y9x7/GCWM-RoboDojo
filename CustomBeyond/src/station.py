"""Native Isaac/PhysX station using the verified dual X5 articulation and camera stack."""

import numpy as np
import omni.usd
from custom_benchmark.simulation.bootstrap import RUNTIME_ROOT
from custom_benchmark.simulation.control import control_sequence
from env.camera_manager.camera_manager import CameraManager
from env.camera_manager.capture.tiled_capture_manager import TiledCaptureManager
from env.environment.base_env import BaseEnv
from env.observation_manager.obs_manager import ObsManager
from env.robot_manager.robot_manager import RobotManager
from omegaconf import OmegaConf

from forge import populate

VIEWS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class TaskObservation(ObsManager):
    def initialize_instruction(self):
        self.instruction = [self.env.spec.instruction]
        self.detailed_instruction = list(self.instruction)


class Station(BaseEnv):
    def __init__(self, app, spec, vision=True):
        self.spec = spec
        self.vision = vision
        root = RUNTIME_ROOT / "env_cfg"
        cfg = OmegaConf.load(root / "arx_x5.yml")

        def section(k):
            return OmegaConf.load(root / k / (cfg.config[k] + ".yml"))

        sim = section("sim")
        sim.scene.num_envs = 1
        sim.device = "cpu"
        sim.use_fabric = False
        sim.seed = [spec.metadata["seed"]]
        self.num_envs = 1
        self.dt = float(sim.dt)
        self.env_spacing = sim.scene.env_spacing
        robot = section("robot")
        for arm in robot.robots:
            arm.need_planner = False
        self.robot_manager = RobotManager(1, self.env_spacing, robot, self.dt, sim.device)
        scene = self.robot_manager._get_SceneCfg(1, self.env_spacing)
        super().__init__(sim, app, interactiveSceneCfg=scene)
        self.camera_config = section("camera")
        self.camera_config.default_frequency = cfg.observation.collect_freq
        self.robot_manager._load_camera_cfg(self.camera_config)
        self.camera_manager = CameraManager(
            1, self.camera_config, self.device, seeds_per_env=self.env_seeds
        )
        self.capture_manager = TiledCaptureManager(
            1, self.camera_config, self.camera_manager, self.device
        )
        self.obs = TaskObservation(
            cfg.observation, 1, self.dt, self.spec.task_id, {}, self.env_seeds
        )
        self.count = int(round(1 / (self.dt * self.obs.collect_freq)))
        if self.count != 10 or abs(self.dt - 0.004) > 1e-9:
            raise RuntimeError("Unexpected ARX cadence")
        self.steps = 0
        self.done = False

    def _setup_scene(self, sim):
        self.robot_manager.initialize(sim)
        super()._setup_scene(sim)
        self.stage = omni.usd.get_context().get_stage()
        populate(self.stage, self.spec)

    def _post_setup_scene(self, sim):
        if not self.vision:
            return
        self.camera_manager.initialize(sim)
        self.capture_manager.initialize(sim)
        self.camera_manager.post_init()

    def gen_instruction(self, env_idx=0):
        return [self.spec.instruction]

    def gen_detailed_instruction(self, env_idx=0):
        return self.spec.instruction

    def start(self):
        from physx_judge import PhysXJudge

        print("CB | creating", self.spec.task_id, flush=True)
        super().reset(seed=[self.spec.metadata["seed"]])
        self.robot_manager.reset()
        self.judge = PhysXJudge(self)
        for _ in range(90):
            self.judge.before_step()
            self.sim_step(render=False)
        self.judge.bind()
        print("CB | physical state", self.judge.pos, "contacts", self.judge.touch, flush=True)
        self.robot_manager.set_origin_endpose()
        self.robot_manager.set_robot_init_state()
        self.judge.before_step()
        if self.vision:
            self.camera_manager.reset()
            self.capture_manager.reset()
            self.obs.initialize(self)
            self.obs.warmup_cameras([0])
        else:
            # CameraManager.reset() ends with one sim_step. Keep the same
            # physical reset boundary when no RTX cameras are allocated.
            self.sim_step(render=False)
        self.judge.sample()
        print("CB | ready", self.spec.task_id, flush=True)

    def state(self):
        rm = self.robot_manager
        state = {}
        for r in rm.robot_list:
            arm = rm.process_name(r.arm_name)
            hand = rm.process_name(r.gripper_name)
            lower, upper = r.gripper_scale
            opening = rm.get_end_effector_real_val(r, env_idx_list=[0])[0][0]
            state[hand] = [float(np.clip((opening - lower) / (upper - lower), 0, 1))]
            state[arm] = np.array(rm.get_joint(r, env_idx_list=[0])[0]).tolist()
        return state

    def get_obs(self, *, native_gripper=False):
        if not self.vision:
            raise ValueError("No rendering during the physics-only check")
        self.obs.render_for_capture()
        obs = self.obs.get_obs([0])[0]
        state = obs["state"].copy()
        measured = self.state()
        if native_gripper:
            # The GCWM-15 native profile consumes the X5 controller target.
            # Never substitute contact measurements for a target after step 0.
            for side in ("left", "right"):
                key = side + "_ee_joint_state"
                if self.steps and key not in state:
                    raise RuntimeError("X5 gripper target missing")
                if key in state:
                    measured[key] = [float(np.clip(state[key][0], 0, 1))]
        state.update(measured)
        vision = {
            n: {"color": np.asarray(obs["vision"][n]["color"])[..., :3].copy()} for n in VIEWS
        }
        for n, image in vision.items():
            if image["color"].shape != (480, 640, 3) or image["color"].std() < 1:
                raise ValueError(n)
        return dict(state=state, vision=vision, instruction=self.spec.instruction)

    def advance(self, action):
        if self.done:
            raise RuntimeError("Episode finished")
        seq = control_sequence(self.robot_manager, action, self.count)
        cm = self.robot_manager.control_manager
        cm.push([0], [seq])
        for _ in seq:
            self.robot_manager.control_robot(meta_control_list=cm.pop([0]))
            self.judge.before_step()
            self.sim_step(render=False)
            self.judge.tick()
        self.steps += 1
        self.done = bool(
            self.steps >= self.spec.step_limit or self.judge.success or self.judge.failure
        )
        return self.done

    def step(self, action):
        self.advance(action)
        return self.get_obs(), self.done

    def result(self):
        return dict(
            task=self.spec.task_id,
            steps=self.steps,
            seconds=round(self.steps * self.count * self.dt, 4),
            truncated=self.steps >= self.spec.step_limit and not self.judge.success,
            **self.judge.report(),
        )

    def close(self):
        if hasattr(self, "judge"):
            self.judge.detach()
        if self.vision:
            self.capture_manager.destroy()
            self.camera_manager.destroy()
        self.robot_manager.close()
        super().close()
