"""Custom task: arrange four tableware items from explicit spatial relations."""
import numpy as np

from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager
from env.scene_manager.contact_monitor import to_numpy
from custom_benchmark.tasks.tableware_relations import LABELS, PlacementState, StableHold, assess_arrangement

# StationWorld also reads this module-level declaration when comparing effective
# layouts for scene reuse. Preserve each source/layout's mass and friction.
PHYSICS_OVERRIDES = {label: {"collision": True, "contact_report": True} for label in LABELS}


class ArrangeTablewareRelationsCommon:
    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 800
        self.scene_manager.set_physics_overrides(PHYSICS_OVERRIDES)
        self.enable_placement_monitor({label: "table" for label in LABELS})
        self._reset_placement_state()

    def _reset_placement_state(self):
        self._holds = [StableHold() for _ in range(self.num_envs)]
        self._geometry_cache = {}
        self._assessment_cache = {}
        self.tableware_diagnostics = [{} for _ in range(self.num_envs)]

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()
        self._reset_placement_state()

    def _physics_time(self):
        # Native TaskEnv and resident StationTask share this clock; wall time
        # spent waiting for the policy must never count as physical settling.
        owner = getattr(self, "world", self)
        sim = getattr(owner, "sim", None)
        backend = getattr(sim, "unwrapped", sim)
        counter = getattr(backend, "_sim_step_counter", None)
        dt = getattr(backend, "physics_dt", getattr(owner, "dt", None))
        if counter is None or dt is None:
            return None
        return float(counter) * float(dt)

    def _read_states(self, env_idx, table_height):
        layout = self.scene_manager.layout_manager
        states = {}
        for label in LABELS:
            name = layout.get_instance_name(env_idx, label)
            obj = layout.get_scene_object(env_idx, name) if name is not None else None
            if obj is None:
                continue
            position, quaternion = layout.get_instance_pose(env_idx=env_idx, inst_name=name)
            key = (env_idx, name, id(obj))
            if key not in self._geometry_cache:
                # Actual collider extrema include source xforms and instance scale.
                vertices = to_numpy(obj.local_collision_vertices).reshape(-1, 3)
                self._geometry_cache[key] = vertices
            points = self.placement_monitor.get_support_points(env_idx, label, "table")
            supported = any(abs(float(point[2]) - table_height) <= 0.01 for point in points)
            states[label] = PlacementState(
                position=to_numpy(position).reshape(-1), quaternion=to_numpy(quaternion).reshape(-1),
                local_vertices=self._geometry_cache[key],
                linear_velocity=to_numpy(obj.get_linear_velocity()).reshape(-1),
                angular_velocity=to_numpy(obj.get_angular_velocity()).reshape(-1),
                supported=supported, released=not self.placement_monitor.is_held(env_idx, label),
            )
        return states

    def _grippers_open(self, env_idx):
        robots = [robot for robot in self.robot_manager.robot_list if robot.type == "target"]
        if not robots:
            return False
        for robot in robots:
            value = self.robot_manager.get_end_effector_real_val(robot=robot, env_idx_list=[env_idx])[env_idx]
            openings = to_numpy(value).reshape(-1)
            scale = to_numpy(robot.gripper_scale).reshape(-1)
            if (not len(openings) or not np.isfinite(openings).all() or len(scale) != 2
                    or not np.isfinite(scale).all() or scale[1] <= scale[0]):
                return False
            if np.mean((openings - scale[0]) / (scale[1] - scale[0])) < 0.8:
                return False
        return True

    def _assess(self, env_idx):
        stamp = self._physics_time()
        cached = self._assessment_cache.get(env_idx)
        if stamp is not None and cached is not None and cached[0] == stamp:
            return cached[1]
        states = {}
        try:
            table = self.scene_manager.layout_manager.table_info[env_idx]
            height = float(table["height"])
            bounds = np.asarray(table["size"], dtype=float).reshape(2, 2) + np.asarray(table["pos"][:2])
            states = self._read_states(env_idx, height)
            grippers_open = self._grippers_open(env_idx)
            result = assess_arrangement(states, height, bounds, grippers_open=grippers_open)
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            # An unavailable contact/body state is not success. Preserve a
            # concise diagnosis for callers inspecting a custom-task result.
            result = {"complete": False, "items": {label: False for label in LABELS},
                      "reasons": [f"scene_state_unavailable: {exc}"], "metrics": {}}
        result["stable_complete"] = self._holds[env_idx].observe(stamp, states, result["complete"])
        result["stable_samples"] = self._holds[env_idx].samples
        result["physics_time_seconds"] = stamp
        if stamp is None:
            result["reasons"].append("physics_clock_unavailable")
        self.tableware_diagnostics[env_idx] = result
        self._assessment_cache[env_idx] = (stamp, result)
        return result

    def _complete(self, env_idx):
        return float(self._assess(env_idx)["stable_complete"])

    def _fork_placed(self, env_idx):
        return float(self._assess(env_idx)["items"]["fork"])

    def _spoon_placed(self, env_idx):
        return float(self._assess(env_idx)["items"]["spoon"])

    def _cup_placed(self, env_idx):
        return float(self._assess(env_idx)["items"]["cup"])

    def run_reward(self):
        self.placement_monitor.bind_scene()
        self.reward_manager.check([self._complete])

    def get_score(self):
        # Process credit can be earned individually, but the final 25 points
        # and task success require all relations to hold simultaneously.
        self.reward_manager.score(
            [[self._fork_placed], [self._spoon_placed], [self._cup_placed], [self._complete]],
            [25, 25, 25, 25], score_mode="paired")

    def gen_instruction(self, env_idx):
        return [
            "Arrange the tableware from the robot's viewpoint: place the fork to the left of the plate, "
            "the spoon to its right, and the upright cup behind the plate, farther from the robot. "
            "Center the fork and spoon beside the plate with 1.5-5.5 cm edge gaps; center the cup "
            "behind it with a 2-6 cm edge gap. Keep the fork and spoon parallel, flat, with their "
            "handles pointing toward the robot. Leave every item resting separately on the tabletop, "
            "release them, fully open both grippers, and pause to check stability."
        ]

    def gen_detailed_instruction(self, env_idx):
        return (
            "## Description\n\n" + self.gen_instruction(env_idx)[0] + "\n\n"
            "Left, right and behind are defined in the fixed table frame from the robot's side, "
            "not from a wrist camera. The plate may be repositioned on the table. Match the front-back "
            "centers of the cutlery to the plate within 3.5 cm and the cup's left-right center to the "
            "plate within 3.5 cm. Do not place any item on another item or against an edge. "
            "Leave at least 5 mm clearance between objects and from table edges. The plate and cup "
            "must be upright; the cutlery must lie flat (within 10 degrees), point away from the "
            "robot within 15 degrees, and be parallel within 10 degrees. Verification requires "
            "released tabletop contacts and three quiet physical observations spanning at least "
            "0.3 seconds; open-gripper wait actions can provide these observations.\n\n"
            "## Scoring\n\n"
            "- 25 points each for correctly placing and releasing the fork, spoon and cup relative "
            "to an upright, released plate.\n"
            "- The final 25 points require all four items to satisfy the complete arrangement "
            "simultaneously, without overlap, with both grippers open and the arrangement stable.\n"
            "- Task success requires that final complete arrangement; historical partial credits "
            "alone do not constitute success."
        )


class arrange_tableware_relations(ArrangeTablewareRelationsCommon, TaskEnv):
    pass
