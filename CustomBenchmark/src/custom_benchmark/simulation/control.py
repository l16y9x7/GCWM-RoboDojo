"""Strict ARX joint command validation and control interpolation (no Isaac import)."""
from __future__ import annotations
import numpy as np

ACTION_DIMENSIONS = {"left_arm_joint_state": 6, "left_ee_joint_state": 1,
                     "right_arm_joint_state": 6, "right_ee_joint_state": 1}


def validate_action(action):
    if not isinstance(action, dict) or set(action) != set(ACTION_DIMENSIONS):
        raise ValueError("A joint action must contain exactly the two arm and two gripper state keys")
    result = {}
    for key, size in ACTION_DIMENSIONS.items():
        value = np.asarray(action[key])
        if value.shape != (size,) or value.dtype.kind not in "iuf" or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key}: expected {size} finite real values")
        if key.endswith("ee_joint_state") and not 0 <= float(value[0]) <= 1:
            raise ValueError(f"{key} must be a normalized opening between zero and one")
        result[key] = value.astype(float).tolist()
    return result


def control_sequence(robot_manager, action, count):
    """Match the baseline 80% interpolation / 20% hold at the configured physics dt."""
    action = validate_action(action)
    if count < 1:
        raise ValueError("Control window must contain physical steps")
    controls = [{} for _ in range(count)]
    moving = int(np.floor(count * .8))
    for robot in robot_manager.robot_list:
        if robot.type != "target":
            continue
        arm = robot_manager.process_name(robot.arm_name)
        gripper = robot_manager.process_name(robot.gripper_name)
        start_arm = np.asarray(robot_manager.get_joint(robot, env_idx_list=[0])[0], dtype=float)
        start_grip = float(robot_manager.get_end_effector_real_val(robot, env_idx_list=[0])[0][0])
        lower, upper = map(float, robot.gripper_scale)
        opening = action[gripper][0]
        if robot.gripper_move["sign"] != 1:
            opening = 1.0 - opening
        target_grip = lower + opening * (upper - lower)
        target_arm = np.asarray(action[arm], dtype=float)
        for index in range(count):
            alpha = (index + 1) / (moving + 1) if index < moving else 1.0
            grip = float(np.clip((1 - alpha) * start_grip + alpha * target_grip, lower, upper))
            mimic = robot.gripper_move["mimic"]
            controls[index][arm] = {"position": ((1 - alpha) * start_arm + alpha * target_arm).tolist()}
            controls[index][gripper] = {"position": [grip, grip * mimic[1] + mimic[2]]}
    return controls
