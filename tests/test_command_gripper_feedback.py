"""Command targets must not become contact evidence at the native/API boundary."""

from __future__ import annotations

import copy

import pytest

from robodojo.hosts import robodojo_kinematics as kin
from robodojo.hosts.robodojo_native import NativeBackend, NativeToolkit
from robodojo.robodojo import RobodojoRobot


class GripperEnvironment:
    """Small action/observation fixture with a configurable reported close value."""

    def __init__(self, close_report=0.0, *, missing_feedback=False):
        self.close_report = close_report
        self.missing_feedback = missing_feedback
        self.joints = {arm: [0.0] * 6 for arm in kin.ARMS}
        self.reports = {arm: 1.0 for arm in kin.ARMS}
        self.actions = []

    def get_status(self):
        return {"step": len(self.actions), "step_limit": 500}

    def get_obs(self):
        state = {}
        for arm in kin.ARMS:
            transform = kin.fk(arm, self.joints[arm])
            state[f"{arm}_arm_joint_state"] = self.joints[arm][:]
            state[f"{arm}_ee_pose"] = [
                *transform[:3, 3].tolist(), *kin.quat_wxyz(transform[:3, :3]),
            ]
            if not self.missing_feedback:
                state[f"{arm}_ee_joint_state"] = [self.reports[arm]]
        return {"state": state, "vision": {}, "instruction": "transfer the object"}

    def step(self, action):
        self.actions.append(copy.deepcopy(action))
        for arm in kin.ARMS:
            self.joints[arm] = list(action[f"{arm}_arm_joint_state"])
            requested = action[f"{arm}_ee_joint_state"][0]
            self.reports[arm] = max(requested, self.close_report)
        return self.get_obs(), 0.0, False, {"status": self.get_status()}


def build_robot(path, *, command_target=False, **kwargs):
    env = GripperEnvironment(**kwargs)
    toolkit = NativeToolkit(env, None, path)
    if command_target:
        toolkit.configure_gripper_feedback("command_target")
    return env, toolkit, RobodojoRobot(NativeBackend(toolkit))


@pytest.mark.parametrize("close_report", [0.0, 0.005, 0.022, 0.4])
def test_zero_and_nonzero_command_reports_are_unknown(tmp_path, close_report):
    env, toolkit, robot = build_robot(
        tmp_path, command_target=True, close_report=close_report,
    )
    result = robot.set_gripper("right", robot.CLOSE)

    assert result.opening == pytest.approx(close_report)
    assert result.holding is None
    assert result.grasp_status == "unknown"
    assert result.width_m is None
    assert result.feedback_source == "command_target"
    assert all(action["right_ee_joint_state"] == [0.0] for action in env.actions)
    for step in (0, -1):
        state = robot.state(step)
        assert state.gripper_feedback_source == "command_target"
        assert state.right.gripper_feedback_source == "command_target"
    assert toolkit.state.records[0]["gripper_feedback_source"] == "command_target"


def test_feedback_mode_is_per_instance_and_default_heuristic_is_unchanged(tmp_path):
    _, _, command_robot = build_robot(
        tmp_path / "command", command_target=True, close_report=0.3,
    )
    _, default_toolkit, measured_robot = build_robot(
        tmp_path / "measured", close_report=0.3,
    )
    command_result = command_robot.set_gripper("right", command_robot.CLOSE)
    measured_result = measured_robot.set_gripper("right", measured_robot.CLOSE)

    assert command_result.holding is None
    assert measured_result.holding is True
    assert measured_result.width_m == pytest.approx(0.0350)
    assert measured_result.feedback_source == "measured"
    assert measured_robot.state().gripper_feedback_source == "measured"
    assert default_toolkit.state.records[0]["gripper_feedback_source"] == "measured"
    opened = measured_robot.set_gripper("right", measured_robot.OPEN)
    assert opened.holding is False and opened.width_m is None


def test_unknown_grasp_keeps_closed_command_during_other_arm_motion(tmp_path):
    env, _, robot = build_robot(tmp_path, command_target=True, close_report=0.22)
    robot.set_gripper("right", robot.CLOSE)
    before = len(env.actions)
    target = list(robot.state().left.tcp_pos)
    target[2] += 0.03
    result = robot.move_to(target, arm="left", gripper=robot.KEEP, path="line")

    assert result.reached
    assert len(env.actions) > before
    assert all(action["right_ee_joint_state"] == [0.0] for action in env.actions[before:])
    assert all(action["left_ee_joint_state"] == [1.0] for action in env.actions[before:])
    assert robot.state().right.gripper == pytest.approx(0.22)


@pytest.mark.parametrize("command_target", [False, True])
def test_absent_opening_is_unavailable_not_an_empty_grasp(tmp_path, command_target):
    _, _, robot = build_robot(
        tmp_path, command_target=command_target, missing_feedback=True,
    )
    result = robot.set_gripper("right", robot.CLOSE)

    assert result.feedback_source == "unavailable"
    assert result.holding is None and result.width_m is None
    assert result.grasp_status == "unknown"
    assert robot.state().right.gripper_feedback_source == "unavailable"


class LegacyBackend(NativeBackend):
    """Older backends may omit the new metadata or optional grasp inference."""

    def __init__(self, toolkit, *, holding="missing", retain_source=False):
        super().__init__(toolkit)
        self.holding = holding
        self.retain_source = retain_source

    def execute_tool(self, name, arguments):
        envelope = copy.deepcopy(self.toolkit.execute_tool(name, arguments))
        if not self.retain_source:
            envelope["state"].pop("gripper_feedback_source", None)
        if name == "grip":
            payload = envelope["log"]["result"]
            payload.pop("feedback_source", None)
            payload.pop("grasp_status", None)
            if self.holding == "missing":
                payload.pop("holding", None)
            else:
                payload["holding"] = self.holding
        return envelope


@pytest.mark.parametrize("holding", ["missing", None, "unknown", 0, 1])
def test_missing_or_non_boolean_holding_is_not_coerced(tmp_path, holding):
    _, toolkit, _ = build_robot(tmp_path, close_report=0.3)
    robot = RobodojoRobot(LegacyBackend(toolkit, holding=holding))
    result = robot.set_gripper("right", robot.CLOSE)

    assert result.holding is None
    assert result.width_m is None
    assert result.grasp_status == "unknown"
    assert result.feedback_source == "unspecified"
    assert robot.state().right.gripper_feedback_source == "unspecified"


@pytest.mark.parametrize("holding", [True, False])
def test_legacy_boolean_holding_keeps_its_value_without_claiming_a_source(tmp_path, holding):
    _, toolkit, _ = build_robot(tmp_path, close_report=0.3)
    robot = RobodojoRobot(LegacyBackend(toolkit, holding=holding))
    result = robot.set_gripper("right", robot.CLOSE)
    assert result.holding is holding
    assert result.feedback_source == "unspecified"


def test_state_command_source_overrides_a_legacy_grasp_claim(tmp_path):
    _, toolkit, _ = build_robot(tmp_path, command_target=True, close_report=0.3)
    robot = RobodojoRobot(LegacyBackend(toolkit, holding=True, retain_source=True))
    result = robot.set_gripper("right", robot.CLOSE)
    assert result.holding is None and result.width_m is None
    assert result.feedback_source == "command_target"


def test_configuration_cannot_relabel_history_after_motion(tmp_path):
    _, toolkit, robot = build_robot(tmp_path)
    with pytest.raises(ValueError, match="gripper feedback"):
        toolkit.configure_gripper_feedback("invented")
    robot.set_gripper("right", robot.CLOSE)
    with pytest.raises(RuntimeError, match="before the first motion"):
        toolkit.configure_gripper_feedback("command_target")
    assert robot.state(0).gripper_feedback_source == "measured"
