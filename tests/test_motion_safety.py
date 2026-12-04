"""Synthetic waypoint dynamics: no official task assets or task-specific tuning."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from robodojo.hosts import robodojo_kinematics as kin
from robodojo.hosts import robodojo_tools as tools
from robodojo.hosts.robodojo_native import NativeBackend, NativeToolkit
from robodojo.robodojo import RobodojoRobot


class TrackingEnvironment:
    def __init__(self, *, speed=0.2, delay_first=False, step_limit=100, corrupt=None):
        self.speed = speed
        self.delay_first = delay_first
        self.step_limit = step_limit
        self.corrupt = corrupt
        self.joints = {arm: [0.0] * 6 for arm in kin.ARMS}
        self.joints["left"][0] = 0.2
        self.actions = []
        self.after_step = None

    def get_status(self):
        return {"step": len(self.actions), "step_limit": self.step_limit}

    def get_obs(self):
        state = {}
        for arm in kin.ARMS:
            pose = kin.fk(arm, self.joints[arm])
            state[f"{arm}_arm_joint_state"] = self.joints[arm][:]
            state[f"{arm}_ee_joint_state"] = [0.22]
            state[f"{arm}_ee_pose"] = [*pose[:3, 3], *kin.quat_wxyz(pose[:3, :3])]
        if self.actions and self.corrupt:
            if self.corrupt == "missing":
                state.pop("right_arm_joint_state")
            elif self.corrupt == "nan":
                state["right_arm_joint_state"][0] = math.nan
            elif self.corrupt == "shape":
                state["right_arm_joint_state"] = [0.0]
        return {"state": state, "vision": {}, "instruction": "synthetic motion"}

    def step(self, action):
        self.actions.append(copy.deepcopy(action))
        if not (self.delay_first and len(self.actions) == 1):
            for arm in kin.ARMS:
                before = np.array(self.joints[arm])
                requested = np.array(action[f"{arm}_arm_joint_state"])
                delta = np.clip(requested - before, -self.speed, self.speed)
                self.joints[arm] = (before + delta).tolist()
        if self.after_step:
            self.after_step()
        return self.get_obs(), 0.0, False, {"status": self.get_status()}


def build_robot(path, *, safety=True, **env_kwargs):
    env = TrackingEnvironment(**env_kwargs)
    toolkit = NativeToolkit(env, None, path)
    if safety:
        toolkit.configure_motion_safety(enabled=True)
    for arm in kin.ARMS:
        tools._remember(toolkit._primitives, arm, 0.0)
    return env, toolkit, RobodojoRobot(NativeBackend(toolkit))


@pytest.fixture
def planned_move(monkeypatch):
    ways = [[v, 0.0, 0.0, 0.0, 0.0, 0.0] for v in (0.15, 0.30, 0.45, 0.60)]

    def plan(_arm, _q, _target, path, _start, **_kwargs):
        return copy.deepcopy(ways), "joint" if path == "joint" else "line", None, None

    monkeypatch.setattr(tools, "_plan", plan)
    pose = kin.fk("right", ways[-1])
    pitch, yaw, roll = kin.angles(pose[:3, :3])
    return {
        "xyz": kin.tcp(pose).tolist(), "arm": "right", "pitch": pitch, "yaw": yaw, "roll": roll,
    }


def test_auto_refuses_joint_fallback_but_default_and_explicit_joint_remain(tmp_path, monkeypatch):
    monkeypatch.setattr(kin, "line_path", lambda *args: ([], "synthetic line unavailable"))
    for mode, path, moves in ((True, "auto", False), (False, "auto", True), (True, "joint", True)):
        env, _, robot = build_robot(tmp_path / f"{mode}-{path}", safety=mode)
        xyz = list(robot.state().right.tcp_pos)
        xyz[2] += 0.03
        result = robot.move_to(xyz, path=path)
        assert bool(env.actions) is moves
        if not moves:
            assert not result.reached
            assert result.stop_reason == "auto_joint_fallback_disabled"
            assert "automatic joint swing disabled" in result.ik_error
        else:
            assert result.path == "joint"


def test_unreachable_pose_does_not_claim_line_fallback_was_the_reason(tmp_path):
    env, _, robot = build_robot(tmp_path)
    result = robot.move_to([3.0, 0.0, 1.0])
    assert not env.actions and not result.reached
    assert result.stop_reason is None
    assert "out of reach" in result.ik_error


def test_safety_refuses_near_pose_replacement_but_default_retains_it(tmp_path, monkeypatch):
    near = kin.IKResult(tuple([0.0] * 6), 0.006, 3.0, False, False)
    monkeypatch.setattr(kin, "best_solution", lambda *args, **kwargs: near)
    monkeypatch.setattr(kin, "line_path", lambda *args: ([[0.0] * 6], None))
    for enabled in (True, False):
        env, _, robot = build_robot(tmp_path / str(enabled), safety=enabled)
        xyz = list(robot.state().right.tcp_pos)
        xyz[2] += 0.006
        result = robot.move_to(xyz, path="line")
        if enabled:
            assert not env.actions and not result.reached
            assert "near-pose substitution disabled" in result.ik_error
        else:
            assert env.actions and result.note and "closest" in result.note


def test_safety_never_considers_implicit_half_turn_even_with_open_feedback(tmp_path, monkeypatch):
    calls = []

    def plan(_arm, q, target, _path, _start, **_kwargs):
        calls.append(target.copy())
        return [q], "line", None, None

    monkeypatch.setattr(tools, "_plan", plan)
    monkeypatch.setattr(tools, "_opening", lambda *args: 1.0)
    for enabled, count in ((True, 1), (False, 2)):
        _, _, robot = build_robot(tmp_path / str(enabled), safety=enabled)
        calls.clear()
        state = robot.state().right
        robot.move_to(state.tcp_pos, gripper=robot.KEEP)
        assert len(calls) == count
        expected = kin.fk("right", state.joints)[:3, :3]
        assert np.allclose(calls[0][:3, :3], expected)


def test_single_delayed_observation_can_catch_up(tmp_path, planned_move):
    env, _, robot = build_robot(tmp_path, delay_first=True)
    result = robot.move_to(**planned_move)
    assert result.reached and not result.blocked and result.stop_reason is None
    assert result.tracking_settle_actions == 1
    assert len(env.actions) == 5
    assert env.actions[0]["right_arm_joint_state"] == env.actions[1]["right_arm_joint_state"]


@pytest.mark.parametrize("path", ["auto", "line", "joint"])
def test_stall_stops_at_current_waypoint_and_preserves_both_closed_grippers(
    tmp_path, planned_move, path,
):
    env, _, robot = build_robot(tmp_path, speed=0.0)
    result = robot.move_to(**planned_move, path=path, gripper=robot.KEEP)
    assert result.blocked and not result.reached and not result.partial
    assert result.stop_reason == "tracking_stalled"
    assert result.tracking_feedback_source == "joint_state_fk"
    assert result.tracking_joint_error_rad == pytest.approx(0.15)
    assert result.tracking_settle_actions == 3 and len(env.actions) == 4
    assert len(env.actions) < result.controls_planned + tools.SETTLE_ACTIONS
    for action in env.actions:
        assert action["right_arm_joint_state"][0] == pytest.approx(0.15)
        assert action["left_arm_joint_state"] == [0.2, 0.0, 0.0, 0.0, 0.0, 0.0]
        assert action["right_ee_joint_state"] == action["left_ee_joint_state"] == [0.0]
    assert result.final_xyz == pytest.approx(kin.tcp(kin.fk("right", [0.0] * 6)), abs=0.0001)


def test_progress_without_catching_up_also_stops_after_bounded_settle(tmp_path, planned_move):
    env, _, robot = build_robot(tmp_path, speed=0.01)
    result = robot.move_to(**planned_move)
    assert result.blocked and not result.reached
    assert result.stop_reason == "tracking_not_settled"
    assert len(env.actions) == 4 and env.joints["right"][0] == pytest.approx(0.04)
    assert result.tracking_joint_error_rad == pytest.approx(0.11)
    assert "collision" not in result.stop_reason


@pytest.mark.parametrize("lost_feedback", [True, False])
def test_guard_also_covers_final_settle(tmp_path, planned_move, lost_feedback):
    env, _, robot = build_robot(tmp_path)

    def final_lag():
        if len(env.actions) == 4:
            env.joints["right"][0] = 0.58  # small lag enters the normal final-settle loop
        elif len(env.actions) >= 5:
            if lost_feedback:
                env.corrupt = "missing"
            else:
                env.joints["right"][0] = 0.40  # persistent large error during settle

    env.after_step = final_lag
    result = robot.move_to(**planned_move)
    assert result.blocked and not result.reached
    if lost_feedback:
        assert len(env.actions) == 5
        assert result.stop_reason == "tracking_feedback_unavailable"
        assert all(math.isnan(value) for value in result.final_xyz)
    else:
        assert len(env.actions) == 8  # first large lag plus only three held-target retries
        assert result.stop_reason == "tracking_stalled"
        assert result.tracking_joint_error_rad == pytest.approx(0.20)
    assert all(action["right_ee_joint_state"] == [0.0] for action in env.actions)


def test_action_cap_during_tracking_is_partial_not_a_stall(tmp_path, planned_move):
    env, _, robot = build_robot(tmp_path, speed=0.0)
    result = robot.move_to(**planned_move, max_controls=2)
    assert len(env.actions) == 2 and result.partial and not result.reached
    assert not result.blocked and result.stop_reason is None


def test_budget_during_tracking_prevents_further_actions(tmp_path, planned_move):
    env, _, robot = build_robot(tmp_path, speed=0.0, step_limit=2)
    result = robot.move_to(**planned_move)
    assert len(env.actions) == 2 and result.truncated and not result.reached
    assert not result.blocked


def test_cancellation_during_tracking_prevents_retries(tmp_path, planned_move):
    env, toolkit, _ = build_robot(tmp_path, speed=0.0)
    env.after_step = toolkit.cancel_active_and_wait
    envelope = toolkit.execute_tool("move_pose", planned_move)
    assert len(env.actions) == 1
    assert envelope["log"]["result"]["code"] == "tool_cancelled"


@pytest.mark.parametrize("corrupt", ["missing", "nan", "shape"])
@pytest.mark.parametrize("step_limit", [1, 100])
def test_lost_joint_feedback_returns_unknown_final_pose_through_robot(
    tmp_path, planned_move, corrupt, step_limit,
):
    env, toolkit, robot = build_robot(tmp_path, corrupt=corrupt, step_limit=step_limit)
    result = robot.move_to(**planned_move)
    assert len(env.actions) == 1
    assert result.blocked and not result.reached
    assert result.stop_reason == "tracking_feedback_unavailable"
    assert all(math.isnan(value) for value in result.final_xyz)
    assert result.tracking_joint_error_rad is None
    assert toolkit.state.records[-1]["motion_safety"]["enabled"]


def test_configuration_is_per_instance_and_metadata_records_effective_settings(
    tmp_path, planned_move,
):
    guarded_env, toolkit, guarded = build_robot(tmp_path / "guarded", speed=0.0)
    config = toolkit.configure_motion_safety(enabled=True, settle_actions=2)
    config["enabled"] = False
    default_env, default_toolkit, default = build_robot(
        tmp_path / "default", safety=False, speed=0.0,
    )
    assert guarded.state().motion_safety and not default.state().motion_safety
    result = guarded.move_to(**planned_move)
    default_result = default.move_to(**planned_move)
    assert result.motion_safety and not default_result.motion_safety
    assert len(guarded_env.actions) == 3
    assert len(default_env.actions) == 4 + tools.SETTLE_ACTIONS
    assert toolkit.state.records[-1]["motion_safety"]["settle_actions"] == 2
    assert not default_toolkit.state.records[-1]["motion_safety"]["enabled"]
    with pytest.raises(RuntimeError, match="before the first motion"):
        toolkit.configure_motion_safety(False)


@pytest.mark.parametrize("kwargs", [
    {"enabled": "yes"}, {"settle_actions": 0}, {"settle_actions": 100},
    {"joint_tolerance_rad": math.nan}, {"position_tolerance_m": -1},
])
def test_configuration_rejects_unbounded_or_invalid_settings(tmp_path, kwargs):
    _, toolkit, _ = build_robot(tmp_path)
    with pytest.raises(ValueError):
        toolkit.configure_motion_safety(**kwargs)
