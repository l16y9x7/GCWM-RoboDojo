"""Read-only candidate checks and conservative reuse of zero-action IK failures."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from XPolicyLab.policy.SlimAgent.runtime._robot import ObservationRequired
from XPolicyLab.policy.SlimAgent.runtime.hosts import robodojo_kinematics as kin
from XPolicyLab.policy.SlimAgent.runtime.hosts import robodojo_tools as motion
from XPolicyLab.policy.SlimAgent.runtime.hosts.robodojo_native import NativeBackend, NativeToolkit
from XPolicyLab.policy.SlimAgent.runtime.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from XPolicyLab.policy.SlimAgent.workspace_seed.primitives.api import Skills


class JointEnvironment:
    def __init__(self):
        self.joints = {arm: [0.0] * 6 for arm in kin.ARMS}
        self.actions = []

    def get_status(self):
        return {"step": len(self.actions), "step_limit": 100}

    def get_obs(self):
        state = {}
        for arm in kin.ARMS:
            pose = kin.fk(arm, self.joints[arm])
            state[f"{arm}_arm_joint_state"] = self.joints[arm][:]
            state[f"{arm}_ee_joint_state"] = [0.22]
            state[f"{arm}_ee_pose"] = [*pose[:3, 3], *kin.quat_wxyz(pose[:3, :3])]
        return {"state": state, "vision": {}, "instruction": "Synthetic reachability check"}

    def step(self, action):
        self.actions.append(deepcopy(action))
        for arm in kin.ARMS:
            self.joints[arm] = list(action[f"{arm}_arm_joint_state"])
        return self.get_obs(), 0.0, False, {"status": self.get_status()}


def actual_robot(tmp_path):
    env = JointEnvironment()
    toolkit = NativeToolkit(env, None, tmp_path)
    toolkit.configure_motion_safety(enabled=True)
    return env, toolkit, RobodojoOfficialColourRobot(NativeBackend(toolkit))


def test_candidate_batch_uses_real_ik_without_actions_or_action_quota(tmp_path, monkeypatch):
    env, host, robot = actual_robot(tmp_path)
    robot._begin_decision_round()
    state = robot.state().right
    calls = []
    plan = motion._plan

    def record_plan(*args, **kwargs):
        calls.append((args, kwargs))
        return plan(*args, **kwargs)

    monkeypatch.setattr(motion, "_plan", record_plan)
    result = robot.check_reachability([
        {"xyz": list(state.tcp_pos)}, {"xyz": [4.0, 0.0, 1.0]},
    ])
    assert [x["kinematically_feasible"] for x in result["candidates"]] == [True, False]
    assert result["scene_collision_checked"] is False
    assert result["native_step"] == 0
    assert not env.actions and len(host.state.records) == 1
    assert not any(record.stateful for record in robot._ledger)
    assert robot._decision_action is None
    assert len(calls) == 2
    assert all(kwargs == {"auto_joint_fallback": False, "allow_near_target": False}
               for _, kwargs in calls)

    # A successful check is not a cached execution plan or permission to skip checks.
    moved = robot.move_to(state.tcp_pos, gripper=robot.KEEP)
    assert moved.reached and env.actions and len(calls) == 3
    assert robot._decision_action == "move_pose"
    current = robot.state()
    check = robot.check_reachability([{"xyz": list(current.right.tcp_pos)}])
    assert check["native_step"] == current.step > 0
    assert robot._last_state.step == current.step
    assert len(calls) == 4 and robot._decision_action == "move_pose"


def test_endpoint_reachability_does_not_override_line_or_near_pose_guard(tmp_path, monkeypatch):
    env, _, robot = actual_robot(tmp_path)
    target = list(robot.state().right.tcp_pos)
    monkeypatch.setattr(kin, "line_path", lambda *args: ([], "line leaves reachable space"))
    line = robot.check_reachability([{"xyz": target}])["candidates"][0]
    joint = robot.check_reachability([{"xyz": target}], path="joint")["candidates"][0]
    assert not line["kinematically_feasible"]
    assert "automatic joint swing disabled" in line["reason"]
    assert joint["kinematically_feasible"]
    near = kin.IKResult(tuple([0.0] * 6), 0.006, 3.0, False, False)
    monkeypatch.setattr(kin, "best_solution", lambda *args, **kwargs: near)
    refused = robot.check_reachability([{"xyz": target}], path="joint")["candidates"][0]
    assert not refused["kinematically_feasible"]
    assert "near-pose substitution disabled" in refused["reason"]
    assert not env.actions


@pytest.mark.parametrize("candidates", [
    [], [{"xyz": [0.1, 0.2, 1.0]}] * 9,
    [{"xyz": [float("nan"), 0, 1]}], [{"xyz": [0, float("inf"), 1]}],
    [{"xyz": [True, 0, 1]}], [{"xyz": [0, 0]}],
    [{"xyz": [1e100, 0, 1]}], [{"xyz": [0, 0, 1], "pitch": float("inf")}],
    [{"xyz": [0, 0, 1], "yaw": 3601}], [{"xyz": [0, 0, 1], "roll": True}],
    [{"xyz": [0, 0, 1], "gripper": -1}], "not a list",
])
def test_bad_candidate_batch_is_rejected_before_observation(candidates):
    def forbidden(*args):
        raise AssertionError("invalid candidate query read robot state")

    robot = SimpleNamespace(ARMS=("left", "right"), state=forbidden)
    with pytest.raises(ValueError):
        RobodojoOfficialColourRobot.check_reachability(robot, candidates)


def test_skill_checks_shared_angles_with_per_candidate_overrides(tmp_path):
    env, _, robot = actual_robot(tmp_path)
    state = robot.state().right
    result = Skills(robot).check_reachability(
        "right", [list(state.tcp_pos), {"xyz": list(state.tcp_pos), "yaw": state.yaw}],
        pitch=state.pitch, yaw=state.yaw, roll=state.roll,
    )
    assert result.ok and result.action_ok is False
    assert all(x["kinematically_feasible"] for x in result.data["candidates"])
    assert not env.actions
    invalid = Skills(robot).check_reachability("right", [[float("inf"), 0, 1]])
    assert not invalid.ok and invalid.action_ok is False and not env.actions


class FailedRobot:
    KEEP, OPEN = 0, -1

    def __init__(self):
        self.arms = {name: SimpleNamespace(joints=[0.0] * 6, gripper=0.2, pitch=90.0,
                                          yaw=0.0, roll=0.0) for name in ("left", "right")}
        self.calls = []
        self.reply = dict(reached=False, blocked=False, partial=False, final_xyz=(0.1, 0.2, 0.9),
                          dist_to_target_m=0.2, orientation_error_deg=8.0, steps_used=0,
                          ik_error="out of reach", stop_reason=None)
        self.exception = None

    def state(self):
        return SimpleNamespace(arm=self.arms.__getitem__, motion_safety=True)

    def move_to(self, target, **kwargs):
        self.calls.append((list(target), kwargs))
        if self.exception:
            raise self.exception
        return SimpleNamespace(**self.reply)


def test_unchanged_ik_failure_is_reused_without_action_and_cannot_be_mutated():
    robot = FailedRobot()
    skills = Skills(robot)
    first = skills.goto("right", [0.2, 0.3, 0.9], pitch=90)
    assert first.action_ok is False and first.data["failure_kind"] == "kinematic_rejection"
    first.data["raw"].ik_error = "caller mutation"
    first.data["failure_kind"] = "caller mutation"
    repeated = skills.goto("right", [0.2, 0.3, 0.9], pitch=90)
    assert len(robot.calls) == 1
    assert repeated.error == "repeated_unreachable_target"
    assert repeated.data["previous_error"] == "out of reach"
    assert repeated.data["raw"].ik_error == "out of reach"
    assert repeated.data["failure_kind"] == "kinematic_rejection"
    assert repeated.data["failure_reused"] is True and repeated.action_ok is False


@pytest.mark.parametrize("change", ["joint", "other_arm", "gripper", "target", "angle", "path", "keep_hold"])
def test_changed_measured_state_or_request_requires_new_motion_check(change):
    robot = FailedRobot()
    skills = Skills(robot)
    target = [0.2, 0.3, 0.9]
    kwargs = {"pitch": 90}
    skills.goto("right", target, **kwargs)
    if change == "joint": robot.arms["right"].joints[0] += 0.001
    elif change == "other_arm": robot.arms["left"].joints[0] += 0.001
    elif change == "gripper": robot.arms["right"].gripper = 0.3
    elif change == "target": target[2] += 0.01
    elif change == "angle": kwargs["pitch"] = 85
    elif change == "path": kwargs["path"] = "joint"
    elif change == "keep_hold": kwargs["keep_hold"] = False
    result = skills.goto("right", target, **kwargs)
    assert len(robot.calls) == 2 and result.error != "repeated_unreachable_target"


@pytest.mark.parametrize("updates", [
    {"steps_used": 1}, {"partial": True}, {"blocked": True}, {"ik_error": None},
    {"steps_used": None}, {"stop_reason": "tracking_stalled", "ik_error": None},
    {"stop_reason": "tracking_stalled"}, {"truncated": True},
])
def test_execution_or_uncertain_failures_are_never_reused(updates):
    robot = FailedRobot()
    robot.reply.update(updates)
    skills = Skills(robot)
    for _ in range(2):
        result = skills.goto("right", [0.2, 0.3, 0.9])
        assert result.error != "repeated_unreachable_target"
    assert len(robot.calls) == 2


def test_quota_refusal_and_unavailable_state_never_poison_ik_history():
    robot = FailedRobot()
    robot.exception = ObservationRequired("move_pose", "grip")
    skills = Skills(robot)
    first = skills.goto("right", [0.2, 0.3, 0.9])
    assert first.error == "observation_required" and first.needs_verification
    robot.exception = None
    second = skills.goto("right", [0.2, 0.3, 0.9])
    assert second.error == "out of reach" and len(robot.calls) == 2
    robot.arms["right"].joints[0] = np.nan
    for _ in range(2):
        skills.goto("right", [0.2, 0.3, 0.9])
    assert len(robot.calls) == 4
