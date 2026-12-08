"""Push phases must yield between actions and preserve prepared geometry."""

from types import SimpleNamespace

import pytest

from XPolicyLab.policy.SlimRoboHarness.workspace_seed.primitives.api import Skills


START = [0.1, 0.2, 0.9]
END = [0.2, 0.2, 0.9]


class ObservationRequired(RuntimeError):
    code = "observation_required"


class Robot:
    KEEP, OPEN, CLOSE = 0, -1, 1

    def __init__(self):
        self.arm = SimpleNamespace(tcp_pos=(0.0, 0.0, 1.0), pitch=40.0,
                                   yaw=17.0, roll=23.0, gripper=1.0)
        self.calls = []
        self.partial = False
        self.error = None

    def state(self):
        return SimpleNamespace(arm=lambda _name: self.arm)

    def _before_action(self):
        if self.error is not None:
            raise self.error

    def move_to(self, target, **kwargs):
        self._before_action()
        self.calls.append(("move", list(target), kwargs))
        if not self.partial:
            self.arm.tcp_pos = tuple(target)
            for name in ("pitch", "yaw", "roll"):
                setattr(self.arm, name, kwargs[name])
            if kwargs["gripper"] != self.KEEP:
                self.arm.gripper = float(kwargs["gripper"] == self.OPEN)
        return SimpleNamespace(reached=not self.partial, partial=self.partial, blocked=False,
                               final_xyz=self.arm.tcp_pos, dist_to_target_m=0.0,
                               orientation_error_deg=0.0, ik_error=None, stop_reason=None)

    def set_gripper(self, arm, command):
        self._before_action()
        self.calls.append(("grip", arm, command))
        self.arm.gripper = float(command == self.OPEN)
        return SimpleNamespace(opening=self.arm.gripper, feedback_source="command_target")


def call(skills, stage, **kwargs):
    return skills.push_along("right", START, END, stage=stage, **kwargs)


def prepare():
    robo = Robot()
    skills = Skills(robo)
    call(skills, "approach")
    call(skills, "prepare")
    return robo, skills


@pytest.mark.parametrize("stage", [None, "all", "", [], 1])
def test_missing_or_invalid_stage_never_moves(stage):
    robo = Robot()
    result = call(Skills(robo), stage)
    assert result.error == "invalid_push"
    assert not robo.calls


def test_each_phase_is_one_action_and_physical_outcome_stays_pending():
    robo = Robot()
    skills = Skills(robo)
    for index, stage in enumerate(("approach", "prepare", "push"), 1):
        result = call(skills, stage)
        assert len(robo.calls) == index
        assert result.action_ok is True
        assert result.needs_verification and not result.ok
        assert not result.data["object_motion_verified"]
        assert result.data["next_stage"] == {"approach": "prepare", "prepare": "push",
                                             "push": None}[stage]
    assert [entry[0] for entry in robo.calls] == ["move", "grip", "move"]
    assert robo.calls[0][2]["gripper"] == robo.OPEN
    last = robo.calls[-1]
    assert last[1] == END
    assert last[2] == dict(arm="right", gripper=robo.KEEP, pitch=90.0,
                          yaw=17.0, roll=23.0, path="line")
    assert call(skills, "push").error == "push_stage_not_ready"
    assert len(robo.calls) == 3


@pytest.mark.parametrize("stage", ["prepare", "push"])
def test_cannot_skip_approach(stage):
    robo = Robot()
    assert call(Skills(robo), stage).error == "push_stage_not_ready"
    assert not robo.calls


def test_cannot_skip_prepare():
    robo = Robot()
    skills = Skills(robo)
    call(skills, "approach")
    assert call(skills, "push").error == "push_stage_not_ready"
    assert len(robo.calls) == 1


def test_vertical_wrist_euler_normalization_does_not_reject_equivalent_orientation():
    from XPolicyLab.policy.SlimRoboHarness.runtime.hosts.robodojo_kinematics import angles, orientation

    robo = Robot()
    skills = Skills(robo)
    call(skills, "approach")
    # The real robot normalizes vertical wrists to roll=0, folding roll into yaw.
    p, y, r = angles(orientation(robo.arm.pitch, robo.arm.yaw, robo.arm.roll))
    robo.arm.pitch, robo.arm.yaw, robo.arm.roll = p, y, r
    assert r == 0 and y != 17
    assert call(skills, "prepare").action_ok
    assert call(skills, "push").action_ok
    assert len(robo.calls) == 3


def test_partial_approach_does_not_enable_prepare():
    robo = Robot()
    robo.partial = True
    skills = Skills(robo)
    result = call(skills, "approach")
    assert not result.action_ok and result.data["next_stage"] is None
    assert call(skills, "prepare").error == "push_stage_not_ready"
    assert len(robo.calls) == 1


@pytest.mark.parametrize("field,value,error", [
    ("tcp_pos", (0.3, 0.2, 0.9), "push_start_not_reached"),
    ("pitch", 70, "push_orientation_changed"),
    ("yaw", 50, "push_orientation_changed"),
    ("roll", 40, "push_orientation_changed"),
    ("gripper", 1.0, "push_gripper_changed"),
])
def test_changed_preparation_refuses_without_implicit_correction(field, value, error):
    robo, skills = prepare()
    setattr(robo.arm, field, value)
    result = call(skills, "push")
    assert result.error == error
    assert result.action_ok is False
    assert len(robo.calls) == 2


def test_changed_target_requires_new_approach():
    robo, skills = prepare()
    result = skills.push_along("right", START, [0.3, 0.2, 0.9], stage="push")
    assert result.error == "push_plan_changed"
    assert len(robo.calls) == 2


def test_editing_returned_route_cannot_rewrite_the_prepared_target():
    robo = Robot()
    skills = Skills(robo)
    result = call(skills, "approach")
    result.data["end_xyz"][0] = 0.8
    result.data["orientation"]["yaw"] = 50
    assert skills.push_along("right", START, result.data["end_xyz"],
                            stage="prepare").error == "push_plan_changed"
    assert call(skills, "prepare").action_ok
    assert call(skills, "push").action_ok
    assert robo.calls[-1][1] == END


def test_prepare_failure_never_enables_push():
    robo = Robot()
    skills = Skills(robo)
    call(skills, "approach")
    robo.error = RuntimeError("gripper failed")
    assert not call(skills, "prepare").action_ok
    robo.error = None
    assert call(skills, "push").error == "push_stage_not_ready"
    assert len(robo.calls) == 1


@pytest.mark.parametrize("stage", ["prepare", "push"])
def test_observation_boundary_error_is_explicit_and_retry_preserves_stage(stage):
    robo = Robot()
    skills = Skills(robo)
    call(skills, "approach")
    if stage == "push":
        call(skills, "prepare")
    count = len(robo.calls)
    robo.error = ObservationRequired("wait for images")
    blocked = call(skills, stage)
    assert blocked.error == "observation_required"
    assert blocked.needs_verification and blocked.action_ok is False
    assert blocked.data["next_stage"] == stage
    assert len(robo.calls) == count
    robo.error = None  # represents the next model decision after observation
    assert call(skills, stage).action_ok
    assert len(robo.calls) == count + 1


def test_partial_push_requires_new_observed_approach():
    robo, skills = prepare()
    robo.partial = True
    result = call(skills, "push")
    assert not result.action_ok and result.error == "partial_motion"
    assert result.data["next_stage"] is None
    robo.partial = False
    assert call(skills, "push").error == "push_stage_not_ready"
    assert len(robo.calls) == 3


@pytest.mark.parametrize("point", [[float("nan"), 0.2, 0.9], [0.1, 0.2], START])
def test_invalid_or_zero_length_route_never_moves(point):
    robo = Robot()
    result = Skills(robo).push_along("right", START, point, stage="approach")
    assert result.error == "invalid_push"
    assert not robo.calls
