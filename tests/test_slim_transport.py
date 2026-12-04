"""Synthetic motion contracts for staged, orientation-preserving transport."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


PRIMITIVES = (Path(__file__).resolve().parents[1]
              / "robodojo_env/XPolicyLab/policy/SlimRoboHarness/workspace_seed/primitives")


@pytest.fixture
def api(monkeypatch):
    name = "_slim_transport_primitives"
    package = ModuleType(name)
    package.__path__ = [str(PRIMITIVES)]
    monkeypatch.setitem(sys.modules, name, package)
    for child in ("results", "api"):
        spec = importlib.util.spec_from_file_location(f"{name}.{child}", PRIMITIVES / f"{child}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
    return module


def robot(position=(0.1, 0.2, 0.3)):
    arm = SimpleNamespace(tcp_pos=position, pitch=17.0, yaw=-43.0, roll=26.0)
    state = SimpleNamespace(arm=lambda _arm: arm)
    robo = SimpleNamespace(state=lambda: state, measured_arm=arm, calls=[], reply={}, KEEP=0, OPEN=-1)

    def move_to(target, **kwargs):
        robo.calls.append((list(target), kwargs))
        values = dict(reached=True, blocked=False, partial=False, final_xyz=tuple(target),
                      dist_to_target_m=0.0, orientation_error_deg=0.0, ik_error=None, note=None)
        values.update(robo.reply)
        if values["reached"] and not values["blocked"] and not values["partial"]:
            arm.tcp_pos = tuple(target)
        return SimpleNamespace(**values)

    def unexpected_gripper(*_args, **_kwargs):
        raise AssertionError("transport must not release or change the gripper")

    robo.move_to = move_to
    robo.set_gripper = unexpected_gripper
    return robo


def assert_preserved_orientation(robo):
    for _target, kwargs in robo.calls:
        assert kwargs["pitch"] == 17.0
        assert kwargs["yaw"] == -43.0
        assert kwargs["roll"] == 26.0
        assert kwargs["gripper"] == robo.KEEP
        assert kwargs["path"] == "line"


def test_lift_is_vertical_and_preserves_all_orientation_angles(api):
    robo = robot()
    result = api.Skills(robo).lift("left", dz=0.12)
    assert result.ok and result.primitive == "lift"
    assert len(robo.calls) == 1
    assert robo.calls[0][0] == pytest.approx([0.1, 0.2, 0.42])
    assert_preserved_orientation(robo)


@pytest.mark.parametrize("dz", [-0.1, float("nan"), float("inf"), float("-inf"), True, "bad"])
def test_invalid_lift_is_rejected_before_motion(api, dz):
    robo = robot()
    result = api.Skills(robo).lift("left", dz=dz)
    assert not result.ok and result.action_ok is False
    assert result.error == "invalid_lift"
    assert not robo.calls


def test_transport_runs_one_stage_per_call_and_requires_observation(api):
    robo = robot()
    skills = api.Skills(robo)
    target = [0.8, 0.6, 0.5]
    raised = skills.place_at("left", target, clearance=0.1)
    height = raised.data["transit_z"]
    assert len(robo.calls) == 1
    assert robo.calls[0][0] == pytest.approx([0.1, 0.2, 0.6])
    assert raised.data["next_stage"] == "translate"

    translated = skills.place_at("left", target, clearance=0.1, transit_z=height, stage="translate")
    assert len(robo.calls) == 2
    assert robo.calls[1][0] == pytest.approx([0.8, 0.6, 0.6])
    assert translated.data["next_stage"] == "descend"

    descended = skills.place_at("left", target, clearance=0.1, transit_z=height, stage="descend")
    assert len(robo.calls) == 3
    assert robo.calls[2][0] == pytest.approx(target)
    assert descended.data["next_stage"] is None
    assert descended.data["transport_complete"] is True
    assert_preserved_orientation(robo)
    for result in (raised, translated, descended):
        assert result.ok is False
        assert result.action_ok is True
        assert result.needs_verification
        assert result.data["motion_reached"] is True
        assert result.data["placement_verified"] is False
        assert result.data["transit_z"] == height
        assert result.error is None
        with pytest.raises(RuntimeError, match="needs verification"):
            result.require()
    assert not raised.data["transport_complete"]
    assert not translated.data["transport_complete"]


def test_repeated_raise_does_not_accumulate_clearance(api):
    robo = robot(position=(0.1, 0.2, 0.8))
    skills = api.Skills(robo)
    first = skills.place_at("right", [0.6, 0.7, 0.4], clearance=0.1)
    second = skills.place_at("right", [0.6, 0.7, 0.4], clearance=0.1)
    third = skills.place_at("right", [0.6, 0.7, 0.4], clearance=0.1,
                            transit_z=first.data["transit_z"])
    assert first.data["transit_z"] == second.data["transit_z"] == third.data["transit_z"] == 0.8
    assert [entry[0] for entry in robo.calls] == [[0.1, 0.2, 0.8]] * 3


def test_explicit_transit_height_is_reused_and_translate_stays_horizontal(api):
    robo = robot()
    skills = api.Skills(robo)
    raised = skills.place_at("left", [0.8, 0.6, 0.5], transit_z=0.9)
    assert raised.data["transit_z"] == 0.9
    # Measurement can be slightly above the commanded height: do not lower
    # diagonally while translating to the destination.
    robo.measured_arm.tcp_pos = (0.1, 0.2, 0.903)
    translated = skills.place_at("left", [0.8, 0.6, 0.5], transit_z=0.9, stage="translate")
    assert translated.action_ok is True
    assert robo.calls[-1][0] == [0.8, 0.6, 0.903]
    assert translated.data["transit_z"] == 0.9


def test_repeated_raise_tolerates_small_overshoot_without_lowering_or_replanning(api):
    robo = robot()
    skills = api.Skills(robo)
    first = skills.place_at("left", [0.8, 0.6, 0.5], transit_z=0.9)
    robo.measured_arm.tcp_pos = (0.1, 0.2, 0.9001)
    repeated = skills.place_at("left", [0.8, 0.6, 0.5], transit_z=first.data["transit_z"])
    assert repeated.action_ok is True
    assert repeated.data["transit_z"] == 0.9
    assert robo.calls[-1][0] == [0.1, 0.2, 0.9001]


def test_translate_refuses_an_unraised_position(api):
    robo = robot()
    result = api.Skills(robo).place_at("left", [0.8, 0.6, 0.5], transit_z=0.9, stage="translate")
    assert result.error == "transport_height_not_reached"
    assert result.action_ok is False
    assert result.data["next_stage"] is None
    assert not robo.calls


def test_descent_refuses_xy_misalignment_before_motion(api):
    robo = robot(position=(0.1, 0.2, 0.9))
    result = api.Skills(robo).place_at("left", [0.8, 0.6, 0.5], stage="descend")
    assert result.error == "transport_xy_not_aligned"
    assert result.action_ok is False
    assert not robo.calls


def test_descent_is_vertical_even_with_small_accepted_xy_error(api):
    robo = robot(position=(0.802, 0.597, 0.9))
    result = api.Skills(robo).place_at("left", [0.8, 0.6, 0.5], stage="descend")
    assert result.action_ok is True
    assert robo.calls[0][0] == [0.802, 0.597, 0.5]
    assert_preserved_orientation(robo)


def test_descent_cannot_raise_the_arm(api):
    robo = robot(position=(0.8, 0.6, 0.3))
    result = api.Skills(robo).place_at("left", [0.8, 0.6, 0.5], stage="descend")
    assert result.error == "transport_target_above_current"
    assert not robo.calls


@pytest.mark.parametrize("kwargs", [
    {"clearance": -0.01}, {"clearance": float("nan")}, {"clearance": float("inf")},
    {"transit_z": float("nan")}, {"transit_z": float("inf")},
    {"transit_z": 0.51}, {"stage": "all"}, {"stage": None},
    {"pitch": float("nan")}, {"yaw": float("inf")}, {"roll": float("-inf")},
])
def test_invalid_transport_arguments_never_move(api, kwargs):
    robo = robot()
    result = api.Skills(robo).place_at("left", [0.8, 0.6, 0.5], **kwargs)
    assert result.error == "invalid_transport"
    assert result.action_ok is False
    assert not robo.calls


@pytest.mark.parametrize("xyz", [[0.1, float("nan"), 0.5], [0.1, 0.2, float("inf")], [0.1, 0.2]])
def test_invalid_target_never_moves(api, xyz):
    robo = robot()
    result = api.Skills(robo).place_at("left", xyz)
    assert result.error == "invalid_transport"
    assert not robo.calls


def test_raise_refuses_to_lower_from_current_height(api):
    robo = robot(position=(0.1, 0.2, 0.9))
    result = api.Skills(robo).place_at("left", [0.8, 0.6, 0.5], transit_z=0.8)
    assert result.error == "invalid_transport"
    assert not robo.calls


@pytest.mark.parametrize("kwargs", [{"pitch": 90.0}, {"yaw": 50.0}, {"roll": 0.0}])
def test_transport_rejects_combined_rotation_before_any_motion(api, kwargs):
    robo = robot()
    result = api.Skills(robo).place_at("right", [0.8, 0.6, 0.5], **kwargs)
    assert result.error == "transport_orientation_change"
    assert "separate goto" in result.evidence
    assert not robo.calls


def test_explicit_unchanged_orientation_remains_compatible(api):
    robo = robot()
    result = api.Skills(robo).place_at("right", [0.8, 0.6, 0.5], pitch=17, yaw=317, roll=26)
    assert result.action_ok is True
    assert_preserved_orientation(robo)


def test_place_on_uses_support_height_without_its_grasp_orientation(api):
    robo = robot()
    support = {"center_xyz": [0.8, 0.6, 0.4], "top_z": 0.5, "grasp_yaw": 123.0}
    result = api.Skills(robo).place_on("right", support, clearance=0.02, approach_clearance=0.08)
    assert result.primitive == "place_on" and result.action_ok is True
    assert result.data["stage"] == "raise"
    assert result.data["target_xyz"] == pytest.approx([0.8, 0.6, 0.52])
    assert result.data["transit_z"] == pytest.approx(0.6)
    assert len(robo.calls) == 1
    assert robo.calls[0][0] == pytest.approx([0.1, 0.2, 0.6])
    assert_preserved_orientation(robo)


@pytest.mark.parametrize("kwargs", [
    {"clearance": -0.1}, {"clearance": float("nan")},
    {"approach_clearance": -0.1}, {"approach_clearance": float("inf")},
])
def test_place_on_invalid_offsets_are_rejected_before_motion(api, kwargs):
    robo = robot()
    support = {"center_xyz": [0.8, 0.6, 0.4], "top_z": 0.5}
    result = api.Skills(robo).place_on("left", support, **kwargs)
    assert result.error == "bad_support"
    assert not robo.calls


@pytest.mark.parametrize("support", [
    {}, {"center_xyz": [0.1, 0.2, 0.3]},
    {"center_xyz": [0.1, float("nan"), 0.3], "top_z": 0.4},
    {"center_xyz": [0.1, 0.2, 0.3], "top_z": float("inf")},
])
def test_invalid_support_is_rejected_before_motion(api, support):
    robo = robot()
    result = api.Skills(robo).place_on("left", support)
    assert result.error == "bad_support"
    assert not robo.calls


@pytest.mark.parametrize("reply,error", [
    ({"reached": False, "ik_error": "unreachable"}, "unreachable"),
    ({"reached": True, "partial": True}, "partial_motion"),
    ({"reached": True, "blocked": True}, "not_reached"),
])
def test_failed_or_partial_stage_never_advances(api, reply, error):
    robo = robot()
    robo.reply = reply
    result = api.Skills(robo).place_at("left", [0.8, 0.6, 0.5])
    assert result.ok is False and result.action_ok is False
    assert result.status == "failed"
    assert result.data["next_stage"] == "raise"
    assert result.data["motion_reached"] is False
    assert result.data["transport_complete"] is False
    assert result.error == error
    assert len(robo.calls) == 1


def test_goto_and_lift_do_not_report_partial_motion_as_success(api):
    robo = robot()
    robo.reply = {"reached": True, "partial": True}
    skills = api.Skills(robo)
    for result in (skills.goto("left", [0.3, 0.4, 0.5]), skills.lift("left")):
        assert not result.ok
        assert result.status == "failed"
        assert result.data["partial"] is True
        assert result.error == "partial_motion"


def test_goto_exposes_tracking_stop_reason_without_unwrapping_raw(api):
    robo = robot()
    robo.reply = {"reached": False, "blocked": True, "partial": True,
                  "stop_reason": "tracking_stalled", "note": "lower-priority planner note"}
    result = api.Skills(robo).goto("left", [0.3, 0.4, 0.5])
    assert result.observation == "tracking_stalled"
    assert result.data["stop_reason"] == "tracking_stalled"
    assert result.data["blocked"] is True


def test_missing_final_pose_returns_a_failed_result_without_inventing_a_position(api):
    robo = robot()
    robo.reply = {"reached": False, "blocked": True, "partial": True, "final_xyz": None,
                  "dist_to_target_m": None, "orientation_error_deg": None,
                  "stop_reason": "tracking_feedback_unavailable"}
    result = api.Skills(robo).place_at("left", [0.8, 0.6, 0.5])
    assert result.status == "failed" and result.action_ok is False
    assert result.data["next_stage"] == "raise"
    assert result.data["motion"]["data"]["final_xyz"] is None
    assert result.observation == "tracking_feedback_unavailable"
    assert "unavailable" in result.evidence


def test_native_robot_and_skills_keep_a_commanded_grasp_across_transport_stages(api, tmp_path):
    from XPolicyLab.policy.SlimRoboHarness.runtime.hosts.robodojo_native import NativeBackend, NativeToolkit
    from XPolicyLab.policy.SlimRoboHarness.runtime.robodojo import RobodojoRobot

    # Reuse the synthetic action/observation fixture without importing any task
    # layouts, simulator resources, or dataset trajectories.
    fixture_path = Path(__file__).with_name("test_command_gripper_feedback.py")
    spec = importlib.util.spec_from_file_location("_transport_gripper_environment", fixture_path)
    assert spec is not None and spec.loader is not None
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    env = fixture.GripperEnvironment()
    toolkit = NativeToolkit(env, None, tmp_path)
    toolkit.configure_gripper_feedback("command_target")
    toolkit.configure_motion_safety()
    robo = RobodojoRobot(NativeBackend(toolkit))
    skills = api.Skills(robo)
    other_joints = list(robo.state().left.joints)
    orientation = (robo.state().right.pitch, robo.state().right.yaw, robo.state().right.roll)

    closed = skills.close("right")
    assert closed.needs_verification and closed.data["holding"] is None
    lifted = skills.lift("right", dz=0.03)
    assert lifted.ok, lifted
    target = list(robo.state().right.tcp_pos)
    target[0] -= 0.02
    target[2] -= 0.02
    raised = skills.place_at("right", target, clearance=0.04)
    height = raised.data["transit_z"]
    translated = skills.place_at("right", target, clearance=0.04, transit_z=height, stage="translate")
    descended = skills.place_at("right", target, clearance=0.04, transit_z=height, stage="descend")

    for result in (raised, translated, descended):
        assert result.action_ok is True, result
        assert result.needs_verification and not result.ok
        assert not result.data["placement_verified"]
    assert descended.data["transport_complete"] and descended.data["next_stage"] is None
    assert env.actions
    for action in env.actions:
        assert action["right_ee_joint_state"] == [0.0]
        assert action["left_ee_joint_state"] == [1.0]
        assert action["left_arm_joint_state"] == other_joints
    assert robo.state().right.gripper_feedback_source == "command_target"
    assert robo.state().left.joints == tuple(other_joints)
    final_orientation = (robo.state().right.pitch, robo.state().right.yaw, robo.state().right.roll)
    assert final_orientation == pytest.approx(orientation, abs=1.0)
