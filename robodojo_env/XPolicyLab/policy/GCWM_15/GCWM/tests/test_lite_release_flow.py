"""Exercise Lite release sequences with the native kinematics and collision backend."""

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired, ToolError
from GCWM.arms import ArmToolkit
from GCWM.gripper import OVERTRAVEL_MM, STROKE_MM
from GCWM.hosts import robodojo_kinematics as kin

from . import test_flat_release, test_robodojo_colour
from .test_lite_retention import _loss
from .test_release_preview import _both_previews, _open
from .test_robodojo_colour import _insertion_views, _measured_insert_case, _seat_for_release
from .test_withdrawal import _retreat, _stage

placement = test_flat_release.placement
world = test_robodojo_colour.world


def _trial(world, tmp_path, *, paired=True, clear=True):
    case = _measured_insert_case(world, tmp_path, paired=paired)
    robot = case[0]
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    retreat = _stage(case, clear=clear)
    assert "right" in robot._release_supports
    assert 0 < robot.state().right.gripper < .97
    return robot, retreat


@pytest.mark.parametrize("paired,retreat_first", [(False, False), (True, True)])
def test_lite_insert_trial_release_and_clear_in_either_order(
    world, tmp_path, paired, retreat_first
):
    robot, retreat = _trial(world, tmp_path, paired=paired)
    scene = world[0]
    origin = robot.state().right.tcp_pos
    opening = _open(robot)
    route = [retreat, opening] if retreat_first else [opening, retreat]
    # When opening first, plan the retreat from the actual post-release endpoint.
    for index, move in enumerate(route):
        start = scene.step_count
        candidates = [route] if retreat_first and not index else [[move]]
        plan = robot.preview_routes(candidates)
        assert plan["selected_index"] == 0, plan["routes"][0].get("reason")
        assert scene.step_count == start
        result = robot.move_both(**plan["next_move"])
        assert result.reached and result.steps_used > 0
    wrist = robot.state().right
    assert wrist.gripper == pytest.approx(1.)
    assert wrist.tcp_pos[2] - origin[2] == pytest.approx(.041, abs=.002)
    assert "right" not in robot._release_supports
    assert "right" not in robot._loaded_arms()


@pytest.mark.parametrize("state", ["unmarked", "tip_cleanup", "short_exit", "late_clear"])
def test_lite_can_finish_opening_without_another_picture(world, tmp_path, state):
    robot, retreat = _trial(world, tmp_path, clear=state not in {"tip_cleanup", "late_clear"})
    if state == "unmarked":
        robot.contact_check("right", "release")
    elif state == "tip_cleanup":
        # A partially opened hand no longer has the original tip registration.
        robot.held_tip("right", clear=True)
        robot.clear_payload("right")
        assert "right" not in robot._slipped_grasps
        assert "right" in robot._withdrawals
    elif state == "late_clear":
        origin = robot.state().right.tcp_pos
        assert robot.move_both(**retreat).reached
        robot.clear_payload("right")
        assert robot.state().right.tcp_pos[2] - origin[2] > .04
    else:
        assert robot.move_both(**_retreat(robot, .008)).reached
        assert "right" in robot._release_supports
    before = robot.state().right
    start = world[0].step_count
    _both_previews(robot, _open(robot), True)
    assert world[0].step_count == start
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images=False, feedback="pure")
    result = tools.execute_tool("python", {"code": "robo.set_gripper('right', robo.OPEN)"}).result
    assert not result.get("motion_pause"), result
    assert world[0].step_count > start
    assert robot.state().right.gripper == pytest.approx(1.)
    assert robot.state().right.tcp_pos == pytest.approx(before.tcp_pos)


@pytest.mark.parametrize("start,trial,command_mm", [(.396, .413, 25), (.544, .606, 46)])
def test_lite_small_trial_cleanup_does_not_force_a_tip_remeasurement(
    world, tmp_path, start, trial, command_mm
):
    scene = world[0]
    observe = scene.get_obs

    def feedback():
        obs = observe()
        joint = obs["state"]["right_ee_joint_state"]
        joint[0] = max(joint[0], start)
        if abs(joint[0] - (command_mm + OVERTRAVEL_MM) / STROKE_MM) < .001:
            joint[0] = trial
        return dict(obs, additional_info={"custom_benchmark": {"benchmark_id": "custom10"}})

    scene.get_obs = feedback
    case = _measured_insert_case(world, tmp_path, paired=False)
    robot = case[0]
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    _seat_for_release(case)
    aside = np.subtract(robot.state().left.tcp_pos, [.035, .035, 0])
    assert robot.move_to(aside, arm="left", path="line").reached
    robot.payload("right", [.053, .043, .043], [.021, 0, 0])
    assert robot.state().right.gripper == pytest.approx(start)
    assert robot.set_gripper("right", robot.OPEN, gap_mm=command_mm).opening == pytest.approx(trial)
    robot.clear_payload("right")
    robot.held_tip("right", clear=True)
    # A small gap change cannot prove separation or authorize movement.
    if trial - start < .03:
        assert "right" not in robot._withdrawals
        assert not robot.preview_both(**_retreat(robot, .06))["feasible"]
    before = scene.step_count
    _both_previews(robot, _open(robot), True)
    assert scene.step_count == before
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)
    assert robot.move_both(**_retreat(robot, .06)).reached


def test_lite_prior_support_marks_can_expire_while_other_hand_moves(placement):
    robot, scene, marks = placement
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    evidence = marks()
    assert robot.contact_check("right", "release", **evidence)["status"] == "ready"
    assert robot.set_gripper("right", robot.OPEN, opening=.55).opening == pytest.approx(.55)
    assert robot.move_to(np.add(robot.state().left.tcp_pos, [0, 0, .01]), arm="left").reached
    assert robot.state().step > evidence["step"]
    start = scene.step_count
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)
    assert scene.step_count > start


def test_lite_incomplete_optional_contact_marks_do_not_cancel_a_release(world, tmp_path):
    robot, _ = _trial(world, tmp_path)
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images=False, feedback="pure")
    start = world[0].step_count
    code = """
check = robo.contact_check("right", "release", step=robo.state().step,
                           camera="cam_head", edges={"first": [120, 240]})
assert check["status"] == "uncertain" and not check["contact_verified"]
robo.set_gripper("right", robo.OPEN)
"""
    reply = tools.execute_tool("python", {"code": code}).result
    assert not reply.get("motion_pause"), reply
    assert world[0].step_count > start
    assert robot.state().right.gripper == pytest.approx(1.)


@pytest.mark.parametrize("opening,tip_first", [(.995, False), (.995, True), (1., False)])
def test_lite_completed_release_cleanup_is_idempotent(world, tmp_path, monkeypatch, opening, tip_first):
    robot, retreat = _trial(world, tmp_path, paired=False, clear=False)
    scene = world[0]
    observe = scene.get_obs

    def feedback():
        obs = observe()
        joint = obs["state"]["right_ee_joint_state"]
        joint[0] = min(joint[0], opening)
        return dict(obs, additional_info={"custom_benchmark": {"benchmark_id": "custom10"}})

    monkeypatch.setattr(scene, "get_obs", feedback)
    result = robot.set_gripper("right", robot.OPEN)
    assert result.opening == pytest.approx(opening) and result.holding is False
    before = scene.step_count
    if tip_first:
        robot.held_tip("right", clear=True)
    robot.clear_payload("right")
    step = robot.state().step
    for _ in range(2):
        assert robot.held_tip("right", clear=True)["status"] == "cleared"
        review = robot.contact_check("right", "release", step=step, camera="cam_head",
                                     edges={"tip": (123, 245), "entry": (123, 245)})
        assert review["status"] == "uncertain" and not review["contact_verified"]
        assert "right" not in robot._loaded_arms()
    _both_previews(robot, retreat, True)
    retreat["right"]["gripper"] = robot.OPEN
    _both_previews(robot, retreat, True)
    assert scene.step_count == before
    assert robot.move_both(**retreat).reached


def test_lite_cleanup_after_measured_exit_does_not_rearm_support(world, tmp_path):
    robot, retreat = _trial(world, tmp_path)
    assert robot.move_both(**retreat).reached
    assert robot.state().right.gripper < .97
    robot.held_tip("right", clear=True)
    review = robot.contact_check("right", "release", step=robot.state().step, edges={})
    assert not review["contact_verified"] and "right" not in robot._loaded_arms()
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_lite_cleanup_does_not_reuse_an_opening_after_a_new_grasp(placement, arm):
    robot, scene, _ = placement
    robot._lite_mode = True
    assert robot.set_gripper(arm, robot.OPEN).opening == pytest.approx(1.)
    robot.held_tip(arm, clear=True)
    assert arm not in robot._slipped_grasps
    robot.set_gripper(arm, robot.CLOSE)
    robot.held_tip(arm, clear=True)
    assert arm in robot._slipped_grasps
    start = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        robot.contact_check(arm, "release", step=robot.state().step, edges={})
    assert scene.step_count == start


def test_lite_closed_finger_push_then_withdraw_and_open(world, tmp_path, monkeypatch):
    scene = world[0]
    observe = scene.get_obs

    def mechanical_stop():
        obs = observe()
        obs["additional_info"] = {"custom_benchmark": {"benchmark_id": "custom10"}}
        joint = obs["state"]["right_ee_joint_state"]
        joint[0] = max(joint[0], OVERTRAVEL_MM / STROKE_MM)
        return obs

    monkeypatch.setattr(scene, "get_obs", mechanical_stop)
    case = _measured_insert_case(world, tmp_path, paired=False, register=False)
    robot, _, _, tips, entries, args = case
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    tips["first"] = np.subtract(robot.state().right.tcp_pos, [0., 0., .016])
    entries["first"] = tips["first"] - [0., 0., .024]
    views = _insertion_views(robot, tips, entries)["first"]
    marks = {camera: pair[0] for camera, pair in views.items()}
    assert robot.held_tip("right", marks, step=args["step"])["status"] == "measured"
    stroke = dict(args, target=entries["first"], tolerance=.008, views=views)
    assert robot.insert(**stroke, preview=True)["feasible"]
    assert robot.insert(**stroke)["reached"]
    start = robot.state().right
    assert robot.move_both(**_retreat(robot, .008)).reached
    assert robot.state().right.tcp_pos[2] > start.tcp_pos[2] + .006
    assert robot.state().right.gripper == pytest.approx(start.gripper)
    _both_previews(robot, _open(robot), True)
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def test_lite_final_open_still_checks_finger_sweep(world, tmp_path):
    robot, _ = _trial(world, tmp_path)
    wrist = robot.state().right
    # Only the outer part of the opening stroke intersects the obstacle.
    offset = kin.rot_from_quat(wrist.eef_quat) @ [.151 - kin.TCP_OFFSET, .049, 0.]
    robot.protect("wall", wrist.tcp_pos + offset, [.002] * 3, margin=0.)
    start = world[0].step_count
    preview = robot.preview_both(**_open(robot))
    assert not preview["feasible"] and "wall" in preview["reason"], preview
    with pytest.raises(ToolError, match="wall"):
        robot.set_gripper("right", robot.OPEN)
    assert world[0].step_count == start
    assert robot.state().right == wrist
    robot.unprotect("wall")
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def test_lite_measured_collapse_is_not_a_trial_release(tmp_path):
    robot, scene = _loss(tmp_path)
    robot.clear_payload("right")
    before = scene.step_count
    assert not robot.preview_both(**_open(robot))["feasible"]
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == before


def test_lite_uncommanded_narrowing_during_retreat_blocks_next_open(
    world, tmp_path, monkeypatch
):
    robot, retreat = _trial(world, tmp_path)
    scene = world[0]
    baseline = robot.state().right.gripper
    start = scene.step_count
    observe = scene.get_obs

    def measured_observation():
        obs = observe()
        obs["additional_info"] = {"custom_benchmark": {"benchmark_id": "custom10"}}
        if scene.step_count > start:
            obs["state"]["right_ee_joint_state"][0] = baseline - .10
        return obs

    monkeypatch.setattr(scene, "get_obs", measured_observation)
    assert robot.preview_both(**retreat)["feasible"]
    robot.move_both(**retreat)
    assert scene.step_count > start
    assert robot.state().right.gripper == pytest.approx(baseline - .10)
    before = scene.step_count
    assert not robot.preview_both(**_open(robot))["feasible"]
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == before
