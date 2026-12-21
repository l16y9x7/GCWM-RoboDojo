"""Lite can restate the measured wrist pose when opening in place."""

from dataclasses import replace

import numpy as np
import pytest

from GCWM.gripper import opening_for_gap
from GCWM.hosts import robodojo_kinematics as kin

from . import test_flat_release
from .test_lite_retention import _loss

placement = test_flat_release.placement


def _pose(wrist):
    return dict(xyz=wrist.tcp_pos, pitch=wrist.pitch, yaw=wrist.yaw, roll=wrist.roll,
                path="line", position_tol_mm=2)


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("marked", [True, False])
@pytest.mark.parametrize("paired", [True, False])
def test_lite_stationary_open_matches_gripper_only(placement, arm, marked, paired):
    robot, scene, marks = placement
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    scene.grip[arm] = .3
    robot.wait(1)
    wrist = robot.state().arm(arm)
    if marked:
        report = robot.contact_check(arm, "release", **marks(centre=wrist.tcp_pos))
        assert report["status"] == "ready"
    else:
        assert robot.contact_check(arm, "release")["status"] == "uncertain"
    start = scene.step_count
    spec = dict(gripper=robot.OPEN, gap_mm=72)
    move = {a: spec if a == arm else {"hold": True} for a in robot.ARMS}
    assert robot.preview_both(**move)["feasible"]
    spec.update(_pose(wrist))
    check = robot.preview_both(**move)
    assert check["feasible"] and check["predicted_reached"]
    route = robot.preview_routes([[move]])
    assert route["selected_index"] == 0 and route["next_move"] == move
    assert scene.step_count == start
    result = robot.move_both(**move) if paired else robot.move_to(arm=arm, **spec)
    assert result.reached and result.steps_used > 0
    robot.wait(4)
    after = robot.state().arm(arm)
    assert after.gripper == pytest.approx(opening_for_gap(72, field="gap_mm"))
    assert after.tcp_pos == pytest.approx(wrist.tcp_pos)
    assert arm not in robot._positioned
    assert robot.set_gripper(arm, robot.OPEN).opening == pytest.approx(1.)


def test_lite_explicit_partial_open_preserves_withdrawal(placement):
    robot, _, marks = placement
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    robot.contact_check("right", "release", **marks())
    move = dict(gripper=robot.OPEN, xyz=robot.state().right.tcp_pos, opening=.55)
    assert robot.move_both(left=dict(hold=True), right=move).reached
    assert robot._withdrawals["right"].origin == robot.state().right
    assert robot._grasp_checks["right"].releasing
    assert not robot._grasp_checks["right"].at_approach


@pytest.mark.parametrize("change", ["position", "pitch", "roll", "yaw", "handoff"])
def test_lite_stationary_open_excludes_motion_and_handoff(placement, change):
    robot, scene, marks = placement
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    robot.contact_check("right", "release", **marks())
    wrist = robot.state().right
    spec = dict(gripper=robot.OPEN, **_pose(wrist))
    if change == "position":
        spec["xyz"] = np.add(wrist.tcp_pos, [0, 0, .0003])
    elif change == "handoff":
        robot._handoff_contact = ("right", robot.state().step)
    else:
        spec[change] += .5
    move = dict(left=dict(hold=True), right=spec)
    assert not robot._plain_open("right", spec, move)
    assert robot.preview_both(**move)["feasible"]
    assert scene.step_count == 0
    assert robot.move_both(**move).reached
    assert scene.step_count > 0


def test_lite_future_return_to_start_is_not_stationary_open(placement):
    robot, scene, marks = placement
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    robot.contact_check("right", "release", **marks())
    wrist = robot.state().right
    first = dict(left=dict(hold=True), right=dict(xyz=np.add(wrist.tcp_pos, [0, 0, .02])))
    back = dict(left=dict(hold=True), right=dict(gripper=robot.OPEN, **_pose(wrist)))
    route = robot.preview_routes([[first, back]])
    assert route["selected_index"] == 0 and route["routes"][0]["predicted_reached"]
    assert not robot._plain_open("right", back["right"], back, live=False)
    assert scene.step_count == 0


def test_lite_sized_pregrasp_without_marks_is_advisory(placement):
    robot, scene, _ = placement
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    wrist = robot.state().right
    spec = dict(gripper=robot.OPEN, gap_mm=56, **_pose(wrist))
    move = dict(left=dict(hold=True), right=spec)
    plan = robot.preview_both(**move)
    assert plan["feasible"] and "pad fit" in plan["grasp_warnings"]["right"].lower()
    assert scene.step_count == 0
    assert robot.move_both(**move).reached and scene.step_count > 0
    assert robot.state().right.tcp_pos == pytest.approx(wrist.tcp_pos)


@pytest.mark.parametrize("pitch", [89.1, -89.1])
def test_lite_stationary_open_checks_rotation_at_vertical(placement, pitch):
    robot, _, marks = placement
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    robot.contact_check("right", "release", **marks())
    state = robot.state()
    actual = kin.orientation(pitch, 0., 180.)
    angles = [round(a, 2) for a in kin.angles(actual)]
    assert kin.rotation_error(actual, kin.orientation(*angles)) > 1.
    wrist = replace(state.right, pitch=angles[0], yaw=angles[1], roll=angles[2],
                    eef_quat=tuple(kin.quat_wxyz(actual)))
    robot._last_state = replace(state, right=wrist)
    same = dict(xyz=wrist.tcp_pos, gripper=robot.OPEN)
    assert robot._plain_open("right", same, {})
    assert not robot._plain_open("right", {**same, **_pose(wrist)}, {})


def test_lite_stationary_open_keeps_collision_and_narrowing_guards(placement):
    robot, scene, _ = placement
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    wrist = robot.state().right
    move = dict(left=dict(hold=True), right=dict(gripper=robot.OPEN, **_pose(wrist)))
    offset = kin.rot_from_quat(wrist.eef_quat) @ [.151 - kin.TCP_OFFSET, .049, 0.]
    robot.protect("wall", wrist.tcp_pos + offset, [.002] * 3, margin=0.)
    assert "wall" in robot.preview_both(**move)["reason"]
    assert robot.move_both(**move).blocked
    robot.unprotect("wall")
    move["right"]["opening"] = .2
    assert robot.preview_both(**move)["feasible"]
    assert scene.step_count == 0
    assert robot.move_both(**move).reached and scene.step_count > 0


def test_lite_stationary_open_preserves_detected_loss(tmp_path):
    robot, scene = _loss(tmp_path)
    robot.clear_payload("right")
    start = scene.step_count
    move = dict(left=dict(hold=True), right=dict(gripper=robot.OPEN, **_pose(robot.state().right)))
    assert robot.preview_both(**move)["feasible"]
    assert "right" in robot._disputed_holds
    assert scene.step_count == start
    assert robot.move_both(**move).reached and scene.step_count > start
