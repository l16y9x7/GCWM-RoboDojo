"""A failed pickup must not consume the next approach's visual inspection."""

from copy import deepcopy

import pytest

from GCWM.gripper import OVERTRAVEL_MM, STROKE_MM, opening_for_gap

from .test_lite_grasp_phase import _setup


def _close_then_drop(robot, scene, arm):
    assert robot.set_gripper(arm, robot.CLOSE).holding
    scene.span = OVERTRAVEL_MM / STROKE_MM
    assert robot.wait(3)["grasp_alerts"][arm]["kind"] == "gap_collapse"


@pytest.mark.parametrize("arm,sign", [("left", -1), ("right", 1)])
def test_new_sized_pick_uses_current_pad_report_after_collapse(tmp_path, arm, sign):
    robot, scene, marks = _setup(tmp_path, arm)
    _close_then_drop(robot, scene, arm)
    assert robot.grasp_check(arm, **marks())["status"] == "post_close"
    # Reposition with the fingers closed and empty before the next pickup.
    assert robot.move_to(
        arm=arm,
        xyz=[sign * 0.25, -0.24, 0.88],
        pitch=30,
        yaw=sign * 65,
        roll=0,
        gripper=robot.OPEN,
        entry_gap_mm=30,
    ).reached
    assert robot.move_to(
        arm=arm,
        xyz=[sign * 0.29, -0.25, 0.90],
        pitch=25,
        yaw=sign * 65,
        roll=0,
        gripper=robot.CLOSE,
    ).reached
    other = "left" if arm == "right" else "right"
    pre = dict(
        xyz=[sign * 0.203, -0.244, 0.89],
        pitch=58,
        yaw=sign * 46,
        roll=0,
        gripper=robot.OPEN,
        entry_gap_mm=35,
    )
    entry = dict(xyz=[sign * 0.1985, -0.2464, 0.785], path="line")
    for spec in (pre, entry):
        assert robot.move_both(**{arm: spec, other: dict(hold=True)}).reached
    assert robot.state().arm(arm).gripper == pytest.approx(opening_for_gap(35))
    before = scene.step_count
    held = deepcopy(robot._ledger.memory._holds[arm])
    stale = dict(marks(), step=robot.state().step - 1)
    assert "current" in robot.grasp_check(arm, **stale)["grasp_warnings"][arm]
    view = marks()
    result = robot.grasp_check(arm, **view)
    assert result["basis"] == "visual" and result["status"] == "needs_review"
    assert not result["ready"] and robot._grasp_checks[arm].evidence_epoch is None
    evidence = robot._ledger.records[-1].kwargs
    assert evidence["pads"] == list(view["pads"]) and evidence["depth"] == view["depth"]
    assert scene.step_count == before and robot._ledger.memory._holds[arm] == held
    # The review itself neither proves retention nor blocks the next attempt.
    scene.span = opening_for_gap(18)
    assert robot.set_gripper(arm, robot.CLOSE).holding
    assert robot._ledger.memory._holds[arm]["cycle"] > held["cycle"]
    assert robot.grasp_check(arm, **marks())["status"] == "post_close"


def test_partial_release_after_loss_without_new_approach_stays_post_close(tmp_path):
    robot, scene, marks = _setup(tmp_path)
    assert robot.move_to(arm="right", xyz=[0.25, -0.15, 0.94], pitch=90, yaw=0, roll=0).reached
    _close_then_drop(robot, scene, "right")
    assert robot.set_gripper("right", robot.OPEN, gap_mm=35).steps_used
    assert robot.grasp_check("right", **marks())["status"] == "post_close"


def test_moving_partial_release_without_loss_stays_post_close(tmp_path):
    robot, scene, marks = _setup(tmp_path)
    assert robot.set_gripper("right", robot.CLOSE).holding
    assert robot.move_to(
        arm="right",
        xyz=[0.25, -0.15, 0.94],
        pitch=90,
        yaw=0,
        roll=0,
        gripper=robot.OPEN,
        entry_gap_mm=35,
    ).reached
    report = robot.grasp_check("right", **marks())
    assert report["status"] == "post_close" and report["phase"] == "releasing"
