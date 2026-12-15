"""The preview must not send a partially withdrawn hand back to opening in place."""

from dataclasses import replace

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.robodojo_xpl_rgb import _PrecisionGrasp, _Withdrawal

from . import test_transport_preview
from .test_scene_memory import call, close

station = test_transport_preview.station


def _release(rig, arm):
    """Reproduce the recorded opening, measured backoff and loaded clearance."""
    robot = rig[0]
    assert robot.set_gripper(arm, robot.OPEN, gap_mm=74.5).opening == pytest.approx(.875)
    ledger = robot._ledger
    ledger.memory.declare(["part"])
    ledger.memory.sync_plan(dict(next_id=1, milestones=[
        dict(id=1, status="active", target="place", refs=["O1"])
    ]))
    close(ledger, arm=arm, mid=1, name="O1")
    call(ledger, "grip", dict(arm=arm, gripper=-1),
         dict(step=2, arms={arm: dict(opening=.875)}), n=2)
    robot._grasp_checks[arm] = _PrecisionGrasp(opening_target=.875)
    robot._precision_release_arms.add(arm)
    wrist = robot.state().arm(arm)
    axes = kin.rot_from_quat(wrist.eef_quat)
    origin = replace(wrist, tcp_pos=tuple(wrist.tcp_pos + .04782 * axes[:, 0]))
    robot._withdrawals[arm] = _Withdrawal(
        origin, near_face=-.1125, previous=(wrist.tcp_pos, axes)
    )
    other = "right" if arm == "left" else "left"

    def request(delta):
        point = (wrist.tcp_pos + axes @ delta).tolist()
        return {arm: dict(xyz=point, path="line", gripper=robot.KEEP), other: dict(hold=True)}

    return request


@pytest.mark.parametrize("arm", ["left", "right"])
def test_preview_reports_the_same_measured_shortfall_as_opening(station, arm):
    robot, _, env = station
    move = _release(station, arm)
    before = env.step_count
    progress = robot._withdrawals[arm]
    lateral = move([0., .06, 0.])
    preview = robot.preview_both(**lateral)
    routes = robot.preview_routes([[lateral], [move([0., -.04, .02])]])
    assert not preview["feasible"] and routes["next_move"] is None
    reason = preview["reason"]
    assert "47.82 mm" in reason and ">127.50 mm" in reason
    assert "robo.KEEP" in reason and "finish the release in place" not in reason
    assert all(row["reason"] == reason for row in routes["routes"])
    assert robot._withdrawals[arm] is progress and not robot._ledger.motion_pause
    with pytest.raises(ContactEvidenceRequired) as exc:
        robot.set_gripper(arm, robot.OPEN)
    assert str(exc.value) == reason
    assert env.step_count == before


@pytest.mark.parametrize("case", ["absent", "no_face", "no_motion", "pending"])
def test_no_measured_exit_keeps_partial_release_advice(station, case):
    robot, _, env = station
    move = _release(station, "left")
    before = env.step_count
    if case == "absent":
        robot._withdrawals.clear()
    elif case == "no_face":
        robot._withdrawals["left"].near_face = None
    elif case == "no_motion":
        robot._withdrawals["left"] = _Withdrawal(robot.state().left, near_face=-.1125)
    else:
        robot._pending_open["left"] = .875
    result = robot.preview_both(**move([0., .04, 0.]))
    assert not result["feasible"] and "finish the release in place" in result["reason"]
    assert "47.82" not in result["reason"] and env.step_count == before


def test_projected_progress_never_changes_live_backoff(station):
    robot, _, env = station
    move = _release(station, "right")
    before = env.step_count
    progress = robot._withdrawals["right"]
    first, second = move([-.02, 0., 0.]), move([-.085, 0., 0.])
    path = robot._guard_entry_route([first, second], preview=True)
    assert all("_entry_refusal" not in point["right"] for point in path)
    assert robot._withdrawals["right"] is progress
    lateral = robot.preview_both(**move([0., .04, 0.]))
    assert "47.82 mm" in lateral["reason"] and env.step_count == before
    assert np.isclose(progress._backoff(progress.previous[0]), .04782)
