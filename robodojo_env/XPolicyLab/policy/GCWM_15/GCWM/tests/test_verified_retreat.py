"""Withdrawal clearance and waypoint accuracy are separate, measured outcomes."""

from types import SimpleNamespace

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired, GraspEvidenceRequired, MotionPaused
from GCWM.gripper import OVERTRAVEL_MM, STROKE_MM
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot, _Withdrawal

from .test_robodojo_colour import paired_insert, world  # noqa: F401
from .test_scene_graph import graph, partial  # noqa: F401
from .test_scene_memory import call
from .test_withdrawal import _retreat, _stage


def _lagged_exit(case, monkeypatch, *, direct=False, travel=.041, ratio=.96, tol=1.5):
    robot, _, scene, *_ = case
    move = _stage(case, travel=travel)
    move["right"].update(position_tol_mm=tol, angle_tol_deg=1)
    start = np.array(scene.joints["right"])
    step = scene.step

    def lag(action):
        joints = start + ratio * (action["right_arm_joint_state"] - start)
        return step({**action, "right_arm_joint_state": joints})

    with monkeypatch.context() as patch:
        patch.setattr(scene, "step", lag)
        robot._ledger.set_context(cell=1)
        if direct:
            return robot.move_to(arm="right", **move["right"])
        return robot.move_both(**move)


@pytest.mark.parametrize("direct", [False, True])
def test_measured_clearance_survives_position_miss(paired_insert, monkeypatch, graph, direct):
    robot = paired_insert[0]
    result = _lagged_exit(paired_insert, monkeypatch, direct=direct)
    assert not result.reached and not result.blocked
    record = robot._ledger.records[-1]
    assert record.summary["reached"] is False
    assert record.summary["verified_exits"] == ["right"]
    assert robot._ledger.motion_pause["action"] == record.tool
    with pytest.raises(MotionPaused):
        robot.set_gripper("right", robot.OPEN)
    robot._ledger.set_context()
    # Replay the same completed call on an identified object in a release cycle.
    partial(graph)
    call(graph, record.tool, record.kwargs, record.summary, n=record.env_steps)
    assert graph.memory.read("O1")["operations"][-1]["status"] == "withdrawn"
    assert "holds/right" not in graph.memory.read("O1")["facts"]
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize("blocked", [False, True])
def test_uncleared_or_blocked_exit_keeps_release_guard(paired_insert, monkeypatch, blocked):
    robot, _, scene, *_ = paired_insert
    opts = dict(ratio=.945) if blocked else dict(travel=.0208, tol=.6)
    result = _lagged_exit(paired_insert, monkeypatch, **opts)
    assert not result.reached and bool(result.blocked) == blocked
    assert "verified_exits" not in robot._ledger.records[-1].summary
    robot._ledger.set_context()
    start = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == start
    if not blocked:
        # The measured short segment can contribute to a later clean exit.
        assert robot.move_both(**_retreat(robot, .020)).reached
        assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize("case", [
    "clean", "unknown", "missing_pose", "missing_gap", "collision", "slip", "truncated",
    "large_error", "angular_error", "opening_changed", "push",
])
def test_only_verified_position_miss_can_end_release(case):
    robot = RobodojoOfficialColourRobot(SimpleNamespace())
    robot._joint_feedback = True
    opening = OVERTRAVEL_MM / STROKE_MM if case == "push" else .6
    axis = np.array([0., 0., -1.]) if case == "push" else None
    origin = SimpleNamespace(tcp_pos=(0., 0., .9), eef_quat=kin.quat_wxyz(kin.orientation(90, 0, 0)),
                             gripper=opening)
    robot._withdrawals["left"] = _Withdrawal(origin, near_face=0., push_axis=axis)
    robot._precision_release_arms.add("left")
    rotation = kin.orientation(89.3 if case == "angular_error" else 90, 0, 0)
    wrist = SimpleNamespace(tcp_pos=(0., 0., .928 if case == "large_error" else .937),
                            eef_quat=kin.quat_wxyz(rotation),
                            gripper=opening + (.05 if case == "opening_changed" else 0.))
    robot._last_state = SimpleNamespace(arm=lambda _: wrist)
    spec = dict(xyz=[0., 0., .94], path="line", gripper=0, position_tol_mm=2., angle_tol_deg=.5)
    feedback = dict(tcp_xyz=list(wrist.tcp_pos), opening=wrist.gripper)
    if case == "missing_pose":
        del feedback["tcp_xyz"]
    if case == "missing_gap":
        del feedback["opening"]
    summary = dict(step=2, steps_used=4, reached=None if case == "unknown" else False,
                   arms={"left": feedback}, collision=case == "collision", truncated=case == "truncated",
                   grasp_alerts={"left": "slip"} if case == "slip" else {})
    exited = robot._track_withdrawal("left", spec, summary, {}, False)
    assert bool(exited) == (case == "clean")
    assert ("left" in robot._precision_release_arms) == (case != "clean")
