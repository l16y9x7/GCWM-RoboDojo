"""A failure report or a controller target alone must not discard a live grasp."""

import pytest

from GCWM._backend import ToolError
from GCWM.arms import ArmToolkit
from GCWM.evidence import MilestoneRecorder
from GCWM.gripper import OVERTRAVEL_MM, STROKE_MM
from GCWM.hosts import robodojo_native as native
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_empty_recovery import LossScene
from .test_robodojo_colour import Scene, Segmenter


class LimitedScene(LossScene):
    get_obs = Scene.get_obs


def _drop(tmp_path, arm, case=None):
    scene = LossScene([]) if case == "measured" else LimitedScene([])
    scene.arm = arm
    host = native.NativeToolkit(scene, Segmenter(scene), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    robot._ledger.memory.enable_graph()
    robot.objects(["item", "other"])
    item = dict(id=1, status="active", target="move", refs=["O1"])
    plan = dict(milestones=[item], next_id=1)
    robot._ledger.memory.sync_plan(plan)
    host.state.on_delivery([dict(step=0, images={"cam_head": None})])()
    robot.grasp_check(arm, step=0, camera="cam_head", aligned=True,
                      pads=("left pad on rim", "right pad on rim"), depth="both below lip")
    robot.protect("item", robot.state().arm(arm).tcp_pos, [.02] * 3, margin=0)
    contact = dict(arm=arm, body="gripper", obstacle="item", start=0)
    assert robot.set_gripper(arm, robot.CLOSE, contact=contact).holding
    robot.unprotect("item")
    robot.payload(arm, [.03, .03, .02])
    robot.wait(2)
    robot._precision_release_arms.add(arm)
    scene.span = {"narrow": .06, "measured": OVERTRAVEL_MM / STROKE_MM}.get(case, 0.)
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    tools.execute_tool("python", {"code": "robo.wait(3)"})
    assert arm in robot._disputed_holds
    assert robot._joint_feedback == (case == "measured")
    if case != "no_image":
        host.state.on_delivery([dict(step=robot.state().step, images={"cam_head": None})])()
    robot._ledger.set_context()
    if case != "still_loaded":
        robot.clear_payload(arm)
    if case == "new_load":
        robot.payload(arm, [.03] * 3)
        robot.clear_payload(arm)
    if case == "fit":
        robot._fit_grasps.add(arm)
    if case == "wrong_start":
        robot._ledger.memory._holds[arm]["start"] += 1
    if case == "new_endpoint":
        robot.wait(1)
        host.state.on_delivery([dict(step=robot.state().step, images={"cam_head": None})])()
    if case == "new_command":
        record = next(r for r in reversed(robot._ledger.records) if r.stateful)
        record.kwargs.update(arm=arm, gripper=robot.CLOSE)
    if case == "handoff":
        record = next(r for r in reversed(robot._ledger.records) if r.stateful)
        record.kwargs.update(handoff=dict(stage="close", receiver=arm))
    if case == "observer":
        return robot
    if case == "wrong_target":
        item["refs"] = ["O2"]
    if case != "no_box":
        center = robot.state().arm(arm).tcp_pos if case == "overlap" else [0., 0., .79]
        robot.protect("other" if case == "wrong_box" else "item", center, [.03] * 3)
    recorder = MilestoneRecorder(robot, tmp_path / "work", tmp_path / "artifacts")
    recorder("verify.check", dict(plan=plan, record=dict(
        ok=case == "positive", milestone="move", milestone_id=1, evidence="Current view checked.")))
    robot._ledger.set_context()
    return robot


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("case", ["checked", "observer", "measured"])
def test_corroborated_controller_drop_clears_only_this_pickup(tmp_path, arm, case):
    robot = _drop(tmp_path, arm, case)
    if case == "observer":
        report = robot.observe("item", evidence="cam_head", relation=("separate_from", "@" + arm),
                               visibility="visible", changed=True)
        assert report["confirmed_empty"] == arm
    assert robot._ledger.memory._facts["operation/" + arm]["status"] == "lost"
    assert arm not in robot._loaded_arms()
    assert robot.set_gripper(arm, robot.OPEN).opening > .97
    assert robot.set_gripper(arm, robot.CLOSE).steps_used


@pytest.mark.parametrize("case", [
    "positive", "wrong_target", "wrong_box", "no_box", "overlap", "narrow", "no_image",
    "still_loaded", "new_load", "wrong_start", "fit", "new_command", "new_endpoint", "handoff",
])
def test_rejected_milestone_does_not_discard_unresolved_load(tmp_path, case):
    robot = _drop(tmp_path, "left", case)
    assert "left" in robot._ledger.memory._holds
    if case == "overlap":
        with pytest.raises(ToolError, match="item"):
            robot.set_gripper("left", robot.OPEN)
    else:
        assert robot.set_gripper("left", robot.OPEN).opening > .97


def test_cleared_drop_preserves_opening_collision_checks(tmp_path):
    robot = _drop(tmp_path, "left")
    robot.protect("other", robot.state().left.tcp_pos, [.08] * 3)
    with pytest.raises(ToolError, match="other"):
        robot.set_gripper("left", robot.OPEN)
