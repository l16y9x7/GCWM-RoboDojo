"""Lite loss recovery requires identity, observed separation and a physical stop."""

import pytest

from GCWM._backend import ContactEvidenceRequired, GraspEvidenceRequired, ToolError
from GCWM.arms import ArmToolkit
from GCWM.gripper import OFFICIAL_CLOSED_OFFSET_MM, OFFICIAL_CLOSED_SCALE_MM, OVERTRAVEL_MM, STROKE_MM
from GCWM.hosts import robodojo_native as native
from GCWM.hosts import robodojo_tools as tools
from GCWM.openai_runtime import _tool_result_text
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from GCWM.scene_memory import SceneMemory

from .test_empty_recovery import LossScene
from .test_retention_watch import _carry, _rgb
from .test_robodojo_colour import Segmenter


def _before_loss(tmp_path, arm="right", *, gap_mm=0):
    scene = LossScene([])
    scene.arm = arm
    host = native.NativeToolkit(scene, Segmenter(scene), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    robot._lite_mode = True
    robot._ledger.memory.lite_mode = True
    robot._ledger.memory.enable_graph()
    robot.objects(["item", "other"])
    robot._ledger.memory.sync_plan({
        "milestones": [{"id": 1, "status": "active", "target": "move", "refs": ["O1"]}],
        "next_id": 1,
    })
    host.state.on_delivery([dict(step=0, images={"cam_head": None})])()
    robot.grasp_check(arm, step=0, camera="cam_head", aligned=True,
                      pads=("left pad on rim", "right pad on rim"), depth="both below lip")
    robot.protect("item", robot.state().arm(arm).tcp_pos, [.02] * 3, margin=0)
    contact = dict(arm=arm, body="gripper", obstacle="item", start=0)
    assert robot.set_gripper(arm, robot.CLOSE, contact=contact).holding
    robot.unprotect("item")
    robot.payload(arm, [.03, .03, .02])
    robot._precision_release_arms.add(arm)
    scene.span = (OVERTRAVEL_MM + gap_mm) / STROKE_MM
    return robot, scene


def _loss(tmp_path, arm="right", *, gap_mm=0, delivered=True):
    robot, scene = _before_loss(tmp_path, arm, gap_mm=gap_mm)
    toolkit = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step")
    paused = toolkit.execute_tool("python", {"code": "robo.wait(3)"}).result
    feedback = paused["scene_memory"]["updates"]
    guidance = [item["recovery"] for item in feedback if "recovery" in item]
    if gap_mm == 0:
        assert len(guidance) == 1 and "separate_from" in guidance[0] and "@" + arm in guidance[0]
    else:
        assert not guidance
    effect = robot._ledger.memory._facts["outcome/O1/retained"]
    assert effect["status"] == ("contradicted" if gap_mm == 0 else "uncertain")
    step = robot.state().step
    if delivered:
        robot._backend._capture.on_delivery([dict(step=step, images={"cam_head": None})])()
    return robot, scene


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("tool", ["python", "finish"])
def test_lite_drop_interrupts_once_and_returns_control(tmp_path, arm, tool):
    robot, scene = _before_loss(tmp_path, arm)
    toolkit = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    before = scene.step_count
    args = ({"code": f"robo.wait(12)\nprint('continued')\nrobo.set_gripper('{arm}', robo.OPEN)"}
            if tool == "python" else {"status": "success", "summary": "done"})
    reply = toolkit.execute_tool(tool, args)
    reason = f"suspected drop: {arm}"
    assert reply.result["motion_pause"]["reason"] == reason
    assert reply.result["motion_pause"]["step"] == robot.state().step
    assert scene.step_count == before + 2
    assert "continued" not in reply.result.get("stdout", "")
    assert toolkit.finish is None
    assert arm in robot._ledger.memory._holds
    wire = _tool_result_text(reply, lite=True)
    assert wire.count(reason) == 1 and "decision" not in reply.result
    assert "separate_from" not in wire and "clear_payload" not in wire
    assert reply.result["motion"]["grasp_alerts"][arm]["kind"] == "gap_collapse"
    assert "motion_pause" not in toolkit.execute_tool("python", {"code": "robo.wait(2)"}).result
    assert scene.step_count == before + 4
    resume = toolkit.execute_tool("python", {"code": f"robo.set_gripper('{arm}', robo.OPEN)"})
    assert "motion_pause" not in resume.result and scene.grip[arm] > .97


@pytest.mark.parametrize("shift,stop", [("sustained", True), ("transient", False), ("none", False)])
def test_lite_wrist_drop_requires_sustained_displacement_without_joint_feedback(shift, stop):
    pytest.importorskip("cv2")
    original, displaced = _rgb(), _rgb(10, 0)

    def frame(step):
        if (shift == "sustained" and step >= 4) or (shift == "transient" and step == 4):
            return displaced
        return original

    prim = _carry(measured=False, image=frame, loss=1 if shift == "none" else None)
    prim._scene_memory = SceneMemory()
    prim._scene_memory.lite_mode = True
    opening = (18 - OFFICIAL_CLOSED_OFFSET_MM) / OFFICIAL_CLOSED_SCALE_MM
    prim.env.grip["right"] = prim.env.block["right"] = opening
    result = tools.wait(prim, 12, loaded_arms=["right"])
    if stop:
        assert result["steps_used"] == 8 and result["reason"] == "suspected drop: right"
        assert result["grasp_alerts"]["right"]["kind"] == "visual_shift"
        assert tools.wait(prim, 12, loaded_arms=["right"]) == dict(steps_used=12, truncated=False)
    else:
        assert result == dict(steps_used=12, truncated=False)


def _separated(robot, arm="right", item="item", **kwargs):
    options = dict(evidence="cam_head", relation=("separate_from", "@" + arm),
                   visibility="visible", changed=True)
    return robot.observe(item, **{**options, **kwargs})


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("clear_first", [False, True])
def test_lite_measured_loss_and_current_separation_allow_recovery(tmp_path, arm, clear_first):
    robot, scene = _loss(tmp_path, arm)
    if clear_first:
        robot.clear_payload(arm)
    result = _separated(robot, arm)
    assert result["confirmed_empty"] == arm
    assert arm not in robot._ledger.memory._holds
    if not clear_first:
        assert arm in robot._precision_release_arms
        robot.clear_payload(arm)
    assert arm not in robot._precision_release_arms
    assert robot.set_gripper(arm, robot.OPEN).opening > .97
    assert not robot.set_gripper(arm, robot.CLOSE).blocked


@pytest.mark.parametrize("case", [
    "clear_only", "wrong_arm", "wrong_object", "partial", "uncertain", "unchanged",
    "no_frame", "fit", "new_load", "full_policy", "narrow", "unmeasured", "new_step",
])
def test_lite_loss_recovery_never_uses_an_unconfirmed_empty_hand(tmp_path, case):
    robot, scene = _loss(tmp_path, gap_mm=.6 if case == "narrow" else 0, delivered=case != "no_frame")
    if case == "fit":
        robot._fit_grasps.add("right")
    if case == "new_load":
        robot.payload("right", [.04] * 3)
    if case == "full_policy":
        robot._lite_mode = False
    if case == "unmeasured":
        robot._joint_feedback = False
    if case == "no_frame":
        with pytest.raises(ValueError, match="delivered"):
            _separated(robot)
    elif case == "new_step":
        assert _separated(robot)["confirmed_empty"] == "right"
        robot.wait(1)
    elif case != "clear_only":
        options = {
            "wrong_arm": dict(arm="left"), "wrong_object": dict(item="other"),
            "partial": dict(visibility="partial"), "uncertain": dict(uncertain=True),
            "unchanged": dict(changed=False),
        }
        report = _separated(robot, **options.get(case, {}))
        assert "confirmed_empty" not in report
        if case != "full_policy":
            assert report["recovery"] == "uncertain"
    robot.clear_payload("right")
    before = scene.step_count
    if case == "full_policy":
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
        assert scene.step_count == before
    else:
        assert robot.set_gripper("right", robot.OPEN).opening > .97
        assert scene.step_count > before


def test_recovered_hand_still_checks_collision_before_opening(tmp_path):
    robot, scene = _loss(tmp_path)
    assert _separated(robot)["confirmed_empty"] == "right"
    robot.clear_payload("right")
    robot.protect("other", robot.state().right.tcp_pos, [.08] * 3)
    before = scene.step_count
    with pytest.raises(ToolError, match="other"):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == before


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("clear_first", [False, True])
def test_lite_loss_survives_settling_until_fresh_separation(tmp_path, arm, clear_first):
    robot, scene = _loss(tmp_path, arm)
    if clear_first:
        robot.clear_payload(arm)
    robot.wait(10)
    with pytest.raises(ValueError, match="delivered"):
        _separated(robot, arm)
    step = robot.state().step
    robot._backend._capture.on_delivery([dict(step=step, images={"cam_head": None})])()
    assert _separated(robot, arm, uncertain=True)["recovery"] == "uncertain"
    assert _separated(robot, arm)["confirmed_empty"] == arm
    if not clear_first:
        robot.clear_payload(arm)
    assert arm not in robot._loaded_arms()
    assert arm not in robot._ledger.memory._holds
    assert _separated(robot, arm)["recovery"] == "cleared"
    robot._positioned[arm] = None  # Carry stopped short when the grip collapsed.
    assert robot.contact_check(arm, "release")["status"] == "uncertain"
    assert arm not in robot._precision_release_arms
    robot.wait(1)
    assert robot.set_gripper(arm, robot.OPEN).opening > .97
    assert not robot.set_gripper(arm, robot.CLOSE).blocked


def test_repeated_separation_cannot_clear_a_new_payload(tmp_path):
    robot, _ = _loss(tmp_path)
    assert _separated(robot)["confirmed_empty"] == "right"
    robot.clear_payload("right")
    assert _separated(robot)["recovery"] == "cleared"
    robot.payload("right", [.04] * 3)
    assert _separated(robot)["recovery"] == "uncertain"
    robot.clear_payload("right")
    assert _separated(robot)["recovery"] == "uncertain"


def test_fresh_separation_can_renew_expired_confirmation_before_cleanup(tmp_path):
    robot, _ = _loss(tmp_path)
    assert _separated(robot)["confirmed_empty"] == "right"
    robot.wait(1)
    robot.clear_payload("right")
    assert "right" in robot._precision_release_arms
    step = robot.state().step
    robot._backend._capture.on_delivery([dict(step=step, images={"cam_head": None})])()
    assert _separated(robot)["confirmed_empty"] == "right"
    assert robot.set_gripper("right", robot.OPEN).opening > .97


@pytest.mark.parametrize("case", [
    "later_payload", "gap_rebounded", "no_feedback", "fresh_grasp", "new_alarm",
    "handoff", "new_setpoint", "pending_fit", "unknown_motion", "collision",
])
def test_lite_delayed_loss_does_not_skip_intervening_evidence(tmp_path, case):
    robot, scene = _loss(tmp_path)
    if case == "later_payload":
        robot.payload("right", [.04] * 3)
        robot.clear_payload("right")
    robot.wait(1)
    last = next(r for r in reversed(robot._ledger.records) if r.stateful)
    if case == "gap_rebounded":
        last.summary["arms"]["right"]["gap_mm"] = .8
    elif case == "no_feedback":
        del last.summary["arms"]["right"]["gap_mm"]
    elif case == "fresh_grasp":
        robot._ledger.memory._holds["right"]["cycle"] += 1
    elif case == "new_alarm":
        last.summary["grasp_alerts"] = {"right": dict(kind="visual_shift")}
    elif case == "handoff":
        last.kwargs["handoff"] = dict(stage="close", receiver="left")
    elif case == "new_setpoint":
        last.tool = "move_both"
        last.kwargs["right"] = dict(gripper=robot.CLOSE)
    elif case == "pending_fit":
        robot._fit_grasps.add("right")
    elif case == "unknown_motion":
        last.ok = False
    robot.wait(1)
    step = robot.state().step
    robot._backend._capture.on_delivery([dict(step=step, images={"cam_head": None})])()
    result = _separated(robot)
    robot.clear_payload("right")
    before = scene.step_count
    if case == "collision":
        assert result["confirmed_empty"] == "right"
        robot.protect("other", robot.state().right.tcp_pos, [.08] * 3)
        with pytest.raises(ToolError, match="other"):
            robot.set_gripper("right", robot.OPEN)
        assert scene.step_count == before
    else:
        assert result["recovery"] == "uncertain"
        assert robot.set_gripper("right", robot.OPEN).opening > .97
        assert scene.step_count > before


@pytest.mark.parametrize("shifts,alarm", [
    ((4, 6, 8), True), ((4, 6, 6), False), ((4, -6, 8), False),
    ((4, 4, 8), False), ((4, 0, 8), False), ((4, 6, 0), False),
])
def test_wrist_progressive_drift_uses_three_consistent_samples(shifts, alarm):
    pytest.importorskip("cv2")
    frames = [_rgb()] + [_rgb(dx, 0) for dx in shifts]
    prim = _carry(image=lambda step: frames[step // 4])
    assert "grasp_alerts" not in tools.wait(prim, 8, loaded_arms=["right"])
    result = tools.wait(prim, 4, loaded_arms=["right"])
    assert ("grasp_alerts" in result) == alarm
    if alarm:
        signal = result["grasp_alerts"]["right"]
        assert signal["kind"] == "visual_shift" and signal["reference_age_steps"] == 12
