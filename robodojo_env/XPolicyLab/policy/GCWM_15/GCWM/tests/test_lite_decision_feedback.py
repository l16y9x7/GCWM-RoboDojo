"""The model sees the next prerequisite without adding motion restrictions."""

import json
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from GCWM._backend import ToolError
from GCWM.arms import ArmResult, ArmToolkit, _trim
from GCWM.hosts import robodojo_tools
from GCWM.lite_feedback import action_note, history_excerpt
from GCWM.openai_runtime import _tool_result_text
from GCWM.robodojo import Gripper

from . import test_transport_preview
from .test_transport_preview import _plan

station = test_transport_preview.station


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("command", ["OPEN", "CLOSE"])
def test_gripper_blocked_branch_continues_after_motion(station, tmp_path, arm, command):
    bot, _, env = station
    bot._lite_mode = bot._ledger.memory.lite_mode = True
    kit = ArmToolkit(bot, workspace=tmp_path / "work", images="none", feedback="pure")
    code = (
        f"g = robo.set_gripper('{arm}', robo.{command})\n"
        "if not (g.blocked or g.truncated): print('continued', g.holding)"
    )
    out = kit.execute_tool("python", {"code": code})
    assert env.step_count > 0 and out.ok
    assert "continued" in out.result["stdout"] and not out.result.get("motion_pause")


@pytest.mark.parametrize("paired", [False, True])
def test_gripper_reports_real_interruption(station, monkeypatch, paired):
    bot, _, env = station
    # The backend has already executed a step when the carry monitor fires.
    monkeypatch.setattr(robodojo_tools, "_retention_issue", lambda *a: "retention interrupted")
    if paired:
        pair = bot.move_both(left=dict(hold=True), right=dict(gripper=bot.OPEN))
        assert pair.blocked
        grip = pair.right
    else:
        grip = bot.set_gripper("right", bot.OPEN)
    assert grip.steps_used == env.step_count == 1
    assert grip.blocked and not grip.truncated and "blocked=True" in repr(grip)


@pytest.mark.parametrize("camera", ["cam_head", "cam_left_wrist", "cam_right_wrist"])
def test_camera_direction_does_not_change_calibration(station, camera):
    bot, _, env = station
    original = bot.camera_meta(camera, step=0)
    bot._lite_mode = True
    meta = bot.camera_meta(camera, step=0)
    assert meta.pop("extrinsic_direction") == "camera_to_world"
    assert original == meta and not env.step_count


def test_step_projection_preserves_native_access_and_ledger():
    grip = Gripper("left", "closed", 0.2, True, 0.004, 4, 273, False)
    assert grip.total_sim_steps == grip.step == 273
    assert "total_sim_steps=273" in repr(grip) and ", step=273" not in repr(grip)
    assert "sim_step=" not in repr(grip)
    raw = dict(motion=dict(step=21, action="insert", estimated_depth=0.012, lateral_error=0.002))
    saved = deepcopy(raw)
    assert json.loads(_tool_result_text(ArmResult(raw), lite=True))["motion"] == dict(
        frame_step=21, action="insert", estimated_depth_m=0.012, lateral_error_m=0.002
    )
    assert raw == saved == json.loads(_tool_result_text(ArmResult(raw)))


@pytest.mark.parametrize("giver,receiver", [("left", "right"), ("right", "left")])
def test_transfer_close_reports_actual_giver_check_and_keeps_motion(
    station, tmp_path, giver, receiver
):
    bot, _, env = station
    env.grip[giver] = 0.3
    bot._lite_mode = bot._ledger.memory.lite_mode = True
    bot._precision_release_arms.add(giver)
    kit = ArmToolkit(bot, workspace=tmp_path / "work", images="none", feedback="pure")
    r = kit.execute_tool("python", {"code": f"print(robo.transfer('{giver}', 'close'))"})
    wire = json.loads(_tool_result_text(r, lite=True))
    assert wire["motion"]["reached"], wire
    d = wire["decision"]
    assert d["receiver"] == receiver and d["giver"] == giver
    assert bot.state().frame_step == d["frame_step"] == wire["motion"]["frame_step"]
    assert f"robo.contact_check('{giver}','release'" in d["next"]
    assert f"cam_{giver}_wrist" in d["next"]
    assert d["support"] == "unverified"
    before = env.step_count
    r = kit.execute_tool(
        "python",
        {
            "code": f"robo.transfer('{giver}', 'release', "
            "evidence='both receiver tips', confirmed=True)"
        },
    )
    assert r.result["motion_pause"]["kind"] == "contact_evidence_required"
    assert r.result["decision"]["giver"] == giver and env.step_count == before


def test_no_stale_or_unnecessary_transfer_check():
    last = NS(kwargs={"handoff": {"stage": "close", "receiver": "right"}}, summary={})
    result = {"motion": {"step": 13, "reached": True}}
    assert not action_note(result, last, handoff_contact=("left", 12, 2, False))
    decision = action_note(result, last, handoff_contact=("left", 13, 2, True))
    assert "contact_check" not in decision["next"] and "confirmed=True" in decision["next"]
    result["motion"]["blocked"] = True
    assert not action_note(result, last, handoff_contact=("left", 13, 2, True))


@pytest.mark.parametrize("issue", ["grip", "lag", "slide", "insert"])
def test_reached_is_independent_of_object_outcome(issue):
    last = NS(summary={}, kwargs={})
    motion = dict(action="move_both", reached=True, step=3)
    d = dict(motion=motion)
    if issue == "grip":
        last.summary["grasp_changes"] = {"left": 1}
    if issue == "lag":
        d["lift_observation"] = {"right": {"lag_px": 6, "lift_step": 3}}
    if issue == "slide":
        motion["slide"] = {"status": "drift"}
    if issue == "insert":
        motion["action"] = "insert"
    note = action_note(d, last)
    assert (
        note["frame_step"] == 3 and note["next"] and motion["reached"] and "motion_pause" not in d
    )


@pytest.mark.parametrize("status", ["followed", "confirmed", "uncertain"])
def test_slide_success_or_missing_evidence_never_requests_recovery(status):
    slide = dict(status=status, object="part")
    if status != "uncertain":
        slide.update(travel_mm=[18, 1], yaw_deg=0)
    payload = dict(motion=dict(step=3, reached=True, slide=slide))
    raw = deepcopy(payload)
    assert action_note(payload, NS(kwargs={}, summary={})) is None
    wire = json.loads(_tool_result_text(ArmResult(payload), lite=True))
    assert wire["motion"]["reached"]
    if status == "uncertain":
        assert "slide" not in wire["motion"]
    else:
        assert wire["motion"]["slide"] == slide
    assert payload == raw


def test_empty_tracks_do_not_hide_other_evidence_or_interrupted_motion():
    empty = dict(status="uncertain", object="part")
    partial = dict(empty, next="Recover contact.")
    track = dict(status="insufficient_evidence", close_step=1, lift_step=2, camera="cam_head")
    payload = dict(
        lift_follow=dict(left=track, right=dict(track, near_tracks=0, far_tracks=2)),
        motion=dict(step=6, reached=True, previous_slide=dict(empty, step=4),
                    slide=dict(empty, travel_mm=[0, 0]),
                    earlier_issues=[dict(step=2, reached=False, blocked=True, slide=partial)]),
    )
    raw = deepcopy(payload)
    wire = json.loads(_tool_result_text(ArmResult(payload), lite=True))
    assert wire["lift_follow"] == {"right": payload["lift_follow"]["right"]}
    assert "previous_slide" not in wire["motion"]
    assert wire["motion"]["slide"] == payload["motion"]["slide"]
    stopped = wire["motion"]["earlier_issues"][0]
    assert stopped["blocked"] and not stopped["reached"]
    assert stopped["slide"] == dict(object="part", next=partial["next"])
    assert payload == raw
    payload["lift_follow"] = {"right": dict(track, status="not_checked")}
    assert "lift_follow" not in json.loads(_tool_result_text(ArmResult(payload), lite=True))


def test_old_lift_does_not_label_later_motion_or_release_as_slipping():
    result = dict(
        motion=dict(action="grip", step=9, holding=False),
        lift_observation={"left": {"lag_px": 6, "lift_step": 8}},
    )
    assert action_note(result, NS(kwargs={}, summary={})) is None
    assert result["lift_observation"]["left"]["lift_step"] == 8


def test_keep_short_numbered_history_in_middle():
    rows = [f"{i} [{('z' * 860)!r}]\n" for i in range(17)]
    rows[8] = '8 ["print(solution)"]\n'
    output = history_excerpt("".join(rows))
    assert len(output) <= 8000 and rows[8] in output and "[excerpt]" in output
    assert all(f"{i} [" in output for i in range(17))
    plain = "measure\n" * 2000
    assert _trim(history_excerpt(plain)) == _trim(plain)


@pytest.mark.parametrize("side", ["left", "right"])
def test_preview_explains_invalid_carried_contact_without_permitting_it(station, side):
    robot, _, env = station
    p = _plan(robot, side)
    p["carry"][0]["contact"]["obstacle"] = "part"
    with pytest.raises(ToolError, match=r"carry\[0\].*payload.*self-contact"):
        robot.preview_transport(**p)
    p["carry"][0]["contact"]["obstacle"] = "not-in-scene"
    with pytest.raises(ToolError, match="unknown protected object"):
        robot.preview_transport(**p)
    assert env.step_count == 0
