"""Nothing on the Lite display should turn a tentative outcome into a fact."""
import ast
import inspect
import json
from dataclasses import replace

import pytest

from GCWM.arms import ArmResult, _trim
from GCWM.feedback import compact_display
from GCWM.lite_display import compact_print
from GCWM.openai_runtime import _Transcript, _tool_result_text
from GCWM.robodojo import ArmState, DualMove, Move, State
from GCWM.robodojo_xpl_rgb import ObjectSight, RobodojoOfficialColourRobot


def _move():
    return Move("left", (.1, 0., .8), (0., 0., .8), (.099, 0., .8), .001, .24, 90., 45., 0.,
                True, "line", None, None, False, 23, False)


def test_paired_echo_does_not_change_result_or_standard_wire():
    move = _move()
    raw = repr(DualMove(move, None, True, False, 23, False, None))
    reply = ArmResult(dict(stdout=raw, value=raw))
    original = json.loads(_tool_result_text(reply))
    lite = json.loads(_tool_result_text(reply, lite=True))
    assert original["stdout"] == compact_display(raw)
    assert reply.result["stdout"] == raw and move.ik_error is None
    assert lite["stdout"] == lite["value"]
    s = lite["stdout"]
    assert s.count("steps_used=23") == s.count("truncated=False") == 1
    assert s.count("reached=True") == s.count("blocked=False") == 2
    assert "right=None" in s and "note=None" not in s
    assert "dist_to_target_m=0.001" in s and "orientation_error_deg=0.24" in s


def test_nonempty_diagnostics_and_disagreeing_counts_survive():
    move = replace(_move(), blocked=True, reached=False, ik_error="角度差", note="recheck",
                   collision={"arm": "left", "clearance_mm": -.013}, reason="stop")
    s = compact_print(repr(DualMove(move, None, False, True, 24, True, "stop")))
    for token in ("角度差", "recheck", "-0.013", "stop", "truncated=False", "truncated=True",
                  "steps_used=23", "steps_used=24", "blocked=True", "reached=False"):
        assert token in s
    assert "steps_used=23" in compact_print(repr(move))


@pytest.mark.parametrize("reason,collision,short", [
    ("planned step 12: left gripper may intersect 'O3' (padded clearance_mm=-3.81, path_progress=0.4720)",
     dict(arm="left", body="gripper", obstacle="O3", clearance_mm=-3.813, path_progress=.472),
     "collision: left gripper with O3"),
    ("left: out of reach: the closest pose the arm can take is 0.073 m and 6 deg away", None,
     "left: out of reach"),
    ("right: the line leaves the arm's reach 0.013 m along it", None, "right: out of reach"),
    ("left: joint limit; try another route", None, "left: joint limit"),
    ("Slide of 'piece' blocked by wall. Change the route.", None, "collision: 'piece' with wall"),
    ("return step 4: left arm may intersect the table", None, "collision: left arm with table"),
    ("arms may come too close at the hands. Change the approach", None, "collision: left hand with right hand"),
    ("right: the line passes a singular pose (the wrist would flip)", None, "right: singular pose"),
    ("left: every solution puts part of the arm into the table", None, "left: collision: arm with table"),
])
def test_lite_pause_one_physical_reason_preserves_actual_progress_and_python(reason, collision, short):
    move = DualMove(None, None, False, True, 0, False, reason, collision)
    old = repr(move)
    pause = dict(action="move_both", reason=reason, step=31)
    motion = dict(pause, reached=False, blocked=True,
                  arms={"left": dict(gap_mm=51., opening=.65)},
                  earlier_issues=[dict(action="move_pose", step=29, reason="tracking lost")])
    result = ArmResult(dict(motion=motion, motion_pause=pause, stdout=old, value=old))
    text = _tool_result_text(result, lite=True)
    wire = json.loads(text)
    assert wire["motion_pause"] == dict(pause, reason=short)
    assert text.count(short) == 1 and "reason" not in wire["motion"]
    assert wire["motion"]["frame_step"] == 31 and wire["motion"]["arms"] == motion["arms"]
    assert wire["motion"]["earlier_issues"] == motion["earlier_issues"]
    assert "blocked=True" in wire["stdout"] and "steps_used=0" in wire["value"]
    assert result.result["stdout"] == old and result.result["motion_pause"]["reason"] == reason
    assert json.loads(_tool_result_text(result))["motion_pause"]["reason"] == reason


def test_lite_zero_step_stop_shows_only_cause_and_preserves_partial_endpoint():
    from GCWM.lite_display import physical_reason
    line = "left: the line leaves the arm's reach 0.023 m along it (the target itself is reachable: path='auto' swings)"
    assert physical_reason(line) == "left: line out of reach (endpoint reachable)"
    assert physical_reason("the joint-space swing to this pose passes through the table") == "collision: arm with table"
    pause = dict(action="move_both", step=13,
                 reason="planned step 3: left gripper may intersect 'O2' (padded clearance_mm=-0.03)")
    raw = dict(motion_pause=pause, motion=dict(pause, blocked=True, reached=False,
               arms={"left": {"tcp_xyz": [.1, .2, .8]}}))
    result = ArmResult(raw, stopped_before_motion=True)
    wire = json.loads(_tool_result_text(result, lite=True))
    assert wire == {"motion_pause": dict(pause, reason="collision: left gripper with O2")}
    assert "motion" in raw and "motion" in json.loads(_tool_result_text(result))
    raw["value"] = repr(DualMove(None, None, False, True, 0, False, pause["reason"]))
    raw["stdout"] = "look again\n" + raw["value"] + "\n"
    echo = json.loads(_tool_result_text(result, lite=True))
    assert "value" not in echo and echo["stdout"].strip() == "look again"
    moved = replace(result, stopped_before_motion=False)
    assert json.loads(_tool_result_text(moved, lite=True))["motion"]["arms"] == raw["motion"]["arms"]
    raw["motion"]["grasp_alerts"] = {"right": "drop"}
    assert json.loads(_tool_result_text(result, lite=True))["motion"]["grasp_alerts"] == {"right": "drop"}


def test_brief_preview_keeps_candidates_and_requested_raw_collision_fields():
    from .test_lite_preview_display import _route
    a, b = _route(-3.812), _route(-3.415)
    full = dict(routes=[a, b], selected_index=None, next_move=None)
    text = compact_print(repr(full))
    assert text.count("collision: right gripper with panel") == 1
    assert "-3.812" in text and "-3.415" in text and "failed_segment" in text
    assert "Verify contact" not in text and "contact_candidate" not in text
    assert compact_print(repr(a["collision"])) == repr(a["collision"])
    assert compact_print(a["reason"]) == a["reason"]


def test_lite_deduplicates_wrapped_physical_error_and_keeps_other_errors():
    reason = "ToolError: grip: left arm may intersect 'O1' (padded clearance_mm=-29.14, path_progress=0.0000)"
    raw = dict(motion_pause=dict(action="grip", reason=reason, step=26),
               exception="line 1 | GCWM._backend." + reason)
    shown = json.loads(_tool_result_text(ArmResult(raw), lite=True))
    assert shown["motion_pause"]["reason"] == "collision: left arm with O1"
    assert shown["exception"] == "line 1 | GCWM._backend.ToolError"
    stopped = json.loads(_tool_result_text(ArmResult(raw, stopped_before_motion=True), lite=True))
    assert stopped == {"motion_pause": shown["motion_pause"]}
    raw["exception"] = "ValueError: bad input"
    for known in (False, True):
        reply = ArmResult(raw, stopped_before_motion=known)
        assert json.loads(_tool_result_text(reply, lite=True))["exception"] == raw["exception"]


def test_preview_and_failed_move_with_same_cause_keep_clearance_and_only_one_stop_message():
    from .test_lite_preview_display import _route
    row = _route(-3.821)
    del row["paired_targets"]
    result = ArmResult(dict(motion_pause=dict(action="move_both", step=4, reason=row["reason"]),
                            stdout=repr(row)))
    text = _tool_result_text(result, lite=True)
    assert text.count("collision: right gripper with panel") == 1
    assert "see motion_pause.reason" in text and "-3.821" in text


def test_missing_masks_keep_negative_evidence():
    obj = ObjectSight(found=False, center_xyz=None, top_z=None, height_m=None, length_m=None,
                      width_m=None, long_axis_deg=None, score=None, centroid=None,
                      area_px=0, camera="cam_head", note="occluded", bbox=None, views=1)
    s = compact_print(repr({"target": obj}))
    assert "top_z" not in s and "found=False" in s and "occluded" in s
    assert "center_xyz=None" in s and "cam_head" in s and "views=1" in s
    empty = replace(obj, note=None)
    assert compact_print("O2 area " + repr(empty)) == (
        "O2 area ObjectSight(found=False, center_xyz=None, camera='cam_head')")
    assert "views=2" in compact_print(repr(replace(empty, views=2)))
    assert compact_print("return " + repr(empty)) == "return " + repr(empty)
    assert compact_print(repr(replace(obj, found=True))) == repr(replace(obj, found=True))


def test_state_references_exact_visible_task_only():
    arm = ArmState((.1, .2, .3), 45., 20., 0., (.3, .4, .5), (1., 0., 0., 0.), .875, (.3,)*6)
    task = "使用双手并注意最终位置。\n" * 8
    raw = repr(State(9, task, arm, arm, False))
    assert compact_print(raw, task[:-1]) == raw
    short = compact_print(raw, "# Task card\n" + task)
    assert "see robo.task" in short and "step=9" in short and repr(arm) in short
    assert "truncated=False" in short and "最终位置" not in short


def test_repeat_reasons_retain_all_rows_and_exact_distinctions():
    reason = "碰撞，left payload hits gripper with clearance -0.001 mm"
    rows = [{"index": i, "reason": reason, "failed_segment": i} for i in range(3)]
    rows[2]["reason"] += "!"
    text = json.dumps(rows, ensure_ascii=False)
    short = json.loads(compact_print(text))
    assert short[0] == rows[0] and short[2] == rows[2]
    assert short[1] == dict(rows[1], reason="[same as L1 reason #1]")
    failure = repr(dict(feasible=False, reason=reason))
    assert compact_print(failure + "\n0.771 15 " + reason).endswith("0.771 15 [reason as L1]")
    assert compact_print(failure + "\n0.771 15 " + reason + "!").endswith(reason + "!")


def test_plain_failures_keep_all_parameters_residuals_and_arm_identity():
    hint = "Check the starting support and payload bounds. Declare table contact on the lift only."
    s = "left -0.25 30 planned step 1: left payload may intersect 'table' (clearance_mm=-2.49) " + hint
    u = s.replace("30 planned", "45 planned").replace("-2.49", "-2.26")
    lines = compact_print(s + "\n" + u + "\n" + s).splitlines()
    assert lines == [s, u.removesuffix(hint) + "[same advice as L1]", "left -0.25 30 [same failure as L1]"]
    error = "right grasp: Contact 1 depth 7.00 ± 3.00 mm from TCP exceeds the stable pad zone [-10, 5] mm."
    lines = compact_print(f"1 {error}\n2 {error}\n3 left grasp: {error[13:]}").splitlines()
    assert lines[1] == "2 [same failure as L1]" and "left grasp:" in lines[2]
    assert "note=None" not in compact_print("3 None " + repr(_move()))


@pytest.mark.parametrize("raw", [
    repr({"review": None, "seating_confirmed": None, "next_move": None, "collision": None}),
    repr({"code": repr(_move()), "note": None, "reason": None}),
    "def step():\n    return " + repr(_move()), repr(_move())[:-3], "Move(ik_error=None)",
    "print(" + repr(_move()) + ")", "x=" + repr(_move()),
])
def test_unrelated_output_unchanged(raw):
    assert compact_print(raw) == raw


def test_long_output_can_recover_middle_without_changing_audit():
    move = repr(DualMove(_move(), None, True, False, 23, False, None))
    long = (move + "\n") * 10 + "middle evidence\n" + (move + "\n") * 10
    assert "middle evidence" not in _trim(long)
    reply = ArmResult(dict(stdout=_trim(long)), uncut_stdout=long)
    assert "middle evidence" in _tool_result_text(reply, lite=True)
    assert "middle evidence" not in reply.result["stdout"]
    assert "middle evidence" not in _tool_result_text(reply)


def _add(log, text, i):
    content = json.dumps(dict(stdout=text, error="unchanged"), ensure_ascii=False, separators=(",", ":"))
    log.add({"role": "assistant", "content": "sample"})
    log.add({"role": "tool", "tool_call_id": str(i), "content": content})
    return content


def test_docs_reappear_when_the_first_copy_expires_and_replay_is_exact(tmp_path):
    log = _Transcript(tmp_path, lite_mode=True)
    log.add({"role": "user", "content": "instructions"})
    doc = inspect.getdoc(RobodojoOfficialColourRobot.preview_grasps)
    first = _add(log, "α\n" + doc + "\n" + doc + "\n", 1)
    for i in range(2, 33):
        _add(log, str(i), i)
    last = _add(log, compact_display(doc) + "\nwarning: no definitive grasp", 33)
    shown = log.request_messages()
    assert shown == log.request_messages()
    assert json.loads(shown[2]["content"])["stdout"].count(doc) == 1
    assert "same robo.preview_grasps" in shown[-1]["content"]
    assert "warning: no definitive grasp" in shown[-1]["content"]
    assert first == log.messages[2]["content"] and last == log.recorded[-1]["content"]
    for row in log.request_manifest(1, 1)["messages"]:
        if row.get("tool_edits"):
            source = log.recorded[row["index"]]["content"]
            for a, b, ref in reversed(row["tool_edits"]):
                source = source[:a] + ref + source[b:]
            assert source == shown[row["index"]]["content"]
    log.trim_lite_history(62000)
    assert log.compactions == 1 and log.request_messages()[-1]["content"] == last
    assert log.messages[-1]["content"] == last


def test_docs_require_a_whole_copy_and_lite_mode(tmp_path):
    doc = inspect.getdoc(RobodojoOfficialColourRobot.preview_routes)
    for lite in (True, False):
        log = _Transcript(tmp_path, lite_mode=lite)
        _add(log, doc[:-8] + "\n[truncated]", 1)
        body = _add(log, doc, 2)
        assert log.request_messages()[-1]["content"] == body
        _add(log, doc, 3)
        assert (log.request_messages()[-1]["content"] != body) == lite


def test_route_catalogue_print_is_short_but_index_and_json_stay_complete():
    from GCWM.transport_solver import _TransportResult

    plan = dict(approach=[{"xyz": [0., 0., .8]}], carry=["long path"] * 1000)
    raw = dict(plans={"transfer": plan}, recommended="transfer", next_move=plan["approach"][0],
               support_verified=False, options={"transfer": {"feasible": True, "paired_targets": 24}})
    r = _TransportResult(raw)
    shown = repr(r)
    assert len(shown) < 500 and "support_verified" in shown and "paired_targets" in shown
    assert "next_move" in shown and "long path" not in shown
    assert json.loads(json.dumps(r)) == raw
    assert r["plans"][r["recommended"]] == plan and "long path" in repr(r["plans"]["transfer"])
    assert repr(_TransportResult(plans={})) == repr({"plans": {}})
