import json
from types import SimpleNamespace

import pytest

from GCWM.arms import ArmToolkit
from GCWM._backend import MotionPaused
from GCWM.iteration import IterationAudit
from .test_scene_graph import graph
from .test_scene_memory import robot


def _audit_robot(robot, tmp_path, current=1):
    ledger = robot._ledger
    ledger.audit = IterationAudit(tmp_path)
    ledger.memory.declare(["block", "support"])
    ledger.memory.sync_plan(dict(next_id=current, milestones=[
        dict(id=i, status="active", target="move", refs=[name])
        for i, name in enumerate(["block", "support"], 1)
    ]))
    return ledger


def test_unassigned_stale_goal_never_closes_or_advances_the_graph(robot, tmp_path, monkeypatch):
    ledger = _audit_robot(robot, tmp_path)
    ledger.preview_plan = lambda: dict(milestone_id=2)
    monkeypatch.setattr(robot._backend, "env_steps", lambda: None)
    with pytest.raises(MotionPaused, match="disagree"):
        robot.set_gripper("right", robot.CLOSE)
    assert ledger.records[-1].env_steps == 0
    assert ledger.memory.physical_epoch == 0
    assert json.loads(ledger.audit.path.read_text())["kind"] == "rejected"


def test_lite_audit_records_stale_goal_without_vetoing_close(robot, tmp_path):
    robot._lite_mode = True
    ledger = _audit_robot(robot, tmp_path)
    ledger.preview_plan = lambda: dict(milestone_id=2)
    robot.set_gripper("right", robot.CLOSE)
    assert ledger.records[-1].env_steps > 0 and ledger.motion_pause is None
    row = json.loads(ledger.audit.path.read_text())
    assert row["kind"] == "warning" and "disagree" in row["issue"]


def test_only_approved_cleanup_can_home_without_unfinished_goal_selection(robot, tmp_path):
    ledger = _audit_robot(robot, tmp_path, current=None)
    tools = ArmToolkit(robot, workspace=tmp_path, images=False)
    result = tools.execute_tool("python", {"code": "robo.home()"})
    assert "motion_pause" in result.result
    tools.review_give_up = lambda *args: dict(approved=False)
    assert not tools.execute_tool("give_up", {"reason": "blocked"}).result["give_up_review"]["approved"]
    tools.review_give_up = lambda *args: dict(approved=True)
    r = tools.execute_tool("give_up", {"reason": "blocked"})
    assert "home" in r.result
    rows = [json.loads(z) for z in ledger.audit.path.read_text().splitlines()]
    assert [z["kind"] for z in rows] == ["rejected", "check"]
    assert rows[-1]["approved_home"]


def test_paused_final_hold_stays_a_tool_error(robot, tmp_path):
    _audit_robot(robot, tmp_path, current=None)
    tools = ArmToolkit(robot, workspace=tmp_path, images=False)
    r = tools.execute_tool("finish", {"status": "success"})
    assert not r.ok and "unfinished" in r.result["error"]
    assert not tools.finish


def test_identity_and_camera_input_errors_stop_without_motion_diagnosis(robot, tmp_path):
    ledger = robot._ledger
    ledger.memory.enable_graph()
    tools = ArmToolkit(robot, workspace=tmp_path, images=False)
    for code, hint in [
        ("robo.locate('block')", "Inventory empty"),
        ("robo.objects(['block']); robo.observe('block', evidence='initial view')", "camera"),
        ("robo.locate('yellow block')", "O1='block'"),
        ("robo.protect('yellow', [0,0,0], [1,1,1])", "aliases="),
    ]:
        result = tools.execute_tool("python", {"code": code + "; robo.wait(1)"})
        assert not result.ok and hint in result.result["exception"]
        assert not result.result.get("motion_pause") and not result.review_images
        if "robo.objects(" in code:
            assert "locate/protect" in result.result["scene_memory"]["usage"]
    assert not any(r.stateful for r in ledger.records)
    assert ledger.memory.entities == {"block": "O1"}
    assert ledger.memory.lookup("yellow") is None


def test_bad_identity_after_motion_keeps_the_review(robot, tmp_path):
    _audit_robot(robot, tmp_path)
    tools = ArmToolkit(robot, workspace=tmp_path, images=False)
    result = tools.execute_tool("python", {"code": "robo.wait(1); robo.locate('unknown')"})
    assert not result.ok and result.result["motion_pause"]["action"] == "python"
    assert "Unknown object" in result.result["exception"]


def test_stationary_keep_gives_an_actionable_error_without_dispatch(robot, tmp_path):
    ledger = _audit_robot(robot, tmp_path)
    tools = ArmToolkit(robot, workspace=tmp_path, images=False)
    result = tools.execute_tool("python", {"code":
        "robo.move_both(left=dict(gripper=robo.KEEP), right=dict(gripper=robo.OPEN))"})
    assert not result.ok and "left=dict(hold=True)" in result.result["exception"]
    assert not any(r.stateful for r in ledger.records)


@pytest.mark.parametrize("arm,other", [("left", "right"), ("right", "left")])
@pytest.mark.parametrize("dual", [True, False])
def test_advertise_contact_on_actual_entry_before_same_cell_closure(graph, arm, other, dual):
    from .test_scene_memory import box, call

    name = "handle bar/edge"
    box(graph, name)
    graph.set_context(cell=2)
    spec = dict(xyz=[0., .1, .8], gripper=0, grasp=dict(
        contacts=[[0., .06, .8], [0., .14, .8]], width_mm=80., error_mm=1.))
    args = {arm: spec, other: dict(hold=True)} if dual else dict(spec, arm=arm)
    args["contact"] = dict(arm=arm, body="gripper", obstacle=name, start=.9)
    call(graph, "move_both" if dual else "move_pose", args, dict(reached=True, step=2), n=10)
    hint = graph.memory.notice()["updates"][0]
    assert hint["arm"] == arm and hint["step"] == 2 and "grasp_check" in hint["next"]
    assert hint["stationary_contact"] == dict(args["contact"], start=0)
    assert args["contact"]["start"] == .9 and not graph.memory._holds
    graph.set_context(cell=3)
    call(graph, "grasp_check", dict(arm=arm), dict(status="ready", arm=arm, step=2))
    failed = call(graph, "grip", dict(arm=arm, gripper=1),
                  dict(step=3, steps_used=0, blocked=True, collision=dict(arm=arm, obstacle="stand")),
                  n=0, ok=False)
    graph.memory.refusal(failed)
    notice = graph.memory.notice()["updates"][0]
    assert notice["step"] == 3 and "grasp_check" in notice["next"]
    assert "stationary_contact" not in notice and "stand" not in notice["next"]
    assert not graph.memory._holds and graph.memory.physical_epoch == 1


@pytest.mark.parametrize("case", ["zero", "missed", "other", "no_geometry", "payload",
                                 "handoff", "slide", "replaced", "withdrawn", "truncated"])
def test_no_entry_hint_for_unrelated_or_obsolete_contacts(graph, case):
    from .test_scene_memory import box, call

    box(graph, "O1")
    graph.set_context(cell=2)
    args = dict(arm="right", xyz=[0., .1, .8], gripper=0,
                contact=dict(arm="right", body="gripper", obstacle="O1", start=.85))
    if case != "no_geometry":
        args["grasp"] = dict(width_mm=40.)
    if case == "other":
        args["contact"]["arm"] = "left"
    if case == "payload":
        args["contact"]["body"] = "payload"
    if case == "handoff":
        args["handoff"] = dict(stage="approach")
    result = dict(step=1, reached=case != "missed", truncated=case == "truncated")
    if case == "slide":
        result["slide"] = dict(object="O1", status="unconfirmed")
    call(graph, "move_pose", args, result, n=0 if case == "zero" else 4)
    if case == "replaced":
        box(graph, "O1", x=.4)
    if case == "withdrawn":
        call(graph, "move_pose", dict(arm="right", xyz=[0, .1, 1.]), dict(step=2, reached=True), n=3)
    assert "stationary_contact" not in str(graph.memory.notice())


def test_ready_is_not_contact_permission_and_unconfirmed_closure_is_reported(graph):
    from .test_scene_memory import box, call

    box(graph, "O1")
    graph.set_context(cell=2)
    call(graph, "grasp_check", {"arm": "right"}, dict(status="ready", arm="right", step=0))
    note = graph.memory.notice()["updates"][0]
    assert "Contact is per motion" in note["next"]
    assert not graph.memory._holds
    args = dict(left=dict(hold=True), right=dict(gripper=1),
                contact=dict(arm="right", body="gripper", obstacle="O1", start=0))
    call(graph, "move_both", args, dict(step=1, arms={"right": dict(holding=None, opening=.185, gap_mm=0.)}), n=5)
    notice = graph.memory.notice()["updates"]
    assert len(notice) == 1 and notice[0]["closure"] == "unconfirmed"
    assert graph.memory._holds["right"]["closure_stop"] is False
    review = graph.memory.review_context(1)["arms"]["right"]
    assert review["closure"] == "unconfirmed" and review["measured_gap_mm"] == 0
    assert not graph.memory._holds.get("left")
    graph.memory._notices = {"registration": "registered", "projection": "check view",
                             "object": dict(entity="O1"), **graph.memory._notices}
    assert graph.memory.notice()["updates"] == [notice[0], "registered", "check view"]


@pytest.mark.parametrize("arm,other", [("left", "right"), ("right", "left")])
@pytest.mark.parametrize("dual", [True, False])
def test_no_closure_stop_survives_actual_motion_summary(robot, tmp_path, arm, other, dual):
    ledger = _audit_robot(robot, tmp_path)
    tools = ArmToolkit(robot, workspace=tmp_path, images=False)
    code = (f"robo.move_both({arm}=dict(gripper=robo.CLOSE), {other}=dict(hold=True))"
            if dual else f"robo.set_gripper('{arm}', robo.CLOSE)")
    answer = tools.execute_tool("python", {"code": code})
    assert answer.ok, answer.result
    motion = next(r for r in ledger.records if r.stateful)
    result = motion.summary["arms"][arm] if dual else motion.summary
    assert motion.env_steps > 0 and result["holding"] is None
    assert "holding" not in motion.summary["arms"][other]
    notices = answer.result["scene_memory"]["updates"]
    assert [(n["arm"], n["closure"]) for n in notices] == [(arm, "unconfirmed")]
    assert "measured_gap_mm" not in notices[0]  # Controller setpoint is not joint feedback.
    assert not ledger.memory.watched_arms()


def test_confirmed_closure_clears_ready_hint(graph):
    from .test_scene_memory import box, call, close

    box(graph, "O1")
    graph.set_context(cell=2)
    call(graph, "grasp_check", {"arm": "right"}, dict(status="ready", arm="right", step=0))
    close(graph, name="O1")
    assert graph.memory.notice() is None and graph.memory._holds["right"]["closure_stop"]


def test_graph_gate_matches_frozen_decision_and_explicit_goals(graph, tmp_path):
    audit = IterationAudit(tmp_path)
    graph.audit = audit
    memory = graph.memory
    action = graph.open("move_both", {}, stateful=True, milestones={"left": 1, "right": 2})
    assert not audit.before_motion(graph, action)
    memory.declare(["pad"])
    assert audit.before_motion(graph, action)
    bad = graph.open("move_both", {}, stateful=True, milestones={"left": 1, "right": 8})
    assert audit.before_motion(graph, bad)
    rows = [json.loads(s) for s in audit.path.read_text("utf8").splitlines()]
    assert [r["kind"] for r in rows] == ["check", "rejected", "rejected"]
    assert not memory.physical_epoch


def test_failed_candidate_is_traced_without_invalidating_other_routes(graph, tmp_path):
    audit = IterationAudit(tmp_path)
    audit.preview(graph, SimpleNamespace(index=1, tool="preview_routes"), {"routes": [
        {"feasible": False, "reason": "blocked"}, {"feasible": True, "predicted_reached": True}
    ]})
    row = json.loads(audit.path.read_text("utf8"))
    assert row["candidates"][0]["reason"] == "blocked" and row["candidates"][1]["feasible"]
    assert not graph.motion_pause


def test_pickup_midroute_does_not_count_as_a_loaded_preview(graph):
    from .test_scene_memory import box

    box(graph, "O1")
    graph.set_context(cell=2)
    route = [
        dict(right=dict(xyz=[0, 0, 1])),
        dict(right=dict(grasp={"width_mm": 30}),
             contact=dict(body="gripper", arm="right", obstacle="O1")),
        dict(right=dict(xyz=[0, 0, 1])),
        dict(right=dict(xyz=[0.1, 0, 1])),
    ]
    graph.memory.pickup_options(1, [route])
    hint = graph.memory.notice()["updates"][0]
    assert "preview_transport" in hint["next"]
    assert "segments[:2]" in hint["unloaded_preview"] and "segments[2:]" in hint["unloaded_preview"]
    assert not graph.memory._holds
    graph.set_context(cell=3)
    graph.memory.pickup_options(1, [route])
    assert graph.memory.notice() is None
