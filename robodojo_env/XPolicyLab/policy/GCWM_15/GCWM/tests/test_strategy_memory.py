"""Planning diagnostics use episode evidence, independent of task and simulator budgets."""

from copy import deepcopy
import json

import pytest

from GCWM._backend import ContactEvidenceRequired, ToolError
from GCWM._robot import motion_command
from GCWM.arms import ArmResult
from GCWM.execution_review import actor_code_note, review_messages

from .test_scene_graph import graph
from .test_scene_memory import box, call, close
from .test_transport_preview import _plan, _sized_pick, _step, station


def _entry_history(graph, name="handle bar/edge", arm="right"):
    return [dict(milestone_id=1, current_state=True, geometry_version=graph.memory.geometry,
                 failed=1, allowed_contacts=[dict(arm=arm, body="gripper", obstacle=name, start=.9)])]


def test_stalled_pickup_geometry_uses_only_current_target_envelope(graph):
    m = graph.memory
    box(graph, "handle bar/edge", x=-.04)
    box(graph, "O1/opposite", x=.04)
    box(graph, "stand", x=.46)
    box(graph, "short item", x=.8)
    start = deepcopy(m.archive())
    rows = _entry_history(graph)
    info = m.preview_geometry(1, rows)
    assert info["max_jaw_gap_mm"] == 88
    assert info["proxy_world_span_mm"] == {"O1": [200., 80., 50.]}
    assert "Estimated" in info["note"] and m.archive() == start
    disputed = [dict(rows[0], bounds_recheck={"hits": 1})]
    assert "Remeasure" in m.preview_geometry(1, disputed)["note"]
    assert not m.preview_geometry(2, rows)
    assert not m.preview_geometry(1, _entry_history(graph, "short item"))
    assert not m.preview_geometry(1, [dict(rows[0], current_state=False)])
    assert not m.preview_geometry(1, [dict(rows[0], skill="slide")])
    assert not m.preview_geometry(1, [dict(rows[0], allowed_contacts=[])])
    call(graph, "scene", dict(op="unprotect", name="O1/opposite"))
    assert not m.preview_geometry(1, rows)
    spans = m.preview_geometry(1, _entry_history(graph))["proxy_world_span_mm"]
    assert spans == {"O1": [120., 80., 50.]}


def test_displaced_proxy_is_not_grasp_geometry_or_automatically_removed(graph):
    m = graph.memory
    box(graph, "O1")
    box(graph, "stand")
    assert m.preview_geometry(1, _entry_history(graph, "O1"))
    before = deepcopy(m.boxes)
    close(graph, arm="left", name="O1")
    assert not m.preview_geometry(1, _entry_history(graph, "O1", "right"))
    assert not m.preview_geometry(1, _entry_history(graph, "stand", "left"))
    m.loss("left", 1)
    assert m.boxes == before
    assert not m.preview_geometry(1, _entry_history(graph, "O1"))
    box(graph, "O1")
    assert m.preview_geometry(1, _entry_history(graph, "O1"))
    m.observe("O1", evidence="cam_head", orientation="tilted", changed=True)
    assert not m.preview_geometry(1, _entry_history(graph, "O1"))
    assert m.boxes == before


def _activate(robot):
    memory = robot._ledger.memory
    memory.declare(["part", "stand"])
    memory.sync_plan(dict(next_id=1, milestones=[
        dict(id=1, status="active", target="seat", refs=[("part", "on", "stand")]),
    ]))
    return memory


@pytest.mark.parametrize("arm", ["left", "right"])
def test_staging_checks_transport_without_release(station, arm):
    robot, host, env = station
    memory = _activate(robot)
    plan = _sized_pick(robot, arm)
    plan.update(retreat=None, next_approach=None, carry=plan["carry"][:2])
    saved = deepcopy((host._scene, plan, env.grip))
    robot._ledger.set_context(cell=3)
    robot.preview_routes([plan["approach"]])
    assert "preview_transport" in memory.notice()["updates"][0]["next"]
    result = robot.preview_transport(**plan)
    assert memory.notice() is None
    assert result["geometry_only"] and result["feasible"] and result["predicted_reached"]
    assert result["scope"] == "through_carry"
    assert not result["release_checked"] and not result["retreat_checked"]
    assert [e["stage"] for e in result["stages"]] == ["approach", "close", "carry"]
    assert "predicted_box" not in result and "next_move" not in result
    assert saved == (host._scene, plan, env.grip) and env.step_count == 0
    assert not robot._grasp_checks and not robot._loaded_arms()
    fact = robot.memory("part")["facts"][f"transport/O1/{arm}/passed"]
    assert fact["scope"] == "through_carry" and fact["geometry_only"]
    assert fact["pickup"]["xyz"] == plan["approach"][-1][arm]["xyz"]
    assert memory.review_context(1)["strategy_history"][0]["status"] == "passed"


@pytest.mark.parametrize("arm,sign", [("left", -1), ("right", 1)])
def test_next_approach_with_released_hand_checks_relocated_box(station, arm, sign):
    robot, host, env = station
    memory = _activate(robot)
    plan = _plan(robot, arm)
    saved = deepcopy((host._scene, env.grip))
    fact = f"transport/O1/{arm}/"
    for cell, (route, status) in enumerate([
        (None, "passed"),
        ([_step(.23 * sign, -.14, .90, arm)], "passed"),
        ([_step(.06 * sign, -.215, .795, arm)], "blocked"),
    ], 3):
        robot._ledger.set_context(cell=cell)
        result = robot.preview_transport(**dict(plan, next_approach=route))
        assert result["next_approach_checked"] == (route is not None)
        assert result["feasible"] == (status == "passed")
        record = memory.read("part")["facts"][fact + status]
        assert record["next_approach_checked"] == (route is not None) and record["geometry_only"]
        if status == "blocked":
            assert result["failed_stage"] == "next_approach"
            assert result["collision"]["obstacle"] == "part" and result["collision"]["arm"] == arm
        assert (host._scene, env.grip) == saved and env.step_count == 0
        assert not robot._loaded_arms() and not robot._grasp_checks


@pytest.mark.parametrize("change", ["same", "measured", "completed", "different_arm", "checked"])
def test_followup_notice_requires_current_related_blocker(station, change):
    robot, _, env = station
    memory = _activate(robot)
    memory.declare(["peer"])
    memory.sync_plan(dict(next_id=1, milestones=[
        dict(id=1, status="active", target="move", refs=["part"]),
        dict(id=2, status="completed" if change == "completed" else "active",
             target="pick", refs=["peer"]),
    ]))
    request = _plan(robot)
    request["object_name"] = request.pop("name")
    robot.protect("peer", [-.20, .10, .85], [.03] * 3)
    memory.begin_cell()
    memory.transport_result(request, dict(feasible=False, failed_stage="approach",
                                          collision=dict(obstacle="peer")))
    if change == "measured":
        robot.protect("peer", [-.23, .10, .85], [.03] * 3)
    if change == "different_arm":
        request["arm"] = "left"
    memory.begin_cell()
    passed = dict(feasible=True, predicted_reached=True, next_approach_checked=change == "checked")
    memory.transport_result(request, passed)
    if change == "same":
        note, = memory.notice()["updates"]
        assert note["blocked_by"] == "O3" and "next_approach" in note["next"]
        memory.transport_result(request, dict(passed, next_approach_checked=True))
        assert memory.notice() is None
        memory.begin_cell()
        memory.transport_result(request, passed)
    assert not memory.notice() and not env.step_count


def test_staging_retains_collision_and_rejects_implicit_release(station):
    robot, host, env = station
    memory = _activate(robot)
    plan = _plan(robot)
    plan["retreat"] = None
    with pytest.raises((ToolError, ValueError), match="retreat"):
        robot.preview_transport(**plan)
    plan["next_approach"] = None
    robot.protect("stand", [0.10, -0.177, 0.877], [0.009, 0.009, 0.011], 0.001)
    robot._ledger.preview_plan = lambda: {"milestone_id": 1}
    for cell in (3, 4, 5):
        robot._ledger.set_context(cell=cell)
        result = robot.preview_transport(**plan)
        assert result["failed_stage"] == "carry" and result["collision"]["obstacle"] == "stand"
        assert not result["release_checked"] and not result["feasible"]
        assert bool(robot._ledger.finish_previews(eligible=True)) == (cell == 5)
    assert not env.step_count and not host._primitives._holds
    assert memory.read("part")["facts"]["transport/O1/right/blocked"]["failed_stage"] == "carry"
    with pytest.raises((ToolError, ValueError)):
        robot.preview_transport(**{**plan, "retreat": []})


def test_pickup_hint_before_first_success_once_and_never_for_partial_box(graph):
    box(graph, "O1")
    graph.set_context(cell=2)
    contact = dict(arm="left", obstacle="O1", body="gripper")
    route = [[dict(left=dict(grasp={"width_mm": 26}), contact=contact)]]
    graph.memory.pickup_options(1, route)
    assert graph.memory.notice()["updates"][0]["entity"] == "O1"
    graph.set_context(cell=3)
    graph.memory.pickup_options(1, route)
    assert graph.memory.notice() is None
    box(graph, "O1/edge")
    graph.set_context(cell=4)
    graph.memory.pickup_options(2, route)
    assert graph.memory.notice() is None


def _deny(graph, cell, arm="right", purpose="insert", *, malformed=False, step=1):
    class Request:
        _ledger = graph

        @motion_command
        def check(self):
            raise ContactEvidenceRequired(arm, purpose, step, f"edge {cell}", argument_error=malformed)

    graph.set_context(cell=cell)
    with pytest.raises(ContactEvidenceRequired):
        Request().check()
    return graph.memory.notice()


def test_repeated_check_recovery_keeps_authority_separate(graph):
    box(graph, "O1")
    close(graph, mid=1, name="O1")
    assert not _deny(graph, 2)
    assert not _deny(graph, 3, malformed=True)
    assert not _deny(graph, 4, "left")
    assert not _deny(graph, 5, purpose="release")
    issue = _deny(graph, 6)["updates"][0]
    assert issue["entity"] == "O1" and issue["repeated"] == 2
    assert graph.motion_pause["kind"] == "contact_evidence_required"
    assert graph.memory.review_context(1)["strategy_history"][0]["attempts"] == 2
    assert not graph.memory.review_context(2).get("strategy_history")
    snap = graph.memory.version
    graph.set_context(cell=7)
    call(graph, "contact_check", {}, dict(status="ready", arm="right", purpose="insert", step=1))
    key = "strategy/1/right/insert"
    assert graph.memory.read("handle bar", snap)["facts"][key]["status"] == "needs_evidence"
    assert graph.memory.read("O1")["facts"][key]["status"] == "check_accepted"
    assert not graph.memory.review_context(1).get("strategy_history")
    assert not _deny(graph, 8)
    assert _deny(graph, 9, purpose="release")["updates"][0]["purpose"] == "release"


def test_new_view_keeps_unresolved_strategy_but_new_grasp_starts_over(graph):
    box(graph, "O1")
    close(graph, mid=1, name="O1")
    for step in range(1, 5):
        if step > 1:
            graph.set_context(cell=step + 1)
            call(graph, "move_pose", dict(arm="left", xyz=[0, 0, 0.9]), dict(step=step), n=3)
        notice = _deny(graph, step + 1, step=step)
        if step < 4:
            assert notice is None
    assert notice["updates"][0]["at_endpoint"] == 1
    assert notice["updates"][0]["repeated"] == 4
    graph.set_context(cell=6)
    close(graph, mid=1, name="O1")
    assert not _deny(graph, 7)


def test_structured_slide_failure_preserves_focus_but_records_actual_operation(graph):
    stall = dict(milestone_id=1, target="handle bar", purpose="try another grasp")
    route = [dict(left=dict(hold=True), right=dict(xyz=[.2, .1, .8]),
                  contact=dict(arm="right", body="gripper", obstacle="O1", start=0))]
    failed = dict(feasible=False, predicted_reached=False, reason="edge too far")
    slide = dict(failed, slide=dict(status="blocked", object="O1"))
    for first, second in [(failed, slide), (slide, failed)]:
        graph.preview_history.record([first, second], [route, route], cell=4, **stall)
        history = graph.preview_history.summary(**stall)
        assert len(history) == 2
        graph.memory.remember_search(stall, history, "check the edge")
        fact = graph.memory.read("O1")["facts"]["strategy/1/search"]
        assert fact["entity"] == "O1" and fact["status"] == "preview_only"
        if second is slide:
            assert fact["purpose"] == "slide" and fact["focus"]["purpose"] == stall["purpose"]
        else:
            assert fact["purpose"] == stall["purpose"] and "focus" not in fact


def test_prior_bounds_notice_survives_a_mixed_stall_but_expires_on_edit(graph):
    memory = graph.memory
    graph.set_context(cell=2)
    stall = dict(milestone_id=1, target="handle bar", purpose="carry", blocked_cells=3)
    notice = dict(hits=2, last_obstacle="handle bar", next="Recheck outer extent.")
    memory.remember_search(stall, [dict(current_state=True, last_reason="gap too small",
                                       bounds_recheck=notice)], "retry")
    row = memory.review_context(1)["strategy_history"][0]
    assert row["bounds_recheck"] == notice and row["constraint"] == "gap too small"
    row["bounds_recheck"]["hits"] = 0
    assert memory._prior_search(1)["bounds_recheck"]["hits"] == 2
    assert "strategy_history" not in memory.review_context(2)
    box(graph, "O1")
    assert "bounds_recheck" not in memory._prior_search(1)
    assert "strategy_history" not in memory.review_context(1)


def test_search_diagnosis_is_scoped_and_only_advisory(graph):
    memory = graph.memory
    graph.set_context(cell=2)
    stall = dict(milestone_id=1, target="handle bar", purpose="carry", blocked_cells=3)
    memory.remember_search(stall, [dict(last_reason="obstructed", current_state=True),
                                   dict(last_reason="older", current_state=True)], "raise first")
    key = "strategy/1/search"
    row = memory.read("O1")["facts"][key]
    assert row["status"] == "preview_only" and row["constraint"] == "obstructed"
    assert key not in memory.read("O3")["facts"]
    assert "strategy_history" not in memory.review_context(2)
    assert not memory._holds and not memory.physical_epoch
    plan = dict(next_id=2, milestones=[
        dict(id=1, status="active", target="mount", refs=[("O1", "on", "stand")]),
        dict(id=2, status="active", target="move", refs=["short item"]),
    ])
    memory.sync_plan(plan)
    assert memory.notice()["updates"][0]["deferred"] == 1
    graph.set_context(cell=3)
    memory.sync_plan(dict(plan, next_id=1))
    assert memory.notice()["updates"][-1]["suggestion"] == "raise first"
    box(graph, "O1")
    assert not memory._prior_search(1)["current_state"]
    assert "suggestion" not in memory._prior_search(1)
    assert "strategy_history" not in memory.review_context(1)
    plan["milestones"][0]["refs"] = ["short item"]
    memory.sync_plan(plan)
    assert "strategy_history" not in memory.review_context(1)


def test_rebinding_and_partial_box_do_not_recycle_stale_evidence(graph):
    memory = graph.memory
    box(graph, "O1/edge")
    graph.set_context(cell=2)
    memory.pickup_options(1, [[dict(left=dict(grasp={"width_mm": 20}),
                                 contact=dict(arm="left", body="gripper", obstacle="O1/edge"))]])
    assert not memory.notice()
    assert not _deny(graph, 3)
    assert _deny(graph, 4)
    memory.sync_plan(dict(next_id=1, milestones=[dict(id=1, target="move", refs=["O3"], status="active")]))
    assert "strategy_history" not in memory.review_context(1)
    assert not _deny(graph, 5)


def test_transport_alternatives_follow_event_order(graph):
    memory = graph.memory
    for angle, passed in [(30, True), (60, False), (45, True)]:
        memory.transport_result(
            dict(object_name="O1", arm="left", gap_mm=23, approach=[dict(left=dict(pitch=angle))],
                 carry=[dict(left=dict(xyz=[0, 0, 0.9]))]),
            dict(feasible=passed, predicted_reached=passed),
        )
    history = memory.review_context(1)["strategy_history"]
    assert [item["pickup"]["pitch"] for item in history] == [60, 45]
    assert [item["status"] for item in history] == ["blocked", "passed"]


def test_actor_note_is_optional_and_separate_from_evidence():
    code = """a = '# string'  # inline
'''hidden
# string too
'''
# Compare orientations
pass"""
    assert actor_code_note(code) == "Compare orientations"
    assert actor_code_note("a = '# data'\n(") is None
    assert actor_code_note(None) is None
    assert len(actor_code_note("# " + "x"*500)) == 200
    for intent in ("", "Try a new angle"):
        review = review_messages(ArmResult({}), 1, None, None, intent, {}, [], [], actor_code=code)
        data = json.loads(review[1]["content"][0]["text"])
        assert data.get("actor_intent", "") == intent
        assert ("unverified_actor_comment" in data) == (not intent)
        assert not data.get("current_rgb_measurements")
