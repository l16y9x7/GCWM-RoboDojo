"""An alternative in a preview does not transfer a goal or a grip authorization."""

import pytest

from .test_preview_history import blocked, waypoint
from .test_scene_graph import graph as _graph
from .test_scene_memory import box, call, close
from .test_transport_preview import _sized_pick
from .test_transport_preview import station as _station

graph, station = _graph, _station


def _plan(log):
    box(log, "short item")
    box(log, "handle bar")
    log.preview_plan = lambda: dict(milestone_id=1, milestone_target="mount")


def _route(name="short item", *, arm="right", body="gripper", grasp=True):
    end = waypoint(.02, arm=arm)
    end["contact"] = dict(arm=arm, body=body, obstacle=name, start=.85)
    if grasp:
        end[arm]["grasp"] = dict(width_mm=30)
    return [waypoint(.01, arm=arm), end]


def _record(log, *routes):
    log.record_previews([blocked(0) for _ in routes], routes, starts={}, skill=None)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_off_goal_pickup_does_not_diagnose_the_previous_item(graph, arm):
    _plan(graph)
    for cell in range(2, 5):
        graph.set_context(cell=cell)
        _record(graph, _route(arm=arm))
        if cell == 2:
            note = graph.memory.notice()["updates"][0]
            assert note["pickup"] == "O3" and note["current_milestone"] == 1
        else:
            assert not graph.memory.notice()
        assert graph.finish_previews(eligible=True) is None
    assert graph.memory._current == 1 and not graph.recall_previews()
    row, = graph.recall_previews("O3")
    assert row["milestone_id"] is None and row["failed"] == 3
    assert row["target"] == "short item" and row["purpose"] == "pickup"
    assert graph.preview_feedback(stopped=True)[0] == row


def test_candidate_split_and_explicit_setup_focus(graph):
    _plan(graph)
    graph.set_context(cell=2)
    _record(graph, _route(), _route("handle bar"))
    assert not graph.preview_search.only_blocked
    assert graph.recall_previews()[0]["failed"] == 1
    assert graph.recall_previews("O3")[0]["failed"] == 1
    graph.set_preview_focus("O3", "clear space")
    for cell in range(3, 6):
        graph.set_context(cell=cell)
        _record(graph, _route())
        stall = graph.finish_previews(eligible=True)
    assert stall["milestone_id"] == 1 and stall["purpose"] == "clear space"
    assert graph.recall_previews()[0]["failed"] == 3


@pytest.mark.parametrize("route", [
    _route("handle bar"), _route(body="payload"), _route(grasp=False),
    _route("unregistered"), _route() + _route("handle bar"),
])
def test_no_pickup_inference_from_ambiguous_or_unbound_contact(graph, route):
    _plan(graph)
    for cell in range(2, 5):
        graph.set_context(cell=cell)
        _record(graph, route)
        stall = graph.finish_previews(eligible=True)
    assert stall["target"] == "mount" and stall["blocked_cells"] == 3


def test_off_goal_transport_keeps_actual_subject_and_preview_result(station):
    robot, host, env = station
    log = robot._ledger
    log.memory.declare(["part", "stand"])
    log.memory.sync_plan(dict(next_id=1, milestones=[
        dict(id=1, status="active", target="move", refs=["stand"]),
    ]))
    log.preview_plan = lambda: dict(milestone_id=1, milestone_target="move")
    plan = _sized_pick(robot, "right")
    log.set_context(cell=3)
    plan.update(retreat=None, next_approach=None, carry=plan["carry"][:2])
    assert robot.preview_transport(**plan)["predicted_reached"] and not env.step_count
    fact = robot.memory("part")["facts"]["transport/O1/right/passed"]
    assert fact["entity"] == "O1" and fact["milestone_id"] is None and not fact["refs"]
    assert not log.memory.review_context(1).get("strategy_history")


def test_new_pinch_retires_old_release_and_refusal_only_for_that_arm(graph):
    m = graph.memory
    for arm, name, mid in [("right", "O1", 1), ("left", "O3", 2)]:
        graph.set_context(cell=mid)
        box(graph, name)
        close(graph, arm, mid, name)
        m.evidence_attempt(arm, "release", 1, "inspect support")
        m.evidence_attempt(arm, "release", 1)
        refusal = call(graph, "grip", dict(arm=arm, gripper=-1),
                       dict(reason="blocked", blocked=True, steps_used=0), n=0, ok=False)
        m.refusal(refusal)
    old = m.version
    keys = {"strategy/1/right/release", "refusal/right/O1"}
    assert keys <= m.read("O1", old)["facts"].keys()
    graph.set_context(cell=3)
    call(graph, "grip", dict(arm="right", gripper=-1), dict(step=2, opening=1.), n=4)
    close(graph, "right", 1, "O1")
    assert not keys.intersection(m.read("O1")["facts"])
    assert keys <= m.read("O1", old)["facts"].keys()
    assert "refusal/left/O3" in m.read("O3")["facts"]
    assert "strategy/2/left/release" in m.read("O3")["facts"]
    graph.set_context(cell=4)
    call(graph, "preview_both", {}, owners={"right": 1})
    refs = m.archive()["decisions"][-1]["inputs"]
    assert all(m.read("O1", old)["facts"][k]["relation_id"] not in refs for k in keys)
