"""Loss feedback is about one measured attempt, never a restriction on another goal."""

import json

import pytest

from GCWM.lite_summary import build_summary

from .test_auto_action_checks import episode as _episode
from .test_scene_graph import graph as _graph
from .test_scene_memory import box, call, close

episode, graph = _episode, _graph


def pickup(log, arm, *, target="O1", entry="O1", lite=True):
    log.memory.lite_mode = lite
    box(log, entry)
    if target != entry:
        box(log, target)
    contact = dict(arm=arm, body="gripper", obstacle=entry)
    pose = dict(xyz=[0, 0.1, 0.8], pitch=34, yaw=-5, roll=10, path="line")
    call(log, "move_pose", dict(arm=arm, contact=contact, **pose),
         dict(step=1, reached=True, arms={arm: dict(gap_mm=68)}), n=2)
    log.set_context(cell=2)
    call(log, "grip", dict(arm=arm, contact=dict(contact, obstacle=target), gripper=1),
         dict(step=2, holding=True, arms={arm: dict(tcp_xyz=[0, 0.1, 0.801], gap_mm=43)}),
         n=2, owners={arm: 1})


def alert(log, arm, *, gap=0):
    call(log, "wait", {}, dict(step=3, grasp_alerts={
        arm: dict(kind="gap_collapse", gap_mm=gap, initial_gap_mm=42.9)
    }), n=2)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_loss_feedback_carries_measured_gap_and_command_separately(graph, arm):
    pickup(graph, arm)
    alert(graph, arm)
    m = graph.memory
    report = m.notice()
    update = next(i for i in report["updates"] if i.get("lost_pick"))
    loss = update["lost_pick"]
    assert loss["entity"] == "O1" and loss["arm"] == arm
    assert loss["entry_command"] == dict(pitch=34, yaw=-5, roll=10, path="line")
    assert [loss[k] for k in ("entry_gap_mm", "close_gap_mm", "gap_mm")] == [68, 43, 0]
    assert loss["close_tcp_m"] == [0, 0.1, 0.801] and "recovery" in update
    motion = dict(grasp_alerts={arm: dict(kind="gap_collapse"), "other": dict(kind="shift")})
    summary = build_summary([dict(role="tool", content=json.dumps(dict(scene_memory=report, motion=motion)))])
    assert all(field in summary for field in ("lost_pick", "O1", "entry_command", "close_gap_mm"))
    assert summary.count("gap_collapse") == 1 and "shift" in summary
    m.loss(arm, 3)
    snapshot = m.version
    key = "last_grasp_loss/O1"
    assert key in m.read("O1")["facts"] and key not in m.read("O3")["facts"]
    close(graph, arm, name="O1")
    assert key not in m.read("O1")["facts"] and key in m.read("O1", snapshot)["facts"]


def test_entry_cannot_be_transferred_to_another_subject(graph):
    pickup(graph, "right", target="O3")
    alert(graph, "right")
    facts = graph.memory.read("O3")["facts"]
    assert "entry_command" not in facts["last_grasp_loss/O3"]
    assert "last_grasp_loss/O1" not in graph.memory.read("O1")["facts"]


def test_blocked_reports_do_not_repeat_or_span_motion(graph):
    pickup(graph, "left")
    alert(graph, "left")
    m = graph.memory
    m.reported_issue(1)
    call(graph, "wait", {}, dict(step=4), n=1)
    graph.set_context(cell=3)
    m.reported_issue(2)
    assert m.notice() is None
    graph.set_context(cell=4)
    m.reported_issue(1)
    assert m.notice()["updates"][0]["reported_without_matching_loss"] == ["M2"]
    graph.set_context(cell=5)
    m.reported_issue(1)
    m.reported_issue(2)
    assert m.notice() is None


def test_referencing_same_lost_object_does_not_suggest_an_untried_subject(graph):
    pickup(graph, "left")
    alert(graph, "left")
    graph.set_context(cell=3)
    m = graph.memory
    m.sync_plan(dict(next_id=1, milestones=[
        dict(id=1, status="active", target="pick", refs=["O1"]),
        dict(id=2, status="active", target="transport", refs=["O1", "O3"]),
    ]))
    m.reported_issue(1)
    m.reported_issue(2)
    assert m.notice() is None


@pytest.mark.parametrize("lite,gap", [(True, 2), (False, 0)])
def test_ambiguous_signals_and_full_policy_keep_original_feedback(graph, lite, gap):
    pickup(graph, "right", lite=lite)
    alert(graph, "right", gap=gap)
    assert "last_grasp_loss/O1" not in graph.memory.read("O1")["facts"]
    graph.memory.reported_issue(1)
    graph.memory.reported_issue(2)
    assert not any("grasp_loss_on" in u for u in graph.memory.notice()["updates"])


def test_actor_blocked_marks_keep_control_and_separate_measured_loss(episode):
    import harness.events

    episode.robot._lite_mode = True
    log = episode.robot._ledger
    m = log.memory
    m.declare(["first", "base", "second"])
    harness.events.bind(episode.recorder, scene=m)
    episode.plan.add_milestone(target="mount one", refs=[("O1", "on", "O2")])
    episode.plan.add_milestone(target="mount two", refs=["O3", "O2"])
    pickup(log, "right")
    alert(log, "right")
    m.loss("right", 3)
    result = episode.run("""
import harness
p = harness.Plan()
print(p.mark(1, 'blocked', note='grip lost')['status'])
print(p.mark(2, 'blocked', note='looks identical')['status'])
p.set_next(2)
""")
    assert result.ok, result.result
    notes = result.result["scene_memory"]["updates"]
    scope = next(u for u in notes if "grasp_loss_on" in u)
    assert scope["grasp_loss_on"] == ["O1"] and scope["reported_without_matching_loss"] == ["M2"]
    assert result.result["stdout"].split() == ["active", "active"]
    assert episode.actions == [] and m.active_goal == 2
