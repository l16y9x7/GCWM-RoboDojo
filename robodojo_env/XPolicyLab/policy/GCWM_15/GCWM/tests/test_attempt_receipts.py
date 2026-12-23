"""Episode-local receipts. Never convert a jaw reading or actor hypothesis into a grasp verdict."""

from copy import deepcopy

import pytest

from .test_recovery_memory import trial
from .test_scene_graph import graph as _graph
from .test_scene_memory import box, call, measure

graph = _graph


def entry(log, arm="left", oid=None, mid=1, *, pick=None):
    log.memory.lite_mode = True
    specs = {arm: dict(xyz=[0.04, 0.1, 0.82], pitch=55, yaw=20)}
    if oid:
        box(log, oid)
        specs["contact"] = dict(arm=arm, body="gripper", obstacle=oid)
    if pick:
        specs[arm]["pick"] = pick
    call(
        log,
        "move_both",
        specs,
        dict(step=2, reached=True, arms={arm: dict(gap_mm=48)}),
        n=3,
        owners={arm: mid},
    )


def pinch(log, arm="left", oid=None, mid=1, *, gap=None, opening=0.0, steps=3, **kwargs):
    command = dict(arm=arm, gripper=1)
    if oid:
        command["contact"] = dict(arm=arm, body="gripper", obstacle=oid)
    out = dict(opening=opening, holding=None, tcp_xyz=[0.04, 0.1, 0.819])
    if gap is not None:
        out["gap_mm"] = gap
    call(log, "grip", command, dict(step=3, arms={arm: out}, **kwargs), n=steps, owners={arm: mid})


def reopen(log, arm="left", mid=1):
    call(
        log,
        "grip",
        dict(arm=arm, gripper=-1),
        dict(step=4, arms={arm: dict(opening=1.0, holding=False)}),
        n=2,
        owners={arm: mid},
    )


@pytest.mark.parametrize("arm", ["left", "right"])
def test_zero_opening_is_not_a_loss_or_an_authorization(graph, arm):
    mem = graph.memory
    graph.set_context(cell=8)
    entry(graph, arm, "O1")
    graph.set_context(cell=9)
    pinch(graph, arm, "O1")
    (row,) = mem.recent_attempts(1)
    assert row["cell"] == 9 and row["step"] == 3
    assert row["feedback"] == "reported_zero_opening" and row["opening"] == 0
    assert row["basis"] == "contact_intent"
    assert "gap_mm" not in row and "support" not in row
    assert row["arm"] == arm and row["entry_gap_mm"] == 48
    assert "previous_attempt" not in mem.read("O1")
    assert "last_grasp_loss/O1" not in mem._facts
    assert not graph.motion_pause


def test_history_hydration_is_snapshot_correct_and_read_only(graph):
    m = graph.memory
    entry(graph, oid="O1")
    pinch(graph, oid="O1", gap=0)
    old = m.version
    reopen(graph)
    graph.set_context(cell=21)
    entry(graph, "right", "O1")
    pinch(graph, "right", "O1", gap=0)
    measure(graph, "O1", x=0.4)
    before = deepcopy((m.archive(), m.notice(), m._reads, m._historical_reads))
    latest = m.recent_attempts(name="handle bar")
    assert [r["arm"] for r in latest] == ["right", "left"]
    assert latest[0]["feedback"] == "zero_gap"
    assert not m.recent_attempts(1, stage="carry") and not m.recent_attempts(name="unknown")
    assert not m.recent_attempts(1, limit=0)
    assert not m.recent_attempts(2)
    assert "past_tcp_m" not in latest[0]
    latest[0]["arm"] = "left"
    assert m.recent_attempts(1, limit=1)[0]["arm"] == "right"
    assert before == (m.archive(), m.notice(), m._reads, m._historical_reads)
    historical = m.read("O1", old)["prior_attempts"]
    assert len(historical) == 1 and historical[0]["arm"] == "left"
    assert historical[0]["past_tcp_m"] == [0.04, 0.1, 0.819]
    assert "prior_attempts" not in m.read("O3")


def test_unbound_receipt_moves_only_as_goal_context_when_replanned(graph):
    m = graph.memory
    entry(graph)
    pinch(graph)
    reopen(graph)
    assert "prior_attempts" not in m.read("O1")
    goals = [
        dict(id=1, target="first", status="active", refs=["O1", "O2"]),
        dict(id=2, target="second", status="active", refs=["O3", "O2"]),
    ]
    m.sync_plan(dict(next_id=2, milestones=goals))
    assert not m.recent_attempts(2)  # a shared support says nothing about the moving subject
    goals[0]["refs"] = ["O3", "O2"]
    goals[1]["refs"] = ["O1"]
    m.sync_plan(dict(next_id=2, milestones=goals))
    (row,) = m.recent_attempts(2)
    assert row["subject"] == "unbound" and row["prior_mid"] == 1
    assert row["prior_refs"] == ["O1", "O2"] and "entity" not in row
    assert not m.recent_attempts(1) and not m.recent_attempts(name="O1")


def test_pick_description_is_intent_not_physical_evidence(graph):
    target = dict(name="O1", grasp_part="rim", approaching_direction="front", closing_axis="x")
    entry(graph, pick=target)
    pinch(graph)
    (row,) = graph.memory.recent_attempts(name="O1")
    assert (row["grasp_part"], row["pitch"], row["feedback"]) == (
        "rim",
        55,
        "reported_zero_opening",
    )
    assert graph.memory._holds["left"]["entity"] is None
    assert row["basis"] == "pick_intent"


def test_replan_does_not_promote_an_unbound_stop_to_another_target(graph):
    m = graph.memory
    trial(graph, name=None)
    m.sync_plan(
        dict(
            next_id=2,
            milestones=[
                dict(id=1, target="first", status="active", refs=["O3", "O2"]),
                dict(id=2, target="second", status="active", refs=["O1"]),
            ],
        )
    )
    assert not m.recent_attempts(2)


def test_shift_is_local_to_this_attempt_and_does_not_prove_loss(graph):
    m = graph.memory
    trial(graph)
    call(graph, "wait", {}, dict(step=3, grasp_alerts={"left": dict(kind="visual_shift")}), n=1)
    (row,) = m.recent_attempts(1)
    assert (row["stage"], row["feedback"], row["evidence_step"]) == ("hold", "possible_shift", 3)
    assert "last_grasp_loss/O1" not in m._facts
    assert "previous_attempt" not in m.read("O1")


def test_actor_report_during_carry_does_not_backdate_a_stop(graph):
    m = graph.memory
    trial(graph)
    call(
        graph,
        "move_both",
        {"left": dict(xyz=[0.03, 0.11, 0.9])},
        dict(step=3, reached=True),
        n=4,
        owners={"left": 1},
    )
    m.retry.report(m, 1)
    (row,) = m.recent_attempts(1)
    assert (row["stage"], row["feedback"], row["step"]) == ("closure", "closure_stop", 2)
    assert (row["actor_stage"], row["actor_step"]) == ("carry", 3)


def test_actor_report_does_not_replace_physical_measurement(graph):
    m = graph.memory
    trial(graph)
    call(
        graph,
        "move_both",
        dict(left=dict(xyz=[0.2, 0.2, 0.95])),
        dict(
            step=4,
            reached=True,
            lift_follow={"left": dict(close_step=2, lift_step=4, status="motion_consistent")},
        ),
        n=3,
        owners={"left": 1},
    )
    snap = m.version
    m.retry.report(m, 1)
    (row,) = m.recent_attempts(1, stage="trial_lift")
    assert row["feedback"] == "motion_consistent" and row["actor_report"] == "goal_unmet"
    assert row["gap_mm"] == 12 and "lost" not in str(row)
    assert "actor_report" not in m.read("O1", snap)["prior_attempts"][0]
    assert not graph.motion_pause


@pytest.mark.parametrize(
    "mode", ["no_action", "interrupted", "truncated", "name_changed", "no_entry", "normal"]
)
def test_only_completed_stationary_attempts_with_relevant_signals(graph, mode):
    m = graph.memory
    if mode != "no_entry":
        entry(graph, oid="O1")
    if mode == "name_changed":
        box(graph, "O3")
    if mode == "normal":
        m.lite_mode = False
    pinch(
        graph,
        oid="O3" if mode == "name_changed" else "O1",
        steps=0 if mode == "no_action" else 3,
        blocked=mode == "interrupted",
        truncated=mode == "truncated",
    )
    assert not m.recent_attempts(1)
    assert not any(k.startswith("attempt/") for k in m._facts)
