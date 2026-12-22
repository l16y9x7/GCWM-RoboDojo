"""Pick history describes attempts. It never authorizes closure or sets load identity."""

import pytest

from .test_scene_graph import graph as _graph
from .test_scene_memory import box, call
from .test_scene_memory import robot as _robot

graph = _graph
robot = _robot


def entry(name="O1", part="rim"):
    return dict(
        xyz=[0.0, 0.1, 0.8],
        gripper=0,
        pick=dict(name=name, grasp_part=part, approaching_direction="front", closing_axis="across"),
    )


def enter(log, arm="left", *, n=3, ok=True, name="O1", **summary):
    call(
        log,
        "move_pose",
        dict(arm=arm, **entry(name)),
        dict({"step": log.memory.step + n, "reached": True}, **summary),
        n=n,
        ok=ok,
    )


def grip(log, arm="left", *, obstacle=None, holding=True, opening=False, **kw):
    args = dict(arm=arm, gripper=-1 if opening else 1)
    if obstacle:
        args["contact"] = dict(arm=arm, body="gripper", obstacle=obstacle, start=0)
    out = dict(opening=1.0 if opening else 0.2, holding=False if opening else holding, gap_mm=14.0)
    call(log, "grip", args, dict(step=log.memory.step + 2, arms={arm: out}), n=2, **kw)


def lift(log, arm, status, *, start=None, **summary):
    step = log.memory.step + 4
    track = dict(
        status=status, close_step=log.memory.step if start is None else start, lift_step=step
    )
    call(
        log,
        "move_pose",
        dict(arm=arm, xyz=[0.0, 0.1, 0.85]),
        dict(step=step, reached=True, lift_follow={arm: track}, **summary),
        n=4,
    )


@pytest.mark.parametrize("arm", ["left", "right"])
def test_native_entry_and_later_close_without_contact(robot, arm):
    m = robot._ledger.memory
    robot._lite_mode = m.lite_mode = True
    robot.objects(["part"])
    xyz = [0.23 if arm == "right" else -0.23, -0.14, 0.90]
    pick = dict(name="O1", grasp_part="edge", approaching_direction="above", closing_axis="x")
    assert robot.move_to(
        xyz, arm=arm, pitch=90, yaw=0, pick=pick, gripper=robot.OPEN, entry_gap_mm=50
    ).reached
    assert "pick_history" not in robot.memory("part")
    robot._ledger.set_context(cell=2)
    assert robot.set_gripper(arm, robot.CLOSE).steps_used > 0
    (row,) = robot.memory("part")["pick_history"]
    assert row["arm"] == arm and row["grasp_part"] == "edge" and row["status"] == "unconfirmed"
    assert m._holds[arm]["entity"] is None


@pytest.mark.parametrize("holding", [True, None])
def test_untagged_closure_uses_intent_for_history_only(graph, holding):
    m = graph.memory
    m.lite_mode = True
    enter(graph, name="O1/end")
    assert "pick_history" not in m.read("O1")
    graph.set_context(cell=2)
    grip(graph, holding=holding)
    assert m._holds["left"]["entity"] is None
    assert m._holds["left"]["closure_stop"] is (holding is True)
    snap = m.version
    (row,) = m.read("handle bar")["pick_history"]
    assert row == dict(
        arm="left",
        cycle=1,
        close_step=5,
        close_gap_mm=14.0,
        status="unconfirmed",
        grasp_part="rim",
        approaching_direction="front",
        closing_axis="across",
    )
    lift(graph, "left", "motion_consistent")
    result = m.pick_history("long item")
    assert result[0]["status"] == "motion_consistent"
    result[0]["grasp_part"] = "other"
    assert m.pick_history("O1")[0]["grasp_part"] == "rim"
    assert m.read("O1", snap)["pick_history"] == [row]
    assert not m.pick_history("stand")


def test_both_hands_tied_to_distinct_cycles_and_evidence(graph):
    m = graph.memory
    box(graph, "O1/end")
    call(
        graph,
        "move_both",
        dict(left=entry(), right=entry("short item", "shaft")),
        dict(step=2, reached=True),
        n=2,
    )
    grip(graph, "right")
    grip(graph, "left", obstacle="O1/end")
    assert m._holds["left"]["entity"] == "O1"
    lift(graph, "left", "possible_lag")
    assert m.pick_history("O1")[0]["status"] == "possible_lag"
    assert m.pick_history("O3")[0]["status"] == "unconfirmed"
    call(
        graph,
        "wait",
        {},
        dict(
            step=11,
            grasp_alerts={"right": dict(kind="gap_collapse", initial_gap_mm=14.0, gap_mm=0.0)},
        ),
        n=1,
    )
    assert m.pick_history("O3")[0]["status"] == "gap_collapse"
    m.loss("right", 11)
    assert m.pick_history("O3")[0]["status"] == "lost"
    assert m.pick_history("O1")[0]["status"] == "possible_lag"


@pytest.mark.parametrize(
    "failure",
    [
        dict(reached=False),
        dict(blocked=True),
        dict(truncated=True),
        dict(n=0),
        dict(ok=False),
        dict(arms=dict(left=dict(blocked=True))),
        dict(name="unregistered"),
    ],
)
def test_failed_or_unknown_entry_cannot_label_a_later_close(graph, failure):
    enter(graph, **failure)
    graph.set_context(cell=2)
    grip(graph)
    assert not graph.memory.pick_history("O1")


@pytest.mark.parametrize("conflict", ["moved", "different", "new_goal", "rejected", "opened"])
def test_conflict_consumes_entry(graph, conflict):
    enter(graph)
    if conflict == "moved":
        call(
            graph,
            "move_pose",
            dict(arm="left", xyz=[0.0, 0.1, 0.9]),
            dict(step=4, reached=True),
            n=1,
        )
    elif conflict == "different":
        box(graph, "stand")
        grip(graph, obstacle="stand")
    elif conflict == "new_goal":
        graph.memory.sync_plan(
            dict(
                next_id=2,
                milestones=[
                    dict(id=2, status="active", target="move", refs=["short item"]),
                ],
            )
        )
    elif conflict == "rejected":
        enter(graph, name="O3", n=0, reached=False)
    elif conflict == "opened":
        grip(graph, opening=True)
    graph.set_context(cell=2)
    grip(graph)
    assert all(not graph.memory.pick_history(oid) for oid in ("O1", "O2", "O3"))


def test_released_history_does_not_import_later_or_stale_evidence(graph):
    m = graph.memory
    for _ in range(5):
        enter(graph)
        grip(graph)
        lift(graph, "left", "motion_consistent", start=0)
        grip(graph, opening=True)
    grip(graph)
    lift(graph, "left", "motion_consistent")
    rows = m.pick_history("O1")
    assert [r["cycle"] for r in rows] == [5, 4, 3, 2]
    assert {r["status"] for r in rows} == {"unconfirmed"}


def test_uncertain_or_lost_grip_overrides_visual_consistency(graph):
    m = graph.memory
    enter(graph)
    grip(graph)
    lift(graph, "left", "motion_consistent", grasp_changes={"left": 5})
    assert m.pick_history("O1")[0]["status"] == "needs_review"
    graph.set_context(cell=2)
    lift(graph, "left", "motion_consistent", start=5)
    assert m.pick_history("O1")[0]["status"] == "needs_review"
    lift(
        graph,
        "left",
        "motion_consistent",
        start=5,
        grasp_alerts={"left": dict(kind="gap_collapse", initial_gap_mm=14, gap_mm=0)},
    )
    assert m.pick_history("O1")[0]["status"] == "gap_collapse"
