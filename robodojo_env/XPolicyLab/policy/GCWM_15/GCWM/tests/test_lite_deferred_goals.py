"""Returning to an actor-reported unfinished goal is optional and evidence-scoped."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from GCWM.lite_summary import build_summary

from .test_auto_action_checks import episode as _episode
from .test_scene_graph import graph as _graph
from .test_scene_memory import box, call, close, measure

episode, graph = _episode, _graph


def _select(m, mid, **change):
    m.sync_plan(
        dict(
            next_id=mid,
            milestones=[
                dict(
                    dict(
                        id=key,
                        status=value["status"],
                        refs=value["refs"],
                        target=value["target"],
                        evidence=value["evidence"],
                    ),
                    **(change if key == 1 else {}),
                )
                for key, value in m._goals.items()
            ],
        )
    )


def _open(log, arm, opening=1.0, *, ok=True):
    call(
        log,
        "grip",
        dict(arm=arm, gripper=-1),
        dict(
            step=log.memory.step + 1,
            holding=False,
            opening=opening,
            arms={arm: dict(opening=opening)},
        ),
        n=2,
        ok=ok,
    )


def _updates(m):
    return [u for u in (m.notice() or {}).get("updates", []) if isinstance(u, dict)]


def _revisit(m):
    return [u for u in _updates(m) if "revisit_once" in u]


def _defer(graph, arm=None):
    m = graph.memory
    m.lite_mode = True
    if arm:
        box(graph, "O1")
        close(graph, arm=arm, name="O1", mid=1)
        _open(graph, arm)
    graph.set_context(cell=2)
    m.deferred_goals.report(m, 1, "Tilted on release")
    _select(m, 2)
    (note,) = _updates(m)
    assert note["deferred"] == 1
    assert note["reported_issue"] == "Tilted on release"
    assert "return_when" in note
    return note


@pytest.mark.parametrize("arm", ["left", "right"])
def test_revisit_once_on_relevant_release_no_new_permission_or_selection(graph, arm):
    note = _defer(graph, arm)
    assert f"{arm} hand" in note["return_when"]
    other = "right" if arm == "left" else "left"
    m = graph.memory
    graph.set_context(cell=3)
    box(graph, "O3")
    close(graph, arm=other, name="O3")
    _open(graph, other)
    assert not _revisit(m)
    close(graph, arm=arm, name="O3")
    _open(graph, arm, 0.4)
    assert not _revisit(m)
    graph.set_context(cell=4)
    _open(graph, arm)
    before = deepcopy(m.archive())
    (update,) = _revisit(m)
    assert update["trigger"] == f"{arm} hand fully open" and update["revisit_once"] == 1
    assert _revisit(m) == [update] and m.archive() == before
    assert m._current == 2 and m._goals[1]["status"] == "active" and graph.motion_pause is None
    graph.set_context(cell=5)
    close(graph, arm=arm, name="O3")
    _open(graph, arm)
    assert not _revisit(m)


def test_measured_position_changes_only_no_alert_for_proxy_or_lost_view(graph):
    m = graph.memory
    measure(graph, "long item", x=0.08)
    _defer(graph)
    graph.set_context(cell=3)
    box(graph, "O1", x=0.2)
    measure(graph, "short item", x=0.18)
    measure(graph, "long item", found=False)
    measure(graph, "long item", x=0.08)
    assert not _revisit(m)
    graph.set_context(cell=4)
    measure(graph, "long item", x=0.17)
    (alert,) = _revisit(m)
    assert alert["trigger"] == "new position estimate for O1"
    graph.set_context(cell=5)
    measure(graph, "long item", x=0.19)
    assert not _revisit(m)


def test_loss_and_regrasp_in_same_cell_are_not_a_clear_opportunity(graph):
    _defer(graph, "left")
    m = graph.memory
    graph.set_context(cell=3)
    box(graph, "O3")
    close(graph, arm="left", name="O3")
    m.loss("left", 2)
    assert not _revisit(m)
    graph.set_context(cell=4)
    close(graph, arm="left", name="O3")
    _open(graph, "left")
    close(graph, arm="left", name="O3")
    assert not _revisit(m)


@pytest.mark.parametrize(
    "change",
    [
        dict(status="completed"),
        dict(refs=["O3"]),
        dict(target="different"),
        dict(evidence="new criterion"),
    ],
)
def test_resolved_or_rebound_goal_retires_the_reminder(graph, change):
    _defer(graph)
    m = graph.memory
    graph.set_context(cell=3)
    _select(m, 2, **change)
    measure(graph, "long item", x=0.08)
    assert not _revisit(m)


def test_temporarily_auto_selected_goal_retains_reminder_unless_actor_returns(graph):
    _defer(graph)
    m = graph.memory
    graph.set_context(cell=3)
    _select(m, 1)
    _select(m, 2)
    measure(graph, "long item", x=0.08)
    assert _revisit(m)
    graph.set_context(cell=4)
    _select(m, 1)
    m.deferred_goals.report(m, 1, "Second failure")
    _select(m, 2)
    assert any(u.get("reported_issue") == "Second failure" for u in _updates(m))
    graph.set_context(cell=5)
    _select(m, 1)
    assert not _revisit(m)
    graph.set_context(cell=6)
    _select(m, 2)
    measure(graph, "long item", x=0.18)
    assert not _revisit(m)


def test_when_no_arm_is_known_completion_of_following_goal_is_a_single_return_opportunity(graph):
    assert "milestone 2" in _defer(graph)["return_when"]
    graph.set_context(cell=3)
    m = graph.memory
    m.sync_plan(
        dict(
            next_id=3,
            milestones=[
                dict(id=1, status="active", target="mount", refs=[("O1", "on", "stand")]),
                dict(id=2, status="completed", target="move", refs=["short item"]),
                dict(id=3, status="active", target="other", refs=["O2"]),
            ],
        )
    )
    (update,) = _revisit(m)
    assert update["trigger"] == "milestone 2 completed"
    graph.set_context(cell=4)
    assert not _revisit(m)


def test_no_reactivation_from_ordinary_goal_switches_or_archived_failures(graph):
    m = graph.memory
    _select(m, 2)
    assert all("return_when" not in note for note in _updates(m))
    graph.set_context(cell=3)
    m.lite_mode = True
    _select(m, 1)
    measure(graph, "long item", x=0.08)
    assert all("return_when" not in note and "revisit_once" not in note for note in _updates(m))


def test_crowded_notice_does_not_consume_the_one_shot_reminder(graph):
    _defer(graph)
    graph.set_context(cell=3)
    m = graph.memory
    measure(graph, "long item", x=0.17)
    m._notices.update({i: {"closure": "unconfirmed"} for i in range(3)})
    assert not _revisit(m)
    graph.set_context(cell=4)
    assert len(_revisit(m)) == 1


def test_summary_uses_only_live_condition_and_never_reissues_an_old_prompt(graph):
    m = graph.memory
    toolkit = SimpleNamespace(robo=SimpleNamespace(_ledger=graph))
    note = _defer(graph, "left")
    history = [{"role": "tool", "content": {"scene_memory": {"updates": [note]}}}]
    assert note["return_when"] in build_summary(history, toolkit=toolkit)
    graph.set_context(cell=3)
    measure(graph, "long item", x=0.17)
    (cue,) = _revisit(m)
    history.append({"role": "tool", "content": {"scene_memory": {"updates": [cue]}}})
    text = build_summary(history, toolkit=toolkit)
    assert cue["trigger"] not in text and note["return_when"] not in text
    assert "actor deferred" not in text


def test_negative_report_for_secondary_goal_does_not_invent_a_switch(graph):
    graph.set_context(cell=2)
    m = graph.memory
    m.lite_mode = True
    m.deferred_goals.report(m, 2, "Other arm missed")
    assert not m.notice()


@pytest.mark.parametrize(
    "report",
    [
        "p.mark(1,'blocked',note='gap uncertain')",
        "harness.Verify().check(1,ok=False,evidence='gap uncertain')",
    ],
)
@pytest.mark.parametrize("recover", [False, True])
def test_lite_runtime_keeps_the_actual_report_when_actor_changes_goal(episode, report, recover):
    import harness.events

    log = episode.robot._ledger
    episode.robot._lite_mode = log.memory.lite_mode = True
    log.memory.declare(["rod", "tray"])
    harness.events.bind(episode.recorder, scene=log.memory)
    episode.plan.add_milestone(target="place rod", refs=["O1"])
    episode.plan.add_milestone(target="lift tray", refs=["O2"])
    episode.plan.set_next(1)
    command = "\nrobo.move_to([.2, 0., .9],arm='right')" if recover else ""
    res = episode.run(f"import harness\np=harness.Plan()\n{report}\np.set_next(2){command}")
    assert res.ok and "motion_pause" not in res.result, res.result
    updates = res.result["scene_memory"]["updates"]
    (info,) = [u for u in updates if "return_when" in u]
    assert info["reported_issue"] == "gap uncertain" and info["deferred"] == 1
    assert episode.actions == (["move_pose"] if recover else []) and log.memory.active_goal == 2
