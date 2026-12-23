"""Historical pickup parameters are optional clues, not world targets or permissions."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from GCWM.lite_summary import build_summary
from GCWM.pick_planning import preview_pick

from .test_auto_action_checks import episode as _episode
from .test_lite_grasp_scope import alert
from .test_scene_graph import graph as _graph
from .test_scene_memory import box, call, measure

graph, episode = _graph, _episode


def trial(log, arm="left", name="O1", pitch=45, reached=True, target=None):
    log.memory.lite_mode = True
    spec = dict(xyz=[0.01, 0.09, 0.8], pitch=pitch, yaw=0, path="line")
    kwargs = {arm: spec}
    close = dict(arm=arm, gripper=1)
    if name:
        box(log, name)
        kwargs["contact"] = dict(arm=arm, body="gripper", obstacle=name)
        close["contact"] = dict(arm=arm, body="gripper", obstacle=target or name)
    call(
        log,
        "move_both",
        kwargs,
        dict(step=1, reached=reached, arms={arm: dict(gap_mm=50)}),
        n=4,
        owners={arm: 1},
    )
    call(
        log,
        "grip",
        close,
        dict(step=2, holding=True, arms={arm: dict(gap_mm=12)}),
        n=3,
        owners={arm: 1},
    )


@pytest.mark.parametrize("arm", ["left", "right"])
def test_untagged_attempt_stays_with_the_hand_and_milestone(graph, arm):
    trial(graph, arm, None)
    m = graph.memory
    call(
        graph,
        "move_both",
        {arm: dict(xyz=[0.03, 0.11, 0.9])},
        dict(step=3, reached=True),
        n=4,
        owners={arm: 1},
    )
    graph.set_context(cell=3)
    before = deepcopy(m.archive())
    m.retry.report(m, 2)
    m.retry.report(m, 1, "right" if arm == "left" else "left")
    assert m.notice() is None
    m.retry.report(m, 1)
    attempt = m.notice()["updates"][0]["previous_attempt"]
    assert (attempt["stage"], attempt["outcome"], attempt["arm"]) == ("carry", "goal_unmet", arm)
    assert attempt["entry_command"]["pitch"] == 45 and attempt["close_gap_mm"] == 12
    assert "entity" not in attempt and "previous_attempt" not in m.read("O1")
    summary = build_summary([dict(role="tool", content=dict(scene_memory=m.notice()))])
    assert "previous_attempt" in summary and "goal_unmet" in summary and "entry_command" in summary
    assert m.archive() == before and m._holds[arm]["entity"] is None
    assert not graph.motion_pause
    graph.set_context(cell=4)
    m.retry.report(m, 1)
    assert not m.notice()


def test_only_fresh_measurement_can_translate_an_old_entry(graph):
    m = graph.memory
    measure(graph, "O1")
    trial(graph)
    alert(graph, "left")
    lost_at = m.version
    item = m.read("O1")["previous_attempt"]
    assert item["entry_minus_center_mm"] == pytest.approx([10, -10, 0])
    assert item["prior_extent_mm"] == pytest.approx([120, 80, 50])
    assert item["outcome"] == "gap_collapse" and "if_orientation_unchanged" not in item
    m.loss("left", 3)
    assert "previous_attempt" not in m.read("O3")
    box(graph, "O1", 0.12)
    assert "if_orientation_unchanged" not in m.read("O1")["previous_attempt"]
    measure(graph, "O1", x=0.26)
    view = m.version
    retry = m.read("O1")["previous_attempt"]
    assert retry["if_orientation_unchanged"]["entry_seed_m"] == pytest.approx([0.27, 0.09, 0.8])
    robot = SimpleNamespace(_ledger=graph)
    req = preview_pick(robot, "O1", "left", "rim", "above", "x", None, None, None, None)
    assert req["previous_attempt"] == retry and not req["candidates"]
    assert "if_orientation_unchanged" not in m.read("O1", lost_at)["previous_attempt"]
    measure(graph, "O1", x=0.33, long_axis_deg=40)
    rotated = m.read("O1")["previous_attempt"]
    assert rotated["axis_change_mod_180_deg"] == -35 and "if_orientation_unchanged" not in rotated
    measure(graph, "O1", x=0.45, found=False)
    assert "if_orientation_unchanged" not in m.read("O1")["previous_attempt"]
    assert m.read("O1", view)["previous_attempt"] == retry
    assert m.boxes["O1"]["center"][0] == 0.12


def test_new_pinching_cycle_retires_old_advice_but_compares_failures(graph):
    trial(graph)
    m = graph.memory
    alert(graph, "left")
    m.loss("left", 3)
    snap = m.version
    trial(graph, "right", pitch=20)
    assert "previous_attempt" not in m.read("O1")
    assert m.read("O1", snap)["previous_attempt"]["arm"] == "left"
    alert(graph, "right")
    result = m.read("O1")["previous_attempt"]
    assert result["arm"] == "right" and result["changed"] == ["arm", "entry_command"]


def test_failed_entry_mismatched_subject_do_not_emit(graph):
    m = graph.memory
    trial(graph, reached=False)
    graph.set_context(cell=2)
    m.retry.report(m, 1)
    assert not m.notice()
    trial(graph, "right", name="O2", target="O1")
    graph.set_context(cell=3)
    m.retry.report(m, 1, "right")
    assert not m.notice()


def test_two_active_attempts_require_matching_arm(graph):
    trial(graph, "left", None)
    trial(graph, "right", None)
    graph.set_context(cell=2)
    m = graph.memory
    m.retry.report(m, 1)
    assert not m.notice()
    m.retry.report(m, 1, "left")
    assert m.notice()["updates"][0]["previous_attempt"]["arm"] == "left"


def test_actor_failure_receives_a_trial_but_no_new_restriction(episode):
    import harness.events

    log = episode.robot._ledger
    episode.robot._lite_mode = log.memory.lite_mode = True
    log.memory.declare(["rod"])
    harness.events.bind(episode.recorder, scene=log.memory)
    episode.plan.add_milestone(target="place rod", refs=["O1"])
    episode.plan.set_next(1)
    trial(log, name=None)
    result = episode.run(
        "import harness\n"
        "print(harness.Verify().check(1,ok=False,evidence='Object back on table'))\n"
        "robo.move_to([.2, 0., .9],arm='right')"
    )
    assert result.ok and "motion_pause" not in result.result, result.result
    notes = result.result["scene_memory"]["updates"]
    assert any(u.get("previous_attempt", {}).get("close_gap_mm") == 12 for u in notes)
    assert episode.actions == ["move_pose"]
