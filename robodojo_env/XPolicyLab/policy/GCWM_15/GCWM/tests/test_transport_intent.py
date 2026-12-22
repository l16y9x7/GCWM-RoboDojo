"""Speculative transport previews can leave evidence, never a chosen destination."""

from copy import deepcopy

import pytest

from . import test_transport_preview as fixtures
from .test_delivery_lookahead import _failed, _setup

station = fixtures.station


def _plan(robot):
    plan = _setup(robot)
    robot.protect("stand", [0.4, -0.16, 0.80], [0.04, 0.04, 0.05])
    plan.update(relative_to="stand", overlay=False)
    return plan


def _writes(memory):
    return [e for e in memory._events if e["kind"] == "placement_intent"]


def _other(plan):
    bad = _failed(plan)
    bad["carry"][-1]["right"]["xyz"][0] += 0.06
    return bad


@pytest.mark.parametrize("execute", [False, True])
def test_no_choice_keeps_selected_goal_and_retry_context(station, execute):
    robot, _, env = station
    plan = _plan(robot)
    memory = robot._ledger.memory
    assert robot.preview_transport(**plan)["predicted_reached"]
    selected = deepcopy(memory._facts["placement/O1"])
    old_target = deepcopy(memory._transport_intent)
    old_options = memory._grasp_offer
    candidate = _other(plan)
    result = robot.solve_moves([candidate, _failed(plan)], execute=execute)
    assert result["selected_index"] is None and result["motion"] is None
    assert memory._facts["placement/O1"] == selected and len(_writes(memory)) == 1
    assert memory._transport_intent == old_target and memory._grasp_offer == old_options
    assert memory._facts["transport/O1/right/blocked"]["failed_stage"] == "carry"
    assert not env.step_count


def test_first_success_is_the_only_saved_pose(station):
    robot, _, env = station
    plan = _plan(robot)
    result = robot.solve_moves([_other(plan), plan, _failed(plan)])
    assert result["selected_index"] == 1 and result["checked"] == 2
    m = robot._ledger.memory
    assert len(_writes(m)) == 1
    assert m._facts["placement/O1"]["target_center_m"] == pytest.approx(
        plan["carry"][-1]["right"]["xyz"]
    )
    assert result["preview"]["goal_preview"]["relative_to"] == "stand"
    assert not env.step_count


def test_prior_grasp_search_does_not_hide_an_explicit_selection(station):
    robot, _, env = station
    plan = _plan(robot)
    robot._ledger.preview_search.explicit_grasp_search = True
    result = robot.solve_moves([plan])
    assert result["selected_index"] == 0
    assert result["preview"]["goal_preview"]["relative_to"] == "stand"
    assert len(_writes(robot._ledger.memory)) == 1 and not env.step_count


def test_standalone_retry_survives_failed_sweep_until_goal_changes(station):
    robot, _, env = station
    plan = _plan(robot)
    plan.pop("relative_to")
    plan["carry"][-1].pop("contact")
    plan["retreat"] = [plan["retreat"][0]]
    plan["retreat"][0].pop("contact")
    plan = _failed(plan)
    assert not robot.preview_transport(**plan)["feasible"]
    memory = robot._ledger.memory
    original = memory.transport_target("part", "right")
    assert original and not memory._transport_intent
    assert robot.solve_moves([_other(plan)])["selected_index"] is None
    assert memory.transport_target("part", "right") == original
    memory.sync_plan(
        dict(next_id=1, milestones=[dict(id=1, status="active", target="other", refs=["part"])])
    )
    assert memory._transport_retry is None and not env.step_count


def test_first_failed_preview_can_draw_but_not_bind(station, monkeypatch):
    from GCWM import placement_preview

    robot, _, env = station
    plan = _other(_plan(robot))
    references = []

    def draw(robot, arm, goal, estimate, reference, *args, **kwargs):
        references.append(reference)
        return True

    monkeypatch.setattr(placement_preview, "_draw", draw)
    result = robot.preview_transport(**dict(plan, overlay=True))
    note = result["goal_preview"]
    assert note["relative_to"] == "stand" and note["intent_saved"] is False
    assert references[0]["center"] == pytest.approx([0.4, -0.16, 0.80])
    assert not _writes(robot._ledger.memory) and not env.step_count
    assert robot._ledger.memory._transport_intent is None


def test_failed_arrival_and_mixed_search_leave_no_ghost_target(station, monkeypatch):
    robot, _, env = station
    plan = _plan(robot)
    memory = robot._ledger.memory
    original = robot._checked_preview

    def miss(tool, args, *rest):
        if tool == "preview_transport":
            return dict(feasible=True, predicted_reached=False)
        return original(tool, args, *rest)

    monkeypatch.setattr(robot, "_checked_preview", miss)
    choice = robot.solve_moves([plan, plan["approach"][0]])
    assert choice["selected_index"] == 1
    assert not memory._transport_intent and not _writes(memory)
    assert not env.step_count


def test_ranking_can_reject_a_passed_route_without_changing_prior_plan(station, monkeypatch):
    robot, _, env = station
    plan = _plan(robot)
    assert robot.preview_transport(**plan)["predicted_reached"]
    m = robot._ledger.memory
    prior = deepcopy(m._transport_intent)
    direct = _other(plan)
    for name in ("relative_to", "overlay", "next_approach"):
        direct.pop(name)
    monkeypatch.setattr(
        robot,
        "_checked_preview",
        lambda *args: dict(
            feasible=True,
            predicted_reached=True,
            paired_targets=20,
            predicted_box=dict(center=[0.3, 0.15, 0.91]),
        ),
    )
    outcome = robot.solve_transport(**direct, allow_stage=False, allow_transfer=False)
    assert outcome["recommended"] is None
    assert m._transport_intent == prior and len(_writes(m)) == 1 and not env.step_count


def test_preview_error_does_not_leak_comparison_scope(station, monkeypatch):
    robot, _, _ = station
    plan = _plan(robot)
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise ValueError("preview interrupted")

        patch.setattr(robot, "_checked_preview", fail)
        with pytest.raises(ValueError, match="preview interrupted"):
            robot.solve_moves([plan])
    m = robot._ledger.memory
    assert m._transport_trial is None and not _writes(m)
    assert robot.preview_transport(**plan)["predicted_reached"] and len(_writes(m)) == 1
