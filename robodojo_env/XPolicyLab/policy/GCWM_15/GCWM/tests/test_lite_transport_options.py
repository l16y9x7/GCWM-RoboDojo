"""Optional independent moves and like-for-like transport scope summaries."""

from copy import deepcopy

import pytest

from GCWM.arms import ArmToolkit
from GCWM.preview_search import PreviewSearch
from GCWM.transport_search import (
    hold_advice,
    stationary_draft,
    stationary_option,
    transport_comparison,
)

from . import test_transport_preview
from .test_relay_preview import direct, stage

station = test_transport_preview.station


def _pair():
    return dict(
        left=dict(xyz=[-0.23, -0.14, 0.9], pitch=90, yaw=0),
        right=dict(xyz=[0.23, -0.14, 0.9], pitch=90, yaw=0),
    )


def _risk(robot, side, kind="lag"):
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    record = robot._ledger.open("move_both", _pair(), stateful=True)
    record.summary = dict(step=4, reached=True, arms={side: dict(gap_mm=22.0)})
    if kind == "lag":
        record.summary["lift_observation"] = {side: dict(lift_step=4, close_step=3)}
    else:
        record.summary["grasp_changes"] = {side: 3}
    record.ok = True
    robot._ledger.memory.step = 4
    robot._ledger.memory._holds[side] = dict(
        status="assumed" if kind == "lag" else "needs_review",
        entity="O1",
        closure_stop=True,
        cycle=1,
    )
    robot._ledger.set_context(cell=3)
    return record.summary


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("kind", ["lag", "grip"])
def test_peer_only_option_does_not_replace_selected_move(station, tmp_path, side, kind):
    bot, host, env = station
    _risk(bot, side, kind)
    peer = "right" if side == "left" else "left"
    inputs = _pair()
    before = deepcopy((env.grip, host._scene, bot._ledger.memory._holds))
    cells = ArmToolkit(bot, workspace=tmp_path / "work", images="none", feedback="pure")
    code = f"p={inputs!r}\nr=robo.solve_moves([p]); print(r['selected_index'], r['next_move']==p)"
    wire = cells.execute_tool("python", {"code": code}).result
    assert "0 True" in wire["stdout"] and "motion" not in wire, wire
    alt = wire["stationary_option"]
    assert alt["geometry_only"] and alt["paired_targets"] > 0 and alt["frame_step"] == 4
    assert alt["next_move"][side] == {"hold": True}
    assert alt["next_move"][peer]["xyz"] == inputs[peer]["xyz"]
    assert f"{side}=dict(hold=True)" in hold_advice([side])
    assert (env.grip, host._scene, bot._ledger.memory._holds) == before and env.step_count == 0
    assert all(not r.stateful for r in bot._ledger.records[1:])


@pytest.mark.parametrize(
    "cause",
    [
        "same_load",
        "unknown_load",
        "other_risk",
        "lost",
        "stale",
        "releasing",
        "contact",
        "gripper",
        "single",
        "both",
    ],
)
def test_stationary_option_does_not_guess_a_safe_load_split(station, cause):
    bot, _, env = station
    pair = _pair()
    summary = _risk(bot, "left")
    holds = bot._ledger.memory._holds
    if cause in ("same_load", "unknown_load", "other_risk"):
        holds["right"] = dict(
            status="assumed", entity="O1" if cause == "same_load" else None, closure_stop=True
        )
        if cause == "other_risk":
            holds["right"].update(status="needs_review", entity="O2")
    elif cause == "lost":
        summary["arms"]["left"]["gap_mm"] = 0.0
    elif cause == "stale":
        summary["lift_observation"]["left"]["lift_step"] = 3
    elif cause == "releasing":
        holds["left"]["status"] = "releasing"
    elif cause == "contact":
        pair["contact"] = dict(arm="right", body="payload", obstacle="table", start=0.0)
    elif cause == "gripper":
        pair["right"]["gripper"] = 1
    elif cause == "single":
        pair["left"] = dict(hold=True)
    else:
        summary["grasp_changes"] = {"right": 2}
        assert hold_advice(["left", "right"]) == ""
    assert stationary_draft(pair, holds, summary, 4) is None
    assert not env.step_count


@pytest.mark.parametrize("uncertain", ["left", "right"])
def test_peer_only_requires_distinct_confident_identities(station, uncertain):
    bot, _, env = station
    summary = _risk(bot, "left")
    holds = bot._ledger.memory._holds
    holds["right"] = dict(status="assumed", entity="O2", closure_stop=True)
    assert stationary_draft(_pair(), holds, summary, 4)["left"] == {"hold": True}
    holds[uncertain]["identity_uncertain"] = True
    assert stationary_draft(_pair(), holds, summary, 4) is None and not env.step_count


@pytest.mark.parametrize(
    "case",
    [
        "motion",
        "new_geometry",
        "budget",
        "time",
        "handoff",
        "pause",
        "cancelled",
        "unknown_peer",
        "refused",
        "throws",
        "interrupted",
    ],
)
def test_no_stale_preview_or_change_to_failed_plan(station, case, monkeypatch):
    bot, _, env = station
    _risk(bot, "right")
    ledger = bot._ledger
    search = ledger.preview_search
    search.pair_draft = _pair()
    search.last_failure = {"reason": "original"}
    checks = []

    def check(name, cmd):
        checks.append(name)
        if case == "throws":
            raise ValueError("optional path unavailable")
        if case == "interrupted":
            return dict(
                feasible=True, predicted_reached=True, interrupted=True, code="tool_cancelled"
            )
        return dict(feasible=True, predicted_reached=False)

    monkeypatch.setattr(bot, "_checked_preview", check)
    if case == "motion":
        ledger.cell_endpoint = 5
    elif case == "new_geometry":
        search.geometry_changed()
    elif case == "budget":
        search.checked = PreviewSearch.MAX_CANDIDATES
    elif case == "time":
        search.seconds = PreviewSearch.MAX_SECONDS
    elif case == "cancelled":
        bot._stop_reason = "cancelled"
    elif case == "unknown_peer":
        bot._supporting.add("left")
    elif case == "handoff":
        bot._handoff_contact = ("left", 4, 2, False)
    elif case == "pause":
        ledger.motion_pause = {"reason": "original"}
    assert not stationary_option(bot, search)
    assert checks == (["preview_both"] if case in ("refused", "throws", "interrupted") else [])
    assert search.stopped is None
    assert search.checked <= PreviewSearch.MAX_CANDIDATES
    if case != "new_geometry":
        assert search.last_failure["reason"] == "original"
    assert not env.step_count


@pytest.mark.parametrize("make", [stage, direct])
def test_complete_chain_comparison_retains_first_leg_without_ranking_it_first(station, make):
    bot, _, env = station
    bot._lite_mode = bot._ledger.memory.lite_mode = True
    plan = make(bot)
    # Only project the same pickup through carry to keep the first-leg assertion valid in air.
    prefix = bot.preview_transport(**dict(plan, retreat=None, next_approach=None))
    result = bot.preview_transport(**plan)
    assert result["feasible"] and prefix["paired_targets"] < result["paired_targets"]
    cost = result["paired_targets"]
    result.update(paired_targets=0, feasible=False)
    rows = bot._ledger.preview_search.transport_checks
    show = transport_comparison(rows)
    assert show["geometry_only"] and len(show["variants"]) == 2
    full, start = show["variants"]
    assert full["scope"] == ("staged_transfer" if make is stage else "direct_transfer")
    assert full["passed"] == 1 and full["paired_targets"] == cost and full["preview_no"] == 2
    assert start["scope"] == "through_carry" and start["paired_targets"] == prefix["paired_targets"]
    assert "unverified" in show["next"] and not env.step_count
    bot._ledger.preview_search.geometry_changed()
    assert not transport_comparison(rows, handoff=True)


def test_receiver_approach_is_not_a_complete_relay():
    request = dict(object_name="object", arm="right", retreat=[{}])
    short = dict(feasible=True, predicted_reached=True, paired_targets=9)
    rows = [(1, request, short)]
    assert not transport_comparison(rows)
    rows.append((2, dict(request, next_approach=[{}]), dict(short, paired_targets=14)))
    result = transport_comparison(rows)
    assert result["variants"][1]["scope"] == "through_next_approach"
    assert "untested" in result["next"]
    rows.append((3, dict(request, next_approach={"mode": "transfer"}), short))
    result = transport_comparison(rows)
    assert result["variants"][0]["passed"] == 0 and "paired_targets" not in result["variants"][0]


def test_actor_sees_first_leg_limits_when_it_did_not_print_the_route(station, tmp_path):
    bot, _, env = station
    bot._lite_mode = bot._ledger.memory.lite_mode = True
    cells = ArmToolkit(bot, workspace=tmp_path / "work", images="none", feedback="pure")
    plan = dict(stage(bot), next_approach=None)
    result = cells.execute_tool("python", {"code": f"p=robo.preview_transport(**{plan!r})"}).result
    note = result["transport_comparison"]
    assert "untested" in note["next"] and note["variants"][0]["scope"] == "through_retreat"
    assert note["variants"][0]["passed"] == 1 and not env.step_count


@pytest.mark.parametrize("linked_first", [False, True])
def test_linked_comparison_replaces_pending_first_leg_hint(station, tmp_path, linked_first):
    bot, _, env = station
    bot._lite_mode = bot._ledger.memory.lite_mode = True
    cells = ArmToolkit(bot, workspace=tmp_path / "work", images="none", feedback="pure")
    full = stage(bot)
    plans = [dict(full, next_approach=None), full]
    if linked_first:
        plans.reverse()
    code = f"results = [robo.preview_transport(**p) for p in {plans!r}]"
    result = cells.execute_tool("python", {"code": code}).result
    assert result["transport_comparison"]["variants"][0]["scope"] == "staged_transfer"
    assert "handoff_hint" not in result and not env.step_count
