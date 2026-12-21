"""Only complete receiver routes at a specific object, hand and scope count."""

from copy import deepcopy

import pytest

from GCWM.transport_search import suggest_exchange, transport_comparison

from .test_relay_preview import stage
from .test_transport_preview import station  # noqa: F401


def _trial(index, obj="A", arm="left", scope="direct_transfer", count=17, **outcome):
    report = dict(feasible=True, predicted_reached=True, paired_targets=count)
    if scope.endswith("_transfer"):
        report.update(next_approach_checked=True, receiver_transport_checked=True)
    return index, dict(object_name=obj, arm=arm, scope=scope), report | outcome


def test_relay_success_never_applies_to_other_objects_hands_or_scopes():
    rows = [
        _trial(2, obj="B", scope="through_retreat", count=4),
        _trial(4, arm="right", feasible=False, failed_stage="approach",
               next_approach_checked=False, receiver_transport_checked=False),
        _trial(6, scope="staged_transfer", predicted_reached=False,
               receiver_transport_checked=False, failed_stage="next_carry"),
        _trial(8),
    ]
    before = deepcopy(rows)
    result = transport_comparison(rows, handoff=True)
    assert rows == before
    variants = {(g["object"], g["giver"], g["scope"]): g for g in result["variants"]}
    assert variants["A", "left", "direct_transfer"]["receiver_transport"] == "passed"
    assert variants["A", "right", "direct_transfer"]["receiver_transport"] == "untested"
    assert variants["A", "left", "staged_transfer"]["receiver_transport"] == "incomplete"
    assert variants["B", "left", "through_retreat"]["receiver_transport"] == "untested"
    assert "that object" in result["next"] and "unverified" in result["next"]


def test_passing_fifth_group_is_visible_and_uses_original_cell_candidate_numbers():
    rows = [_trial(i, obj=str(i), feasible=False, receiver_transport_checked=False,
                   failed_stage="next_approach") for i in range(1, 5)]
    rows.extend([_trial(7, count=52), _trial(10, count=31),
                 _trial(18, count=4, predicted_reached=False, receiver_transport_checked=False,
                        failed_stage="next_retreat")])
    result = transport_comparison(rows)
    assert len(result["variants"]) == 4 and result["more_groups"] == 1
    winner = result["variants"][0]
    assert winner["object"] == "A" and winner["receiver_transport"] == "passed"
    assert winner["checked"] == 3 and winner["passed"] == 2
    assert winner["paired_targets"] == 31 and winner["preview_no"] == 10
    assert winner["last_failure"] == "next_retreat" and winner["last_failure_preview_no"] == 18
    assert "all preview candidates" in result["cost"]


@pytest.mark.parametrize("before", [True, False])
def test_unchecked_or_incomplete_receiver_is_never_a_success(before):
    missed = _trial(1, next_approach_checked=False, receiver_transport_checked=False)
    partial = _trial(3, receiver_transport_checked=False)
    result = transport_comparison([missed, partial] if before else [partial, missed])
    row, = result["variants"]
    assert row["passed"] == 0 and row["receiver_transport"] == "incomplete"
    assert "paired_targets" not in row and "preview_no" not in row
    assert "No complete relay" in result["next"]


def test_named_approach_is_still_a_prefix():
    i, request, report = _trial(5, scope="through_next_approach")
    request.pop("scope")
    request["next_approach"] = dict(name="approach", segments=[{}])
    result = transport_comparison([(i, request, report)], handoff=True)
    assert result["variants"][0]["scope"] == "through_next_approach"
    assert "untested" in result["next"]


@pytest.mark.parametrize("giver", ["left", "right"])
def test_only_matching_giver_supersedes_a_pending_invitation(station, giver):
    bot, _, env = station
    bot._lite_mode = bot._ledger.memory.lite_mode = True
    search = bot._ledger.preview_search
    plan = stage(bot, giver)
    other = "right" if giver == "left" else "left"
    hint = bot.preview_transport(**dict(plan, next_approach=None))["handoff_hint"]
    # Add linked comparison records, without changing the physical geometry.
    for name, side in [("other", giver), ("part", other), ("part", giver)]:
        search.before(1, layout=True)
        request = dict(arm=side, object_name=name, next_approach=dict(mode="transfer"))
        suggest_exchange(bot, request, dict(feasible=False, failed_stage="carry",
                                            next_approach_checked=False), search)
        if name != "part" or side != giver:
            assert search.handoff_hint == hint and search.handoff_giver == giver
    assert search.handoff_hint is search.handoff_object is search.handoff_giver is None
    assert not env.step_count
