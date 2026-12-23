"""Batch reuse must never dismiss an independent path or authorize a motion."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from GCWM.hosts import robodojo_tools as tools
from GCWM.preview_diagnosis import checked, summarize
from GCWM.transport_search import transport_comparison

from .test_transport_preview import _plan, _step, station


@pytest.mark.parametrize("arm", ["left", "right"])
def test_failed_lift_shared_only_with_identical_prefix(station, monkeypatch, arm):
    robot, _, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    good = _plan(robot, arm)
    good.pop("next_approach")
    bad = deepcopy(good)
    bad["carry"][0][arm]["xyz"][0] = 1.9
    alt = deepcopy(bad)
    alt["carry"][1][arm]["xyz"][2] += .01
    calls = []
    pair = tools._pair

    def count(*args, **kwargs):
        calls.append(1)
        return pair(*args, **kwargs)

    monkeypatch.setattr(tools, "_pair", count)
    with tools.batch_ik() as batch:
        fail = robot.preview_transport(**bad)
        assert fail["failed_stage"] == "carry" and fail["failed_segment"] == 0
        fail["stages"].clear()
        first = len(calls)
        assert robot.preview_transport(**alt)["stages"]
        assert len(calls) == first > 0 and batch.failures.hits == 1
        for change in (dict(gap_mm=41), dict(carry=good["carry"])):
            robot.preview_transport(**(alt | change))
        robot.protect("other", [.33, -.02, .82], [.01, .01, .01], .001)
        robot.preview_transport(**alt)
        assert batch.failures.hits == 1
    with tools.batch_ik() as batch:
        robot.preview_transport(**bad)
        assert not batch.failures.hits
    assert robot.solve_moves([bad, alt, good])["selected_index"] == 2
    assert env.step_count == 0


def test_rejected_intermediate_leg_reused_with_independent_reports(station):
    robot, _, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    bad, a, b = _step(1.9, -.14, .9), _step(.23, -.14, .9), _step(.25, -.14, .9)
    with tools.batch_ik() as batch:
        rows = robot.preview_routes([[bad, a], [bad, b], [bad], [a]])["routes"]
        assert batch.failures.hits == 1
        assert rows[0] == rows[1] and rows[0] is not rows[1]
        assert rows[0]["failed_segment"] == 0 and rows[3]["predicted_reached"]
    assert env.step_count == 0


def test_overlap_advice_requires_consistent_progress_and_leg():
    def check(index, progress):
        return checked("transport", dict(feasible=False, failed_stage="carry", failed_segment=index,
                                         collision=dict(arm="left", body="payload", obstacle="A",
                                                        path_progress=progress)))

    first = check(1, 0.)
    assert "carry[1] start" in summarize([first, first])["next"]
    assert "All stop at carry[1]" in summarize([first, check(1, .2)])["next"]
    assert "carry" not in summarize([first, check(0, 0)])["next"]
    assert "2/3 stop at carry[1]" in summarize([first, first, check(0, 0)])["next"]


def test_prefix_retains_peer_feedback_exact_numbers_and_cancellation():
    def cancelled():
        raise RuntimeError("cancelled")

    host = SimpleNamespace(_last_obs={}, _scene_memory=SimpleNamespace(lite_mode=True),
                           _check_cancelled=cancelled)
    projected = tools._RouteProjection(host, {})
    memo = tools.FailedPrefixes()

    def keys(x=.24, peer=None):
        leg = _step(x, -.2, .87)
        if peer:
            leg["left"] = peer
        return memo.keys(host, {}, projected, {}, (), "route", [("route", 0, leg)])

    memo.remember(keys(), dict(failed_segment=0, predicted_reached=False))
    assert memo.lookup(host, keys(.2400000000001)) is None
    assert memo.lookup(host, keys(peer=dict(gripper=-1))) is None
    projected._grip_readback["left"] = .3
    assert memo.lookup(host, keys()) is None
    projected._grip_readback.clear()
    with pytest.raises(RuntimeError, match="cancelled"):
        memo.lookup(host, keys())
    projected._slides["active"] = object()
    assert not keys()


def test_transport_comparison_does_not_redirect_failed_lift_to_destination():
    req = dict(object_name="part", arm="right", scope="direct")
    rows = [(i, req, dict(feasible=False, failed_stage="carry", failed_segment=0,
                          collision=dict(arm="right", body="payload", obstacle="table", path_progress=0)))
            for i in (4, 5)]
    advice = transport_comparison(rows)["next"]
    assert "carry[0] start" in advice and "table" in advice
