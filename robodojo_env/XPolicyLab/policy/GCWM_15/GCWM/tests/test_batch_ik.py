"""Batch IK only changes the cost and timing of optional nearby-pose advice."""

import json
from contextvars import Context
from unittest.mock import Mock

import pytest

from GCWM.hosts import robodojo_native as native
from GCWM.hosts import robodojo_tools as tools
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import Scene
from .test_robodojo_motion import sim as _sim

sim = _sim
HOLD = {"hold": True}


def target(arm, z=1.0):
    other = "right" if arm == "left" else "left"
    xyz = [-.3 if arm == "left" else .3, -.1, z]
    return {arm: dict(xyz=xyz, pitch=90, yaw=0, roll=0), other: HOLD}


@pytest.fixture
def unreachable(monkeypatch):
    def plans(*args, **kwargs):
        yield [], None, "out of reach: no target", None

    monkeypatch.setattr(tools, "_plans", plans)


def test_lazy_alternatives_use_one_snapshot_and_cannot_select_a_move(sim, monkeypatch, unreachable):
    env, prims, start = sim
    first = target("right")
    calls = Mock(return_value=["pitch=60 at this position"])
    monkeypatch.setattr(tools, "_alternatives", calls)
    with tools.batch_ik() as search:
        assert search.advice() is None
        for segment in (first, target("left"), target("right", 1.1)):
            result = tools.preview_both(prims, start, **segment)
            assert not result["feasible"] and not result["predicted_reached"]
            assert result["reason"] == result["_batch_failed_arm"] + ": out of reach: no target"
        first["right"]["xyz"][2] = .7
        start["right"][0] = 1.
        assert not calls.called
    note = search.advice()
    assert note == dict(arm="right", xyz=[.3, -.1, 1.], pitch=90., yaw=0., roll=0.,
                        alternatives=["pitch=60 at this position"])
    assert json.loads(json.dumps(search.advice())) == note
    assert calls.call_count == 1 and calls.call_args.args[-1]["right"][0] == 0.
    assert not env.actions


def test_batch_ik_is_nested_and_resets_on_errors(sim, monkeypatch, unreachable):
    _, prims, start = sim
    monkeypatch.setattr(tools, "_alternatives", lambda *a, **kw: ["suggestion"])

    def request(arm):
        return tools.preview_both(prims, start, **target(arm))

    with tools.batch_ik() as outer:
        with pytest.raises(RuntimeError), tools.batch_ik() as inner:
            request("left")
            raise RuntimeError("aborted")
        assert "suggestion" in Context().run(request, "right")["reason"]
        assert outer.advice() is None
        request("right")
    assert inner.advice()["arm"] == "left" and outer.advice()["arm"] == "right"
    ordinary = request("left")
    assert "suggestion" in ordinary["reason"] and "_batch_failed_arm" not in ordinary


def test_batch_cancellation_propagates_before_first_deferred_solve(sim, monkeypatch, unreachable):
    env, _, start = sim
    host = native._Primitives(env, None)
    with tools.batch_ik() as search:
        tools.preview_both(host, start, **target("right"))
    host.cancelled.set()
    solve = Mock()
    monkeypatch.setattr(tools.kin, "best_solution", solve)
    with pytest.raises(native.Cancelled):
        search.advice()
    assert not solve.called and not env.actions


def test_projected_failures_and_executions_cannot_mark_live_pruning(sim, monkeypatch, unreachable):
    env, prims, start = sim
    alts = Mock(return_value=["suggestion"])
    monkeypatch.setattr(tools, "_alternatives", alts)
    with tools.batch_ik() as search:
        projection = tools._RouteProjection(prims, env.get_obs()["state"])
        projected = tools._preview_pair(prims, start, **target("left"), projection=projection)
        assert not projected["feasible"] and "_batch_failed_arm" not in projected
        assert not alts.called
        actual = tools.move_both(prims, start, **target("right"))
        assert actual["blocked"] and "suggestion" in actual["reason"]
        assert "_batch_failed_arm" not in actual and not env.actions
        assert search.advice()["arm"] == "left"


def test_grasp_failure_does_not_mark_independent_ik_failure(sim, monkeypatch):
    env, prims, start = sim
    monkeypatch.setattr(tools, "_entry_review", lambda *a, **kw: ("bad contacts", None))
    with tools.batch_ik() as search:
        result = tools.preview_both(prims, start, **target("left", .85))
        assert result["reason"].startswith("left grasp: bad contacts")
        assert "_batch_failed_arm" not in result and search.advice() is None
    assert not env.actions


def test_batch_ik_reaches_native_backend_and_preserves_actual_preview(tmp_path):
    env = Scene([])
    host = native.NativeToolkit(env, None, tmp_path)
    robo = RobodojoOfficialColourRobot(native.NativeBackend(host))
    reachable = target("right", .85)
    before = robo.preview_both(**reachable)
    assert before["feasible"] and before["predicted_reached"]
    with tools.batch_ik() as search:
        refused = robo.preview_both(**target("right"))
        assert refused["_batch_failed_arm"] == "right" and not refused["feasible"]
        assert "reachable instead" not in refused["reason"]
        assert robo.preview_both(**reachable) == before
    assert any(p.startswith("pitch=") for p in search.advice()["alternatives"])
    assert env.step_count == 0


def test_collision_still_checks_the_pair_and_cannot_prune_the_arm(tmp_path):
    env = Scene([])
    host = native.NativeToolkit(env, None, tmp_path)
    robo = RobodojoOfficialColourRobot(native.NativeBackend(host))
    move = target("right", .85)
    robo.protect("object", move["right"]["xyz"], [.12, .12, .10])
    with tools.batch_ik() as search:
        refused = robo.preview_both(**move)
        assert not refused["feasible"] and refused["collision"]["obstacle"] == "object"
        assert "_batch_failed_arm" not in refused and search.advice() is None
    assert env.step_count == 0
