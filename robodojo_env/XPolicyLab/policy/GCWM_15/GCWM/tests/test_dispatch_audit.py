"""Opt-in native action gate with a real Bridge and a synthetic consumer."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from GCWM.hosts import robodojo_tools as tools
from GCWM.hosts.dispatch_audit import DispatchRejected
from GCWM.hosts.robodojo_native import NativeBackend
from GCWM.hosts.xpolicylab_bridge import Bridge, EpisodeOver, WAIT
from GCWM.hosts.xpolicylab_robodojo import boot
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import Scene


def _action():
    return {f"{arm}_{joint}_joint_state": ([0.0] * 6 if joint == "arm" else [1.0])
            for arm in ("left", "right") for joint in ("arm", "ee")}


def _events(folder):
    return [json.loads(line) for line in (folder / "dispatch.live.jsonl").read_text().splitlines()]


def _host(folder, audit_dir="."):
    bridge = Bridge(poll_s=.02)
    bridge.update_obs({"state": Scene([]).state(), "additional_info": {"irrelevant": "hidden"}})
    toolkit, _ = boot(None, folder, bridge=bridge, env_only=True, audit_dir=audit_dir)
    return bridge, toolkit


def _take(bridge):
    with bridge._cv:
        assert bridge._cv.wait_for(lambda: bridge._action is not None, 3)
    return bridge.get_action()[0]


def test_dispatch_audit_tracks_real_feedback_and_frozen_decision(tmp_path):
    bridge, toolkit = _host(tmp_path)
    robot = RobodojoOfficialColourRobot(NativeBackend(toolkit))
    robot._ledger.set_context(cell=8)
    memory = robot._ledger.memory
    memory.declare(["part"])
    memory.sync_plan(dict(next_id=1, milestones=[dict(id=1, status="active", target="observe", refs=["part"])]))
    version = memory.version
    with ThreadPoolExecutor(1) as threads:
        result = threads.submit(robot.wait, 2)
        for i in range(2):
            act = _take(bridge)
            assert act == _action()
            state = Scene([]).state()
            state["left_ee_joint_state"] = np.array([[.95]])
            state["right_arm_joint_state"] = np.array([.01] * 6)
            bridge.update_obs({"state": state})
        assert result.result(3)["steps_used"] == 2
    rows = _events(tmp_path)
    assert [r["phase"] for r in rows] == ["observation"] + ["validated", "dispatched", "feedback"] * 2
    assert [r["seq"] for r in rows] == [0, 1, 1, 1, 2, 2, 2]
    assert rows[3]["state"]["left_ee_joint_state"] == [.95]
    assert rows[3]["state"] == rows[4]["before"] != rows[1]["action"]
    for entry in rows[1:]:
        assert entry["snapshot_id"] == version
        assert entry["milestone_id"] == 1 and entry["cell"] == 8
        assert entry["decision_id"] == f"D{entry['call_index']}"
        assert entry["tool"] == "wait" and entry["endpoint"] == 1
    assert "hidden" not in str(rows) and "step_limit" not in str(rows)


@pytest.mark.parametrize("mutate", [
    lambda x: x.pop("right_arm_joint_state"),
    lambda x: x.update(extra=[1]),
    lambda x: x.update(left_arm_joint_state=[0.] * 5),
    lambda x: x.update(right_arm_joint_state=[float("nan")] * 6),
    lambda x: x.update(left_ee_joint_state=[1.01]),
    lambda x: x.update(right_ee_joint_state=[True]),
    lambda x: x.update(right_ee_joint_state=[[1.]]),
])
def test_invalid_action_never_enters_queue(tmp_path, mutate):
    bridge, _ = _host(tmp_path)
    action = _action()
    mutate(action)
    with pytest.raises(DispatchRejected):
        bridge.step(action, timeout_s=.05)
    assert bridge.get_action() == WAIT
    row = _events(tmp_path)[-1]
    assert row["phase"] == "rejected" and row["stage"] == "preflight" and not row["dispatched"]


def test_local_refusal_preserves_known_grip(tmp_path):
    bridge, toolkit = _host(tmp_path)
    prim = toolkit._primitives
    prim._holds["left"] = ([0.] * 6, .4)
    with pytest.raises(DispatchRejected):
        tools._act(prim, bridge.get_obs()["state"], {"right": [0.] * 6}, {"right": -1})
    assert not prim.endpoint_pending and prim._holds["left"][1] == .4
    assert not getattr(prim, "_uncertain_grips", {})


@pytest.mark.parametrize("invalid", [None, {}, {"state": {**_action(), "left_ee_joint_state": [float("inf")]}}])
def test_broken_reply_stops_before_another_queued_action(tmp_path, invalid):
    bridge, _ = _host(tmp_path)
    with ThreadPoolExecutor(1) as threads:
        result = threads.submit(bridge.step, _action(), 3)
        assert _take(bridge) == _action()
        bridge.update_obs(invalid)
        with pytest.raises(RuntimeError, match="joint|channel"):
            result.result(3)
    assert bridge.get_action() == []
    with pytest.raises(EpisodeOver):
        bridge.step(_action())
    row = _events(tmp_path)[-1]
    assert row["phase"] == "rejected" and row["stage"] == "feedback" and row["dispatched"]


@pytest.mark.parametrize("dequeued", [False, True])
def test_terminal_without_observation_is_distinct_from_invalid_feedback(tmp_path, dequeued):
    bridge, _ = _host(tmp_path)
    with ThreadPoolExecutor(1) as threads:
        result = threads.submit(bridge.step, _action(), 3)
        with bridge._cv:
            assert bridge._cv.wait_for(lambda: bridge._action is not None, 3)
        if dequeued:
            _take(bridge)
        bridge.episode_end(None)
        with pytest.raises(EpisodeOver):
            result.result(3)
    row = _events(tmp_path)[-1]
    assert row["phase"] == "terminal" and row["dispatched"] == dequeued


def test_unconsumed_command_cannot_be_confirmed_by_an_unrelated_frame(tmp_path):
    bridge, _ = _host(tmp_path)
    with ThreadPoolExecutor(1) as threads:
        result = threads.submit(bridge.step, _action(), 3)
        with bridge._cv:
            assert bridge._cv.wait_for(lambda: bridge._action is not None, 3)
            bridge.update_obs({"state": _action()})
        with pytest.raises(DispatchRejected):
            result.result(3)
    assert bridge.get_action() == []
    assert _events(tmp_path)[-1]["dispatched"] is False


def test_invalid_feedback_survives_immediate_end(tmp_path):
    bridge, _ = _host(tmp_path)
    with ThreadPoolExecutor(1) as threads:
        result = threads.submit(bridge.step, _action(), 3)
        _take(bridge)
        with bridge._cv:
            bridge.update_obs({"state": {}})
            bridge.episode_end(None)
        with pytest.raises(RuntimeError, match="joint"):
            result.result(3)
    assert _events(tmp_path)[-1]["phase"] == "rejected"


def test_unwritable_journal_stops_before_enqueue(tmp_path):
    bridge, toolkit = _host(tmp_path)
    toolkit._audit.path = tmp_path  # A directory cannot be opened as an append stream.
    with pytest.raises(RuntimeError, match="journal unavailable"):
        bridge.step(_action(), timeout_s=.05)
    assert bridge.get_action() == []


def test_audit_path_is_opt_in_append_only_and_per_episode(tmp_path, monkeypatch):
    monkeypatch.delenv("GCWM_AUDIT_DIR", raising=False)
    _host(tmp_path, None)
    assert not (tmp_path / "dispatch.live.jsonl").exists()
    monkeypatch.setenv("GCWM_AUDIT_DIR", ".")
    first, _ = _host(tmp_path, None)
    with pytest.raises(TimeoutError):
        first.step(_action(), timeout_s=0)
    assert first.get_action() == []
    second, _ = _host(tmp_path, None)
    assert second.get_action() == WAIT
    rows = _events(tmp_path)
    assert [row["phase"] for row in rows] == ["observation", "validated", "rejected", "observation"]
    assert rows[0]["episode"] != rows[3]["episode"]
    _host(tmp_path / "other", "")
    assert not (tmp_path / "other/dispatch.live.jsonl").exists()
