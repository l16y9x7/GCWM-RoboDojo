"""Only immutable wrist recordings can be reused. No active episode has a read quota."""

import json
import threading
from unittest.mock import patch

import numpy as np
import pytest

from GCWM._backend import EpisodeFinished
from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_native as native
from GCWM.openai_runtime import run_openai_agent
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import world  # noqa: F401


@pytest.fixture
def session(world, tmp_path):
    scene, sam, _ = world
    host = native.NativeToolkit(scene, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    robot._lite_mode = True
    tools = ArmToolkit(robot, workspace=tmp_path / "w", images=False, feedback="pure")
    return robot, tools, scene, host


def test_reuse_recorded_view_separates_arms_steps_and_height(session):
    r, tools, scene, host = session
    cam = "cam_right_wrist"
    with patch.object(host, "execute_tool", wraps=host.execute_tool) as backend:
        a = r._view(cam, -1)
        assert a is r._view(cam, 0)
        b = r._view("cam_left_wrist", 0)
        assert a is not b and backend.call_count == 2
        result = tools.execute_tool("python", {"code": """
rc = np.array([(240,j) for j in range(200,230)])
cam = 'cam_right_wrist'
xyz = [robo.intersect_plane(p,.75,cam,step=0) for p in rc]
batch = robo.intersect_plane(rc,.75,cam,step=0)
assert np.allclose(xyz, batch) and np.allclose(robo.project(batch,cam,step=0), rc)
assert not np.allclose(batch, robo.intersect_plane(rc,.77,cam,step=0))
"""}).result
        assert "exception" not in result, result
        assert backend.call_count == 2 and scene.step_count == 0
        scene.joints["right"][0] += .12
        host._record_endpoint()
        updated = r._view(cam, -1)
        assert not np.allclose(updated.pose, a.pose)
        assert r._view(cam, -2) is a and r._view(cam, 1) is updated
        assert r._last_state.step == 1 and backend.call_count == 3


def test_pending_motion_never_uses_an_old_latest_alias(session):
    r, _, scene, host = session
    a = r._view("cam_right_wrist", -1)
    scene.joints["right"][0] += .11
    host._primitives.endpoint_pending = True
    b = r._view("cam_right_wrist", -1)
    assert len(host.state.records) == 2 and r._last_state.step == 1
    assert not np.allclose(a.pose, b.pose)
    assert r._view("cam_right_wrist", 0) is a


@pytest.mark.parametrize("reason", ["truncated", "timeout", "cancelled"])
def test_terminal_probe_stops_reads_and_cached_views(session, reason):
    r, tools, scene, host = session
    r._view("cam_left_wrist", 0)
    if reason == "truncated":
        r._truncated = True
    else:
        r._stop_episode(reason)
    with patch.object(host, "execute_tool", wraps=host.execute_tool) as backend:
        for read in (r.state, lambda: r._view("cam_left_wrist", 0)):
            with pytest.raises(EpisodeFinished) as exc:
                read()
            assert exc.value.reason == reason
        result = tools.execute_tool("python", {"code": "robo.state()"}).result
        assert result["episode_finished"] == reason
        assert not backend.called and scene.step_count == 0


def test_compute_only_loops_cancel_and_live_helpers_survive_across_cells(session):
    r, tools, _, host = session
    code = ("def earlier(n):\n    total=0\n    for i in range(n):\n        total+=i\n"
            "    return total\nassert earlier(100000)==4999950000\n"
            "assert sum(i*j for i in range(100) for j in range(20) if j%2)==495000")
    initial = tools.execute_tool("python", {"code":code})
    assert initial.ok, initial.result
    # A bounded test even if polling is accidentally removed.
    timer = threading.Timer(.04, lambda: r._stop_episode("timeout"))
    timer.start()
    try:
        out = tools.execute_tool("python", {"code":"earlier(10000000)"}).result
    finally:
        timer.cancel()
    assert out.get("episode_finished") == "timeout", out


@pytest.mark.parametrize("code", [
    "s=0\nwhile s<10000000:\n    s+=1",
    "sum(i for i in range(10000000))",
    "for i in range(10000000):\n    pass",
])
def test_client_cancellation_during_pure_computation(session, code):
    _, tools, _, host = session
    with patch.object(host, "episode_over", side_effect=[False, True]):
        out = tools.execute_tool("python", {"code":code}).result
    assert out.get("episode_finished") == "cancelled", out


def test_terminal_observation_needs_no_followup_request(session, tmp_path):
    r, toolkit, scene, _ = session
    scene.step_limit = 1
    calls = []
    def reply(_url, body, _timeout):
        calls.append(1)
        assert len(calls) == 1
        fn = dict(name="python", arguments=json.dumps(dict(code="robo.wait(2)\nrobo.state()")))
        return 200, {"choices":[dict(message=dict(tool_calls=[dict(id="t", function=fn)]),
                                    finish_reason="tool_calls")]}
    run_openai_agent("scene", [], toolkit, model="test", base_url="http://localhost/v1",
                     api_key=None, max_turns=5, budget_s=20, out_dir=tmp_path, lite_mode=True,
                     transport=reply, nudges=0, retries=0)
    assert r._truncated and scene.step_count == 1 and len(calls) == 1
    with patch.object(r._backend, "execute_tool", side_effect=AssertionError("unexpected read")):
        assert r.state() is r._last_state and r.state().truncated
        assert toolkit.execute_tool("python", {"code": "robo.state()"}).result["episode_finished"] == "truncated"


def test_truncation_stops_sibling_tools(session, tmp_path):
    _, toolkit, scene, _ = session
    scene.step_limit = 1

    def reply(_url, body, _timeout):
        calls = [dict(id="move", function=dict(name="python", arguments=json.dumps({"code":"robo.wait(2)"}))),
                 dict(id="after", function=dict(name="finish", arguments=json.dumps({"status":"success"})))]
        return 200, {"choices":[dict(message=dict(tool_calls=calls), finish_reason="tool_calls")]}

    summary = run_openai_agent("scene", [], toolkit, model="test", base_url="offline",
                               api_key=None, max_turns=5, budget_s=20, out_dir=tmp_path, lite_mode=True,
                               transport=reply, nudges=0, retries=0)
    assert len(toolkit.turns) == 1 and summary["tool_calls"] == {"python": 1}
    assert scene.step_count == 1 and toolkit.finish is None


@pytest.mark.parametrize("reason", ["terminated", "cancelled"])
def test_terminal_signal_while_waiting_for_a_reply(session, tmp_path, reason):
    robot, toolkit, scene, _ = session
    ended = threading.Event()

    def reply(_url, _body, _timeout):
        if reason == "terminated":
            # RoboDojo takes finality from the evaluation client, not a tool's success flag.
            ended.set()
        else:
            robot._stop_episode(reason)
        call = dict(id="late", function=dict(name="python", arguments=json.dumps({"code": "robo.wait(2)"})))
        return 200, {"choices": [dict(message=dict(tool_calls=[call]), finish_reason="tool_calls")]}

    summary = run_openai_agent("scene", [], toolkit, model="test", base_url="offline",
                               api_key=None, max_turns=5, budget_s=20, out_dir=tmp_path, lite_mode=True,
                               transport=reply, nudges=0, retries=0, should_stop=ended.is_set)
    assert summary["requests"] == 1 and not toolkit.turns and not scene.step_count


def test_nonterminal_primitive_success_still_allows_actor_to_compute(session):
    robot, toolkit, scene, _ = session
    robot._absorb({"state": {}, "step": 0, "terminated": True})
    result = toolkit.execute_tool("python", {"code": "print(sum(range(10000)))"})
    assert result.ok and result.result["stdout"].strip() == "49995000" and scene.step_count == 0
