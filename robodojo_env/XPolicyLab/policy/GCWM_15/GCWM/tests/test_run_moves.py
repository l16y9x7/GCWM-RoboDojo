"""Actor-selected sequences use ordinary move_both commands and feedback."""

from copy import deepcopy
from dataclasses import replace

import pytest

from GCWM._backend import MotionPaused
from GCWM.arms import ArmToolkit
from GCWM.lite_display import compact_print
from GCWM.robodojo import DualMove, Gripper

from .test_solve_moves import Backend, leg, robot_for
from .test_transport_preview import _sized_pick
from .test_transport_preview import station as _station

station = _station


@pytest.mark.parametrize("arm", ["left", "right"])
def test_native_sequence_entry_close_and_conditional_stop(station, arm):
    robot, _, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    pre, entry = _sized_pick(robot, arm)["approach"]
    hold = "left" if arm == "right" else "right"
    close = {
        hold: dict(hold=True),
        arm: dict(gripper=robot.CLOSE),
        "contact": dict(arm=arm, body="gripper", obstacle="part", start=0),
    }
    result = robot.run_moves([pre, entry, close, pre], stop_if=lambda i, r: i == 2)
    assert result["completed_segments"] == 3 and result["stop"] == "stop_if"
    assert result["steps_used"] == env.step_count > 0
    assert getattr(result["motion"], arm).commanded == "closed"
    assert len([rec for rec in robot._ledger.records if rec.stateful]) == 3


@pytest.mark.parametrize("arm", ["left", "right"])
def test_run_moves_keeps_explicit_grip_and_lift_in_one_cell(arm, tmp_path):
    backend = Backend()
    robot = robot_for(backend)
    other = "right" if arm == "left" else "left"
    tools = ArmToolkit(robot, workspace=tmp_path, images="none", feedback="pure")
    result = tools.execute_tool(
        "python",
        {
            "code": f"""
def seg(spec): return dict({arm}=spec, {other}=dict(hold=True))
seq = [seg(dict(xyz=[-.2, 0, .95],gripper=robo.OPEN,entry_gap_mm=50)),
       seg(dict(xyz=[-.2, 0, .91])),seg(dict(gripper=robo.CLOSE)),
       seg(dict(xyz=[-.2, 0, .92]))]
out = robo.run_moves(seq)
print(out["completed_segments"], out["steps_used"], out["stop"],
      out["motion"] is out["motions"][-1])
"""
        },
    ).result
    assert "4 4 None True" in result["stdout"], result
    assert len(backend.moves) == 4
    assert all(s[other] == {"hold": True} for s in backend.moves)
    commands = [s[arm]["gripper"] for s in backend.moves]
    assert commands == [robot.OPEN, robot.KEEP, robot.CLOSE, robot.KEEP]
    assert 0 < backend.moves[0][arm]["opening"] < 1
    assert backend.candidates == 0


def test_run_moves_stops_only_at_callers_condition(monkeypatch):
    robot = robot_for(Backend())
    actual = []

    def send(**kw):
        actual.append(kw)
        grip = Gripper("right", "closed", 0.1, None, None, 2, 2, False)
        return DualMove(None, grip, True, False, 2, False, None)

    monkeypatch.setattr(robot, "move_both", send)
    path = [leg(-0.1), dict(left=dict(hold=True), right=dict(gripper=robot.CLOSE)), leg(-0.2)]
    saved = deepcopy(path)

    def stop(i, r):
        return i == 1 and r.right.holding is not True

    result = robot.run_moves(path, milestones={"right": 2}, stop_if=stop)
    assert result["stop"] == "stop_if" and result["completed_segments"] == 2
    assert result["steps_used"] == 4 and len(actual) == 2
    assert all(a["milestones"] == {"right": 2} for a in actual)
    assert path == saved
    # Unknown support is not an implicit veto. The actor can choose to continue.
    assert robot.run_moves(path)["completed_segments"] == 3


@pytest.mark.parametrize("end", ["truncated", "blocked", "missed", "suspected drop"])
def test_run_moves_preserves_actual_interruptions(end, monkeypatch):
    robot = robot_for(Backend())
    calls = []
    good = DualMove(None, None, True, False, 3, False, None)

    def send(**kw):
        calls.append(kw)
        if len(calls) == 1:
            return good
        if end == "suspected drop":
            raise MotionPaused()
        return replace(
            good,
            reached=end == "truncated",
            blocked=end == "blocked",
            truncated=end == "truncated",
            reason=end,
            steps_used=1,
        )

    monkeypatch.setattr(robot, "move_both", send)
    if end == "suspected drop":
        with pytest.raises(MotionPaused):
            robot.run_moves([leg(-0.1)] * 3)
    else:
        result = robot.run_moves([leg(-0.1)] * 3)
        assert result["stop"] == end and result["steps_used"] == 4
        assert result["completed_segments"] == (2 if end == "truncated" else 1)
        assert len(result["motions"]) == 2
    assert len(calls) == 2


def test_run_moves_validates_shape_before_moving_and_snapshots():
    backend = Backend()
    robot = robot_for(backend)
    for args in [[], [leg(-0.1), {"right": {}}], [leg(-0.1), dict(left={}, right={})]]:
        with pytest.raises(ValueError):
            robot.run_moves(args)
    with pytest.raises(ValueError):
        robot.run_moves([leg(-0.2)], stop_if=1)
    for bad in [dict(body="gripper"), dict(body="gripper", arm="left", obstacle="part", start=2)]:
        with pytest.raises(ValueError, match="contact"):
            robot.run_moves([leg(-0.2), dict(leg(-0.3), contact=bad)])
    assert not backend.moves
    legs = [leg(-0.2) for _ in range(6)]
    legs[0]["right"]["xyz"] = iter([-0.1, -0.1, 0.91])

    def check(i, motion):
        legs[-1]["right"]["xyz"][0] = 0.8

    result = robot.run_moves(legs, stop_if=check)
    assert len(backend.moves) == result["completed_segments"] == 6
    assert backend.moves[0]["right"]["xyz"][0] == -0.1
    assert backend.moves[-1]["right"]["xyz"][0] == -0.2


def test_lite_sequence_echo_keeps_each_motion_once():
    a = DualMove(None, None, True, False, 3, False, None)
    b = replace(a, reached=False, reason="stopped short")
    row = dict(completed_segments=1, motion=b, motions=[a, b])
    shown = compact_print(repr(row))
    assert shown.count("DualMove(") == 2 and shown.count("stopped short") == 1
    assert repr(row).count("DualMove(") == 3
    assert "see motion" not in compact_print(repr(dict(row, motion=a)))
