"""Ordered batch selection and execution via the real paired-motion interface."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_tools
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_preview_search import PreviewBackend
from .test_transport_preview import _sized_pick, _step
from .test_transport_preview import station as _station

station = _station


def leg(x):
    return dict(left=dict(hold=True), right=dict(xyz=[x, -.1, .92]))


class Backend(PreviewBackend):
    def preview(self, segments):
        reply = super().preview(segments)
        reply["predicted_reached"] = reply["feasible"] and segments[0]["right"]["xyz"][0] != -.1
        return reply


def robot_for(backend):
    robot = RobodojoOfficialColourRobot(backend)
    robot._lite_mode = True
    return robot


def test_batch_dry_run_keeps_public_commands_and_strict_arrival():
    backend = Backend()
    robot = robot_for(backend)
    options = [leg(.1), leg(.1), leg(-.1), leg(-.2), leg(-.3)]
    old = deepcopy(options)
    result = robot.solve_moves(options)
    assert options == old and not backend.moves
    assert result["checked"] == backend.candidates == 3
    assert result["skipped"] == {"duplicate": 1}
    assert result["selected_index"] == 3 and result["next_move"] == leg(-.2)
    assert result["motion"] is None and result["failure"] is None
    result["next_move"]["right"]["xyz"][0] = 5
    assert options == old


@pytest.mark.parametrize("execute", [1, "False", None])
def test_batch_does_not_guess_motion_intent(execute):
    backend = Backend()
    with pytest.raises(ValueError, match="True or False"):
        robot_for(backend).solve_moves([leg(-.2)], execute=execute)
    assert backend.candidates == 0 and not backend.moves


@pytest.mark.parametrize("kind", ["move", "route", "transport"])
def test_batch_uses_same_coordinates_for_preview_and_dispatch(kind, monkeypatch):
    robot = robot_for(Backend())
    seen = []

    def point():
        yield from (-.2, -.1, .92)

    def check(leg):
        seen.append(list(leg["right"]["xyz"]))
        return dict(feasible=True, predicted_reached=True)

    def send(*, milestones, **kwargs):
        check(kwargs)
        return SimpleNamespace(reached=True)

    one = leg(-.2)
    one["right"]["xyz"] = point()
    path = dict(name="test", segments=[one])
    if kind == "move":
        option = one
        monkeypatch.setattr(robot, "preview_both", lambda **kw: check(kw))
    elif kind == "route":
        option = path
        monkeypatch.setattr(robot, "preview_routes",
                            lambda opts: dict(routes=[check(opts[0]["segments"][0])]))
    else:
        option = dict(name="part", arm="right", held_span_mm=30, approach=path,
                      carry=[leg(-.25)], retreat=None)
        monkeypatch.setattr(robot, "preview_transport",
                            lambda **kw: check(kw["approach"]["segments"][0]))
    monkeypatch.setattr(robot, "move_both", send)
    assert robot.solve_moves([option], execute=True)["motion"].reached
    assert seen == [[-.2, -.1, .92]] * 2


@pytest.mark.parametrize("arm", ["left", "right"])
def test_batch_changes_only_the_failed_arm_when_proven_local(station, arm, monkeypatch):
    robot, _, env = station
    robot._lite_mode = True
    other = "right" if arm == "left" else "left"
    sign = -1 if arm == "left" else 1
    bad = dict(xyz=[.28*sign, -.1, .91], pitch=90)
    opts = [{arm: bad, other: dict(xyz=[-sign*x, -.1, .90])} for x in (.2, .3, .4)]
    good = _step(.23*sign, -.14, .90, arm)
    original = robodojo_tools._plans

    def plans(side, q, target, *args, **kwargs):
        if side == arm and abs(target[0, 3]) > .27:
            yield [], None, "out of reach: test", None
        else:
            yield from original(side, q, target, *args, **kwargs)

    monkeypatch.setattr(robodojo_tools, "_plans", plans)
    calls = []
    monkeypatch.setattr(robodojo_tools, "_alternatives", lambda *a, **kw: calls.append(a) or [])
    result = robot.solve_moves(opts + [good])
    assert result["selected_index"] == 3 and result["checked"] == 2
    assert result["skipped"] == {f"unchanged_{arm}_path": 2}
    assert not calls and not env.step_count
    result = robot.solve_moves(opts, execute=True)
    assert result["checked"] == 1 and result["motion"] is None and not env.step_count
    assert result["failure"]["failed_arm"] == result["ik_advice"]["arm"] == arm
    assert len(calls) == 1 and "_batch_failed_arm" not in str(result)


def test_batch_no_pruning_from_coupled_check_or_reason_text(monkeypatch):
    robot = robot_for(Backend())
    a = dict(left=dict(xyz=[-.1, -.1, .91]), right=dict(hold=True))
    b = dict(a, right=dict(xyz=[.21, -.16, .93]))
    results = iter([dict(feasible=False, reason="left: out of reach: simulated",
                         collision=dict(arm="left", body="payload", obstacle="hand")),
                    dict(feasible=True, predicted_reached=True)])
    monkeypatch.setattr(robot, "preview_both", lambda **kwargs: next(results))
    assert robot.solve_moves([a, b])["selected_index"] == 1


def test_batch_preserves_existing_cell_budget_and_action_count(tmp_path):
    backend = Backend()
    robot = robot_for(backend)
    toolkit = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    result = toolkit.execute_tool("python", {"code": f"""
options = [{leg(.1)!r}]
options.extend(dict(left=dict(hold=True), right=dict(xyz=[k/100, -.1, .92]))
               for k in range(11, 23))
s = robo.solve_moves(options + [{leg(-.2)!r}], execute=True)
print(s["checked"],s["stop"],s["untested_from"])
"""}).result
    assert result["stdout"].strip() == "12 preview_budget 12", result
    assert not backend.moves
    result = toolkit.execute_tool("python", {"code": f"""
s = robo.solve_moves([{leg(-.1)!r}, {leg(-.2)!r}, {leg(-.3)!r}], execute=True)
print(s["selected_index"],s["motion"].reached, s["next_move"])
"""}).result
    assert result["stdout"].strip() == "1 True None", result
    assert len(backend.moves) == 1 and backend.moves[0]["right"]["xyz"][0] == -.2


@pytest.mark.parametrize("kind", ["route", "transport"])
@pytest.mark.parametrize("arm", ["left", "right"])
def test_batch_rechecks_grasp_and_executes_only_selected_first_leg(station, arm, kind):
    robot, _, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    plan = _sized_pick(robot, arm)
    first, _ = plan["approach"]
    shifted = deepcopy(first)
    shifted[arm]["xyz"][2] += .001
    good = plan["approach"] if kind == "route" else plan
    options = [first, shifted, good, first]
    before = deepcopy(options)
    result = robot.solve_moves(options, execute=True)
    assert result["selected_index"] == 2 and result["checked"] == 2, result
    assert result["skipped"] == {"unchanged_entry_requirement": 1}
    assert result["motion"].reached and result["next_move"] is None
    assert env.step_count == result["motion"].steps_used and env.step_count > 0
    assert [r.tool for r in robot._ledger.records if r.stateful] == ["move_both"]
    assert options == before


def test_batch_never_falls_through_after_execution_failure(monkeypatch):
    backend = Backend()
    robot = robot_for(backend)
    issued = []
    ids = dict(right=4)
    contact = dict(arm="right", obstacle="base", body="payload", start=.9)

    def move(**kwargs):
        issued.append(kwargs)
        return SimpleNamespace(blocked=True, reached=False, steps_used=0)

    monkeypatch.setattr(robot, "move_both", move)
    choice = dict(leg(-.2), contact=contact)
    result = robot.solve_moves([choice, leg(-.3)], milestones=ids, execute=True)
    assert result["motion"].blocked and result["selected_index"] == 0
    assert issued == [dict(choice, milestones=ids)] and backend.candidates == 1


def test_batch_missing_arrival_is_never_automatic_execution():
    backend = PreviewBackend()
    result = robot_for(backend).solve_moves([leg(-.2)], execute=True)
    assert not backend.moves and result["selected_index"] is None
    assert "tolerance" in result["failure"]["reason"]
