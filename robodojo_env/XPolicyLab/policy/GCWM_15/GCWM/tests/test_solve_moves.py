"""Ordered batch selection and execution via the real paired-motion interface."""

import ast
from copy import deepcopy
from types import SimpleNamespace

import pytest

from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_tools
from GCWM.preview_search import PreviewSearch
from GCWM.robodojo import DualMove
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


@pytest.mark.parametrize("execute", [1, "False", None, "all", "Route"])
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
    good = plan["approach"] if kind == "route" else plan
    tentative = deepcopy(plan)
    tentative["approach"][0][arm]["gap_mm"] = 36  # measured width 40 mm, no physical obstacle
    preferred = tentative["approach"] if kind == "route" else tentative
    options = [preferred, good]
    before = deepcopy(options)
    result = robot.solve_moves(options, execute=True)
    assert result["selected_index"] == 0 and result["checked"] == 1, result
    assert result["skipped"] == {}
    assert arm in result["preview"]["grasp_warnings"]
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


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("kind", ["route", "transport"])
def test_batch_route_executes_only_explicit_approach(station, arm, kind):
    robot, _, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    plan = _sized_pick(robot, arm)
    path = dict(name="entry", segments=plan["approach"])
    choice = path if kind == "route" else dict(plan, approach=path)
    before = deepcopy(choice)
    result = robot.solve_moves([choice], execute="route")
    assert result["selected_index"] == 0 and result["next_move"] is None
    assert result["stop"] is None and result["completed_segments"] == 2
    assert len(result["motions"]) == 2 and result["motion"] == result["motions"][-1]
    assert env.step_count == result["steps_used"] == sum(m.steps_used for m in result["motions"])
    assert [r.tool for r in robot._ledger.records if r.stateful] == ["move_both"] * 2
    assert choice == before and not robot._loaded_arms()


def test_batch_route_checks_entire_path_before_any_dispatch(tmp_path):
    backend = Backend()
    robot = robot_for(backend)
    toolkit = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    # First route is reachable only up to the second waypoint.
    choices = [[leg(-.2), leg(.2)], [leg(-.3), leg(-.4)], [leg(-.5)]]
    result = toolkit.execute_tool("python", {"code": f"""
s = robo.solve_moves({choices!r}, execute="route")
print(s["selected_index"],s["checked"],s["completed_segments"],s["steps_used"],s["stop"])
"""}).result
    assert result["stdout"].strip() == "1 2 2 2 None", result
    assert [m["right"]["xyz"][0] for m in backend.moves] == [-.3, -.4]


def test_batch_route_stops_at_first_missed_endpoint(monkeypatch):
    backend = Backend()
    robot = robot_for(backend)
    sent = []

    def move(**kwargs):
        sent.append(kwargs)
        ok = len(sent) == 1
        return DualMove(None, None, ok, False, 3, False, None if ok else "missed")

    monkeypatch.setattr(robot, "move_both", move)
    path = [leg(-.23), leg(-.26), leg(-.29)]
    path[1]["right"]["xyz"] = iter(path[1]["right"]["xyz"])
    result = robot.solve_moves([path, [leg(-.35)]], execute="route", milestones={"right": 5})
    assert result["selected_index"] == 0 and backend.candidates == 1
    assert result["stop"] and not result["motion"].reached
    assert result["completed_segments"] == 1 and result["steps_used"] == 6
    assert [m["right"]["xyz"][0] for m in sent] == [-.23, -.26]
    assert all(m["milestones"] == {"right": 5} for m in sent)


def test_batch_missing_arrival_is_never_automatic_execution():
    backend = PreviewBackend()
    result = robot_for(backend).solve_moves([leg(-.2)], execute=True)
    assert not backend.moves and result["selected_index"] is None
    assert "tolerance" in result["failure"]["reason"]


def test_batch_printed_failure_maps_checked_indices_only(tmp_path, monkeypatch):
    backend = Backend()
    robot = robot_for(backend)
    toolkit = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    monkeypatch.setattr(PreviewSearch, "MAX_CANDIDATES", 4)
    outcomes = iter([
        dict(feasible=False, reason="planned step 14: left hand may intersect the table"),
        dict(feasible=False, reason="right: every solution puts part of the arm into the table"),
        dict(feasible=False, reason="planned step 8: left hand may intersect the table"),
        dict(feasible=True, predicted_reached=False),
    ])
    monkeypatch.setattr(backend, "preview", lambda segments: next(outcomes))
    options = [leg(x) for x in (.1, .2, .2, .3, .4, .5)]
    out = toolkit.execute_tool("python", {"code": f"""
res = robo.solve_moves({options!r}, execute=True)
print(res["failure"])
print(res["checked"], res["skipped"]["duplicate"], res["untested_from"])
"""}).result
    failure, counts = out["stdout"].splitlines()
    assert counts == "4 1 5"
    failure = ast.literal_eval(failure)
    assert failure["index"] == 4 and "tolerance" in failure["reason"]
    first, second, third = failure["groups"]
    assert first == dict(indices=[0, 3], reason="left hand may intersect the table",
                         planned_steps=[14, 8])
    assert second["indices"] == [1] and "right" in second["reason"]
    assert third == dict(indices=[4], reason=failure["reason"])
    assert not backend.moves


def test_batch_keeps_candidate_specific_contact_and_separate_stages(monkeypatch):
    robot = robot_for(Backend())

    def preview(**kw):
        x = kw["approach"][0]["right"]["xyz"][0]
        collision = dict(arm="left", body="payload", obstacle="right gripper",
                         contact_candidate=dict(arm="right", obstacle="left_payload",
                                                body="gripper", start=x),
                         contact_note="Only for intentional contact.")
        stage = "approach" if x < .3 else "carry"
        return dict(feasible=False, reason="payload contact", collision=collision,
                    scope="through_carry", release_checked=False, retreat_checked=False,
                    failed_stage=stage, failed_segment=0)

    monkeypatch.setattr(robot, "preview_transport", preview)
    a, b, c = [dict(approach=[leg(x)], carry=[leg(-.1)]) for x in (.1, .2, .3)]
    opts = [a, dict(a, retreat=None), b, c]
    result = robot.solve_moves(opts)
    assert "retreat" not in a and result["checked"] == 3
    assert result["skipped"] == {"duplicate": 1}
    last = result["failure"]
    assert last["scope"] == "through_carry"
    assert not last["release_checked"] and not last["retreat_checked"]
    assert last["collision"]["contact_candidate"]["start"] == .3
    first, second = last["groups"]
    assert first["indices"] == [0, 2] and first["failed_stage"] == "approach"
    assert first["example"]["index"] == 0 and "contact_candidate" not in first["collision"]
    assert first["example"]["contact_candidate"]["start"] == .1
    assert "intentional" in first["example"]["contact_note"]
    assert second["indices"] == [3] and second["failed_stage"] == "carry"
    assert second["example"]["index"] == 3


def test_batch_distinguishes_secondary_grasp_and_entry_failures(monkeypatch):
    from GCWM import candidate_search

    robot = robot_for(Backend())
    problem = ("left", 0, "keep entry needs contact data")
    extra = iter([None, None, None, problem, problem])
    monkeypatch.setattr(candidate_search, "_entry_problem", lambda *args: next(extra))
    outcome = dict(feasible=False, reason="right grasp: pad depth outside range")
    depth = dict(arm="right", code="pad_depth", tcp_shift_mm=[2, 8])
    responses = iter([depth, dict(depth, tcp_shift_mm=[3, 6]),
                      dict(depth, also="transverse"), depth])
    monkeypatch.setattr(robot, "preview_both",
                        lambda **kw: dict(outcome, grasp_constraints=next(responses)))
    result = robot.solve_moves([leg(v/10) for v in range(5)])
    assert result["checked"] == 4 and result["skipped"] == {"unchanged_entry_requirement": 1}
    first, second, third = result["failure"]["groups"]
    assert first["indices"] == [0, 1]
    assert first["example"] == dict(index=0, grasp_constraints=depth)
    assert second["indices"] == [2] and second["also"] == "transverse"
    assert third["indices"] == [3]
    assert third["entry_requirement"] == dict(arm="left", segment=0, reason=problem[2])
