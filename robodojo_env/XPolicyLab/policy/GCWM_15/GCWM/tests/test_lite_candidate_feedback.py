"""Cell-level feedback must never prune another way to move."""
from unittest.mock import patch

import pytest

from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_tools as host
from GCWM.preview_diagnosis import collect, summarize
from GCWM.preview_search import PreviewSearch

from .test_solve_moves import Backend, leg, robot_for
from .test_transport_preview import _plan, _step
from .test_transport_preview import station as _station

station = _station


def session(tmp_path):
    backend = Backend()
    robot = robot_for(backend)
    robot._ledger.memory.lite_mode = True
    return ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure"), backend


def test_common_condition_survives_mixed_preview_failures(tmp_path, monkeypatch):
    tools, backend = session(tmp_path)
    reason = "Finish the right approach, check both pads, then close in place. Inspect step 4."

    def guard(route, **kwargs):
        return [dict(s, right=dict(s["right"], _entry_refusal=reason)) for s in route]

    monkeypatch.setattr(tools.robo, "_guard_entry_route", guard)
    monkeypatch.setattr(PreviewSearch, "MAX_CANDIDATES", 3)
    options = [leg(.1), leg(-.1), leg(.2), leg(.3)]
    code = f"for v in {options}:\n print(robo.preview_both(**v)['feasible'])"
    result = tools.execute_tool("python", {"code": code}).result
    report = result["preview_summary"]
    assert report["checked"] == backend.candidates == 3
    assert report["passed"] == 0
    assert report["failure_counts"] == dict(collision=2, arrival_error=1)
    assert report["common_entry"][0]["arm"] == "right"
    assert "KEEP" in report["next"]
    assert result["preview_search"]["next"] == report["next"]
    assert not backend.moves
    assert "preview_summary" not in tools.execute_tool("python", {"code": "print(0)"}).result


@pytest.mark.parametrize("difference", ["arm", "segment", "wording", "absent", "passed"])
def test_common_condition_requires_all_actual_entries(difference):
    a = dict(right={"_entry_refusal": "First. Recheck one."})
    b = a
    if difference == "arm":
        b = dict(left=a["right"])
    if difference == "wording":
        b = dict(right={"_entry_refusal": "First. Recheck two."})
    if difference == "absent":
        b = {}
    args = {"candidates": [[a], [{}, b] if difference == "segment" else [b]]}
    results = [dict(feasible=False, reason="right: out of reach"),
               dict(feasible=difference == "passed", predicted_reached=difference == "passed")]
    report = summarize(collect("preview_routes", args, results))
    assert "common_entry" not in report
    assert report["checked"] == 2 and report["passed"] == int(difference == "passed")
    assert "routes[i]" in report["read"]


def test_path_summary_does_not_assume_arrival_without_prediction():
    checks = collect("preview_routes", {"candidates": [[], []]},
                     [dict(feasible=True), dict(feasible=False, reason="left: out of reach")])
    report = summarize(checks)
    assert report["passed"] == 0
    assert report["failure_counts"] == dict(arrival_unknown=1, unreachable=1)


def test_repeated_opening_issue_does_not_hide_other_geometry_errors():
    cmd = {"right": {"_entry_refusal": "Finish the approach, check both pads."}}
    rows = [dict(feasible=False, grasp_constraints={"code": code})
            for code in ("pad_depth", "insufficient_gap", "transverse", "collision")]
    report = summarize([c for row in rows for c in collect("preview_both", cmd, [row])])
    assert report["failure_counts"] == dict(
        grasp_depth=1, grasp_width=1, grasp_transverse=1, collision=1)
    assert "KEEP" in report["next"] and "clearance" in report["next"]


def test_lite_loop_exposes_route_fields_even_when_only_printing_top_level(tmp_path):
    tools, backend = session(tmp_path)
    candidates = [[leg(.1)], [leg(-.2)]]
    code = f"r=robo.preview_routes({candidates}); print(r.get('feasible'),r['selected_index'])"
    out = tools.execute_tool("python", {"code": code}).result
    assert out["stdout"].strip() == "None 1"
    report = out["preview_summary"]
    assert report["passed"] == 1 and "routes[i]" in report["read"]
    assert not backend.moves


def test_solve_moves_counts_actual_checks_and_avoids_duplicate_report(tmp_path):
    tools, backend = session(tmp_path)
    code = f"x=robo.solve_moves({[leg(.1),leg(.1),leg(.2)]}); print(x['failure'])"
    out = tools.execute_tool("python", {"code": code}).result
    result = tools._globals["x"]
    summary = result["failure"]["summary"]
    assert summary["checked"] == backend.candidates == 2 and result["skipped"] == {"duplicate": 1}
    assert summary["failure_counts"] == {"collision": 2}
    assert "preview_summary" not in out and not backend.moves


def test_transport_diagnosis_drops_checks_before_scene_change(station):
    robot, _, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    plan = _plan(robot)
    robot.preview_transport(**plan)
    checks = robot._ledger.preview_search.diagnostics
    assert len(checks) == 1 and checks[0].tool == "preview_transport"
    robot.protect("extra", [.42, -.14, .8], [.02, .02, .04], .001)
    assert not checks and env.step_count == 0


@pytest.mark.parametrize("arm", ["left", "right"])
def test_native_lite_cache_saves_ik_only(station, arm):
    robot, _, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    x = .23 if arm == "right" else -.23
    request = _step(x, -.14, .90, arm)
    with (patch.object(kin, "best_solution", wraps=kin.best_solution) as best,
          patch.object(host, "_path_issue", wraps=host._path_issue) as check):
        first = robot.preview_both(**request)
        n, c = best.call_count, check.call_count
        assert n and c and first["feasible"]
        first["feasible"] = False
        assert robot.preview_both(**request)["feasible"]
        assert best.call_count == n and check.call_count > c
        robot.protect("blocker", [x, -.14, .90], [.07, .07, .07], .001)
        assert not robot.preview_both(**request)["feasible"]
        assert not env.step_count
        robot.unprotect("blocker")
        n = best.call_count
        assert robot.move_both(**request).reached
        assert best.call_count > n and env.step_count > 0
        n = best.call_count
        robot.preview_both(**request)
        assert best.call_count > n
