"""Automatic offers use the same motion preview as the actor. No action or authorization."""

from copy import deepcopy
import json

import pytest

from GCWM import grasp_evidence
from GCWM.arms import ArmToolkit
from GCWM.openai_runtime import _tool_result_text

from .test_strategy_memory import _activate
from .test_transport_preview import _sized_pick, station  # noqa: F401


def _cell(station, tmp_path, monkeypatch, arm="right"):
    robot, host, env = station
    mem = _activate(robot)
    robot._lite_mode = mem.lite_mode = True
    request = _sized_pick(robot, arm)
    for segment in request["approach"] + request["carry"] + request["retreat"]:
        segment[arm]["roll"] = 0
    request["approach"][0][arm]["gap_mm"] = 36
    profile = dict(center_xyz=request["approach"][1][arm]["xyz"], size_mm=[60, 40], error_mm=1)
    monkeypatch.setattr(grasp_evidence, "observed_section", lambda *a: (profile, {"section": "rectangle"}))
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    tools._globals["request"] = request
    return tools, request


CALL = "initial=robo.preview_transport(**request)"


@pytest.mark.parametrize("arm", ["left", "right"])
def test_lite_offers_scoped_replayable_grasps_without_authorizing_motion(
        station, tmp_path, monkeypatch, arm):
    robot, host, env = station
    tools, request = _cell(station, tmp_path, monkeypatch, arm)
    before = deepcopy((request, host._scene, env.grip))
    feedback = json.loads(_tool_result_text(tools.execute_tool("python", dict(code=CALL))))
    initial = tools._globals["initial"]
    assert initial["feasible"] and not initial["grasp_verified"] and initial["grasp_warnings"][arm]
    offer = feedback["grasp_candidates"]
    rows = offer["through_simulated_close"]
    assert offer["geometry_only"] and offer["arm"] == arm
    assert 1 <= len(rows) <= 2 and rows[0]["transport_feasible"]
    assert rows[0]["scope"] == "full" and rows[0]["release_checked"] and rows[0]["retreat_checked"]
    assert len(robot._preapproaches) == 1  # Only the actor's own feasible route.
    assert env.step_count == 0 and (request, host._scene, env.grip) == before
    snapshot = robot.memory("part")
    assert "grasp_candidates" not in robot.memory("part", snapshot_id=snapshot["snapshot_id"])
    assert "grasp_candidates" not in robot.memory("stand")
    snapshot["grasp_candidates"][0]["approach"].clear()
    repeat = tools.execute_tool("python", dict(code=CALL))
    assert "grasp_candidates" not in repeat.result
    reply = tools.execute_tool("python", dict(code=offer["reuse"] + "\nrobo.preview_transport(**p)['feasible']"))
    assert reply.result["value"] == "True"
    assert robot._preapproaches and env.step_count == 0


@pytest.mark.parametrize("change", ["move", "guard", "goal"])
def test_lite_grasp_candidates_expire_with_original_context(station, tmp_path, monkeypatch, change):
    robot, _, _ = station
    tools, _ = _cell(station, tmp_path, monkeypatch)
    assert "grasp_candidates" in tools.execute_tool("python", dict(code=CALL)).result
    if change == "move":
        robot.wait(1)
    elif change == "guard":
        robot.protect("stand", [-.24, .16, .8], [.02] * 3)
    else:
        robot._ledger.memory.sync_plan(dict(next_id=2, milestones=[
            dict(id=2, status="active", target="lift", refs=["part"])]))
    assert "grasp_candidates" not in robot.memory("part")


@pytest.mark.parametrize("skip", ["no_match", "resolved", "exception", "no_budget", "standard"])
def test_no_auto_search_on_unsupported_or_resolved_cells(station, tmp_path, monkeypatch, skip):
    robot, _, env = station
    tools, _ = _cell(station, tmp_path, monkeypatch)
    code = CALL
    if skip == "no_match":
        monkeypatch.setattr(grasp_evidence, "observed_section", lambda *a: None)
    elif skip == "resolved":
        code += "\nrequest['approach'][0]['right']['gap_mm']=54\n" + CALL
    elif skip == "exception":
        code += "\nraise ValueError('stop')"
    elif skip == "no_budget":
        from GCWM.preview_search import PreviewSearch
        monkeypatch.setattr(PreviewSearch, "MAX_CANDIDATES", 1)
    else:
        robot._lite_mode = robot._ledger.memory.lite_mode = False
    reply = tools.execute_tool("python", dict(code=code))
    assert "grasp_candidates" not in reply.result and "grasp_candidates" not in robot.memory("part")
    assert ("exception" in reply.result) == (skip == "exception")
    assert "preview_search" not in reply.result and env.step_count == 0
    assert bool(tools._globals["initial"]["feasible"]) == (skip != "standard")


def test_partial_offer_keeps_blocked_carry_and_original_contact(station, tmp_path, monkeypatch):
    robot, _, env = station
    tools, _ = _cell(station, tmp_path, monkeypatch)
    robot.protect("stand", [.23, -.14, .740], [.12, .12, .06])
    reply = tools.execute_tool("python", dict(code=CALL))
    offer = reply.result["grasp_candidates"]
    for row, plan in zip(offer["through_simulated_close"], robot.memory("part")["grasp_candidates"], strict=True):
        assert not row["transport_feasible"] and row["blocked"]["stage"] == "carry"
        assert plan["carry"][0]["contact"]["obstacle"] == "table"
        assert not robot.preview_transport(**plan)["feasible"]
    assert env.step_count == 0 and not robot._preapproaches


def test_failed_automatic_fit_only_retried_when_input_changes(station, tmp_path, monkeypatch):
    tools, request = _cell(station, tmp_path, monkeypatch)
    fits = []
    monkeypatch.setattr(grasp_evidence, "observed_section", lambda *a: fits.append(1))
    for _ in range(2):
        assert "grasp_candidates" not in tools.execute_tool("python", dict(code=CALL)).result
    assert len(fits) == 1
    request["approach"][0]["right"]["gap_mm"] = 35
    tools.execute_tool("python", dict(code=CALL))
    assert len(fits) == 2


def test_automatic_staging_offer_does_not_claim_release(station, tmp_path, monkeypatch):
    tools, request = _cell(station, tmp_path, monkeypatch)
    request.update(carry=request["carry"][:2], retreat=None, next_approach=None)
    result = tools.execute_tool("python", dict(code=CALL)).result
    offer = result["grasp_candidates"]["through_simulated_close"][0]
    assert offer["transport_feasible"] and offer["scope"] == "through_carry"
    assert not offer["release_checked"] and not offer["retreat_checked"]
