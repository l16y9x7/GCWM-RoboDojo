"""Conditional terminal search never changes a submitted task, box, or contact."""

from copy import deepcopy

import numpy as np
import pytest

from GCWM import transport_search as solver
from GCWM.preview_search import PreviewSearch
from .test_automatic_grasps import CALL, _cell
from .test_transport_preview import station  # noqa: F401


def _vertical(station, tmp_path, monkeypatch, arm="right"):
    tools, q = _cell(station, tmp_path, monkeypatch, arm)
    q["approach"][0][arm]["gap_mm"] = 54
    q["next_approach"] = None
    q["carry"][0].pop("contact")
    q["carry"][0][arm]["path"] = "line"
    q["carry"][-1].pop("contact")
    q["carry"][-1][arm]["xyz"][2] += .012
    q["retreat"] = [q["retreat"][0]]
    q["retreat"][0].pop("contact")
    return tools, q


@pytest.mark.parametrize("arm", ["right", "left"])
@pytest.mark.parametrize("earlier", [False, True])
def test_full_transport_suggestion_is_conditional_and_replayable(
        station, tmp_path, monkeypatch, arm, earlier):
    robot, host, env = station
    tools, q = _vertical(station, tmp_path, monkeypatch, arm)
    target = q["carry"][-1][arm]["xyz"].copy()
    if earlier:
        assert not robot.preview_transport(**q)["feasible"]
        q.update(retreat=None, carry=q["carry"][:1])
        q["approach"][0][arm]["gap_mm"] = 36
    before = deepcopy((q, host._scene, env.grip))
    result = tools.execute_tool("python", dict(code=CALL)).result
    assert not tools._globals["initial"]["feasible"]
    assert not robot._preapproaches and not robot._loaded_arms()
    assert (q, host._scene, env.grip) == before
    offer = result["grasp_candidates"]
    conditions = offer["conditional_route"]["requires"]
    assert conditions["first_lift_contact"]["obstacle"] == "table"
    assert conditions["target_source"] == ("earlier_preflight" if earlier else "submitted")
    assert conditions["proposed_center_m"] == pytest.approx(target)
    assert conditions["yaw_change_deg"] == 0
    assert not offer["conditional_route"]["support_verified"]
    assert "contact" not in robot.memory("part")["grasp_candidates"][0]["carry"][0]
    record = robot.memory("part")["transport_options"][0]
    assert record["plan"]["carry"][0]["contact"]["body"] == "payload"
    assert all("contact" not in s for s in record["plan"]["carry"][1:] + record["plan"]["retreat"])
    record["plan"]["carry"].clear()
    reply = tools.execute_tool("python", dict(code=offer["reuse"] + "\nu=robo.preview_transport(**p)"))
    assert "exception" not in reply.result
    check = tools._globals["u"]
    assert check["feasible"] and check["predicted_reached"]
    assert [v["stage"] for v in check["stages"]] == ["approach", "close", "carry", "release", "retreat"]
    assert env.step_count == 0
    robot.wait(1)
    assert "transport_options" not in robot.memory("part")


@pytest.mark.parametrize("change", ["side", "deep", "other_arm", "pad", "different_height",
                                    "contact", "not_line", "not_vertical", "tilt"])
def test_no_contact_suggestion_for_unrelated_or_nonseparating_hits(change):
    pose = dict(xyz=[.12,-.2,.85], pitch=0, yaw=60, roll=0)
    top = dict(xyz=[.12,-.2,.87], path="line")
    plan = dict(name="movable", arm="left", approach=[dict(left=pose)], carry=[dict(left=top)])
    boxes = dict(movable=dict(center=[.12,-.2,.85],size=[.04,.05,.08]),
                 base=dict(center=[.12,-.2,.8],size=[.15,.1,.02]))
    hit = dict(arm="left", body="payload", obstacle="base", path_progress=0.)
    assert solver._support(plan, hit, boxes, 1)
    if change == "side":
        boxes["base"]["center"][0] += .06
    elif change == "deep":
        boxes["base"]["center"][2] += .015
    elif change == "other_arm":
        hit["arm"] = "right"
    elif change == "pad":
        hit["body"] = "gripper"
    elif change == "different_height":
        hit["path_progress"] = .2
    elif change == "contact":
        plan["carry"][0]["contact"] = dict(obstacle="other")
    elif change == "not_line":
        top["path"] = "auto"
    elif change == "not_vertical":
        top["xyz"][1] += .01
    else:
        top["pitch"] = 12
    assert not solver._support(plan, hit, boxes, 1)


@pytest.mark.parametrize("skip", ["goal", "changed_goal", "object", "arm", "new_target"])
def test_placement_history_is_scoped_to_actor_goal_and_item(station, tmp_path, monkeypatch, skip):
    robot, _, _ = station
    _, q = _vertical(station, tmp_path, monkeypatch)
    m = robot._ledger.memory
    robot.preview_transport(**q)
    assert m.transport_target("part", "right")
    if skip in ("goal", "changed_goal"):
        mid = 2 if skip == "goal" else 1
        m.sync_plan(dict(next_id=mid, milestones=[dict(id=mid, status="active", target="other", refs=["part"])]))
    elif skip == "new_target":
        q["carry"][-1]["right"]["xyz"][0] += .04
        robot.preview_transport(**q)
    assert not m.transport_target("stand" if skip == "object" else "part", "left" if skip == "arm" else "right")


def test_transport_search_does_not_drop_paired_moves_or_overspend(station, tmp_path, monkeypatch):
    robot, _, env = station
    tools, q = _vertical(station, tmp_path, monkeypatch)
    paired = deepcopy(q)
    paired["retreat"][0]["left"] = dict(xyz=[-.2, -.14, .9])
    assert not solver.placement_target(paired, robot._ledger.memory.boxes["part"])
    paired = deepcopy(q)
    paired["next_approach"] = paired["retreat"]
    assert not solver.placement_target(paired, robot._ledger.memory.boxes["part"])
    monkeypatch.setattr(PreviewSearch, "MAX_CANDIDATES", 1)
    reply = tools.execute_tool("python", dict(code=CALL))
    assert "grasp_candidates" not in reply.result and "preview_search" not in reply.result
    assert env.step_count == 0


def test_offsets_require_opposing_guards_and_stay_inside():
    target = np.array([.22, .15, .822])
    half = np.array([.021, .026, .02])
    guards = {}
    for axis in (0, 1):
        for sign in (-1, 1):
            point = target.copy()
            point[axis] += sign * .094
            size = np.array([.20, .20, .05])
            size[axis] = .012
            guards[axis,sign] = dict(center=point, size=size, margin=.002)
    centers = list(solver._centers(target, half, guards))
    assert len(centers) > 1 and centers[0] is target
    for p in centers:
        assert p[2] == target[2] and (abs(p[:2]-target[:2])+half[:2] < .086).all()
    guards.pop((1,1))
    assert len(list(solver._centers(target, half, guards))) == 1


def test_explicit_search_separates_conditional_transport_from_unmodified_candidates(
        station, tmp_path, monkeypatch):
    robot, host, env = station
    _, q = _vertical(station, tmp_path, monkeypatch)
    q.pop("gap_mm")
    q["profile"] = dict(center_xyz=q["approach"][-1]["right"]["xyz"], size_mm=[60,40], error_mm=1)
    before = deepcopy((q, host._scene))
    result = robot.preview_grasps(**q)
    assert result["candidates"] == [] and result["blockers"]
    assert 1 <= result["transport_checked"] <= 3
    option, = result["transport_options"]
    assert option["requires"]["first_lift_contact"]["obstacle"] == "table"
    assert env.step_count == 0 and (q, host._scene) == before and not robot._preapproaches
    assert robot.preview_transport(**option["plan"])["feasible"]


@pytest.mark.parametrize("arm", ["left", "right"])
def test_terminal_yaw_recomputes_wrist_around_object_and_keeps_original_tolerances(
        station, tmp_path, monkeypatch, arm):
    robot, _, env = station
    _, plan = _vertical(station, tmp_path, monkeypatch, arm)
    plan["held_span_mm"] = plan.pop("gap_mm")
    for stage in ("approach", "carry", "retreat"):
        for s in plan[stage]:
            s[arm].update(pitch=0, yaw=23, roll=0, position_tol_mm=1.3)
    plan["approach"][1][arm]["xyz"][1] -= .014
    plan["carry"][0]["contact"] = dict(obstacle="table", arm=arm, body="payload", start=0.)
    before = deepcopy(plan)
    monkeypatch.setattr(solver, "_screen", lambda *args: True)
    report = dict(failed_stage="carry", failed_segment=2)
    box = robot._ledger.memory.boxes["part"]
    rows = list(solver.alternatives(robot, plan, report, dict(error_mm=1, radius_mm=20)))
    assert rows[0][1]["yaw_change_deg"] == 0
    assert {np.sign(v["yaw_change_deg"]) for _,v in rows} == {-1,0,1}
    for p, cond in rows:
        place = p["carry"][-1][arm]
        tcp = p["approach"][-1][arm]["xyz"]
        rel = solver.kin.orientation(0, place["yaw"], 0) @ solver.kin.orientation(0, 23, 0).T
        center = place["xyz"] + rel @ np.subtract(box["center"], tcp)
        assert center == pytest.approx(cond["proposed_center_m"])
        assert center[2] == pytest.approx(plan["carry"][-1][arm]["xyz"][2])
        assert p["carry"][0] == plan["carry"][0] and place["position_tol_mm"] == 1.3
    flat = list(solver.alternatives(robot, plan, report, dict(error_mm=1, size_mm=[40,40])))
    assert len(flat) == 1 and flat[0][1]["yaw_change_deg"] == 0
    assert plan == before and env.step_count == 0
