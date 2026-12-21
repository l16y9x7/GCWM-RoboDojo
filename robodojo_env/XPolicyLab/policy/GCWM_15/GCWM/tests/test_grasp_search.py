"""Compare proposed sections against the real transport and live entry interfaces."""

from copy import deepcopy

import numpy as np
import pytest

from GCWM.grasp_search import _plans
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.preview_search import PreviewSearch

from .test_strategy_memory import _activate
from .test_transport_preview import _sized_pick
from .test_transport_preview import _plan, station  # noqa: F401


def _template(robot, arm="right", *, circular=False):
    args = _plan(robot, arm)
    args.pop("gap_mm")
    for step in args["approach"] + args["carry"] + args["retreat"]:
        step[arm]["roll"] = 0
    center = args["approach"][-1][arm]["xyz"]
    shape = dict(radius_mm=20) if circular else dict(size_mm=[60, 40])
    args.update(profile=dict(center_xyz=center, error_mm=1, **shape))
    return args


@pytest.mark.parametrize("arm", ["left", "right"])
def test_grasp_search_replays_full_chain_with_original_box_and_real_entry(station, arm):
    robot, host, env = station
    plan = _template(robot, arm)
    before = deepcopy((plan, host._scene, env.grip))
    result = robot.preview_grasps(**plan)
    assert result["geometry_only"] and not result["grasp_verified"]
    assert 1 <= len(result["candidates"]) <= 3 and result["checked"] <= 8
    assert "blockers" not in result
    assert (plan, host._scene, env.grip) == before and env.step_count == 0
    for candidate in result["candidates"]:
        assert candidate["held_span_mm"] == 40
        pre, goal = candidate["approach"]
        assert pre[arm]["entry_gap_mm"] >= 42 and goal[arm]["grasp"]["width_mm"] == 40
        assert candidate["next_approach"] == plan["next_approach"]
        check = robot.preview_transport(**candidate)
        assert check["feasible"] and check["predicted_reached"]
        assert check["predicted_box"]["size"] == pytest.approx([.04, .04, .06], abs=.0004)
    assert env.step_count == 0
    first = result["candidates"][0]
    assert robot.move_both(**first["approach"][0]).reached


@pytest.mark.parametrize("angles", [(0, 0, 0), (35, 47, 29), (90, -15, 12)])
def test_circle_sweep_covers_whole_entry_in_the_local_wrist_frame(station, angles):
    robot, _, env = station
    args = _template(robot, circular=True)
    center = np.asarray(args["profile"]["center_xyz"])
    rot = kin.orientation(*angles)
    for step in args["approach"]:
        step["right"].update(zip(("pitch", "yaw", "roll"), angles))
    args["approach"][0]["right"]["xyz"] = center - rot[:, 0] * .1
    plans = list(_plans(robot, **args))
    assert len(plans) > 2
    assert any(p["approach"][-1]["right"]["grasp"]["width_mm"] < 40 for p in plans)
    for plan in plans:
        pre, goal = [s["right"] for s in plan["approach"]]
        tcp = (goal["xyz"] - center) @ rot * 1000
        tip = tcp[0] + 1000 * (kin.TIP_OFFSET - kin.TCP_OFFSET)
        span = 2 * np.sqrt(400 - min(tip, 0)**2)
        assert goal["grasp"]["width_mm"] == pytest.approx(span)
        assert pre["entry_gap_mm"] >= span + 2 - 1e-8
        assert plan["held_span_mm"] <= span + 1e-8
        for mark in goal["grasp"]["contacts"]:
            assert np.linalg.norm(mark - center) == pytest.approx(.02)
        carry = plan["carry"][0]["right"]
        moved = np.asarray(carry["xyz"]) - args["carry"][0]["right"]["xyz"]
        assert moved == pytest.approx(kin.orientation(90, 0, 0) @ (tcp / 1000))
    assert env.step_count == 0


def test_grasp_search_respects_obstacles_and_search_budget(station):
    robot, _, env = station
    args = _template(robot)
    robot.protect("wall", [.23, -.14, .89], [.14, .14, .05])
    result = robot.preview_grasps(**args)
    assert not result["candidates"] and result["blockers"][0]["failed_stage"] == "approach"
    search = robot._ledger.preview_search = PreviewSearch()
    search.checked = search.MAX_CANDIDATES - 1
    result = robot.preview_grasps(**args)
    assert result["budget_limited"] and result["checked"] == 1 and result["untested"]
    assert not search.stopped and env.step_count == 0


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("stage", ["carry", "release", "retreat", "next_approach"])
def test_grasp_summary_keeps_late_progress_and_its_own_pickup(station, monkeypatch, arm, stage):
    robot, _, env = station
    args = _template(robot, arm, circular=True)
    stages = ["approach", "close", "carry", "release", "retreat", "next_approach"]
    attempts = []

    def fail(**plan):
        n = len(attempts)
        attempts.append(plan)
        failed = stage if n == 5 else "approach"
        return dict(feasible=False, failed_stage=failed, failed_segment=0,
                    reason=f"obstruction {n}", stages=[{"stage": k} for k in stages[:stages.index(failed)]])

    monkeypatch.setattr(robot, "preview_transport", fail)
    report = robot.preview_grasps(**args)
    assert not report["candidates"] and not report["grasp_verified"] and env.step_count == 0
    assert report["checked"] == len(attempts) > 5 and not report["untested"]
    best, second, third = report["blockers"]
    assert best["failed_stage"] == stage and best["reason"] == "obstruction 5"
    assert [second["reason"], third["reason"]] == ["obstruction 0", "obstruction 1"]
    assert "simulated_close" not in second and "simulated_close" not in third
    pre, entry = attempts[5]["approach"]
    assert best["simulated_close"] == dict(
        tcp_xyz=entry[arm]["xyz"], entry_gap_mm=pre[arm]["entry_gap_mm"],
        held_span_mm=round(attempts[5]["held_span_mm"], 3))


def test_grasp_summary_prefers_later_segments_and_keeps_distinct_stages():
    from GCWM.grasp_search import _blocker_summary

    failures = [({}, dict(failed_stage=s, failed_segment=n, reason=why)) for s, n, why in [
        ("approach", 1, "a"), ("approach", 1, "a"), ("carry", 0, "b"),
        ("carry", 2, "c"), ("close", 0, "d"), ("approach", 0, "e")]]
    before = deepcopy(failures)
    summary = _blocker_summary(failures)
    assert [(row["reason"], row["failed_segment"]) for row in summary] == [("c", 2), ("d", 0), ("a", 1)]
    assert failures == before and "simulated_close" not in summary[0]
    assert len(_blocker_summary(failures[:2])) == 1
    assert not _blocker_summary([])


def test_grasp_search_never_invents_a_profile_or_shrinks_a_flat_face(station):
    robot, _, env = station
    args = _template(robot)
    args["profile"]["size_mm"] = [50, 87]
    result = robot.preview_grasps(**args)
    assert result["checked"] == 0 and not result["candidates"]
    del args["profile"]["size_mm"]
    with pytest.raises(ValueError, match="measured"):
        robot.preview_grasps(**args)
    assert env.step_count == 0


@pytest.mark.parametrize("reset", ["motion", "guard", "success", "next_cell"])
def test_repeated_stalled_entry_offers_one_optional_search_hint(station, reset):
    robot, _, env = station
    mem = _activate(robot)
    robot._lite_mode = mem.lite_mode = True
    plan = _sized_pick(robot)
    mark = plan["approach"][-1]["right"]["grasp"]
    mark["width_mm"] = 59

    def has_hint():
        return "preview_grasps" in str(mem.notice())

    # A poor fit alone is advisory. A blocked approach still merits alternatives.
    preview = robot.preview_transport(**plan)
    assert preview["feasible"] and preview["grasp_warnings"]["right"]
    robot.protect("stand", [.26, -.14, .81], [.012, .025, .045])
    assert not robot.preview_transport(**plan)["feasible"]
    assert not has_hint()
    robot.preview_transport(**plan)
    assert has_hint() and not env.step_count
    if reset == "motion":
        robot.wait(1)
    elif reset == "guard":
        robot.protect("stand", [-.24, .16, .8], [.02] * 3)
    elif reset == "success":
        mark["width_mm"] = 40
        robot.unprotect("stand")
        assert robot.preview_transport(**plan)["feasible"]
    else:
        mem.begin_cell()
        robot.preview_transport(**plan)
    assert not has_hint()
