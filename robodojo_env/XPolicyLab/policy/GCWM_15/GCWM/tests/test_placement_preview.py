"""End-pose feedback must never grant movement, turn an estimate into evidence or mask a failure."""
from copy import deepcopy

import numpy as np
import pytest

from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.lite_prompt import MOTION, ROLE, SKILLS

from . import test_transport_preview as fixtures
from .test_delivery_lookahead import _setup

station = fixtures.station


def _unreachable(robot, arm="left"):
    plan = _setup(robot, arm)
    # Independent obstacle in the pregrasp path. The open fingers can clear the part.
    robot.protect("stand", plan["approach"][0][arm]["xyz"], [.12, .08, .04])
    for step in plan["carry"][1:] + plan["retreat"]:
        step[arm]["xyz"][1] = .22
    return plan


@pytest.mark.parametrize("arm", ["left", "right"])
def test_endpoints_survive_early_collision_and_filtered_output(station, tmp_path, arm):
    bot, host, env = station
    host.state.on_delivery([dict(step=0, images={"cam_head": None})])()
    plan = _unreachable(bot, arm)
    cells = ArmToolkit(bot, workspace=tmp_path / "work", images="on-demand", feedback="pure")
    program = f'p=robo.preview_transport(**{plan!r})\nprint(p["failed_stage"])'
    first = cells.execute_tool("python", {"code": program}).result
    assert "approach" in first["stdout"], first
    forecast, = first["goal_preview"]
    assert {"place", "via", "exit"} == set(forecast["point_ik_miss"])
    assert forecast["arm"] == arm
    assert forecast["planned_center_m"] == pytest.approx(plan["carry"][-1][arm]["xyz"])
    assert "goal_" in " ".join(first.get("images", []))
    second = cells.execute_tool("python", {"code": program}).result
    assert "goal_" not in " ".join(second.get("images", []))
    assert not env.step_count


def test_phase_checks_are_optional_and_do_not_change_verdict(station):
    robot, _, env = station
    plan = _unreachable(robot)
    snapshot = deepcopy(plan)
    first = robot.preview_transport(**plan, overlay=False)
    second = robot.preview_transport(**plan)
    assert first.pop("goal_preview")["point_ik_miss"]
    assert first == second
    assert first["failed_stage"] == "approach" and not first["feasible"]
    assert not robot._take_show_requests() and plan == snapshot and not env.step_count


def test_no_placement_prediction_for_lift_or_exchange(station):
    robot, _, env = station
    plan = _unreachable(robot)
    plan["retreat"] = None
    plan["carry"] = plan["carry"][:1]
    assert "goal_preview" not in robot.preview_transport(**plan, overlay=True)
    assert not robot._take_show_requests() and not env.step_count


def test_repeated_failed_preview_keeps_clue_until_a_complete_route_passes(station):
    robot, _, env = station
    good = _setup(robot)
    bad = deepcopy(good)
    bad["carry"][-1]["right"]["xyz"][1] = .25
    first = robot.preview_transport(**bad, overlay=False)
    assert "place" in first["goal_preview"]["point_ik_miss"]
    assert "goal_preview" not in robot.preview_transport(**bad)
    search = robot._ledger.preview_search
    assert search.goal_previews["part", "right"] == first["goal_preview"]
    assert robot.preview_transport(**good)["feasible"]
    assert not search.goal_previews and not env.step_count


@pytest.mark.parametrize("reference", ["stand", "O2"])
def test_destination_update_moves_intent_without_moving_source(station, reference):
    robot, _, env = station
    plan = _setup(robot)
    stand = [.4, -.16, .80]
    robot.protect("stand", stand, [.04, .04, .05])
    robot.preview_transport(**plan)  # consume any one-time handoff hint
    baseline = robot.preview_transport(**plan)
    note = robot.preview_transport(**plan, relative_to=reference)
    assert note.pop("goal_preview")["relative_to"] == "stand"
    assert note == baseline and note["feasible"]
    goal = np.asarray(plan["carry"][-1]["right"]["xyz"])
    delta = np.array([.015, .016, .002])
    robot.protect("stand", list(stand+delta), [.04, .04, .05])
    fact = robot._ledger.memory._facts["placement/O1"]
    assert fact["status"] == "planned"
    assert fact["target_center_m"] == pytest.approx(goal + delta)
    assert robot.scene()["obstacles"]["part"]["center"] != fact["target_center_m"]
    assert not robot._take_show_requests() and not env.step_count


def test_rotated_eccentric_grip_changes_the_object_center(station):
    robot, _, env = station
    plan = _setup(robot)
    grip = np.asarray(plan["approach"][-1]["right"]["xyz"])
    robot.protect("part", list(grip+[.01, 0, 0]), [.05, .04, .04], margin=.002, yaw_deg=25)
    end = plan["carry"][-1]["right"]
    end["yaw"] = 90
    note = robot.preview_transport(**plan, overlay=True)["goal_preview"]
    turn = kin.orientation(90, 90, 0) @ kin.orientation(90, 0, 0).T
    assert note["planned_center_m"] == pytest.approx(end["xyz"] + turn @ [.01, 0, 0])
    assert not env.step_count


def test_prediction_unavailable_keeps_original_diagnostics(station, monkeypatch):
    robot, _, env = station
    plan = _unreachable(robot)
    def unavailable(*args, **kwargs):
        raise RuntimeError("no delivered frame")
    monkeypatch.setattr(robot, "image", unavailable)
    result = robot.preview_transport(**plan, overlay=True, relative_to="not registered")
    assert result["failed_stage"] == "approach" and not result["feasible"]
    assert result["goal_preview"]["overlay"] == "unavailable"
    assert "place" in result["goal_preview"]["point_ik_miss"]
    assert "placement/O1" not in robot._ledger.memory._facts
    assert not robot._take_show_requests() and not env.step_count


def test_lite_guidance_tracks_the_interaction_and_the_load():
    assert "working tip or held feature AND its target" in ROLE
    assert "load-bearing edge" in SKILLS and "Check the object follows" in SKILLS
    assert "final pose relative to its destination" in MOTION
    assert "destination moves or the grip changes" in MOTION
