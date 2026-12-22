"""Carry advice stays speculative and preserves the actor's exact commands."""

from copy import deepcopy
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from GCWM import route_options as routes
from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_kinematics as kin

from . import test_transport_preview as fixtures
from .test_scene_memory import measure

station = fixtures.station


def _setup(rig, arm, *, measured=True, tall=False):
    robot, host, env = rig
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    x = 0.23 if arm == "right" else -0.23
    goal = np.eye(4)
    goal[:3, :3] = kin.orientation(85, 0, 0)
    goal[:3, 3] = [x, -0.23, 0.855]
    result = kin.best_solution(arm, goal, env.joints[arm])
    assert result.ok
    env.joints[arm] = list(result.q)
    env.grip[arm] = 0.45
    robot._ledger.memory.declare(["stand"])
    if measured:
        measure(robot._ledger, "stand", center_xyz=[x, -0.066, 0.8075], height_m=0.085, top_z=0.85)
    h = 0.085 if tall else 0.027
    robot.protect("O1", [x, -0.066, 0.765 + h / 2], [0.12, 0.08, h], margin=0.001)
    robot.payload(arm, [0.044, 0.06, 0.06], [0.03, 0.0, 0.0])
    pair = {a: dict(hold=True) for a in kin.ARMS}
    pair[arm] = dict(xyz=[x, 0.015, 0.914], pitch=75, yaw=0, roll=0)
    return pair


@pytest.mark.parametrize("arm", ["left", "right"])
def test_height_risk_and_checked_detour_keep_original_route(station, arm):
    bot, host, env = station
    pair = _setup(station, arm)
    original, scene = deepcopy(pair), deepcopy(host._scene)
    report = bot.preview_routes([[pair]])
    (row,) = report["routes"]
    assert row["feasible"] and row["predicted_reached"], row
    assert report["next_move"] == pair == original
    assert report["selected_index"] == 0
    assert row["height_check"]["observed_top_m"] == pytest.approx(0.85)
    assert row["height_check"]["obstacle"] == "O1"
    assert row["route_option"]["geometry_only"]
    alt = row["route_option"]["segments"]
    assert alt[-1] == pair
    assert alt[0][arm]["xyz"][2] > 0.855
    assert bot.preview_routes([alt])["selected_index"] == 0
    assert not env.step_count and host._scene == scene
    (frame,) = bot._take_show_requests()
    assert frame[0].startswith("clearance_")
    assert Image.open(BytesIO(frame[-1])).mode == "RGB"
    bot._ledger.set_context(cell=3)
    assert bot.preview_both(**pair)["height_check"]
    assert not bot._take_show_requests()


def test_collision_recommendation_does_not_execute_or_grant(station):
    bot, host, env = station
    pair = _setup(station, "right", measured=False, tall=True)
    report = bot.solve_moves([pair], execute=True)
    assert report["motion"] is None and report["selected_index"] is None
    assert report["failure"]["collision"]["obstacle"] == "O1"
    assert report["failure"]["route_option"]["kind"] == "lift_first"
    assert "height_check" not in report["failure"]
    assert not env.step_count and not bot._take_show_requests()


def test_filtered_print_retains_advice_and_profile(station, tmp_path):
    bot, host, env = station
    pair = _setup(station, "left")
    cells = ArmToolkit(bot, workspace=tmp_path / "check", images="on-demand", feedback="pure")
    reply = cells.execute_tool(
        "python", {"code": f"p=robo.preview_both(**{pair!r})\nprint(p['feasible'])"}
    ).result
    assert reply["stdout"].strip() == "True", reply
    assert reply["height_check"]["obstacle"] == "O1"
    assert "clearance_" in " ".join(reply["images"])
    assert reply["route_option"]["geometry_only"] and not env.step_count


@pytest.mark.parametrize("key", ["load_absent", "contact", "grasp", "open", "close", "hold_only"])
def test_never_reinterpret_non_transit_actions(key):
    cmd = dict(xyz=[0.2, 0.2, 0.9], gripper=0)
    leg = dict(left=cmd, right=dict(hold=True))
    loads = {"left": {}}
    if key == "contact":
        leg["contact"] = dict(arm="left", body="payload", obstacle="fixture")
    elif key == "grasp":
        cmd["grasp"] = {"width_mm": 10}
    elif key == "hold_only":
        leg["left"] = dict(hold=True)
    elif key == "load_absent":
        loads.clear()
    else:
        cmd["gripper"] = -1 if key == "open" else 1
    assert not routes._carry(leg, loads)


def test_full_pregrasp_check_reports_height_disagreement(station):
    from .test_delivery_lookahead import _setup as pickup

    bot, host, env = station
    plan = pickup(bot)
    measure(
        bot._ledger,
        "stand",
        center_xyz=[0.11, -0.18, 0.83],
        length_m=0.04,
        width_m=0.05,
        height_m=0.13,
        top_z=0.895,
    )
    bot.protect("stand", [0.11, -0.18, 0.79], [0.04, 0.05, 0.05], margin=0.001)
    scene = deepcopy(host._scene)
    out = bot.preview_transport(**plan)
    assert out["feasible"] and out["predicted_reached"], out
    assert out["height_check"]["stage"] == "carry", out
    assert out["height_check"]["obstacle"] == "stand"
    assert scene == host._scene and env.step_count == 0


@pytest.mark.parametrize("arm, x", [("right", 0.23), ("left", -0.23)])
def test_carry_can_go_around_a_tall_obstruction_when_lift_fails(station, arm, x):
    bot, host, env = station
    pair = _setup(station, arm, measured=False)
    bot.protect("O1", [x, -0.07, 0.8525], [0.028, 0.028, 0.175], margin=0.001)
    original = deepcopy(host._scene)
    report = bot.preview_both(**pair)
    assert not report["feasible"] and report["collision"]["body"] == "gripper"
    option = report["route_option"]
    assert option["kind"] == "around"
    assert option["segments"][-1] == pair
    checked = bot.preview_routes([option["segments"]])
    assert checked["selected_index"] == 0
    assert not bot._ledger.preview_search.route_advice
    assert host._scene == original and env.step_count == 0
