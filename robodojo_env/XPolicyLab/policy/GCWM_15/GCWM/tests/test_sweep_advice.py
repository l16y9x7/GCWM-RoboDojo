"""Width estimates for a hand-authored pickup never authorize or block a move."""

from copy import deepcopy
import json

import numpy as np
import pytest

from GCWM.arms import ArmToolkit
from GCWM.grasp_search import sweep_warning
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.openai_runtime import _tool_result_text

from .test_grasp_search import _template
from .test_strategy_memory import _activate
from .test_transport_preview import station  # noqa: F401


def _proposal(robot, arm):
    memory = _activate(robot)
    robot._lite_mode = memory.lite_mode = True
    profile = _template(robot, arm, circular=True)
    request = deepcopy(profile)
    request.pop("profile")
    request.update(held_span_mm=24, retreat=None, next_approach=None)
    request["carry"] = request["carry"][:1]
    pre, goal = (s[arm] for s in request["approach"])
    pre.update(gripper=robot.OPEN, entry_gap_mm=30)
    x, y, z = goal["xyz"]
    goal.update(xyz=[x, y, z + .018], path="line",
                grasp=dict(contacts=[[x + d, y, z + .016] for d in (-.012, .012)],
                           width_mm=24, error_mm=1))
    return profile, request


@pytest.mark.parametrize("arm", ["left", "right"])
def test_lite_sweep_warning_preserves_feasibility_and_reaches_filtered_output(station, arm, tmp_path):
    robot, host, env = station
    profile, request = _proposal(robot, arm)
    before = deepcopy((profile, request, host._scene))
    check = robot.preview_transport(**request)
    assert check["feasible"] and check["predicted_reached"] and "sweep_warning" not in check, check
    robot.preview_grasps(**profile)
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    tools._globals["request"] = request
    cell = "for _ in range(3):\n    q=robo.preview_transport(**request)\n    print(q['feasible'])"
    reply = json.loads(_tool_result_text(tools.execute_tool("python", dict(code=cell))))
    result = deepcopy(tools._globals["q"])
    warning = result.pop("sweep_warning")
    assert warning["declared_mm"] == 24 and warning["entry_gap_mm"] == 30
    assert warning["swept_mm"] == 38.73 and warning["short_by_mm"] == 8.73
    assert result == check
    updates = reply["scene_memory"]["updates"]
    assert [u["sweep_warning"] for u in updates if "sweep_warning" in u] == [warning]
    assert (profile, request, host._scene) == before and env.step_count == 0
    assert robot.move_both(**request["approach"][0]).reached


@pytest.mark.parametrize("change", ["wide", "replaced", "standard", "different_plane", "no_contact"])
def test_lite_sweep_advice_skips_unrelated_sections(station, change):
    robot, _, env = station
    profile, request = _proposal(robot, "right")
    robot.preview_grasps(**profile)
    pre, goal = (s["right"] for s in request["approach"])
    if change == "wide":
        goal["grasp"]["width_mm"] = 40
        pre["entry_gap_mm"] = 45
    elif change == "replaced":
        robot.unprotect("part")
        robot.protect("part", profile["profile"]["center_xyz"], [.04, .04, .06], .001)
    elif change == "standard":
        robot._lite_mode = robot._ledger.memory.lite_mode = False
    elif change == "different_plane":
        pre["roll"] = goal["roll"] = 90
    elif change == "no_contact":
        request["approach"][-1].pop("contact")
    assert "sweep_warning" not in robot.preview_transport(**request)
    assert env.step_count == 0


@pytest.mark.parametrize("angles", [(0, 0, 0), (33, -24, 15), (90, -6, 0)])
def test_sweep_advice_uses_new_chord_in_local_frame(station, angles):
    robot, _, _ = station
    _, request = _proposal(robot, "right")
    basis = kin.orientation(*angles)
    tcp = np.array([.184, -.085, .817])
    pre, entry = (s["right"] for s in request["approach"])
    for pose in (pre, entry):
        pose.update(zip(("pitch", "yaw", "roll"), angles))
    pre["xyz"] = tcp - basis[:, 0] * .07
    entry["xyz"] = tcp
    entry["grasp"]["contacts"] = [tcp + basis @ [.002, y, 0.] for y in (-.012, .012)]
    request["approach"] = robot._parse_route(request["approach"])[0]
    request["object_name"] = request.pop("name")
    assert sweep_warning(request, (basis, 20, None))["swept_mm"] == 38.73
    assert sweep_warning(request, (basis, None, 42))["swept_mm"] == 42
