"""A proposed transfer must survive the complete two-hand public preflight."""
from copy import deepcopy

import numpy as np
import pytest

from GCWM.prompt import _signatures
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from GCWM.transport_solver import GUIDE

from .test_relay_preview import direct
from .test_transport_preview import station  # noqa: F401


def long_part(robot, side="right"):
    # A long uniform rail with independently observed opposing faces on both ends.
    plan = direct(robot, side)
    del plan["next_approach"]
    s = 1 if side == "right" else -1
    def marks(x):
        return [[s*x, -.19 + delta, .795] for delta in (-.020, .020)]
    pose = plan["approach"][-1][side]
    pose.update(roll=0, grasp=dict(contacts=marks(.21), width_mm=40, error_mm=1))
    # Source centre at +.05, TCP +.21. Destination centre at -.05, TCP +.11.
    plan["carry"][-1][side]["xyz"] = [.11*s, -.19, .90]
    lower = deepcopy(plan["carry"][0])
    lower[side]["xyz"] = [.11*s, -.19, .795]
    lower["contact"]["start"] = .75
    plan["carry"].append(lower)
    plan["retreat"] = [dict(deepcopy(plan["carry"][-2]),
                            contact=dict(arm=side, obstacle="part", body="gripper", start=0.))]
    return plan, dict(contacts=marks(-.11), error_mm=1.)


@pytest.mark.parametrize("side", ["right", "left"])
def test_solve_transport_compares_same_object_endpoint(station, side):
    robot, host, env = station
    plan, zone = long_part(robot, side)
    saved = deepcopy((plan, zone, host._scene))
    result = robot.solve_transport(**plan, receiver_grasp_zone=zone)
    assert result["modes"] == GUIDE
    assert result["options"]["transfer"]["feasible"], result["options"]
    assert result["options"]["stage"]["feasible"], result["options"]
    assert result["recommended"] == min(result["plans"], key=lambda k: result["options"][k]["paired_targets"])
    assert result["next_move"] == plan["approach"][0]
    assert not result["grasp_verified"] and not result["support_verified"]
    assert not env.step_count and saved == (plan, zone, host._scene)
    robot._ledger.set_context(cell=3)
    for mode, route in result["plans"].items():
        again = robot.preview_transport(**route)
        assert again["feasible"] and again["predicted_reached"]
        if mode != "direct":
            assert again["receiver_transport_checked"]
        assert again["paired_targets"] == result["options"][mode]["paired_targets"]
        assert np.linalg.norm(np.subtract(result["goal_center_xyz"], again["predicted_box"]["center"])) < .01
    assert not env.step_count


def test_solver_never_invents_second_grasp_or_changes_fixed_prompt(station):
    robot, _, env = station
    plan, _ = long_part(robot)
    result = robot.solve_transport(**plan, allow_stage=False)
    assert result["options"]["transfer"]["feasible"] is None
    assert "second grasp site" in result["options"]["transfer"]["reason"]
    assert not result["options"]["stage"]["checked"]
    assert not env.step_count
    for compact in (True, False):
        assert "solve_transport" not in _signatures(RobodojoOfficialColourRobot, "robo", compact=compact,
                                                    include_on_demand=True)
    with pytest.raises(ValueError, match="full direct plan"):
        robot.solve_transport(**dict(plan, retreat=None))
def test_receiver_zone_uses_measured_width_and_both_ends_of_horizontal_strip():
    from GCWM.transport_solver import _sites

    axis = [[-.10, 0., .8], [.10, 0., .8]]
    section = dict(axis=axis, error_mm=1, width_mm=12)
    sites = _sites(section, {"contacts": [[-.09, -.006, .8], [-.09, .006, .8]]})
    assert len(sites) == 3
    assert .08 < sites[0]["contacts"][0][0] < .10
    assert all(np.linalg.norm(np.subtract(*s["contacts"])) == pytest.approx(.012) for s in sites)
    with pytest.raises(ValueError, match="horizontal"):
        _sites(dict(section, axis=[axis[0], [.10, 0., .81]]), None)
    with pytest.raises(ValueError, match="distinguishable"):
        _sites(dict(contacts=[axis[0], axis[0]], error_mm=1), None)
    strip = dict(sites[1], surface_mm={"along": [100., 0., 0.], "height": 20.})
    assert _sites(None, strip)[0]["contacts"][0][0] < .1
    strip["surface_mm"]["along"] = [5., 0., 0.]
    assert _sites(None, strip) == []


def test_solver_rejects_partial_and_misplaced_predictions_without_authorizing_entry(station, monkeypatch):
    robot, _, env = station
    plan, zone = long_part(robot)
    robot._ledger.set_context(cell=2)
    search = robot._ledger.preview_search
    original = list(robot._preapproaches)

    def incomplete(**kwargs):
        robot._preapproaches.append(("temporary", {}))
        if not kwargs.get("next_approach"):
            return dict(feasible=False, failed_stage="carry", reason="unreachable")
        return dict(feasible=True, predicted_reached=True, paired_targets=1,
                    stages=[dict(stage="retreat")], predicted_box=dict(center=[0., 0., 0.]),
                    receiver_transport_checked=kwargs["next_approach"]["mode"] == "stage")

    monkeypatch.setattr(robot, "preview_transport", incomplete)
    result = robot.solve_transport(**plan, receiver_grasp_zone=zone)
    assert not result["plans"] and result["recommended"] is None and not result["next_move"]
    assert result["options"]["transfer"]["exchange_geometry_passed"]
    assert not result["options"]["transfer"]["feasible"]
    assert result["options"]["stage"]["last_failure"] == "placement"
    assert robot._preapproaches == original and not search.explicit_grasp_search
    search.checked = search.MAX_CANDIDATES
    empty = robot.solve_transport(**plan, receiver_grasp_zone=zone)
    assert empty["budget_limited"] and all(not v["checked"] for v in empty["options"].values())
    assert not env.step_count and not search.stopped


def test_solver_summary_reaches_lite_on_unprinted_call_and_expires(station, tmp_path):
    from GCWM.arms import ArmToolkit

    robot, _, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    cells = ArmToolkit(robot, workspace=tmp_path, images="none", feedback="pure")
    plan, _ = long_part(robot)
    reply = cells.execute_tool("python", {"code": f"r=robo.solve_transport(**{plan!r},allow_stage=False)"})
    assert "exception" not in reply.result, reply.result
    output = reply.result["transport_comparison"]
    assert output["modes"] == GUIDE and output["recommended"] == "direct"
    assert output["options"]["transfer"]["feasible"] is None
    assert "plans" not in output and "handoff_hint" not in reply.result
    assert not env.step_count
    assert "transport_comparison" not in cells.execute_tool("python", {"code": "print(1)"}).result
