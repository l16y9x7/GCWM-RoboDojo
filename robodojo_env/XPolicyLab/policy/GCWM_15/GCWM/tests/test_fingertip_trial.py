"""Shallow entry is a hypothesis. Quality advice does not override collision safety."""

from copy import deepcopy

import numpy as np
import pytest

from GCWM._backend import ToolError
from GCWM.arms import ArmToolkit
from GCWM.grasp_geometry import assess_grasp, normalize_grasp
from GCWM.hosts import robodojo_tools as tools
from GCWM.preview_diagnosis import checked, summarize

from .test_transport_preview import _plan, station as _station

station = _station


def _entry(robot, arm, depth=.0075, *, opt_in=False):
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    leg = _plan(robot, arm)["approach"][-1]
    leg["contact"]["start"] = 0.
    pose = leg[arm]
    x, y, z = pose["xyz"]
    pose["grasp"] = dict(contacts=[[x + dx, y, z - depth] for dx in (-.02, .02)],
                         width_mm=40, error_mm=1)
    if opt_in:
        pose["grasp"]["fingertip"] = True
    return leg


@pytest.mark.parametrize("arm", ["right", "left"])
def test_previews_offer_only_a_checked_fingertip_trial(station, arm, tmp_path):
    robot, _, env = station
    leg = _entry(robot, arm)
    preview = robot.preview_both(**leg)
    info = preview["grasp_constraints"]
    assert preview["feasible"] and "depth" in preview["grasp_warnings"][arm]
    assert "closing sweep clear" in info["fingertip_trial"]
    assert info["tip_margin_mm"] == pytest.approx(2.5, abs=.5)
    check = checked("preview_both", preview)
    assert summarize([check])["fingertip_trial"]["arm"] == arm
    result = robot.solve_moves([leg, leg])
    assert result["checked"] == 1 and result["preview"]["grasp_warnings"][arm]
    stable = deepcopy(leg)
    for point in stable[arm]["grasp"]["contacts"]:
        point[2] += .0075
    result = robot.solve_moves([leg, stable])
    assert result["selected_index"] == 0
    result = robot.solve_moves([stable, leg])
    assert "fingertip_trial" not in (summarize([check, checked("move", result["preview"])]) or {})
    toolkit = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    code = f"print(robo.preview_both(**{leg})['feasible'])"
    feedback = toolkit.execute_tool("python", dict(code=code)).result
    assert feedback["preview_summary"]["fingertip_trial"]["arm"] == arm
    assert not robot._grasp_checks and env.step_count == 0


@pytest.mark.parametrize("arm", ["right", "left"])
def test_fingertip_trial_needs_current_pad_evidence(station, arm):
    robot, host, env = station
    leg = _entry(robot, arm, opt_in=True)
    preview = robot.preview_both(**leg)
    assert preview["predicted_reached"] and "test a short lift" in preview["grasp_warnings"][arm]
    assert getattr(robot.move_both(**leg), arm).reached
    step = env.step_count
    assert step and not robot.grasp_check(arm)["ready"]
    with pytest.raises(ToolError, match="intersect"):
        robot.set_gripper(arm, robot.CLOSE)
    assert env.step_count == step
    robot._ledger.set_context(cell=3)
    step = robot.state().step
    host.state.on_delivery([dict(step=step, images={"cam_head": None})])()
    result = robot.grasp_check(arm, step=step, camera="cam_head", aligned=True,
                               pads=("left edge", "right edge"), depth="visible overlap on both sides")
    assert result["ready"] and result.get("basis") != "measured_geometry"
    assert robot.set_gripper(arm, robot.CLOSE, contact=leg["contact"]).commanded == "closed"


def test_fingertip_cannot_borrow_prior_measured_authorization(station):
    robot, _, env = station
    stable = _entry(robot, "right", depth=0)
    assert robot.move_both(**stable).right.reached
    assert robot.grasp_check("right")["basis"] == "measured_geometry"
    step = env.step_count
    shallow = deepcopy(stable["right"]["grasp"])
    shallow["fingertip"] = True
    for point in shallow["contacts"]:
        point[2] -= .0075
    assert not robot.grasp_check("right", grasp=shallow)["ready"]
    # A negative review is distinct from the actor's choice to close.
    assert robot.set_gripper("right", robot.CLOSE, contact=stable["contact"]).steps_used
    assert env.step_count > step


def test_blocked_closing_sweep_gets_no_fingertip_offer(station, monkeypatch):
    robot, _, env = station
    leg = _entry(robot, "right")
    path = tools._path_issue

    def obstacle(*args, **kwargs):
        if kwargs.get("progress") == (1., 1.):
            return "closing collision"
        return path(*args, **kwargs)

    monkeypatch.setattr(tools, "_path_issue", obstacle)
    result = robot.preview_both(**leg)
    assert "tip_margin_mm" in result["grasp_constraints"]
    assert "fingertip_trial" not in result["grasp_constraints"]
    assert result["feasible"] and not env.step_count  # Approach only.


@pytest.mark.parametrize("depth,far,off,error,span,gap,lite", [
    (10, 10, 0, 1, 40, 50, True), (7, 11, 0, 1, 40, 50, True),
    (7, 7, 7.1, 1, 40, 50, True), (7, 7, 0, 2.5, 40, 50, True),
    (7, 7, 0, 1, 1, 50, True), (7, 7, 0, 1, 40, 41, True),
    (7, 7, 0, 1, 40, 50, False),
])
def test_trial_preserves_reach_width_opposition_and_transverse_bounds(depth, far, off, error, span, gap, lite):
    points = np.array([[depth, -span/2, off], [far, span/2, off]]) / 1000
    grasp = normalize_grasp(dict(contacts=points.tolist(), width_mm=40, error_mm=error, fingertip=True))
    reason, warning = assess_grasp(grasp, np.zeros(3), np.eye(3), gap, lite_mode=lite)
    assert reason and not warning


def test_fingertip_mode_is_explicit_and_distinct_from_flat_faces():
    grasp = dict(contacts=[[0, -.02, 0], [0, .02, 0]], width_mm=40, error_mm=1)
    assert normalize_grasp(dict(grasp, fingertip=False)) == grasp
    with pytest.raises(ValueError):
        normalize_grasp(dict(grasp, fingertip="false"))
    with pytest.raises(ValueError):
        normalize_grasp(dict(grasp, fingertip=True, surface_mm=dict(height=20, along=[15, 0, 0])))
