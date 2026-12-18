"""Rigid fit uses the object's actual moment arm, not the TCP as the target point."""
from copy import deepcopy

import numpy as np
import pytest

from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.rigid_fit import _angles, _rotation, _edge_targets
from .test_transport_preview import station as _station


station = _station


@pytest.mark.parametrize("pitch", [90., -90., 89.87, -89.56, 38.])
def test_fit_preserves_actual_near_vertical_rotation(pitch):
    r = kin.orientation(pitch, 160., -56.)
    np.testing.assert_allclose(kin.orientation(*_angles(r)), r, atol=1.e-10)


def test_two_points_keep_unconstrained_twist_and_preserve_handedness():
    p = np.array([[0., 0., 0.], [.1, 0., 0.]])
    q = np.array([[1., 0., .7], [1., .1, .7]])
    r = _rotation(p, q, 0.)
    np.testing.assert_allclose(r, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1.e-10)
    pts = np.vstack([p, [0, .1, 0], [0, 0, .1]])
    assert np.linalg.det(_rotation(pts, pts * [-1, 1, 1], 0.)) == pytest.approx(1.)
    with pytest.raises(ValueError, match="Reversed"):
        _rotation(p, p[::-1], 0.)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_rigid_points_preserve_offset_and_check_load(station, arm):
    robot, _, env = station
    sign = 1 if arm == "right" else -1
    robot._lite_mode = True
    pose = [sign * .23, -.14, .94]
    other = "left" if arm == "right" else "right"
    m = robot.move_both(**{arm: dict(xyz=pose, pitch=74., yaw=5., roll=0.), other: dict(hold=True)})
    assert m.reached
    robot.payload(arm, size=[.035, .04, .08], offset=[.025, .0, -.01])
    state = robot.state()
    w = state.arm(arm)
    local = np.array([[.04, 0, -.03], [.04, .02, .02], [.04, -.02, .02]])
    dest = np.asarray(pose) + [0, .03, -.01]
    now = local @ kin.rot_from_quat(w.eef_quat).T + w.tcp_pos
    goal = local @ kin.orientation(80., 12., 0.).T + dest
    spec = dict(fit=list(zip(now.tolist(), goal.tolist())), arm=arm, step=state.step, tolerance=.003)
    old = deepcopy(spec)
    before = env.step_count
    out = robot.solve_moves([spec])
    assert spec == old and env.step_count == before
    assert out["selected_index"] == 0 and out["fit"]["geometry_only"]
    assert out["fit"]["max_error_mm"] <= 3.
    cmd = out["next_move"][arm]
    assert cmd["gripper"] == 0
    np.testing.assert_allclose(cmd["xyz"], dest, atol=1.e-8)
    assert np.linalg.norm(np.mean(goal, axis=0)-cmd["xyz"]) > .03
    robot.protect("barrier", dest, [.08]*3)
    blocked = robot.solve_moves([spec], execute=True)
    assert blocked["motion"] is None and env.step_count == before
    robot.unprotect("barrier")
    executed = robot.solve_moves([spec], execute=True)
    assert executed["motion"].reached and env.step_count > before
    with pytest.raises(ValueError, match="current step"):
        robot.solve_moves([spec], execute=True)


def test_fit_rejects_tcp_only_success(station, monkeypatch):
    robot, _, env = station
    state = robot.state()
    w = state.right
    p = np.array(w.tcp_pos)
    # A reported reachable wrist with a small angular miss can displace a long load.
    q = env.joints["right"]
    fk = kin.fk("right", q)
    tip = kin.tcp(fk) + np.array([.25, 0., 0.])
    assert np.linalg.norm(kin.tcp(fk) - p) < .002
    original = robot._readonly

    def mock(tool, kwargs):
        if tool == "preview_both":
            return dict(feasible=True, predicted_reached=True, final_joints={"right": q})
        return original(tool, kwargs)

    monkeypatch.setattr(robot, "_readonly", mock)
    turn = kin._rot_z(np.deg2rad(2.))
    pts = np.array([tip, tip + [0, .15, 0], tip + [-.25, 0, 0]])
    spec = dict(arm="right", step=state.step, fit=list(zip(pts, (pts - p) @ turn.T + p)), tolerance=.002)
    out = robot.solve_moves([spec], execute=True)
    assert out["motion"] is None and out["failure"]["max_error_mm"] > 2.
    assert not env.step_count


def test_fit_keeps_wrist_and_returns_uncertainty(station):
    robot, _, env = station
    state = robot.state()
    pt = np.asarray(state.right.tcp_pos) + [0, .01, -.03]
    spec = dict(arm="right", step=state.step, fit=[(pt, pt + [0, .004, 0])], error_m=.004)
    result = robot.solve_moves([spec])
    assert not env.step_count and result["checked"] == 1
    assert "warning" in result["fit"]
    assert not {"pitch", "yaw", "roll"}.intersection(result["next_move"]["right"])
    close = dict(spec, fit=[(pt, pt + [.001, 0, 0])])
    assert "already_within_tolerance_mm" not in robot.solve_moves([close])["fit"]
    aligned = robot.solve_moves([dict(close, error_m=.0001)])
    assert aligned["fit"]["already_within_tolerance_mm"] == pytest.approx(1.)
    assert aligned["next_move"] and not env.step_count


def test_fit_ignores_inconsistent_geometry_then_tries_next(station):
    robot, _, env = station
    state = robot.state()
    pt = np.asarray(state.left.tcp_pos) + [0, .01, -.03]
    a = dict(arm="left", step=state.step, fit=[(pt, pt), (pt + [.10, 0, 0], pt + [.15, 0, 0])])
    b = dict(a, fit=[(pt, pt + [0, .003, 0])])
    result = robot.solve_moves([a, b])
    assert result["selected_index"] == 1 and result["checked"] == 1 and not env.step_count


@pytest.mark.parametrize("fit", [[], [[1, 2, 3]], [([0., 0, 0], [0, 0, np.nan])]])
def test_fit_invalid_pairs_never_dispatch(station, fit):
    robot, _, env = station
    with pytest.raises(ValueError):
        robot.solve_moves([dict(arm="left", step=robot.state().step, fit=fit)], execute=True)
    assert env.step_count == 0


def test_fit_hint_only_once_for_lite_payload(station, tmp_path):
    robot, _, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    code = "robo.payload('right', [.02,.02,.03])"
    first = tools.execute_tool("python", {"code":code}).result
    assert "solve_moves" in first["fit_hint"]
    assert "fit_hint" not in tools.execute_tool("python", {"code":code}).result
    assert not env.step_count


def test_unobservable_axis_skips_only_that_candidate(station):
    robot, _, env = station
    p = np.array(robot.state().right.tcp_pos)
    q = p + [.05, 0., 0.]
    specs = [dict(arm="right", step=0, fit=fit) for fit in
             ([(p, q)] * 2, [(p, q), (q, p)], [(p, p + [.004, 0., 0.])])]
    out = robot.solve_moves(specs)
    assert out["selected_index"] == 2 and out["checked"] == 1 and not env.step_count


def test_fit_misses_do_not_suggest_wrong_route(station, tmp_path):
    robot, _, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    code = """
p = robo.state().right.tcp_pos
c = [dict(arm='right', step=0, fit=[(p,[p[0]+.004+i*.00001, p[1], p[2]])],
          tolerance=.0001) for i in range(4)]
q = robo.solve_moves(c*8)
robo.preview_both(dict(hold=True), dict(xyz=p))
"""
    out = tools.execute_tool("python", {"code": code}).result
    assert "feasible_route" not in out["preview_search"]
    assert "misses goal" in out["fit_note"] and not env.step_count
    warning = tools.execute_tool("python", {"code":
        "q=robo.solve_moves([dict(c[0],tolerance=.003,error_m=.004)],execute=True)"}).result
    assert "uncertainty" in warning["fit_note"] and env.step_count


def test_edge_choices_preserve_spacing_and_never_advance_past_the_requested_plane():
    a = np.array([[.01, -.02, .94], [.13, .10, .94]])
    lift = np.array([-.02, .02, .01])
    options = list(_edge_targets(a, lift))
    assert {index for _, index, _ in options} == {None, 0, 1}
    for target, index, distance in options:
        rise = (target - a) @ lift / np.linalg.norm(lift)
        assert np.linalg.norm(target[1] - target[0]) == pytest.approx(np.linalg.norm(a[1] - a[0]))
        assert min(rise) == pytest.approx(0.)
        assert max(rise) == pytest.approx(distance)
        assert distance <= np.linalg.norm(lift)
        if index is not None:
            assert rise[index] == pytest.approx(distance)
    for invalid in (a[1] - a[0], np.zeros(3), 10 * lift):
        with pytest.raises(ValueError, match="edge_lift"):
            list(_edge_targets(a, invalid))


@pytest.mark.parametrize("arm", ["left", "right"])
def test_optional_edge_lift_rechecks_path_and_reports_nominal_error(station, monkeypatch, arm):
    robot, _, env = station
    other = "left" if arm == "right" else "right"
    origin = [-.23 if arm == "left" else .23, -.14, .94]
    command = {arm: dict(xyz=origin, pitch=74., yaw=5., roll=0.), other: dict(hold=True)}
    assert robot.move_both(**command).reached
    state = robot.state()
    w = state.arm(arm)
    pts = np.array(w.tcp_pos) + np.array([[.015, .055, -.03], [.015, -.055, -.03]])
    goals = pts + [0, .015, -.01]
    spec = dict(arm=arm, step=state.step, fit=list(zip(pts, goals)))
    stage = dict(spec, edge_lift=[0., 0., .024])
    direct = robot.solve_moves([stage])
    assert "edge_setup" not in direct["fit"] and direct["checked"] == 1
    start = env.step_count
    original = robot._readonly

    def force_alternative(tool, kwargs):
        if tool == "preview_both" and kwargs[arm]["xyz"][2] < w.tcp_pos[2] - .009:
            return dict(feasible=False, predicted_reached=False, reason="Path blocked")
        return original(tool, kwargs)

    monkeypatch.setattr(robot, "_readonly", force_alternative)
    assert robot.solve_moves([spec])["selected_index"] is None
    out = robot.solve_moves([stage])
    assert env.step_count == start
    setup = out["fit"]["edge_setup"]
    assert 0 < setup["lift_mm"] <= 24
    assert out["fit"]["max_error_mm"] <= 3
    assert max(setup["nominal_miss_mm"]) > 3
    assert out["next_move"][other] == dict(hold=True)
    assert out["next_move"][arm]["gripper"] == 0
    robot.protect("barrier", goals.mean(0).tolist(), [.075, .12, .075])
    assert robot.solve_moves([stage], execute=True)["motion"] is None
    assert env.step_count == start
