"""Rigid fit uses the object's actual moment arm, not the TCP as the target point."""
from copy import deepcopy

import numpy as np
import pytest

from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.rigid_fit import _angles, _rotation, _edge_targets, lateral_draft
from .test_scene_memory import call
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
@pytest.mark.parametrize("execute", [True, "route"])
def test_rigid_points_preserve_offset_and_check_load(station, arm, execute):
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
    blocked = robot.solve_moves([spec], execute=execute)
    assert blocked["motion"] is None and env.step_count == before
    robot.unprotect("barrier")
    executed = robot.solve_moves([spec], execute=execute)
    assert executed["motion"].reached and env.step_count > before
    if execute == "route":
        assert executed["motions"] == [executed["motion"]] and executed["completed_segments"] == 1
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


def _lite_tools(robot, tmp_path, arm="right"):
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    robot.state()
    if arm:
        _pinch(robot, arm)
    return ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")


def _pinch(robot, arm):
    call(robot._ledger, "grip", dict(arm=arm, gripper=robot.CLOSE),
         dict(holding=True, step=robot.state().step, arms={arm: dict(opening=.5)}), n=3)


def _marks(robot, *, step=-1, repeated=False):
    from GCWM.geometry import project

    pts = np.array([[-.10, .1, .83], [-.07, .1, .83], [-.10, .13, .83]])
    if repeated:
        pts[:] = pts[0]
    return [(cam, project(robot._view(cam, step), pts).tolist(), step)
            for cam in ("cam_head", "cam_left_wrist")]


def _cell(tools, code):
    out = tools.execute_tool("python", {"code": code}).result
    assert "error" not in out and "exception" not in out, out
    return out


@pytest.mark.parametrize("arm", ["left", "right"])
def test_fit_hint_only_once_for_lite_payload(station, tmp_path, arm):
    robot, _, env = station
    tools = _lite_tools(robot, tmp_path, arm)
    assert "fit_hint" not in _cell(tools, f"robo.payload('{arm}', [.02,.02,.03])")
    assert "fit_hint" not in _cell(tools, f"robo.triangulate({_marks(robot, repeated=True)})")
    marks = _marks(robot)
    code = f"robo.triangulate({marks})"
    hint = _cell(tools, code)["fit_hint"]
    assert "solve_moves" in hint["preview"] and f"arm='{arm}'" in hint["preview"] and "step=0" in hint["preview"]
    assert "fit=[(p,q)]" in hint["preview"]  # No automatic role assignment to unlabeled points.
    assert "fit_hint" not in _cell(tools, code)
    call(robot._ledger, "grip", dict(arm=arm, gripper=robot.OPEN),
         dict(holding=False, step=0, arms={arm: dict(opening=1.)}), n=2)
    _pinch(robot, arm)
    assert "fit_hint" in _cell(tools, code)
    assert not env.step_count


@pytest.mark.parametrize("case", ["empty", "ambiguous", "old", "projected", "failed", "motion",
                                  "releasing", "already_solved", "lost", "standard"])
def test_fit_marks_skip_unusable_contexts(station, tmp_path, case):
    robot, _, _ = station
    tools = _lite_tools(robot, tmp_path, None if case == "empty" else "right")
    if case == "ambiguous":
        _pinch(robot, "left")
    if case == "releasing":
        robot._ledger.memory._holds["right"]["status"] = "releasing"
    if case == "standard":
        robot._lite_mode = robot._ledger.memory.lite_mode = False
    if case == "lost":
        from dataclasses import replace
        from GCWM.gripper import OVERTRAVEL_MM, STROKE_MM
        state = robot.state()
        robot._last_state = replace(state, right=replace(
            state.right, gripper=OVERTRAVEL_MM / STROKE_MM))
        robot._ledger.memory._holds["right"]["status"] = "needs_review"
    if case == "already_solved":
        p = robot.state().right.tcp_pos
        robot.solve_moves([dict(arm="right", step=0, fit=[(p, p)])])
    if case == "old":
        robot.wait(1)
    marks = _marks(robot, step=0)
    if case == "failed":
        for p in marks[1][1]:
            p[0] += 70.
    if case == "projected":
        # Same pixels were just generated by the actor's own projection.
        robot.project([[-.10, .1, .83], [-.07, .1, .83], [-.10, .13, .83]], "cam_head")
    code = f"robo.triangulate({marks})"
    if case == "motion":
        code += "\nrobo.wait(1)"
    assert "fit_hint" not in _cell(tools, code)


def test_fit_review_allows_only_conditional_measurement_guidance(station, tmp_path):
    robot, _, env = station
    tools = _lite_tools(robot, tmp_path)
    robot._ledger.memory._holds["right"]["status"] = "needs_review"
    hint = _cell(tools, f"robo.triangulate({_marks(robot)})")["fit_hint"]
    assert "Verify retention" in hint["needs"]
    assert not env.step_count


@pytest.mark.parametrize("arm", ["left", "right"])
def test_fit_draft_on_external_miss_is_optional_and_tangential(station, tmp_path, arm):
    robot, _, env = station
    tools = _lite_tools(robot, tmp_path, arm)
    direction = np.array([.6, -.8, 0.])
    target = np.array(robot.state().arm(arm).tcp_pos) + .025 * direction + [0, 0, .009]
    code = (f"robo.insert({target.tolist()}, {direction.tolist()}, total_depth_m=.02, "
            f"arm='{arm}', preview=True, tolerance=.002)")
    tools._globals["probe_history"] = lambda: robot._ledger.preview_search
    code += "\nsearch = probe_history()"
    out = _cell(tools, code)
    hint = out["fit_candidate"]
    command = hint["next_move"]
    p = np.array(robot.state().arm(arm).tcp_pos)
    goal = np.array(command[arm]["xyz"])
    assert abs((goal - p) @ direction) < 1.e-7
    np.testing.assert_allclose(goal, target - direction * .025, atol=1.e-5)
    assert hint["geometry_only"] and hint["max_error_mm"] <= 2 and hint["step"] == 0
    assert command[arm]["gripper"] == robot.KEEP and "contact" not in command
    assert command["left" if arm == "right" else "right"] == dict(hold=True)
    assert "preview" not in hint
    assert tools._globals["search"].checked == 1
    assert tools._globals["search"].feasible_route is None
    assert sum(r.tool == "preview_both" for r in robot._ledger.records) == 1
    assert "fit_candidate" not in _cell(tools, code)
    assert sum(r.tool == "preview_both" for r in robot._ledger.records) == 1
    assert not env.step_count and not robot._insert_corridors
    assert robot.move_both(**command).reached and env.step_count > 0


@pytest.mark.parametrize("case", ["blocked", "missing_endpoint", "drift", "exception",
                                  "near_contact", "budget", "mixed", "disputed", "motion"])
def test_fit_advice_never_dispatches_or_promotes_an_unchecked_move(station, tmp_path, monkeypatch, case):
    robot, _, env = station
    tools = _lite_tools(robot, tmp_path)
    axis = np.array([.6, -.8, 0.])
    gap = .004 if case == "near_contact" else .025
    p = np.array(robot.state().right.tcp_pos)
    target = p + gap * axis + [0, 0, .009]
    if case == "blocked":
        robot.payload("right", size=[.03]*3)
        robot.protect("barrier", (p + [0, 0, .009]).tolist(), [.04]*3)
    if case == "disputed":
        robot._disputed_holds.add("right")
    if case == "budget":
        monkeypatch.setattr(type(robot._ledger.preview_search), "MAX_CANDIDATES", 1)
    original = robot._checked_preview
    probes = []

    def preview(tool, *args, **kwargs):
        if tool == "preview_both":
            probes.append(tool)
            if case == "exception":
                raise RuntimeError("unavailable")
            if case in ("drift", "missing_endpoint"):
                joints = dict(right=robot.state().right.joints) if case == "drift" else {}
                return dict(feasible=True, predicted_reached=True, final_joints=joints)
        return original(tool, *args, **kwargs)

    monkeypatch.setattr(robot, "_checked_preview", preview)
    code = (f"q=robo.insert({target.tolist()}, {axis.tolist()}, total_depth_m=.02, "
            "arm='right', preview=True, tolerance=.002)\n")
    out = _cell(tools, code * (2 if case == "mixed" else 1) + ("robo.wait(1)" if case == "motion" else ""))
    assert not tools._globals["q"]["feasible"]
    assert "next_move" not in out.get("fit_candidate", {})
    assert bool(probes) == (case in ("blocked", "missing_endpoint", "drift", "exception"))
    assert env.step_count == int(case == "motion")


def test_fit_measured_alignment_reuses_insert_preview(station, tmp_path):
    from GCWM.geometry import project

    robot, host, env = station
    env.grip["left"] = .5
    _lite_tools(robot, tmp_path, "left")
    tip = np.array([-.18, 0., .85])
    entry = tip + [.015, -.020, .009]
    views = {cam: project(robot._view(cam, -1), [tip, entry]) for cam in ("cam_head", "cam_left_wrist")}
    host.state.on_delivery([dict(step=0, images=dict.fromkeys(views))])()
    registered = robot.held_tip("left", {c: v[0] for c, v in views.items()}, step=0)
    assert registered["status"] == "measured", registered
    result = robot.insert(entry, arm="left", direction=[.6, -.8, 0.], depth=.01, tolerance=.003,
                          views=views, step=0, pixel_error_px=.1, preview=True)
    assert result["phase"] == "align" and result["geometry_only"]
    assert result["max_error_mm"] <= 3 and not result["reached"]
    np.testing.assert_allclose(result["next_move"]["left"]["xyz"],
                               np.array(robot.state().left.tcp_pos) + [0, 0, .009], atol=1.e-5)
    assert sum(r.tool == "preview_both" for r in robot._ledger.records) == 1
    assert not env.step_count


@pytest.mark.parametrize("change", ["views={},step=0", "clear=True", "feature='other'", "switch", ""])
def test_fit_tip_reference_change_disarms_only_the_pending_advice(station, tmp_path, change):
    from GCWM.geometry import project

    robot, host, env = station
    env.grip["left"] = .5
    tools = _lite_tools(robot, tmp_path, "left")
    tip = np.array([-.18, 0., .85])
    marks = {c: project(robot._view(c, -1), [tip])[0] for c in ("cam_head", "cam_left_wrist")}
    host.state.on_delivery([dict(step=0, images=dict.fromkeys(marks))])()
    assert robot.held_tip("left", marks, step=0)["status"] == "measured"
    entry = tip + [.015, -.020, .009]
    if change == "switch":
        new = {c: project(robot._view(c, -1), [entry])[0].tolist() for c in marks}
        change = f"feature='other',views={new},step=0"
    code = (f"q=robo.insert({entry.tolist()},arm='left',direction=[.6,-.8,0.],depth=.01,"
            f"tolerance=.003,preview=True)\nr=robo.held_tip('left',{change})")
    out = _cell(tools, code)
    if "views={" in change and "other" in change:
        assert tools._globals["r"]["status"] == "measured"
    assert ("fit_candidate" in out) == (not change)
    assert not tools._globals["q"]["feasible"] and not env.step_count


@pytest.mark.parametrize("case", ["consistent", "incompatible", "overlap", "too_close", "slip"])
def test_fit_paired_offset_checks_every_registered_point(station, tmp_path, case):
    from GCWM.geometry import project

    robot, host, env = station
    env.grip["left"] = .5
    _lite_tools(robot, tmp_path, "left")
    a = np.array([-.18, 0., .85])
    b = a.copy() if case == "overlap" else a + [.020, .015, 0.]
    delta = np.array([.015, -.020, .009])
    views = {}
    for name, tip in [("one", a), ("two", b)]:
        shift = delta.copy()
        if name == "two" and case == "incompatible":
            shift += [.012, .009, 0.]
        if name == "two" and case == "too_close":
            shift[:2] *= .25
        views[name] = {c: project(robot._view(c, -1), [tip, tip + shift])
                       for c in ("cam_head", "cam_left_wrist")}
    host.state.on_delivery([dict(step=0, images=dict.fromkeys(views["one"]))])()
    marks = {c: v[0] for c, v in views["one"].items()}
    assert robot.held_tip("left", marks, required_pairs=list(views), step=0)["status"] == "measured"
    if case == "slip":
        robot._ledger.memory._holds["left"]["status"] = "needs_review"
    args = dict(arm="left", direction=[.6, -.8, 0.], depth=.01, tolerance=.003,
                paired_views=views, step=0, pixel_error_px=.1, preview=True)
    result = robot.insert(a + delta, **args)
    assert not result["feasible"] and not env.step_count
    if case == "consistent":
        assert result.get("geometry_only") and result["max_error_mm"] <= 3, result
        np.testing.assert_allclose(result["next_move"]["left"]["xyz"],
                                   np.array(robot.state().left.tcp_pos) + [0, 0, .009], atol=1.e-5)
        assert "next_move" not in robot.insert(a + delta, **args)
        assert sum(r.tool == "preview_both" for r in robot._ledger.records) == 1
    else:
        assert "next_move" not in result


@pytest.mark.parametrize("override", [dict(estimated_depth=0), dict(estimated_depth=.01),
                         dict(lateral_error=.002), dict(blocked=True), dict(truncated=True),
                         dict(steps_used=1), dict(feasible=True), dict(estimated_tip_xyz=None)])
def test_fit_draft_ignores_progress_and_unrelated_failures(override):
    args = dict(arm="right", entry_xyz=[0., 0., .8], direction=[0., 0., -1.], tolerance=.002)
    report = dict(estimated_depth=-.02, lateral_error=.005, steps_used=0, feasible=False,
                  estimated_tip_xyz=[.005, 0., .82])
    assert lateral_draft(args, report) and lateral_draft(args, dict(report, **override)) is None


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
