"""Geometric advice is distinct from motion, release and success."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from GCWM import geometry, insert_flow
from GCWM.arms import ArmToolkit
from GCWM.lite_feedback import endpoint_observations

from . import test_robodojo_colour as colour
from .test_triangulation_precision import _view
from .test_visual_batch import _case

world = colour.world


def test_xyz_only_feedback_retains_pixel_sensitivity_one_cell(world, tmp_path):
    robot, scene, _, args = _case(world, tmp_path)
    tools = ArmToolkit(robot, workspace=tmp_path / "policy", images="none", feedback="pure")
    cameras = {"cam_head": _view(-.04), "cam_left_wrist": _view(.04)}
    pts = [(c, geometry.project(v, [0., 0., -.8]).tolist()) for c, v in cameras.items()]
    step = args["step"]
    count = scene.step_count

    def run(code):
        with patch.object(robot, "_view", side_effect=lambda cam, s: cameras[cam]):
            return tools.execute_tool("python", {"code": code}).result

    row = run(f"p={pts}; print(robo.triangulate(p)['xyz'])")
    alert = row["triangulation"]
    assert alert["views"] == [f"{c}@{step}" for c in cameras]
    assert alert["sensitivity_mm_per_px"] > 10
    assert alert["position_error_mm"] > alert["sensitivity_mm_per_px"]
    assert "triangulation" not in run("print('next')")
    assert "triangulation" not in run("print(robo.triangulate(p))")
    for camera, rc in pts:
        robot._projections.remember(camera, np.array(rc))
    assert "triangulation" not in run("print(robo.triangulate(p)['xyz'])")
    assert scene.step_count == count and not robot._ledger.motion_pause


@pytest.mark.parametrize("axis", [[0., 0., -1.], [1., 0., 0.], [0., -1., 0.]])
def test_axis_fit_reports_transverse_offset_and_tilt_without_grants(world, tmp_path, axis):
    robot, scene, _, args = _case(world, tmp_path)
    count = scene.step_count
    cameras = {"cam_head": _view(-.18), "cam_left_wrist": _view(.18)}
    d = np.asarray(axis)
    side = np.roll(d, 1)
    tip = np.array([0., 0., -.8])
    target = tip + .02*d + .004*side
    back = tip - .1*d + .01*side
    front = {c: geometry.project(v, [tip, target]) for c, v in cameras.items()}
    rear = {c: geometry.project(v, back) for c, v in cameras.items()}
    base = dict(views=front, direction=axis, pixel_error_px=.1)
    with patch.object(robot, "_view", side_effect=lambda cam, s: cameras[cam]):
        a, b, c = robot.measure_candidates(
            [base, dict(base, back_rc=rear), dict(base, back_rc={})], step=args["step"])
        assert a["status"] == b["status"] == c["status"] == "measured"
        np.testing.assert_allclose(b["lateral_delta_xyz"], .004*side, atol=1e-6)
        assert b["axis_fit"]["tilt_deg"] == pytest.approx(5.71, abs=.01)
        assert b["axis_fit"]["tilt_error_deg"] > 0
        assert "tilt_deg" not in c["axis_fit"]
        robot._projections.remember("cam_head", rear["cam_head"])
        copied, = robot.measure_candidates([dict(base, back_rc=rear)], step=args["step"])
        assert "tilt_deg" not in copied["axis_fit"]
    assert scene.step_count == count and not robot._held_points


@pytest.mark.parametrize("arm", ["left", "right"])
def test_contact_move_carries_tip_lag_without_changing_permissions(arm):
    def state(step):
        w = SimpleNamespace(tcp_pos=(.02*step, 0., 0.), eef_quat=(1., 0., 0., 0.), gripper=.45)
        return SimpleNamespace(step=step, arm=lambda name: w)

    hold = dict(entity="part", cycle=4, status="needs_review")
    box = dict(entity="part", cycle=4, status="estimated")
    memory = SimpleNamespace(_holds={arm: hold}, _facts={"load/" + arm: box})
    capture = SimpleNamespace(snapshot=lambda s: {"cam_head": s})
    robot = SimpleNamespace(_backend=SimpleNamespace(_capture=capture), KEEP=0,
                            _ledger=SimpleNamespace(memory=memory), _last_state=state(1))
    spec = dict(xyz=[.02, 0., 0.], gripper=0)
    args = dict(contact=dict(arm=arm, body="payload", obstacle="fixture"), **{arm: spec})
    with patch.object(insert_flow, "_lag", return_value=dict(status="possible_lag")) as track:
        a = insert_flow.observe_contact_move(robot, state(0), args, {})
        assert a["step"] == 1 and a["hold_unverified"]
        assert hold["status"] == "needs_review"
        rec = SimpleNamespace(env_steps=4, summary=dict(step=1, load_motion=a))
        assert endpoint_observations(rec) == dict(load_motion=a)
        rec.summary["step"] = 2
        rec.tool = "move_both"
        assert not endpoint_observations(rec)
        assert not insert_flow.observe_contact_move(robot, state(0), args,
                                                   dict(grasp_alerts={arm: True}))
        assert not insert_flow.observe_contact_move(robot, state(0), {**args, arm: {"hold": True}},
                                                   {})
        spec["gripper"] = 1
        assert not insert_flow.observe_contact_move(robot, state(0), args, {})
        spec["gripper"] = 0
        line = dict(arm=arm, loaded_arms=[arm], path="line", **spec)
        assert insert_flow.observe_contact_move(robot, state(0), line, {})
        assert not insert_flow.observe_contact_move(robot, state(0), dict(line, path="auto"), {})
        box["cycle"] = 3
        assert not insert_flow.observe_contact_move(robot, state(0), args, {})
        assert track.call_count == 2


def test_regular_move_delivers_lag_to_actor_with_reached_unchanged(world, tmp_path):
    robot, scene, _, _ = _case(world, tmp_path)
    tools = ArmToolkit(robot, workspace=tmp_path / "policy", images="none", feedback="pure")
    pos = np.asarray(robot.state().right.tcp_pos)
    robot.protect("fixture", [.35, .3, .85], [.04] * 3)
    robot.payload_world("right", pos - [0, 0, .04], [.02, .02, .08])
    initial = scene.step_count
    code = (f"print(robo.move_both(dict(hold=True),dict(xyz={(pos+[0, 0, .016]).tolist()}),"
            "contact=dict(arm='right',body='payload',obstacle='fixture',start=0)))")
    hint = dict(step=robot.state().step+1, status="possible_lag")
    with patch.object(insert_flow, "observe_contact_move", return_value=hint):
        result = tools.execute_tool("python", {"code": code}).result
    assert result["motion"]["reached"] and initial < scene.step_count
    assert result["load_motion"] == hint and not result.get("motion_pause")
