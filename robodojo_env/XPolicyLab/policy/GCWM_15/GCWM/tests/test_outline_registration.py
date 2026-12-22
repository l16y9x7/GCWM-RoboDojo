"""Registration is a comparative measurement, never a state transition or a new control gate."""

import numpy as np
import pytest

from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_native as native
from GCWM.outline_registration import align_boundaries
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_outline_vision import Camera
from .test_robodojo_colour import world  # noqa: F401


SHAPE = np.array([[0., 0.], [.08, 0.], [.08, .02], [.03, .02], [.03, .05], [0., .05]])


@pytest.mark.parametrize("angle", [0, 3.5, -47, 128, 179])
def test_rigid_delta_rotates_about_centroid_before_translation(angle):
    center = [.031, .019]
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    q = (SHAPE-center) @ [[c, s], [-s, c]] + center + [.003, -.006]
    q = np.insert(q, 1, (q[0]+q[1])*.5, axis=0)
    row = align_boundaries(SHAPE, np.roll(q[::-1], 2, axis=0))
    np.testing.assert_allclose(row["delta_xy_mm"], [3, -6])
    np.testing.assert_allclose(row["pivot_xy_mm"], [31, 19])
    assert row["yaw_delta_deg"] == pytest.approx(angle, abs=.04)


def test_registration_avoids_ambiguous_angle_and_mismatch():
    square = np.array([[0., 0.], [.05, 0.], [.05, .05], [0., .05]])
    t = np.linspace(0., 2*np.pi, 72, endpoint=False)
    for points in (square, square*[1, 2], np.column_stack([np.cos(t), np.sin(t)])*.02):
        row = align_boundaries(points, points+[.05, 0.])
        assert row["yaw_delta_deg"] is None and "Ambiguous" in row["reason"]
        assert row["delta_xy_mm"] == [50, 0]
    with pytest.raises(ValueError, match="Different outlines"):
        align_boundaries(SHAPE, SHAPE*1.8)


def test_comparison_candidates_are_not_permissions_or_graph_updates():
    camera = Camera()
    camera.now = 4
    before = camera._ledger.memory.version
    a = dict(xy=SHAPE)
    ref = dict(xy=SHAPE + [.004, .008], step=0)
    plane = dict(center_xyz=[0., 0., .9], normal=[.6, 0, .8], depth_m=.06)
    base = dict(center_xyz=[.003, 0., .8], normal=[0, 0, 1.])
    cases = [dict(register=[ref, a]), dict(register=[a, dict(ref, step=5)]),
             dict(register=[a, ref], outlines=[a, ref]), dict(placement=[plane, base], views={}),
             dict(placement=[dict(plane, step=3), base]), dict(placement=[plane]),
             dict(register=[a, ref]), dict(placement=[plane, base])]
    rows = camera.measure_candidates(cases, step=4)
    assert all(r["status"] == "unknown" for r in rows[:-2])
    assert rows[-2]["delta_xy_mm"] == [4., 8.]
    assert rows[-2]["sources"][1]["step"] == 0
    assert rows[-1]["foot_offset_mm"] == 39.
    assert rows[-1]["tilt_deg"] == 36.87
    assert camera._ledger.memory.version == before
    assert all(r["evidence_id"] is None and "accepted" not in r and "ready" not in r for r in rows)


def _rgb(x=0, color=(230, 230, 230)):
    image = np.full((480, 640, 3), 15, np.uint8)
    image[210:225, 300+x:365+x] = color
    image[210:260, 300+x:317+x] = color
    return image


def test_registration_uses_separate_rgb_for_reference_and_current(monkeypatch):
    camera = Camera()
    camera.now = 5
    frames = {0: _rgb(), 5: _rgb(6, (32, 160, 230))}
    monkeypatch.setattr(camera, "image", lambda cam, *, step: frames[step])
    spec = dict(roi=[280, 200, 390, 278], z=.8)
    now = dict(register=[spec, spec])
    start = dict(register=[spec, dict(spec, step=0)])
    same, shift = camera.measure_candidates([now, start], step=5)
    assert same["delta_xy_mm"] == [0., 0.]
    assert -15 < shift["delta_xy_mm"][0] < -9
    assert abs(shift["yaw_delta_deg"]) < .6
    frames[0] = np.zeros_like(frames[0])
    assert camera.measure_candidates([start], step=5)[0]["status"] == "unknown"


def test_face_fit_keeps_tight_crop_recovery():
    from GCWM.outline_registration import _face

    image = _rgb()
    full = _face(image, [280, 200, 390, 278])
    tight = _face(image, [302, 200, 390, 278])
    assert np.array_equal(full.min(axis=0), tight.min(axis=0))
    assert np.array_equal(full.max(axis=0), tight.max(axis=0))


def test_manual_plane_revisit_auto_compares_once_without_motion(world, tmp_path, monkeypatch):
    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    robot._lite_mode = True
    tools = ArmToolkit(robot, workspace=tmp_path / "w", images="none", feedback="pure")
    frames = {0: _rgb(), 1: _rgb(4)}
    monkeypatch.setattr(robot, "image", lambda cam, *, step: frames[step])
    marks = ("for rc in [(210,300),(210,365),(225,365),(225,317),(260,317),(260,300)]:\n"
             "    p=robo.intersect_plane(rc,z=.8)")
    assert "outline_comparison" not in tools.execute_tool("python", {"code": marks}).result
    robot._ledger.memory.step = 1
    response = tools.execute_tool("python", {"code": marks}).result
    assert response["outline_comparison"]["delta_xy_mm"][0] < -5, response
    assert "outline_comparison" not in tools.execute_tool("python", {"code": marks}).result
    assert scene.step_count == 0


def test_placement_hint_follows_current_geometry_and_does_not_grant_release(world, tmp_path):
    from .test_placement_geometry import layers

    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    robot._lite_mode = True
    tools = ArmToolkit(robot, workspace=tmp_path / "w", images="none", feedback="pure")
    parts = [dict(layer, size=[.01] * 3) for layer in layers()]
    robot.state()
    size = [.10] * 3
    robot.protect("platform", [.16, -.12, .885], size, margin=0., parts=parts)
    robot.payload_world("right", [.16, -.12, .94], size, parts=parts)
    plan = ("p=robo.preview_both(left=dict(hold=True),right=dict(gripper=robo.OPEN),"
            "contact=dict(arm='right',obstacle='platform',body='payload',start=0.))\n")
    show = "print(p['feasible'])"
    reply = tools.execute_tool("python", {"code": plan + show}).result
    assert "placement_check" in reply, reply
    note = reply["placement_check"]["right"]
    assert note["tilt_deg"] == 0 and note["step"] == 0 and note["relative_to"] == "platform"
    assert "unverified" in note["release_scope"]
    replace = "robo.payload_world('right',[.16,-.12,.94],[.10]*3)\n"
    same_cell = tools.execute_tool("python", {"code": plan + replace + show}).result
    assert "placement_check" not in same_cell and "exception" not in same_cell, same_cell
    coarse = tools.execute_tool("python", {"code": plan + show}).result
    assert "tilt_deg" not in coarse["placement_check"]["right"]
    assert "release_scope" in coarse["placement_check"]["right"]
    assert scene.step_count == 0
