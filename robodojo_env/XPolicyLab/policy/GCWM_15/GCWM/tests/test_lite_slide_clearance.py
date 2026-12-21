"""Policy choices are advisory. Unpadded geometry remains a collision check."""

import numpy as np
import pytest

from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import slide_guard
from GCWM.hosts.layout_geometry import shifted_scene
from GCWM.hosts.robodojo_scene import update_scene
from .test_robodojo_motion import _at_table_edge, sim
from .test_slide_motion import _segment, _setup, slide_rig


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("body", ["gripper", "payload"])
def test_lite_padding_exit_has_to_be_stationary_or_outward(arm, body):
    start = {a: np.zeros(6) for a in kin.ARMS}
    hand = kin.fk(arm, start[arm])
    scene = {}
    if body == "payload":
        update_scene(scene, "payload", arm=arm, size=[.002]*3, offset=[.16, 0., 0.], margin=.002)
    origin = kin.tcp(hand)
    nearby = origin + hand[:3, :3] @ ([.16, -.006, 0] if body == "payload" else [0., -.060, 0.])
    update_scene(scene, "protect", name="item", center=nearby, size=[.002]*3, margin=.006)

    def check(turn, *, lite=True, closing=False):
        end = {**start, arm: np.array([turn, 0, 0, 0, 0, 0])}
        spans = {a: (1., 0. if closing and a == arm else 1.) for a in kin.ARMS}
        return kin.pair_path_issue(start, end, spans, scene=scene, joint_feedback=True, lite_mode=lite)

    assert check(0., lite=False).details["body"] == body
    assert not check(0.)
    assert not check(.03)
    assert check(-.03)
    if body == "gripper":
        assert check(0., closing=True)
    # With no physical clearance, neither waiting nor moving out qualifies.
    physical = origin + hand[:3, :3] @ ([.16, 0., 0.] if body == "payload" else [0., -.047, 0.])
    update_scene(scene, "protect", name="item", center=physical, size=[.002]*3, margin=.006)
    assert check(0.) and check(.03)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_lite_scene_honors_margin_once_across_a_finger_stroke(arm):
    start = {a: np.zeros(6) for a in kin.ARMS}
    wrist = kin.fk(arm, start[arm])
    spans = {a: (1., .6 if a == arm else 1.) for a in kin.ARMS}
    # The outer face of the final finger section follows the measured joint scale.
    outer = kin.joint_gap_mm(1.) / 2000 + .004

    def check(space, margin, lite=True):
        center = wrist[:3, 3] + wrist[:3, :3] @ [.157, outer + space + .001, 0.]
        scene = update_scene({}, "protect", name="edge", center=center, size=[.002]*3, margin=margin)
        return kin.pair_path_issue(start, start, spans, scene=scene, joint_feedback=True, lite_mode=lite)

    assert check(.003, .002, lite=False)
    assert not check(.003, .002)
    assert check(.003, .004).details["obstacle"] == "edge"
    assert check(-.001, 0.).details["body"] == "gripper"


def test_slide_can_exit_existing_padding_but_not_enter_another_obstacle():
    scene = update_scene({}, "protect", name="slider", center=[0., 0., .8], size=[.04]*3, margin=.004)
    update_scene(scene, "protect", name="edge", center=[.045, 0., .8], size=[.04]*3, margin=.004)
    assert not shifted_scene(scene, "slider", [-.01, 0.])[1]["clear"]
    assert shifted_scene(scene, "slider", [-.01, 0.], allow_departure=True)[1]["clear"]
    assert not shifted_scene(scene, "slider", [.01, 0.], allow_departure=True)[1]["clear"]
    update_scene(scene, "protect", name="wall", center=[-.047, 0., .8], size=[.04]*3, margin=0.)
    assert shifted_scene(scene, "slider", [-.01, 0.], allow_departure=True)[1]["blockers"] == ["wall"]


def test_sliding_inward_from_a_table_edge_never_permits_overhang():
    scene = update_scene({}, "protect", name="item", center=[kin.TABLE_X[0] + .021, 0., .8],
                         size=[.04]*3, margin=.004)
    assert not shifted_scene(scene, "item", [.01, 0.])[1]["clear"]
    assert shifted_scene(scene, "item", [.01, 0.], allow_departure=True)[1]["clear"]
    assert not shifted_scene(scene, "item", [-.01, 0.], allow_departure=True)[1]["clear"]
    scene["obstacles"]["item"]["center"][0] -= .002
    assert not shifted_scene(scene, "item", [.01, 0.], allow_departure=True)[1]["clear"]


@pytest.mark.parametrize("body", ["link", "table"])
def test_stationary_link_or_payload_can_hold_only_when_the_raw_shape_is_clear(body):
    joints = {a: np.zeros(6) for a in kin.ARMS}
    spans = {a: (1., 1.) for a in kin.ARMS}
    hand = kin.fk("left", joints["left"])
    for gap in (.003, -.001):
        if body == "link":
            points, radii = kin._arm_envelope("left", kin.frames("left", joints["left"]))
            center = points[8] + [radii[8] + .001 + gap, 0., 0.]
            scene = update_scene({}, "protect", name="post", center=center, size=[.002]*3, margin=.01)
        else:
            delta = [0., .16, kin.TABLE_Z + .002 + gap - kin.tcp(hand)[2]]
            scene = update_scene({}, "payload", arm="left", offset=hand[:3, :3].T @ delta,
                                 size=[.004]*3, margin=.006)
        assert kin.pair_path_issue(joints, joints, spans, scene=scene)
        assert bool(kin.pair_path_issue(joints, joints, spans, scene=scene, lite_mode=True)) == (gap < 0.)


def test_stationary_table_clearance_excludes_finger_strokes(sim):
    env, _, _ = sim
    _at_table_edge(sim, clearance=.0014)
    spans = {a: (.429, .429) for a in kin.ARMS}
    assert kin.pair_path_issue(env.joints, env.joints, spans)
    assert not kin.pair_path_issue(env.joints, env.joints, spans, lite_mode=True)
    assert kin.pair_path_issue(env.joints, env.joints, dict(spans, left=(.429, 0.)), lite_mode=True)


@pytest.mark.parametrize("outcome", ["stalled", "drift", "uncertain"])
def test_prior_stroke_is_feedback_not_permission(slide_rig, monkeypatch, outcome):
    robot, env = slide_rig
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    _setup(robot)
    monkeypatch.setattr(slide_guard, "observe_slide", lambda *a, **kw: dict(status=outcome))
    assert robot.move_both(**_segment(-.25)).reached
    before = env.step_count
    assert robot.preview_both(**_segment(-.24))["predicted_reached"]
    assert robot.move_both(**_segment(-.24)).reached
    assert env.step_count > before


def test_clear_fingers_do_not_move_an_object_before_contact(slide_rig):
    robot, scene = slide_rig
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    _setup(robot)
    robot.protect("panel", [.2, -.18, .785], [.64, .04, .04], margin=0.)
    robot.protect("wall", [.04, -.145, .785], [.02]*3, margin=0.)
    before = scene.step_count
    assert robot.preview_both(**_segment(-.25))["feasible"]
    assert robot.move_both(**_segment(-.25)).reached
    assert scene.step_count > before
    primitives = robot._backend.toolkit._primitives
    assert "panel" not in primitives._slides
    # Longer travel contacts the edge and would drive the opposite end into the wall.
    before = scene.step_count
    blocked = robot.preview_both(**_segment(-.19))
    assert not blocked["feasible"] and "wall" in blocked["reason"]
    assert not robot.move_both(**_segment(-.19)).steps_used and scene.step_count == before
    robot.unprotect("wall")
    assert robot.move_both(**_segment(-.19)).reached
    assert .015 < primitives._slides["panel"].delta[1] < .034
