"""Insertion evidence and ordinary route previews use the same live corridor."""

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_native as native
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import (  # noqa: F401
    _insertion_views, _witness_insert, paired_insert, world,
)


def _pose(xyz):
    return {"left": {"hold": True}, "right": {"xyz": xyz.tolist(), "path": "line"}}


def _register(world, tmp_path):
    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    assert robot.move_to([.25, -.15, .93], pitch=90, gripper=robot.CLOSE).reached
    tcp = np.array(robot.state().right.tcp_pos)
    entry = tcp - [0, 0, .02]
    args = dict(target=entry, depth=.012, direction=[0, 0, -1], tip_offset=[0, 0, -.01])
    assert robot.insert(**args, preview=True)["feasible"]
    return robot, scene, tcp, entry


def test_ordinary_advance_requires_current_contact_in_previews(world, tmp_path):
    robot, scene, tcp, entry = _register(world, tmp_path)
    inward = _pose(tcp - [0, 0, .018])
    retreat = _pose(tcp + [0, 0, .016])
    start = scene.step_count
    direct = robot.preview_both(**inward)
    candidates = robot.preview_routes([[inward], [retreat]])
    for check in (direct, candidates["routes"][0]):
        assert check["geometry_feasible"] and not check["insert_ready"]
        assert not check["feasible"] and not check["predicted_reached"]
        assert "contact_check" in check["reason"]
    assert candidates["selected_index"] == 1 and candidates["next_move"] == retreat
    with pytest.raises(ContactEvidenceRequired):
        robot.move_both(**inward)
    _witness_insert(robot, {"edge": entry})
    assert robot.preview_both(**inward)["feasible"]
    assert robot.preview_routes([[inward]])["selected_index"] == 0
    assert scene.step_count == start
    assert robot.move_both(**inward).reached


def test_later_stroke_checks_projected_endpoint_without_spending_current_evidence(world, tmp_path):
    robot, scene, tcp, entry = _register(world, tmp_path)
    _witness_insert(robot, {"edge": entry})
    start = scene.step_count
    inward = _pose(tcp - [0, 0, .018])
    sideways = _pose(tcp + [.035, 0, 0])
    # The last segment runs parallel to the hole, but outside the registered cylinder.
    clear = _pose(tcp + [.035, 0, -.018])
    check = robot.preview_routes([[_pose(tcp + [0, 0, .016]), inward], [sideways, clear]])
    assert check["selected_index"] == 1, check
    assert check["routes"][0]["failed_segment"] == 1
    assert "new endpoint" in check["routes"][0]["reason"]
    assert "_segment_starts" not in str(check)
    assert robot.preview_both(**inward)["feasible"]
    assert scene.step_count == start


def test_registered_pairs_require_insert_before_contact_retry(paired_insert):
    robot, _, scene, tips, entries, args = paired_insert
    marks = _insertion_views(robot, tips, entries)
    assert robot.insert(**args, paired_views=marks, preview=True)["feasible"]
    start = scene.step_count
    tcp = np.array(robot.state().right.tcp_pos)
    inward = _pose(tcp - [0, 0, .030])
    for ready in (False, True):
        if ready:
            _witness_insert(robot, entries)
        preview = robot.preview_both(**inward)
        assert not preview["feasible"] and "robo.insert" in preview["reason"]
        assert robot.preview_routes([[inward]])["next_move"] is None
        with pytest.raises(ValueError, match="robo.insert"):
            robot.move_to(**inward["right"])
    assert scene.step_count == start
    assert robot.insert(**args, paired_views=marks)["reached"]


def test_shallow_insert_reports_deeper_finger_risk_without_authorizing_contact(world, tmp_path):
    robot, env, tcp, _ = _register(world, tmp_path)
    start = env.step_count
    args = dict(target=tcp - [0, 0, .065], direction=[0, 0, -1], tip_offset=[0, 0, -.045])
    robot.payload_world("right", tcp, [.02, .02, .01], 0)
    robot.protect("edge", tcp - [0, 0, .070], [.09, .09, .01], margin=0)
    short = robot.insert(**args, depth=.005, preview=True)
    assert short["feasible"] and short["predicted_reached"] and short["steps_used"] == 0
    warning = short["deeper_stroke_warning"]
    assert warning["obstacle"] == "edge"
    assert warning["projected_finger_overlap_depth_mm"] == pytest.approx(30.5, abs=.1)
    assert robot.insert(**args, depth=.025, preview=True)["feasible"]
    blocked = robot.insert(**args, depth=.036, preview=True)
    assert not blocked["feasible"] and blocked["collision"]["hand_section"] == "finger_tip"
    assert "deeper_stroke_warning" not in blocked
    with pytest.raises(ContactEvidenceRequired):
        robot.insert(**args, depth=.005)
    assert env.step_count == start


@pytest.mark.parametrize("arm", kin.ARMS)
@pytest.mark.parametrize("tilted", [False, True])
def test_finger_overlap_uses_world_axis_and_registered_bounds(arm, tilted):
    q = [.3, 1.2, .5, -.6, .35, .7] if tilted else [0.] * 6
    pose = kin.fk(arm, q)
    axis = pose[:3, 0]
    span = (.38, 0.)
    centers, half = kin._hand_boxes(span, joint_feedback=True)
    boxes = centers[4:], half[4:]
    # Only the remeasured position intersects the moving fingers.
    center = pose[:3, :3] @ centers[-1] + pose[:3, 3] + .05 * axis
    wall = dict(center=center + pose[:3, 1], size=[.006] * 3, margin=.001)
    scene = dict(obstacles={"rim": wall}, payloads={arm: {}})

    def probe(initial=-.02, lead=.06):
        return kin.deeper_finger_overlap(arm, q, span, scene, axis, initial, .005, lead, joint_feedback=True)

    assert probe() is None
    wall["recheck_offset"] = -pose[:3, 1]
    result = probe()
    assert result["obstacle"] == "rim"
    travel = result["projected_finger_overlap_depth_mm"] / 1000 + .02
    for delta in [-.00005, .00005]:
        moved = pose.copy()
        moved[:3, 3] += axis * (travel + delta)
        gap = kin._box_gaps(moved, boxes, np.eye(4), (center[None], np.full((1, 3), .004)))
        assert bool(gap.min() < 0) == (delta > 0)
    assert probe(initial=.001) is None
    assert probe(lead=.006) is None
    scene["payloads"].clear()
    assert probe() is None


def test_observer_accepts_both_landmark_forms(world, tmp_path):
    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    tip = np.array([-.18, 0., .85])
    surface = tip + [.001, 0., -.035]
    pair = (tip + [.015, 0, 0], surface + [.015, 0, 0])
    def preview(extra):
        return robot.contact_view("left", tip, surface, also_frame=extra)
    flat = preview(list(pair))
    assert flat["feasible"]
    assert preview([pair]) == flat == preview(np.array([pair]))
    assert preview([pair, tip]) == preview([*pair, tip])
    assert preview([pair, pair]) == preview([*pair, *pair])
    for invalid in ([tip, pair], [[tip, tip, tip]], [(tip, [1, 2])], [(tip, [1, 2, np.nan])]):
        with pytest.raises(ValueError):
            preview(invalid)
    assert scene.step_count == 0
