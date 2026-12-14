"""A verified axial fit can retain its original entrance or show two current contacts."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired
from GCWM.contact import InsertionCorridor, InsertionPath
from GCWM.contact_evidence import ContactWitness, SeatedContacts
from GCWM.hosts import robodojo_kinematics as kin, robodojo_sight as sight
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import native, world  # noqa: F401


def _check(robot, arm, purpose, points):
    step, camera = robot.state().step, "cam_head"
    robot._backend.toolkit.state.on_delivery([dict(step=step, images={camera: None})])()
    edges = {name: robot.project(point, camera) for name, point in points.items()}
    return robot.contact_check(arm, purpose, step=step, camera=camera, edges=edges)["status"]


def _guided(world, tmp_path, arm):
    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    sign = 1 if arm == "right" else -1
    assert robot.move_to([sign * .21, -.15, .93], arm=arm, pitch=90, gripper=robot.CLOSE).reached
    axis = np.array([-sign * .32, .94742, 0.])
    axis /= np.linalg.norm(axis)
    entry = robot.state().arm(arm).tcp_pos + axis * .034
    args = dict(target=entry, direction=axis, depth=.068, tip_offset=axis * .028, arm=arm)
    assert robot.insert(**args, preview=True)["feasible"]
    assert _check(robot, arm, "insert", dict(edge=entry)) == "ready"
    assert robot.insert(**args)["reached"]
    return robot, args, dict(front=entry + axis * .068, support=entry + axis * .04)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_verified_travel_accepts_local_support_for_same_fit(world, tmp_path, arm):
    robot, args, points = _guided(world, tmp_path, arm)
    longer = dict(args, depth=.077)
    assert robot.insert(**longer, preview=True)["feasible"]
    before = world[0].step_count
    with pytest.raises(ContactEvidenceRequired, match="original entrance"):
        _check(robot, arm, "insert", dict(stop=points["front"]))
    assert _check(robot, arm, "insert", points) == "ready"
    assert world[0].step_count == before
    assert robot.insert(**longer)["reached"]
    fresh = {k: point + args["direction"] * .009 for k, point in points.items()}
    assert _check(robot, arm, "release", fresh) == "ready"
    assert robot.set_gripper(arm, robot.OPEN).opening == pytest.approx(1.)


def test_local_travel_support_cannot_survive_leaving_and_returning(world, tmp_path):
    robot, args, points = _guided(world, tmp_path, "right")
    original = robot.state().right.tcp_pos
    assert robot.move_to(np.add(original, [0., 0., .011]), path="line").reached
    assert _check(robot, "right", "insert", dict(original=args["target"])) == "ready"
    assert robot.move_to(original, path="line").reached
    before = world[0].step_count
    with pytest.raises(ContactEvidenceRequired, match="original entrance"):
        _check(robot, "right", "release", points)
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert world[0].step_count == before
    assert _check(robot, "right", "release", dict(original=args["target"])) == "ready"


def test_bad_local_recheck_cancels_release_but_original_entrance_still_works(world, tmp_path):
    robot, args, points = _guided(world, tmp_path, "left")
    assert _check(robot, "left", "release", points) == "ready"
    before = world[0].step_count
    with pytest.raises(ContactEvidenceRequired, match="separate support"):
        _check(robot, "left", "release", dict(stop=points["front"]))
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("left", robot.OPEN)
    assert world[0].step_count == before
    assert _check(robot, "left", "release", dict(original=args["target"])) == "ready"
    assert robot.set_gripper("left", robot.OPEN).opening == pytest.approx(1.)


def _contact_case(depth=.24):
    # Angled horizontal travel, with a lateral and vertical TCP-to-tip offset.
    entry = np.array([.02, -.113, .794])
    axis = np.array([.198, .9802, 0.])
    axis /= np.linalg.norm(axis)
    offset = np.array([.032, .021, -.039])
    rotation = kin.orientation(53., -12., 0.)
    tip = entry + depth * axis
    wrist = SimpleNamespace(tcp_pos=tip - offset, gripper=.401, eef_quat=kin.quat_wxyz(rotation))
    path = InsertionPath(entry, axis, rotation.T @ offset, depth, .004)
    seat = SeatedContacts.capture((), path, wrist, wrist, None, registered=False)
    view = sight.head_view()
    support = tip - (offset @ axis) * axis
    marks = dict(front=view.project(tip)[:2], base=view.project(support)[:2])
    witness = ContactWitness(4, (), dict.fromkeys(marks, view), marks)
    return seat, path, wrist, witness


@pytest.mark.parametrize("bad", ["shallow", "slip", "wrist", "turn", "gap", "second_pair",
                                 "support", "copy", "two_views", "registered"])
def test_local_support_requires_two_independent_current_points(bad):
    seat, path, wrist, proof = _contact_case(.042 if bad == "shallow" else .24)
    if bad != "shallow":
        assert seat.check(proof, (), wrist, None) is None
    if bad == "slip":
        seat.needs_tip = True
    elif bad == "wrist":
        wrist.tcp_pos += [.001, .007, .001]
    elif bad == "turn":
        wrist.eef_quat = kin.quat_wxyz(kin.orientation(53., -12., 2.))
    elif bad == "gap":
        wrist.gripper += .08
    elif bad == "second_pair":
        seat.labels = ("front", "base")
        seat.entries += ((path.entry + [.02, 0., 0.], path.tolerance),)
    elif bad == "support":
        proof.marks["base"] = np.add(proof.marks["base"], [25., 25.])
    elif bad == "copy":
        proof.marks["base"] = proof.marks["front"]
    elif bad == "two_views":
        view = sight.wrist_view([*wrist.tcp_pos, *wrist.eef_quat])
        proof.views["base"] = view
        proof.marks["base"] = view.project(path.entry + path.depth * path.axis)[:2]
    elif bad == "registered":
        seat = SeatedContacts.capture((), path, wrist, wrist, None, registered=True)
    assert seat.check(proof, seat.labels, wrist, None)


@pytest.mark.parametrize("changed", ["axis", "entry", "local_tip", "tolerance"])
def test_changed_fit_cannot_reuse_local_travel_witness(changed):
    seat, path, wrist, proof = _contact_case()
    def check(p):
        return proof.check_entries(InsertionCorridor(p), (), seat=seat, wrist=wrist)
    assert check(path) is None
    value = getattr(path, changed)
    assert check(replace(path, **{changed: value + (.001 if changed == "tolerance" else [.005, 0., 0.])}))
