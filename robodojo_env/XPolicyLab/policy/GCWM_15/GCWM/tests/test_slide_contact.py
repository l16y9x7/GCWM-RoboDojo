"""Resolve pushes and withdrawals from finger motion, not a command spelling."""

import pytest

from GCWM.hosts import slide_guard

from . import test_slide_motion

slide_rig = test_slide_motion.slide_rig


def _command(arm, point, gripper=0):
    other = "left" if arm == "right" else "right"
    return {arm: dict(xyz=point, path="line", gripper=gripper), other: dict(hold=True),
            "contact": dict(arm=arm, obstacle="part", body="gripper", start=0)}


def _blocked(robot, scene, arm, command, reason):
    before = scene.step_count
    preview = robot.preview_both(**command)
    assert not preview["feasible"] and reason in preview["reason"]
    assert not robot.preview_routes([[command]])["routes"][0]["feasible"]
    assert robot.move_both(**command).steps_used == 0
    assert robot.move_to(**command[arm], arm=arm, contact=command["contact"]).steps_used == 0
    assert scene.step_count == before


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("opening", [0, -1])
def test_open_jaws_back_off_between_stationary_guards(slide_rig, arm, opening):
    robot, env = slide_rig
    x = .18 if arm == "right" else -.18
    assert robot.move_to([x, .06, .92], arm=arm, pitch=0, yaw=0, roll=0).reached
    robot.protect("part", [x, .06, .89], [.036, .036, .21], margin=.001)
    robot.protect("base", [x, .06, .79], [.16, .14, .04], margin=.001)
    cmd = _command(arm, [x, -.045, .92], gripper=opening)
    before = env.step_count
    assert robot.preview_both(**cmd)["predicted_reached"]
    route = robot.preview_routes([[cmd]])["routes"][0]
    assert route["feasible"] and not route.get("slide_segments")
    assert env.step_count == before
    assert robot.move_both(**cmd).reached
    assert robot.scene()["obstacles"]["part"]["center"] == pytest.approx([x, .06, .89])


def test_open_jaw_exit_cannot_push_sideways_or_cross_an_obstacle(slide_rig):
    robot, env = slide_rig
    assert robot.move_to([.18, .06, .92], arm="right", pitch=0, yaw=0, roll=0).reached
    robot.protect("part", [.18, .06, .89], [.036, .036, .21], margin=.001)
    robot.protect("base", [.18, .06, .79], [.16, .14, .04], margin=.001)
    _blocked(robot, env, "right", _command("right", [.24, .06, .92]), "base")
    robot.protect("stop", [.23, -.01, .92], [.015, .012, .035], margin=.001)
    cmd = _command("right", [.18, -.045, .92])
    before = env.step_count
    assert not robot.preview_both(**cmd)["feasible"]
    assert robot.move_both(**cmd).steps_used == 0 and env.step_count == before


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("direction", [1, -1])
def test_inside_finger_cannot_cross_a_narrow_part_as_a_retreat(slide_rig, arm, direction):
    robot, scene = slide_rig
    x, y, z = (.25 if arm == "right" else -.25), -.18, .788
    assert robot.move_to([x, y, z], arm=arm, pitch=90, yaw=0, roll=0).reached
    # Full gap 88 mm. A 10 mm strip touches the inside face of one finger.
    # The TCP is beyond the strip, but the working finger pushes toward it.
    center = x - direction * .039
    robot.protect("part", [center, y, .775], [.01, .14, .02], margin=0)
    robot.protect("wall", [center + direction * .018, y + .055, .785], [.01, .01, .04], margin=0)
    for distance in (.012, .020, .060):
        cmd = _command(arm, [x + direction * distance, y, z])
        _blocked(robot, scene, arm, cmd, "wall")
    back = _command(arm, [x - direction * .020, y, z])
    assert robot.preview_both(**back)["predicted_reached"]
    assert robot.move_both(**back).reached


@pytest.mark.parametrize("direction", [1, -1])
def test_repeat_open_and_small_height_change_cannot_hide_a_slide(slide_rig, direction, monkeypatch):
    robot, scene = slide_rig
    monkeypatch.setattr(slide_guard, "observe_slide", lambda *a, **kw: dict(
        status="drift", measured_xy=[.008, .014], yaw_deg=7.))
    assert robot.move_to([.25, -.18, .795], arm="right", pitch=90, yaw=0, roll=0).reached
    robot.protect("part", [.297, -.18 + direction * .034, .785], [.04] * 3, margin=0)
    robot.protect("wall", [.297, -.18 + direction * .067, .785], [.04, .01, .04], margin=0)

    def move(distance, dz=0., grip=robot.KEEP):
        return _command("right", [.25, -.18 + direction * distance, .795 + dz], grip)

    for distance, reason in ((.015, "wall"), (.065, "not verified")):
        for dz, grip in ((0., robot.KEEP), (0., robot.OPEN), (.003, robot.KEEP), (-.003, robot.KEEP)):
            _blocked(robot, scene, "right", move(distance, dz, grip), reason)
        if reason == "wall":
            robot.unprotect("wall")
            assert robot.move_both(**move(.015, grip=robot.OPEN)).reached
            assert scene.grip["right"] == pytest.approx(1.)
    # A true lift with a minor lateral offset does not request a second slide.
    assert robot.move_both(**move(.014, .06)).reached


@pytest.mark.parametrize("direction", [1, -1])
def test_short_retreat_preserves_unverified_slide_until_clear(slide_rig, direction, monkeypatch):
    robot, scene = slide_rig
    monkeypatch.setattr(slide_guard, "observe_slide", lambda *a, **kw: dict(
        status="stalled", measured_xy=[0., 0.], yaw_deg=0.))
    assert robot.move_to([.25, -.18, .795], arm="right", pitch=90, yaw=0, roll=0).reached
    robot.protect("part", [.297, -.18 + direction * .034, .785], [.04] * 3, margin=0)

    def move(distance):
        return _command("right", [.25, -.18 + direction * distance, .795])

    assert robot.move_both(**move(.015)).reached
    # The object stalled. Moving out is permitted in
    # several steps, but reversing after a partial departure is not a new trial.
    steps = [move(.010), move(0.), move(-.020)]
    assert robot.preview_routes([steps])["routes"][0]["predicted_reached"]
    assert not robot.preview_routes([[steps[0], move(.015)]])["routes"][0]["feasible"]
    for step in steps[:2]:
        assert robot.move_both(**step).reached
        _blocked(robot, scene, "right", move(.015), "not verified")
    assert robot.move_both(**steps[-1]).reached
    assert robot.move_both(**move(-.035)).reached
    assert robot.move_both(**move(-.045)).reached
    _blocked(robot, scene, "right", move(-.030), "clear of the box")


def _closed_contact(slide_rig, arm, direction, offset=.035):
    robot, scene = slide_rig
    scene.grip[arm] = 0.
    x, y, z = (.22 if arm == "right" else -.22), -.18, .814
    assert robot.move_to([x, y, z], arm=arm, pitch=90, yaw=0, roll=0).reached
    assert scene.grip[arm] == 0.
    robot.protect("part", [x, y - direction * offset, .798], [.13, .12, .066], margin=.002)

    def move(distance, dz=0.):
        return _command(arm, [x, y + direction * distance, z + dz])

    return move


@pytest.mark.parametrize("arm,direction", [("left", -1), ("right", 1)])
def test_inner_pull_trial_is_optional_and_stall_is_protected(slide_rig, arm, direction, monkeypatch):
    robot, scene = slide_rig
    move = _closed_contact(slide_rig, arm, direction)
    preview = robot.preview_both(**move(.04))
    assert preview["predicted_reached"] and "slide_advice" in preview
    route = robot.preview_routes([[move(.015), move(.030)]])["routes"][0]
    assert route["predicted_reached"] and route["slide_segments"] == [0, 1]
    monkeypatch.setattr(slide_guard, "observe_slide", lambda *a, **kw: dict(
        status="stalled", measured_xy=[0., 0.], yaw_deg=0.))
    assert robot.move_both(**move(.015)).reached
    assert robot._ledger.records[-1].summary["slide"]["status"] == "stalled"
    _blocked(robot, scene, arm, move(.030), "not verified")
    # Retrace the trial without crossing its origin or authorizing a retry.
    assert robot.move_both(**move(.008)).reached
    _blocked(robot, scene, arm, move(.015), "not verified")
    _blocked(robot, scene, arm, move(-.010), "not verified")
    assert robot.move_both(**move(0.)).reached
    assert robot.move_both(**move(0., .07)).reached


def test_verified_inner_pull_can_continue(slide_rig, monkeypatch):
    robot, scene = slide_rig
    move = _closed_contact(slide_rig, "right", 1)
    monkeypatch.setattr(slide_guard, "observe_slide", lambda a, b, box, delta, **kw:
                        dict(status="followed", measured_xy=delta, yaw_deg=0.))
    for distance in (.015, .130):
        assert robot.move_both(**move(distance)).reached
        assert robot._ledger.records[-1].summary["slide"]["status"] == "followed"
    # Reversing the full stroke may contact the opposite wall. Classify it
    # as a new stroke to sweep, not a withdrawal or a mandatory trial.
    reverse = robot.preview_routes([[move(.015)]])["routes"][0]
    assert reverse["slide_segments"] == [0] and "slide_advice" in reverse
    robot.protect("wall", [.27, -.19, .798], [.02, .012, .04], margin=0)
    _blocked(robot, scene, "right", move(.015), "wall")


def test_closed_outer_edge_withdrawal_needs_no_trial(slide_rig):
    robot, _ = slide_rig
    move = _closed_contact(slide_rig, "left", 1, offset=.068)
    assert robot.move_both(**move(.040)).reached
    assert "slide" not in robot._ledger.records[-1].summary
