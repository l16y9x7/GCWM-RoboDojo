"""Keep handoff previews consistent with the next authorised transfer stage."""

import pytest

from GCWM.hosts import robodojo_native as native
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import Scene, Segmenter


@pytest.fixture
def pair(tmp_path):
    scene = Scene([])
    scene.grip["left"] = .3
    host = native.NativeToolkit(scene, Segmenter(scene), tmp_path)
    return RobodojoOfficialColourRobot(native.NativeBackend(host)), scene


def test_preview_before_grasp_keeps_geometry_only_planning(pair):
    robot, scene = pair
    check = robot.transfer("left", "release", preview=True)
    assert check["feasible"] and "Close the receiver" in check["prerequisite"]
    pose = dict(xyz=[-.25, -.15, .90], pitch=90, path="joint")
    check = robot.transfer("left", "withdraw", pose, preview=True)
    assert check["feasible"] and "Release the giver" in check["prerequisite"]
    with pytest.raises(ValueError, match="fresh transfer close"):
        robot.transfer("left", "release", evidence="contact", confirmed=True)
    assert scene.step_count == 0


@pytest.mark.parametrize("when", ["no_marker", "same_cell", "stale"])
def test_lite_transfer_is_independent_of_handoff_permission(pair, when):
    robot, scene = pair
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    robot._ledger.set_context(cell=3)
    robot._precision_release_arms.add("left")
    if when != "no_marker":
        assert robot.transfer("left", "close").reached
    if when == "stale":
        robot.wait(1)
    before = scene.step_count
    release = robot.transfer("left", "release", preview=True)
    assert release["feasible"] and "prerequisite" not in release
    assert scene.step_count == before
    assert robot.transfer("left", "release").reached
    assert scene.step_count > before
    robot.wait(1)
    pose = dict(xyz=[-.25, -.15, .90], pitch=90, path="joint")
    assert robot.transfer("left", "withdraw", pose, preview=True)["feasible"]
    assert robot.transfer("left", "withdraw", pose).reached
    assert robot._ledger.motion_pause is None


def test_lite_projection_can_cross_a_grip_change_without_asserting_support(pair):
    robot, scene = pair
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    robot._precision_release_arms.add("left")
    idle = dict(hold=True)
    waypoint = dict(left=dict(xyz=[-.25, -.15, .90], pitch=90, path="joint"), right=idle)
    for command in (robot.CLOSE, robot.OPEN):
        grip = dict(left=dict(gripper=command), right=idle)
        result = robot.preview_routes([[grip, waypoint]])
        assert result["selected_index"] == 0 and result["routes"][0]["geometry_only"]
        assert result["next_move"] == grip
    assert not scene.step_count


def test_receiver_wrist_motion_expires_close_before_release_preview(pair):
    robot, scene = pair
    assert robot.transfer("left", "close").reached
    right = robot.state().right
    assert robot.move_to(right.tcp_pos, arm="right", roll=right.roll + 10.).reached
    robot._ledger.set_context(cell=3)
    before = scene.step_count
    check = robot.transfer("left", "release", preview=True)
    assert not check["feasible"] and not check["predicted_reached"]
    assert "fresh transfer close" in check["reason"]
    search = robot._ledger.preview_search
    assert search.checked == 1 and search.feasible_skill is None
    assert search.last_failure["reason"] == check["reason"]
    with pytest.raises(ValueError, match="fresh transfer close"):
        robot.transfer("left", "release", evidence="receiver contact", confirmed=True)
    assert scene.step_count == before
    robot._ledger.set_context(cell=4)
    assert robot.transfer("left", "close").reached
    robot._ledger.set_context(cell=5)
    assert robot.transfer("left", "release", preview=True)["feasible"]
    with pytest.raises(ValueError, match="confirmed"):
        robot.transfer("left", "release", evidence="receiver contact")
    robot._ledger.set_context(cell=6)
    assert robot.transfer("left", "release", evidence="receiver contact", confirmed=True).reached


def test_close_record_checks_giver_and_measured_span_in_preview(pair):
    robot, scene = pair
    assert robot.transfer("left", "close").reached
    before = scene.step_count
    wrong = robot.transfer("right", "release", preview=True)
    assert not wrong["feasible"] and "fresh transfer close" in wrong["reason"]
    narrow = robot.transfer("left", "release", opening=.2, preview=True)
    assert not narrow["feasible"] and "widen" in narrow["reason"]
    assert robot.transfer("left", "release", preview=True)["predicted_reached"]
    assert scene.step_count == before


def test_withdraw_preview_rejects_intervening_motion(pair):
    robot, scene = pair
    assert robot.transfer("left", "close").reached
    assert robot.transfer("left", "release", evidence="receiver contact", confirmed=True).reached
    pose = dict(xyz=[-.25, -.15, .90], pitch=90, path="joint")
    assert robot.transfer("left", "withdraw", pose, preview=True)["feasible"]
    robot.wait(1)
    before = scene.step_count
    stale = robot.transfer("left", "withdraw", pose, preview=True)
    assert not stale["feasible"] and "retention" in stale["reason"]
    with pytest.raises(ValueError, match="retention"):
        robot.transfer("left", "withdraw", pose)
    assert scene.step_count == before
