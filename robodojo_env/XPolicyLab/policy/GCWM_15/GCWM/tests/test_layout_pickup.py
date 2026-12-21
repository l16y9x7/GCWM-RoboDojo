"""An unexecuted pickup must never change the scene or erase a sweep blocker."""
from copy import deepcopy

import numpy as np
import pytest

from GCWM.hosts import robodojo_native as native
from GCWM._backend import ToolError
from GCWM.hosts.layout_geometry import attach_pickup, shifted_scene
from GCWM.hosts.robodojo_kinematics import orientation
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import Scene, Segmenter


def step(x, y, z, **kw):
    return dict(left=dict(hold=True), right=dict(xyz=[x,y,z], **kw))


@pytest.fixture
def transfer(tmp_path):
    env = Scene([])
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(env, Segmenter(env), tmp_path)))
    robot.protect("support", [.04, .04, .79], [.1, .08, .05], .001)
    robot.protect("part", [.23, .04, .79], [.04, .04, .05], .001)
    steps = [step(.23, -.09, .92, pitch=90, yaw=0), step(.04, .04, .93)]
    pickup = dict(name="part", xyz=[.23, .04, .79], gap_mm=40)
    robot._ledger.set_context(cell=2)
    return robot, env, steps, pickup


def test_source_is_a_sweep_blocker_but_never_a_second_static_part(transfer):
    robot, env, steps, pickup = transfer
    robot.protect("support", [.20, -.07, .79], [.1, .08, .05], .001)
    steps[-1] = step(.20, -.07, .85)
    original = deepcopy((robot.scene(), steps, pickup))
    report = robot.preview_layouts("support", steps, [[.03, .11]], pickup=pickup)
    base, moved = report["layouts"]
    assert moved["sweep"]["blockers"] == ["part"] and moved["route"]["predicted_reached"], report
    assert base["route"]["predicted_reached"] and report["passing_indices"] == [0]
    assert report["coverage"]["other_obstacles"] == ["part"]
    assert report["coverage"]["carry_obstacles"] == []
    assert report["coverage"]["payload_arms"] == ["right"]
    assert not report["coverage"]["pickup_verified"] and not report["relocation_verified"]
    assert (robot.scene(), steps, pickup) == original and env.step_count == 0
    assert robot._ledger.preview_search.checked == 2
    assert robot._ledger.preview_search.feasible_route is None
    assert not robot.preview_history()
    assert not robot._loaded_arms()


def test_pickup_box_tracks_orientation_offset_and_padding():
    box = dict(center=[.13, .08, .8], size=[.1, .07, .03], margin=.002)
    scene = dict(obstacles={"base": dict(box, center=[-.16,.08,.8]), "part": box}, payloads={})
    trial, _ = shifted_scene(scene, "base", [0., -.1])
    rotation = orientation(90, 27, -13)
    tcp = [.09, .076, .803]
    attach_pickup(trial, dict(name="part", arm="left", xyz=tcp), rotation)
    load = trial["payloads"]["left"]
    assert "part" in scene["obstacles"] and "part" not in trial["obstacles"]
    assert rotation @ load["offset"] + tcp == pytest.approx(box["center"])
    assert load["margin"] == box["margin"] and scene["payloads"] == {}
    corners = np.array(list(np.ndindex(2, 2, 2))) - .5
    local = (corners * box["size"]) @ rotation
    # All eight corners must be preserved, not just their local bounding box.
    assert (corners * load["size"]) @ np.transpose(load["axes"]) == pytest.approx(local)
    assert np.linalg.det(load["axes"]) == pytest.approx(1.)


@pytest.mark.parametrize("shifts", [[], [[0., -.05]]])
def test_exit_collision_with_payload_is_checked_before_transport(transfer, shifts):
    robot, env, steps, pickup = transfer
    robot.protect("part", [.23, .04, .80], [.04,.04,.18], .001)
    pickup["xyz"][2] = .86
    robot.protect("stop", [.23,-.09,.8], [.03,.03,.04], .001)
    before = robot.scene()
    report = robot.preview_layouts("support", steps, shifts_xy=shifts, arm="right", pickup=pickup)
    assert len(report["layouts"]) == 1 + len(shifts)
    assert report["coverage"]["pickup"] == "part" and not report["coverage"]["pickup_verified"]
    assert not report["passing_indices"]
    for item in report["layouts"]:
        route = item["route"]
        assert route["failed_segment"] == 0 and route["collision"]["body"] == "payload"
        assert route["collision"]["obstacle"] == "stop"
    assert robot.scene() == before and env.step_count == 0


def test_dual_load_turn_guard_remains_active(transfer):
    robot, _, steps, pickup = transfer
    robot._supporting.add("left")
    steps[1]["right"].update(pitch=90, yaw=75)
    report = robot.preview_layouts("support", steps, [[0., -.05]], pickup=pickup)
    assert all("Both hands carry" in row["route"]["reason"] for row in report["layouts"])
    assert robot._supporting == {"left"}


def test_lite_layout_allows_hypothetical_pickup_after_slip(transfer):
    robot, env, steps, pickup = transfer
    robot._lite_mode = True
    steps[-1] = step(.20, -.07, .85)
    robot._slipped_grasps.add("right")
    result = robot.preview_layouts("support", steps, [[.03, .11]], pickup=pickup)
    assert result["layouts"][0]["route"]["predicted_reached"], result["layouts"][0]
    assert "right" in robot._slipped_grasps and env.step_count == 0


def test_never_replace_live_payload_or_known_hold(transfer):
    robot, env, steps, pickup = transfer
    robot._supporting.add("right")
    with pytest.raises(ToolError, match="occupied"):
        robot.preview_layouts("support", steps, pickup=pickup)
    robot._supporting.clear()
    robot.payload("right", [.07]*3)
    before = robot.scene()
    with pytest.raises(ValueError, match="already has a payload"):
        robot.preview_layouts("support", steps, pickup=pickup)
    assert robot.scene() == before and env.step_count == 0


@pytest.mark.parametrize("change", [
    dict(name="support"), dict(name="unknown"), dict(xyz=[-.28,.02,.78]), dict(xyz=[.1,.1]),
    dict(gap_mm=0), dict(gap_mm=100), dict(gap_mm=True), dict(size=[1,2,3]),
])
def test_invalid_pickup_does_not_use_search_budget(transfer, change):
    robot, _, steps, pickup = transfer
    with pytest.raises(ValueError):
        robot.preview_layouts("support", steps, pickup={**pickup, **change})
    assert robot._ledger.preview_search.checked == 0


def test_exit_requires_separate_pose_and_consistent_hand(transfer):
    robot, _, steps, pickup = transfer
    with pytest.raises(ValueError, match="fixed pickup exit"):
        robot.preview_layouts("support", steps, last_n=2, pickup=pickup)
    with pytest.raises(ValueError, match="carry the part"):
        robot.preview_layouts("support", [steps[0],dict(left=steps[1]["right"],right=dict(hold=True))], pickup=pickup)
    steps[0]["right"].pop("yaw")
    with pytest.raises(ValueError, match="pitch and yaw"):
        robot.preview_layouts("support", steps, pickup=pickup)


def test_no_mid_carry_open_or_contact_with_former_source(transfer):
    robot, _, steps, pickup = transfer
    steps[-1]["right"].update(gripper=robot.OPEN)
    with pytest.raises(ValueError, match="gripper"):
        robot.preview_layouts("support", steps, pickup=pickup)
    steps[-1]["right"].pop("gripper")
    steps[-1]["contact"] = dict(arm="right", obstacle="part", body="gripper", start=.7)
    with pytest.raises(ValueError, match="static contact"):
        robot.preview_layouts("support", steps, pickup=pickup)
