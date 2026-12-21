# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboDojo as its own evaluation shows it: the colour-only tools, the toolkit over a bare
environment, and the bridge to XPolicyLab's evaluation client."""

from __future__ import annotations

import importlib.util
import json
import math
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired, EpisodeFinished, GraspEvidenceRequired
from GCWM.arms import ArmToolkit
from GCWM.gripper import joint_gap_mm
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_native as native
from GCWM.hosts import robodojo_sight as sight
from GCWM.hosts import robodojo_tools as tools
from GCWM.hosts import xpolicylab_bridge as xb
from GCWM.hosts.sam3_local import RemoteSam3, Segmented
from GCWM.prompt import api_reference, knowledge_text
from GCWM.robodojo import ObjectPose, RobodojoRobot
from GCWM.robodojo_xpl_rgb import ObjectSight, RobodojoOfficialColourRobot, SeenPoint
from GCWM.robots import get_adapter


def _sibling(name: str):
    """Another test module of this directory (the tests are imported one by one)."""

    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_scenes = _sibling("test_robodojo_sight")
HOME, render = _scenes.HOME, _scenes.render

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
CUBE = {"center": (0.25, 0.05), "size": (0.035, 0.035, 0.035), "yaw": 30}
BOWL = {"center": (-0.20, 0.02), "radius": 0.03, "top_radius": 0.058, "height": 0.05}
NAMES = {"the cube": 0, "the bowl": 1}


def _ee_pose(arm: str, q: list[float]) -> list[float]:
    pose = kin.fk(arm, q)
    return [*(float(v) for v in pose[:3, 3]), *(float(v) for v in kin.quat_wxyz(pose[:3, :3]))]


class Scene:
    """Two arms and some shapes on the table, as RoboDojo's evaluation client shows them: three
    colour images and the state.  The images carry no picture, only which camera they are (the
    segmenter below is given the shapes instead)."""

    def __init__(self, shapes: list[dict[str, Any]], step_limit: int = 500) -> None:
        self.shapes = shapes
        self.joints = {arm: [0.0] * 6 for arm in kin.ARMS}
        self.grip = {arm: 1.0 for arm in kin.ARMS}
        self.step_count, self.step_limit = 0, step_limit
        self.blind: set[str] = set()

    def state(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm in kin.ARMS:
            out[f"{arm}_arm_joint_state"] = list(self.joints[arm])
            out[f"{arm}_ee_joint_state"] = [self.grip[arm]]
            out[f"{arm}_ee_pose"] = _ee_pose(arm, self.joints[arm])
        return out

    def view(self, camera: str) -> sight.View:
        state = self.state()
        if camera == "cam_head":
            return sight.head_view()
        return sight.wrist_view(state["left_ee_pose" if "left" in camera else "right_ee_pose"])

    def get_obs(self) -> dict[str, Any]:
        vision = {}
        for index, camera in enumerate(CAMERAS):
            color = np.zeros((480, 640, 3), dtype=np.uint8)
            color[..., 0] = index  # which camera this is, for the segmenter
            color[..., 1] = self.step_count % 251
            vision[camera] = {"color": color, "shape": [480, 640, 3]}
        return {"state": self.state(), "vision": vision, "instruction": "put the cube in the bowl"}

    def get_status(self) -> dict[str, Any]:
        return {"step": self.step_count, "step_limit": self.step_limit}

    def step(self, action: dict[str, list[float]]):
        self.step_count += 1
        for arm in kin.ARMS:
            goal = action[f"{arm}_arm_joint_state"]
            self.joints[arm] = [
                now + max(-0.2, min(0.2, g - now))
                for now, g in zip(self.joints[arm], goal, strict=True)
            ]
            want = action[f"{arm}_ee_joint_state"][0]
            self.grip[arm] += max(-0.3, min(0.3, want - self.grip[arm]))
        return self.get_obs(), 0.0, False, {"status": self.get_status()}


class Segmenter:
    """SAM3's interface over a ray-cast scene: an object by its name, or by a pixel on it."""

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        self.calls: list[tuple[str, Any]] = []

    def segment(self, image, *, text_prompt=None, point=None, min_score=0.2):
        camera = CAMERAS[int(np.asarray(image)[0, 0, 0])]
        self.calls.append((camera, text_prompt if point is None else tuple(point)))
        if camera in self.scene.blind:
            return Segmented(False)
        owner = render(self.scene.view(camera), self.scene.shapes)
        if point is not None:
            index = int(owner[int(point[0]), int(point[1])])
        else:
            index = NAMES.get(" ".join(str(text_prompt).lower().split()), -2)
        mask = owner == index
        if index == -2 or mask.sum() < 20:
            return Segmented(False)
        return Segmented(True, score=0.9, box=None, mask=mask)


@pytest.fixture
def world():
    scene = Scene([CUBE, BOWL])
    sam3 = Segmenter(scene)
    prim = native._Primitives(scene, sam3)
    return scene, sam3, prim


def _off(xyz, shape) -> float:
    return math.hypot(xyz[0] - shape["center"][0], xyz[1] - shape["center"][1])


def test_locate_measures_from_colour_images_when_there_is_no_depth(world):
    scene, sam3, prim = world
    out = tools.locate(prim, "the cube")
    assert out["found"] and out["views"] == 2 and "geometry_error" not in out
    assert "long_axis_deg" in out and "grasp_yaw" not in out
    assert _off(out["center_xyz"], CUBE) < 0.003
    assert out["height_m"] == pytest.approx(0.035, abs=0.004)
    assert "height_guess" not in out
    # the other cameras were asked for it by name and by where it should appear
    asked = {camera for camera, _ in sam3.calls}
    assert asked == set(CAMERAS)
    bowl = tools.locate(prim, "the bowl")
    assert bowl["views"] == 2
    assert _off(bowl["center_xyz"], BOWL) < 0.003
    assert bowl["length_m"] == pytest.approx(0.116, abs=0.008)


def test_a_height_two_cameras_agreed_on_is_kept_for_when_one_sees_the_object(world):
    scene, _sam3, prim = world
    first = tools.locate(prim, "the bowl")
    assert first["views"] == 2
    scene.blind = {"cam_left_wrist", "cam_right_wrist"}
    scene.step_count += 1  # a new observation
    again = tools.locate(prim, "The  bowl")
    assert again["views"] == 1 and again["height_guess"] == "its height as measured before"
    assert _off(again["center_xyz"], BOWL) < 0.004
    # something never measured with two cameras is a guess, and says so
    scene.step_count += 1
    cube = tools.locate(prim, "the cube")
    assert cube["views"] == 1 and "guess" in cube["height_guess"]
    assert "from above" not in cube["height_guess"]
    assert _off(cube["center_xyz"], CUBE) < 0.006


def test_a_pixel_is_answered_by_the_object_under_it_or_by_the_table(world):
    scene, _sam3, prim = world
    head = sight.head_view()
    owner = render(head, scene.shapes)
    rows, cols = np.nonzero(owner == 0)
    row, col = int(np.median(rows)), int(np.median(cols))
    on = tools.probe(prim, row, col)
    assert on["surface"] == "object" and on["pixel"] == [row, col]
    assert on["world_xyz"][2] > kin.TABLE_Z + 0.01
    assert _off(on["world_xyz"], CUBE) < 0.03
    # a second pixel of the same object needs no second measurement
    before = len(_sam3.calls)
    again = tools.probe(prim, row + 1, col + 1)
    assert again["surface"] == "object" and len(_sam3.calls) == before
    # the table answers with the point of its top the pixel shows
    table = tools.probe(prim, 300, 320)
    xy, _ok = head.on_plane(np.array([300]), np.array([320]), kin.TABLE_Z)
    assert table["surface"] == "table"
    assert table["world_xyz"] == pytest.approx([xy[0, 0], xy[0, 1], kin.TABLE_Z], abs=1e-4)
    assert "error" in tools.probe(prim, 5, 320)  # past the table's far edge: the sky
    assert "error" in tools.probe(prim, 900, 0)


@pytest.mark.parametrize("prior_region", [False, True])
def test_back_project_handles_occlusion(world, tmp_path, monkeypatch, prior_region):
    scene, sam3, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam3, tmp_path)))
    if prior_region:
        assert robot.locate("the bowl").views == 2
    rows, cols = np.nonzero(render(sight.head_view(), scene.shapes) == NAMES["the cube"])
    row, col = int(np.median(rows)), int(np.median(cols))
    scene.blind = {"cam_left_wrist", "cam_right_wrist"}
    monkeypatch.setattr(tools, "_behind_robot", lambda mask, outline: True)
    # The visible part yields a size estimate, but no reliable pixel depths.
    point = robot.back_project(row, col)
    assert point.surface == "table" and point.xyz[2] == pytest.approx(kin.TABLE_Z)
    # A successful second segmentation of the same frame must still be usable.
    scene.blind.clear()
    point = robot.back_project(row, col)
    assert point.surface == "object" and point.xyz[2] > kin.TABLE_Z + .01


def test_back_project_does_not_cache_rejected_geometry_as_object(world, monkeypatch):
    scene, sam3, prim = world
    rows, cols = np.nonzero(render(sight.head_view(), scene.shapes) == NAMES["the cube"])
    row, col = int(np.median(rows)), int(np.median(cols))
    monkeypatch.setattr(tools, "object_geometry", lambda points: None)
    assert tools.back_project(prim, row, col)["surface"] == "table"
    before = len(sam3.calls)
    assert tools.back_project(prim, row, col)["surface"] == "table"
    assert len(sam3.calls) == before


def test_the_toolkit_records_steps_and_wraps_what_changes_the_scene(world, tmp_path):
    scene, sam3, _prim = world
    toolkit = native.NativeToolkit(scene, sam3, tmp_path, verdict=lambda: False)
    first = toolkit.execute_tool("view_env_state", {"step": 0})
    assert first["step"] == 0 and first["task_language"] == "put the cube in the bowl"
    assert first["state"]["state"]["left_ee_pose"] == pytest.approx(_ee_pose("left", [0.0] * 6))
    assert toolkit.state.snapshot(0)["cam_head"][:4] == b"\x89PNG"
    moved = toolkit.execute_tool(
        "move_pose", {"xyz": [0.25, 0.0, 0.95], "arm": "right", "pitch": 45}
    )
    assert moved["step"] == 1 and moved["log"]["result"]["reached"] is True
    assert moved["truncated"] is False and len(toolkit.state.records) == 2
    found = toolkit.execute_tool("segment", {"text_prompt": "the cube"})
    assert found["found"] and found["mask_moments"][0] > 100 and "log" not in found
    assert "error" in toolkit.execute_tool("pi0_pick", {})
    assert "error" in toolkit.execute_tool("view_env_state", {"step": 7})
    backend = native.NativeBackend(toolkit)
    assert backend.env_steps() == scene.step_count > 0
    backend.cancel()
    stopped = toolkit.execute_tool("home", {"arm": "both"})
    assert stopped["log"]["result"]["interrupted"] is True


def _small_vertical_grasp(xyz):
    contacts = np.array(xyz) + np.array([[-.006, 0, 0], [.006, 0, 0]])
    return dict(contacts=contacts, width_mm=13, error_mm=1)


def test_home_preview_and_execution_protect_a_box_on_the_swing(world, tmp_path):
    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    xyz = [.25, -.15, .89]
    assert robot.move_to(xyz, pitch=90, yaw=0, roll=0, gripper=robot.OPEN, opening=.4,
                         grasp=_small_vertical_grasp(xyz)).reached
    before = scene.step_count
    preview = robot.preview_home("right")
    assert robot.home("right", preview=True) == preview
    assert preview["feasible"] and preview["planned_steps"] > 1
    xyz = np.asarray(preview["tcp_samples"]["right"][3])
    boxes = [(xyz - .035, xyz + .035)]
    assert not robot.preview_home("right", avoid=boxes)["feasible"]
    blocked = robot.home("right", avoid=boxes)
    assert blocked.blocked and not blocked.reached and "protected object" in blocked.reason
    with pytest.raises(ValueError):
        robot.home(avoid=[([0, 0, 1], [1, 1, 0])])
    assert scene.step_count == before
    clear = robot.home("right", avoid=[([1., 1., 1.], [1.1, 1.1, 1.1])])
    assert clear.reached and not clear.blocked and clear.steps_used == preview["planned_steps"]
    assert scene.grip["right"] == pytest.approx(.4)


def test_hold_can_carry_during_partner_motion(precision_pick, monkeypatch):
    robot, scene, evidence = precision_pick
    robot.set_gripper("left", robot.OPEN, opening=.4)
    pose = list(scene.joints["left"])
    steps = scene.step_count
    assert robot.hold("left") == {"arm": "left", "active": True}
    scene.joints["left"][0] += .04
    scene.grip["left"] = .7
    robot.hold("left")  # keep the original target after a disturbance
    partner = dict(gripper=robot.OPEN, opening=.6)
    assert robot.preview_both(dict(hold=True), partner)["feasible"]
    assert scene.step_count == steps
    assert robot.move_both(dict(hold=True), partner).reached
    # Abandon the plan, but both physical setpoints remain in force.
    for arm in robot.ARMS:
        robot.grasp_check(arm, cancel=True)
    assert scene.joints["left"] == pytest.approx(pose)
    assert scene.grip["left"] == pytest.approx(.4)
    scene.joints["left"][0] += .06
    robot.wait(1)
    assert scene.joints["left"] == pytest.approx(pose)
    native_step = scene.step
    simultaneous_openings = []

    def record_step(action):
        before = {arm: list(scene.joints[arm]) for arm in kin.ARMS}
        result = native_step(action)
        if all(scene.joints[arm] != before[arm] for arm in kin.ARMS):
            simultaneous_openings.append(action["left_ee_joint_state"][0])
        return result

    monkeypatch.setattr(scene, "step", record_step)
    carried = robot.move_both(
        left=dict(xyz=[-.25, -.15, .90], pitch=90, yaw=0, roll=0, gripper=robot.KEEP,
                  grasp=_small_vertical_grasp([-.25, -.15, .90])),
        right=dict(xyz=[.25, -.17, .91], pitch=90, yaw=0, roll=0, gripper=robot.KEEP,
                   grasp=_small_vertical_grasp([.25, -.17, .91])),
    )
    assert carried.reached and scene.grip["left"] == pytest.approx(.4)
    assert len(simultaneous_openings) > 1
    assert simultaneous_openings == pytest.approx([.4] * len(simultaneous_openings))
    presented = list(scene.joints["left"])
    assert presented != pytest.approx(pose)
    scene.joints["left"][0] += .05
    robot.grasp_check("right", **evidence("right"))
    robot.set_gripper("right", robot.CLOSE)
    assert scene.joints["left"] == pytest.approx(presented)
    assert scene.grip["left"] == pytest.approx(.4)
    steps = scene.step_count
    assert robot.hold("left", active=False) == {"arm": "left", "active": False}
    assert scene.step_count == steps and scene.grip["left"] == pytest.approx(.4)
    scene.joints["left"][0] += .06
    robot.wait(1)
    assert scene.joints["left"][0] == pytest.approx(presented[0] + .06)
    robot.hold("left")
    robot.grasp_check("left", **evidence("left"), grasp=_centred_grasp(robot, "left"))
    robot.set_gripper("left", robot.CLOSE)
    scene.joints["left"][0] += .03
    robot.wait(1)
    assert scene.joints["left"][0] == pytest.approx(presented[0] + .06)
    robot.set_gripper("left", robot.OPEN)
    scene.joints["left"][0] += .03
    robot.wait(1)
    assert scene.joints["left"][0] == pytest.approx(presented[0] + .09)


def test_a_wide_support_keeps_the_requested_wrist_orientation(world, tmp_path):
    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    xyz = [.25, -.15, .90]
    assert robot.move_to(xyz, arm="right", pitch=90, yaw=0).reached
    assert scene.grip["right"] == pytest.approx(1)
    robot.hold("right")
    before = kin.fk("right", scene.joints["right"])[:3, :3].copy()
    turn = robot.move_to(xyz, arm="right", pitch=90, yaw=180)
    assert "half a turn" not in (turn.note or "")
    if turn.reached:
        after = kin.fk("right", scene.joints["right"])[:3, :3]
        assert kin.rotation_error(before, after) > 170


def test_gap_mm_uses_command_geometry_before_motion(world, tmp_path, monkeypatch):
    scene, sam, _ = world
    raw_obs = scene.get_obs
    metadata = {"custom_benchmark": {"benchmark_id": "custom10"}}
    monkeypatch.setattr(scene, "get_obs", lambda: {**raw_obs(), "additional_info": metadata})
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    for bad in (0, -1, 89, True, float("nan")):
        with pytest.raises(ValueError, match="gap_mm"):
            robot.set_gripper("left", robot.OPEN, gap_mm=bad)
    with pytest.raises(ValueError, match="gap_mm"):
        robot.move_to([.25, 0, .9], gripper=robot.OPEN, opening=.5, gap_mm=50)
    with pytest.raises(ValueError, match="gap_mm"):
        robot.preview_both(dict(gripper=robot.CLOSE, gap_mm=34), dict(hold=True))
    assert scene.step_count == 0
    assert robot.set_gripper("left", robot.OPEN, gap_mm=34).opening == pytest.approx(.5)
    left = dict(gripper=robot.OPEN, gap_mm=88)
    right = dict(xyz=[.25, -.15, .9], pitch=90, yaw=0, roll=0, gripper=robot.OPEN, gap_mm=60,
                 grasp=_small_vertical_grasp([.25, -.15, .9]))
    assert robot.preview_both(left, right)["feasible"]
    assert robot.move_both(left, right).reached
    assert scene.grip["left"] == pytest.approx(1.)
    assert scene.grip["right"] == pytest.approx(80 / 108)
    assert robot._ledger.records[-1].summary["arms"]["right"]["gap_mm"] == pytest.approx(60.)


@pytest.mark.parametrize("name,limit", [("position_tol_mm", 10), ("angle_tol_deg", 5)])
def test_pose_tolerances_reject_invalid_limits_before_dispatch(world, tmp_path, name, limit):
    scene, sam, _ = world
    host = native.NativeToolkit(scene, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    hold = dict(hold=True)
    for invalid in (0, -1, limit + .01, True, None, "1", math.nan, math.inf):
        pose = {"xyz": [.25, 0, .95], name: invalid}
        with pytest.raises(ValueError, match=name):
            robot.move_to(**pose)
        with pytest.raises(ValueError, match=name):
            robot.preview_both(hold, pose)
        with pytest.raises(ValueError, match=name):
            robot.preview_routes([[dict(left=pose, right=hold)]])
        with pytest.raises(ValueError, match=name):
            robot.move_both(pose, hold)
    with pytest.raises(ValueError, match=name):
        robot.preview_both(hold, {"gripper": robot.OPEN, name: 1})
    assert scene.step_count == 0 and not robot._ledger.records


def test_pose_tolerances_are_per_target_and_defaults_keep_original_commands(world, tmp_path):
    scene, sam, _ = world
    host = native.NativeToolkit(scene, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    left = dict(xyz=[-.25, -.15, .90], pitch=90)
    right = dict(xyz=[.25, 0, .95], pitch=45)
    robot.preview_both(left, dict(right, position_tol_mm=10, angle_tol_deg=5))
    defaults = robot._ledger.records[-1].kwargs
    for spec in defaults.values():
        assert "position_tol_mm" not in spec and "angle_tol_deg" not in spec

    left.update(position_tol_mm=3, angle_tol_deg=2)
    right.update(position_tol_mm=4, angle_tol_deg=1.5)
    robot.preview_both(left, right)
    pair = robot._ledger.records[-1].kwargs
    assert pair["left"] == dict(left, gripper=robot.KEEP, path="auto")
    assert pair["right"] == dict(right, gripper=robot.KEEP, path="auto")
    robot.preview_routes([[dict(left=left, right=right)]])
    assert robot._ledger.records[-1].kwargs["candidates"] == [[pair]]
    robot.transfer("left", "approach", right, preview=True)
    assert robot._ledger.records[-1].kwargs["right"] == dict(right, gripper=robot.KEEP, path="line")
    assert scene.step_count == 0
    assert robot.move_both(left, right).reached
    assert robot._ledger.records[-1].kwargs == pair
    assert robot.move_to(**right).reached
    assert robot._ledger.records[-1].kwargs == dict(pair["right"], arm="right")


def test_preview_print_omits_joint_vectors_without_changing_data(world, tmp_path, capsys):
    scene, sam, _ = world
    host = native.NativeToolkit(scene, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    result = robot.preview_both(dict(hold=True), dict(xyz=[.25, 0, .95], pitch=45))
    summary = robot._ledger.records[-1].summary
    for key in ("feasible", "predicted_reached", "approximate"):
        assert summary[key] == result[key]
    printed = repr({key: value for key, value in result.items() if key != "final_joints"})
    print(result)
    assert capsys.readouterr().out.strip() == repr(result) == printed
    assert len(result["final_joints"]["right"]) == 6
    assert json.loads(json.dumps(result)) == result
    assert scene.step_count == 0


@pytest.mark.parametrize("load", ["held_tip", "wide_grasp"])
def test_half_turn_hint_requires_a_free_hand(world, tmp_path, monkeypatch, load):
    scene, sam, _ = world
    scene.grip["right"] = .94
    host = native.NativeToolkit(scene, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    target = dict(xyz=[.25, 0, .95], pitch=45, yaw=0, roll=175, angle_tol_deg=.2)
    if load == "wide_grasp":
        half = .01 * kin.orientation(45, 0, 175)[:, 1]
        tcp = np.array(target["xyz"])
        target.update(gripper=robot.OPEN, opening=.94,
                      grasp=dict(contacts=[tcp - half, tcp + half], width_mm=20, error_mm=1))
    segment = dict(left=dict(hold=True), right=target)
    assert "half-turn" in robot.preview_both(**segment)["reason"]

    if load == "held_tip":
        tip = np.array(robot.state().right.tcp_pos) - [0, 0, .01]
        marks = {cam: robot.project(tip, cam) for cam in ("cam_head", "cam_right_wrist")}
        host.state.on_delivery([dict(step=0, images=dict.fromkeys(marks))])()
        assert robot.held_tip("right", marks, step=0)["status"] == "measured"
    else:
        # A wide object stops closure at the same gap as the next opening command.
        native_step = scene.step

        def grasped_object(action):
            return native_step({**action, "right_ee_joint_state": [.94]})

        monkeypatch.setattr(scene, "step", grasped_object)
        assert robot.set_gripper("right", robot.CLOSE).holding is True

    before = scene.step_count
    pair = robot.preview_both(**segment)
    route = robot.preview_routes([[segment]])["routes"][0]
    for result in (pair, route):
        assert result["feasible"] and not result["predicted_reached"]
        assert "angle" in result["reason"] and "half-turn" not in result["reason"]
    assert scene.step_count == before


@pytest.mark.parametrize("paired", [False, True])
def test_predicted_miss_pauses_the_cell_before_either_arm_moves(world, tmp_path, paired):
    scene, sam, _ = world
    host = native.NativeToolkit(scene, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    toolkit = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    target = dict(xyz=[.25, 0, .95], pitch=45, position_tol_mm=.001)
    check = robot.preview_both(dict(gripper=robot.CLOSE), target)
    assert check["feasible"] and not check["predicted_reached"]
    assert check["right"]["position_error_mm"] > target["position_tol_mm"]
    tip = np.array([-.18, 0., .85])
    views = {cam: robot.project(tip, cam) for cam in ("cam_head", "cam_left_wrist")}
    assert robot.held_tip("left", views, step=0)["status"] == "measured"
    motion = ("robo.move_both(dict(gripper=robo.CLOSE), target)" if paired
              else "robo.move_to(**target)")
    code = f"target = {target!r}\nresult = {motion}\nrobo.wait(1)"
    reply = toolkit.execute_tool("python", {"code": code})
    result = toolkit._globals["result"]
    assert not result.reached and result.blocked and result.steps_used == scene.step_count == 0
    assert result.reason == check["reason"] == reply.result["motion_pause"]["reason"]
    assert robot.held_tip("left")["status"] == "predicted"
    if paired:
        assert result.left is result.right is None
    else:
        assert result.ik_error == result.reason and result.final_xyz == result.start_xyz


def test_speed_opening_and_wait_via_policy(world, tmp_path):
    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    for bad in (0, -1, 1.5, True, float("nan")):
        with pytest.raises(ValueError):
            robot.move_to([.25, 0, .9], speed=bad)
        with pytest.raises(ValueError):
            robot.wait(bad)
    with pytest.raises(ValueError, match="opening"):
        robot.move_to([.25, 0, .9], gripper=robot.CLOSE, opening=.3)
    assert scene.step_count == 0
    left = dict(xyz=[-.25, -.15, .90], pitch=90, yaw=0, roll=0, gripper=robot.OPEN, opening=.4,
                grasp=_small_vertical_grasp([-.25, -.15, .90]))
    right = dict(hold=True)
    fast = robot.preview_both(left, right)
    left["speed"] = .5
    slow = robot.preview_both(left, right)
    assert slow["paired_targets"] == 2 * fast["paired_targets"]
    assert robot.move_both(left, right).steps_used == slow["paired_targets"]
    assert scene.grip["left"] == pytest.approx(.4)
    assert robot.move_to([.25, -.15, .9], pitch=90, yaw=0, roll=0, gripper=robot.OPEN, opening=.5,
                         grasp=_small_vertical_grasp([.25, -.15, .9])).reached
    assert scene.grip["right"] == pytest.approx(.5)
    scene.grip["left"] = .7  # displaced by contact, keep the commanded opening
    before = robot.state()
    assert robot.wait(2) == dict(steps_used=2, truncated=False)
    assert robot.state().step == before.step + 1 and robot.state().left.tcp_pos == before.left.tcp_pos
    assert scene.grip["left"] == pytest.approx(.4)
    scene.step_limit = scene.step_count + 2
    assert robot.wait(5) == dict(steps_used=2, truncated=True)


@pytest.mark.parametrize("remaining", [100, 3])
def test_success_holds_once_without_changing_joints_or_grips(world, tmp_path, remaining):
    scene, sam, _ = world
    scene.step_limit = remaining
    scene.joints["left"][0] = .12
    scene.grip.update(left=.42, right=.91)
    before = scene.state()
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="none")
    args = {"status": "success", "summary": "placed"}
    assert tools.execute_tool("finish", args).ok
    assert tools.finish["final_hold"] == dict(steps_used=min(remaining, 10), truncated=remaining < 10)
    assert not tools.execute_tool("finish", args).ok
    assert scene.step_count == min(remaining, 10)
    assert scene.state() == before


def test_failed_finish_hold_reports_error_without_finishing(world, tmp_path, monkeypatch):
    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="none")

    def fail(action):
        raise RuntimeError("lost connection")

    monkeypatch.setattr(scene, "step", fail)
    result = tools.execute_tool("finish", {"status": "success", "summary": "placed"})
    assert "lost connection" in result.result["error"]
    assert tools.finish is None


def _witness_insert(robot, entries):
    """Place the fixture's observing camera over the contacts for this delivered frame."""
    step, camera = robot.state().step, "cam_left_wrist"
    view = sight.head_view()
    robot._backend.toolkit.state.on_delivery([dict(step=step, images={camera: None})])()
    with patch.object(robot, "_view", return_value=view):
        edges = {name: robot.project(point, camera) for name, point in entries.items()}
        assert robot.contact_check("right", "insert", step=step, camera=camera, edges=edges)["status"] == "ready"


def test_insert_sam_plane_multiview_and_refusals(world, tmp_path):
    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    args = dict(direction=[0, 0, -2], depth=.01)
    with pytest.raises(ValueError, match="direction"):
        robot.insert("the cube", [0, 0, 0], .01)
    missing = robot.insert("absent", **args)
    assert not missing["feasible"] and not missing["detections"]
    unavailable = robot.insert("absent", preview=True, **args)
    assert unavailable["feasible"] is False and unavailable["predicted_reached"] is False
    plane = robot.insert("the cube", plane_point=[0, 0, .8], preview=True, **args)
    assert list(plane["detections"]) == ["cam_head"]
    assert plane["entry_xyz"][2] == pytest.approx(.8)
    assert not plane["reached"] and "Align" in plane["reason"]
    assert plane["feasible"] is False and plane["predicted_reached"] is False
    multi = robot.insert("the cube", preview=True, **args)
    assert len(multi["detections"]) >= 2
    assert "entry_xyz" in multi or "disagree" in multi["reason"]
    scene.blind.update(CAMERAS[1:])
    assert "two views" in robot.insert("the cube", **args)["reason"]
    assert scene.step_count == 0


def test_insert_from_two_sam_views_checks_tip_without_claiming_seating(world, tmp_path):
    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    assert robot.move_to([.25, -.15, .93], pitch=90, gripper=robot.CLOSE).reached
    entry = np.array(robot.state().right.tcp_pos) - [0, 0, .07]

    def aperture(image, *, text_prompt, min_score):
        assert text_prompt == "opening"
        camera = CAMERAS[int(image[0, 0, 0])]
        view = scene.view(camera)
        row, col, depth = view.project(entry)
        r, c = round(float(row)), round(float(col))
        if depth <= 0 or not (2 <= r < 478 and 2 <= c < 638):
            return Segmented(False)
        mask = np.zeros(view.shape, bool)
        mask[r-2:r+3, c-2:c+3] = True
        return Segmented(True, score=.99, box=None, mask=mask)

    sam.segment = aperture
    args = dict(direction=[0, 0, -1], depth=.015, tip_offset=[0, 0, -.04])
    plan = robot.insert("opening", preview=True, **args)
    assert plan["feasible"] is True and plan["predicted_reached"] is True, plan
    assert len(plan["detections"]) >= 2
    assert plan["entry_xyz"] == pytest.approx(entry, abs=.003)
    _witness_insert(robot, {"edge": entry})
    result = robot.insert(plan["entry_xyz"], **args)
    assert result["reached"] and result["status"] == "needs_verification"
    assert result["estimated_depth"] == pytest.approx(.015, abs=.003)
    assert scene.grip["right"] == 0


def test_insert_preserves_grip_and_stops_at_episode_end(world, tmp_path):
    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    assert robot.move_to([.25, -.15, .93], pitch=90, gripper=robot.CLOSE).reached
    entry = np.array(robot.state().right.tcp_pos) - [0, 0, .04]
    args = dict(target=entry, direction=[0, 0, -3], depth=.02, tip_offset=[0, 0, -.02])
    before = robot.state().step
    check = robot.insert(**args, preview=True)
    assert check["feasible"] and robot.state().step == before
    _witness_insert(robot, {"edge": entry})
    scene.step_limit = scene.step_count + 2
    result = robot.insert(**args)
    assert result["truncated"] and result["steps_used"] == 2 and not result["reached"]
    assert scene.grip["right"] == 0 and robot.state().step == before + 1


def test_registered_inward_stroke_needs_fresh_observer_evidence_on_all_motion_routes(world, tmp_path):
    scene, sam, _ = world
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    assert robot.move_to([.25, -.15, .93], pitch=90, gripper=robot.CLOSE).reached
    tcp = np.array(robot.state().right.tcp_pos)
    entry = tcp - [0, 0, .02]
    args = dict(target=entry, depth=.012, direction=[0, 0, -1], tip_offset=[0, 0, -.01])
    assert robot.insert(**args, preview=True)["feasible"]
    inward = dict(xyz=tcp - [0, 0, .018])
    before = scene.step_count
    for advance in (lambda: robot.insert(**args), lambda: robot.move_to(**inward),
                    lambda: robot.move_both(dict(hold=True), inward)):
        with pytest.raises(ContactEvidenceRequired):
            advance()
    assert scene.step_count == before

    _witness_insert(robot, {"edge": entry})
    robot.insert(**args, preview=True)
    robot._require_contact_check("right", "insert")
    robot.insert(**{**args, "target": entry + [.012, 0, 0]}, preview=True)
    with pytest.raises(ContactEvidenceRequired):
        robot._require_contact_check("right", "insert")
    robot.insert(**args, preview=True)
    _witness_insert(robot, {"edge": entry})
    # Backing out, moving across outside the mouth and repositioning the observer stay possible.
    assert robot.move_to(tcp + [0, 0, .014]).reached
    assert robot.move_to(tcp + [.005, 0, .014]).reached
    observer = np.array(robot.state().left.tcp_pos)
    assert robot.move_both(dict(xyz=observer + [0, 0, .012]), dict(hold=True)).reached
    before = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        robot.move_to(**inward)
    assert scene.step_count == before
    _witness_insert(robot, {"edge": entry})
    assert robot.move_both(dict(hold=True), inward).reached


def test_the_colour_robot_reads_the_same_api_without_depth(world, tmp_path):
    scene, sam3, _prim = world
    backend = native.NativeBackend(native.NativeToolkit(scene, sam3, tmp_path))
    robo = RobodojoOfficialColourRobot(backend)
    assert robo.task == "put the cube in the bowl"
    seen = robo.locate("the cube")
    assert isinstance(seen, ObjectSight) and seen.views == 2 and seen.note is None
    assert seen.long_axis_deg is not None and not hasattr(seen, "grasp_yaw")
    assert _off(seen.center_xyz, CUBE) < 0.003
    # The synthetic segmenter provides no box. The returned crop must still
    # enclose exactly the visible mask, in original camera pixels.
    mask = render(scene.view(seen.camera), scene.shapes) == NAMES["the cube"]
    x0, y0, x1, y1 = seen.bbox
    crop = mask[y0:y1, x0:x1]
    assert crop.sum() == mask.sum() == seen.area_px
    assert all(edge.any() for edge in (crop[0], crop[-1], crop[:, 0], crop[:, -1]))
    assert robo.locate("absent").bbox is None
    point = robo.back_project(300, 320)
    assert isinstance(point, SeenPoint) and point.surface == "table"
    fixed = robo.intrinsics
    assert set(fixed) == set(robo.CAMERAS)
    for camera, calibration in fixed.items():
        opening = robo.camera_meta(camera, step=0)
        assert calibration == {key: opening[key] for key in ("shape", "intrinsic_matrix")}
    opening_pose = robo.camera_meta("cam_right_wrist", step=0)["extrinsic_matrix"]
    meta = robo.camera_meta("cam_left_wrist")
    assert sorted(meta) == ["extrinsic_matrix", "intrinsic_matrix", "shape"]
    assert np.allclose(
        np.array(meta["extrinsic_matrix"])[:3, 3], sight.wrist_view(HOME["left"]).pos, atol=2e-3
    )
    move = robo.move_to([0.25, 0.0, 0.95], arm="right", pitch=45)
    assert move.reached and robo.state().step == 1
    assert robo.intrinsics == fixed
    assert robo.camera_meta("cam_right_wrist")["extrinsic_matrix"] != opening_pose
    assert robo.camera_meta("cam_right_wrist", step=0)["extrinsic_matrix"] == opening_pose
    with pytest.raises(ValueError, match="unavailable"):
        robo.image("cam_head")
    scene.step_limit = scene.step_count  # the budget is spent
    robo.set_gripper("right", robo.CLOSE)
    with pytest.raises(EpisodeFinished):
        robo.move_to([0.25, 0.0, 0.95], arm="right")


def test_geometry_batches_historical_wrists_and_rejects_weak_rays(world, tmp_path):
    scene, sam3, _ = world
    robo = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam3, tmp_path)))
    xyz = np.array([[-.18, 0, .80], [-.09, 0, .80]])
    head = robo.project(xyz)
    wrist = robo.project(xyz, "cam_left_wrist")
    np.testing.assert_allclose(robo.intersect_plane(head, z=.80), xyz, atol=1e-8)
    assert np.allclose(robo.intersect_plane(head[0], point=xyz[0], normal=[1, 0, 1]), xyz[0])
    assert robo.move_to([-.25, -.15, .90], arm="left", pitch=90).reached
    result = robo.triangulate([("cam_head", head), ("cam_left_wrist", wrist, 0)])
    np.testing.assert_allclose(result["xyz"], xyz, atol=1e-8)
    assert result["consistent"].all() and result["error_px"].max() < 1e-6
    one = robo.triangulate([("cam_head", head[0]), ("cam_left_wrist", wrist[0], 0)])
    assert one["xyz"].shape == (3,) and one["consistent"]
    check = robo.check_projection(xyz, "cam_left_wrist", step=0, observed=wrist + [3, 4])
    assert check["in_frame"].all() and np.allclose(check["error_px"], 5)
    with pytest.raises(ValueError, match="parallax"):
        robo.triangulate([("cam_head", head), ("cam_head", head)])
    with pytest.raises(ValueError, match="behind"):
        robo.intersect_plane(head, z=10)
    with pytest.raises(ValueError, match="original"):
        robo.intersect_plane([600, 50], z=.8)
    with pytest.raises(ValueError, match="unavailable"):
        robo.check_projection(xyz, "cam_left_wrist", overlay=True)


def test_approach_gap_requires_current_matching_views_and_resolves_signed_distance(world, tmp_path):
    scene, sam3, _ = world
    robo = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam3, tmp_path)))
    marks = np.array([[-.18, 0, .80], [-.12, .01, .80]])
    views = {camera: robo.project(marks, camera) for camera in ("cam_head", "cam_left_wrist")}
    axis = [1, 0, 0]
    result = robo.approach_gap(views, axis, step=0)
    assert result["status"] == "measured"
    assert result["gap_m"] == pytest.approx(.06)
    assert result["lateral_offset_m"] == pytest.approx(.01)
    assert result["lateral_delta_xyz"] == pytest.approx([0., .01, 0.], abs=1e-8)
    # Same two landmarks interpreted as a load edge and a slot reference:
    # reversing the moving and fixed marks reverses the guidance.
    swapped = robo.approach_gap({cam: rc[::-1] for cam, rc in views.items()}, axis, step=0)
    assert swapped["lateral_delta_xyz"] == pytest.approx([0., -.01, 0.], abs=1e-8)
    assert swapped["gap_m"] == pytest.approx(-.06)
    assert 0 < result["error_m"] < result["gap_m"]
    reverse = robo.approach_gap(views, [-2, 0, 0], step=0)
    assert reverse["gap_m"] == pytest.approx(-.06)
    assert robo.approach_gap(views, [0, 0, 1], step=0)["status"] == "unknown"
    assert robo.approach_gap({"cam_head": views["cam_head"]}, axis, step=0)["status"] == "unknown"
    bad = dict(views)
    bad["cam_left_wrist"] = views["cam_left_wrist"] + [30, 30]
    assert robo.approach_gap(bad, axis, step=0)["status"] == "unknown"
    bounded = robo.approach_gap(views, axis, step=0, pixel_error_px=4)
    assert bounded["error_m"] == pytest.approx(2 * result["error_m"])
    assert robo.move_to([-.25, -.15, .90], arm="left", pitch=90).reached
    assert robo.approach_gap(views, axis, step=0)["status"] == "unknown"


def test_observed_pad_and_load_travel_with_uncertainty(world, tmp_path):
    from GCWM.execution_review import current_measurements

    scene, sam, _ = world
    robo = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    pair = np.array([[-.18, 0., .8], [-.18, .01, .8]])
    cameras = ("cam_head", "cam_left_wrist")

    def measure(points, axis=(1., 0., 0.), previous=None):
        views = {cam: robo.project(points, cam) for cam in cameras}
        return robo.approach_gap(views, axis, step=robo.state().step, previous=previous)

    baseline = measure(pair)
    # Two well-triangulated features can have unresolved axial separation at one endpoint.
    assert baseline["status"] == "unknown" and "tip_xyz" in baseline
    # The comparison reads back the original measurement from the episode ledger.
    baseline["tip_xyz"][0] = 1000.
    assert robo.move_to([.25, 0., .95], arm="right", pitch=45).reached
    after = pair + [.04, 0., 0.]
    followed = measure(after, previous=baseline)
    travel = followed["travel"]
    assert [travel["tip_m"], travel["surface_m"]] == pytest.approx([.04, .04])
    lo, hi = travel["surface_minus_tip_bounds_m"]
    assert lo < 0 < hi and 0 < travel["error_m_per_landmark"][0] < hi
    after[1] = pair[1]
    delayed = measure(after, previous=baseline)["travel"]
    assert [delayed["tip_m"], delayed["surface_m"]] == pytest.approx([.04, 0.])
    assert delayed["surface_minus_tip_bounds_m"][1] < 0
    assert current_measurements(robo._ledger.records)[-1]["travel"] == delayed
    assert measure(after, previous=followed)["travel"]["status"] == "unknown"
    assert measure(after, axis=(-1., 0., 0.), previous=baseline)["travel"]["status"] == "unknown"
    assert measure(after, previous={"step": 0})["travel"]["status"] == "unknown"


def test_held_tip_prediction_and_release(world, tmp_path):
    scene, sam, _ = world
    robo = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    point = np.array([-.18, 0, .80])
    marks = {cam: robo.project(point, cam) for cam in ("cam_head", "cam_left_wrist")}
    assert robo.held_tip("left", marks, step=0)["xyz"] == pytest.approx(point)
    assert not robo.contact_view("left", point, point + .01)["feasible"]
    before = robo.state().left
    local = kin.rot_from_quat(before.eef_quat).T @ (point - before.tcp_pos)
    assert robo.move_to([-.25, -.15, .90], arm="left", pitch=90).reached
    after = robo.state().left
    predicted = np.asarray(after.tcp_pos) + kin.rot_from_quat(after.eef_quat) @ local
    assert robo.held_tip("left")["xyz"] == pytest.approx(predicted)
    robo.set_gripper("right", robo.OPEN)
    assert robo.held_tip("left")["status"] == "predicted"
    robo.set_gripper("left", robo.OPEN)
    assert robo.held_tip("left")["status"] == "unknown"


def test_place_compares_both_visible_edges(world, tmp_path):
    scene, sam, _ = world
    robo = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    refs = np.array([[-.18, -.02, .8], [-.18, .02, .8]])
    cameras = ("cam_head", "cam_left_wrist")

    def measure(edge, ref):
        marks = {cam: robo.project([edge, ref], cam) for cam in cameras}
        return robo.approach_gap(marks, [0, 0, -1], step=0)

    flat = [measure(ref + [.008, 0., .030], ref) for ref in refs]
    for m in flat:
        assert m["status"] == "measured" and m["gap_m"] == pytest.approx(.030)
        assert m["lateral_delta_xyz"] == pytest.approx([-.008, 0., 0.], abs=1e-8)

    # A rigid tilt around the first edge changes the second edge's support gap.
    angle = np.deg2rad(20.)
    far = refs[0] + [.008, .04 * np.cos(angle), .030 + .04 * np.sin(angle)]
    tipped = measure(far, refs[1])
    assert tipped["gap_m"] - flat[0]["gap_m"] == pytest.approx(.04 * np.sin(angle))
    assert scene.step_count == 0


def test_measured_insert_phases_and_stops():
    from GCWM.contact import alignment_action
    axis, entry = np.array([0., 0., -1.]), np.array([0., 0., .85])

    def phase(tip, history=None, predicted=None):
        m = dict(tip_xyz=tip, surface_xyz=entry, position_error_m=.0002)
        return alignment_action(m, tip if predicted is None else predicted, entry, axis, .003, history)

    close = entry + [.007, 0., .001]
    assert phase(close)[0] == "retreat"
    clear = entry + [.007, 0., .025]
    step, delta = phase(clear, dict(phase="retreat", gap=.001, count=1))
    assert step == "align" and delta == pytest.approx([-.007, 0., 0.])
    assert phase(clear, dict(phase="align", drift=.007, count=2))[0] == "stop"
    assert phase(clear + delta, dict(phase="align", drift=.007, count=2))[0] == "advance"
    assert phase(clear, predicted=close)[0] == "stop"


def test_contact_check_needs_current_delivered_view_and_all_edges(world, tmp_path, monkeypatch):
    scene, sam, _ = world
    toolkit = native.NativeToolkit(scene, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(toolkit))
    camera = "cam_left_wrist"
    pose = np.eye(4)
    pose[:3, 3] = np.array(robot.state().right.tcp_pos) + [0., 0., .2]
    view = sight.View(sight.intrinsic_matrix(sight.WRIST_FOCAL_PX), pose)
    monkeypatch.setattr(robot, "_view", lambda name, step: view)
    edge_marks = {"near": (180, 280), "far": (210, 260)}
    args = dict(step=0, camera=camera, edges=edge_marks)
    robot._insert_pairs["right"] = tuple(edge_marks)

    assert robot.contact_check("right", "release")["status"] == "awaiting_evidence"
    with pytest.raises(ValueError, match="Current contact evidence required"):
        robot._require_contact_check("right", "release")
    with pytest.raises(ValueError, match="unavailable"):
        robot.contact_check("right", "release", **args)
    toolkit.state.on_delivery([dict(step=0, images={camera: None})])()
    for invalid in (dict(edges={"near": (180, 280)}), dict(edges={**edge_marks, "far": (480, 0)}),
                    dict(edges={**edge_marks, "far": (10, 10)}),
                    dict(edges={**edge_marks, "far": edge_marks["near"]}), dict(camera="cam_right_wrist"),
                    dict(camera="cam_head"), dict(step=True)):
        assert robot.contact_check("right", "release", **args)["status"] == "ready"
        with pytest.raises(ValueError):
            robot.contact_check("right", "release", **{**args, **invalid})
        with pytest.raises(ValueError, match="Current contact evidence required"):
            robot._require_contact_check("right", "release")
    robot.contact_check("right", "release", **args)
    robot._require_contact_check("right", "release")
    with pytest.raises(ValueError, match="Current contact evidence required"):
        robot._require_contact_check("right", "insert")
    pose[0, 3] += 2  # The working hand is completely outside this camera's frame.
    with pytest.raises(ValueError, match="outside the observer image.*No current registered tip"):
        robot.contact_check("right", "insert", **args)
    monkeypatch.setitem(robot._held_points, "right", object())
    monkeypatch.setattr(robot, "held_tip", lambda side: dict(xyz=robot.state().arm(side).tcp_pos))
    with pytest.raises(ValueError, match="TCP and registered tip are outside the observer image"):
        robot.contact_check("right", "insert", **args)
    del robot._held_points["right"]
    assert scene.step_count == 0
    robot.wait(1)
    with pytest.raises(ValueError, match="Current contact evidence required"):
        robot._require_contact_check("right", "release")
    with pytest.raises(ValueError, match="current numbered"):
        robot.contact_check("right", "release", **args)


def test_contact_check_pauses_cell_and_delivers_observer_view(world, tmp_path):
    scene, sam, _ = world
    native_tools = native.NativeToolkit(scene, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native_tools))
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    result = tools.execute_tool("python", {"code": "try:\n    robo.contact_check('left','insert',step=0,"
                                "camera='cam_right_wrist',edges={'edge':(20,30)})\nfinally:\n    robo.wait(1)"})
    assert result.result["motion_pause"]["kind"] == "contact_evidence_required" and scene.step_count == 0
    assert result.images and not native_tools.state.delivered_endpoint_cameras(0)
    for grant in result.on_sent.values():
        grant()
    assert set(CAMERAS) <= native_tools.state.delivered_endpoint_cameras(0)


def test_contact_observer_and_measured_insert_preview(world, tmp_path, monkeypatch):
    scene, sam, _ = world
    robo = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam, tmp_path)))
    tip = np.array([-.18, 0., .85])
    entry = tip + [.001, 0., -.035]
    pair = {cam: robo.project([tip, entry], cam) for cam in ("cam_head", "cam_left_wrist")}
    pose = robo.contact_view("left", tip, entry)
    assert pose["feasible"] and pose["move_both"]["right"] == {"hold": True}
    assert robo.contact_view("left", tip, entry, also_frame=[entry + [.01, 0, 0]])["feasible"]
    assert not robo.contact_view("left", tip, entry, also_frame=[[10., 10., 10.]])["feasible"]
    robo.payload("left", size=[.02, .02, .05])
    assert not robo.contact_view("left", tip, entry)["feasible"]
    robo.clear_payload("left")
    missing_tip = robo.insert(entry, arm="left", direction=[0, 0, -1], depth=.01,
                              use_held_tip=True, preview=True)
    assert missing_tip["feasible"] is False and missing_tip["predicted_reached"] is False
    assert robo.held_tip("left", {cam: rc[0] for cam, rc in pair.items()}, step=0)["status"] == "measured"
    args = dict(arm="left", direction=[0, 0, -1], depth=.01, views=pair,
                step=0, pixel_error_px=.1, preview=True)
    unseen = robo.insert(entry, **args)  # No delivered views at this endpoint yet.
    assert unseen["feasible"] is False and unseen["predicted_reached"] is False
    robo._backend.toolkit.state.on_delivery([dict(step=0, images=dict.fromkeys(pair))])()
    assert robo.insert(entry, **args)["phase"] == "advance"
    # A measured advance must send the same narrow exception as a plain insert.
    robo.payload("left", size=[.02, .02, .05], offset=[.01, 0, 0])
    assert robo.scene()["payloads"]["left"]["offset"] == [.01, 0, 0]
    sent = []
    original = robo._readonly

    def record(tool, kwargs, **options):
        if tool == "preview_insert":
            sent.append(kwargs.get("contact"))
        return original(tool, kwargs, **options)

    monkeypatch.setattr(robo, "_readonly", record)
    permit = dict(arm="left", obstacle="table", body="payload", start=.9)
    assert robo.insert(entry, contact=permit, **args)["phase"] == "advance"
    assert sent == [permit]
    robo.clear_payload("left")
    assert not robo.scene()["payloads"]
    args["step"] = 1
    assert not robo.insert(entry, **args)["feasible"]
    assert scene.step_count == 0


def test_rejected_insert_correction_preserves_retry_at_same_endpoint(world, tmp_path):
    scene, sam, _ = world
    toolkit = native.NativeToolkit(scene, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(toolkit))
    tip = np.array([-.18, 0., .85])
    entry = tip + [0., .010, -.035]
    views = {cam: robot.project([tip, entry], cam) for cam in ("cam_head", "cam_left_wrist")}
    toolkit.state.on_delivery([dict(step=0, images=dict.fromkeys(views))])()
    marks = {cam: pair[0] for cam, pair in views.items()}
    assert robot.held_tip("left", marks, step=0)["status"] == "measured"
    args = dict(arm="left", direction=[0, 0, -1], depth=.01, tolerance=.003,
                views=views, step=0, pixel_error_px=.1)

    robot._ledger.set_context(cell=1)
    rejected = robot.insert(entry, **args)
    assert rejected["phase"] == "align" and not rejected["predicted_reached"]
    assert rejected["left"]["position_error_mm"] > 3
    assert rejected["steps_used"] == scene.step_count == 0
    assert "left" not in robot._alignment

    robot._ledger.set_context(cell=2)
    retry = robot.insert(entry, preview=True, **args)
    assert retry["feasible"] is True and retry["predicted_reached"] is False
    assert retry["reason"] == rejected["reason"]
    assert scene.step_count == 0


def _insertion_views(robot, tips, entries):
    return {
        name: {cam: robot.project([tip, entries[name]], cam) for cam in ("cam_head", "cam_right_wrist")}
        for name, tip in tips.items()
    }


def _measured_insert_case(world, tmp_path, *, paired, initial_noise=None, register=True):
    scene, sam, _ = world
    toolkit = native.NativeToolkit(scene, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(toolkit))
    assert robot.move_to([.25, -.15, .93], pitch=90, gripper=robot.CLOSE).reached
    state = robot.state()
    first = np.array(state.right.tcp_pos) - [0, 0, .04]
    tips = {"first": first}
    if paired:
        tips["second"] = first + [.020, 0, 0]
    entries = {name: tip - [0, 0, .024] for name, tip in tips.items()}
    views = _insertion_views(robot, tips, entries)
    toolkit.state.on_delivery([dict(step=state.step, images=dict.fromkeys(views["first"]))])()
    marks = {cam: pair[0] for cam, pair in views["first"].items()}
    if initial_noise is not None:
        marks = {c: marks[c] + d for c, d in zip(marks, initial_noise, strict=True)}
    labels = list(tips) if paired else None
    if register:
        tip = robot.held_tip("right", marks, required_pairs=labels, step=state.step)
        assert tip["status"] == "measured"
    args = dict(target=entries["first"], direction=[0, 0, -1], depth=.01,
                pixel_error_px=.1, step=state.step)
    return robot, toolkit, scene, tips, entries, args


@pytest.fixture
def paired_insert(world, tmp_path):
    return _measured_insert_case(world, tmp_path, paired=True)


def _insert_marks(robot, tips, entries):
    views = _insertion_views(robot, tips, entries)
    return dict(paired_views=views) if len(tips) > 1 else dict(views=views["first"])


@pytest.mark.parametrize("paired", [False, True])
def test_insert_uses_the_same_lateral_budget_for_one_or_more_pairs(world, tmp_path, paired):
    robot, _, scene, tips, entries, args = _measured_insert_case(world, tmp_path, paired=paired)
    marks = _insert_marks(robot, tips, entries)
    args.pop("pixel_error_px")
    start = scene.step_count
    for pixels in (None, 1., .5, .1):
        override = {} if pixels is None else dict(pixel_error_px=pixels)
        result = robot.insert(**args, **marks, **override, preview=True)
        m = result["measurement"]
        if pixels is None:
            assert m["pixel_error_px"] == 2. and m["lateral_error_m"] > .003
            assert not result["feasible"] and result["alignment"] == "uncertain"
            assert "view" in result["next_action"] or "observer" in result["next_action"]
        else:
            assert m["lateral_error_m"] < .003 and m["error_m"] < args["depth"]
            assert result["feasible"] and result["predicted_reached"]
            assert result["alignment"] == "aligned" and result["phase"] == "advance"
            if pixels == 1.:
                assert m["position_error_m"] > .003
        assert scene.step_count == start


def _observe_insert_pairs(paired_insert):
    robot, toolkit, scene, tips, entries, args = paired_insert
    args.pop("pixel_error_px")
    start = scene.step_count
    before = robot.state().right.tcp_pos
    plan = robot.contact_view("left", tips["first"], entries["first"],
                              also_frame=[p for k in tips if k != "first" for p in (tips[k], entries[k])],
                              direction=args["direction"],
                              tolerance=.003, axial_tolerance=args["depth"])
    assert plan["feasible"] and plan["precision_ok"] and scene.step_count == start
    assert plan["move_both"]["right"] == {"hold": True}
    assert robot.move_both(**plan["move_both"]).reached
    np.testing.assert_allclose(robot.state().right.tcp_pos, before, atol=1e-8)
    step = args["step"] = robot.state().step
    toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(robot.CAMERAS))])()
    views = {name: {c: robot.project([tip, entries[name]], c) for c in robot.CAMERAS}
             for name, tip in tips.items()}
    return views, plan


def test_precision_reobservation_holds_working_hand_and_checks_all_views(paired_insert):
    robot, _, scene, _, _, args = paired_insert
    views, plan = _observe_insert_pairs(paired_insert)
    after = scene.step_count
    result = robot.insert(**args, paired_views=views, preview=True)
    assert result["feasible"] and result["predicted_reached"] and result["phase"] == "advance"
    pairs = result["pair_alignment"]["pairs"]
    assert all(set(pair["cameras"]) == set(plan["cameras"]) for pair in pairs)
    error = max(pair["lateral_error_m"] for pair in pairs)
    assert error <= .003 and error == pytest.approx(plan["predicted_lateral_error_m"])

    # The selected pair may agree perfectly while the other camera contradicts it.
    views["second"]["cam_head"] += [18, 0]
    refused = robot.insert(**args, paired_views=views)
    assert not refused["feasible"] and refused["alignment"] == "unknown"
    assert refused["steps_used"] == 0 and scene.step_count == after


def test_edits_to_one_frame_cannot_walk_a_registered_tip(world, tmp_path):
    case = _measured_insert_case(world, tmp_path, paired=False)
    robot, _, scene, tips, _, args = case
    _observe_insert_pairs(case)
    start = scene.step_count
    for mm in (0, 2, 4, 6, 8, 0):
        marks = {c: robot.project(tips["first"] + [0, 0, mm / 1000], c) for c in robot.CAMERAS}
        tip = robot.held_tip("right", marks, step=args["step"])
        preview = robot.insert(**args, use_held_tip=True, preview=True)
        if mm <= 2:
            assert tip["xyz"] == pytest.approx(tips["first"])
            assert preview["feasible"] and preview["predicted_reached"]
        else:
            assert tip["status"] == "unknown" and not preview["feasible"]
            assert robot.insert(**args, use_held_tip=True)["steps_used"] == 0
    assert scene.step_count == start


def test_reobserving_the_same_grasp_cannot_accumulate_small_edits(world, tmp_path):
    case = _measured_insert_case(world, tmp_path, paired=False)
    robot, toolkit, scene, tips, _, args = case
    _observe_insert_pairs(case)
    for mm in (0, 2, 4, 6, 0):
        left = np.asarray(robot.state().left.tcp_pos)
        assert robot.move_to(left - [0, .001, 0], arm="left").reached
        step = args["step"] = robot.state().step
        toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(robot.CAMERAS))])()
        start = scene.step_count
        marks = {c: robot.project(tips["first"] + [0, 0, mm / 1000], c) for c in robot.CAMERAS}
        read = robot.held_tip("right", marks, step=step)
        preview = robot.insert(**args, use_held_tip=True, preview=True)
        assert read["status"] == ("measured" if mm <= 2 else "unknown")
        assert preview["feasible"] == (mm <= 2) and scene.step_count == start


@pytest.mark.parametrize(("turn", "fresh_alignment"), [(20, "offset"), (15, "uncertain")])
def test_revised_target_still_tracks_turn_of_second_tip(paired_insert, turn, fresh_alignment):
    robot, toolkit, scene, tips, entries, args = paired_insert
    views, _ = _observe_insert_pairs(paired_insert)
    initial = dict(args, target=args["target"] + [.0031, 0, 0])
    assert robot.insert(**initial, paired_views=views, preview=True)["feasible"]
    before = robot.state().right
    assert robot.move_to(before.tcp_pos, arm="right", yaw=before.yaw - turn).reached
    step = args["step"] = robot.state().step
    toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(robot.CAMERAS))])()
    start = scene.step_count
    after = robot.state().right
    rotation = kin.rot_from_quat(after.eef_quat) @ kin.rot_from_quat(before.eef_quat).T
    for k, tip in tips.items():
        actual = after.tcp_pos + rotation @ (tip - before.tcp_pos)
        if k == "second":
            assert np.linalg.norm((actual - entries[k])[:2]) > .005
        views[k] = {c: robot.project([actual, entries[k]], c) for c in robot.CAMERAS}
    stale = {c: robot.project([tips["second"], entries["second"]], c) for c in robot.CAMERAS}
    rejected = robot.insert(**args, paired_views=dict(views, second=stale), preview=True)
    assert "Pair 2: tip" in rejected["reason"] and not rejected["feasible"]
    assert robot.insert(**args, paired_views=views, preview=True)["alignment"] == fresh_alignment
    assert scene.step_count == start


@pytest.mark.parametrize("extend", [False, True])
def test_known_pairs_survive_view_direction_and_label_changes(paired_insert, extend):
    robot, toolkit, scene, tips, entries, args = paired_insert
    views, _ = _observe_insert_pairs(paired_insert)
    assert robot.insert(**args, paired_views=views, preview=True)["feasible"]
    if extend:
        tips["third"] = tips["first"] - [.02, 0., 0.]
        entries["third"] = entries["first"] - [.02, 0., 0.]
        pixels = {c: robot.project(tips["first"], c) for c in robot.CAMERAS}
        assert robot.held_tip("right", pixels, step=args["step"],
                              required_pairs=["first", "third", "second"])["status"] == "measured"
    else:
        assert robot.move_to(np.array(robot.state().left.tcp_pos) + [0, -.006, 0], arm="left").reached
        args.update(step=robot.state().step, direction=[.001, 0., -1.])
        toolkit.state.on_delivery([dict(step=args["step"], images=dict.fromkeys(robot.CAMERAS))])()
    start = scene.step_count
    views = {k: {c: robot.project([point, entries[k]], c) for c in robot.CAMERAS}
             for k, point in tips.items()}
    moved = np.array([tips["second"], entries["second"]]) + [.0065, 0., 0.]
    wrong = dict(views, second={c: robot.project(moved, c) for c in robot.CAMERAS})
    refusal = robot.insert(**args, paired_views=wrong, preview=True)
    assert not refusal["feasible"] and "Pair 2" in refusal["reason"]
    assert robot.insert(**args, paired_views=wrong)["steps_used"] == 0
    assert scene.step_count == start
    assert robot.insert(**args, paired_views=views, preview=True)["feasible"]
    cam = "cam_left_wrist"
    robot.contact_check("right", "insert", step=args["step"], camera=cam,
                        edges={name: marks[cam][1] for name, marks in views.items()})
    assert robot.insert(**args, paired_views=views)["reached"]


def _noisy_tip(robot, tip, sign=1):
    noise = np.random.default_rng(110).uniform(-2., 2., (2, 2))
    return {cam: robot.project(tip, cam) + sign * d for cam, d in
            zip(("cam_head", "cam_right_wrist"), noise, strict=True)}


@pytest.mark.parametrize("register_again", [False, True, "noisy"])
def test_uncertain_insert_reobserves_from_new_bearings_then_stops(paired_insert, register_again):
    robot, toolkit, scene, tips, entries, args = paired_insert
    _observe_insert_pairs(paired_insert)
    working = robot.state().right.tcp_pos
    visited = []
    for attempt in range(3):
        state = robot.state()
        visited.append(state.left.tcp_pos)
        step = args["step"] = state.step
        toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(robot.CAMERAS))])()
        rng = np.random.default_rng(110)
        marks = {k: {cam: robot.project([tip, entries[k]], cam) + rng.uniform(-2., 2., (2, 2))
                     for cam in robot.CAMERAS} for k, tip in tips.items()}
        start = scene.step_count
        result = robot.insert(**args, paired_views=marks, preview=True)
        assert result["alignment"] == "uncertain" and not result["feasible"]
        if register_again == "noisy":
            pixels = _noisy_tip(robot, tips["first"], (-1) ** attempt)
            renewed = robot.held_tip("right", pixels, step=step)
            assert renewed["status"] == "unknown" and renewed["delta_m"] > .003
        elif register_again:
            pixels = {cam: robot.project(tips["first"], cam) for cam in robot.CAMERAS}
            renewed = robot.held_tip("right", pixels, step=step)
            assert renewed["status"] == "measured"
        view = robot.contact_view("left", tips["first"], entries["first"],
                                  also_frame=[tips["second"], entries["second"]],
                                  direction=args["direction"], tolerance=.003,
                                  axial_tolerance=args["depth"])
        assert scene.step_count == start and view["failed_views"] == attempt + 1
        if not view["feasible"]:
            assert attempt > 0 and "No new reachable viewpoint" in view["reason"]
            return
        assert view["precision_ok"] and view["move_both"]["right"] == {"hold": True}
        assert robot.move_both(**view["move_both"]).reached
        end = robot.state()
        np.testing.assert_allclose(end.right.tcp_pos, working, atol=1e-8)
        assert min(np.linalg.norm(np.subtract(end.left.tcp_pos, v)) for v in visited) > .01
    pytest.fail("The fixture should exhaust its three precise observer positions")


@pytest.mark.parametrize(("shift", "clear", "expected"), [
    (.0005, False, 1), (.012, False, 0), (0., True, 0),
])
def test_tip_remeasurement_retains_failures_only_for_the_same_grasp(
    paired_insert, shift, clear, expected
):
    robot, _, scene, tips, entries, args = paired_insert
    views, _ = _observe_insert_pairs(paired_insert)
    start = scene.step_count
    # Force a cross-camera disagreement at this observer pose.
    views["second"]["cam_head"] += [18., 0.]
    assert robot.insert(**args, paired_views=views, preview=True)["alignment"] == "unknown"
    if clear:
        robot.held_tip("right", clear=True)
    pixels = {c: robot.project(tips["first"] + [0., 0., shift], c) for c in robot.CAMERAS}
    assert robot.held_tip("right", pixels, step=args["step"])["status"] == "measured"
    plan = robot.contact_view("left", tips["first"], entries["first"],
                              direction=args["direction"], tolerance=.003)
    assert plan.get("failed_views", 0) == expected and scene.step_count == start


@pytest.mark.parametrize("register_again", [False, True, "noisy", "noisy_extra", "axis"])
def test_same_step_second_pair_cannot_drift_even_with_matching_bad_witness(
    paired_insert, register_again
):
    robot, _, scene, tips, entries, args = paired_insert
    views, _ = _observe_insert_pairs(paired_insert)
    start = scene.step_count
    assert robot.insert(**args, paired_views=views, preview=True)["feasible"]
    if register_again in ("noisy", "noisy_extra"):
        noisy = _noisy_tip(robot, tips["first"])
        labels = [*tips, "extra"] if register_again == "noisy_extra" else None
        update = robot.held_tip("right", noisy, step=args["step"], required_pairs=labels)
        assert update["status"] == "unknown" and update["delta_m"] > .003
        assert robot.held_tip("right")["status"] == "unknown"
    elif register_again == "axis":
        args["direction"] = [.001, 0., -1.]
    elif register_again:
        pixels = {c: robot.project(tips["first"], c) for c in robot.CAMERAS}
        robot.held_tip("right", pixels, step=args["step"], required_pairs=list(tips))

    def shifted(mm):
        delta = [mm / 1000, 0., 0.]
        pair = [tips["second"] + delta, entries["second"] + delta]
        return dict(views, second={c: robot.project(pair, c) for c in robot.CAMERAS})

    # Small reannotations may pass but must never replace the first accepted observation.
    if register_again in (False, True):
        assert robot.insert(**args, paired_views=shifted(2), preview=True)["feasible"]
    wrong = shifted(6.5)
    refusal = robot.insert(**args, paired_views=wrong, preview=True)
    assert not refusal["feasible"] and not refusal["predicted_reached"]
    assert refusal["pair_alignment"]["pair_index"] == 1 and "Pair 2" in refusal["reason"]
    cam = "cam_left_wrist"
    with pytest.raises(ContactEvidenceRequired):
        robot.contact_check("right", "insert", step=args["step"], camera=cam,
                            edges={name: pair[cam][1] for name, pair in wrong.items()})
    assert robot.insert(**args, paired_views=wrong)["steps_used"] == 0
    assert start == scene.step_count
    assert robot.insert(**args, paired_views=views, preview=True)["feasible"]
    assert robot.held_tip("right")["status"] == "predicted"


def _check_insert_contacts(case, purpose):
    robot, toolkit, _, _, entries, _ = case
    step, camera = robot.state().step, "cam_left_wrist"
    toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(robot.CAMERAS))])()
    edges = {k: robot.project(point, camera) for k, point in entries.items()}
    return robot.contact_check("right", purpose, camera=camera, step=step, edges=edges)["status"]


@pytest.mark.parametrize("mode", ["head", "working", "split"])
def test_contact_sources_preserve_each_insertion_and_release_pair(paired_insert, mode):
    robot, toolkit, scene, tips, entries, args = paired_insert
    cameras = {"first": "cam_head" if mode != "working" else "cam_right_wrist",
               "second": "cam_head" if mode == "head" else "cam_right_wrist"}
    sources = cameras if mode == "split" else cameras["first"]
    views = _insertion_views(robot, tips, entries)
    assert robot.insert(**args, paired_views=views, preview=True)["feasible"]
    for purpose in ("insert", "release"):
        step = robot.state().step
        toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(cameras.values()))])()
        before = scene.step_count
        edges = {k: robot.project(point, cameras[k]) for k, point in entries.items()}
        options = dict(step=step, camera=sources)
        with pytest.raises(ContactEvidenceRequired, match="Missing registered"):
            robot.contact_check("right", purpose, edges={"first": edges["first"]},
                                camera=cameras["first"], step=step)
        with pytest.raises(ContactEvidenceRequired, match="second"):
            robot.contact_check("right", purpose, edges=dict(edges, second=(10, 10)), **options)
        assert scene.step_count == before
        result = robot.contact_check("right", purpose, edges=edges, **options)
        assert result["status"] == "ready" and scene.step_count == before
        if purpose == "insert":
            assert robot.insert(**args, paired_views=views)["reached"]
        else:
            assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def _seat_for_release(case, mode="measured", depth=.01):
    robot, _, _, tips, _, args = case
    views, _ = _observe_insert_pairs(case)
    if mode == "measured":
        route = dict(paired_views=views) if len(tips) > 1 else dict(views=views["first"])
    elif mode == "registered":
        route = dict(use_held_tip=True)
    elif mode == "manual":
        route = dict(tip_offset=tips["first"] - robot.state().right.tcp_pos)
    else:
        route = dict(tip_offset=robot.held_tip("right")["tip_offset"])
    stroke = dict(args, depth=depth, **route)
    before = robot.state().right
    plan = robot.insert(**stroke, preview=True)
    assert plan["feasible"] and plan["predicted_reached"]
    assert _check_insert_contacts(case, "insert") == "ready"
    assert robot.insert(**stroke)["reached"]
    assert _check_insert_contacts(case, "release") == "ready"
    # Carry the known tip with the hand, independent of the policy's estimated offset.
    after = robot.state().right
    rotation = kin.rot_from_quat(after.eef_quat) @ kin.rot_from_quat(before.eef_quat).T
    return after.tcp_pos + rotation @ (tips["first"] - before.tcp_pos)


@pytest.mark.parametrize(("sample", "slip"), [(0, 0.), (1, 0.), (1, .00295), (1, .0045)])
def test_release_rechecks_use_the_measured_stroke_despite_initial_noise(
    world, tmp_path, sample, slip
):
    noise = np.random.default_rng(110).uniform(-2., 2., (2, 2, 2))[sample]
    case = _measured_insert_case(world, tmp_path, paired=True, initial_noise=noise)
    robot, _, scene, tips, entries, _ = case
    first_error = np.linalg.norm(robot.held_tip("right")["xyz"] - tips["first"])
    assert first_error == pytest.approx((.003107, .002526)[sample], abs=1e-6)
    tip = _seat_for_release(case, depth=.003 if sample else .01) + [0, 0, slip]
    assert bool(tip[2] > entries["first"][2]) == bool(slip)
    marks = {c: robot.project(tip, c) for c in ("cam_left_wrist", "cam_right_wrist")}
    step = robot.state().step
    start = scene.step_count
    check = robot.held_tip("right", marks, step=step)
    if slip:
        with pytest.raises(ContactEvidenceRequired):
            _check_insert_contacts(case, "release")
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
        assert scene.step_count == start
    else:
        assert check["status"] == "measured"
        assert _check_insert_contacts(case, "release") == "ready"
        robot.held_tip("right", clear=True)
        assert robot.held_tip("right", marks, step=step)["xyz"] == pytest.approx(tip)
        assert _check_insert_contacts(case, "release") == "ready"
        assert robot.set_gripper("right", robot.OPEN).opening == 1.


def test_release_recheck_needs_resolved_depth_after_noisy_tip_shift(paired_insert):
    robot, _, scene, _, entries, _ = paired_insert
    tip = _seat_for_release(paired_insert, depth=.003)
    shifted = tip + [0., 0., .0045]
    assert shifted[2] > entries["first"][2]
    step, start = robot.state().step, scene.step_count
    cameras = ("cam_head", "cam_right_wrist")
    noise = np.random.default_rng(110).uniform(-2., 2., (2, 2))
    marks = {cam: robot.project(shifted, cam) + err
             for cam, err in zip(cameras, noise, strict=True)}
    measured = robot.held_tip("right", marks, step=step)
    # The fitted tip looks seated but its depth interval crosses the entrance.
    assert measured["status"] == "measured" and measured["xyz"][2] < entries["first"][2]
    with pytest.raises(ContactEvidenceRequired, match="uncertainty"):
        _check_insert_contacts(paired_insert, "release")
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == start

    # A clear, slightly displaced recheck still permits release at this shallow depth.
    wrists = ("cam_left_wrist", "cam_right_wrist")
    clear = {cam: robot.project(tip + [0., 0., .0003], cam) for cam in wrists}
    assert robot.held_tip("right", clear, step=step)["status"] == "measured"
    assert _check_insert_contacts(paired_insert, "release") == "ready"
    assert robot.set_gripper("right", robot.OPEN).opening == 1.


@pytest.mark.parametrize("mode", ["measured", "registered", "offset", "manual"])
def test_single_tip_release_keeps_hand_still_and_checks_slip(world, tmp_path, mode):
    case = _measured_insert_case(world, tmp_path, paired=False, register=mode != "manual")
    robot, _, scene, _, _, _ = case
    tip = _seat_for_release(case, mode=mode)
    away = np.add(robot.state().right.tcp_pos, [0, 0, .05])
    start = scene.step_count
    with pytest.raises(ValueError, match="still during release"):
        robot.move_to(away, arm="right", gripper=robot.OPEN)
    assert scene.step_count == start
    if mode == "manual":
        assert _check_insert_contacts(case, "release") == "ready"
        assert robot.set_gripper("right", robot.OPEN).opening == 1.
        assert robot.move_to(away, arm="right").reached
        return
    step = robot.state().step
    slipped = {c: robot.project(tip + [0., 0., .025], c) for c in robot.CAMERAS}
    assert robot.held_tip("right", slipped, step=step)["status"] == "measured"
    with pytest.raises(ContactEvidenceRequired):
        _check_insert_contacts(case, "release")
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == start

    robot.held_tip("right", clear=True)
    fresh = {c: robot.project(tip, c) for c in robot.CAMERAS}
    assert robot.held_tip("right", fresh, step=step)["status"] == "measured"
    assert _check_insert_contacts(case, "release") == "ready"
    assert robot.set_gripper("right", robot.OPEN).opening == 1.
    assert robot.move_to(away, arm="right").reached


def _assert_release_paused(robot, scene, start, followup, tcp):
    # Waiting must be safe even if there is no second rejected open command.
    if followup == "observer":
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == start
    if followup == "wait":
        robot.wait(4)
    else:
        target = np.add(robot.state().left.tcp_pos, [0., -.018, 0.])
        assert robot.move_to(target, arm="left", speed=.2).reached
    assert scene.step_count > start
    assert robot.state().right.gripper == pytest.approx(.3)
    assert robot.state().right.tcp_pos == pytest.approx(tcp)


@pytest.mark.parametrize(("followup", "goal"), [
    ("wait", None), ("observer", None), ("remeasure", None),
    # Only .02 travel remains, inside the usual .03 completion tolerance.
    ("wait", .32), ("observer", .32),
])
def test_unfinished_release_stops_until_new_tip_and_support_confirmed(
    paired_insert, followup, goal
):
    robot, _, scene, _, _, _ = paired_insert
    tip = _seat_for_release(paired_insert)
    tcp = robot.state().right.tcp_pos
    assert robot.move_to(tcp, arm="right", gripper=robot.OPEN, opening=goal).reached
    opening = robot.state().right.gripper
    assert opening == pytest.approx(.3)
    start = scene.step_count
    assert _check_insert_contacts(paired_insert, "release") == "ready"
    slipped = {c: robot.project(tip + [0., 0., .025], c) for c in robot.CAMERAS}
    assert robot.held_tip("right", slipped, step=robot.state().step)["status"] == "measured"
    with pytest.raises(ContactEvidenceRequired):
        _check_insert_contacts(paired_insert, "release")
    if followup == "remeasure":
        # Reconfirming the tip alone cannot revive a cancelled full-open setpoint.
        robot.held_tip("right", clear=True)
        fresh = {c: robot.project(tip, c) for c in robot.CAMERAS}
        assert robot.held_tip("right", fresh, step=robot.state().step)["status"] == "measured"
        robot.wait(4)
        assert robot.state().right.gripper == pytest.approx(opening)
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
        assert _check_insert_contacts(paired_insert, "release") == "ready"
        assert robot.set_gripper("right", robot.OPEN).opening == 1.
        return
    _assert_release_paused(robot, scene, start, followup, tcp)

    with pytest.raises(ContactEvidenceRequired):
        _check_insert_contacts(paired_insert, "release")
    robot.held_tip("right", clear=True)
    fresh = {c: robot.project(tip, c) for c in robot.CAMERAS}
    assert robot.held_tip("right", fresh, step=robot.state().step)["status"] == "measured"
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert _check_insert_contacts(paired_insert, "release") == "ready"
    assert robot.set_gripper("right", robot.OPEN).opening == 1.


@pytest.mark.parametrize("followup", ["wait", "observer"])
def test_rejected_support_stops_unfinished_release(paired_insert, followup):
    robot, _, scene, _, entries, _ = paired_insert
    _seat_for_release(paired_insert)
    tcp = robot.state().right.tcp_pos
    assert robot.move_to(tcp, arm="right", gripper=robot.OPEN).reached
    assert robot.state().right.gripper == pytest.approx(.3)
    start = scene.step_count
    assert _check_insert_contacts(paired_insert, "release") == "ready"
    camera = "cam_left_wrist"
    edges = {"first": robot.project(entries["first"], camera), "second": (10, 10)}
    with pytest.raises(ContactEvidenceRequired, match="second"):
        robot.contact_check("right", "release", step=robot.state().step, camera=camera, edges=edges)
    _assert_release_paused(robot, scene, start, followup, tcp)
    assert _check_insert_contacts(paired_insert, "release") == "ready"
    assert robot.set_gripper("right", robot.OPEN).opening == 1.


def test_valid_partial_opening_finishes_inside_grip_tolerance(paired_insert):
    robot = paired_insert[0]
    _seat_for_release(paired_insert)
    tcp = robot.state().right.tcp_pos
    assert robot.move_to(tcp, arm="right", gripper=robot.OPEN, opening=.32).reached
    assert robot.state().right.gripper == pytest.approx(.3)
    robot.wait(4)
    assert robot.state().right.gripper == pytest.approx(.32)
    assert _check_insert_contacts(paired_insert, "release") == "ready"
    assert robot.set_gripper("right", robot.OPEN).opening == 1.


@pytest.mark.parametrize("stage", ["direct", "partial", "noisy"])
def test_release_after_advance_verifies_each_named_support_before_opening(paired_insert, stage):
    robot, toolkit, scene, _, entries, args = paired_insert
    views, _ = _observe_insert_pairs(paired_insert)
    cam = "cam_left_wrist"
    edges = {name: robot.project(point, cam) for name, point in entries.items()}
    assert robot.insert(**args, paired_views=views, preview=True)["feasible"]
    robot.contact_check("right", "insert", step=args["step"], camera=cam, edges=edges)
    assert robot.insert(**args, paired_views=views)["reached"]
    step = robot.state().step
    toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(robot.CAMERAS))])()
    before = scene.step_count
    edges = {name: robot.project(point, cam) for name, point in entries.items()}

    def release(marks):
        return robot.contact_check("right", "release", step=step, camera=cam, edges=marks)

    if stage == "partial":
        assert release(edges)["status"] == "ready"
        assert robot.set_gripper("right", robot.OPEN, opening=.25).opening == pytest.approx(.25)
        step = robot.state().step
        toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(robot.CAMERAS))])()
        before = scene.step_count
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
    elif stage == "noisy":
        tip = robot.held_tip("right")["xyz"]
        measured = _noisy_tip(robot, tip)
        update = robot.held_tip("right", measured, step=step)
        assert update["status"] == "unknown" and update["delta_m"] > .003
        with pytest.raises(ContactEvidenceRequired, match="Remeasure"):
            release(edges)
        clear_views = {c: robot.project(tip, c) for c in robot.CAMERAS}
        assert robot.held_tip("right", clear_views, step=step)["status"] == "measured"
    other_side = robot.project(entries["first"] - [.02, 0., 0.], cam)
    for wrong in (dict(edges, second=(10, 10)), dict(edges, second=other_side),
                  dict(first=edges["second"], second=edges["first"])):
        assert release(edges)["status"] == "ready"
        with pytest.raises(ContactEvidenceRequired):
            release(wrong)
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
        assert scene.step_count == before
    assert release(edges)["status"] == "ready"
    assert robot.set_gripper("right", robot.OPEN).opening == 1.
    assert "right" not in robot._release_supports


@pytest.mark.parametrize("mode", ["uncertain", "clear", "repeat"])
def test_release_needs_fresh_tip_after_disputed_or_lost_registration(paired_insert, mode):
    robot, toolkit, scene, _, entries, args = paired_insert
    views, _ = _observe_insert_pairs(paired_insert)
    if mode == "uncertain":
        args["depth"] = .003
    camera = "cam_left_wrist"

    def check(purpose):
        step = robot.state().step
        toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(robot.CAMERAS))])()
        edges = {k: robot.project(xyz, camera) for k, xyz in entries.items()}
        return robot.contact_check("right", purpose, camera=camera, step=step, edges=edges)

    assert robot.insert(**args, paired_views=views, preview=True)["feasible"]
    check("insert")
    assert robot.insert(**args, paired_views=views)["reached"]
    tip = np.array(robot.held_tip("right")["xyz"])
    if mode != "uncertain":
        check("release")
        robot.set_gripper("right", robot.OPEN, opening=.25)
    check("release")
    delta = .006 if mode == "uncertain" else .025
    pixels = {c: robot.project(tip + [0., 0., delta], c) for c in robot.CAMERAS}
    status = robot.held_tip("right", pixels, step=robot.state().step)["status"]
    assert status == ("unknown" if mode == "uncertain" else "measured")
    if mode == "clear":
        robot.held_tip("right", clear=True)
    elif mode == "repeat":
        robot.set_gripper("right", robot.OPEN, opening=.25)
    start = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        check("release")
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == start
    fresh = {c: robot.project(tip, c) for c in robot.CAMERAS}
    assert robot.held_tip("right", fresh, step=robot.state().step)["status"] == "measured"
    assert check("release")["status"] == "ready"
    assert robot.set_gripper("right", robot.OPEN).opening == 1.


@pytest.mark.parametrize("followup", ["wait", "observer", "partial"])
def test_release_finishes_on_measured_full_travel_only(paired_insert, followup):
    robot, toolkit, _, tips, entries, args = paired_insert
    views, _ = _observe_insert_pairs(paired_insert)
    cam = "cam_left_wrist"

    def confirm(purpose):
        step = robot.state().step
        toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(robot.CAMERAS))])()
        edges = {name: robot.project(point, cam) for name, point in entries.items()}
        robot.contact_check("right", purpose, step=step, camera=cam, edges=edges)

    assert robot.insert(**args, paired_views=views, preview=True)["feasible"]
    confirm("insert")
    assert robot.insert(**args, paired_views=views)["reached"]
    confirm("release")
    wrist = robot.state().right
    away = np.add(wrist.tcp_pos, [0, 0, .05])
    before = robot.state().step
    with pytest.raises(ValueError, match="still during release"):
        robot.move_to(away, arm="right", gripper=robot.OPEN)
    with pytest.raises(ValueError, match="still during release"):
        robot.move_both(left={"hold": True}, right=dict(xyz=wrist.tcp_pos,
                        yaw=wrist.yaw - 20, gripper=robot.OPEN))
    assert robot.state().step == before
    assert robot.move_to(robot.state().right.tcp_pos, arm="right", gripper=robot.OPEN).reached
    assert robot.state().right.gripper < .97 and "right" in robot._release_supports
    with pytest.raises(ValueError, match="still during release"):
        robot.move_to(away, arm="right")
    with pytest.raises(ValueError, match="still during release"):
        robot.home()
    if followup == "partial":
        confirm("release")
        robot.set_gripper("right", robot.OPEN, opening=.98)
        robot.wait(4)
        assert robot.state().right.gripper == pytest.approx(.98)
        assert "right" in robot._release_supports
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
        return
    if followup == "observer":
        robot.move_to(np.array(robot.state().left.tcp_pos) + [0, -.03, 0], arm="left", speed=.2)
    else:
        robot.wait(4)
    assert robot.state().right.gripper == pytest.approx(1.)
    assert "right" not in robot._release_supports and "right" not in robot._insert_pairs
    assert "right" not in robot._precision_release_arms
    assert robot.move_to(away, arm="right").reached
    robot.set_gripper("right", robot.CLOSE)
    step = robot.state().step
    toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(robot.CAMERAS))])()
    points = {cam: robot.project(tips["first"], cam) for cam in robot.CAMERAS}
    assert robot.held_tip("right", points, step=step, required_pairs=["A", "B"])["status"] == "measured"


@pytest.mark.parametrize("mode", ["fresh", "registered", "implicit"])
def test_direct_insert_uses_latest_tip_even_after_a_cached_preview(world, tmp_path, mode):
    case = _measured_insert_case(world, tmp_path, paired=False)
    robot, _, scene, tips, entries, args = case
    _observe_insert_pairs(case)
    args["depth"] = .003
    old = robot.held_tip("right")["tip_offset"]
    assert robot.insert(**args, tip_offset=old, preview=True)["feasible"]
    current = tips["first"] - [0., 0., .012]
    marks = {cam: robot.project(current, cam) for cam in robot.CAMERAS}
    fresh = robot.held_tip("right", marks, step=args["step"])
    assert fresh["status"] == "measured"
    start = scene.step_count
    for preview in (True, False):
        stopped = robot.insert(**args, tip_offset=old, preview=preview)
        assert not stopped["feasible"] and not stopped["predicted_reached"]
        assert "tip_offset" in stopped["reason"] and scene.step_count == start

    if mode == "fresh":
        args["tip_offset"] = fresh["tip_offset"]
    elif mode == "registered":
        args["use_held_tip"] = True
    assert robot.insert(**args, preview=True)["feasible"]
    assert _check_insert_contacts(case, "insert") == "ready"
    before = robot.state().right
    assert robot.insert(**args)["reached"]
    after = robot.state().right
    rotation = kin.rot_from_quat(after.eef_quat) @ kin.rot_from_quat(before.eef_quat).T
    tip = after.tcp_pos + rotation @ (current - before.tcp_pos)
    assert entries["first"][2] - tip[2] == pytest.approx(args["depth"], abs=.0003)
    assert _check_insert_contacts(case, "release") == "ready"


def test_unresolved_tip_retains_reference_but_blocks_direct_strokes(world, tmp_path):
    robot, _, scene, tips, _, args = _measured_insert_case(world, tmp_path, paired=False)
    before = scene.step_count
    step = args["step"]
    actual = tips["first"]
    cameras = ("cam_head", "cam_right_wrist")
    reference = {cam: robot.project(actual, cam) for cam in cameras}
    for pixels in (_noisy_tip(robot, actual), {"cam_head": (12, 22)}, _noisy_tip(robot, actual, -1)):
        assert robot.held_tip("right", pixels, step=step)["status"] == "unknown"
        for opts in ({"use_held_tip": True}, {"tip_offset": [0., 0., -.04]}):
            plan = robot.insert(**args, **opts, preview=True)
            assert not plan["feasible"] and plan["steps_used"] == 0
    assert robot.held_tip("right", reference, step=step)["xyz"] == pytest.approx(actual)
    assert robot.insert(**args, use_held_tip=True, preview=True)["feasible"]
    assert scene.step_count == before


def test_false_contact_or_joint_mark_translation_cannot_start_a_stroke(paired_insert):
    robot, _, scene, tips, entries, args = paired_insert
    views, _ = _observe_insert_pairs(paired_insert)
    start = scene.step_count
    copied = {k: {c: rc[[0, 0]] for c, rc in marks.items()} for k, marks in views.items()}
    shift = [.0065, 0., 0.]
    moved = {k: {c: robot.project([tip + shift, entries[k] + shift], c) for c in robot.CAMERAS}
             for k, tip in tips.items()}
    for marks, params, index in (
        (copied, dict(args, target=tips["first"] + [.005, 0., 0.]), 0),
        (moved, args, 0),
        (dict(views, second=copied["second"]), args, 1),
    ):
        result = robot.insert(**params, paired_views=marks, preview=True)
        assert not result["feasible"] and not result["predicted_reached"]
        assert result["alignment"] in ("uncertain", "unknown") and result["next_action"]
        assert not result["pair_alignment"]["pairs"][index]["aligned"]
    result = robot.insert(**args, paired_views=marks)
    assert not result["feasible"] and result["steps_used"] == 0 and scene.step_count == start


def test_registered_contact_can_resolve_true_coincidence_but_pixels_alone_cannot(world, tmp_path):
    robot, _, scene, tips, _, args = _measured_insert_case(world, tmp_path, paired=False)
    args.update(target=tips["first"], **_insert_marks(robot, tips, tips))
    start = scene.step_count
    gap = robot.approach_gap(args["views"], args["direction"], step=args["step"],
                             pixel_error_px=args["pixel_error_px"], tolerance=.003)
    assert not gap["precision_ok"] and gap["alignment"] == "uncertain"
    plan = robot.insert(**args, preview=True)
    assert plan["measurement"]["identity_verified"] and plan["phase"] == "advance"
    assert plan["feasible"] and scene.step_count == start


def test_named_contact_pixels_must_match_each_entrance_even_before_preview(paired_insert):
    robot, _, scene, _, entries, args = paired_insert
    views, _ = _observe_insert_pairs(paired_insert)
    start = scene.step_count
    camera = "cam_left_wrist"

    def witness(edges):
        return robot.contact_check("right", "insert", step=args["step"], camera=camera, edges=edges)

    with pytest.raises(ContactEvidenceRequired):
        witness({"first": (10, 10), "second": (10, 11)})
    with pytest.raises(ContactEvidenceRequired):
        witness({"first": (10, 10), "second": (40, 60)})
    correct = {k: robot.project(p, camera) for k, p in entries.items()}
    swapped = dict(first=correct["second"], second=correct["first"])
    # Without a planned target only the grasp region is known. Verify again at dispatch.
    witness(swapped)
    with pytest.raises(ContactEvidenceRequired):
        robot.insert(**args, paired_views=views)
    with pytest.raises(ContactEvidenceRequired):
        witness(swapped)
    assert scene.step_count == start
    assert witness(correct)["status"] == "ready"
    assert robot.insert(**args, paired_views=views)["reached"]


def _corner_image(points):
    row, col = np.indices((480, 640))

    def edge(x):
        return np.clip(x + .5, 0, 1) * np.clip(16.5 - x, 0, 1)

    sign = np.where(points[0] < points[1], -1., 1.)
    mask = np.maximum.reduce([edge((row - r) * dr) * edge((col - c) * dc)
                              for (r, c), (dr, dc) in zip(points, (sign, -sign), strict=True)])
    return (30 + mask[..., None] * [180, 180, 130]).astype(np.uint8)


def test_refined_wrist_pairs_still_check_the_unresolved_wide_view(paired_insert, monkeypatch):
    robot, _, scene, tips, entries, args = paired_insert
    _observe_insert_pairs(paired_insert)
    start = scene.step_count
    rng = np.random.default_rng(110)
    for shift in (0., .005):
        truth = {k: {c: robot.project([t, entries[k] + [shift, 0, 0]], c) for c in robot.CAMERAS}
                 for k, t in tips.items()}
        images = {c: np.maximum.reduce([_corner_image(m[c]) for m in truth.values()])
                  for c in robot.CAMERAS}
        monkeypatch.setattr(robot, "image", lambda name, *, step, images=images: images[name])
        marks = {k: {c: rc + rng.uniform(-2., 2., rc.shape) for c, rc in group.items()}
                 for k, group in truth.items()}
        opts = dict(args, target=entries["first"] + [shift, 0, 0], paired_views=marks, preview=True)
        result = robot.insert(**opts, refine=True)
        assert result["alignment"] == ("aligned" if shift == 0 else "offset")
        assert result["feasible"] == (shift == 0)
        assert all(p["refined"] and p["pixel_error_px"] >= .5
                   for p in result["pair_alignment"]["pairs"])
        marks["second"]["cam_head"] += [18, 0]
        refused = robot.insert(**opts, refine=True)
        assert not refused["feasible"] and refused["alignment"] == "unknown"
    assert scene.step_count == start


def test_corners_refine_only_with_agreement_in_original_images(world, tmp_path, monkeypatch):
    robot, _, scene, tips, _, args = _measured_insert_case(world, tmp_path, paired=False)
    start = scene.step_count
    step, axis = args["step"], args["direction"]
    tip = tips["first"]
    truth = {c: robot.project([tip, tip - [0, 0, .05]], c) for c in ("cam_head", "cam_right_wrist")}
    marks = {c: np.rint(rc) for c, rc in truth.items()}

    images = {c: _corner_image(rc) for c, rc in truth.items()}
    monkeypatch.setattr(robot, "image", lambda name, *, step: images[name])
    raw = robot.approach_gap(marks, axis, step=step, tolerance=.003)
    refined = robot.approach_gap(marks, axis, step=step, tolerance=.003, refine=True)
    assert raw["alignment"] == "uncertain" and refined["alignment"] == "aligned"
    assert refined["refined"] and .5 <= refined["pixel_error_px"] < raw["pixel_error_px"]
    assert abs(refined["gap_m"] - .05) < .0003
    for image in (_corner_image(truth["cam_head"] + [0., 1.4]), np.zeros_like(images["cam_head"])):
        images["cam_head"] = image
        fallback = robot.approach_gap(marks, axis, step=step, tolerance=.003, refine=True)
        assert not fallback["refined"] and fallback["refinement_reason"]
        assert fallback["pixel_error_px"] == 2. and fallback["gap_m"] == raw["gap_m"]
    assert scene.step_count == start


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("preview", [False, True])
def test_insert_visual_refinement_preserves_current_witness(world, tmp_path, paired, preview):
    robot, _, scene, tips, entries, args = _measured_insert_case(world, tmp_path, paired=paired)
    # Both observations differ from nominal by 0.5 mm inside 3 mm clearance.
    shift = np.array([.0005, 0., 0.])
    observed = {name: p + shift for name, p in entries.items()}
    args.update(_insert_marks(robot, {name: p + shift for name, p in tips.items()}, observed))
    before = scene.step_count
    if preview:
        plan = robot.insert(**args, preview=True)
        assert plan["phase"] == "advance"
        assert plan["feasible"] is True and plan["predicted_reached"] is True
    _witness_insert(robot, observed)
    assert robot.insert(**args)["reached"]
    assert scene.step_count > before


@pytest.mark.parametrize("changed", [{}, {"depth": .015}, {"direction": [.001, 0, -1]}, {"tolerance": .0029}])
def test_changed_measurement_at_same_endpoint_requires_a_new_witness(paired_insert, changed):
    robot, _, scene, tips, entries, args = paired_insert
    assert robot.insert(**args, **_insert_marks(robot, tips, entries), preview=True)["feasible"]
    _witness_insert(robot, entries)
    args.update(changed)
    shifted = entries if changed else {name: entry + [.0005, 0., 0.] for name, entry in entries.items()}
    args.update(_insert_marks(robot, tips, shifted))
    before = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        robot.insert(**args)
    assert scene.step_count == before
    _witness_insert(robot, shifted)
    assert robot.insert(**args)["reached"]


@pytest.mark.parametrize("paired", [False, True])
def test_staged_insert_needs_new_measurement_progress_and_contact(world, tmp_path, paired):
    robot, toolkit, scene, tips, entries, args = _measured_insert_case(world, tmp_path, paired=paired)
    original = _insert_marks(robot, tips, entries)
    _witness_insert(robot, entries)
    assert robot.insert(**args, **original)["reached"]
    before = scene.step_count
    next_step = robot.state().step
    next_args = dict(args, depth=.016, step=next_step)
    # Neither an old step nor simply replacing its number grants a second stroke.
    assert not robot.insert(**args, **original, preview=True)["feasible"]
    assert not robot.insert(**next_args, **original, preview=True)["feasible"]
    tip = np.array(robot.held_tip("right")["xyz"])
    moved = {name: tip + (pos - tips["first"]) for name, pos in tips.items()}
    updated = _insert_marks(robot, moved, entries)
    toolkit.state.on_delivery([dict(step=next_step, images={"cam_head": None, "cam_right_wrist": None})])()
    assert not robot.insert(**dict(args, step=next_step), **updated, preview=True)["feasible"]
    if paired:
        stalled = {**moved, "second": tips["second"]}
        stopped = robot.insert(**next_args, **_insert_marks(robot, stalled, entries), preview=True)
        assert not stopped["feasible"] and "progress" in stopped["reason"]
    assert robot.insert(**next_args, **updated, preview=True)["feasible"]
    with pytest.raises(ContactEvidenceRequired):
        robot.insert(**next_args, **updated)
    assert scene.step_count == before
    _witness_insert(robot, entries)
    result = robot.insert(**next_args, **updated)
    assert result["reached"] and result["estimated_depth"] == pytest.approx(.016, abs=.003)


@pytest.mark.parametrize("narrow_grip", [False, True])
def test_measured_insert_stops_for_observation_and_reviews_only_independent_issues(
    world, tmp_path, monkeypatch, narrow_grip
):
    from GCWM.openai_runtime import run_openai_agent

    scene = world[0]
    original_state = scene.state

    def measured_state():
        state = original_state()
        # A retained load keeps the pads apart. A nearly closed grip still warrants review.
        if not narrow_grip:
            state["right_ee_joint_state"] = [max(.5, scene.grip["right"])]
        return state

    monkeypatch.setattr(scene, "state", measured_state)
    robot, _, _, tips, entries, args = _measured_insert_case(world, tmp_path, paired=True)
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    args.update(_insert_marks(robot, tips, entries))
    tools._globals["stroke"] = args
    assert robot.insert(**args, preview=True)["feasible"]
    _witness_insert(robot, entries)
    calls = iter([
        ("python", {"code": "result = robo.insert(**stroke)\nrobo.wait(3)"}),
        ("finish", {"status": "success", "summary": "inspected"}),
    ])
    feedback = []

    def post(url, body, timeout):
        if body["model"] == "reviewer":
            assert narrow_grip
            context = json.loads(body["messages"][-1]["content"][0]["text"])
            assert "stopped_action" not in context
            advice = json.dumps(dict(advice="Check grip.", failure=None))
            return 200, {"choices": [{"message": {"content": advice}}]}
        assert body["model"] == "offline"
        name, params = next(calls)
        if name == "finish":
            feedback.append(next(json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"))
            assert any(part["type"] == "image_url" for part in body["messages"][-1]["content"])
        call = {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(params)}}
        return 200, {"choices": [{"message": {"tool_calls": [call]}}]}

    stats = run_openai_agent("test", [], tools, model="offline", base_url="offline", api_key=None,
                             out_dir=tmp_path / "run", max_turns=3, budget_s=60, transport=post,
                             execution_reviewer=True, execution_reviewer_model="reviewer")
    assert stats["status"] == "completed" and stats["review_requests"] == int(narrow_grip)
    assert feedback[0]["motion_pause"]["kind"] == "insert_observation"
    assert tools._globals["result"]["reached"]
    assert [r.kwargs["steps"] for r in robot._ledger.records if r.tool == "wait"] == [10]  # Final settle only.


def test_paired_insert_requires_each_declared_feature(paired_insert):
    robot, _, scene, tips, entries, args = paired_insert
    views = _insertion_views(robot, tips, entries)
    off = _insertion_views(robot, tips, {**entries, "second": entries["second"] + [0, .008, 0]})
    steps_before = scene.step_count
    for observation in (
        {"paired_views": off},
        {"paired_views": {"first": views["first"]}},
        {"paired_views": {"first": views["first"], "second": views["first"]}},
        {"views": views["first"]},
        {"tip_offset": [0, 0, -.04]},
        {},
    ):
        result = robot.insert(**args, **observation)
        assert not result["feasible"] and result["steps_used"] == 0, result
    assert scene.step_count == steps_before

    # Lateral errors of opposite signs cancel if a controller uses the midpoint.
    opposed = {name: entry + [0, dy, 0]
               for (name, entry), dy in zip(entries.items(), [.006, -.006], strict=True)}
    rejected = robot.insert(**{**args, "target": opposed["first"]},
                            paired_views=_insertion_views(robot, tips, opposed))
    assert not rejected["feasible"] and scene.step_count == steps_before

    # The named reference remains first even when the observation mapping is reordered.
    views = {"second": views["second"], "first": views["first"]}
    plan = robot.insert(**args, paired_views=views, preview=True)
    assert plan["feasible"] and scene.step_count == steps_before, plan
    assert all(pair["aligned"] for pair in plan["pair_alignment"]["pairs"])
    shallow = robot.insert(**{**args, "depth": plan["measurement"]["error_m"] / 2}, paired_views=views)
    assert shallow["pair_alignment"]["aligned"] and "depth" in shallow["reason"]
    assert not shallow["feasible"] and scene.step_count == steps_before
    with pytest.raises(ContactEvidenceRequired):
        robot.insert(**args, paired_views=views)
    assert scene.step_count == steps_before
    _witness_insert(robot, entries)
    result = robot.insert(**args, paired_views=views)
    assert result["reached"] and result["steps_used"] > 0, result
    assert result["status"] == "needs_verification" and scene.step_count > steps_before


def test_paired_insert_rechecks_at_endpoint_after_wrist_rotation(paired_insert):
    robot, toolkit, scene, tips, entries, args = paired_insert
    old_views = _insertion_views(robot, tips, entries)
    before = robot.state().right
    assert robot.move_to(before.tcp_pos, yaw=before.yaw + 12).reached
    after = robot.state()
    steps_before = scene.step_count
    for label_step in (args["step"], after.step):
        # Even relabelling the pixels with the new step cannot use undelivered views.
        stale = robot.insert(**{**args, "step": label_step}, paired_views=old_views)
        assert not stale["feasible"] and stale["steps_used"] == 0, stale
    assert scene.step_count == steps_before

    rotation = kin.rot_from_quat(after.right.eef_quat) @ kin.rot_from_quat(before.eef_quat).T
    rotated = {name: after.right.tcp_pos + rotation @ (tip - before.tcp_pos) for name, tip in tips.items()}
    views = _insertion_views(robot, rotated, entries)
    toolkit.state.on_delivery([dict(step=after.step, images=dict.fromkeys(views["first"]))])()
    # Turning around the first pin leaves it aligned while the second swings off its hole.
    mismatch = robot.insert(**{**args, "step": after.step}, paired_views=views)
    assert not mismatch["feasible"] and scene.step_count == steps_before, mismatch
    assert robot.move_to(before.tcp_pos, yaw=before.yaw).reached
    fixed = robot.state()
    rotation = kin.rot_from_quat(fixed.right.eef_quat) @ kin.rot_from_quat(before.eef_quat).T
    corrected = {name: fixed.right.tcp_pos + rotation @ (tip - before.tcp_pos) for name, tip in tips.items()}
    views = _insertion_views(robot, corrected, entries)
    toolkit.state.on_delivery([dict(step=fixed.step, images=dict.fromkeys(views["first"]))])()
    plan = robot.insert(**{**args, "step": fixed.step}, paired_views=views, preview=True)
    assert plan["feasible"], plan


@pytest.mark.parametrize("reported", [True, False], ids=["reported-slip", "observed-slip"])
def test_paired_insert_requires_new_tip_offset_after_slip(paired_insert, reported):
    robot, _, scene, tips, entries, args = paired_insert
    steps_before = scene.step_count
    views = _insertion_views(robot, tips, entries)
    # Axial slip preserves lateral alignment of both pairs and still invalidates the tip offset.
    shifted = {name: tip + [0, 0, .012] for name, tip in tips.items()}
    moved_views = _insertion_views(robot, shifted, entries)
    if reported:
        robot.held_tip("right", clear=True)
    else:
        drift = robot.insert(**args, paired_views=moved_views)
        assert not drift["feasible"] and drift["steps_used"] == 0, drift
    assert not robot.contact_view("right", tips["first"], args["target"])["feasible"]
    for old in ({"paired_views": views}, {"tip_offset": [0, 0, -.04]}):
        result = robot.insert(**args, **old)
        assert not result["feasible"] and result["steps_used"] == 0, result

    marks = {cam: pair[0] for cam, pair in moved_views["first"].items()}
    assert robot.held_tip("right", {"cam_head": marks["cam_head"]}, step=args["step"])["status"] == "unknown"
    updated = robot.held_tip("right", marks, step=args["step"])
    assert updated["tip_offset"] == pytest.approx([0, 0, -.028])
    assert not robot.insert(**args)["feasible"]
    plan = robot.insert(**args, paired_views=moved_views, preview=True)
    assert plan["feasible"] and scene.step_count == steps_before, plan


def test_paired_insert_release_and_subsequent_single_tip_slip(paired_insert):
    robot, toolkit, _, tips, _, args = paired_insert
    robot.set_gripper("right", robot.OPEN)
    robot.set_gripper("right", robot.CLOSE)
    args["step"] = robot.state().step
    offset = [0, 0, -.04]
    plan = robot.insert(**args, tip_offset=offset, preview=True)
    assert plan["feasible"], plan
    robot.held_tip("right", clear=True)
    for extra in ({"tip_offset": offset}, {}):
        stopped = robot.insert(**args, **extra)
        assert not stopped["feasible"] and stopped["steps_used"] == 0
        if extra:
            assert "Remeasure" in stopped["reason"] and "After slip" not in stopped["reason"]
    tip = tips["first"] + [0, 0, .012]
    marks = {cam: robot.project(tip, cam) for cam in ("cam_head", "cam_right_wrist")}
    assert robot.held_tip("right", marks, step=args["step"])["status"] == "unknown"
    toolkit.state.on_delivery([dict(step=args["step"], images=dict.fromkeys(marks))])()
    assert robot.held_tip("right", marks, step=args["step"])["status"] == "measured"
    stale = robot.insert(**args, tip_offset=offset, preview=True)
    assert not stale["feasible"] and stale["steps_used"] == 0
    assert "same registered point" in stale["reason"] and "After slip" not in stale["reason"]
    current = robot.insert(**args, use_held_tip=True, preview=True)
    assert current["feasible"] and current["estimated_tip_xyz"] == pytest.approx(tip)


def test_locate_describes_geometry_without_prescribing_a_grasp():
    knowledge = knowledge_text(get_adapter("robodojo_xpl_rgb").knowledge)
    for robot, pose in ((RobodojoRobot, ObjectPose), (RobodojoOfficialColourRobot, ObjectSight)):
        assert "grasp_yaw" not in pose.__dataclass_fields__
        assert "grasp_yaw" not in robot.SUMMARY_KEYS
        assert robot.SUMMARY_KEYS.count("long_axis_deg") == 1
        docs = "\n".join((knowledge, api_reference(robot), robot.locate.__doc__, pose.__doc__))
        assert "long_axis_deg" in docs
        for hint in ("grasp_yaw", "For a top grasp", "top_z +", "locate it again from above"):
            assert hint not in docs


def test_the_reference_and_the_knowledge_of_the_colour_robot_promise_no_depth():
    adapter = get_adapter("robodojo_xpl_rgb")
    reference = api_reference(adapter.robot_cls)
    for method in ("project", "intersect_plane", "triangulate", "approach_gap", "contact_view", "check_projection", "preview_both", "preview_routes",
                   "protect", "unprotect", "payload", "clear_payload", "scene"):
        assert f"robo.{method}(" in reference
    assert "there is no depth image" in reference and "views" in reference
    assert "sim_frames(step: int = -1, *, sim_step: int | None = None)" in reference
    assert "through the depth image" not in reference
    knowledge = knowledge_text(adapter.knowledge)
    assert "no depth image" in knowledge and "pi0_pick" not in knowledge
    assert "`views >= 2`" in knowledge
    assert adapter.host == "GCWM.hosts.xpolicylab_robodojo"


# -- the bridge to XPolicyLab's evaluation client ---------------------------------------------


def _deploy():
    path = Path(__file__).resolve().parents[2] / "deploy.py"
    spec = importlib.util.spec_from_file_location("robodojo_adapter_deploy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TaskEnv:
    """What deploy.py uses of RoboDojo's evaluation environment."""

    def __init__(self, scene: Scene, step_lim: int, solved_at: int | None = None) -> None:
        self.scene, self.step_lim, self.solved_at = scene, step_lim, solved_at
        self.take_action_cnt, self.success, self.end_flag = [0], [True], [False]
        self.task_name, self.eval_seed, self.env_seeds = "stack_blocks", 0, [3]
        self.final_checks = 0

    def get_obs(self):
        return self.scene.get_obs()

    def take_action(self, action):
        self.take_action_cnt[0] += 1
        self.scene.step(action)
        self.is_episode_end()

    def get_running_env_idx_list(self):
        return [] if self.end_flag[0] else [0]

    def is_episode_end(self):
        if self.end_flag[0]:
            return True
        final = self.take_action_cnt[0] >= self.step_lim or not self.success[0]
        self.final_checks += final
        if self.solved_at is not None and self.take_action_cnt[0] >= self.solved_at:
            self.end_flag[0], self.success[0] = True, True
        elif final:
            self.end_flag[0], self.success[0] = True, False
        return self.end_flag[0]


class PolicyModel:
    """XPolicyLab's ``Model`` at its thinnest: every call goes to a :class:`xb.Bridge`."""

    def __init__(self, bridge: xb.Bridge) -> None:
        self.bridge = bridge

    def reset(self) -> None:
        self.bridge.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        self.bridge.update_obs(obs)

    def get_action(self) -> list[dict[str, Any]]:
        return self.bridge.get_action()

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        self.bridge.episode_end(result)
        return True


class Client:
    """XPolicyLab's model client, calling the policy model in the same process."""

    def __init__(self, model: Any, *, identity=None) -> None:
        self.model = model
        self.identity = identity
        self.calls: list[str] = []

    def call(self, func_name=None, obs=None):
        self.calls.append(func_name)
        # the protocol's own messages; any other name is a method of the model
        method = getattr(self.model, {"trial_end": "on_trial_end"}.get(func_name, func_name))
        if func_name == "update_obs" and self.identity:
            obs = {**obs, "additional_info": {**obs.get("additional_info", {}), "robodojo_go_identity": self.identity}}
        return method() if obs is None else method(obs)


def _episode(task_env: TaskEnv, poll_s: float = 0.05):
    bridge = xb.Bridge(poll_s=poll_s)
    client = Client(PolicyModel(bridge))
    thread = threading.Thread(
        target=_deploy().eval_one_episode, args=(task_env, client), daemon=True
    )
    thread.start()
    bridge.first_obs(5.0, alive=thread.is_alive)
    return bridge, client, thread


def test_the_tools_step_roboDojos_client_through_the_bridge(tmp_path):
    scene = Scene([CUBE, BOWL])
    task_env = TaskEnv(scene, step_lim=200)
    bridge, client, thread = _episode(task_env)
    env = xb.BridgeEnv(bridge)
    assert env.get_status() == {"step": 0, "step_limit": 200}
    toolkit = native.NativeToolkit(
        env, Segmenter(scene), tmp_path, verdict=lambda: bool((bridge.over or {}).get("success"))
    )
    backend = native.NativeBackend(toolkit)
    moved = backend.execute_tool(
        "move_pose", {"xyz": [0.25, 0.0, 0.95], "arm": "right", "pitch": 45}
    )
    assert moved["log"]["result"]["reached"] is True
    frame_root = tmp_path / "steps" / "0001"
    robot = get_adapter("robodojo_xpl_rgb").robot_cls(backend)
    assert frame_root.exists()
    assert robot.sim_frames(step=1) == []
    frames = toolkit.state.candidates(1)
    assert len(frames) == moved["log"]["result"]["steps_used"]
    toolkit.state.on_delivery(frames[-1:])()
    manifest = json.loads((frame_root / "frames.json").read_text(encoding="utf-8"))
    assert len(manifest) == len(frames)
    sim_frames = robot.sim_frames(step=1, sim_step=len(frames))
    assert len(sim_frames) == 1 and sim_frames[0]["sim_step"] == len(frames)
    assert set(sim_frames[0]["images"]) == set(CAMERAS)
    assert all(image.shape == (480, 640, 3) for image in sim_frames[0]["images"].values())
    assert robot.image("cam_head", step=1).shape == (480, 640, 3)
    assert task_env.take_action_cnt[0] == backend.env_steps() == moved["log"]["result"]["steps_used"]
    robot.move_to([0.24, 0.0, 0.94], arm="right", pitch=45)
    record = robot._ledger.records[-1]
    assert record.summary["step"] == 2
    agent_tools = ArmToolkit(robot, workspace=tmp_path / "policy", images="on-sim-step")
    result = agent_tools._attach_images({}, True, {}, [record])
    assert result.images and result.result["images"][0].startswith("step_0002_sim_001_")
    assert backend.solved() is False and thread.is_alive()
    backend.conclude()  # the program has finished: RoboDojo judges the scene as it stands
    thread.join(5.0)
    assert not thread.is_alive() and task_env.final_checks == 1
    assert bridge.over["success"] is False and backend.solved() is False
    assert client.calls[0] == "reset" and client.calls[-1] == "trial_end"
    assert "wait" not in client.calls
    # nothing more can be done once it is over
    late = backend.execute_tool("grip", {"arm": "right", "gripper": 1})
    assert late["truncated"] is True and late["log"]["result"]["steps_used"] <= 1


def test_client_can_solve_during_finish_hold(tmp_path):
    scene = Scene([CUBE])
    task_env = TaskEnv(scene, step_lim=200, solved_at=3)
    bridge, _, thread = _episode(task_env)
    toolkit = native.NativeToolkit(xb.BridgeEnv(bridge), Segmenter(scene), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(toolkit))
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="none")
    assert tools.execute_tool("finish", {"status": "success", "summary": "placed"}).ok
    thread.join(5)
    assert not thread.is_alive() and bridge.over["success"]
    assert tools.finish["summary"] == "placed"
    assert tools.finish["final_hold"] == {"steps_used": 3, "truncated": True}
    assert tools.turns[-1]["env_steps"] == task_env.take_action_cnt[0] == 3


def test_final_observation_before_verdict_does_not_count_an_unconsumed_hold(tmp_path):
    scene = Scene([CUBE])
    bridge = xb.Bridge(poll_s=.05)

    def observe():
        obs = scene.get_obs()
        obs["additional_info"] = {xb.STATUS_KEY: scene.get_status()}
        bridge.update_obs(obs)

    observe()
    toolkit = native.NativeToolkit(xb.BridgeEnv(bridge), Segmenter(scene), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(toolkit))
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="none")
    thread = threading.Thread(target=tools.execute_tool,
                              args=("finish", {"status": "success", "summary": "placed"}), daemon=True)
    thread.start()
    for _ in range(3):
        with bridge._cv:
            assert bridge._cv.wait_for(lambda: bridge._action is not None, 5)
        scene.step(bridge.get_action()[0])
        observe()
    with bridge._cv:
        assert bridge._cv.wait_for(lambda: bridge._action is not None, 5)
    bridge.episode_end({"success": True, "executed_action_steps": 3})
    thread.join(5)
    assert not thread.is_alive() and bridge._action is None
    assert tools.finish["final_hold"] == {"steps_used": 3, "truncated": True}


def test_the_client_ends_the_episode_itself_when_the_task_is_solved(tmp_path):
    scene = Scene([CUBE])
    task_env = TaskEnv(scene, step_lim=200, solved_at=3)
    bridge, _client, thread = _episode(task_env)
    env = xb.BridgeEnv(bridge)
    for expected_done in (False, False, True):
        _obs, _reward, done, info = env.step(
            {
                f"{arm}_{part}": ([0.0] * 6 if part == "arm_joint_state" else [1.0])
                for arm in kin.ARMS
                for part in ("arm_joint_state", "ee_joint_state")
            }
        )
        assert done is expected_done
    thread.join(5.0)
    assert bridge.over["success"] is True and bridge.over["step"] == 3
    assert info["status"]["over"] is True and info["status"]["step_limit"] == info["status"]["step"]
    with pytest.raises(xb.EpisodeOver):
        bridge.step({})


def test_bridge_frames_save_any_available_camera_as_immutable_images(tmp_path):
    from io import BytesIO

    from PIL import Image

    bridge = xb.Bridge()
    events = []
    bridge.subscribe_frames(events.append)
    first = {
        camera: {"color": np.full((4, 6, 3), index + 10, dtype=np.uint8)}
        for index, camera in enumerate(CAMERAS)
    }
    bridge.update_obs({"vision": first, "state": {"left_ee_joint_state": np.array([[0.125]])}})
    for camera in first.values():
        camera["color"][:] = 255
    bridge.update_obs({"vision": {
        "cam_head": {"color": None},
        "cam_left_wrist": None,
        "cam_right_wrist": {"color": np.full((4, 6, 3), 23, dtype=np.uint8)},
    }})
    bridge.update_obs({"vision": {"cam_head": {"color": None}}})

    assert len(events) == 2
    assert set(events[0]["images"]) == set(CAMERAS)
    assert set(events[1]["images"]) == {"cam_right_wrist"}
    steps = native.Steps(tmp_path)
    steps.record({}, {})
    for event in events:
        steps.record_sim_frame(0, event)
    assert [f["openings"] for f in steps.frame_info(0)] == [{"left": 0.125}, {}]
    assert steps.sim_frames(0) == []
    steps.on_delivery(steps.candidates(0))()
    frames = steps.sim_frames(0)
    assert len(frames) == 2
    assert set(frames[0]["images"]) == set(CAMERAS)
    assert set(frames[1]["images"]) == {"cam_right_wrist"}
    for index, camera in enumerate(CAMERAS):
        with Image.open(BytesIO(frames[0]["images"][camera])) as image:
            np.testing.assert_array_equal(np.asarray(image), index + 10)
    with Image.open(BytesIO(frames[1]["images"]["cam_right_wrist"])) as image:
        np.testing.assert_array_equal(np.asarray(image), 23)


def test_get_action_does_not_keep_the_client_waiting_while_the_program_thinks():
    bridge = xb.Bridge(poll_s=0.02)
    model = PolicyModel(bridge)
    model.update_obs({"state": {}, "vision": {}})
    assert model.get_action() == xb.WAIT
    assert xb.STATUS_KEY == "robodojo"
    bridge.finish()
    assert model.get_action() == []
    deploy = _deploy()
    assert deploy._waiting(xb.WAIT) and not deploy._waiting([]) and not deploy._waiting([{"a": 1}])


# -- the adapter's model.py: XPolicyLab starts the policy server, the episode runs inside it --


def _adapter_model(monkeypatch):
    """integrations/xpolicylab/GCWM/model.py, over XPolicyLab's template as it is."""

    import sys
    import types

    package = types.ModuleType("XPolicyLab")
    template = types.ModuleType("XPolicyLab.model_template")

    class ModelTemplate:
        def __init__(self) -> None:
            self.model = None

        def update_obs(self, obs):
            raise NotImplementedError

        def get_action(self):
            raise NotImplementedError

        def reset(self):
            pass

    template.ModelTemplate = ModelTemplate
    package.model_template = template
    utils = types.ModuleType("XPolicyLab.utils")
    # Keep the real result directory and prompt helpers alongside the stub robot metadata.
    utils.__path__ = [str(Path(__file__).resolve().parents[4] / "utils")]
    process_data = types.ModuleType("XPolicyLab.utils.process_data")
    robots = {
        "arx_x5": {"arm_dim": [6, 6], "ee_dim": [1, 1]},
        "franka": {"arm_dim": [7], "ee_dim": [1]},
    }
    process_data.get_robot_action_dim_info = robots.__getitem__
    utils.process_data = process_data
    package.utils = utils
    monkeypatch.setitem(sys.modules, "XPolicyLab", package)
    monkeypatch.setitem(sys.modules, "XPolicyLab.model_template", template)
    monkeypatch.setitem(sys.modules, "XPolicyLab.utils", utils)
    monkeypatch.setitem(sys.modules, "XPolicyLab.utils.process_data", process_data)
    path = Path(__file__).resolve().parents[2] / "model.py"
    spec = importlib.util.spec_from_file_location("robodojo_adapter_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _adapter_result_dirs(root):
    # The catalog alias and opaque workspace may refer to the same physical run.
    return {path.parent.resolve() for path in root.rglob("result.json")}


def test_the_adapters_model_runs_an_episode_for_each_reset(monkeypatch, tmp_path):
    from GCWM import play

    played: list[dict[str, Any]] = []

    def play_episode(cell, out_dir, **kwargs):
        # what GCWM.play does with the host, without a model: boot, move, conclude
        host = get_adapter(kwargs["robot"]).host_module()
        toolkit, daemons = host.boot(cell, out_dir, env_only=True, **kwargs["boot_options"])
        backend = host.make_backend(toolkit)
        moved = backend.execute_tool(
            "move_pose", {"xyz": [0.25, 0.0, 0.95], "arm": "right", "pitch": 45}
        )
        backend.conclude()
        played.append(
            {
                "cell": cell,
                "robot": kwargs["robot"],
                "primitives": kwargs.get("primitives"),
                "steps": moved["log"]["result"]["steps_used"],
                "daemons": daemons,
                "success": backend.solved(),
            }
        )
        return {"status": "completed", "environment_success": backend.solved(), "task": cell.task}

    monkeypatch.setattr(play, "play_episode", play_episode)
    module = _adapter_model(monkeypatch)
    model = module.Model(
        {
            "poll_s": 0.05,
            "model": "some-model",
            "env_cfg_type": "arx_x5",
            "result_dir": tmp_path,
            "robot": "robodojo_xpl_rgb",  # the scene below sends no depth
            "task_name": "stack_blocks",  # what XPolicyLab starts the policy server with
            "seed": 0,
        }
    )
    client = Client(model)
    deploy = _deploy()
    for solved_at in (None, 3):  # two episodes in a row, as RoboDojo's client runs them
        task_env = TaskEnv(Scene([CUBE]), step_lim=200, solved_at=solved_at)
        task_env.task_name = "the evaluator's task"  # never read by the policy side
        deploy.eval_one_episode(task_env, client)  # returns: nothing is left waiting
        model._episode.join(5.0)
        assert not model._episode.is_alive()
        last = played[-1]
        # the task's name is the server's own; the layout is the evaluator's and stays there
        assert last["cell"].task == "stack_blocks" and last["cell"].seed == -1
        assert last["robot"] == "robodojo_xpl_rgb" and last["primitives"] is None
        assert last["daemons"] == []  # XPolicyLab started the pair, the host started nothing
        assert last["success"] is (solved_at is not None)
        assert task_env.take_action_cnt[0] == (last["steps"] if solved_at is None else solved_at)
    assert len(played) == 2 and [r["environment_success"] for r in model.results] == [False, True]


@pytest.mark.parametrize("paired", [False, True])
def test_an_episode_under_the_adapter_runs_the_real_loop(monkeypatch, tmp_path, paired):
    """Exercise model.py through the first real request assembly, with and without a demo."""

    import base64
    import io
    from PIL import Image
    from GCWM import openai_runtime as orun
    from GCWM.demonstrations import Demonstrations
    from GCWM.hosts import sam3_local

    scene = DepthScene([CUBE])
    demo = io.BytesIO()
    Image.new("RGB", (24, 16), "purple").save(demo, format="JPEG")
    lookups = []

    def query(self):
        lookups.append(self.task)
        if len(lookups) > 1:
            return {"available": False}, []
        return {"available": True}, [("official_demo_001_overview.jpg", None, demo.getvalue())]

    monkeypatch.setattr(Demonstrations, "query", query)

    def reply(name: str, arguments: dict[str, Any], call_id: str) -> dict[str, Any]:
        call = {"name": name, "arguments": json.dumps(arguments)}
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": call_id, "type": "function", "function": call}],
        }
        return {
            "choices": [{"message": message, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    motion = (
        "robo.move_both(left=dict(xyz=[-0.25, -0.15, 0.90], pitch=90), "
        "right=dict(xyz=[0.25, 0.0, 0.95], pitch=45))"
        if paired else "robo.move_to([0.25, 0.0, 0.95], arm='right', pitch=45)"
    )
    registration = ("import harness\np = harness.Plan()\nrobo.objects(['the cube'])\n"
                    "p.add_milestone('approach', target='gripper reaches approach pose', refs=['the cube'])\n")
    cell = (registration +
            f"seen = robo.locate('the cube')\nmoved = {motion}\nprint(seen.found, moved.reached)\n")
    if paired:
        cell += "assert moved.reached and moved.left.reached and moved.right.reached\n"
    replies = [
        reply("python", {"code": cell}, "c1"),
        reply("python", {"code": "harness.Verify().check(1, ok=True, evidence='Gripper reached the observed pose.')"}, "verify"),
        reply("finish", {"status": "success", "summary": "moved"}, "c2"),
    ]
    sent: list[dict[str, Any]] = []
    openings = []
    tool_schemas = []

    def transport(api_key):
        def post(url, body, timeout_s):
            if not any(t["function"]["name"] == "python" for t in body.get("tools", [])):
                assert body["model"] == "some-model"  # No review override: follow the actor.
                assert [m["role"] for m in body["messages"]] == ["system", "user"]
                context = json.loads(body["messages"][1]["content"][0]["text"])
                if "actor_claim" in context:
                    assert context["milestone"]["refs"] == ["O1"]
                    assert context["scene"]["objects"] == {"O1": "the cube"}
                verdict = json.dumps({"verdict": "approved", "reason": "Gripper is at the approach pose."}
                                     if "actor_claim" in context else
                                     {"approved": True, "reason": "The obstruction prevents further progress."})
                return 200, {"choices": [{"message": {"content": verdict}, "finish_reason": "stop"}]}
            user = body["messages"][0]
            assert user["role"] == "user" and all(m["role"] != "system" for m in body["messages"])
            openings.append(deepcopy(user["content"]))
            tool_schemas.append(json.dumps(body["tools"], ensure_ascii=False))
            sent.append({"url": url, "model": body["model"], "max_tokens": body.get("max_tokens")})
            return (200, replies.pop(0)) if replies else (400, "unexpected request")

        return post

    monkeypatch.setattr(orun, "httpx_transport", transport)
    loaded: list[Any] = []

    def load(checkpoint=None, cuda_device=None):
        loaded.append(Segmenter(scene))
        return loaded[-1]

    monkeypatch.setattr(sam3_local, "LocalSam3", load)
    monkeypatch.setattr(sam3_local, "_SHARED", {})
    monkeypatch.setenv("OPENAI_BASE_URL", "http://provider.test/v1")
    monkeypatch.chdir(tmp_path)  # an episode moves into its workspace; pytest moves back
    module = _adapter_model(monkeypatch)
    cfg = {
        "poll_s": 0.05,
        "model": "some-model",
        "env_cfg_type": "arx_x5",
        "result_dir": "results",
        "max_turns": 5,
        "openai_options": {"max_tokens": 64, "nudges": 2},
    }
    model = module.Model(cfg)
    task_env = TaskEnv(scene, step_lim=200)
    identity = {"simulation_run_id": "sim_first", "policy_session_id": "session_first"}
    _deploy().eval_one_episode(task_env, Client(model, identity=identity))
    # the client is answered when the episode's record is written: nothing left to wait for
    assert not model._episode.is_alive() and replies == []
    assert [r["status"] for r in model.results] == ["completed"]
    assert sent[0] == {
        "url": "http://provider.test/v1/chat/completions",
        "model": "some-model",
        "max_tokens": 64,
    }
    out, = _adapter_result_dirs(model.result_dir)
    metadata = json.loads((out / "batch_runtime.json").read_text(encoding="utf-8"))
    assert (model.result_dir / metadata["result_relative_dir"]).resolve() == out
    assert all(metadata[k] == v for k, v in identity.items())
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["robot"] == "robodojo_xpl_rgb" and result["finish"]["status"] == "success"
    assert result["finish"]["final_hold"] == dict(steps_used=10, truncated=False)
    assert len(sent) == 3
    assert len(lookups) == 1
    assert result["prompt"]["opening_demo"] == "official_demo_001_overview.jpg"
    prompt, live_label, live, demo_label, reference = openings[0]
    fixed, task = prompt["text"].split("\n\n# Task card\n")
    assert "## Fixed camera intrinsics" in fixed and "## Task\n" in task
    assert "Demo grid attached" in prompt["text"]
    assert (out / "prompt.txt").read_text(encoding="utf-8") == prompt["text"]
    assert "before writing milestones" in demo_label["text"]
    assert "LIVE opening" in live_label["text"] and "OFFICIAL DEMO" in demo_label["text"]
    assert live["type"] == reference["type"] == "image_url"
    assert live != reference
    assert openings[0] == openings[1] == openings[2]
    assert tool_schemas[0] == tool_schemas[1] == tool_schemas[2]
    assert base64.b64decode(reference["image_url"]["url"].split(",")[1]) == demo.getvalue()
    recorded = json.loads((out / "messages.json").read_text(encoding="utf-8"))
    assert recorded[0]["role"] == "user"
    saved = recorded[0]["content"]
    assert saved[0] == prompt
    assert saved[3] == demo_label
    assert Path(saved[4]["image_ref"]).read_bytes() == demo.getvalue()
    assert result["host"]["boot_options"] == {"bridge": "<Bridge>"}
    assert result["environment_success"] is False and result["status"] == "completed"
    assert result["env_steps"] == task_env.take_action_cnt[0] > 0
    (turn,) = [
        t for t in json.loads((out / "tool_turns.json").read_text(encoding="utf-8"))
        if t["tool"] == "python" and t["moved"]
    ]
    assert turn["ok"] is True and turn["moved"] is True
    # the next episode of the same server: SAM3 is the one already loaded
    replies.append(reply("python", {"code": registration}, "setup"))
    replies.append(reply("give_up", {"reason": "An obstruction blocks the remaining work."}, "c3"))
    second_identity = {"policy_session_id": "session_second"}
    _deploy().eval_one_episode(TaskEnv(scene, step_lim=200), Client(model, identity=second_identity))
    model._episode.join(30.0)
    assert len(model.results) == 2 and len(loaded) == 1
    assert len(lookups) == 2
    assert sum(p["type"] == "image_url" for p in openings[-1]) == 1
    assert openings[-1][0]["text"].startswith(fixed + "\n\n# Task card\n")
    archives = _adapter_result_dirs(model.result_dir)
    assert out in archives
    second, = archives - {out}
    metadata = json.loads((second / "batch_runtime.json").read_text(encoding="utf-8"))
    assert metadata["policy_session_id"] == second_identity["policy_session_id"]
    assert metadata["simulation_run_id"] == ""
    assert (model.result_dir / metadata["result_relative_dir"]).resolve() == second
    abandoned = json.loads((second / "result.json").read_text(encoding="utf-8"))
    assert openings[-1][0]["text"].endswith("## Task\n\n" + abandoned["task_language"].strip())
    assert abandoned["finish"]["status"] == "abandoned" and abandoned["finish"]["home"]["reached"]
    assert abandoned["status"] == "completed" and not abandoned["environment_success"]
    assert abandoned["reason"] == abandoned["finish"]["give_up_review"]["reason"]


def test_remote_sam3_client_preserves_segmentation_result(monkeypatch):
    import base64
    import io
    import urllib.request

    from PIL import Image

    mask = io.BytesIO()
    Image.fromarray(np.array([[255, 0], [0, 255]], dtype=np.uint8)).save(mask, format="PNG")
    reply = json.dumps(
        {
            "found": True,
            "score": 0.8,
            "box": [1.0, 2.0, 3.0, 4.0],
            "mask_png": base64.b64encode(mask.getvalue()).decode("ascii"),
            "reason": None,
        }
    ).encode()
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return reply

    def urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data)
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    result = RemoteSam3("http://127.0.0.1:25552", timeout_s=12).segment(
        image, text_prompt="the cube", min_score=0.3
    )

    assert captured["url"] == "http://127.0.0.1:25552/v1/sam3/segment"
    assert captured["timeout"] == 12
    assert captured["body"]["text_prompt"] == "the cube"
    assert np.array_equal(result.mask, [[True, False], [False, True]])
    assert result.found and result.score == 0.8 and result.box == [1.0, 2.0, 3.0, 4.0]

    from GCWM.hosts import sam3_local

    monkeypatch.setenv("GCWM_SAM3_API_URL", "http://127.0.0.1:25552")
    monkeypatch.setattr(sam3_local, "_SHARED", {})
    monkeypatch.setattr(
        sam3_local,
        "LocalSam3",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("local model loaded")),
    )
    shared = sam3_local.shared()
    assert isinstance(shared, RemoteSam3) and shared is sam3_local.shared()


def test_a_trial_the_client_ends_is_wrapped_up_without_another_request(monkeypatch, tmp_path):
    """RoboDojo ends an episode the moment its check passes, mid-program.  The verdict's
    acknowledgement then waits for the episode's record: a request to the model at that
    point (and a rate limit on it) once held it past the client's timeout, and the trial
    the client had just judged solved was not recorded."""

    from GCWM import openai_runtime as orun
    from GCWM.hosts import sam3_local

    scene = DepthScene([CUBE])
    cell = ("import harness\nrobo.objects(['cube'])\n"
            "harness.Plan().add_milestone(target='approach', refs=['cube'])\n"
            "moved = robo.move_to([0.25, 0.0, 0.95], arm='right', pitch=45)\nprint(moved.reached)\n")
    call = {"name": "python", "arguments": json.dumps({"code": cell})}
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": call}],
    }
    replies = [{"choices": [{"message": message, "finish_reason": "tool_calls"}], "usage": {}}]
    asked: list[list[str]] = []

    def transport(api_key):
        def post(url, body, timeout_s):
            asked.append([item["role"] for item in body["messages"]])
            return (200, replies.pop(0)) if replies else (429, "")  # a second request would stall

        return post

    monkeypatch.setattr(orun, "httpx_transport", transport)
    monkeypatch.setattr(sam3_local, "LocalSam3", lambda checkpoint=None, cuda_device=None: None)
    monkeypatch.setattr(sam3_local, "_SHARED", {})
    monkeypatch.setenv("OPENAI_BASE_URL", "http://provider.test/v1")
    monkeypatch.chdir(tmp_path)
    module = _adapter_model(monkeypatch)
    cfg = {"poll_s": 0.05, "model": "some-model", "result_dir": "results", "wrap_up_s": 20.0}
    model = module.Model({**cfg, "env_cfg_type": "arx_x5", "max_turns": 5})
    task_env = TaskEnv(scene, step_lim=200, solved_at=3)  # solved three actions into the move
    began = time.perf_counter()
    _deploy().eval_one_episode(task_env, Client(model))
    assert time.perf_counter() - began < 15.0  # the acknowledgement did not wait for a model
    assert not model._episode.is_alive() and asked == [["user"]]
    assert task_env.success == [True] and task_env.take_action_cnt[0] == 3
    out, = _adapter_result_dirs(model.result_dir)
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["environment_success"] is True and result["status"] == "completed"
    assert result["generation"]["requests"] == 1 and result["finish"] is None


def test_the_clients_trial_stands_when_the_verdict_cannot_be_delivered():
    class Deaf(Client):
        def call(self, func_name=None, obs=None):
            if func_name == "trial_end":
                raise TimeoutError("timeout waiting for MessageType.TRIAL_END_ACK")
            return super().call(func_name, obs)

    bridge = xb.Bridge(poll_s=0.05)
    task_env = TaskEnv(Scene([CUBE]), step_lim=200)
    thread = threading.Thread(
        target=_deploy().eval_one_episode,
        args=(task_env, Deaf(PolicyModel(bridge))),
        daemon=True,
    )
    thread.start()
    bridge.first_obs(5.0, alive=thread.is_alive)
    bridge.finish()  # the program has nothing to do
    thread.join(5.0)
    assert not thread.is_alive() and task_env.end_flag == [True]  # judged, and no exception


def test_the_adapter_runs_the_colour_robot_whatever_the_client_sends(monkeypatch, tmp_path):
    from GCWM import play

    robots: list[str] = []

    def play_episode(cell, out_dir, **kwargs):
        robots.append(kwargs["robot"])
        kwargs["boot_options"]["bridge"].finish()
        return {"status": "completed", "environment_success": False, "task": cell.task}

    monkeypatch.setattr(play, "play_episode", play_episode)
    module = _adapter_model(monkeypatch)
    cfg = {"poll_s": 0.05, "model": "some-model", "result_dir": tmp_path, "action_type": "joint"}
    # a depth image in the observation changes nothing: the adapter's robot does not read it
    for scene in (DepthScene([CUBE]), Scene([CUBE])):
        model = module.Model({**cfg, "env_cfg_type": "arx_x5"})
        model.reset()
        model.update_obs(scene.get_obs())
        model._episode.join(5.0)
        assert robots[-1] == "robodojo_xpl_rgb"
    # the robot deploy.yml names is the robot that runs
    import yaml

    deploy = Path(module.__file__).with_name("deploy.yml")
    assert yaml.safe_load(deploy.read_text())["robot"] == "robodojo_xpl_rgb"
    model = module.Model({**cfg, "robot": "some_other_robot"})
    model.reset()
    model.update_obs(Scene([CUBE]).get_obs())
    model._episode.join(5.0)
    assert robots[-1] == "some_other_robot"
    # what the kinematics do not drive is refused when the server starts, not mid-episode
    with pytest.raises(ValueError, match="six-joint"):
        module.Model({**cfg, "env_cfg_type": "franka"})
    with pytest.raises(ValueError, match="joint"):
        module.Model({**cfg, "action_type": "ee"})


def test_a_reset_does_not_rewrite_a_verdict_the_client_gave():
    bridge = xb.Bridge()
    bridge.episode_end({"success": True, "step": 7})
    bridge.abandon()
    assert bridge.over == {"success": True, "step": 7}
    left = xb.Bridge()
    left.abandon()  # an episode the client left without a verdict
    assert left.over["abandoned"] is True and left.get_action() == []
    with pytest.raises(xb.EpisodeOver):
        left.step({})


# -- what a deployed arm does to the pictures -------------------------------------------------


class Told(Segmenter):
    """A segmenter that answers one prompt with a given mask and score."""

    def __init__(self, scene, mask, score) -> None:
        super().__init__(scene)
        self.mask, self.score = mask, score

    def segment(self, image, *, text_prompt=None, point=None, min_score=0.2):
        if (
            text_prompt == "the white block"
            and CAMERAS[int(np.asarray(image)[0, 0, 0])] == "cam_head"
        ):
            return Segmented(True, score=self.score, box=None, mask=self.mask)
        return super().segment(image, text_prompt=text_prompt, point=point, min_score=min_score)


def test_a_mask_on_the_robots_own_gripper_is_not_measured_as_an_object():
    scene = Scene([CUBE])
    head = sight.head_view()
    body = kin.fk("right", scene.joints["right"])
    at = body[:3, 3] + body[:3, 2] * sight.BODY_Z_M + body[:3, 0] * 0.05  # the camera housing
    r, c, _ = head.project(at[None])
    rows, cols = np.mgrid[0:480, 0:640]
    on_gripper = (rows - r[0]) ** 2 + (cols - c[0]) ** 2 <= 8**2
    unsure = tools.locate(
        native._Primitives(scene, Told(scene, on_gripper, 0.26)), "the white block"
    )
    assert unsure["found"] and "center_xyz" not in unsure
    assert unsure["geometry_error"] == "the mask lies on the robot's own arm or gripper"
    assert unsure["robot_px_fraction"] > 0.9
    # a block seen under the open gripper lies on that outline too, and is found for certain
    sure = tools.locate(native._Primitives(scene, Told(scene, on_gripper, 0.85)), "the white block")
    assert "center_xyz" in sure and sure["robot_px_fraction"] > 0.9


def test_what_is_not_on_the_table_is_not_located():
    scene = Scene([CUBE])
    far = np.zeros((480, 640), dtype=bool)
    far[24:36, 483:540] = True  # something white on the wall behind the table
    out = tools.locate(native._Primitives(scene, Told(scene, far, 0.32)), "the white block")
    assert out["found"] and "center_xyz" not in out
    assert out["geometry_error"] == "what the mask shows is not on the table"


def test_a_height_the_cameras_agreed_on_better_stands_against_a_poorer_look():
    cams = _scenes.views()
    head_owner = render(cams["cam_head"], [CUBE])
    head = sight.Sight(cams["cam_head"], head_owner == 0)
    wrist = render(cams["cam_right_wrist"], [CUBE]) == 0
    full = sight.measure(head, [sight.Sight(cams["cam_right_wrist"], wrist)])
    assert full["views"] == 2 and not full["remembered"] and full["match"] > 0.95
    # the same camera now shows the lower half of the cube only (the picture's edge, a finger)
    rows = np.nonzero(wrist.any(axis=1))[0]
    half = wrist.copy()
    half[: (rows[0] + rows[-1]) // 2] = False
    poor = sight.measure(head, [sight.Sight(cams["cam_right_wrist"], half)])
    kept = sight.measure(
        head,
        [sight.Sight(cams["cam_right_wrist"], half)],
        known=(full["height_m"], full["kind"], full["match"]),
    )
    assert kept["remembered"] and kept["views"] == 1
    assert kept["height_m"] == pytest.approx(full["height_m"], abs=0.0021)
    assert poor["views"] == 1 or poor["match"] < full["match"] - sight.KNOWN_BETTER
    # ... but not once a prism that tall no longer fits what the head camera shows
    low = dict(CUBE, size=(0.035, 0.035, 0.012))
    flat = sight.Sight(cams["cam_head"], render(cams["cam_head"], [low]) == 0)
    fresh = sight.measure(flat, [], known=(0.12, "prism", 0.99))
    assert not fresh["remembered"] and fresh["height_m"] < 0.03


class HalfSeen(Segmenter):
    """A segmenter that gives the wrist cameras one side of an object only."""

    def segment(self, image, *, text_prompt=None, point=None, min_score=0.2):
        res = super().segment(image, text_prompt=text_prompt, point=point, min_score=min_score)
        if res.found and CAMERAS[int(np.asarray(image)[0, 0, 0])] != "cam_head":
            cols = np.nonzero(res.mask.any(axis=0))[0]
            side = res.mask.copy()
            side[:, (cols[0] + cols[-1]) // 2 :] = False
            return Segmented(True, score=res.score, box=None, mask=side)
        return res


def test_cameras_that_agree_only_roughly_say_so():
    scene = Scene([CUBE])
    whole = tools.locate(native._Primitives(scene, Segmenter(scene)), "the cube")
    assert whole["views"] == 2 and "height_guess" not in whole
    out = tools.locate(native._Primitives(scene, HalfSeen(scene)), "the cube")
    # half a mask fits no solid well: the height is not to be relied on, and the result says so
    assert out["views"] == 1 or "roughly" in out["height_guess"]
    assert _off(out["center_xyz"], CUBE) < 0.02


def test_an_object_the_arm_now_hides_part_of_gives_no_wrong_place():
    scene = Scene([dict(CUBE, size=(0.05, 0.05, 0.19))])  # a tall box, both cameras on it
    prim = native._Primitives(scene, Segmenter(scene))
    whole = tools.locate(prim, "the cube")
    assert whole["views"] == 2 and whole["height_m"] == pytest.approx(0.19, abs=0.02)
    # later the arm is over it: the head camera shows its lower part, no other camera any
    head = sight.head_view()
    low = render(head, scene.shapes) == 0
    rows = np.nonzero(low.any(axis=1))[0]
    low[: (rows[0] + rows[-1]) // 2] = False
    cut = int(np.nonzero(low.any(axis=1))[0][0])
    cols = np.nonzero(low[cut])[0]
    arm = np.zeros_like(low)
    arm[max(0, cut - 30) : cut, cols[0] - 5 : cols[-1] + 6] = True  # the robot, right above the cut

    class Hidden(Segmenter):
        def segment(self, image, *, text_prompt=None, point=None, min_score=0.2):
            if CAMERAS[int(np.asarray(image)[0, 0, 0])] == "cam_head" and point is None:
                return Segmented(True, score=0.9, box=None, mask=low)
            return Segmented(False)

    assert tools._behind_robot(low, arm) and not tools._behind_robot(low, np.zeros_like(low))
    prim.sam3_client = Hidden(scene)
    scene.step_count += 1
    real = sight.robot_pixels
    try:
        sight.robot_pixels = lambda *a, **k: arm  # the outline of an arm that is over the box
        hidden = tools.locate(prim, "the cube")
    finally:
        sight.robot_pixels = real
    assert "center_xyz" not in hidden and "hides part of it" in hidden["geometry_error"]
    # the same half mask with no arm near it: the object is lower now, and is measured afresh
    scene.step_count += 1
    fresh = tools.locate(prim, "the cube")
    assert "center_xyz" in fresh and fresh["views"] == 1


def test_a_height_is_not_kept_from_a_rough_reading_nor_used_where_a_taller_thing_fits():
    cams = _scenes.views()
    cube = sight.Sight(cams["cam_head"], render(cams["cam_head"], [CUBE]) == 0)
    # the cube's own height is the tallest that fits its mask: it is taken back
    same = sight.measure(cube, [], known=(0.035, "prism", 0.97))
    assert same["remembered"] and not same["outgrown"]
    # a mask that allows something far taller (the cube with the arm above it, as one mask) is
    # not the cube at rest: its remembered height is left alone
    tall = dict(CUBE, size=(0.035, 0.035, 0.19))
    merged = sight.Sight(cams["cam_head"], render(cams["cam_head"], [tall]) == 0)
    other = sight.measure(merged, [], known=(0.035, "prism", 0.97))
    assert not other["remembered"] and other["outgrown"]

    # and the tools keep a height only when the cameras agreed on it well
    scene = Scene([CUBE])
    prim = native._Primitives(scene, HalfSeen(scene))
    rough = tools.locate(prim, "the cube")
    if rough["views"] >= 2:
        assert "roughly" in rough["height_guess"] and not tools._heights(prim)
    prim.sam3_client = Segmenter(scene)
    scene.step_count += 1
    clean = tools.locate(prim, "the cube")
    assert clean["views"] == 2 and "the cube" in tools._heights(prim)


# -- a client configured to send a depth image: the robot still reads only the colour images --


def _depth(view: sight.View, shapes: list[dict[str, Any]]) -> np.ndarray:
    """What a depth camera at ``view`` reads of boxes on the table: distance along its axis."""

    rows, cols = np.mgrid[0 : view.shape[0], 0 : view.shape[1]]
    d = view.rays(rows, cols)
    pos = view.pos
    with np.errstate(divide="ignore", invalid="ignore"):
        hit = (kin.TABLE_Z - pos[2]) / d[..., 2]
        hit = np.where(hit > 0, hit, np.inf)
        for shape in shapes:
            lx, ly, h = shape["size"]
            a = math.radians(shape.get("yaw", 0.0))
            to_box = np.array(
                [[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]
            )
            centre = np.array([*shape["center"], kin.TABLE_Z + h / 2])
            o, db = to_box @ (pos - centre), d @ to_box.T
            half = np.array([lx / 2, ly / 2, h / 2])
            t1, t2 = (-half - o) / db, (half - o) / db
            near, far = np.minimum(t1, t2).max(axis=-1), np.maximum(t1, t2).min(axis=-1)
            hit = np.minimum(hit, np.where((near <= far) & (near > 0), near, np.inf))
    points = pos + d * np.where(np.isfinite(hit), hit, 0.0)[..., None]
    axial = -((points - pos) @ view.rot)[..., 2]
    return np.where(np.isfinite(hit), axial, 0.0).astype(np.float32)


class DepthScene(Scene):
    """RoboDojo's client with depth and the camera matrices switched on in its env_cfg."""

    def __init__(self, shapes, key: str = "depth") -> None:
        super().__init__(shapes)
        self.key = key

    def get_obs(self):
        obs = super().get_obs()
        for camera, cam in obs["vision"].items():
            view = self.view(camera)
            depth = _depth(view, self.shapes)
            if self.key == "approximate_depth":  # whole millimetres, as in RoboDojo's data
                cam[self.key] = np.clip(depth * 1000, 0, 65535).astype(np.uint16)
            else:
                cam[self.key] = depth
            cam["intrinsic_matrix"] = [[view.fx, 0, view.cx], [0, view.fy, view.cy], [0, 0, 1]]
            cam["extrinsic_matrix"] = view.pose.tolist()
        return obs


@pytest.mark.parametrize("key", ["depth", "approximate_depth"])
def test_a_depth_image_in_the_observation_is_not_read(key, tmp_path):
    scene = DepthScene([CUBE], key)
    toolkit = native.NativeToolkit(scene, Segmenter(scene), tmp_path)
    out = toolkit.execute_tool("locate", {"text_prompt": "the cube"})
    assert out["found"] and out["views"] == 2  # measured from the colour images
    assert _off(out["center_xyz"], CUBE) < 0.003


def test_the_host_boots_on_the_bridge_xpolicylab_serves(tmp_path):
    from GCWM.hosts import xpolicylab_robodojo as xhost
    from GCWM.hosts.robodojo_cell import Cell

    assert get_adapter("robodojo_xpl_rgb").host_module() is xhost
    cell = Cell(suite="arx_x5", task="stack_blocks", seed=-1)
    bridge = xb.Bridge()
    bridge.update_obs(Scene([CUBE]).get_obs())
    toolkit, daemons = xhost.boot(cell, tmp_path, env_only=True, bridge=bridge)
    assert daemons == []  # XPolicyLab started the client and the server; the host starts nothing
    card = xhost.dump_card(toolkit, cell, tmp_path)
    assert card.robot == "robodojo_xpl_rgb" and (tmp_path / "card.json").is_file()


def test_the_adapter_starts_the_client_as_robodojo_configures_it():
    """The submitted directory holds nothing that changes what the client sends."""

    adapter = Path(__file__).resolve().parents[2]
    client = (adapter / "setup_eval_env_client.sh").read_text()
    assert "env_cfg" not in client.replace("env_cfg_type", "")
    import yaml

    assert "observation" not in yaml.safe_load((adapter / "deploy.yml").read_text())


def test_the_adapter_holds_still_in_xpolicylabs_debug_loop(monkeypatch):
    """EVAL_ENV_TYPE=debug: no simulator, no model; the wiring is all that runs."""

    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    module = _adapter_model(monkeypatch)
    model = module.Model({"poll_s": 0.05})
    deploy = _deploy()

    class DebugEnv:  # XPolicyLab's TestEnv: its own counter names, nothing to judge
        episode_step, episode_step_limit = 0, 4
        seen: list[dict[str, Any]] = []

        def get_obs(self):
            state = {f"{arm}_arm_joint_state": np.full(6, 0.1, np.float32) for arm in kin.ARMS}
            state.update({f"{arm}_ee_joint_state": np.ones(1, np.float32) for arm in kin.ARMS})
            state["left_ee_pose"] = np.ones(7, np.float32)
            return {"state": state, "vision": {}, "additional_info": {"frequency": 30}}

        def take_action(self, action):
            self.seen.append(action)
            self.episode_step += 1

        def is_episode_end(self):
            return self.episode_step >= self.episode_step_limit

    env = DebugEnv()
    deploy.eval_one_episode(env, Client(model))
    assert len(env.seen) == 4 and model._episode is None  # no episode was started
    assert sorted(env.seen[0]) == sorted(
        f"{arm}_{part}" for arm in kin.ARMS for part in ("arm_joint_state", "ee_joint_state")
    )
    assert env.seen[0]["left_arm_joint_state"] == pytest.approx([0.1] * 6)
    assert deploy._status(env)["step"] == 4 and deploy._status(env)["step_limit"] == 4


# -- RoboDojo Agent Track rule: no task identity or seed reaches the policy ------------------


def test_protected_scene_is_local_and_blocks_preview_and_execution(world, tmp_path):
    env, sam, _ = world
    def station(folder):
        host = native.NativeToolkit(env, sam, tmp_path / folder)
        return RobodojoOfficialColourRobot(native.NativeBackend(host))

    first, second = station("one"), station("two")
    pair = dict(left=dict(xyz=[-.25, -.15, .90], pitch=90),
                right=dict(xyz=[.25, 0, .95], pitch=45))
    first.protect("fixture", center=pair["left"]["xyz"], size=[.12, .12, .12])
    assert not second.scene()["obstacles"]
    assert second.preview_both(**pair)["feasible"]
    check = first.preview_both(**pair)
    assert not check["feasible"] and "fixture" in check["reason"]
    assert check["collision"]["obstacle"] == "fixture"
    assert check["collision"]["clearance_mm"] <= 0
    assert 0 <= check["collision"]["path_progress"] <= 1
    refused = first.move_both(**pair)
    assert refused.blocked and refused.steps_used == env.step_count == 0
    assert refused.collision == check["collision"]
    single = first.move_to(arm="left", **pair["left"])
    assert single.blocked and single.collision["obstacle"] == "fixture"
    assert single.ik_error is None and env.step_count == 0
    first.unprotect("fixture")
    assert first.preview_both(**pair)["feasible"]


def test_loaded_pose_checks_match_previews_in_both_motion_apis(world, tmp_path):
    env, sam, _ = world
    host = native.NativeToolkit(env, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    robot._supporting.update(("left", "right"))
    hold = dict(hold=True)
    target = dict(xyz=[.25, -.15, .95], pitch=90, yaw=0)
    with pytest.raises(ValueError, match="task_turn"):
        robot.preview_both(hold, dict(target, task_turn=True))
    direct = robot.preview_both(hold, target)
    route = robot.preview_routes([[dict(left=hold, right=target)]])["routes"][0]
    for result in (direct, route):
        assert not result["feasible"] and "Both hands carry" in result["reason"]
    for move in (robot.move_to(arm="right", **target), robot.move_both(hold, target)):
        assert move.blocked and "Both hands carry" in move.reason
    assert env.step_count == 0
    robot._supporting.remove("left")
    assert robot.preview_both(hold, target)["predicted_reached"]
    assert robot.move_both(hold, target).reached
    robot._supporting.add("left")
    assert robot.move_to(arm="right", xyz=[.25, -.15, .96], pitch=85, yaw=0).reached


def test_route_preview_checks_later_segments_and_leaves_other_candidates_independent(world, tmp_path):
    env, sam, _ = world
    toolkit = native.NativeToolkit(env, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(toolkit))
    stationary = dict(hold=True)
    reposition = dict(left=stationary, right=dict(gripper=robot.OPEN, opening=.6))
    approach = dict(left=stationary, right=dict(xyz=[.25, 0., .95], pitch=45))
    grasp = dict(left=dict(gripper=robot.CLOSE), right=stationary)
    robot.protect("fixture", center=approach["right"]["xyz"], size=[.04]*3)
    blocked, clear, support = robot.preview_routes([
        [reposition, approach], [reposition], [grasp, approach]
    ])["routes"]
    assert not blocked["feasible"] and blocked["failed_segment"] == 1, blocked
    assert blocked["collision"]["obstacle"] == "fixture"
    assert clear["feasible"] and clear["paired_targets"] == 1
    assert not support["feasible"] and support["failed_segment"] == 0
    with pytest.raises(ValueError, match="1 to 4"):
        robot.preview_routes([[approach]*5])
    assert env.step_count == 0 and len(toolkit.state.records) == 1


def test_paired_robot_tool_records_one_shared_observation(world, tmp_path):
    scene, sam3, _ = world
    toolkit = native.NativeToolkit(scene, sam3, tmp_path)
    robo = RobodojoOfficialColourRobot(native.NativeBackend(toolkit))
    pair = robo.preview_both(left=dict(xyz=[-.25, -.15, .90], pitch=90),
                             right=dict(xyz=[.25, 0, .95], pitch=45))
    assert pair["feasible"] and pair["paired_targets"] == max(pair["joint_targets"].values())
    bad = robo.preview_both(left=dict(gripper=robo.CLOSE), right=dict(xyz=[10, 0, 1]))
    assert not bad["feasible"] and "right" in bad["reason"]
    assert scene.step_count == 0 and len(toolkit.state.records) == 1
    with pytest.raises(ValueError, match="right"):
        robo.move_both(left=dict(gripper=robo.CLOSE), right=dict(xyz=[1, 2]))
    assert scene.step_count == 0
    result = robo.move_both(left=dict(gripper=robo.CLOSE), right=dict(gripper=robo.CLOSE))
    assert result.reached and not result.blocked and result.steps_used == scene.step_count
    assert result.left.opening == result.right.opening == 0
    assert robo.state().step == 1 and len(toolkit.state.records) == 2
    result = robo.move_both(left=dict(gripper=robo.OPEN, opening=0.5),
                            right=dict(xyz=[0.25, 0.0, 0.95], pitch=45))
    assert result.left.opening == pytest.approx(0.5) and result.right.reached
    assert robo.state().step == 2 and result.reached
    before = scene.step_count
    refused = robo.move_both(left=dict(gripper=robo.OPEN), right=dict(xyz=[10, 0, 1]))
    assert refused.blocked and not refused.reached and refused.left is refused.right is None
    assert scene.step_count == before


def test_pure_feedback_pairs_motion_endpoint_with_image_without_reading_state_again(world, tmp_path):
    scene, sam3, _ = world
    native_tools = native.NativeToolkit(scene, sam3, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(native_tools))
    toolkit = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    reply = toolkit.execute_tool("python", {"code": """
robo.move_both(left=dict(hold=True), right=dict(xyz=[10, 0, 1]))
r = robo.move_both(left=dict(gripper=robo.OPEN, opening=.5), right=dict(xyz=[.25, 0, .95], pitch=45))
"""})
    assert reply.ok and reply.images
    assert [r.tool for r in robot._ledger.records] == ["move_both"]
    assert reply.result["motion_pause"]["step"] == 1 and reply.result["motion"]["blocked"]
    reply = toolkit.execute_tool("python", {"code": """
r = robo.move_both(left=dict(gripper=robo.OPEN, opening=.5), right=dict(xyz=[.25, 0, .95], pitch=45))
"""})
    assert reply.ok and reply.images
    assert [r.tool for r in robot._ledger.records] == ["move_both", "move_both"]
    motion = reply.result["motion"]
    assert motion["step"] == 2 and motion["reached"] and not motion["blocked"]
    assert "motion_pause" not in reply.result
    state = robot.state()
    assert motion["arms"]["left"]["opening"] == pytest.approx(.5)
    assert motion["arms"]["right"]["tcp_xyz"] == pytest.approx(state.right.tcp_pos, abs=.0001)
    assert motion["arms"]["right"]["reached"]


def test_handoff_approach_checks_contact_and_rejects_overlapping_tips(world, tmp_path):
    scene, sam3, _ = world
    robo = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam3, tmp_path)))
    pair = robo.move_both(
        left=dict(xyz=[-.04, -.075, .96], pitch=0, yaw=-90, roll=0, path="joint"),
        right=dict(xyz=[.05, -.075, .96], pitch=0, yaw=90, roll=0, path="joint"),
    )
    assert pair.reached, pair
    before = scene.step_count
    near = dict(xyz=[-.006, -.075, .96], pitch=0, yaw=90, roll=0)
    overlap = dict(near, xyz=[-.025, -.075, .96])
    assert robo.handoff("left", "approach", near, preview=True)["feasible"]
    refused = robo.handoff("left", "approach", overlap)
    assert refused.blocked and "too close" in refused.reason and scene.step_count == before
    assert robo.handoff("left", "approach", near).reached
    # Open fingers can straddle a closed hand, but closing there would hit it.
    robo.set_gripper("left", robo.CLOSE)
    interleaved = dict(near, xyz=[-.018, -.075, .96], path="line")
    assert robo.preview_both(dict(hold=True), interleaved)["feasible"]
    before = scene.step_count
    refused = robo.handoff("left", "approach", interleaved)
    assert refused.blocked and "closure at target" in refused.reason
    assert scene.step_count == before


def test_demo_through_agent_tool_is_read_only(world, tmp_path, monkeypatch):
    import io
    import json
    import subprocess
    from PIL import Image
    from GCWM.demonstrations import Demonstrations

    scene, sam3, _ = world
    robo = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(scene, sam3, tmp_path)))
    assert "robo.demo(" in api_reference(type(robo), compact=True)
    robo._demonstrations = Demonstrations(tmp_path, "task")
    tools = ArmToolkit(robo, workspace=tmp_path / "policy", images=False)
    cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")

    def reader(args, **kwargs):
        request = json.loads(kwargs["input"])
        if request == ["task", 1, None]:
            info = dict(available=True, revision="source", episode=1233, length=46, examples=4,
                        frames=list(range(0, 46, 3)), openings=[[.2, 1.]] * 16,
                        gripper_events={"left": "close 7", "right": "none detected"},
                        clips={"cam_head": "head"})
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(info).encode())
        assert request == ["task", 2, [12]]
        info = dict(available=True, revision="source", episode=1234, length=50, examples=4,
                    frames=[12], openings=[[0., .4]], clips=dict.fromkeys(cameras))
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(info).encode())

    def frame(clip, number):
        assert clip == "head" or number == 12
        buf = io.BytesIO()
        color = (number * 5, 0, 0) if clip == "head" else "red"
        Image.new("RGB", (64, 48), color).save(buf, "PNG")
        return buf.getvalue()

    monkeypatch.setattr(subprocess, "run", reader)
    monkeypatch.setattr(robo._demonstrations, "_frame", frame)
    out = tools.execute_tool("python", {"code": "print(robo.demo(example=2, frames=[12]))"})
    assert "exception" not in out.result, out.result
    assert scene.step_count == 0 and len(out.images) == 1
    assert "episode" not in out.result["stdout"] and "available" in out.result["stdout"]
    assert not out.result["primitive_calls"]
    demo, = [record for record in robo._ledger.records if record.tool == "demo"]
    assert demo.ok and not demo.stateful and demo.summary["episode"] == 1234
    assert out.image_cameras == [None]
    image = Image.open(io.BytesIO(out.images[0]))
    assert image.format == "JPEG"
    for xy in ((320, 200), (800, 180), (800, 410)):
        assert image.getpixel(xy)[0] > 240
    assert not tools.execute_tool("python", {"code": "print(1)"}).images
    overview = tools.execute_tool("python", {"code": "robo.demo()"})
    assert "close 7" in str(overview.result)
    assert overview.result["images"] == ["official_demo_001_overview.jpg"]
    monkeypatch.setattr(robo._demonstrations, "_frame", lambda *_: pytest.fail("decoded twice"))
    assert tools.execute_tool("python", {"code": "robo.demo()"}).images == overview.images
    assert len(overview.images) == 1 and scene.step_count == 0
    grid = Image.open(io.BytesIO(overview.images[0]))
    assert grid.format == "JPEG" and grid.size == (1536, 1320)
    for i in range(16):
        xy = (384 * (i % 4) + 192, 24 + 312 * (i // 4) + 144)
        assert abs(grid.getpixel(xy)[0] - i * 15) < 4


@pytest.fixture
def precision_pick(world, tmp_path):
    scene, sam, _ = world
    toolkit = native.NativeToolkit(scene, sam, tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(toolkit))

    def evidence(arm):
        step = robot.state().step
        camera = f"cam_{arm}_wrist"
        toolkit.state.on_delivery([dict(step=step, images={camera: None})])()
        return dict(step=step, camera=camera, aligned=True, pads=["inner face along near wall", "inner face along far wall"],
                    depth="both pads extend below the lip of the same section")

    return robot, scene, evidence


def test_precision_pick_blocks_all_close_paths_and_can_cancel(precision_pick):
    robot, scene, _ = precision_pick
    robot.grasp_check("right")
    target = [.25, -.15, .9]
    with pytest.raises(ValueError, match="both right pads"):
        robot.set_gripper("right", robot.CLOSE)
    with pytest.raises(ValueError, match="close in place"):
        robot.move_to(target, "right", robot.CLOSE)
    with pytest.raises(ValueError, match="both right pads"):
        robot.move_both(dict(hold=True), dict(gripper=robot.CLOSE))
    with pytest.raises(ValueError, match="both right pads"):
        robot.transfer("left", "close")
    assert scene.step_count == 0
    robot.set_gripper("left", robot.CLOSE)
    robot.set_gripper("right", robot.OPEN)
    assert robot.move_both(dict(hold=True), dict(xyz=target, pitch=90, gripper=robot.KEEP)).reached
    before = scene.step_count
    assert robot.grasp_check("right", cancel=True)["status"] == "cancelled"
    assert scene.step_count == before
    assert robot.set_gripper("right", robot.CLOSE).commanded == "closed"


def test_precision_pick_requires_current_delivered_two_pad_evidence(precision_pick):
    robot, scene, evidence = precision_pick
    data = evidence("right")
    for invalid in (dict(pads=["near", " NEAR "]), dict(pads=["single"]), dict(depth=" "),
                    dict(step=True), dict(camera="cam_head")):
        with pytest.raises(ValueError):
            robot.grasp_check("right", **{**data, **invalid})
        with pytest.raises(ValueError, match="both right pads"):
            robot.set_gripper("right", robot.CLOSE)
    assert robot.grasp_check("right", **data)["status"] == "ready"
    robot.wait(1)
    with pytest.raises(ValueError, match="before closing"):
        robot.set_gripper("right", robot.CLOSE)
    with pytest.raises(ValueError, match="current numbered"):
        robot.grasp_check("right", **data)
    # This approach has a new endpoint; the model has not received its image yet.
    with pytest.raises(ValueError, match="unavailable"):
        robot.grasp_check("right", **{**data, "step": robot.state().step})
    assert scene.step_count == 1
    robot.grasp_check("right", **evidence("right"))
    assert robot.transfer("left", "close").reached


def test_precision_release_blocks_open_before_either_arm_moves(precision_pick):
    robot, scene, evidence = precision_pick
    robot.grasp_check("right", **evidence("right"))
    assert robot.set_gripper("right", robot.CLOSE).holding is None
    # Thin-object feedback alone is inconclusive. The caller confirms and registers the load.
    robot.payload("right", [.04, .04, .02])
    before, left = scene.step_count, list(scene.joints["left"])
    target = dict(xyz=[-.25, -.15, .9], pitch=90)
    with pytest.raises(ValueError, match="Current contact evidence required"):
        robot.move_both(target, dict(gripper=robot.OPEN))
    with pytest.raises(ValueError, match="Current contact evidence required"):
        robot.set_gripper("right", robot.OPEN, gap_mm=17)
    with pytest.raises(ValueError, match="Current contact evidence required"):
        robot.move_to([.25, -.15, .9], "right", robot.OPEN)
    assert scene.step_count == before and scene.joints["left"] == left
    assert robot.set_gripper("left", robot.OPEN).commanded == "open"


def test_confirmed_precision_close_requires_release_evidence(precision_pick, monkeypatch):
    robot, scene, evidence = precision_pick
    native_step = scene.step

    def grasped_object(action):
        gap = max(.35, action["right_ee_joint_state"][0])
        return native_step({**action, "right_ee_joint_state": [gap]})

    monkeypatch.setattr(scene, "step", grasped_object)
    robot.grasp_check("right", **evidence("right"))
    assert robot.set_gripper("right", robot.CLOSE).holding is True
    before = scene.step_count
    with pytest.raises(ValueError, match="Current contact evidence required"):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == before
    # An unchanged setpoint has no widening stroke.
    assert robot.set_gripper("right", robot.OPEN, opening=.35).commanded == "open"
    with pytest.raises(ValueError, match="Current contact evidence required"):
        robot.set_gripper("right", robot.OPEN, opening=.6)

    pose = np.eye(4)
    pose[:3, 3] = np.asarray(robot.state().right.tcp_pos) + [0, 0, .20]
    view = sight.View(sight.intrinsic_matrix(sight.WRIST_FOCAL_PX), pose)
    monkeypatch.setattr(robot, "_view", lambda name, step: view)

    def check_release():
        frame = evidence("left")  # Deliver the observer wrist at the new endpoint.
        robot.contact_check("right", "release", step=frame["step"], camera=frame["camera"],
                            edges={"support": (239, 319)})

    check_release()
    assert robot.set_gripper("right", robot.OPEN, opening=.6).opening == pytest.approx(.6)
    with pytest.raises(ValueError, match="Current contact evidence required"):
        robot.set_gripper("right", robot.OPEN)
    check_release()
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1)
    assert "right" not in robot._precision_release_arms


def test_pose_arrival_at_support_does_not_authorize_unfinished_release(precision_pick, monkeypatch):
    robot, scene, evidence = precision_pick
    scene.grip["right"] = .20
    robot.wait(1)
    pose = np.eye(4)
    tcp = np.asarray(robot.state().right.tcp_pos)
    pose[:3, 3] = tcp + [0, 0, .20]
    view = sight.View(sight.intrinsic_matrix(sight.WRIST_FOCAL_PX), pose)
    monkeypatch.setattr(robot, "_view", lambda name, step: view)
    frame = evidence("left")
    robot.contact_check("right", "release", step=frame["step"], camera=frame["camera"],
                        edges={"support": (239, 319)})
    original = scene.step

    def delay(action):
        return original({**action, "right_ee_joint_state": [.286]})

    monkeypatch.setattr(scene, "step", delay)
    hold = dict(hold=True)
    assert robot.move_both(hold, dict(xyz=tcp, gripper=robot.OPEN, gap_mm=29, path="line")).reached
    before = scene.step_count
    assert robot.state().right.gripper == pytest.approx(.286)
    retreat = dict(xyz=tcp + [0, 0, .046])
    assert not robot.preview_both(hold, retreat)["feasible"]
    with pytest.raises(ValueError, match="measured opening"):
        robot.move_both(hold, retreat)
    assert scene.step_count == before
    monkeypatch.setattr(scene, "step", original)
    robot.wait(2)
    assert robot.move_both(hold, retreat).reached


def test_precision_pick_corrects_argument_types_using_same_delivered_view(precision_pick, tmp_path):
    robot, scene, evidence = precision_pick
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images="on-sim-step", feedback="pure")
    data = evidence("right")  # Only this wrist was delivered.
    malformed = {**data, "pads": [(10, 20), (30, 40)], "depth": 0.01}
    code = f"try:\n    robo.grasp_check('right', **{malformed!r})\nfinally:\n    robo.set_gripper('right', robo.CLOSE)"
    blocked = tools.execute_tool("python", {"code": code})
    pause = blocked.result["motion_pause"]
    assert (pause["kind"], pause["issue"]) == ("grasp_evidence_required", "argument_format")
    assert "pads=(first_pad_text, other_pad_text), depth=overlap_text" in pause["reason"]
    assert not blocked.images and scene.step_count == 0

    corrected = tools.execute_tool("python", {"code": f"robo.grasp_check('right', **{data!r})"})
    assert "motion_pause" not in corrected.result
    assert robot._ledger.records[-1].summary["status"] == "ready"
    assert scene.step_count == 0


def test_precision_pick_retry_and_two_independent_closes(precision_pick):
    robot, scene, evidence = precision_pick
    for arm in robot.ARMS:
        robot.grasp_check(arm, **evidence(arm))
    with pytest.raises(ValueError, match="close in place"):
        robot.move_both(dict(gripper=robot.CLOSE), dict(xyz=[.25, -.15, .9], gripper=robot.CLOSE))
    refused = robot.move_both(dict(xyz=[10., 10., 10.]), dict(gripper=robot.CLOSE))
    assert refused.steps_used == 0 and scene.step_count == 0
    assert robot.move_both(dict(gripper=robot.CLOSE), dict(gripper=robot.CLOSE)).reached
    # A successful stroke consumes each guard; routine closed-hand carrying still works.
    assert robot.move_to([.25, -.15, .9], "right", robot.CLOSE, pitch=90).reached


def test_precision_pick_one_delivered_view_per_pad(precision_pick):
    robot, scene, evidence = precision_pick
    data = evidence("right")
    data["camera"] = ["cam_left_wrist", "cam_right_wrist"]
    with pytest.raises(ValueError, match="unavailable"):
        robot.grasp_check("right", **data)
    with pytest.raises(ValueError, match="before closing"):
        robot.set_gripper("right", robot.CLOSE)
    assert scene.step_count == 0
    evidence("left")
    assert robot.grasp_check("right", **data)["status"] == "ready"
    assert robot.move_both(dict(xyz=[-.25, -.15, .90], pitch=90), dict(gripper=robot.CLOSE)).reached


def test_precision_pick_unknown_backend_outcome_requires_fresh_check(precision_pick, monkeypatch):
    robot, scene, evidence = precision_pick
    robot.grasp_check("right", **evidence("right"))
    with monkeypatch.context() as patch:
        def lost_reply(*args):
            raise RuntimeError("missing motion reply")

        patch.setattr(robot._backend, "execute_tool", lost_reply)
        with pytest.raises(RuntimeError, match="missing motion reply"):
            robot.set_gripper("right", robot.CLOSE)
    with pytest.raises(ValueError, match="before closing"):
        robot.set_gripper("right", robot.CLOSE)
    assert scene.step_count == 0


def test_precision_pick_uncertain_evidence_stays_pending(precision_pick):
    robot, scene, evidence = precision_pick
    data = evidence("right")
    data.pop("aligned")
    data["pads"] = ["near pad visible", "far pad hidden"]
    data["depth"] = "unknown"
    assert robot.grasp_check("right", **data)["status"] == "needs_view"
    assert robot.grasp_check("right", aligned=False)["status"] == "needs_view"
    with pytest.raises(ValueError, match="both right pads"):
        robot.set_gripper("right", robot.CLOSE)
    assert scene.step_count == 0


def _centred_grasp(robot, arm):
    wrist = robot.state().arm(arm)
    half = .01 * kin.rot_from_quat(wrist.eef_quat)[:, 1]
    return dict(contacts=[wrist.tcp_pos - half, wrist.tcp_pos + half], width_mm=20, error_mm=1)


def _grasp_entry(depth=0., gap=52):
    pose = np.array([.25, -.15, .90])
    rotation = kin.orientation(90, 0, 0)
    points = pose + np.array([[depth, -.021, 0], [depth, .021, 0]]) @ rotation.T
    grasp = dict(contacts=points, width_mm=43, error_mm=1)
    return dict(xyz=pose, pitch=90, yaw=0, roll=0, gripper=-1, gap_mm=gap, grasp=grasp)


@pytest.mark.parametrize("gap,depth,reason", [(25, 0., "gap"), (52, .007, "depth")])
def test_declared_grasp_rejects_unusable_collision_free_entry(precision_pick, gap, depth, reason):
    robot, scene, _ = precision_pick
    hold = dict(hold=True)
    entry = _grasp_entry(depth, gap)
    geometry_only = dict(entry)
    del geometry_only["grasp"]
    missing = robot.preview_both(hold, geometry_only)
    assert not missing["predicted_reached"] and "grasp" in missing["reason"]
    direct = robot.preview_both(hold, entry)
    route = robot.preview_routes([[dict(left=hold, right=entry)]])["routes"][0]
    for check in (route, direct):
        assert not check["feasible"] and reason in check["reason"]
    for result in (robot.move_to(arm="right", **entry), robot.move_both(hold, entry)):
        assert result.blocked and not result.reached and reason in result.reason
    assert scene.step_count == 0


@pytest.mark.parametrize("mode", ["gap", "raw", "pair", "armed_late", "text_first", "full_then_partial", "same_pose"])
def test_late_open_never_squeezes_before_geometry(precision_pick, mode):
    robot, scene, evidence = precision_pick
    hold = dict(hold=True)
    pose = _grasp_entry()
    for name in ("gripper", "gap_mm", "grasp"):
        del pose[name]
    narrow = dict(gripper=robot.OPEN, gap_mm=25)
    if mode == "raw":
        narrow = dict(gripper=robot.OPEN, opening=45/108)
    route = [dict(left=hold, right=pose), dict(left=hold, right=narrow)]
    result = robot.preview_routes([route])["routes"][0]
    assert result["failed_segment"] == 1 and not result["feasible"]
    assert not robot._grasp_checks and not scene.step_count
    assert robot.move_to(arm="right", **pose).reached
    if mode == "armed_late":
        robot.grasp_check("right")
    if mode == "text_first":
        robot.grasp_check("right", **evidence("right"))
    if mode == "full_then_partial":
        robot.set_gripper("right", robot.OPEN, gap_mm=88)
    before = scene.step_count
    if mode == "same_pose":
        narrow["xyz"] = robot.state().right.tcp_pos
    assert not robot.preview_both(hold, narrow)["feasible"]
    if mode == "same_pose":
        assert robot.move_both(hold, narrow).blocked
    else:
        with pytest.raises(GraspEvidenceRequired):
            if mode == "pair":
                robot.move_both(dict(gripper=robot.CLOSE), narrow)
            else:
                robot.set_gripper("right", **narrow)
        with pytest.raises(GraspEvidenceRequired, match="supply grasp"):
            robot.grasp_check("right", **evidence("right"))
        with pytest.raises(GraspEvidenceRequired):
            robot.set_gripper("right", robot.CLOSE)
    assert scene.step_count == before
    robot.wait(2)
    assert scene.grip["right"] == pytest.approx(1)


@pytest.mark.parametrize("mode", ["together", "preset", "cancel", "failed", "elsewhere"])
def test_missing_entry_geometry_stops_both_arms_before_motion(precision_pick, mode):
    robot, scene, evidence = precision_pick
    entry = _grasp_entry(gap=25)
    geometry = entry.pop("grasp")
    if mode != "together":
        robot.set_gripper("right", robot.OPEN, gap_mm=25)
        del entry["gap_mm"], entry["gripper"]
    if mode == "cancel":
        robot.grasp_check("right", cancel=True)
    if mode == "failed":
        with pytest.raises(GraspEvidenceRequired):
            robot.grasp_check("right", **evidence("right"), grasp=geometry)
    if mode == "elsewhere":
        robot.grasp_check("right", **evidence("right"), grasp=_centred_grasp(robot, "right"))
    before = scene.step_count
    other = dict(gripper=robot.CLOSE)
    pair = dict(left=other, right=entry)
    assert not robot.preview_both(**pair)["feasible"]
    assert robot.preview_routes([[pair]])["routes"][0]["failed_segment"] == 0
    for move in (robot.move_to(arm="right", **entry), robot.move_both(**pair)):
        assert move.blocked and move.steps_used == 0
    assert scene.step_count == before


def test_positive_setpoint_uses_requested_gap_even_after_visual_approval(precision_pick):
    robot, scene, evidence = precision_pick
    assert robot.move_to(arm="right", **_grasp_entry()).reached
    robot.grasp_check("right", **evidence("right"))
    before = scene.step_count
    command = dict(gripper=robot.OPEN, gap_mm=25)
    preview = robot.preview_both(dict(hold=True), command)
    assert not preview["feasible"] and "gap" in preview["reason"]
    with pytest.raises(GraspEvidenceRequired, match="gap"):
        robot.set_gripper("right", **command)
    assert scene.step_count == before


@pytest.mark.parametrize("offset", [0., .008])
def test_small_grasp_and_checked_free_waypoint_work_without_relaxing_final_entry(precision_pick, offset):
    robot, scene, evidence = precision_pick
    hold = dict(hold=True)
    entry = _grasp_entry(gap=25)
    entry["grasp"] = _small_vertical_grasp(entry["xyz"])
    # A lateral offset is harmless while the entire finger is above the object.
    pre = {**entry, "xyz": [.25 + offset, -.15, .94]}
    del pre["grasp"], entry["gripper"], entry["gap_mm"]
    route = [dict(left=hold, right=pre), dict(left=hold, right=entry)]
    assert not robot.preview_both(hold, pre)["feasible"]
    assert robot.preview_routes([route])["routes"][0]["predicted_reached"]
    assert not robot._grasp_checks and not scene.step_count
    assert robot.move_both(hold, {**pre, "gap_mm": 12}).blocked
    assert robot.move_to(arm="right", **pre).reached
    assert robot.move_both(hold, {**entry, "grasp": None}).blocked
    assert robot.move_both(hold, entry).reached
    if offset:
        # Reaching a new location invalidates the temporary approach authorization.
        rejected = robot.move_to(pre["xyz"], arm="right")
        assert rejected.blocked and "gap" in rejected.reason
    robot.grasp_check("right", **evidence("right"))
    assert robot.set_gripper("right", robot.CLOSE).commanded == "closed"


@pytest.mark.parametrize("change", ["moved", "failed_route"])
def test_unusable_or_stale_route_cannot_authorize_preshape(precision_pick, change):
    robot, scene, _ = precision_pick
    hold = dict(hold=True)
    entry = _grasp_entry(depth=.008 if change == "failed_route" else 0)
    pre = {**entry, "xyz": [.25, -.15, .94]}
    del pre["grasp"], entry["gripper"], entry["gap_mm"]
    route = [dict(left=hold, right=pre), dict(left=hold, right=entry)]
    result = robot.preview_routes([route])["routes"][0]
    if change == "moved":
        assert result["predicted_reached"]
        robot.wait(1)
    else:
        assert result["failed_segment"] == 1
    before = scene.step_count
    assert robot.move_both(hold, pre).blocked
    assert scene.step_count == before


def test_route_uses_projected_opening_and_stores_only_executed_grasp(precision_pick):
    robot, scene, evidence = precision_pick
    hold = dict(hold=True)
    entry = _grasp_entry()
    del entry["gripper"], entry["gap_mm"]
    routes = [[dict(left=hold, right=dict(gripper=robot.OPEN, gap_mm=gap)),
               dict(left=hold, right=entry)] for gap in (25, 52)]
    short, ok = robot.preview_routes(routes)["routes"]
    assert short["failed_segment"] == 1 and "gap" in short["reason"]
    assert ok["predicted_reached"] and not robot._grasp_checks and not scene.step_count
    for segment in routes[1]:
        assert robot.move_both(**segment).reached
    entry["grasp"]["contacts"][:] = 0  # caller mutation must not change the evidence
    with pytest.raises(GraspEvidenceRequired, match="before closing"):
        robot.set_gripper("right", robot.CLOSE)
    assert robot.grasp_check("right", **evidence("right"))["status"] == "ready"
    assert robot.set_gripper("right", robot.CLOSE).commanded == "closed"


def test_zero_step_refusal_invalidates_grasp_across_python_calls(precision_pick, tmp_path):
    robot, scene, _ = precision_pick
    tools = ArmToolkit(robot, workspace=tmp_path / "actor", images="on-sim-step", feedback="pure")

    def call(code):
        response = tools.execute_tool("python", {"code": code})
        for sent in response.on_sent.values():
            sent()
        return response.result

    good = _grasp_entry()["grasp"]
    wrong = _grasp_entry(depth=.007)["grasp"]
    for geometry in (good, wrong):
        geometry["contacts"] = geometry["contacts"].tolist()
    pose = "robo.move_to([.25,-.15,.90],pitch=90,yaw=0,roll=0,gripper=robo.OPEN,gap_mm=52,grasp="
    visual = ("robo.grasp_check('right',step=robo.state().step,camera='cam_right_wrist',"
              "pads=['near face','far face'],depth='both pads below rim',aligned=True")
    close = "robo.set_gripper('right',robo.CLOSE)"
    assert "motion_pause" not in call(f"{pose}{good!r})")
    assert "ready" in call(f"print({visual}))")["stdout"]
    before = scene.step_count
    assert "depth" in call(f"{pose}{wrong!r})")["motion_pause"]["reason"]
    assert call(close)["motion_pause"]["kind"] == "grasp_evidence_required"
    assert "supply grasp" in call(f"{visual})")["motion_pause"]["reason"]
    assert scene.step_count == before
    assert "ready" in call(f"print({visual},grasp={good!r}))")["stdout"]
    assert "motion_pause" not in call(close)
    assert scene.step_count > before and scene.grip["right"] == 0.


@pytest.mark.parametrize("initial", ["ready", "unconfirmed", "plain"])
@pytest.mark.parametrize("failure", ["depth", "width", "transverse"])
def test_rejected_grasp_at_current_pose_requires_fresh_geometry(precision_pick, initial, failure):
    robot, scene, evidence = precision_pick
    good = _grasp_entry()
    first = good if initial != "plain" else {k: good[k] for k in ("xyz", "pitch", "yaw", "roll")}
    assert robot.move_to(arm="right", **first).reached
    if initial == "ready":
        robot.grasp_check("right", **evidence("right"))
    wrong = _grasp_entry(depth=.007 if failure == "depth" else 0.)
    if failure == "width":
        wrong["grasp"]["width_mm"] = 90
    if failure == "transverse":
        wrong["grasp"]["contacts"][:, 1] += .012
        wrong = dict(xyz=robot.state().right.tcp_pos, grasp=wrong["grasp"])
    before = scene.step_count
    refused = robot.move_to(arm="right", **wrong)
    assert refused.blocked and ("gap" if failure == "width" else failure) in refused.reason
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)
    with pytest.raises(GraspEvidenceRequired, match="supply grasp"):
        robot.grasp_check("right", **evidence("right"))
    assert scene.step_count == before
    assert robot.grasp_check("right", **evidence("right"), grasp=good["grasp"])["status"] == "ready"
    assert robot.set_gripper("right", robot.CLOSE).steps_used > 0


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("conflict", [False, True])
def test_grasp_measurement_precedes_narrowing_refusal(precision_pick, paired, conflict):
    robot, scene, evidence = precision_pick
    assert robot.move_to(arm="right", **_grasp_entry()).reached
    robot.grasp_check("right", **evidence("right"))
    before = scene.step_count
    retry = _grasp_entry(gap=50, depth=.007 if conflict else 0.)
    with pytest.raises(GraspEvidenceRequired, match="Finish the right approach"):
        if paired:
            robot.move_both(dict(hold=True), retry)
        else:
            robot.move_to(arm="right", **retry)
    if conflict:
        with pytest.raises(GraspEvidenceRequired):
            robot.set_gripper("right", robot.CLOSE)
        with pytest.raises(GraspEvidenceRequired, match="supply grasp"):
            robot.grasp_check("right", **evidence("right"))
        robot.grasp_check("right", **evidence("right"), grasp=_grasp_entry()["grasp"])
    assert scene.step_count == before
    assert robot.set_gripper("right", robot.CLOSE).steps_used > 0


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("peer", ["unreachable", "narrow", "both_bad"])
def test_grasp_measurement_precedes_other_hand_failure(precision_pick, arm, peer):
    robot, scene, evidence = precision_pick
    other = "left" if arm == "right" else "right"
    pair = {a: _grasp_entry() for a in (arm, other)}
    pair["left"]["xyz"][0] -= .5
    pair["left"]["grasp"]["contacts"][:, 0] -= .5
    assert robot.move_both(**pair).reached
    for side in pair:
        robot.grasp_check(side, **evidence(side))
    before = scene.step_count
    pair[arm]["grasp"]["width_mm"] = 65
    if peer == "unreachable":
        pair[other]["xyz"][2] = 1.36
        assert robot.move_both(**pair).blocked
    else:
        if peer == "narrow":
            pair[other] = dict(gripper=robot.OPEN, gap_mm=10)
        else:
            pair[other]["gap_mm"] = 50
            pair[other]["grasp"]["width_mm"] = 65
        with pytest.raises(GraspEvidenceRequired):
            robot.move_both(**pair)
    for side in (pair if peer == "both_bad" else [arm]):
        with pytest.raises(GraspEvidenceRequired):
            robot.set_gripper(side, robot.CLOSE)
    assert scene.step_count == before
    if peer != "both_bad":
        assert robot.set_gripper(other, robot.CLOSE).steps_used > 0


@pytest.mark.parametrize("repeat", [
    "explicit", "keep", "different", "nearby", "float32", "float32_lag", "float32_keep", "float32_turn",
    "float32_equivalent", "float32_wrapped",
])
def test_tracking_error_distinguishes_repeated_target_from_nearby_candidate(precision_pick, monkeypatch, repeat):
    robot, scene, evidence = precision_pick
    original = scene.step
    angular_lag = repeat.startswith("float32_")

    def offset(action):
        joints = list(action["right_arm_joint_state"])
        joints[0] += .009
        if angular_lag:
            joints[5] -= .03
        return original({**action, "right_arm_joint_state": joints})

    with monkeypatch.context() as patch:
        patch.setattr(scene, "step", offset)
        entry = robot.move_to(arm="right", **_grasp_entry())
    assert entry.reached and .002 < entry.dist_to_target_m < .005
    if angular_lag:
        actual = kin.rot_from_quat(robot.state().right.eef_quat)
        assert kin.rotation_error(actual, kin.orientation(90, 0, 0)) > kin.IK_ROT_TOL_DEG
    robot.grasp_check("right", **evidence("right"))
    candidate = _grasp_entry(depth=.007)
    if repeat.startswith("float32"):
        candidate["xyz"] = candidate["xyz"].astype(np.float32).tolist()
    if repeat == "float32_turn":
        candidate["roll"] = 25
    if repeat in ("float32_equivalent", "float32_wrapped"):
        candidate.update(yaw=37.5, roll=37.5 if repeat == "float32_equivalent" else -322.5)
        assert kin.rotation_error(kin.orientation(90, 0, 0),
                                  kin.orientation(90, candidate["yaw"], candidate["roll"])) < 1e-5
    if repeat in ("keep", "float32_keep"):
        candidate = dict(xyz=candidate["xyz"], grasp=candidate["grasp"])
    if repeat in ("different", "nearby"):
        shift = .006 if repeat == "different" else .00001
        candidate["xyz"][1] += shift
        candidate["grasp"]["contacts"][:, 1] += shift
    before = scene.step_count
    rejection = robot.move_to(arm="right", **candidate)
    assert rejection.blocked and "depth" in rejection.reason
    if repeat in ("different", "nearby", "float32_turn"):
        assert robot.set_gripper("right", robot.CLOSE).steps_used > 0
    else:
        with pytest.raises(GraspEvidenceRequired):
            robot.set_gripper("right", robot.CLOSE)
        assert scene.step_count == before


def test_rejected_depth_at_nearby_pose_still_fits_live_pads(precision_pick):
    robot, scene, evidence = precision_pick
    assert robot.move_to(arm="right", **_grasp_entry()).reached
    robot.grasp_check("right", **evidence("right"))
    # The same marks at 3 mm depth fit now. Lifting 1.5 mm would put them
    # outside the safe range after including the 1 mm uncertainty.
    candidate = _grasp_entry(depth=.003)
    candidate["xyz"][2] += .0015
    before = scene.step_count
    rejected = robot.move_to(arm="right", **candidate)
    assert rejected.blocked and "depth" in rejected.reason and scene.step_count == before
    assert robot.set_gripper("right", robot.CLOSE).steps_used > 0


def test_abandoning_disputed_grasp_allows_unrelated_free_motion(precision_pick):
    robot, _, _ = precision_pick
    assert robot.move_to([.25, -.15, .9], arm="right", pitch=90, yaw=0, roll=0).reached
    assert robot.move_to(arm="right", **_grasp_entry(depth=.007)).blocked
    robot.grasp_check("right", cancel=True)
    assert robot.move_to([.25, -.15, .96], arm="right").reached
    assert robot.set_gripper("right", robot.CLOSE).steps_used > 0


@pytest.mark.parametrize("bad", ["left", "right", "both"])
def test_rejected_pair_revokes_only_conflicting_grasps(precision_pick, bad):
    robot, scene, evidence = precision_pick
    pair = {}
    for arm, x in (("left", -.25), ("right", .25)):
        xyz = [x, -.15, .90]
        pair[arm] = dict(xyz=xyz, pitch=90, yaw=0, roll=0, gripper=robot.OPEN, gap_mm=52,
                         grasp=_small_vertical_grasp(xyz))
    assert robot.move_both(**pair).reached
    for arm in pair:
        robot.grasp_check(arm, **evidence(arm))
        if bad in (arm, "both"):
            pair[arm]["grasp"]["width_mm"] = 65
    before = scene.step_count
    assert robot.move_both(**pair).blocked
    for arm in pair:
        if bad in (arm, "both"):
            with pytest.raises(GraspEvidenceRequired):
                robot.set_gripper(arm, robot.CLOSE)
    assert scene.step_count == before
    if bad != "both":
        other = "left" if bad == "right" else "right"
        assert robot.set_gripper(other, robot.CLOSE).steps_used > 0


@pytest.mark.parametrize("alternative", ["preview", "route", "elsewhere", "unreachable", "turn", "narrower"])
def test_rejected_alternative_keeps_verified_grasp(precision_pick, alternative):
    robot, scene, evidence = precision_pick
    assert robot.move_to(arm="right", **_grasp_entry()).reached
    robot.grasp_check("right", **evidence("right"))
    before = scene.step_count
    candidate = _grasp_entry(depth=.007)
    pair = dict(left=dict(hold=True), right=candidate)
    if alternative == "preview":
        assert not robot.preview_both(**pair)["feasible"]
    elif alternative == "route":
        assert not robot.preview_routes([[pair]])["routes"][0]["feasible"]
    elif alternative == "narrower":
        with pytest.raises(GraspEvidenceRequired):
            robot.set_gripper("right", robot.OPEN, gap_mm=25)
    else:
        if alternative == "turn":
            candidate["roll"] = 90
        else:
            offset = [0, .055, 0] if alternative == "elsewhere" else [0, 0, 2]
            candidate["xyz"] += offset
            candidate["grasp"]["contacts"] += offset
        assert not robot.move_to(arm="right", **candidate).reached
    assert scene.step_count == before
    assert robot.set_gripper("right", robot.CLOSE).steps_used > 0


@pytest.mark.parametrize("via", ["pose", "check"])
def test_cancel_cannot_erase_unresolved_grasp_at_same_pose(precision_pick, via):
    robot, scene, evidence = precision_pick
    assert robot.move_to([.25, -.15, .9], arm="right", pitch=90, yaw=0, roll=0).reached
    bad = _grasp_entry(depth=.007)
    if via == "pose":
        assert robot.move_to(arm="right", **bad).blocked
    else:
        with pytest.raises(GraspEvidenceRequired, match="depth"):
            robot.grasp_check("right", **evidence("right"), grasp=bad["grasp"])
    robot.grasp_check("right", cancel=True)
    robot.wait(1)
    robot.grasp_check("right", cancel=True)
    before = scene.step_count
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)
    assert scene.step_count == before
    # Re-measure in place without also asking the hand to squeeze.
    assert robot.move_to(arm="right", **_grasp_entry(gap=88)).reached
    assert robot.grasp_check("right", **evidence("right"))["status"] == "ready"
    assert robot.set_gripper("right", robot.CLOSE).steps_used > 0


def test_grasp_rechecked_at_actual_pose_before_any_hand_closes(precision_pick):
    robot, scene, evidence = precision_pick
    assert robot.move_to(arm="right", **_grasp_entry()).reached
    current = robot.state().right.tcp_pos
    assert robot.move_to(np.add(current, [0., 0., .009]), arm="right").reached
    before = scene.step_count
    with pytest.raises(GraspEvidenceRequired, match="depth"):
        robot.grasp_check("right", **evidence("right"))
    with pytest.raises(GraspEvidenceRequired):
        robot.move_both(dict(gripper=robot.CLOSE), dict(gripper=robot.CLOSE))
    assert before == scene.step_count
    assert robot.move_to(current, arm="right").reached
    robot.grasp_check("right", **evidence("right"))
    with pytest.raises(GraspEvidenceRequired, match="gap"):
        robot.grasp_check("right", **evidence("right"), grasp=_grasp_entry()["grasp"] | {"width_mm": 60})
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)


def test_precision_pick_rearms_after_inconclusive_grip_opens(precision_pick):
    robot, scene, evidence = precision_pick
    robot.grasp_check("right", **evidence("right"))
    assert robot.set_gripper("right", robot.CLOSE).holding is None
    assert robot.move_to([.25, -.15, .90], arm="right", pitch=90, gripper=robot.KEEP).reached
    assert robot.set_gripper("right", robot.CLOSE).holding is None
    robot.set_gripper("right", robot.OPEN)
    before = scene.step_count
    with pytest.raises(ValueError, match="before closing"):
        robot.set_gripper("right", robot.CLOSE)
    assert scene.step_count == before
    assert robot.set_gripper("left", robot.CLOSE).commanded == "closed"
    robot.grasp_check("right", **evidence("right"), grasp=_centred_grasp(robot, "right"))
    assert robot.set_gripper("right", robot.CLOSE).commanded == "closed"


def test_precision_pick_narrowing_at_contact_needs_fresh_evidence(precision_pick):
    robot, scene, evidence = precision_pick
    robot.set_gripper("right", robot.OPEN, gap_mm=78)
    # Multiple initial preshapes in free space are legal.
    robot.set_gripper("right", robot.OPEN, gap_mm=67)
    approach = dict(xyz=[.25, -.15, .90], pitch=90, yaw=0, roll=0, gripper=robot.KEEP,
                    grasp=_small_vertical_grasp([.25, -.15, .90]))
    assert robot.move_both(dict(hold=True), approach).reached
    for width in [67, 75]:
        robot.set_gripper("right", robot.OPEN, gap_mm=width)
    before = scene.step_count
    with pytest.raises(ValueError, match="before closing"):
        robot.move_both(dict(hold=True), dict(gripper=robot.OPEN, gap_mm=1))
    assert scene.step_count == before
    robot.grasp_check("right", **evidence("right"), grasp=_centred_grasp(robot, "right"))
    assert robot.set_gripper("right", robot.OPEN, gap_mm=45).commanded == "open"
    with pytest.raises(ValueError, match="before closing"):
        robot.set_gripper("right", robot.OPEN, gap_mm=1)


def test_precision_pick_refused_close_also_protects_against_partial_squeeze(precision_pick):
    robot, scene, evidence = precision_pick
    robot.set_gripper("right", robot.OPEN, gap_mm=78)
    before = scene.step_count
    with pytest.raises(ValueError, match="before closing"):
        robot.set_gripper("right", robot.CLOSE)
    with pytest.raises(ValueError, match="before closing"):
        robot.set_gripper("right", robot.OPEN, gap_mm=1)
    assert scene.step_count == before
    robot.grasp_check("right", **evidence("right"))
    with pytest.raises(ValueError, match="close in place"):
        robot.move_to([.25, -.15, .90], arm="right", gripper=robot.OPEN, gap_mm=1)
    assert scene.step_count == before


def test_precision_pick_withheld_partial_stroke_latches_python_cell(precision_pick, tmp_path):
    robot, scene, _ = precision_pick
    toolkit = ArmToolkit(robot, workspace=tmp_path / "w", images="on-sim-step", feedback="pure")
    approach = '''robo.move_both(dict(hold=True), dict(xyz=[.25,-.15,.90],pitch=90,yaw=0,roll=0,
        gripper=robo.OPEN,gap_mm=78,grasp=dict(contacts=[[.244,-.15,.9],[.256,-.15,.9]],width_mm=13,error_mm=1)))'''
    toolkit.execute_tool("python", {"code": approach})
    before = scene.step_count
    assert before > 0
    result = toolkit.execute_tool("python", {"code": (
        "try:\n    robo.set_gripper('right', robo.OPEN, gap_mm=1)\n"
        "except ValueError:\n    pass\nrobo.wait(1)"
    )})
    assert scene.step_count == before
    assert result.result["motion_pause"]["step"] == robot.state().step


def test_precision_pick_sized_open_catches_unregistered_direct_close(precision_pick):
    robot, scene, evidence = precision_pick
    # The right wrist selected a gap during a paired move. No manual check was armed.
    left = dict(xyz=[-.205, .06, .897], pitch=70., yaw=-62., roll=0.)
    right = dict(xyz=[.105621, -.152765, .781], gripper=robot.OPEN,
                 opening=.9074074074074074, pitch=90., yaw=70.387487, roll=0.)
    missing = robot.move_both(left, right)
    assert missing.blocked and "grasp" in missing.reason and scene.step_count == 0
    rotation = kin.orientation(right["pitch"], right["yaw"], right["roll"])
    half = .01 * rotation[:, 1]
    pose = np.array(right["xyz"])
    right["grasp"] = dict(contacts=[pose - half, pose + half], width_mm=20, error_mm=1)
    assert robot.move_both(left, right).reached
    before = scene.step_count
    with pytest.raises(ValueError, match="before closing"):
        robot.set_gripper("right", robot.CLOSE)
    assert scene.step_count == before
    assert robot.grasp_check("right", **evidence("right"))["status"] == "ready"
    assert robot.set_gripper("right", robot.CLOSE).commanded == "closed"


def test_precision_pick_sized_open_needs_physical_action(precision_pick):
    robot, scene, _ = precision_pick
    robot.preview_both(dict(hold=True), dict(gripper=robot.OPEN, gap_mm=34))
    rejected = robot.move_both(dict(xyz=[10., 10., 10.]), dict(gripper=robot.OPEN, gap_mm=34))
    assert rejected.steps_used == 0 and scene.step_count == 0
    robot.set_gripper("right", robot.OPEN)
    assert robot.set_gripper("right", robot.CLOSE).commanded == "closed"
    robot.set_gripper("right", robot.OPEN, gap_mm=88)
    with pytest.raises(ValueError, match="before closing"):
        robot.set_gripper("right", robot.CLOSE)
    robot.grasp_check("right", cancel=True)
    assert robot.set_gripper("right", robot.CLOSE).commanded == "closed"


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("loss", ["tool", "step", "history"])
def test_grip_uses_current_opening_after_lost_reply_or_history(precision_pick, monkeypatch, arm, loss):
    robot, scene, evidence = precision_pick
    pose = _grasp_entry()
    if arm == "left":
        pose["xyz"][0] -= .5
        pose["grasp"]["contacts"][:, 0] -= .5
    assert robot.move_to(arm=arm, **pose).reached
    historical = robot.state().step
    robot.grasp_check(arm, **evidence(arm))
    execute = robot._backend.execute_tool
    move = scene.step

    def lost_reply(name, args):
        result = execute(name, args)
        if name in robot.STATEFUL_TOOLS:
            raise TimeoutError("lost tool result")
        return result

    def lost_step(action):
        result = move(action)
        if joint_gap_mm(scene.grip[arm]) >= 79.9:
            raise TimeoutError("lost last step")
        return result

    if loss == "history":
        robot.set_gripper(arm, robot.OPEN, gap_mm=80)
    else:
        with monkeypatch.context() as patch:
            if loss == "tool":
                patch.setattr(robot._backend, "execute_tool", lost_reply)
            else:
                patch.setattr(scene, "step", lost_step)
            with pytest.raises(TimeoutError):
                robot.set_gripper(arm, robot.OPEN, gap_mm=80)
        assert robot._last_state is None
    assert joint_gap_mm(scene.grip[arm]) == pytest.approx(80)
    before = scene.step_count
    assert joint_gap_mm(robot.state(historical).arm(arm).gripper) == pytest.approx(52)
    robot.camera_meta(step=historical)
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper(arm, robot.OPEN, gap_mm=58)
    assert scene.step_count == before and joint_gap_mm(scene.grip[arm]) == pytest.approx(80)
    assert robot.set_gripper(arm, robot.OPEN, gap_mm=85).steps_used > 0


def test_unknown_motion_requires_successful_refresh_before_wait(precision_pick, monkeypatch):
    robot, scene, _ = precision_pick
    robot.state()
    execute = robot._backend.execute_tool

    def lost_reply(name, args):
        if name == robot.STATE_TOOL:
            raise TimeoutError("lost state")
        execute(name, args)
        raise TimeoutError("lost motion")

    with monkeypatch.context() as patch:
        patch.setattr(robot._backend, "env_steps", lambda: None)
        patch.setattr(robot._backend, "execute_tool", lost_reply)
        with pytest.raises(TimeoutError, match="lost motion"):
            robot.wait(1)
        before = scene.step_count
        for _ in range(2):
            with pytest.raises(TimeoutError, match="lost state"):
                robot.wait(1)
        assert robot._last_state is None and scene.step_count == before
    robot.wait(1)
    assert scene.step_count == before + 1


def test_first_grasp_needs_live_state_before_dispatch(precision_pick, monkeypatch):
    robot, scene, _ = precision_pick
    native_tool = robot._backend.execute_tool
    requests = []

    def lost_state(name, args):
        requests.append(name)
        if name == robot.STATE_TOOL:
            raise RuntimeError("missing initial wrist state")
        return native_tool(name, args)

    with monkeypatch.context() as patch:
        patch.setattr(robot._backend, "execute_tool", lost_state)
        with pytest.raises(RuntimeError, match="missing initial wrist state"):
            robot.move_to(arm="right", **_grasp_entry())
    assert requests == [robot.STATE_TOOL]
    assert scene.step_count == 0
    assert robot.move_to(arm="right", **_grasp_entry()).reached


@pytest.mark.parametrize("command", ["open", "entry"])
def test_precision_pick_partial_open_after_delivery_failure_still_arms(precision_pick, monkeypatch, command):
    robot, scene, _ = precision_pick
    native_tool = robot._backend.execute_tool

    def lost_reply(name, args):
        # Allow the initial wrist read. Drop only the reply to the actual motion.
        reply = native_tool(name, args)
        if name in robot.STATEFUL_TOOLS:
            raise RuntimeError("lost after moving")
        return reply

    with monkeypatch.context() as patch:
        patch.setattr(robot._backend, "execute_tool", lost_reply)
        with pytest.raises(RuntimeError, match="lost after moving"):
            if command == "open":
                robot.set_gripper("right", robot.OPEN, gap_mm=35)
            else:
                entry = _grasp_entry()
                del entry["gripper"], entry["gap_mm"]
                robot.move_to(arm="right", **entry)
    before = scene.step_count
    assert before > 0
    with pytest.raises(ValueError, match="before closing"):
        robot.set_gripper("right", robot.CLOSE)
    assert scene.step_count == before


def test_handoff_zero_gap_needs_later_visual_confirmation(world, tmp_path):
    scene, sam3, _ = world
    toolkit = native.NativeToolkit(scene, sam3, tmp_path)
    robo = RobodojoOfficialColourRobot(native.NativeBackend(toolkit))
    assert "robo.transfer(" in api_reference(type(robo), compact=True)
    assert robo.handoff("left", "release", preview=True)["feasible"]
    assert scene.step_count == 0
    robo._ledger.set_context(cell=1)
    close = robo.handoff("left", "close")
    assert close.reached and close.right.holding is None and close.left is None
    assert close.right.width_m is None
    before = scene.step_count
    with pytest.raises(ValueError, match="end this call"):
        robo.handoff("left", "release", evidence="premature", confirmed=True)
    robo._ledger.set_context(cell=2)
    with pytest.raises(ValueError, match="confirmed"):
        robo.handoff("left", "release", evidence="no contact")
    robo._ledger.set_context(cell=3)
    with pytest.raises(ValueError, match="release"):
        robo.handoff("left", "withdraw", dict(xyz=[-.2, 0, .95]))
    assert scene.step_count == before
    # The giver starts open in this fixture. Closing it requires a new receiver close.
    robo._ledger.set_context(cell=4)
    robo.set_gripper("left", robo.CLOSE)
    assert robo.handoff("left", "close").reached
    robo._ledger.set_context(cell=5)
    with pytest.raises(ValueError, match="evidence"):
        robo.handoff("left", "release", confirmed=True)
    robo._ledger.set_context(cell=6)
    assert robo.handoff("left", "release", confirmed=True, evidence="both pads visibly seated").reached


@pytest.mark.parametrize("giver,receiver", [("left", "right"), ("right", "left")])
def test_handoff_preserves_squeeze_until_verified(precision_pick, giver, receiver):
    robo, scene, evidence = precision_pick
    step = scene.step
    commands = []

    def contact(action):
        commands.append(action)
        _, reward, done, info = step(action)
        for a in kin.ARMS:
            scene.grip[a] = max(.12, scene.grip[a])
        return scene.get_obs(), reward, done, info

    scene.step = contact
    robo.set_gripper(giver, robo.CLOSE)
    assert robo.transfer(giver, "open", opening=.5).reached
    robo.grasp_check(receiver, **evidence(receiver))
    assert robo.transfer(giver, "close").reached
    with pytest.raises(ValueError, match="evidence"):
        robo.handoff(giver, "release")
    robo.set_gripper(receiver, robo.OPEN)
    with pytest.raises(ValueError, match="fresh"):
        robo.handoff(giver, "release", evidence="stale")
    assert robo.handoff(giver, "close").reached
    assert all(c[f"{giver}_ee_joint_state"] == [0.] for c in commands)
    commands.clear()
    # A nominal 10 mm release exceeds the raw .12 command but would still
    # squeeze the estimated 15 mm held span on the official interface.
    with pytest.raises(ValueError, match="widen"):
        robo.transfer(giver, "release", gap_mm=10, evidence="pads contact opposite faces")
    assert robo.transfer(giver, "release", opening=.5, evidence="pads contact opposite faces").reached
    x = -.25 if giver == "left" else .25
    assert robo.handoff(giver, "withdraw", dict(xyz=[x, -.15, .90], pitch=90, path="joint")).reached
    assert all(c[f"{receiver}_ee_joint_state"] == [0.] for c in commands)


def test_the_task_card_names_neither_the_task_nor_the_seed():
    from GCWM.prompt import TaskCard

    card = TaskCard(
        suite="arx_x5",
        task="secret_task_name",
        seed=7319,
        task_language="put the cube in the bowl",
        object_names=[],
        images={"cam_head": "/runs/x/card/cam_head.png"},
        max_env_steps=700,
        robot="robodojo_xpl_rgb",
        facts={"native action budget": "700"},
    )
    text = card.render()
    assert "secret_task_name" not in text and "7319" not in text
    assert "- task:" not in text and "- seed:" not in text and "seed " not in text
    assert "put the cube in the bowl" in text  # the instruction itself stays


def test_deploy_sends_the_policy_no_task_name_seed_or_layout():
    task_env = TaskEnv(Scene([CUBE]), step_lim=10)
    assert set(_deploy()._status(task_env)) == {"step", "step_limit"}


# -- RoboDojo Agent Track rule: the instruction is the official Detail Description -----------

DETAIL = (
    "Put the red cube into the blue bowl.\n"
    "Success: the cube rests inside the bowl and both arms are back at their start pose."
)


def test_the_instruction_is_the_official_detail_description_verbatim():
    obs = {
        "instruction": "put the cube in the bowl",
        "extra_info": {"detailed_instruction": DETAIL},
    }
    assert native.instruction_of(obs) == DETAIL
    # a description sent as lines is joined, not reworded
    lines = {"extra_info": {"detailed_instruction": DETAIL.split("\n")}}
    assert native.instruction_of(lines) == DETAIL


@pytest.mark.parametrize(
    "obs",
    [
        {"instruction": "put the cube in the bowl"},
        {"instruction": "put the cube in the bowl", "extra_info": {"detailed_instruction": "  "}},
        {"instruction": "put the cube in the bowl", "extra_info": None},
        {"instructions": "put the cube in the bowl", "extra_info": {"other": 1}},
    ],
)
def test_without_a_detail_description_the_instruction_falls_back(obs):
    assert native.instruction_of(obs) == "put the cube in the bowl"


def test_the_card_carries_the_detail_description_unchanged():
    from GCWM.prompt import TaskCard

    card = TaskCard(
        suite="arx_x5",
        task="t",
        seed=0,
        task_language=DETAIL,
        object_names=[],
        robot="robodojo_xpl_rgb",
    )
    text = card.render()
    assert text.endswith(f"## Task\n\n{DETAIL}")  # preserve the benchmark's wording and line breaks
    assert "\\n" not in text  # no repr-escaped line breaks


@pytest.mark.parametrize("change", ["lift", "single_lift", "partial_lift", "slip", "turn", "observe"])
def test_measured_release_checks_current_grasp_at_each_entrance(world, tmp_path, change):
    case = _measured_insert_case(world, tmp_path, paired=change != "single_lift")
    robot, toolkit, scene, tips, entries, args = case
    _witness_insert(robot, entries)
    assert robot.insert(**args, **_insert_marks(robot, tips, entries))["reached"]

    def check():
        camera, step = "cam_left_wrist", robot.state().step
        toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(robot.CAMERAS))])()
        with patch.object(robot, "_view", return_value=sight.head_view()):
            marks = {name: robot.project(point, camera) for name, point in entries.items()}
            return robot.contact_check("right", "release", step=step, camera=camera, edges=marks)

    assert check()["status"] == "ready"
    tcp = robot.state().right.tcp_pos
    if change == "partial_lift":
        assert robot.set_gripper("right", robot.OPEN, opening=.25).opening == pytest.approx(.25)
        check()
    if change.endswith("lift"):
        assert robot.move_to(np.add(tcp, [0, 0, .05]), arm="right").reached
    elif change == "slip":
        tip = np.add(robot.held_tip("right")["xyz"], [0, 0, .025])
        marks = {c: robot.project(tip, c) for c in ("cam_head", "cam_right_wrist")}
        assert robot.held_tip("right", marks, step=robot.state().step)["status"] == "measured"
    elif change == "turn":
        # Turn about the first tip. Only the second tip leaves its entrance.
        target = np.add(tcp, [0, 0, .001])
        assert robot.move_to(target, arm="right", pitch=90, yaw=20).reached
        assert np.linalg.norm(np.subtract(tcp, robot.state().right.tcp_pos)) < .003
    elif change == "observe":
        target = np.add(robot.state().left.tcp_pos, [0, -.006, 0])
        assert robot.move_to(target, arm="left").reached
        assert check()["status"] == "ready"
        assert robot.set_gripper("right", robot.OPEN).opening == 1.
        return

    before = scene.step_count
    with pytest.raises(ContactEvidenceRequired, match="second" if change == "turn" else None):
        check()
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == before
