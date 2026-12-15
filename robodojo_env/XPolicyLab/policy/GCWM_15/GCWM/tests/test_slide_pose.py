"""Slide protection across consecutive visual measurements and re-registrations."""

import numpy as np
import pytest

from GCWM.hosts import robodojo_native as native
from GCWM.hosts import robodojo_sight as sight
from GCWM.hosts.slide_pose import merge_pose, update_pose
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import Scene, Segmenter


PANEL = dict(center=[.15, -.154, .785], size=[.18, .10, .04], margin=.008)


def test_signed_yaw_uses_the_original_extents_even_after_many_strokes():
    box, pose = PANEL, None
    for _ in range(30):
        box, pose = update_pose(box, [.001, 0.], -3., pose)
    assert box["size"] == pytest.approx([.10, .18, .04])
    assert box["center"] == pytest.approx([.18, -.154, .785])
    assert box["margin"] == PANEL["margin"]
    for _ in range(30):
        box, pose = update_pose(box, [-.001, 0.], 3., pose)
    assert box["center"] == pytest.approx(PANEL["center"])
    assert box["size"] == pytest.approx(PANEL["size"])


def test_repeated_protect_preserves_rotated_bounds():
    rotated, pose = update_pose(PANEL, [0., -.015], 10.)
    new_center = [.15, -.1691, .785]
    stale = dict(PANEL, center=new_center, margin=0.)
    assert merge_pose(stale, None) == (stale, None)
    for _ in range(10):
        box, pose = merge_pose(stale, pose)
        assert box["center"] == new_center
        assert box["size"] == pytest.approx(rotated["size"])
        assert box["margin"] == PANEL["margin"]
    measured = dict(box, size=[.22, .10, .05], margin=.010)
    larger, pose = merge_pose(measured, pose)
    assert larger["size"][0] >= .22 - 1e-12
    assert larger["size"][1] >= rotated["size"][1]
    assert larger["size"][2] == .05
    assert larger["margin"] == .010
    assert merge_pose(larger, pose) == (larger, pose)


def _head(index, yaw):
    """Project the same top texture at the known, independently specified pose."""
    cv2 = pytest.importorskip("cv2")
    view = sight.head_view()
    angle = np.radians(yaw * index)
    c, s = np.cos(angle), np.sin(angle)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * PANEL["size"][:2] / 2
    xy = corners @ np.array([[c, s], [-s, c]]) + PANEL["center"][:2] + [0., -.015 * index]
    row, col, _ = view.project(np.c_[xy, np.full(4, .805)])
    texture = np.random.default_rng(73).integers(60, 230, (48, 56, 3), dtype=np.uint8)
    transform = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [55, 0], [55, 47], [0, 47]]), np.float32(np.c_[col, row]))
    background = np.full((*view.shape, 3), 36, np.uint8)
    return cv2.warpPerspective(texture, transform, view.shape[::-1], dst=background,
                               borderMode=cv2.BORDER_TRANSPARENT)


class _PanelScene(Scene):
    def get_obs(self):
        obs = super().get_obs()
        obs["additional_info"] = {"custom_benchmark": {"benchmark_id": "custom10"}}
        obs["vision"]["cam_head"]["color"] = self.image
        return obs

    def step(self, action):
        self.image = self.next_image
        return super().step(action)


def _stroke(i):
    return dict(left=dict(hold=True), right=dict(xyz=[.15, -.09 - .015 * i, .795], path="line"),
                contact=dict(arm="right", body="gripper", obstacle="panel", start=0))


@pytest.fixture
def panel(tmp_path):
    scene = _PanelScene([])
    scene.image = scene.next_image = _head(0, 0.)
    tools = native.NativeToolkit(scene, Segmenter(scene), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(tools))
    assert robot.move_to([.15, -.09, .795], arm="right", pitch=90, yaw=0, roll=0).reached
    robot.protect("panel", **PANEL)
    robot.protect("block", [.079, -.286, .780], [.018, .018, .03], margin=0.)
    return robot, scene


@pytest.mark.parametrize("refresh", [False, True])
def test_small_rotations_block_the_fourth_stroke(panel, refresh):
    robot, scene = panel
    for i in range(1, 4):
        scene.next_image = _head(i, 3.5)
        assert robot.move_both(**_stroke(i)).reached
        slide = robot._ledger.records[-1].summary["slide"]
        assert slide["status"] == "followed"
        assert slide["yaw_deg"] == pytest.approx(3.5, abs=.6)
        if refresh:
            # The caller updated the centre but reused the original size.
            robot.protect("panel", slide["center"], PANEL["size"], margin=PANEL["margin"])
    assert robot.scene()["obstacles"]["panel"]["size"][1] == pytest.approx(.131, abs=.005)
    # The fourth pose at 14 degrees puts a corner inside the registered block.
    before = scene.step_count
    preview = robot.preview_both(**_stroke(4))
    assert not preview["feasible"] and "block" in preview["reason"]
    assert robot.move_both(**_stroke(4)).steps_used == 0
    assert scene.step_count == before


def test_straight_slide_and_retreat_remain_possible(panel):
    robot, scene = panel
    for i in range(1, 5):
        scene.next_image = _head(i, 0.)
        assert robot.preview_both(**_stroke(i))["predicted_reached"]
        assert robot.move_both(**_stroke(i)).reached
        assert robot._ledger.records[-1].summary["slide"]["status"] == "followed"
    assert robot.scene()["obstacles"]["panel"]["size"] == pytest.approx(PANEL["size"], abs=.001)
    assert robot.move_both(**_stroke(1)).reached
