"""Project boxes in world coordinates without adding data to the source view."""

from copy import deepcopy

import numpy as np
import pytest

from GCWM.goal_overlay import draw_goal_overlay
from GCWM.hosts.robodojo_sight import View

_GOAL = dict(center=[.0, 0., -1.1], size=[.4, .2, .2])


def _camera():
    # Camera looks along -z. At z=-1 the scale is 200 pixels per metre.
    return View([[200., 0, 320.], [0, 200., 240.], [0, 0, 1]], np.eye(4), (480, 640))


def _frame():
    return np.full((480, 640, 3), (17, 85, 163), dtype=np.uint8)


def test_rgb_overlay_marks_only_the_outlines_and_legend():
    image = _frame()
    image.flags.writeable = False
    goal = deepcopy(_GOAL)
    rgb = draw_goal_overlay(image, _camera(), goal=goal,
                            estimate=dict(goal, center=[.7, 0., -1.1]),
                            reference=dict(goal, center=[-.7, 0., -1.1]), within=False)
    assert goal == _GOAL
    np.testing.assert_array_equal(image, _frame())
    assert rgb.shape == image.shape and rgb.dtype == np.uint8
    assert not np.shares_memory(rgb, image)
    assert tuple(rgb[220, 320]) == (42, 224, 255)
    assert tuple(rgb[240, 320]) == (17, 85, 163)
    assert np.any(np.all(rgb[200:280, 400:530] == (255, 181, 51), axis=-1))
    assert np.any(np.all(rgb[200:280, 110:240] == (245, 245, 245), axis=-1))


def test_full_world_axes_and_yaw_produce_the_same_box_when_level():
    image, view = _frame(), _camera()
    def render(**orient):
        return draw_goal_overlay(image, view, goal=dict(_GOAL, **orient))
    yawed = render(yaw_deg=90.)
    np.testing.assert_array_equal(yawed, render(axes=[[0, -1, 0], [1, 0, 0], [0, 0, 1]]))
    assert tuple(yawed[200, 320]) == (42, 224, 255)
    # The long local X axis now points towards the camera, and Z points right.
    upright = render(axes=[[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    assert tuple(upright[218, 320]) == (42, 224, 255)
    assert tuple(upright[240, 342]) == (42, 224, 255)
    assert tuple(upright[240, 360]) == (17, 85, 163)


def test_ik_tolerance_changes_the_label_but_not_the_prediction():
    def render(flag):
        return draw_goal_overlay(_frame(), _camera(), goal=_GOAL, estimate=_GOAL, within=flag)
    miss, hit = render(False), render(True)
    assert np.any(miss != hit)
    np.testing.assert_equal(miss[30:-30], hit[30:-30])
    # A coincident estimate must leave parts of the solid goal visible.
    assert np.any(np.all(hit[210:270] == (42, 224, 255), axis=-1))
    assert np.any(np.all(hit[210:270] == (255, 181, 51), axis=-1))


@pytest.mark.parametrize("bad", [
    dict(center=[0, 0, .5]), dict(center=[0, 0, 0]), dict(center=[5, 0, -1]),
    dict(center=[0, np.nan, -1]), dict(center=[0, 0]), dict(size=[0, .2, 1]),
    dict(size=[1e-8]*3), dict(yaw_deg=np.inf), dict(axes=np.zeros((3, 3))),
])
def test_invalid_or_invisible_bounds_never_show_a_partial_plan(bad):
    image, view = _frame(), _camera()
    shape = dict(_GOAL, **bad)
    assert draw_goal_overlay(image, view, goal=shape) is None
    assert draw_goal_overlay(image, view, goal=_GOAL, estimate=shape) is None
    np.testing.assert_array_equal(image, _frame())


def test_unavailable_view_or_wrong_resolution():
    assert draw_goal_overlay(_frame(), None, goal=_GOAL) is None
    assert draw_goal_overlay(_frame()[1:], _camera(), goal=_GOAL) is None
    assert draw_goal_overlay(_frame()[:, :, 0], _camera(), goal=_GOAL) is None
    assert draw_goal_overlay(None, _camera(), goal=_GOAL) is None
