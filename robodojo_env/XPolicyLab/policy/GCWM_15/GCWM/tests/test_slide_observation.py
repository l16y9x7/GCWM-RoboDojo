"""Synthetic observations on the calibrated horizontal plane, independent of robot motion."""

import numpy as np
import pytest

from GCWM.hosts import robodojo_sight as sight
from GCWM.slide_observation import observe_slide

cv2 = pytest.importorskip("cv2")
BOX = dict(center=[.08, -.12, .78], size=[.13, .10, .04], margin=.005)


def _image(delta=(0, 0), angle=0, extent=1.):
    view = sight.head_view()
    img = np.full((*view.shape, 3), 36, np.uint8)
    # Reproject the same texture at a new world pose.
    xy = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * BOX["size"][:2] * extent / 2
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    xy = xy @ np.array([[c, s], [-s, c]]) + BOX["center"][:2] + np.asarray(delta)
    r, col, _ = view.project(np.c_[xy, np.full(4, .8)])
    tex = np.random.default_rng(73).integers(60, 230, (48, 56, 3), dtype=np.uint8)
    m = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [55, 0], [55, 47], [0, 47]]), np.float32(np.c_[col, r])
    )
    return cv2.warpPerspective(tex, m, view.shape[::-1], dst=img, borderMode=cv2.BORDER_TRANSPARENT)


@pytest.mark.parametrize("delta", [(0, .015), (0, -.015), (-.015, 0)])
def test_trial_measures_translation_independently_of_command(delta):
    result = observe_slide(_image(), _image(delta), BOX, np.multiply(delta, .9))
    assert result["status"] == "followed"
    assert result["measured_xy"] == pytest.approx(delta, abs=.001)


@pytest.mark.parametrize("delta,angle,status", [
    ((0, 0), 0, "stalled"),
    ((.010, .015), 0, "drift"),
    ((0, .015), 11, "drift"),
])
def test_trial_checks_object_motion(delta, angle, status):
    result = observe_slide(_image(), _image(delta, angle), BOX, [0, .015])
    assert result["status"] == status


def test_trial_requires_distributed_evidence_outside_the_robot(monkeypatch):
    delta = [0, .015]
    for before, after in [
        (None, _image()), (_image(), b"bad"), (_image(), _image()[::2]),
        (_image(), np.zeros_like(_image())), (_image(extent=.35), _image(delta, extent=.35)),
    ]:
        assert observe_slide(before, after, BOX, delta)["status"] == "uncertain"
    monkeypatch.setattr(sight, "robot_pixels",
                        lambda view, state, **kw: np.full(view.shape, state["occluded"]))
    for first in (False, True):
        states = ({"occluded": first}, {"occluded": not first})
        result = observe_slide(_image(), _image(delta), BOX, delta, states=states)
        assert result["status"] == "uncertain"
