"""Independent RGB renders of horizontal outlines from known pinhole poses."""

import json

import cv2
import numpy as np
import pytest

from GCWM import geometry
from GCWM.hosts.robodojo_sight import View
from GCWM.outline_stereo import _conflicting_arc, estimate_height
from GCWM.outline_vision import _source

RECT = np.array([[-0.057, -0.035], [0.057, -0.035], [0.057, 0.035], [-0.057, 0.035]])
PRONG = np.array(
    [
        [-0.02, -0.055],
        [0.02, -0.055],
        [0.02, -0.035],
        [0.008, -0.015],
        [0.008, 0.057],
        [-0.008, 0.057],
        [-0.008, -0.015],
        [-0.02, -0.035],
    ]
)
ANGLE = np.arange(72) * np.pi / 36
RING = 0.058 * np.stack((np.cos(ANGLE), np.sin(ANGLE)), 1)


def _view(pos):
    k = np.array([[520, 0, 319.5], [0, 520, 239.5], [0, 0, 1.0]])
    mat = np.eye(4)
    mat[:3, 3] = pos
    # Look at a fixed point independent of the test surface.
    z = np.asarray(pos) - [0, 0, 0.76]
    z /= np.linalg.norm(z)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    mat[:3, :3] = np.stack((x, np.cross(z, x), z), axis=1)
    return View(k, mat, (480, 640))


class Pair:
    def __init__(self, shape, z=0.8, second=(0.20, -0.10, 1.24)):
        self.xy = shape
        self.views = {}
        self.images = {}
        self.calls = []
        self.rc = self.render("north", (0, 0, 1.35), z)
        self.render("oblique", second, z)

    @property
    def CAMERAS(self):
        return tuple(self.views)

    def render(self, cam, pos, z):
        v = self.views[cam] = _view(pos)
        pts = geometry.project(v, np.column_stack((self.xy, np.full(len(self.xy), z))))
        image = self.images[cam] = np.full((*v.shape, 3), 35, np.uint8)
        cv2.fillPoly(image, [np.rint(pts[:, ::-1]).astype("int32")], (188, 161, 75))
        return pts

    def image(self, cam, *, step):
        assert step == 13
        self.calls.append(cam)
        return self.images[cam]

    def _view(self, cam, step):
        assert step == 13
        return self.views[cam]

    def run(self, prior=0.78, roi=None, error=2.0, images=None):
        images = {} if images is None else images
        spec = dict(z=prior, camera="north")
        if roi:
            box = np.r_[self.rc.min(0)[::-1] - 6, self.rc.max(0)[::-1] + 6].astype(int)
            spec.update(roi=box.tolist(), shape=roi)
        else:
            spec.update(rc=self.rc)
        s = _source(self, 13, spec, "north", error, images, None)
        return estimate_height(self, 13, s, images, pixel_error_px=error)


@pytest.mark.parametrize(
    ("xy", "kind"), [(RECT, "rectangle"), (RING, "circle"), (PRONG, "silhouette")]
)
@pytest.mark.parametrize("z", [0.748, 0.806])
def test_height_matches_plane_on_either_side_of_the_initial_hypothesis(xy, kind, z):
    pair = Pair(xy, z)
    images = {}
    for roi in (None, kind):
        match = pair.run(roi=roi, images=images)
        assert match["camera"] == "oblique"
        assert match["z"] == pytest.approx(z, abs=0.004)
        assert abs(match["z"] - z) * 1000 < match["z_error_mm"] < 23
        assert 0 < match["coverage"] <= 1
        json.dumps(match, allow_nan=False)
    assert pair.calls == ["north", "oblique"]


def test_retried_silhouette_reuses_delivered_views_and_original_pixels():
    pair = Pair(PRONG, .806)
    images = {}
    full = pair.run(roi="silhouette", images=images)
    bounds = np.r_[pair.rc.min(0)[::-1] - 6, pair.rc.max(0)[::-1] + 6].astype(int)
    bounds[3] = int(np.rint(pair.rc[:, 0].max())) + 1
    spec = dict(z=.78, camera="north", roi=bounds.tolist(), shape="silhouette")
    source = _source(pair, 13, spec, "north", 2., images, None)
    assert full is not None
    assert estimate_height(pair, 13, source, images, pixel_error_px=2.) == full
    assert pair.calls == ["north", "oblique"]


def test_pixel_error_does_not_shrink_by_counting_vertices():
    pair = Pair(RING, 0.806)
    standard = pair.run()
    assert pair.run(error=0.1) == standard
    assert pair.run(error=3.5)["z_error_mm"] > standard["z_error_mm"]
    assert pair.run(error=20) is None


@pytest.mark.parametrize(
    "problem",
    ["duplicate", "missing", "occluded", "weak", "outside", "behind", "flat", "wrong_shape"],
)
def test_uninformative_view_produces_no_height(problem):
    pair = Pair(RECT, 0.807)
    if problem == "duplicate":
        pair.images["oblique"] = pair.images["north"].copy()
    elif problem == "missing":
        del pair.images["oblique"]
    elif problem == "occluded":
        pair.images["oblique"][:, :341] = 35
    elif problem == "weak":
        pair = Pair(RECT, 0.807, (0.01, 0.01, 1.35))
    elif problem == "outside":
        pair.views["oblique"].pose[0, 3] += 1.5
    elif problem == "behind":
        pair.views["oblique"].rot[:, 1:] *= -1
    elif problem == "flat":
        pair.images["oblique"].fill(100)
    elif problem == "wrong_shape":
        pair.images["oblique"] = pair.images["oblique"][::2, ::2]
    assert pair.run() is None


def test_only_world_coordinates_or_only_one_view_never_request_an_image():
    pair = Pair(RECT)
    fixed = _source(pair, 13, dict(xy=RECT), "north", 2, {}, None)
    assert estimate_height(pair, 13, fixed, {}) is None
    del pair.views["oblique"]
    assert pair.run() is None
    assert not pair.calls


def test_same_optical_center_cannot_recover_height():
    pair = Pair(RING, second=(0, 0, 1.35))
    pair.views["oblique"].fx *= 1.3
    assert pair.run() is None
    assert "oblique" not in pair.calls


def test_disagreeing_witness_cameras_do_not_select_a_winner():
    pair = Pair(RING, 0.807)
    assert pair.run()["z"] == pytest.approx(0.807, abs=0.003)
    # A competing height on the same source rays, rendered in a third view.
    pair.xy = RING * ((0.754 - 1.35) / (0.807 - 1.35))
    pair.render("other", (-0.21, -0.1, 1.24), 0.754)
    saved = pair.images.pop("oblique")
    assert pair.run()["z"] == pytest.approx(0.754, abs=0.003)
    pair.images["oblique"] = saved
    assert pair.run() is None


def test_repeated_edges_along_the_epipolar_line_are_ambiguous():
    xy = RECT * [0.09, 0.65]
    pos = (0.22, 0, 1.24)
    pair = Pair(xy, 0.81, pos)
    assert pair.run()["z"] == pytest.approx(0.81, abs=0.003)
    saved = pair.images["oblique"]
    pair.xy = xy * ((0.75 - 1.35) / (0.81 - 1.35))
    pair.render("oblique", pos, 0.75)
    assert pair.run()["z"] == pytest.approx(0.75, abs=0.003)
    pair.images["oblique"] = np.maximum(saved, pair.images["oblique"])
    assert pair.run() is None


@pytest.mark.parametrize("start", [0, 17, 87])
def test_competing_arc_is_not_merely_an_occlusion(start):
    votes = np.zeros((81, 96))
    votes[40] = 1
    arc = (start + np.arange(21)) % 96
    votes[40, arc] = 0
    assert not _conflicting_arc(votes, 40, 5)
    votes[66, arc] = 0.94
    assert _conflicting_arc(votes, 40, 5)
    votes[44, arc] = 0.9
    assert not _conflicting_arc(votes, 40, 5)


def test_two_visible_levels_of_same_solid_are_not_one_plane():
    pos = (0.25, 0, 1.24)
    pair = Pair(RECT, 0.81, pos)
    top = pair.images["oblique"]
    assert pair.run() is not None
    # Extrude a surface along primary rays. The object appears unchanged
    # from above while two opposite edges at different heights are visible.
    pair.xy = RECT * ((0.755 - 1.35) / (0.81 - 1.35))
    pair.render("oblique", pos, 0.755)
    pair.images["oblique"] = np.maximum(top, pair.images["oblique"])
    assert pair.run() is None
