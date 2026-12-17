"""Render solid prisms independently of the evidence sampler, using two calibrated RGB views."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.grasp_evidence import observed_section
from GCWM.hosts.robodojo_sight import View, intrinsic_matrix

cv2 = pytest.importorskip("cv2")


def _camera(center, offset):
    back = offset / np.linalg.norm(offset)
    right = np.cross([0., 0., 1.], back)
    right /= np.linalg.norm(right)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((right, np.cross(back, right), back))
    matrix[:3, 3] = center + offset
    return View(intrinsic_matrix(525.), matrix)


def _render(view, center, dimensions, rotation, circular, *, rim_only=False):
    """Fill the projected volume and its cap with different intensities."""
    if circular:
        angles = np.arange(256) * np.pi / 128
        outline = np.column_stack((np.cos(angles), np.sin(angles)))
    else:
        outline = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    ends = []
    for sign in (-1, 1):
        vertices = np.column_stack((outline, np.full(len(outline), sign))) * dimensions / 2
        row, col, _ = view.project(center + vertices @ rotation.T)
        ends.append(np.column_stack((col, row)).round().astype(np.int32))
    rgb = np.full((*view.shape, 3), 200, dtype=np.uint8)
    if not rim_only:
        cv2.fillConvexPoly(rgb, cv2.convexHull(np.vstack(ends)), (28, 28, 28))
    cv2.fillConvexPoly(rgb, ends[1], (120, 120, 120))
    return rgb


def _station(shape="circle", *, axis=2, issue=None):
    center = np.array([.08, .11, .93])
    rotation = np.roll(np.eye(3), axis - 2, axis=0)
    dimensions = np.array([.048 if shape != "rectangle" else .068, .048, .076])
    box = dict(center=center.tolist(), size=(rotation @ dimensions).tolist(), margin=.002)
    grasp = dict(contacts=[(center + rot * rotation[:, 1]).tolist() for rot in (-.024, .024)],
                 error_mm=1.4, width_mm=48.)
    pose = dict(xyz=(center + .011 * rotation[:, 2]).tolist(), grasp=grasp)
    offsets = [np.array([-.25, -.12, .19]), np.array([.16, -.24, .12])]
    if issue == "parallax":
        offsets[1] = offsets[0] + [.001, .001, .001]
    if issue == "distant":
        offsets[1] *= 12
    views, images = {}, {}
    for name, offset in zip(("cam_head", "cam_right_wrist"), offsets):
        view = views[name] = _camera(center, rotation @ offset)
        original = name == "cam_head"
        shifted = center + ([.015, -.012, 0.] if issue == "moved" and not original else np.zeros(3))
        circular = shape == "circle"
        if issue == "different_shape" and not original:
            circular = not circular
        images[name] = _render(view, shifted, dimensions, rotation, circular, rim_only=issue == "rim_only")
        if issue == "blank" and not original:
            images[name].fill(0)
    capture = SimpleNamespace(index=lambda step: 6 if issue == "stale" else 7,
                              delivered_endpoint_cameras=lambda step: set(images))
    if issue == "undelivered":
        images.clear()
    if issue == "one_view":
        del images["cam_head"]
    reads = []

    def image(camera, *, step):
        assert step == 7
        reads.append(camera)
        return images[camera]

    robot = SimpleNamespace(
        _ledger=SimpleNamespace(memory=SimpleNamespace(step=7)),
        _backend=SimpleNamespace(_capture=None if issue == "no_capture" else capture),
        _view=lambda camera, step: views[camera], image=image,
    )
    return (robot, box, pose, rotation), reads


@pytest.mark.parametrize("shape", ["circle", "rectangle", "square"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_two_current_views_confirm_a_section_without_changing_the_collision_box(shape, axis):
    args, reads = _station(shape, axis=axis)
    _, box, pose, _ = args
    before = deepcopy((box, pose))
    profile, evidence = observed_section(*args)
    assert set(evidence["cameras"]) == set(reads) == {"cam_head", "cam_right_wrist"}
    assert len(reads) == 2 and evidence["step"] == 7
    assert profile["center_xyz"] == pytest.approx(pose["xyz"], abs=.0011)
    assert profile["error_mm"] >= pose["grasp"]["error_mm"]
    if shape == "circle":
        assert evidence["section"] == "circle" and profile["radius_mm"] == pytest.approx(24.)
    else:
        assert evidence["section"] == "rectangle"
        assert profile["size_mm"] == pytest.approx([68 if shape == "rectangle" else 48, 48])
    assert (box, pose) == before


@pytest.mark.parametrize("issue", ["no_capture", "stale", "undelivered", "one_view", "parallax", "distant"])
def test_absent_or_unusable_pair_does_not_request_more_images(issue):
    args, reads = _station(issue=issue)
    assert observed_section(*args) is None
    assert not reads


@pytest.mark.parametrize("issue", ["blank", "moved", "different_shape", "rim_only"])
def test_conflicting_or_incomplete_rgb_evidence_does_not_offer_a_profile(issue):
    args, reads = _station(issue=issue)
    assert observed_section(*args) is None
    assert len(reads) == 2


def test_grasp_contacts_inconsistent_with_visible_radius_are_not_replaced():
    args, _ = _station()
    args[2]["grasp"]["contacts"][0][1] += .010
    assert observed_section(*args) is None


def test_rectangle_never_reduces_the_declared_entry_width():
    args, _ = _station("rectangle")
    args[2]["grasp"]["width_mm"] = 52
    profile, _ = observed_section(*args)
    assert profile["size_mm"] == pytest.approx([68, 52])


@pytest.mark.parametrize("conflict", ["duplicate", "outside", "wrong_height", "wide"])
def test_geometric_contradictions_preclude_automatic_suggestions(conflict):
    args, _ = _station("rectangle" if conflict == "outside" else "circle")
    grasp = args[2]["grasp"]
    a, b = grasp["contacts"]
    if conflict == "duplicate":
        b[:] = a
    elif conflict == "outside":
        a[1] -= .05
    elif conflict == "wrong_height":
        a[2] -= .07
        b[2] -= .07
    else:
        grasp["width_mm"] = 78
    assert observed_section(*args) is None


@pytest.mark.parametrize("missing", ["empty", "undecoded", "different_resolution", "behind"])
def test_invalid_delivered_image_or_camera_pose_does_not_raise(missing):
    args, _ = _station()
    robot = args[0]
    if missing == "behind":
        robot._view("cam_right_wrist", 7).rot[:, ::2] *= -1
    else:
        rgb = robot.image("cam_right_wrist", step=7)
        bad = {"empty": None, "undecoded": rgb.astype(np.float32), "different_resolution": rgb[::2, ::2]}
        robot.image = lambda camera, step: bad[missing]
    assert observed_section(*args) is None
