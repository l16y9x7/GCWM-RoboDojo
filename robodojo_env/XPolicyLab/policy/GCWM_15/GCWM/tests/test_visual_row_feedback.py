"""Branch-specific diagnostics never change vision inputs or evidence."""

import ast
import json

import numpy as np
import pytest

from GCWM.lite_measure_display import project_measurement
from GCWM.visual_batch import _input_note

from .test_outline_vision import BLOCK, REGION, Camera, face
from .test_robodojo_colour import world  # noqa: F401
from .test_visual_batch import _case


@pytest.mark.parametrize("row,unused", [
    (dict(views={}), "limit roi pixel_error_px tolerance axial_tolerance refine"),
    (dict(views={}, direction=[0, 1, 0]), "limit roi"),
    (dict(marks={}), "direction limit boxes pixel_error_px tolerance axial_tolerance refine"),
    (dict(camera="cam_head"), "boxes pixel_error_px tolerance axial_tolerance refine"),
    (dict(outlines=[]), "limit"),
])
def test_unused_options_only_in_the_respective_branch(row, unused):
    assert _input_note(row) is None
    for key in unused.split():
        assert key in _input_note(dict(row, **{key: True}))
    assert _input_note(dict(row, refine=False, tolerance=None)) is None


def test_triangulation_does_not_imply_gap_precision_and_marks_still_work(
    world, tmp_path,  # noqa: F811
):
    robot, scene, views, args = _case(world, tmp_path)
    step, start = args["step"], scene.step_count
    spec = dict(views=views["first"], pixel_error_px=1., tolerance=.002, refine=True)
    tri, gap = robot.measure_candidates(
        [spec, dict(spec, direction=args["direction"], refine=False)], step=step
    )
    a, b = ast.literal_eval(repr([tri, gap]))
    assert "Triangulation ignored pixel_error_px, tolerance, refine" in a["input_note"]
    assert "direction" in a["input_note"] and "precision_ok" not in tri
    assert a["status"] == tri["status"] == "measured"
    assert "input_note" not in tri and json.loads(json.dumps(tri)) == dict(tri)
    assert "input_note" not in b and "precision_ok" in gap
    assert gap["same_pixels_as"] == tri["evidence_id"]
    assert robot.held_tip("right", tri)["status"] == "measured"
    assert scene.step_count == start


def test_closed_outline_failure_labels_source_without_rewriting_error_or_neighbor():
    camera = Camera()
    good = face(camera, BLOCK)
    wrong = dict(roi=(0, 0, 80, 80), shape="rectangle", z=.8)
    rows = camera.measure_candidates([
        dict(outlines=[good, wrong]), dict(outlines=[good, dict(xy=REGION)]),
    ], step=0)
    failed, valid = rows
    a, b = ast.literal_eval(repr(rows))
    assert a["input_note"] == "Outline B."
    assert "No supported closed outline" in a["reason"] == failed["reason"]
    assert failed["status"] == "unknown" and failed["evidence_id"] is None
    assert "input_note" not in failed and "input_note" not in b
    assert valid["containment"] == "inside"
    assert project_measurement(a)["input_note"] == "Outline B."


@pytest.mark.parametrize("side,roi,detail", [
    ("left", (145, 155, 259, 312), "ROI left"),
    ("top", (122, 181, 259, 312), "ROI top"),
    ("right", (122, 155, 230, 312), "ROI right"),
    ("bottom", (122, 155, 259, 277), "ROI bottom"),
    ("frame", (0, 155, 95, 312), "Frame left"),
])
def test_unresolved_clipping_reports_real_side(side, roi, detail):
    camera = Camera()
    camera.frame = np.zeros((480, 640, 3), np.uint8)
    if side == "frame":
        camera.frame[190:245, :42] = 200
    else:
        camera.frame[190:245, 140:240] = 200
        if side == "top":
            camera.frame[175:198, 183:209] = 200
        if side == "bottom":
            camera.frame[237:292, 183:209] = 200
    spec = dict(roi=roi, shape="silhouette", z=.8)
    row, = camera.measure_candidates([dict(outlines=[spec, dict(xy=REGION)])], step=0)
    assert row["status"] == "unknown" and row["reason"] == "Silhouette clipped at image or ROI edge"
    note = ast.literal_eval(repr(row))["input_note"]
    assert "Outline A." in note and detail in note
    assert ("another view" in note) == (side == "frame")
    assert spec["roi"] == roi and not camera._show_requests


@pytest.mark.parametrize("roi", [
    (140, 165, 263, 268), (117, 190, 263, 268),
    (117, 165, 240, 268), (117, 165, 263, 245),
    (141, 189, 263, 268), (117, 165, 239, 244),
    (117, 165, 263, 246),  # one blank row can be lost to closing
])
def test_tight_silhouette_matches_padded_crop_in_original_coordinates(roi):
    camera = Camera()
    camera.frame = np.zeros((480, 640, 3), np.uint8)
    camera.frame[190:245, 140:240] = 200
    spec = dict(roi=roi, shape="silhouette", z=.8, z_error_mm=2)

    def query(a):
        return dict(outlines=[a, dict(xy=REGION)], axis=[1, 0], limits_mm=[15, 55])

    tight, full = camera.measure_candidates([
        query(spec), query(dict(spec, roi=(117, 165, 263, 268))),
    ], step=0)
    for key in ("axis_gap_mm", "axis_error_mm", "spacing_review", "sources"):
        assert tight[key] == full[key]
    assert spec["roi"] == roi and tight["evidence_id"] is None


def test_retry_rejects_new_neighbor_joined_only_by_closing():
    camera = Camera()
    camera.frame = np.zeros((480, 640, 3), np.uint8)
    camera.frame[190:245, 140:240] = 200
    # A separate thin object across a one-pixel gap would merge into the main outline.
    camera.frame[246, 165:220] = 200
    spec = dict(roi=(120, 170, 260, 245), shape="silhouette", z=.8)
    row, = camera.measure_candidates([dict(outlines=[dict(xy=REGION), spec])], step=0)
    assert row["status"] == "unknown" and row["evidence_id"] is None
    assert "Outline B. Include a border at ROI bottom." in repr(row)


def test_retry_that_reaches_actual_frame_edge_keeps_view_hint():
    camera = Camera()
    camera.frame = np.zeros((480, 640, 3), np.uint8)
    camera.frame[450:, 140:200] = 200
    spec = dict(roi=(120, 402, 230, 478), shape="silhouette", z=.8)
    row, = camera.measure_candidates([dict(outlines=[spec, dict(xy=REGION)])], step=0)
    assert row["status"] == "unknown" and "Frame bottom" in repr(row)


def test_shape_is_only_an_roi_option_and_stale_marks_are_not_relabelled():
    camera = Camera()
    camera.now = 3
    wrong = dict(face(camera, BLOCK), shape="silhouette")
    spec = dict(outlines=[wrong, dict(xy=REGION)])
    with pytest.raises(ValueError, match="Got 1, current 3.*Re-mark"):
        camera.measure_candidates([spec], step=1)
    row, = camera.measure_candidates([spec], step=3)
    assert "Unknown outline fields" in row["reason"] and "shape applies only to roi" in repr(row)
    assert "input_note" not in row
    del wrong["shape"]
    correct, = camera.measure_candidates([spec], step=3)
    assert correct["containment"] == "inside"
    assert "input_note" not in repr(correct)


def test_pair_of_clipped_outlines_diagnosed_together_on_cached_image_only(monkeypatch):
    camera = Camera()
    reads = []
    image = camera.image

    def read(name, *, step):
        reads.append(name)
        return image(name, step=step)

    monkeypatch.setattr(camera, "image", read)
    a = dict(roi=(145, 155, 259, 312), shape="silhouette", z=.8)
    b = dict(roi=(391, 150, 486, 313), shape="silhouette", z=.8)
    pair, other = camera.measure_candidates([
        dict(outlines=[a, b]),
        dict(outlines=[a, dict(b, camera="cam_left_wrist")]),
    ], step=0)
    first, second = ast.literal_eval(repr([pair, other]))
    assert "ROI left" in first["input_note"] and "ROI right" in first["input_note"]
    assert "Outline B" in first["input_note"] and "Outline B" not in second["input_note"]
    assert reads == ["cam_head"]
    assert pair["reason"] == other["reason"] and pair["evidence_id"] is None
