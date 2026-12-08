"""Slim geometry provenance and conservative height quality, without simulator access."""

from __future__ import annotations

import importlib.util
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from XPolicyLab.policy.SlimRoboHarness.runtime.hosts import robodojo_sight as sight
from XPolicyLab.policy.SlimRoboHarness.runtime.hosts import robodojo_tools as tools
from XPolicyLab.policy.SlimRoboHarness.runtime.hosts import robodojo_native as native
from XPolicyLab.policy.SlimRoboHarness.runtime.robodojo_xpl_rgb import RobodojoOfficialColourRobot


CAMERAS = ["cam_head", "cam_left_wrist", "cam_right_wrist"]


@pytest.fixture
def scene(monkeypatch):
    mask = np.zeros((480, 640), dtype=bool)
    mask[200:220, 300:320] = True
    obs = {
        "vision": {name: {"color": np.full((480, 640, 3), i, dtype=np.uint8)}
                   for i, name in enumerate(CAMERAS)},
        "state": {}, "additional_info": {"robodojo": {"step": 305}},
    }
    sam = SimpleNamespace(segment=lambda *args, **kwargs: SimpleNamespace(
        found=True, score=0.99, mask=mask.copy(),
    ))
    primitives = SimpleNamespace(
        env=SimpleNamespace(get_obs=lambda: obs), sam3_client=sam,
        _geometry_native_step=17,
    )
    measurement = {
        "points": np.array([[0.1, 0.1, 0.80], [0.12, 0.1, 0.81]]),
        "rows": np.array([200, 201]), "cols": np.array([300, 301]),
        "height_m": 0.045, "kind": "prism", "views": 2, "match": 0.94,
        "remembered": False, "outgrown": False, "search_boundary": False,
        "used_cameras": ["cam_head", "cam_left_wrist"],
    }
    known_inputs = []

    def measure(first, others, *, known=None):
        known_inputs.append(known)
        return deepcopy(measurement)

    monkeypatch.setattr(tools, "_view", lambda camera, state: sight.head_view())
    monkeypatch.setattr(sight, "robot_pixels", lambda view, state, **kwargs: np.zeros(mask.shape, bool))
    monkeypatch.setattr(sight, "seeds", lambda first: np.empty((0, 3)))
    monkeypatch.setattr(sight, "measure", measure)
    monkeypatch.setattr(tools, "object_geometry", lambda points: {
        "center_xyz": [0.1, 0.1, 0.7875], "top_z": 0.81,
        "height_m": 0.045, "length_m": 0.03, "width_m": 0.02,
        "grasp_yaw": 0.0,
    })
    return SimpleNamespace(
        primitives=primitives, obs=obs, sam=sam, mask=mask,
        measurement=measurement, known_inputs=known_inputs,
    )


def locate(scene):
    return tools.locate(scene.primitives, "the red block")


def test_fresh_multiview_quality_survives_robot_return_without_sam_score_confusion(scene):
    payload = locate(scene)
    robot = object.__new__(RobodojoOfficialColourRobot)
    robot._readonly = lambda name, kwargs: payload
    obj = robot.locate("the red block")
    assert obj.score == 0.99
    assert obj.geometry_quality["match"] == 0.94
    assert obj.geometry_quality["source"] == "fresh_multiview"
    assert obj.geometry_quality["height_usable"] is True
    assert obj.source["used_cameras"] == ["cam_head", "cam_left_wrist"]
    assert "cam_right_wrist" not in obj.source["used_cameras"]
    assert obj.source["native_step"] == 17
    assert obj.source["observation_step"] == 305
    payload["geometry_quality"]["warnings"].append("changed_after_return")
    assert not obj.geometry_quality["warnings"]


@pytest.mark.parametrize("changes,warning", [
    ({"views": 1, "match": None, "used_cameras": ["cam_head"]}, "single_view_height_estimate"),
    ({"match": 0.7}, "rough_multiview_match"),
    ({"search_boundary": True}, "height_search_boundary"),
    ({"clipped_view": True}, "view_clipped_at_image_edge"),
    ({"robot_overlap": True}, "measured_mask_overlaps_robot"),
    ({"occluded_view": True, "occluded_cameras": ["cam_left_wrist"]}, "contributing_view_occluded"),
    ({"outgrown": True}, "previous_height_no_longer_fits"),
    ({"used_cameras": []}, "camera_provenance_incomplete"),
])
def test_unreliable_geometry_is_not_promoted_by_high_sam_score(scene, changes, warning):
    scene.measurement.update(changes)
    result = locate(scene)
    assert result["found"] and result["score"] == 0.99
    assert result["geometry_quality"]["height_usable"] is False
    assert warning in result["geometry_quality"]["warnings"]


def test_occlusion_blocks_height_use_even_with_matching_views(scene, monkeypatch):
    monkeypatch.setattr(tools, "_behind_robot", lambda mask, outline: True)
    result = locate(scene)
    assert not result["geometry_quality"]["height_usable"]
    assert "primary_view_occluded" in result["geometry_quality"]["warnings"]


def test_cached_height_retains_original_source_and_is_not_fresh(scene):
    first = locate(scene)
    scene.primitives._geometry_native_step = 18
    scene.obs["additional_info"]["robodojo"]["step"] = 306
    scene.measurement.update(views=1, match=None, remembered=True, used_cameras=["cam_head"])
    second = locate(scene)
    assert scene.known_inputs[-1] == (0.045, "prism", 0.94)
    assert second["source"]["native_step"] == 18
    assert second["source"]["height_source"] == first["source"]["height_source"]
    assert second["source"]["height_source"]["native_step"] == 17
    assert second["geometry_quality"]["source"] == "cached_height"
    assert not second["geometry_quality"]["height_usable"]


@pytest.mark.parametrize("change", ["mask", "image", "pose", "legacy"])
def test_query_text_alone_cannot_reuse_another_objects_height(scene, monkeypatch, change):
    locate(scene)
    if change == "mask":
        scene.mask[:] = np.roll(scene.mask, 30, axis=1)
    elif change == "image":
        scene.obs["vision"]["cam_head"]["color"][0, 0] = 7
    elif change == "pose":
        moved = sight.head_view()
        moved.pose[0, 3] += 0.03
        monkeypatch.setattr(tools, "_view", lambda camera, state: moved)
    else:
        scene.primitives._measured_heights["the red block"] = (0.04, "prism", 0.98)
    result = locate(scene)
    assert scene.known_inputs[-1] is None
    assert result["source"]["cache_rejected"] == "object_identity_unmatched"
    # A valid fresh remeasurement can replace the rejected cache.
    assert result["geometry_quality"]["source"] == "fresh_multiview"
    assert result["geometry_quality"]["height_usable"]


def test_measurement_source_is_frozen_before_segmentation(scene):
    original = scene.sam.segment

    def segment(*args, **kwargs):
        scene.obs["additional_info"]["robodojo"]["step"] = 999
        scene.primitives._geometry_native_step = 999
        return original(*args, **kwargs)

    scene.sam.segment = segment
    result = locate(scene)
    assert result["source"]["native_step"] == 17
    assert result["source"]["observation_step"] == 305


@pytest.mark.parametrize("failure", ["missing_camera", "missing_image", "sam_error", "no_object", "measure_error"])
def test_failure_paths_keep_provenance_and_unavailable_quality(scene, monkeypatch, failure):
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic measurement failure")
    if failure == "missing_camera":
        del scene.obs["vision"]["cam_head"]
    elif failure == "missing_image":
        scene.obs["vision"]["cam_head"]["color"] = None
    elif failure == "sam_error":
        scene.sam.segment = fail
    elif failure == "no_object":
        scene.sam.segment = lambda *args, **kwargs: SimpleNamespace(found=False, score=0.1)
    else:
        monkeypatch.setattr(sight, "measure", fail)
    result = locate(scene)
    assert result["geometry_quality"]["source"] == "unavailable"
    assert result["geometry_quality"]["height_usable"] is False
    assert result["source"]["native_step"] == 17
    assert result["source"]["observation_step"] == 305


def test_missing_geometry_invalidates_an_otherwise_good_measurement(scene, monkeypatch):
    monkeypatch.setattr(tools, "object_geometry", lambda points: None)
    result = locate(scene)
    assert result["geometry_quality"]["source"] == "unavailable"
    assert not result["geometry_quality"]["height_usable"]
    assert "the red block" not in tools._heights(scene.primitives)


def test_nonfinite_geometry_is_not_advertised_as_usable(scene, monkeypatch):
    monkeypatch.setattr(tools, "object_geometry", lambda points: {
        "center_xyz": [0.1, 0.1, 0.8], "top_z": float("nan"),
        "height_m": 0.04, "length_m": 0.03, "width_m": 0.02,
    })
    result = locate(scene)
    assert result["geometry_quality"]["source"] == "unavailable"
    assert not result["geometry_quality"]["height_usable"]
    assert "top_z" not in result


def test_legacy_payload_quality_is_unknown_not_inferred_from_views(scene):
    payload = locate(scene)
    payload.pop("geometry_quality")
    payload.pop("source")
    robot = object.__new__(RobodojoOfficialColourRobot)
    robot._readonly = lambda name, kwargs: payload
    obj = robot.locate("the red block")
    assert obj.views == 2
    assert obj.geometry_quality["source"] == "unknown"
    assert not obj.geometry_quality["height_usable"]
    assert obj.source == {}


def test_real_shape_matching_reports_only_views_that_participated():
    spec = importlib.util.spec_from_file_location(
        "_slim_geometry_scenes", Path(__file__).with_name("test_robodojo_sight.py"),
    )
    scenes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scenes)
    shape = {"center": (0.18, 0.03), "size": (0.04, 0.04, 0.06)}
    head = sight.head_view()
    wrist = sight.wrist_view(scenes.HOME["right"])
    primary = sight.Sight(head, scenes.render(head, [shape]) == 0, camera="cam_head")
    other = sight.Sight(wrist, scenes.render(wrist, [shape]) == 0, camera="cam_right_wrist")
    # An occluded input which is rejected by shape matching must not downgrade
    # the valid measurements from the actual contributing cameras.
    absent_mask = np.zeros(wrist.shape, bool)
    absent_mask[20:22, 20:22] = True
    absent = sight.Sight(wrist, absent_mask, ~absent_mask, camera="cam_left_wrist")
    result = sight.measure(primary, [other, absent])
    assert result is not None and result["views"] == 2
    assert result["used_cameras"] == ["cam_head", "cam_right_wrist"]
    assert result["search_boundary"] is False
    assert result["occluded_view"] is False
    assert result["occluded_cameras"] == []


def test_native_toolkit_to_robot_preserves_actual_multiview_measurement(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "_slim_colour_scenes", Path(__file__).with_name("test_robodojo_colour.py"),
    )
    scenes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scenes)
    world = scenes.Scene([scenes.CUBE, scenes.BOWL])
    original = world.get_obs
    world.get_obs = lambda: {
        **original(), "additional_info": {"robodojo": {"step": world.step_count}},
    }
    toolkit = native.NativeToolkit(world, scenes.Segmenter(world), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(toolkit))
    obj = robot.locate("the cube")
    assert obj.found and obj.views == 2
    assert obj.geometry_quality["source"] == "fresh_multiview"
    assert obj.geometry_quality["match"] is not None
    assert obj.source["native_step"] == 0
    assert obj.source["observation_step"] == 0
    assert len(obj.source["used_cameras"]) == obj.views
    assert obj.source["height_source"]["measurement_id"] == obj.source["measurement_id"]
    assert obj.height_m == pytest.approx(0.035, abs=0.004)


@pytest.mark.parametrize("covered_share", [0.25, 0.5, 0.7])
def test_secondary_partial_mask_cannot_certify_height_despite_good_match(monkeypatch, covered_share):
    spec = importlib.util.spec_from_file_location(
        "_slim_occluded_colour_scenes", Path(__file__).with_name("test_robodojo_colour.py"),
    )
    scenes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scenes)
    world = scenes.Scene([scenes.CUBE])
    sam = scenes.Segmenter(world)
    whole = scenes.render(world.view("cam_right_wrist"), [scenes.CUBE]) == 0
    rows, cols = np.nonzero(whole)
    cut = int(rows.min() + (rows.max() - rows.min() + 1) * covered_share)
    occluder = np.zeros_like(whole)
    occluder[:cut, max(0, cols.min() - 10):cols.max() + 11] = True
    partial = whole & ~occluder
    assert not (partial & occluder).any()  # Correct SAM masks exclude the covering arm.
    assert tools._behind_robot(partial, occluder)
    original_robot_pixels = sight.robot_pixels

    def robot_pixels(view, state, own=None, **kwargs):
        if own == "right":
            return occluder.copy()
        return original_robot_pixels(view, state, own=own, **kwargs)

    def segment(image, **kwargs):
        result = sam.segment(image, **kwargs)
        if int(np.asarray(image)[0, 0, 0]) == 2 and result.found:
            mask = np.asarray(result.mask, bool) & ~occluder
            return SimpleNamespace(found=mask.sum() >= 20, mask=mask, score=0.99)
        return result

    monkeypatch.setattr(sight, "robot_pixels", robot_pixels)
    primitives = native._Primitives(world, SimpleNamespace(segment=segment))
    result = tools.locate(primitives, "the cube")
    quality = result["geometry_quality"]
    assert result["found"] and result["views"] >= 2
    assert quality["match"] >= tools.ROUGH_MATCH
    assert "cam_right_wrist" in result["source"]["used_cameras"]
    assert quality["occluded_cameras"] == ["cam_right_wrist"]
    assert "contributing_view_occluded" in quality["warnings"]
    assert quality["height_usable"] is False
    assert "the cube" not in tools._heights(primitives)
