"""Exercise the JSON camera transport before the real colour geometry tools."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("compact", [False, True])
def test_transported_cameras_keep_geometry_and_robot_images(monkeypatch, tmp_path, compact):
    pytest.importorskip("cv2", reason="Camera transport requires XPolicyLab's image dependencies")
    pytest.importorskip("h5py", reason="XPolicyLab's shared codec imports its HDF5 file helpers")
    monkeypatch.syspath_prepend(str(ROOT / "robodojo_env"))
    monkeypatch.syspath_prepend(str(ROOT / "console"))
    from XPolicyLab.utils.process_data import decode_obs_images

    sender = _load(
        "_camera_transport_sender",
        ROOT / "robodojo_env/src/eval_client/policy_access_client.py",
        monkeypatch,
    )
    receiver = _load(
        "_camera_transport_receiver",
        ROOT / "console/policy_xpolicylab/src/xpolicylab_client.py",
        monkeypatch,
    )
    colour = _load("_camera_transport_scene", ROOT / "tests/test_robodojo_colour.py", monkeypatch)
    scene = colour.Scene([colour.CUBE, colour.BOWL])
    original = scene.get_obs()
    # Distinct RGB colours survive JPEG compression and identify each fake camera.
    for index, camera in enumerate(colour.CAMERAS):
        original["vision"][camera]["color"][...] = 30
        original["vision"][camera]["color"][..., index] = 200
        view = scene.view(camera)
        original["vision"][camera]["intrinsic_matrix"] = [
            [view.fx, 0, view.cx],
            [0, view.fy, view.cy],
            [0, 0, 1],
        ]

    sent = sender._policy_observation(original, compact=compact)
    wire = json.loads(json.dumps(sender._json_value(sent)))
    restored = receiver._normalize_observation_images(wire)
    if compact:
        legacy = sender._policy_observation(original)
        for name in colour.CAMERAS:
            assert restored["vision"][name]["color"] == bytes(legacy["vision"][name]["color"])
            compact_color = json.dumps(sent["vision"][name]["color"])
            assert len(compact_color) < len(json.dumps(legacy["vision"][name]["color"]))
    decoded = decode_obs_images(restored)
    assert set(decoded["vision"]) == set(colour.CAMERAS)
    for index, camera in enumerate(colour.CAMERAS):
        image = decoded["vision"][camera]["color"]
        assert image.shape == (480, 640, 3)
        assert int(image.mean(axis=(0, 1)).argmax()) == index
        assert decoded["vision"][camera]["shape"] == list(image.shape)
        assert (
            decoded["vision"][camera]["intrinsic_matrix"]
            == original["vision"][camera]["intrinsic_matrix"]
        )
        assert isinstance(original["vision"][camera]["color"], np.ndarray)

    class Segmenter(colour.Segmenter):
        def segment(self, image, **kwargs):
            # The segmentation mask must have the size of the image SAM3 receives.
            assert image.shape == (480, 640, 3)
            marker = np.zeros_like(image)
            marker[0, 0, 0] = int(image.mean(axis=(0, 1)).argmax())
            return super().segment(marker, **kwargs)

    bridge = colour.xb.Bridge()
    bridge.update_obs(decoded)
    segmenter = Segmenter(scene)
    toolkit = colour.native.NativeToolkit(colour.xb.BridgeEnv(bridge), segmenter, tmp_path)
    robot = colour.RobodojoOfficialColourRobot(colour.native.NativeBackend(toolkit))
    for camera in colour.CAMERAS:
        assert robot.image(camera).shape == (480, 640, 3)
        assert robot.camera_meta(camera)["shape"] == [480, 640, 3]

    located = robot.locate("the cube")
    assert located.found and located.views >= 2 and not located.note
    assert colour._off(located.center_xyz, colour.CUBE) < 0.003
    assert located.height_m == pytest.approx(0.035, abs=0.004)
    assert {camera for camera, _ in segmenter.calls} == set(colour.CAMERAS)
    point = robot.back_project(*located.centroid)
    assert point.surface == "object"
    assert point.xyz[2] == pytest.approx(located.top_z, abs=0.005)
