"""Geometry quality remains visible without changing find's localization contract."""

from types import SimpleNamespace

import pytest

from XPolicyLab.policy.SlimRoboHarness.workspace_seed.primitives.api import Skills


@pytest.mark.parametrize("quality,needs_observation", [
    (None, True),
    ({"source": "single_view", "height_usable": False}, True),
    ({"source": "cached_height", "height_usable": False}, True),
    ({"source": "fresh_multiview", "height_usable": True, "match": 0.94}, False),
    ({"height_usable": "true"}, True),
])
def test_find_keeps_quality_and_does_not_conflate_segmentation_score_with_height(quality,
                                                                             needs_observation):
    source = {"native_step": 17, "used_cameras": ["cam_head", "cam_left_wrist"]}
    sight = SimpleNamespace(found=True, center_xyz=(0.1, 0.2, 0.9), score=0.99,
                            views=2, note=None, geometry_quality=quality, source=source)
    result = Skills(SimpleNamespace(locate=lambda *_args, **_kwargs: sight)).find("cup")
    assert result.ok  # localization semantics remain unchanged
    assert result.data["needs_observation"] is needs_observation
    assert result.data["object"]["views"] == 2
    assert result.data["object"]["source"] == source
    if quality is not None:
        assert result.data["object"]["geometry_quality"] == quality
    else:
        assert result.data["object"]["geometry_quality"]["source"] == "unknown"


def test_old_adapter_has_unknown_quality_not_an_implicit_pass():
    sight = SimpleNamespace(found=True, center_xyz=(0.1, 0.2, 0.9), score=0.99)
    result = Skills(SimpleNamespace(locate=lambda *_args, **_kwargs: sight)).find("cup")
    assert result.ok and result.data["needs_observation"]
    assert result.data["object"]["geometry_quality"]["height_usable"] is False


def test_missing_coordinate_does_not_pass_even_if_quality_claims_good_height():
    sight = SimpleNamespace(found=True, center_xyz=None,
                            geometry_quality={"height_usable": True})
    result = Skills(SimpleNamespace(locate=lambda *_args, **_kwargs: sight)).find("cup")
    assert not result.ok and result.data["needs_observation"]


@pytest.mark.parametrize("reason", ["segmentation_failed", "image_unavailable"])
def test_robot_tool_error_preserves_measurement_provenance_in_find_result(reason):
    from XPolicyLab.policy.SlimRoboHarness.runtime.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    payload = {"error": reason, "found": False, "camera": "cam_head",
               "geometry_quality": {"source": "unavailable", "height_usable": False,
                                    "warnings": [reason]},
               "source": {"measurement_id": "measurement_failed", "native_step": 17,
                          "observation_step": 305, "used_cameras": []}}
    backend = SimpleNamespace(execute_tool=lambda _name, _args: payload)
    # Use the real RobotBase._readonly/raise_for_error path, not a stubbed locate.
    robo = RobodojoOfficialColourRobot(backend)
    result = Skills(robo).find("cup")
    assert not result.ok and result.data["needs_observation"]
    assert result.data["object"]["source"] == payload["source"]
    assert result.data["object"]["geometry_quality"]["warnings"] == [reason]
    result.data["object"]["source"]["native_step"] = 99
    assert payload["source"]["native_step"] == 17
