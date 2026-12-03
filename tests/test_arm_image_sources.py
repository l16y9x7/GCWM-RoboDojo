from types import SimpleNamespace

import pytest

from robodojo.arms import ArmResult, ArmToolkit


def toolkit_for(robot, policy, *, displayed=(), image_return=None):
    toolkit = object.__new__(ArmToolkit)
    toolkit.robo = robot
    toolkit.images = policy
    toolkit._displayed = list(displayed)
    toolkit._image_return_override = image_return
    return toolkit


class ArtifactRobot:
    # Names deliberately carry no camera hints; only the declared mapping is trusted.
    IMAGE_ARTIFACTS = {
        ("cam_head", "high"): "opaque-a.png",
        ("cam_left_wrist", "high"): "opaque-b.png",
    }
    ON_MOTION_IMAGES = ("opaque-a.png", "opaque-b.png", "cam_right_wrist_unknown.png")

    def _take_show_requests(self):
        return ["cam_head", "cam_left_wrist"]

    def _show_artifacts(self, requested):
        assert requested == ["cam_head", "cam_left_wrist"]
        return self.ON_MOTION_IMAGES

    def artifact(self, name, *, step=-1):
        return f"{step}:{name}".encode()


@pytest.mark.parametrize("policy", ["on-motion", "on-primitive", "on-demand"])
def test_artifact_policies_report_exact_camera_mapping_and_unknowns(policy):
    toolkit = toolkit_for(ArtifactRobot(), policy, displayed=[b"opaque-a.png"])
    records = [
        SimpleNamespace(stateful=True, summary={"step": 2}),
        SimpleNamespace(stateful=False, summary={"step": 3}),
        SimpleNamespace(stateful=True, summary={"step": 5}),
    ]

    result = toolkit._attach_images({}, True, {}, records)

    copies = 2 if policy == "on-primitive" else 1
    assert result.image_cameras == ["cam_head", "cam_left_wrist", None] * copies + [None]
    assert len(result.image_cameras) == len(result.images) == len(result.result["images"])
    assert result.result["images"][-1] == "display_0"


def test_artifact_failures_do_not_shift_camera_metadata():
    class PartialRobot(ArtifactRobot):
        def artifact(self, name, *, step=-1):
            if name == "opaque-a.png":
                raise OSError("artifact not available")
            return super().artifact(name, step=step)

    result = toolkit_for(PartialRobot(), "on-motion")._attach_images({}, True, {}, [])

    assert result.result["images"] == ["opaque-b.png", "cam_right_wrist_unknown.png"]
    assert result.image_cameras == ["cam_left_wrist", None]
    assert len(result.images) == 2


def test_ambiguous_artifact_mapping_does_not_claim_either_camera():
    class AmbiguousRobot(ArtifactRobot):
        IMAGE_ARTIFACTS = {
            ("cam_head", "high"): "shared.png",
            ("cam_left_wrist", "high"): "shared.png",
        }
        ON_MOTION_IMAGES = ("shared.png",)

    result = toolkit_for(AmbiguousRobot(), "on-motion")._attach_images({}, True, {}, [])

    assert result.image_cameras == [None]


def test_final_override_uses_current_artifact_camera_mapping():
    toolkit = toolkit_for(ArtifactRobot(), "on-sim-step", image_return="final")

    result = toolkit._attach_images({}, True, {}, [])

    assert result.image_cameras == ["cam_head", "cam_left_wrist", None]
    assert result.images[0] == b"-1:opaque-a.png"


def test_legacy_robot_without_artifact_mapping_keeps_images_but_has_unknown_sources():
    class LegacyRobot:
        ON_MOTION_IMAGES = ("cam_head.png", "cam_left_wrist.png")

        def _take_show_requests(self):
            return []

        def artifact(self, name):
            return name.encode()

    result = toolkit_for(LegacyRobot(), "on-motion")._attach_images({}, True, {}, [])

    assert result.images == [b"cam_head.png", b"cam_left_wrist.png"]
    assert result.image_cameras == [None, None]


@pytest.mark.parametrize("image_return,frame_count", [(None, 1), ("all", 2)])
def test_sim_step_camera_sources_come_from_each_frames_image_keys(image_return, frame_count):
    class FrameRobot:
        def _take_show_requests(self):
            return []

        def sim_frames(self, *, step):
            return [
                {
                    "step": step,
                    "sim_step": index,
                    "images": {"cam_right_wrist": b"right", "cam_head": b"head"},
                }
                for index in (1, 2)
            ]

    toolkit = toolkit_for(FrameRobot(), "on-sim-step", image_return=image_return)
    result = toolkit._attach_images(
        {}, True, {}, [SimpleNamespace(stateful=True, summary={"step": 4})]
    )

    assert result.image_cameras == ["cam_right_wrist", "cam_head"] * frame_count
    assert result.images == [b"right", b"head"] * frame_count


def test_displayed_images_never_claim_camera_sources_even_with_matching_bytes():
    toolkit = toolkit_for(
        ArtifactRobot(), "on-motion", displayed=[b"-1:opaque-a.png", b"cam_head.png"],
        image_return="none",
    )

    result = toolkit._attach_images({}, True, {}, [])

    assert result.images == [b"-1:opaque-a.png", b"cam_head.png"]
    assert result.image_cameras == [None, None]
    assert result.result["images"] == ["display_0", "display_1"]


def test_arm_result_old_two_argument_construction_remains_compatible():
    result = ArmResult({"ok": True}, [b"image"])

    assert result.image_cameras == []
    assert [block["type"] for block in result.content_blocks] == ["text", "image"]
    result.image_cameras.append("cam_head")
    assert ArmResult({}).image_cameras == []
