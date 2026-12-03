from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from robodojo.hosts import robodojo_native as native
from robodojo.hosts.perception_evidence import PerceptionEvidence, image_fingerprint
from robodojo.hosts.sam3_local import Segmented


class StaticEnv:
    def __init__(self):
        self.step_count = 0
        self.obs = {
            "state": {f"{arm}_arm_joint_state": [0.0] * 6 for arm in ("left", "right")},
            "vision": {
                "cam_head": {"color": np.full((4, 5, 3), 20, dtype=np.uint8)},
                "cam_left_wrist": {"color": np.full((4, 5, 3), 40, dtype=np.uint8)},
            },
        }

    def get_obs(self):
        return self.obs

    def get_status(self):
        return {"step": self.step_count}


class Segmenter:
    def __init__(self, result=None, error=None):
        mask = np.zeros((4, 5), dtype=bool)
        mask[1:3, 2:4] = True
        self.result = result if result is not None else Segmented(True, 0.9, [2, 1, 4, 3], mask)
        self.error = error
        self.calls = []

    def segment(self, image, **kwargs):
        self.calls.append((image, kwargs))
        if self.error is not None:
            raise self.error
        return self.result


def test_evidence_is_opt_in_and_wrapping_never_changes_the_shared_client(tmp_path):
    client = Segmenter()
    first = native.NativeToolkit(StaticEnv(), client, tmp_path / "first")
    second = native.NativeToolkit(StaticEnv(), client, tmp_path / "second")
    first.execute_tool("segment", {"text_prompt": "cube"})
    assert native.NativeBackend(first).perception_records() == []
    assert not (tmp_path / "first" / "perception").exists()

    first.enable_perception_evidence()
    wrapped = first._primitives.sam3_client
    first.enable_perception_evidence()

    assert first._primitives.sam3_client is wrapped
    assert second._primitives.sam3_client is client
    assert first._primitives.sam3_client.segment(
        first._primitives._last_obs["vision"]["cam_head"]["color"], text_prompt="cube",
    ) is client.result
    assert len(client.calls) == 2
    assert len(native.NativeBackend(first).perception_records()) == 1
    assert native.NativeBackend(second).perception_records() == []


def test_segment_archives_actual_pixels_mask_result_and_context_without_changing_output(tmp_path):
    env = StaticEnv()
    client = Segmenter()
    toolkit = native.NativeToolkit(env, client, tmp_path)
    context = {"milestone_hint": "approach", "goal": "pick cube"}
    toolkit.enable_perception_evidence(context_provider=lambda: context)

    output = toolkit.execute_tool("segment", {"text_prompt": "cube", "min_score": 0.3})
    record = native.NativeBackend(toolkit).perception_records()[0]

    assert output["found"] is True
    assert record["tool"] == "segment"
    assert record["arguments"] == {"text_prompt": "cube", "min_score": 0.3}
    assert record["camera"] == "cam_head"
    assert record["native_step"] == record["observation_step"] == 0
    assert record["milestone_hint"] == "approach"
    assert record["context"]["goal"] == "pick cube"
    assert record["prompt"] == "cube" and record["point"] is None
    assert record["min_score"] == 0.3
    assert record["result"]["score"] == 0.9
    assert record["result"]["box"] == [2, 1, 4, 3]
    assert record["result"]["area_px"] == 4
    assert record["result"]["centroid_rc"] == [1, 2]
    with Image.open(record["input_image_ref"]) as image:
        assert image_fingerprint(image) == record["image_sha256"]
    with Image.open(record["result"]["mask_ref"]) as image:
        assert np.asarray(image).astype(bool).tolist() == client.result.mask.tolist()
    persisted = json.loads((tmp_path / "perception" / "records.jsonl").read_text())
    assert persisted == record
    context["milestone_hint"] = "changed"
    record["result"]["box"][0] = -1
    fresh = native.NativeBackend(toolkit).perception_records()[0]
    assert fresh["milestone_hint"] == "approach"
    assert fresh["result"]["box"][0] == 2


def test_same_pixels_after_a_motion_still_have_different_native_steps(tmp_path):
    env = StaticEnv()
    toolkit = native.NativeToolkit(env, Segmenter(), tmp_path)
    toolkit.enable_perception_evidence()

    def motion(**_kwargs):
        env.step_count += 5
        return {"reached": True}

    toolkit._tools["home"] = motion
    toolkit.execute_tool("segment", {"text_prompt": "before"})
    toolkit.execute_tool("home", {})
    toolkit.execute_tool("segment", {"text_prompt": "after"})
    before, after = native.NativeBackend(toolkit).perception_records()

    assert before["image_sha256"] == after["image_sha256"]
    assert [before["native_step"], after["native_step"]] == [0, 1]
    assert [before["observation_step"], after["observation_step"]] == [0, 5]


def test_ambiguous_or_unmatched_pixels_do_not_claim_a_camera(tmp_path):
    env = StaticEnv()
    env.obs["vision"]["cam_left_wrist"]["color"] = env.obs["vision"]["cam_head"]["color"].copy()
    client = Segmenter()
    evidence = PerceptionEvidence(client, tmp_path, env.get_obs)

    evidence.segment(env.obs["vision"]["cam_head"]["color"], text_prompt="cube")
    evidence.segment(np.full((4, 5, 3), 99, dtype=np.uint8), point=[1, 2])
    ambiguous, unknown = evidence.records()

    assert ambiguous["camera"] is None
    assert ambiguous["camera_matches"] == ["cam_head", "cam_left_wrist"]
    assert unknown["camera"] is None and unknown["camera_matches"] == []
    assert unknown["point"] == [1, 2] and unknown["prompt"] is None


def test_misses_and_exceptions_are_recorded_without_rewriting_sam_behaviour(tmp_path):
    env = StaticEnv()
    miss = Segmented(False, score=0.1, box=[1, 2, 3, 4], reason="below threshold")
    client = Segmenter(result=miss)
    toolkit = native.NativeToolkit(env, client, tmp_path)
    toolkit.enable_perception_evidence()
    assert toolkit.execute_tool("segment", {"text_prompt": "absent"})["found"] is False
    failure = RuntimeError("SAM unavailable")
    client.error = failure
    with pytest.raises(RuntimeError) as caught:
        toolkit.execute_tool("segment", {"text_prompt": "cube"})
    assert caught.value is failure
    missed, failed = native.NativeBackend(toolkit).perception_records()
    assert missed["result"]["found"] is False
    assert missed["result"]["reason"] == "below threshold"
    assert missed["result"]["score"] == 0.1
    assert failed["error"] == "RuntimeError: SAM unavailable"
    assert Path(failed["input_image_ref"]).is_file()
    assert failed["result"] is None
    assert len(client.calls) == 2


def test_missing_sam_client_keeps_existing_not_configured_response(tmp_path):
    toolkit = native.NativeToolkit(StaticEnv(), None, tmp_path)
    toolkit.enable_perception_evidence()
    assert toolkit._primitives.sam3_client is None
    assert toolkit.execute_tool("segment", {"text_prompt": "cube"}) == {
        "error": "sam3_client not configured",
    }
    assert native.NativeBackend(toolkit).perception_records() == []


def test_nonfinite_trace_values_are_json_safe_without_rewriting_original_sam_result(tmp_path):
    result = Segmented(
        True, score=float("nan"), box=np.array([float("inf"), float("-inf"), float("nan"), 3.0]),
        mask=np.ones((4, 5), dtype=bool),
    )
    client = Segmenter(result=result)
    env = StaticEnv()
    evidence = PerceptionEvidence(client, tmp_path, env.get_obs)
    with evidence.scope(native_step=0, context={"nested": [np.float32("inf")]}):
        returned = evidence.segment(
            env.obs["vision"]["cam_head"]["color"], text_prompt="cube", min_score=float("nan"),
        )

    assert returned is result
    assert np.isnan(returned.score)
    assert np.isposinf(returned.box[0]) and np.isneginf(returned.box[1])
    assert np.isnan(client.calls[0][1]["min_score"])
    record = evidence.records()[0]
    assert record["result"]["score"] is None
    assert record["result"]["box"] == [None, None, None, 3.0]
    assert record["min_score"] is None
    assert record["context"] == {"nested": [None]}
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    assert json.loads((tmp_path / "records.jsonl").read_text()) == record


def test_recording_failures_do_not_change_sam_result(tmp_path):
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("occupied")
    env = StaticEnv()
    client = Segmenter()
    evidence = PerceptionEvidence(client, blocked, env.get_obs)

    assert evidence.segment(env.obs["vision"]["cam_head"]["color"]) is client.result
    record = evidence.records()[0]
    assert record["recording_errors"]
    assert record["result"]["found"] is True


def test_real_locate_records_nested_wrist_and_point_calls_but_cached_probe_adds_none(tmp_path):
    # Reuse the repository's ray-cast scene so the actual locate multi-view
    # implementation, rather than a mock of its call graph, drives SAM.
    path = Path(__file__).with_name("test_robodojo_colour.py")
    spec = importlib.util.spec_from_file_location("perception_colour_scene", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.Scene([module.CUBE, module.BOWL])
    client = module.Segmenter(env)
    toolkit = native.NativeToolkit(env, client, tmp_path)
    toolkit.enable_perception_evidence(lambda: {"milestone_hint": "locate cube"})

    found = toolkit.execute_tool("locate", {"text_prompt": "the cube"})
    records = native.NativeBackend(toolkit).perception_records()

    assert found["found"] and found["views"] == 2
    assert len(records) == len(client.calls)
    assert {record["camera"] for record in records} == set(module.CAMERAS)
    assert any(record["point"] is not None for record in records)
    assert all(record["tool"] == "locate" and record["native_step"] == 0 for record in records)
    assert all("center_xyz" not in record["result"] for record in records)
    region = toolkit._primitives._scene["regions"][0]
    toolkit.execute_tool("back_project", {
        "camera": region["camera"], "row": int(region["rows"][0]), "col": int(region["cols"][0]),
    })
    assert len(native.NativeBackend(toolkit).perception_records()) == len(records)
