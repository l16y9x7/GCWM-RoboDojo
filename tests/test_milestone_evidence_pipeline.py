"""Offline integration from sandboxed Plan/Verify through SAM evidence to provider requests."""

from __future__ import annotations

import base64
import importlib
import importlib.util
import io
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from XPolicyLab.policy.SlimRoboHarness import evidence
from XPolicyLab.policy.SlimRoboHarness.runtime.arms import ArmToolkit
from XPolicyLab.policy.SlimRoboHarness.runtime.hosts.perception_evidence import image_fingerprint
from XPolicyLab.policy.SlimRoboHarness.runtime.hosts.robodojo_native import CAMERAS, NativeBackend, NativeToolkit
from XPolicyLab.policy.SlimRoboHarness.runtime.hosts.sam3_local import Segmented
from XPolicyLab.policy.SlimRoboHarness.runtime.openai_runtime import run_openai_agent
from XPolicyLab.policy.SlimRoboHarness.runtime.robodojo_xpl_rgb import RobodojoOfficialColourRobot


POLICY = Path(__file__).resolve().parents[1] / "robodojo_env/XPolicyLab/policy/SlimRoboHarness"


def _load_module(name, path, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


class PixelEnvironment:
    """Replace physical motion with deterministic, distinct camera pixels at each step."""

    def __init__(self):
        self.step_count = 0

    def get_obs(self):
        return {
            "instruction": "verify milestones A and B",
            "state": {
                key: value
                for arm in ("left", "right")
                for key, value in (
                    (f"{arm}_arm_joint_state", [0.0] * 6),
                    (f"{arm}_ee_joint_state", [1.0]),
                    (f"{arm}_ee_pose", [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
                )
            },
            "vision": {
                camera: {"color": np.full((4, 5, 3), self.step_count * 20 + index + 1,
                                          dtype=np.uint8)}
                for index, camera in enumerate(CAMERAS)
            },
        }

    def get_status(self):
        return {"step": self.step_count, "step_limit": 100}

    def home(self, arm="both"):
        self.step_count += 1
        return {"arm": arm, "reached": True, "steps_used": 1, "max_joint_error_rad": 0.0}


class MaskSegmenter:
    """Only SAM model inference is replaced; NativeToolkit and its trace wrapper are real."""

    def __init__(self):
        self.calls = []

    def segment(self, image, **kwargs):
        self.calls.append((np.asarray(image).copy(), kwargs))
        mask = np.zeros((4, 5), dtype=bool)
        mask[1:3, 2:4] = True
        return Segmented(True, 0.9, [2, 1, 4, 3], mask)


def _json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _request_images(body):
    images = []
    for message in body["messages"]:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for index, part in enumerate(content):
            if part.get("type") != "image_url":
                continue
            data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
            context = None
            if index and content[index - 1].get("type") == "text":
                text = content[index - 1]["text"]
                prefix = "Milestone image context: "
                if text.startswith(prefix):
                    context = json.loads(text[len(prefix):])
            images.append((data, context))
    return images


def _pixels(data):
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image).tolist()


def _assert_model_context(actual, checkpoint):
    assert "sam3_detections" not in actual
    assert actual["sam3_count"] == len(checkpoint["sam3_detections"])
    assert set(actual) == (set(checkpoint) - {"sam3_detections"}) | {"sam3_count"}
    for key in set(checkpoint) - {"sam3_detections"}:
        assert actual[key] == checkpoint[key]
    encoded = json.dumps(actual)
    for detection in checkpoint["sam3_detections"]:
        assert detection["id"] not in encoded
        assert detection["input_image_ref"] not in encoded
        assert detection["result"]["mask_ref"] not in encoded


def test_seeded_harness_sam_checkpoint_arm_runtime_evidence_pipeline(tmp_path, monkeypatch):
    harness = _load_module("_evidence_pipeline_harness", POLICY / "harness.py", monkeypatch)
    previous_path = list(sys.path)
    previous_seeded = {
        name: module for name, module in sys.modules.items()
        if name in {"harness", "primitives"} or name.startswith(("harness.", "primitives."))
    }
    workspace, out_dir = tmp_path / "workspace", tmp_path / "run"
    harness.seed_workspace(workspace)
    harness.expose_seeded_packages(workspace)
    monkeypatch.chdir(workspace)
    events = importlib.import_module("harness.events")
    env, sam = PixelEnvironment(), MaskSegmenter()
    native = NativeToolkit(env, sam, out_dir)
    # Physics is outside this test. The real native dispatch still records immutable steps.
    native._tools["home"] = env.home
    backend = NativeBackend(native)
    robo = RobodojoOfficialColourRobot(backend)
    recorder = evidence.MilestoneRecorder(robo, workspace, out_dir)
    native.enable_perception_evidence(context_provider=recorder.context)
    events.bind(recorder)
    arms = ArmToolkit(robo, workspace=workspace, images="on-motion", feedback="rich")
    arms.image_context_provider = recorder.drain

    cells = [
        """
import harness
plan = harness.Plan()
plan.set_goal("verify A and B")
plan.add_milestone("A", target="A reached", evidence="head view")
plan.add_milestone("B", target="B reached", evidence="head and wrist views")
verify = harness.Verify()
robo.home()
robo.segment("A cube")
print(verify.check("A", ok=True, evidence="A visible", observation="at step one"))
print(plan.mark("A", "confirmed", note="A self check retained"))
plan.set_next("B")
robo.segment("B prior")
""",
        """
robo.home()
robo.segment("B head")
robo.segment("B wrist", camera="cam_left_wrist")
print(verify.check("B", ok=False, evidence="B blocked", observation="at step two"))
""",
        """
plan.set_next("A")
robo.home()
robo.segment("A retry")
print(verify.check("A", ok=True, evidence="A reconfirmed", observation="at step three"))
""",
        'robo.home()\nprint("latest observation without a new milestone")',
    ]
    replies = [{"choices": [{"finish_reason": "tool_calls", "message": {
        "content": "",
        "tool_calls": [{"id": f"cell_{index}", "function": {
            "name": "python", "arguments": json.dumps({"code": code}),
        }}],
    }}]} for index, code in enumerate(cells)]
    replies.append({"choices": [{"finish_reason": "stop", "message": {"content": "done"}}]})
    requests = []

    def transport(_url, body, _timeout):
        requests.append(deepcopy(body))
        return 200, replies.pop(0)

    try:
        result = run_openai_agent(
            "offline milestone evidence", [native.state.artifact_path("cam_head.png", 0)], arms,
            model="test", base_url="http://provider.test/v1", api_key=None,
            max_turns=8, budget_s=30, out_dir=out_dir, transport=transport, nudges=0,
            initial_image_cameras=["cam_head"], history_image_cameras=["cam_head"],
            history_milestones_only=True,
        )
    finally:
        events.bind(None)
        native.close()
        harness.release_seeded_packages(workspace)
        sys.modules.update(previous_seeded)
        sys.path[:] = previous_path

    assert result["status"] == "completed"
    assert len(requests) == 5
    tool_outputs = [json.loads(message["content"]) for message in requests[-1]["messages"]
                    if message["role"] == "tool"]
    assert len(tool_outputs) == 4
    assert all("exception" not in output and "error" not in output for output in tool_outputs)
    assert "A visible" in tool_outputs[0]["stdout"]
    assert "latest observation without a new milestone" in tool_outputs[3]["stdout"]
    assert recorder.drain() == []

    checkpoints = _json_lines(out_dir / "milestones/checks.jsonl")
    assert checkpoints == _json_lines(workspace / "harness/checkpoints.jsonl")
    assert [entry["event_kind"] for entry in checkpoints] == [
        "verify.check", "plan.mark", "verify.check", "verify.check",
    ]
    assert [entry["source"]["native_step"] for entry in checkpoints] == [1, 1, 2, 3]
    assert [entry["milestone"]["name"] for entry in checkpoints] == ["A", "A", "B", "A"]
    assert checkpoints[2]["milestone"]["status"] == "failed"
    for entry in checkpoints:
        source = entry["source"]
        assert Path(source["image_ref"]).read_bytes() == native.state.load_bytes(
            "cam_head.png", step=source["native_step"],
        )
        with Image.open(source["image_ref"]) as image:
            assert image_fingerprint(image) == source["image_sha256"]
    assert checkpoints[1]["source"]["image_sha256"] != checkpoints[2]["source"]["image_sha256"]

    traces = backend.perception_records()
    assert traces == _json_lines(out_dir / "perception/records.jsonl")
    assert len(traces) == len(sam.calls) == 5  # Capturing a checkpoint never calls SAM again.
    assert [trace["native_step"] for trace in traces] == [1, 1, 2, 2, 3]
    assert [trace["milestone_hint"] for trace in traces] == ["A", "B", "B", "B", "A"]
    b_relations = {item["prompt"]: item["relation"]
                   for item in checkpoints[2]["sam3_detections"]}
    assert b_relations == {
        "B prior": "earlier_evidence",
        "B head": "same_image",
        "B wrist": "same_native_step_other_camera",
    }
    assert checkpoints[1]["sam3_detections"][0]["id"] == traces[0]["id"]
    trace_ids = {trace["id"] for trace in traces}
    for checkpoint in checkpoints:
        for detection in checkpoint["sam3_detections"]:
            assert detection["id"] in trace_ids
            assert Path(detection["input_image_ref"]).is_file()
            assert Path(detection["result"]["mask_ref"]).is_file()

    # A's post-action views reach a new model request before B's movement.
    after_a = _request_images(requests[1])
    assert [ctx["checkpoint_id"] for _, ctx in after_a if ctx] == [
        checkpoints[1]["checkpoint_id"],
    ]
    assert [_pixels(data) for data, context in after_a if context is None] == [
        _pixels(native.state.load_bytes(f"{camera}.png", step=1)) for camera in CAMERAS
    ]
    first_batch = _request_images(requests[2])
    assert [ctx["checkpoint_id"] for _, ctx in first_batch if ctx] == [
        checkpoints[1]["checkpoint_id"], checkpoints[2]["checkpoint_id"],
    ]
    first_contexts = [context for _, context in first_batch if context]
    assert [context["sam3_count"] for context in first_contexts] == [1, 3]
    assert all(context["sam3_status"] == "recorded" for context in first_contexts)
    for context, checkpoint in zip(first_contexts, checkpoints[1:3], strict=True):
        _assert_model_context(context, checkpoint)
    final_images = _request_images(requests[-1])
    final_contexts = [context for _, context in final_images if context]
    assert len(final_contexts) == 2
    for context, checkpoint in zip(final_contexts, checkpoints[2:4], strict=True):
        _assert_model_context(context, checkpoint)
    assert len(final_images) == 5
    assert [_pixels(data) for data, context in final_images if context is None] == [
        _pixels(native.state.load_bytes(f"{camera}.png", step=4)) for camera in CAMERAS
    ]

    sidecar = _json_lines(out_dir / "image_manifest.jsonl")
    assert len(sidecar) == 17  # Initial head, four sets of three views, four checkpoint images.
    by_ref = {entry["image_ref"]: entry for entry in sidecar}
    assert all(Path(entry["image_ref"]).is_file() for entry in sidecar)
    assert [entry["context"] for entry in sidecar if entry["context"]] == checkpoints
    manifests = _json_lines(out_dir / "request_log/requests.jsonl")
    for body, manifest in zip(requests, manifests, strict=True):
        assert json.loads((out_dir / manifest["model_io"] / "request.json").read_text()) == body
        entries = [entry for message in manifest["messages"] for entry in message["images"]]
        actual_images = _request_images(body)
        assert len(entries) == len(actual_images)
        for entry, (data, context) in zip(entries, actual_images, strict=True):
            assert Path(entry["image_ref"]).read_bytes() == data
            archived_context = by_ref[entry["image_ref"]]["context"]
            assert entry.get("context") == archived_context
            if archived_context is None:
                assert context is None
            else:
                _assert_model_context(context, archived_context)
