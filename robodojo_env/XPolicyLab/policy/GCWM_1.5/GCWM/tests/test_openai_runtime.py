from __future__ import annotations

import json
import io
from PIL import Image
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from GCWM._backend import Ledger
from GCWM.arms import ArmResult, ArmToolkit
from GCWM.openai_runtime import _Transcript, run_openai_agent


def test_transcript_keeps_image_parts_and_records_archive_refs(tmp_path):
    transcript = _Transcript(tmp_path)
    transcript.add(
        {"role": "user", "content": "checkpoint"},
        [("cam_head.png", b"head"), ("cam_right_wrist.png", b"wrist")],
    )

    assert [part["type"] for part in transcript.messages[0]["content"]] == [
        "text", "image_url", "image_url"
    ]
    assert transcript.recorded[0]["content"][-1] == {
        "type": "image_ref",
        "image_ref": str(tmp_path / "images" / "002_cam_right_wrist.png"),
    }


def test_transcript_image_limit_drops_oldest_from_future_requests(tmp_path):
    transcript = _Transcript(tmp_path)
    transcript.add(
        {"role": "user", "content": "scene"},
        [("a.png", b"a"), ("b.png", b"b")],
    )
    transcript.enforce_image_limit(1)

    assert [part["type"] for part in transcript.messages[0]["content"]] == ["text", "image_url"]
    assert transcript.recorded[0]["content"][-1]["image_ref"].endswith("002_b.png")


def test_request_manifest_indexes_context_without_copying_content(tmp_path):
    transcript = _Transcript(tmp_path)
    transcript.add({"role": "user", "content": "scene"}, [("initial.png", b"first")])
    first_request = transcript.request_manifest(1, 1)
    transcript.add(
        {"role": "user", "content": "new observation"}, [("display_0.png", b"second")]
    )
    transcript.enforce_image_limit(1)
    second_request = transcript.request_manifest(2, 1)

    first_images = [
        image["image_ref"]
        for message in first_request["messages"]
        for image in message["images"]
    ]
    second_images = [
        image["image_ref"]
        for message in second_request["messages"]
        for image in message["images"]
    ]
    assert first_images == [str(tmp_path / "images" / "001_initial.png")]
    assert second_images == [str(tmp_path / "images" / "002_display_0.png")]
    assert all("content" not in message for message in first_request["messages"])
    assert all(Path(image).is_file() for image in first_images + second_images)


def test_transcript_keeps_latest_completed_milestone_and_current_batch(tmp_path):
    transcript = _Transcript(
        tmp_path, history_image_cameras=["cam_head"], history_milestones_only=True
    )
    checkpoint = {
        "checkpoint_id": "checkpoint_0001",
        "milestone": {"name": "grasp", "status": "confirmed"},
    }
    transcript.add(
        {"role": "user", "content": "first"},
        [("head.png", b"head"), ("wrist.png", b"wrist")],
        image_cameras=["cam_head", "cam_right_wrist"],
        image_contexts=[checkpoint, None],
    )
    transcript.add(
        {"role": "user", "content": "second"},
        [("new_head.png", b"new-head"), ("new_wrist.png", b"new-wrist")],
        image_cameras=["cam_head", "cam_right_wrist"],
        image_contexts=[{
            "checkpoint_id": "checkpoint_0002",
            "milestone": {"name": "grasp", "status": "confirmed"},
        }, None],
    )
    assert len(transcript._image_parts) == 2
    assert transcript._image_parts[0].context["checkpoint_id"] == "checkpoint_0002"
    assert transcript._image_parts[1].camera == "cam_right_wrist"


def test_same_cell_milestone_keeps_verified_evidence_next_to_one_image(tmp_path):
    transcript = _Transcript(tmp_path, history_milestones_only=True)
    verified = {
        "checkpoint_id": "checkpoint_0001", "recorded_at": 123,
        "source": {"native_step": 0, "image_ref": "/private/archive", "image_sha256": "hash"},
        "milestone": {
            "id": 1, "name": "survey", "status": "confirmed", "target": "Inspect workspace",
            "evidence": "Clear view",
            "verification": {"evidence": "Clear view", "observation": "old label"},
        },
    }
    marked = deepcopy(verified)
    marked["checkpoint_id"] = "checkpoint_0002"
    marked["milestone"].update(verification=None, evidence="Plan criterion", note="Ready")
    delivered = []
    transcript.add(
        {"role": "user"},
        [("step_0001_sim_016_overview.jpg", b"overview"), ("a", b"head"), ("b", b"head")],
        image_cameras=[None, "cam_head", "cam_head"], image_contexts=[None, verified, marked],
        caption_views=True,
        on_sent={"a": lambda: delivered.append("a"), "b": lambda: delivered.append("b")},
    )
    transcript.publish()
    assert delivered == ["b"]
    parts = transcript.messages[0]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url", "text", "image_url"]
    caption = parts[0]["text"]
    assert caption.startswith("Milestone 1 | survey | completed\nstep 0\n") and "Ready" in caption
    assert caption.count("Clear view") == 1
    assert "old label" not in caption
    assert parts[2]["text"] == "step 1 | sim frame 16"
    assert all(s not in caption for s in ("checkpoint_", "hash", "/private", "recorded_at"))
    assert transcript.recorded[0]["content"][1]["context"] == marked
    assert len(transcript.request_manifest(1, 1)["messages"][0]["images"]) == 2

    # A later, different frame replaces both the old image and its caption.
    marked["source"]["native_step"] = 2
    transcript.add({"role": "user"}, [("new", b"changed")], image_cameras=["cam_head"],
                   image_contexts=[marked], caption_views=True)
    assert len(transcript.messages) == len(transcript.recorded) == 1
    parts = transcript.messages[0]["content"]
    assert len(parts) == 2 and "step 2" in parts[0]["text"]
    assert "Clear view" not in parts[0]["text"]
    transcript.enforce_image_limit(0)
    assert transcript.messages == transcript.recorded == []


def test_distinct_milestone_states_survive_this_batch_then_only_latest_remains(tmp_path):
    transcript = _Transcript(tmp_path, history_milestones_only=True)
    contexts = [
        {"checkpoint_id": status, "source": {"native_step": step},
         "milestone": {"name": "grasp", "status": status}}
        for step, status in [(2, "failed"), (3, "confirmed")]
    ]
    transcript.add(
        {"role": "user"}, [("before", b"a"), ("after", b"b")],
        image_cameras=["cam_head", "cam_head"], image_contexts=contexts,
    )
    assert len(transcript.messages[0]["content"]) == 4
    assert "grasp | active" in transcript.messages[0]["content"][0]["text"]
    assert "Check — failed" in transcript.messages[0]["content"][0]["text"]
    transcript.add({"role": "user"}, [("display_0.png", b"new")], caption_views=True)
    history = transcript.messages[0]["content"]
    assert len(history) == 2 and "completed" in history[0]["text"]


def test_transcript_drops_non_milestone_history_on_new_batch(tmp_path):
    transcript = _Transcript(
        tmp_path, history_image_cameras=["cam_head"], history_milestones_only=True
    )
    transcript.add(
        {"role": "user", "content": "scene"},
        [("head.png", b"head")],
        image_cameras=["cam_head"],
    )
    transcript.add(
        {"role": "user", "content": "motion"},
        [("next.png", b"next")],
        image_cameras=["cam_head"],
    )
    assert len(transcript._image_parts) == 1
    assert transcript._image_parts[0].recorded["image_ref"].endswith("002_next.png")


def test_on_primitive_attaches_each_stateful_record_frame():
    class Robot:
        def _take_show_requests(self):
            return []

        def artifact(self, name, *, step=-1):
            return Image.new("RGB", (640, 480), "red" if step == 2 else "blue")

    toolkit = object.__new__(ArmToolkit)
    toolkit.images = "on-primitive"
    toolkit.robo = Robot()
    toolkit._displayed = []
    records = [
        SimpleNamespace(stateful=True, summary={"step": 2}),
        SimpleNamespace(stateful=False, summary={"step": 3}),
        SimpleNamespace(stateful=True, summary={"step": 5}),
    ]

    result = toolkit._attach_images({}, True, {}, records)

    assert result.result["images"] == [
        "step_0002_final_overview.jpg", "step_0005_final_overview.jpg"
    ]
    assert Image.open(io.BytesIO(result.images[0])).getpixel((50, 100))[0] > 250
    assert Image.open(io.BytesIO(result.images[1])).getpixel((50, 100))[2] > 250


def test_code_tools_expose_per_call_image_return_modes():
    toolkit = object.__new__(ArmToolkit)

    spec = toolkit.get_tools_spec()[0]

    assert spec["input_schema"]["properties"]["image_return"]["enum"] == [
        "all",
        "final",
        "none",
    ]


def test_on_sim_step_attaches_only_last_bridge_frame_and_keeps_archive_access():
    class Robot:
        def _take_show_requests(self):
            return []

        def sim_frames(self, *, step):
            assert step == 4
            return [
                {
                    "step": step,
                    "sim_step": sim_step,
                    "images": {"cam_head": Image.new("RGB", (640, 480), "red")},
                }
                for sim_step in (1, 2)
            ]

    toolkit = object.__new__(ArmToolkit)
    toolkit.images = "on-sim-step"
    toolkit._image_return_override = None
    toolkit.robo = Robot()
    toolkit._displayed = []
    records = [SimpleNamespace(stateful=True, summary={"step": 4})]

    result = toolkit._attach_images({}, True, {}, records)

    assert len(result.images) == 1
    assert Image.open(io.BytesIO(result.images[0])).size == (960, 528)
    assert result.result["images"] == ["step_0004_sim_002_overview.jpg"]


def test_image_return_all_attaches_every_archived_bridge_frame():
    class Robot:
        def _take_show_requests(self):
            return []

        def sim_frames(self, *, step):
            assert step == 4
            return [
                {"step": step, "sim_step": index, "images": {"cam_head": Image.new("RGB", (640, 480))}}
                for index in (1, 2)
            ]

    toolkit = object.__new__(ArmToolkit)
    toolkit.images = "on-sim-step"
    toolkit._image_return_override = "all"
    toolkit.robo = Robot()
    toolkit._displayed = []

    result = toolkit._attach_images(
        {}, True, {}, [SimpleNamespace(stateful=True, summary={"step": 4})]
    )

    assert len(result.images) == 2
    assert result.result["images"] == [
        "step_0004_sim_001_overview.jpg", "step_0004_sim_002_overview.jpg"
    ]


def test_image_return_none_suppresses_automatic_frames_but_keeps_display():
    class Robot:
        ON_MOTION_IMAGES = ("cam_head.png",)

        def _take_show_requests(self):
            return []

        def sim_frames(self, *, step):
            raise AssertionError("automatic frame lookup should be suppressed")

    toolkit = object.__new__(ArmToolkit)
    toolkit.images = "on-sim-step"
    toolkit._image_return_override = "none"
    toolkit.robo = Robot()
    toolkit._displayed = [b"processed.png"]

    records = [SimpleNamespace(stateful=True, summary={"step": 4})]
    result = toolkit._attach_images({}, True, {}, records)

    assert result.images == [b"processed.png"]
    assert result.result["images"] == ["display_0"]


def test_python_exception_is_logged_and_next_call_can_recover(tmp_path):
    robot = SimpleNamespace(
        _backend=SimpleNamespace(env_steps=lambda: 0),
        _ledger=Ledger(),
        _take_show_requests=lambda: [],
        _reported_success=lambda: False,
    )
    toolkit = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    codes = iter(["1 / 0", "import inspect\ninspect.signature(lambda x: x)"])

    def transport(_url, body, _timeout):
        code = next(codes, None)
        if code is None:
            return 200, {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}
        call = {
            "id": f"call_{len(toolkit.turns)}",
            "function": {"name": "python", "arguments": json.dumps({"code": code})},
        }
        message = {"content": "", "tool_calls": [call]}
        return 200, {"choices": [{"message": message, "finish_reason": "tool_calls"}]}

    run_openai_agent(
        "scene", [], toolkit, model="test", base_url="http://localhost/v1", api_key=None,
        max_turns=4, budget_s=10, out_dir=tmp_path, transport=transport, nudges=0,
    )
    assert [turn["ok"] for turn in toolkit.turns] == [False, True]
    lines = (tmp_path / "openai_events.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    for kind in ("tool", "tool_result"):
        assert [e["ok"] for e in events if e["type"] == kind] == [False, True]
    assert ArmResult({"reached": False}).ok
    assert not ArmResult({"error": "unknown tool"}).ok


def test_initial_images_remain_in_later_provider_requests(tmp_path):
    image = tmp_path / "initial.png"
    image.write_bytes(b"image-bytes")
    requests = []
    replies = [
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_tool",
                                "function": {
                                    "name": "show_image",
                                    "arguments": "{}",
                                },
                            }
                        ],
                    },
                }
            ]
        },
        {"choices": [{"finish_reason": "stop", "message": {"content": "done"}}]},
    ]

    def transport(_url, body, _timeout):
        requests.append(deepcopy(body))
        if len(requests) == 1:
            return 500, {"error": "temporary failure"}
        return 200, replies.pop(0)

    toolkit = SimpleNamespace(
        get_tools_spec=lambda: [{"name": "show_image", "description": "", "input_schema": {}}],
        execute_tool=lambda _name, _arguments: ArmResult({"ok": True}),
        turn_budget_exhausted=False,
        finish=None,
        turns=[],
        robo=SimpleNamespace(_reported_success=lambda: False),
    )
    run_openai_agent(
        "scene",
        [image],
        toolkit,
        model="test",
        base_url="http://localhost/v1",
        api_key=None,
        max_turns=4,
        budget_s=10,
        out_dir=tmp_path / "run",
        transport=transport,
        retries=1,
        nudges=0,
        sleep=lambda _seconds: None,
    )

    assert len(requests) == 3
    assert any(
        part.get("type") == "image_url"
        for message in requests[0]["messages"]
        for part in (message.get("content") or [])
        if isinstance(part, dict)
    )
    assert any(
        part.get("type") == "image_url"
        for message in requests[1]["messages"]
        for part in (message.get("content") or [])
        if isinstance(part, dict)
    )
    assert all(tool["function"]["name"] != "manage_images" for tool in requests[0]["tools"])
    manifests = [
        json.loads(line)
        for line in (tmp_path / "run" / "request_log" / "requests.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [(entry["request"], entry["attempt"]) for entry in manifests] == [
        (1, 1), (1, 2), (2, 1)
    ]
    assert manifests[0]["messages"][0]["images"][0]["image_ref"].endswith("001_initial.png")
    assert manifests[1]["messages"] == manifests[0]["messages"]
    assert manifests[2]["messages"][0]["images"][0]["image_ref"].endswith("001_initial.png")
