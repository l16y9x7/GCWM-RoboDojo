from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from robodojo.arms import ArmResult, ArmToolkit
from robodojo.openai_runtime import _Transcript, httpx_transport, run_openai_agent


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


def test_on_primitive_attaches_each_stateful_record_frame():
    class Robot:
        ON_MOTION_IMAGES = ("head.png", "wrist.png")

        def _take_show_requests(self):
            return []

        def artifact(self, name, *, step=-1):
            return f"{step}:{name}".encode()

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

    assert result.images == [
        b"2:head.png",
        b"2:wrist.png",
        b"5:head.png",
        b"5:wrist.png",
    ]
    assert result.result["images"] == ["head.png", "wrist.png", "head.png", "wrist.png"]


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
                    "images": {"cam_head": bytes([sim_step])},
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

    assert result.images == [bytes([2])]
    assert result.result["images"] == ["step_0004_sim_002_cam_head"]


def test_image_return_all_attaches_every_archived_bridge_frame():
    class Robot:
        def _take_show_requests(self):
            return []

        def sim_frames(self, *, step):
            assert step == 4
            return [
                {"step": step, "sim_step": index, "images": {"cam_head": bytes([index])}}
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

    assert result.images == [bytes([1]), bytes([2])]
    assert result.result["images"] == [
        "step_0004_sim_001_cam_head", "step_0004_sim_002_cam_head"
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
    for entry, sent in zip(manifests, requests, strict=True):
        directory = tmp_path / "run" / entry["model_io"]
        assert json.loads((directory / "request.json").read_text(encoding="utf-8")) == sent
        assert (directory / "response.json").is_file()
        # Injected transports return parsed payloads only, not raw HTTP bytes.
        assert not (directory / "response.raw.txt").exists()


def _archive_toolkit(execute_tool=None):
    return SimpleNamespace(
        get_tools_spec=lambda: [{"name": "python", "description": "执行代码", "input_schema": {}}],
        execute_tool=execute_tool,
        turn_budget_exhausted=False,
        finish=None,
        turns=[],
        robo=SimpleNamespace(_reported_success=lambda: False),
    )


def _mock_http_transport(monkeypatch, handler):
    import httpx

    client_type = httpx.Client
    monkeypatch.setattr(
        httpx, "Client",
        lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs),
    )
    return httpx_transport("test-secret-header")


def test_model_io_preserves_context_and_response_before_tool_execution(tmp_path, monkeypatch):
    import httpx

    initial_image = tmp_path / "initial.png"
    initial_image.write_bytes(b"initial image")
    out_dir = tmp_path / "run"
    first_dir = out_dir / "model_io/request_0001/attempt_01"
    original = {
        "id": "provider-original-id",
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "content": None,
                "reasoning_content": "检查场景\n再执行",
                # The runtime supplies a missing call ID. The archive must not gain it.
                "tool_calls": [{"function": {"name": "python", "arguments": '{"code":"1+1"}'}}],
            },
        }],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        "provider_extension": {"debug": "keep this too"},
    }
    raw_responses = [
        ("  " + json.dumps(original, ensure_ascii=False) + "\n\n").encode("utf-8"),
        b'{"choices":[{"message":{"content":"done"},"finish_reason":"stop"}]}',
    ]
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        directory = out_dir / "model_io" / f"request_{len(sent):04d}" / "attempt_01"
        # The full, overridden body is already readable while the request is in flight.
        assert json.loads((directory / "request.json").read_text(encoding="utf-8")) == sent[-1]
        assert json.loads((directory / "metadata.json").read_text())["state"] == "pending"
        return httpx.Response(200, content=raw_responses[len(sent) - 1])

    def execute_tool(name, arguments):
        assert (name, arguments) == ("python", {"code": "1+1"})
        # Responses are flushed before any execution or final messages.json write.
        assert not (out_dir / "messages.json").exists()
        assert json.loads((first_dir / "response.json").read_text(encoding="utf-8")) == original
        assert (first_dir / "response.raw.txt").read_bytes() == raw_responses[0]
        return ArmResult({"cell": 1, "stdout": "结果\n第二行"}, [b"new image"])

    post = _mock_http_transport(monkeypatch, handler)
    try:
        result = run_openai_agent(
            "初始提示词\n第二行", [initial_image], _archive_toolkit(execute_tool),
            model="test", base_url="http://provider.test/v1", api_key=None,
            max_turns=4, budget_s=30, out_dir=out_dir, transport=post, nudges=0,
            max_context_images=1,
            extra_body={"model": "override-model", "reasoning_effort": "high", "temperature": 0.2},
        )
    finally:
        post.client.close()

    assert result["status"] == "completed"
    assert len(sent) == 2
    assert sent[0]["model"] == "override-model"
    assert sent[0]["reasoning_effort"] == "high"
    assert sent[0]["messages"][0]["content"][1]["type"] == "image_url"
    assert sent[1]["messages"][0]["content"] == [{"type": "text", "text": "初始提示词\n第二行"}]
    tool_output = next(message for message in sent[1]["messages"] if message["role"] == "tool")
    assert json.loads(tool_output["content"])["stdout"] == "结果\n第二行"
    assert sent[1]["messages"][-1]["content"][-1]["type"] == "image_url"
    for index, request in enumerate(sent, start=1):
        directory = out_dir / "model_io" / f"request_{index:04d}" / "attempt_01"
        assert json.loads((directory / "request.json").read_text(encoding="utf-8")) == request
        assert (directory / "response.raw.txt").read_bytes() == raw_responses[index - 1]
        metadata = json.loads((directory / "metadata.json").read_text())
        assert metadata["state"] == "received"
        assert metadata["status_code"] == 200
        assert metadata["raw_response_available"] is True
        assert metadata["completed_at"] >= metadata["started_at"]
    assert json.loads((first_dir / "response.json").read_text(encoding="utf-8")) == original
    assert all(b"test-secret-header" not in path.read_bytes()
               for path in (out_dir / "model_io").rglob("*") if path.is_file())


def test_model_io_records_each_retry_and_untruncated_provider_errors(tmp_path, monkeypatch):
    import httpx

    raw_responses = {
        1: b'{"error":{"message":"rate limited"}}',
        3: ("<html>gateway error " + "x" * 5000 + "</html>").encode(),
        4: b'{"choices":[{"message":{"content":"done"},"finish_reason":"stop"}]}',
    }
    statuses = [429, 0, 500, 200]
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        attempt = len(sent)
        if attempt == 2:
            raise httpx.ConnectTimeout("connection timed out")
        return httpx.Response(statuses[attempt - 1], content=raw_responses[attempt])

    post = _mock_http_transport(monkeypatch, handler)
    try:
        result = run_openai_agent(
            "scene", [], _archive_toolkit(), model="test",
            base_url="http://provider.test/v1", api_key=None,
            max_turns=4, budget_s=30, out_dir=tmp_path, transport=post,
            nudges=0, retries=3, sleep=lambda _: None,
        )
    finally:
        post.client.close()

    assert result["status"] == "completed"
    assert len(sent) == 4
    assert len(list((tmp_path / "model_io").iterdir())) == 1
    for attempt, request in enumerate(sent, start=1):
        directory = tmp_path / "model_io/request_0001" / f"attempt_{attempt:02d}"
        metadata = json.loads((directory / "metadata.json").read_text())
        assert (metadata["request"], metadata["attempt"]) == (1, attempt)
        assert metadata["status_code"] == statuses[attempt - 1]
        archived_request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
        assert archived_request == request == sent[0]
        if attempt == 2:
            assert metadata["state"] == "transport_error"
            assert not (directory / "response.json").exists()
            # A timeout must not reuse the previous attempt's HTTP response bytes.
            assert not (directory / "response.raw.txt").exists()
            assert json.loads((directory / "error.json").read_text()) == {
                "type": "ConnectTimeout", "message": "connection timed out",
            }
        else:
            assert (directory / "response.raw.txt").read_bytes() == raw_responses[attempt]
    error_dir = tmp_path / "model_io/request_0001/attempt_03"
    assert json.loads((error_dir / "response.json").read_text()) == raw_responses[3].decode()
