from __future__ import annotations

import base64
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from robodojo.arms import ArmResult
from robodojo.openai_runtime import run_openai_agent


def _tool_reply(round_number, count):
    return {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{round_number}_{index}",
                        "function": {"name": "python", "arguments": "{}"},
                    }
                    for index in range(count)
                ],
            },
        }],
    }


def _result(named_images, cameras):
    return ArmResult(
        {"stdout": "tool result retained", "images": [name for name, _ in named_images]},
        [data for _, data in named_images],
        image_cameras=cameras,
    )


def _request_images(request):
    return [
        base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
        for message in request["messages"]
        for part in (message.get("content") or [])
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]


def _run(tmp_path, initial, rounds, *, failed_attempts=(), **options):
    image_paths = []
    for name, data in initial:
        path = tmp_path / name
        path.write_bytes(data)
        image_paths.append(path)
    replies = [_tool_reply(index, len(results)) for index, results in enumerate(rounds)]
    replies.append({"choices": [{"finish_reason": "stop", "message": {"content": "done"}}]})
    tool_results = iter(result for results in rounds for result in results)
    requests = []

    def transport(_url, body, _timeout):
        requests.append(deepcopy(body))
        if len(requests) in failed_attempts:
            return 500, {"error": "temporary failure"}
        return 200, replies.pop(0)

    toolkit = SimpleNamespace(
        get_tools_spec=lambda: [{"name": "python", "description": "", "input_schema": {}}],
        execute_tool=lambda _name, _arguments: next(tool_results),
        turn_budget_exhausted=False,
        finish=None,
        turns=[],
        robo=SimpleNamespace(_reported_success=lambda: False),
    )
    out_dir = tmp_path / "run"
    outcome = run_openai_agent(
        "scene", image_paths, toolkit,
        model="test", base_url="http://provider.test/v1", api_key=None,
        max_turns=8, budget_s=30, out_dir=out_dir, transport=transport,
        retries=1, nudges=0, sleep=lambda _: None, **options,
    )
    assert outcome["status"] == "completed"
    assert not replies

    manifests = [
        json.loads(line)
        for line in (out_dir / "request_log" / "requests.jsonl").read_text().splitlines()
    ]
    assert len(manifests) == len(requests)
    for request, manifest in zip(requests, manifests, strict=True):
        archived = out_dir / manifest["model_io"] / "request.json"
        # Later pruning must not modify a previous request snapshot.
        assert json.loads(archived.read_text(encoding="utf-8")) == request
        refs = [image["image_ref"] for message in manifest["messages"]
                for image in message["images"]]
        assert [Path(ref).read_bytes() for ref in refs] == _request_images(request)
        assert (archived.parent / "response.json").is_file()
    return requests, manifests, out_dir


def test_latest_tool_batch_keeps_all_views_and_display_then_history_keeps_head(tmp_path):
    initial = [
        ("cam_head.png", b"initial head"),
        ("cam_left_wrist.png", b"initial left"),
        ("cam_right_wrist.png", b"initial right"),
    ]
    first = [
        ("step_0001_sim_002_cam_head", b"first head"),
        ("step_0001_sim_002_cam_left_wrist", b"first left"),
        ("step_0001_sim_002_cam_right_wrist", b"first right"),
    ]
    display = [("display_0", b"first display")]
    second = [
        ("step_0002_sim_002_cam_head", b"second head"),
        ("step_0002_sim_002_cam_left_wrist", b"second left"),
        ("step_0002_sim_002_cam_right_wrist", b"second right"),
    ]
    cameras = ["cam_head", "cam_left_wrist", "cam_right_wrist"]
    requests, _, out_dir = _run(
        tmp_path, initial,
        [[_result(first, cameras), _result(display, [None])], [_result(second, cameras)]],
        history_image_cameras=["cam_head"], initial_image_cameras=cameras,
    )

    assert _request_images(requests[0]) == [data for _, data in initial]
    assert _request_images(requests[1]) == [b"initial head"] + [
        data for _, data in first + display
    ]
    assert _request_images(requests[2]) == [b"initial head", b"first head"] + [
        data for _, data in second
    ]
    tool_messages = [message for message in requests[2]["messages"] if message["role"] == "tool"]
    assert len(tool_messages) == 3
    assert all(json.loads(message["content"])["stdout"] == "tool result retained"
               for message in tool_messages)
    # Context pruning does not delete archived camera frames or displayed images.
    assert {path.read_bytes() for path in (out_dir / "images").iterdir()} == {
        data for _, data in initial + first + display + second
    }


def test_no_image_tool_result_and_transport_retry_preserve_latest_views(tmp_path):
    images = [("cam_head", b"head"), ("cam_left_wrist", b"left"), ("display_0", b"display")]
    requests, manifests, _ = _run(
        tmp_path, [],
        [[_result(images, ["cam_head", "cam_left_wrist", None])], [ArmResult({"stdout": "text"})]],
        failed_attempts={2}, history_image_cameras=["cam_head"],
    )

    assert len(requests) == 4
    assert [(entry["request"], entry["attempt"]) for entry in manifests] == [
        (1, 1), (2, 1), (2, 2), (3, 1),
    ]
    assert requests[1] == requests[2]
    assert manifests[1]["messages"] == manifests[2]["messages"]
    assert [_request_images(request) for request in requests[1:]] == [
        [b"head", b"left", b"display"]
    ] * 3


@pytest.mark.parametrize("options", [{}, {"history_image_cameras": None}])
def test_default_runtime_preserves_all_historical_camera_sources(tmp_path, options):
    initial = [("cam_left_wrist.png", b"initial wrist")]
    first = [("cam_left_wrist", b"first wrist"), ("display_0", b"display")]
    second = [("cam_head", b"head")]
    requests, _, _ = _run(
        tmp_path, initial,
        [[_result(first, ["cam_left_wrist", None])], [_result(second, ["cam_head"])]],
        initial_image_cameras=["cam_left_wrist"], **options,
    )

    assert _request_images(requests[-1]) == [b"initial wrist", b"first wrist", b"display", b"head"]


def test_head_history_still_obeys_forty_image_fifo_limit(tmp_path):
    initial = [("cam_head.png", b"initial head")]
    first = [(f"step_0001_sim_{index:03d}_cam_head", f"head {index}".encode())
             for index in range(39)]
    latest = [("cam_head", b"latest head"), ("cam_left_wrist", b"latest left"),
              ("cam_right_wrist", b"latest right")]
    requests, _, out_dir = _run(
        tmp_path, initial,
        [[_result(first, ["cam_head"] * 39)],
         [_result(latest, ["cam_head", "cam_left_wrist", "cam_right_wrist"])]],
        history_image_cameras=["cam_head"], initial_image_cameras=["cam_head"],
        max_context_images=40,
    )

    assert len(_request_images(requests[1])) == 40
    assert _request_images(requests[1])[0] == b"initial head"
    assert _request_images(requests[2]) == [data for _, data in first[2:] + latest]
    assert len(_request_images(requests[2])) == 40
    assert len(list((out_dir / "images").iterdir())) == 43


def test_history_uses_camera_metadata_instead_of_guessing_image_names(tmp_path):
    initial = [("cam_head.png", b"unknown initial head name"),
               ("opaque.png", b"known initial head")]
    first = [
        ("step_0001_sim_002_cam_head", b"unknown head-like name"),
        ("display_0", b"known head with arbitrary name"),
        ("cam_head", b"known wrist with misleading name"),
    ]
    latest = [("new_image", b"latest unknown")]
    requests, _, out_dir = _run(
        tmp_path, initial,
        [[_result(first, [None, "cam_head", "cam_right_wrist"])], [_result(latest, [None])]],
        history_image_cameras=["cam_head"], initial_image_cameras=[None, "cam_head"],
    )

    assert _request_images(requests[0]) == [data for _, data in initial]
    assert _request_images(requests[1]) == [b"known initial head"] + [data for _, data in first]
    assert _request_images(requests[2]) == [
        b"known initial head", b"known head with arbitrary name", b"latest unknown",
    ]
    assert len(list((out_dir / "images").iterdir())) == 6


def test_missing_camera_metadata_is_unknown_even_for_head_filenames(tmp_path):
    initial = [("cam_head.png", b"unknown initial")]
    unknown = ArmResult({"images": ["step_0001_sim_002_cam_head"]}, [b"unknown tool"])
    latest = _result([("cam_head", b"latest head")], ["cam_head"])
    requests, _, _ = _run(
        tmp_path, initial, [[unknown], [latest]], history_image_cameras=["cam_head"],
    )

    assert _request_images(requests[0]) == [b"unknown initial"]
    assert _request_images(requests[1]) == [b"unknown tool"]
    assert _request_images(requests[2]) == [b"latest head"]
