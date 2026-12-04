from __future__ import annotations

import base64
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from robodojo.arms import ArmResult
from robodojo.openai_runtime import run_openai_agent


def _context(checkpoint, milestone, data, *, camera="cam_head", status="confirmed", step=1):
    return {
        "checkpoint_id": checkpoint,
        "milestone": {
            "name": milestone, "status": status, "evidence": f"evidence for {checkpoint}",
        },
        "source": {
            "camera": camera, "native_step": step,
            "image_sha256": hashlib.sha256(data).hexdigest(),
        },
        "sam3_detections": [],
        "sam3_status": "not_run",
    }


def _result(images):
    """Each entry contains image bytes, camera metadata and optional checkpoint context."""
    return ArmResult(
        {"stdout": "original stdout must remain",
         "images": [f"image_{i}" for i in range(len(images))]},
        [data for data, _, _ in images],
        image_cameras=[camera for _, camera, _ in images],
        image_contexts=[context for _, _, context in images],
    )


def _images(request):
    images = []
    for message in request["messages"]:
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
                start = text.find("{")
                if start >= 0:
                    try:
                        context, _ = json.JSONDecoder().raw_decode(text[start:])
                    except ValueError:
                        pass
            images.append((data, context))
    return images


def _image_bytes(request):
    return [data for data, _ in _images(request)]


def _assert_model_context(actual, archived):
    if archived is None:
        assert actual is None
        return
    assert "sam3_detections" not in actual
    expected_keys = set(archived) - {"sam3_detections"}
    if isinstance(archived.get("sam3_detections"), list):
        expected_keys.add("sam3_count")
        assert actual["sam3_count"] == len(archived["sam3_detections"])
    assert set(actual) == expected_keys
    for key in set(archived) - {"sam3_detections", "sam3_count"}:
        assert actual[key] == archived[key]


def _assert_images(request, expected):
    actual = _images(request)
    assert len(actual) == len(expected)
    for (data, context), (expected_data, archived_context) in zip(actual, expected, strict=True):
        assert data == expected_data
        _assert_model_context(context, archived_context)


def _run(tmp_path, rounds, *, initial=True, before_tool=None, **options):
    paths = []
    if initial:
        image = tmp_path / "cam_head.png"
        image.write_bytes(b"initial head without milestone")
        paths.append(image)
    replies = [
        {"choices": [{"finish_reason": "tool_calls", "message": {
            "content": "",
            "tool_calls": [
                {"id": f"call_{round_index}_{index}",
                 "function": {"name": "python", "arguments": "{}"}}
                for index in range(len(batch))
            ],
        }}]}
        for round_index, batch in enumerate(rounds)
    ]
    replies.append({"choices": [{"finish_reason": "stop", "message": {"content": "done"}}]})
    results = iter(result for batch in rounds for result in batch)
    requests = []
    tool_index = 0

    def execute_tool(_name, _arguments):
        nonlocal tool_index
        if before_tool is not None:
            before_tool(tool_index)
        tool_index += 1
        return next(results)

    def transport(_url, body, _timeout):
        requests.append(deepcopy(body))
        return 200, replies.pop(0)

    toolkit = SimpleNamespace(
        get_tools_spec=lambda: [{"name": "python", "description": "", "input_schema": {}}],
        execute_tool=execute_tool,
        turn_budget_exhausted=False, finish=None, turns=[],
        robo=SimpleNamespace(_reported_success=lambda: False),
    )
    out_dir = tmp_path / "run"
    options = {"history_image_cameras": ["cam_head"], "history_milestones_only": True, **options}
    result = run_openai_agent(
        "scene", paths, toolkit, model="test", base_url="http://provider.test/v1", api_key=None,
        max_turns=10, budget_s=30, out_dir=out_dir, transport=transport, nudges=0,
        initial_image_cameras=["cam_head"] if initial else [], **options,
    )
    assert result["status"] == "completed"
    assert not replies
    archive = [json.loads(line) for line in
               (out_dir / "image_manifest.jsonl").read_text().splitlines()]
    archived_by_ref = {entry["image_ref"]: entry for entry in archive}
    manifests = [json.loads(line) for line in
                 (out_dir / "request_log" / "requests.jsonl").read_text().splitlines()]
    assert len(manifests) == len(requests)
    for request, manifest in zip(requests, manifests, strict=True):
        request_path = out_dir / manifest["model_io"] / "request.json"
        assert json.loads(request_path.read_text(encoding="utf-8")) == request
        refs = [entry for message in manifest["messages"] for entry in message["images"]]
        sent = _images(request)
        archived_bytes = [Path(entry["image_ref"]).read_bytes() for entry in refs]
        assert archived_bytes == [data for data, _ in sent]
        for entry, (_, context) in zip(refs, sent, strict=True):
            assert entry.get("context") == archived_by_ref[entry["image_ref"]]["context"]
            _assert_model_context(context, entry.get("context"))
    for entry in archive:
        assert Path(entry["image_ref"]).is_file()
        context = entry["context"]
        if context is not None and context.get("source", {}).get("image_sha256"):
            assert context["source"]["image_sha256"] == hashlib.sha256(
                Path(entry["image_ref"]).read_bytes()
            ).hexdigest()
    return requests, archive, out_dir


def test_only_milestone_heads_age_into_history_and_blocked_evidence_is_retained(tmp_path):
    a = _context("cp-a", "A", b"A head")
    b = _context("cp-b", "B", b"B blocked", status="blocked", step=2)
    c = _context("cp-c", "C", b"C latest", step=3)
    requests, archive, _ = _run(tmp_path, [
        [_result([(b"A head", "cam_head", a), (b"ordinary head", "cam_head", None),
                  (b"A wrist", "cam_left_wrist", None)]),
         _result([(b"explicit display", None, None)])],
        [_result([(b"B blocked", "cam_head", b), (b"B wrist", "cam_right_wrist", None)])],
        [_result([(b"C latest", "cam_head", c)])],
    ])

    assert _image_bytes(requests[0]) == [b"initial head without milestone"]
    assert _image_bytes(requests[1]) == [
        b"A head", b"ordinary head", b"A wrist", b"explicit display",
    ]
    assert _image_bytes(requests[2]) == [b"A head", b"B blocked", b"B wrist"]
    assert _image_bytes(requests[3]) == [b"A head", b"B blocked", b"C latest"]
    assert len(archive) == 8
    for message in requests[-1]["messages"]:
        if message["role"] == "tool":
            assert json.loads(message["content"])["stdout"] == "original stdout must remain"


def test_new_checkpoint_replaces_older_history_for_same_milestone(tmp_path):
    first = _context("cp-a1", "A", b"A first")
    second = _context("cp-a2", "A", b"A blocked retry", status="blocked", step=2)
    for context, detection_id in [(first, "d-old-private"), (second, "d-retry-private")]:
        context["sam3_status"] = "recorded"
        context["sam3_detections"] = [{"id": detection_id, "relation": "same_image"}]
    other = _context("cp-b", "B", b"B latest", step=3)
    requests, archive, _ = _run(tmp_path, [
        [_result([(b"A first", "cam_head", first)])],
        [_result([(b"A blocked retry", "cam_head", second)])],
        [_result([(b"B latest", "cam_head", other)])],
    ], initial=False)

    assert _image_bytes(requests[1]) == [b"A first"]
    assert _image_bytes(requests[2]) == [b"A blocked retry"]
    assert _image_bytes(requests[3]) == [b"A blocked retry", b"B latest"]
    assert [entry["context"]["checkpoint_id"] for entry in archive] == ["cp-a1", "cp-a2", "cp-b"]
    assert [entry["context"] for entry in archive] == [first, second, other]
    assert "sam3_detections" not in json.dumps(requests)
    assert "d-old-private" not in json.dumps(requests)
    assert "d-retry-private" not in json.dumps(requests)
    # The removed image's adjacent JSON block must disappear as well.
    assert "cp-a1" not in json.dumps(requests[-1])


def test_same_cell_multiple_checkpoints_keep_latest_for_each_milestone(tmp_path):
    first = _context("cp-a1", "A", b"first A")
    last = _context("cp-a2", "A", b"last A", step=2)
    other = _context("cp-b", "B", b"B", step=3)
    newest = _context("cp-c", "C", b"C", step=4)
    requests, _, _ = _run(tmp_path, [
        [_result([(b"first A", "cam_head", first), (b"last A", "cam_head", last),
                  (b"B", "cam_head", other)])],
        [_result([(b"C", "cam_head", newest)])],
    ], initial=False)

    assert _image_bytes(requests[1]) == [b"last A", b"B"]
    assert _image_bytes(requests[2]) == [b"last A", b"B", b"C"]
    assert "cp-a1" not in json.dumps(requests[2])


def test_checkpoint_keeps_source_and_sam3_summary_in_requests_and_details_in_archive(tmp_path):
    head = _context("cp-head", "A", b"head")
    head["sam3_status"] = "recorded"
    head["sam3_detections"] = [
        {"id": "d-head", "label": "red block", "relation": "same_image"},
        {"id": "d-earlier", "label": "blue block", "relation": "earlier_evidence"},
    ]
    wrist = _context("cp-wrist", "B", b"wrist", camera="cam_left_wrist", step=2)
    wrist["sam3_status"] = "recorded"
    wrist["sam3_detections"] = [{"id": "d-wrist", "label": "bowl", "relation": "same_image"}]
    unknown = _context("cp-unknown", "Unknown", b"unknown")
    latest = _context("cp-latest", "C", b"latest", step=3)
    requests, archive, _ = _run(tmp_path, [
        [_result([(b"head", "cam_head", head)]),
         _result([(b"wrist", "cam_left_wrist", wrist), (b"unknown", None, unknown)])],
        [_result([(b"latest", "cam_head", latest)])],
    ], initial=False)

    _assert_images(requests[1], [(b"head", head), (b"wrist", wrist), (b"unknown", unknown)])
    _assert_images(requests[2], [(b"head", head), (b"latest", latest)])
    assert [context["sam3_count"] for _, context in _images(requests[1])] == [2, 1, 0]
    assert _images(requests[1])[0][1]["sam3_status"] == "recorded"
    assert {Path(entry["image_ref"]).read_bytes(): entry["camera"] for entry in archive} == {
        b"head": "cam_head", b"wrist": "cam_left_wrist", b"unknown": None, b"latest": "cam_head",
    }
    assert [entry["context"] for entry in archive] == [head, wrist, unknown, latest]
    for detail in ("sam3_detections", "d-head", "d-earlier", "d-wrist", "red block", "blue block"):
        assert detail not in json.dumps(requests)
    assert head["sam3_detections"][1]["id"] == "d-earlier"


def test_milestone_history_keeps_forty_image_fifo_cap_and_removes_context_pairs(tmp_path):
    first = [(f"head {index}".encode(), "cam_head",
              _context(f"cp-{index}", f"milestone {index}", f"head {index}".encode(), step=index))
             for index in range(40)]
    for index, (_, _, context) in enumerate(first):
        context["sam3_status"] = "recorded"
        context["sam3_detections"] = [{"id": f"private-detection-{index}"}]
    latest = [(b"new head", "cam_head", _context("cp-new", "new", b"new head", step=40)),
              (b"new wrist", "cam_left_wrist", None)]
    requests, archive, _ = _run(tmp_path, [[_result(first)], [_result(latest)]],
                                initial=False, max_context_images=40)

    assert len(_image_bytes(requests[1])) == 40
    assert _image_bytes(requests[2]) == [entry[0] for entry in first[2:] + latest]
    remaining_contexts = [context["checkpoint_id"] for _, context in _images(requests[2])
                          if context]
    assert remaining_contexts == [f"cp-{index}" for index in range(2, 40)] + ["cp-new"]
    assert len(archive) == 42
    assert [entry["context"] for entry in archive[:40]] == [item[2] for item in first]
    assert "private-detection-" not in json.dumps(requests)
    assert '"checkpoint_id": "cp-0"' not in json.dumps(requests[2])
    assert '"checkpoint_id": "cp-1"' not in json.dumps(requests[2])


def test_false_milestone_option_preserves_previous_head_history_behavior(tmp_path):
    first = _context("cp-first", "A", b"first checkpoint")
    second = _context("cp-second", "A", b"second checkpoint", step=2)
    for context, detection_id in [(first, "private-first"), (second, "private-second")]:
        context["sam3_status"] = "recorded"
        context["sam3_detections"] = [{"id": detection_id}]
    requests, archive, _ = _run(tmp_path, [
        [_result([(b"ordinary head", "cam_head", None), (b"wrist", "cam_left_wrist", None),
                  (b"first checkpoint", "cam_head", first)])],
        [_result([(b"latest head", "cam_head", None), (b"second checkpoint", "cam_head", second)])],
    ], history_milestones_only=False)

    assert _image_bytes(requests[-1]) == [
        b"initial head without milestone", b"ordinary head", b"first checkpoint",
        b"latest head", b"second checkpoint",
    ]
    assert [entry["context"] for entry in archive if entry["context"]] == [first, second]
    assert "sam3_detections" not in json.dumps(requests)
    assert "private-first" not in json.dumps(requests)
    assert "private-second" not in json.dumps(requests)


def test_context_without_sam3_details_is_unchanged(tmp_path):
    context = _context("cp-no-sam", "A", b"head")
    del context["sam3_detections"]
    requests, archive, _ = _run(tmp_path, [
        [_result([(b"head", "cam_head", context)])],
    ], initial=False)

    assert _images(requests[-1]) == [(b"head", context)]
    assert archive[0]["context"] == context


def test_failed_checkpoint_remains_as_historical_evidence(tmp_path):
    failed = _context("cp-failed", "A", b"failed grasp", status="failed")
    next_goal = _context("cp-b", "B", b"next goal", step=2)
    requests, _, _ = _run(tmp_path, [
        [_result([(b"failed grasp", "cam_head", failed)])],
        [_result([(b"next goal", "cam_head", next_goal)])],
    ], initial=False)

    _assert_images(requests[-1], [(b"failed grasp", failed), (b"next goal", next_goal)])


def test_unfinished_or_missing_checkpoint_id_does_not_replace_confirmed_history(tmp_path):
    confirmed = _context("cp-confirmed", "A", b"confirmed")
    unfinished = _context("cp-progress", "A", b"in progress", status="in_progress", step=2)
    no_id = _context("removed", "A", b"missing checkpoint id", step=3)
    del no_id["checkpoint_id"]
    latest = _context("cp-b", "B", b"latest", step=4)
    requests, _, _ = _run(tmp_path, [
        [_result([(b"confirmed", "cam_head", confirmed)])],
        [_result([(b"in progress", "cam_head", unfinished),
                  (b"missing checkpoint id", "cam_head", no_id)])],
        [_result([(b"latest", "cam_head", latest)])],
    ], initial=False)

    assert _image_bytes(requests[2]) == [b"confirmed", b"in progress", b"missing checkpoint id"]
    _assert_images(requests[3], [(b"confirmed", confirmed), (b"latest", latest)])


def test_later_tool_cannot_mutate_earlier_images_checkpoint_or_sam3_context(tmp_path):
    shared = _context("cp-first", "A", b"first image")
    shared["sam3_status"] = "available"
    shared["sam3_detections"] = [{"id": "d-first", "relation": "same_image"}]
    expected_first = deepcopy(shared)
    expected_second = _context("cp-second", "B", b"second image", step=2)
    expected_second["sam3_status"] = "available"
    expected_second["sam3_detections"] = [{"id": "d-second", "relation": "same_image"}]

    def mutate_for_second_tool(index):
        if index == 1:
            # A producer may reuse its live observation dictionaries between calls.
            shared["checkpoint_id"] = expected_second["checkpoint_id"]
            shared["milestone"].update(expected_second["milestone"])
            shared["source"].update(expected_second["source"])
            shared["sam3_detections"][:] = expected_second["sam3_detections"]

    requests, archive, _ = _run(tmp_path, [[
        _result([(b"first image", "cam_head", shared)]),
        _result([(b"second image", "cam_head", shared)]),
    ]], initial=False, before_tool=mutate_for_second_tool)

    _assert_images(requests[-1], [
        (b"first image", expected_first), (b"second image", expected_second),
    ])
    assert [entry["context"] for entry in archive] == [expected_first, expected_second]
