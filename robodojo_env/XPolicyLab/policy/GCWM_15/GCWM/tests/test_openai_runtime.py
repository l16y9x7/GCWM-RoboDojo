from __future__ import annotations

import io
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from GCWM._backend import Ledger
from GCWM.arms import ArmResult, ArmToolkit
from GCWM.openai_runtime import _tool_result_text, _Transcript, run_openai_agent


def test_lite_strategy_uses_only_existing_python_calls_and_preserves_cached_prefix(tmp_path):
    robot = SimpleNamespace(_backend=SimpleNamespace(env_steps=lambda: 0), _ledger=Ledger(),
                            _take_show_requests=lambda: [], _reported_success=lambda: False)
    toolkit = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    snapshots = {}
    dispatched = []
    execute = toolkit.execute_tool

    def dispatch(name, args):
        assert name == "python" and "strategy_memory" not in args
        dispatched.append(args["code"])
        return execute(name, args)

    toolkit.execute_tool = dispatch
    count = 0

    def transport(_url, body, _timeout):
        nonlocal count
        count += 1
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in body["tools"]}
        assert set(schemas) == {"python", "finish", "give_up"}
        assert schemas["python"]["required"] == ["code"]
        assert schemas["python"]["properties"]["strategy_memory"]["type"] == "string"
        if count in (34, 57, 58, 82):
            snapshots[count] = deepcopy(body["messages"])
        if count == 82:
            robot._reported_success = lambda: True
            return 200, {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}
        assert count < 82
        args = {"code": "x = 42"}
        if count in (1, 2, 3, 4, 5, 6, 7, 8, 50, 51):
            args["strategy_memory"] = {
                1: "old idea", 2: "approach from left", 3: "", 4: {"wrong": True},
                5: "x" * 3201, 6: "exception", 7: "invalid", 8: "empty code",
                50: "interim plan", 51: "support first, then retreat",
            }[count]
        if count == 6:
            args["code"] = "1/0"
        if count == 7:
            args["image_return"] = "invalid"
        if count == 8:
            args["code"] = "  "
        fn = {"name": "python", "arguments": json.dumps(args)}
        calls = [{"id": str(count), "function": fn}]
        if count == 6:
            calls.append({"id": "skipped", "function": {"name": "python", "arguments": json.dumps({
                "code": "x = -1", "strategy_memory": "unexecuted idea"
            })}})
        return 200, {"usage": {"prompt_tokens": 60000}, "choices": [
            {"message": {"tool_calls": calls}, "finish_reason": "tool_calls"}]}

    report = run_openai_agent(
        "scene", [], toolkit, model="test", base_url="http://localhost/v1", api_key=None,
        max_turns=90, budget_s=30, out_dir=tmp_path, lite_mode=True, transport=transport, nudges=0, retries=0,
    )
    assert count == 82 and len(dispatched) == 81 and "x = -1" not in dispatched
    assert report["compactions"] == 3
    assert snapshots[34] == snapshots[57][:len(snapshots[34])]
    assert 'Actor strategy R2 (unverified) "approach from left"' in snapshots[34][1]["content"]
    assert "Actor strategy" not in snapshots[58][1]["content"]
    assert str(snapshots[58]).count("support first, then retreat") == 1
    last = snapshots[82][1]["content"]
    assert 'Actor strategy R51 (unverified) "support first, then retreat"' in last
    assert not any(x in last for x in ("approach from left", "interim plan", "unexecuted idea"))
    assert not hasattr(robot._ledger.memory, "strategy_memory")
    assert not _Transcript(tmp_path).strategy_memory


@pytest.mark.parametrize("lite", [False, True])
def test_lite_batches_old_output_without_losing_python_or_replay(tmp_path, lite):
    robot = SimpleNamespace(_backend=SimpleNamespace(env_steps=lambda: 0), _ledger=Ledger(),
                            _take_show_requests=lambda: [], _reported_success=lambda: False)
    toolkit = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    snapshots = {}

    def transport(_url, body, _timeout):
        fields = body["tools"][0]["function"]["parameters"]["properties"]
        assert ("strategy_memory" in fields) is lite
        n = len(toolkit.turns)
        if n in (32, 33, 56, 57, 61) and n not in snapshots:
            snapshots[n] = deepcopy(body["messages"])
        if n == 61:
            return 200, {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}
        code = "x = 17\nprint('x' * 500)" if not n else "print('z' * 500)" if n < 60 else "print(x)"
        if n == 60 and lite:
            code = ("import json\n"
                    "saved = json.load(open('history_R48.json', encoding='utf-8'))['R1']\n"
                    "assert 'x = 17' in saved['calls'][0]['arguments']\n"
                    "assert 'x'*500 in saved['results'][0]\nprint(x)")
        fn = {"name": "python", "arguments": json.dumps({"code": code})}
        call = {"id": f"id{n}", "function": fn}
        usage = {"prompt_tokens": 60000, "prompt_tokens_details": {"cached_tokens": 54000}}
        if not lite and n == 1:
            del usage["prompt_tokens_details"]
        msg = {"tool_calls": [call], "reasoning_content": "hidden"}
        return 200, {"usage": usage, "choices": [{"message": msg, "finish_reason": "tool_calls"}]}

    report = run_openai_agent(
        "scene", [], toolkit, model="test", base_url="http://localhost/v1", api_key=None,
        max_turns=70, budget_s=30, out_dir=tmp_path, lite_mode=lite, transport=transport, nudges=0,
    )
    assert report["compactions"] == (2 if lite else 0)
    assert snapshots[33] == snapshots[56][:len(snapshots[33])]
    for n, messages in snapshots.items():
        assert messages[0]["content"] == "scene"
        cutoff = ((n - 9) // 24) * 24 if lite else 0
        start = 1 + bool(cutoff)
        assert len(messages) == start + 2 * (n - cutoff)
        if cutoff:
            assert f"history_R{cutoff}.json" in messages[1]["content"]
            assert "x" * 500 not in messages[1]["content"]
            assert "hidden" not in str(messages)
        pairs = zip(messages[start::2], messages[start+1::2], strict=True)
        for k, (ask, reply) in enumerate(pairs, cutoff):
            assert ask["tool_calls"][0]["id"] == reply["tool_call_id"] == f"id{k}"
    assert report["cache_hit_rate"] == (0.9 if lite else None)
    assert report["uncached_input_tokens"] == (61 * 6000 if lite else None)
    assert json.loads(snapshots[61][-1]["content"])["stdout"].strip() == "17"
    archive = json.loads((tmp_path / "messages.json").read_text("utf8"))
    assert "x" * 500 in archive[2]["content"]
    manifests = (tmp_path / "request_log/requests.jsonl").read_text("utf8").splitlines()
    sent = json.loads(manifests[61])["messages"]
    assert len(sent) == len(snapshots[61])
    assert sent[1].get("stage_through") == (48 if lite else None)
    assert len(list(tmp_path.glob("history_R*.json"))) == (2 if lite else 0)
    if lite:
        assert "hidden" not in (tmp_path / "history_R48.json").read_text()
        lines = (tmp_path / "openai_events.jsonl").read_text("utf8").splitlines()
        events = [json.loads(s) for s in lines]
        assert [e["memory"] for e in events if e["type"] == "history_stage"] == [
            snapshots[k][1]["content"] for k in (33, 57)]


def test_lite_history_preserves_safety_feedback_and_decisions(tmp_path):
    t = _Transcript(tmp_path)
    t.add(dict(role="user", content="instructions"))
    payload = {"stdout": "x" * 500, "motion_pause": {"reason": "insufficient support"},
               "motion": {"step": 2, "reached": False}, "scene_memory": {"updates": ["slip"]},
               "preview_history": {"blocked": 3}, "exception": "invalid pose"}
    replies = [json.dumps(payload), json.dumps({"stdout": "log " * 200 + "{'accepted': False}"}),
               '{"stdout":"' + "x" * 300 + "[truncated]", '{"stdout":"1.2"}']
    for k in range(33):
        fn = {"name": "python", "arguments": "{}"}
        calls = [{"id": f"{k}_{i}", "function": fn} for i in range(4)]
        t.add({"role": "assistant", "tool_calls": calls})
        for call, text in zip(calls, replies, strict=True):
            t.add({"role": "tool", "tool_call_id": call["id"], "content": text})
    original = deepcopy(t.messages)
    t.trim_lite_history(59999)
    assert t.request_messages() == original
    t.trim_lite_history(60000, toolkit=SimpleNamespace(workspace=tmp_path))
    wire = t.request_messages()
    assert "insufficient support" in wire[1]["content"]
    assert wire[2:] == original[1 + 24*5:] and t.messages == original
    saved = json.loads((tmp_path / "history_R24.json").read_text("utf8"))
    assert saved["R1"]["results"] == saved["R24"]["results"] == replies


def test_lite_history_keeps_checkpoint_and_latest_views_while_planning(tmp_path):
    t = _Transcript(tmp_path, history_milestones_only=True)
    t.add({"role": "user", "content": "instructions"}, [("opening.jpg", b"scene")], opening=True)
    checkpoint = {"checkpoint_id": "c1", "milestone": {"name": "lift", "status": "active"}}
    for i in range(17):
        t.add({"role": "assistant", "tool_calls": [{"id": str(i)}]})
        t.add({"role": "tool", "tool_call_id": str(i), "content": json.dumps({"stdout": "x"*500})})
        if i in (0, 1, 2, 3):
            t.add({"role": "user"}, [(f"view{i}.jpg", bytes([i]))], caption_views=True,
                  image_cameras=["cam_left_wrist" if i == 2 else "cam_head"],
                  image_contexts=[checkpoint if i == 0 else None])
    original = deepcopy(t.messages)
    t.trim_lite_history(47000)
    assert t.messages == original
    t.enforce_image_limit(4)
    views = deepcopy([m for m in t.messages if m["role"] == "user"])
    t.trim_lite_history(47000)
    assert t.compactions == 1
    assert views == [m for m in t.messages if m["role"] == "user"]
    assert sum(m["role"] == "assistant" for m in t.request_messages()) == 9
    assert [m["tool_call_id"] for m in t.request_messages() if m["role"] == "tool"] == [
        str(i) for i in range(8, 17)]
    assert t.request_messages()[2:4] == views[1:]
    assert t.messages[0] == original[0] and len(t.recorded) == len(t.messages)
    assert [Path(p.recorded["image_ref"]).stem.split("_", 1)[1] for p in t._image_parts] == [
        "opening", "view0", "view3"]
    assert "view1.jpg" not in str(t.recorded)


def test_lite_stage_keeps_paired_views_action_reference_and_checkpoint(tmp_path):
    t = _Transcript(tmp_path, history_milestones_only=True)
    t.add({"role": "user", "content": "task"}, [("demo.jpg", b"ref")], opening=True)
    for n in range(36):
        t.add({"role": "assistant", "content": "action"})
        if n == 1:
            context = {"checkpoint_id": "k", "milestone": {"name": "goal", "status": "active"}}
            t.add({"role": "user"}, [("cp.jpg", b"key")], image_cameras=["overview"],
                  image_contexts=[context])
        elif n == 29:
            t.add({"role": "user"}, [("old.jpg", b"old")], caption_views=True)
        elif n == 33:
            t.add({"role": "user"}, [("live.jpg", b"live")],
                  overview_sources={(81, "sha"): "live.jpg"})
        elif n in (34, 35):
            t.add({"role": "user"}, [(f"pair{n}_{i}.jpg", bytes([n, i])) for i in range(2)])
        t.publish()
    t.trim_lite_history(60000)
    assert [Path(p.recorded["image_ref"]).stem.split("_", 1)[1] for p in t._image_parts] == [
        "demo", "cp", "live", "pair34_0", "pair34_1", "pair35_0", "pair35_1"]
    before = deepcopy(t.request_messages())
    for n in range(8):
        t.add({"role": "assistant", "content": "inspect"})
        t.add({"role": "user"}, [(f"view{n}.png", bytes([n]))])
        t.trim_lite_history(70000)
    assert t.compactions == 1
    assert t.request_messages()[:len(before)] == before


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
    saved = transcript.recorded[0]["content"][1]["context"]
    assert saved["checkpoint_id"] == marked["checkpoint_id"]
    assert saved["milestone"]["verification"] == verified["milestone"]["verification"]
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


def test_completion_keeps_latest_checkpoint_for_same_milestone(tmp_path):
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
    assert len(transcript.messages[0]["content"]) == 2
    transcript.add({"role": "user"}, [("display_0.png", b"new")], caption_views=True)
    history = transcript.messages[0]["content"]
    assert len(history) == 2 and "completed" in history[0]["text"]


def test_transcript_appends_non_milestone_images_until_completion(tmp_path):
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
    assert len(transcript._image_parts) == 2
    assert transcript._image_parts[1].recorded["image_ref"].endswith("002_next.png")


def _checkpoint(number, step, status="completed"):
    return {
        "checkpoint_id": f"checkpoint_{number}_{step}",
        "source": {"native_step": step},
        "milestone": {"id": number, "name": f"stage{number}", "status": status},
    }


def test_model_sends_the_same_motion_failure_once_without_changing_the_record():
    pause = dict(action="move_both", step=3, reason="left arm stopped short")
    motion = dict(pause, reached=False, earlier_issues=[dict(pause, step=1)])
    result = ArmResult({"motion": motion, "motion_pause": pause})
    original = deepcopy(result.result)
    feedback = json.loads(_tool_result_text(result))
    assert feedback["motion_pause"] == pause
    assert feedback["motion"] == {k: v for k, v in motion.items() if k != "reason"}
    assert result.result == original


@pytest.mark.parametrize("change", [
    {"step": 4}, {"action": "grip"}, {"reason": "check the right arm"}, {"step": None},
])
def test_model_keeps_distinct_motion_and_pause_reasons(change):
    motion = dict(action="move_both", step=3, reason="left arm stopped short")
    payload = {"motion": motion, "motion_pause": {**motion, **change}}
    assert json.loads(_tool_result_text(ArmResult(payload))) == payload


def test_model_error_keeps_only_final_exception_and_agent_line():
    trace = (
        'Traceback (most recent call last):\n  File "/tmp/old.py", line 1\n'
        'KeyError: old\n\nThe above exception was the direct cause of the following exception:\n\n'
        'Traceback (most recent call last):\n  File "/srv/policy/arms.py", line 551, in _python\n'
        '    exec(code)\n  File "<cell 8>", line 12, in <module>\n'
        '  File "<cell 3>", line 4, in lookup\n'
        '  File "/srv/policy/views.py", line 99, in read\n    raise ValueError(message)\n'
        'ValueError: cam_head.png unavailable at step=13.\nOnly shown views can be queried.\n'
    )
    result = ArmResult({"exception": trace, "stdout": "step 13"})
    feedback = json.loads(_tool_result_text(result))
    assert feedback == {
        "exception": "line 4 | ValueError: cam_head.png unavailable at step=13.\n"
                     "Only shown views can be queried.",
        "stdout": "step 13",
    }
    assert json.loads(result.text)["exception"] == trace


def test_model_error_removes_paths_in_messages_and_printed_tracebacks():
    trace = ('Traceback (most recent call last):\n  File "/tmp/a.py", line 2\n'
             "FileNotFoundError: [Errno 2] No such file: '/data/a folder/image.png'\n")
    result = ArmResult({
        "stderr": "warning\n" + trace,
        "error": r"PermissionError: 'C:\Users\test user\code.py'",
        "exception": "SyntaxError: invalid syntax (<cell 7>, line 2)",
    })
    assert json.loads(_tool_result_text(result)) == {
        "stderr": "warning\nFileNotFoundError: [Errno 2] No such file: <path>",
        "error": "PermissionError: <path>",
        "exception": "SyntaxError: invalid syntax (line 2)",
    }


def test_stage_appends_then_prunes_both_transcripts_at_completion(tmp_path):
    t = _Transcript(tmp_path, history_milestones_only=True, history_image_cameras=["cam_head"])
    t.add({"role": "user", "content": "task"}, [("start", b"opening")], opening=True)
    t.add({"role": "user"}, [("first", b"first")], image_cameras=["overview"],
          image_contexts=[_checkpoint(1, 1)])
    t.add({"role": "tool", "content": "keep this result", "tool_call_id": "a"})
    t.add({"role": "user"}, [("step_0002_final_overview.jpg", b"move")], caption_views=True)
    original, recorded = deepcopy(t.messages), deepcopy(t.recorded)
    t.add({"role": "user"}, [("miss", b"miss")], image_cameras=["overview"],
          image_contexts=[_checkpoint(2, 2, "failed")])
    assert t.messages[:-1] == original and t.recorded[:-1] == recorded
    assert "Check — failed" in t.messages[-1]["content"][0]["text"]
    before = t.request_manifest(3, 1)
    t.add({"role": "user"}, [("second", b"done"), ("step_0004_final_overview.jpg", b"new")],
          image_cameras=["overview", None], image_contexts=[_checkpoint(2, 3), None],
          caption_views=True)
    assert t.messages[:3] == original[:3] and t.recorded[:3] == recorded[:3]
    assert len(t.messages) == len(t.recorded) == 4
    assert "failed" not in str(t.messages) and "step 2" not in str(t.messages)
    assert "stage2 | completed" in str(t.messages) and "step 4" in str(t.messages)
    assert "miss.png" in str(before) and "miss.png" not in str(t.request_manifest(4, 1))
    assert [Path(x.recorded["image_ref"]).stem.split("_", 1)[1] for x in t._image_parts] == [
        "start", "first", "second", "step_0004_final_overview"
    ]
    assert (tmp_path / "images/004_miss.png").read_bytes() == b"miss"


def test_opening_checkpoint_reuses_picture_and_preserves_evidence(tmp_path):
    t = _Transcript(tmp_path, history_milestones_only=True)
    t.add({"role": "user", "content": "task"}, [("start", b"opening")], opening=True)
    original = deepcopy(t.messages[0])
    cp = _checkpoint(1, 0)
    cp["milestone"]["verification"] = {"ok": True, "evidence": "scene surveyed"}
    t.add({"role": "user"}, [("survey", b"opening")], image_cameras=["overview"],
          image_contexts=[cp])
    assert t.messages[0] == original
    assert "scene surveyed" in str(t.messages[1]) and "opening image" in str(t.messages[1])
    assert [len(m["images"]) for m in t.request_manifest(2, 1)["messages"]] == [1, 0]
    assert len(t._image_parts) == 1


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("report", ["same", "missing", "other milestone", "other review"])
def test_caption_shortens_only_an_already_reported_identical_review(tmp_path, reuse, report):
    t = _Transcript(tmp_path, history_milestones_only=True)
    decision = {"milestone_id": 1, "step": 4, "verdict": "insufficient_evidence",
                "reason": "The far edge is hidden.", "next_check": "Inspect the far edge."}
    cp = _checkpoint(1, 4, status="active")
    cp["source"]["frame_sha256"] = "current"
    cp["milestone"]["verification"] = {"evidence": "The near end is in place.", "acceptance": decision}
    frame_name = "step_0004_sim_003_overview.jpg"
    if reuse:
        t.add({"role": "user"}, [(frame_name, b"overview")], overview_sources={(4, "current"): frame_name})
    reports = {"same": [dict(decision)], "missing": [], "other milestone": [dict(decision, milestone_id=2)],
               "other review": [dict(decision, next_check="Inspect the near edge.")]}[report]
    if reports:
        t.add({"role": "tool", "tool_call_id": "test", "content": json.dumps({"milestone_reviews": reports})})
    prefix = deepcopy(t.messages)
    t.add({"role": "user"}, [("checkpoint", b"snapshot")], image_cameras=["overview"],
          image_contexts=[cp], reported_reviews=reports)

    caption = t.messages[-1]["content"][0]["text"]
    assert "Milestone 1 | stage1 | active" in caption and "step 4" in caption
    assert decision["verdict"] in caption and "The near end is in place." in caption
    assert ("View above" in caption) == reuse
    assert (decision["reason"] in caption) == (report != "same")
    assert (decision["next_check"] in caption) == (report != "same")
    assert t.messages[:-1] == prefix
    assert t._image_parts[-1].context["milestone"]["verification"]["acceptance"] == decision


def test_reuse_visible_demo_and_identical_action_without_rewriting_prefix(tmp_path):
    t = _Transcript(tmp_path, history_milestones_only=True)
    demo = ("official_demo_001_overview.jpg", b"grid")
    t.add({"role": "user"}, [("live", b"opening"), demo], opening=True)
    t.add({"role": "user"}, [demo], image_limit=40)
    assert len(t._image_parts) == 2 and "opening message" in str(t.messages[-1])
    name = "step_0002_sim_007_overview.jpg"
    t.add({"role": "user"}, [(name, b"original")], caption_views=True,
          overview_sources={(2, "pixels"): name})
    prefix = deepcopy(t.messages)
    cp = _checkpoint(1, 2)
    cp["source"]["frame_sha256"] = "pixels"
    delivered = []
    t.add({"role": "user"}, [("checkpoint", b"different step label")],
          image_cameras=["overview"], image_contexts=[cp], image_limit=40,
          on_sent={"checkpoint": lambda: delivered.append(2)})
    assert t.messages[:-1] == prefix and "View above at step 2" in str(t.messages[-1])
    assert len(t._image_parts) == 3 and not delivered
    t.publish()
    assert delivered == [2]
    t.add({"role": "user"}, [("other", b"new")], image_cameras=["overview"],
          image_contexts=[_checkpoint(2, 3)])
    assert t._image_parts[2].milestone_key() == 1


def test_truncated_tool_result_keeps_full_review_in_caption(tmp_path, monkeypatch):
    monkeypatch.setattr("GCWM.openai_runtime.MAX_TEXT_CHARS", 80)
    decision = {"milestone_id": 2, "verdict": "insufficient_evidence",
                "reason": "Support is occluded.", "next_check": "Look from the other side."}
    cp = _checkpoint(2, 8, status="active")
    cp["milestone"]["verification"] = {"evidence": "Surface visible.", "acceptance": decision}
    png = io.BytesIO()
    Image.new("RGB", (8, 8)).save(png, format="PNG")
    result = ArmResult({"stdout": "x" * 100, "milestone_reviews": [decision]},
                       images=[png.getvalue()], image_cameras=["overview"], image_contexts=[cp])
    tools = ArmToolkit(SimpleNamespace(_reported_success=lambda: False), workspace=tmp_path / "work")
    monkeypatch.setattr(tools, "execute_tool", lambda name, arguments: result)
    requests = []

    def post(url, body, timeout):
        requests.append(deepcopy(body["messages"]))
        if len(requests) == 1:
            call = {"id": "check", "function": {"name": "python", "arguments": '{"code":"pass"}'}}
            message = {"content": "", "tool_calls": [call]}
        else:
            message = {"content": "done"}
        return 200, {"choices": [{"message": message}]}

    run_openai_agent("task", [], tools, model="offline", base_url="offline", api_key=None, nudges=0,
                     max_turns=2, budget_s=10, out_dir=tmp_path / "run", transport=post)
    report, caption = requests[1][-2:]
    assert report["role"] == "tool" and report["content"].endswith("[truncated]")
    assert decision["reason"] not in report["content"]
    assert decision["reason"] in caption["content"][0]["text"]
    assert decision["next_check"] in caption["content"][0]["text"]


def test_tail_preserves_prefix_only_with_room_and_still_enforces_limit(tmp_path):
    for remaining, limit, keep in [(2, 3, True), (1, 3, True), (3, 3, False), (2, 2, False)]:
        t = _Transcript(tmp_path, history_milestones_only=True)
        t.add({"role": "user"}, [("start", b"opening")], opening=True)
        t.add({"role": "user"}, [("action", b"old")])
        prefix = deepcopy(t.messages)
        cp = dict(_checkpoint(4, 12), plan_total=6, plan_remaining=remaining)
        t.add({"role": "user"}, [("stage", b"done")], image_cameras=["overview"],
              image_contexts=[cp], image_limit=limit)
        assert (t.messages[:2] == prefix) == keep
        t.add({"role": "user"}, [("next", b"new")])
        t.enforce_image_limit(limit)
        assert len(t._image_parts) <= limit and t._image_parts[0].opening
        assert len(t.messages) == len(t.recorded)


def test_stage_limit_trims_in_bulk_and_only_publishes_surviving_views(tmp_path):
    t = _Transcript(tmp_path, history_milestones_only=True)
    t.add({"role": "user"}, [("start", b"opening")], opening=True)
    t.add({"role": "user"}, [("first", b"done")], image_cameras=["overview"],
          image_contexts=[_checkpoint(1, 1)])
    sent = []
    for n in range(39):
        name = str(n)
        t.add({"role": "user"}, [(name, name.encode())], caption_views=True,
              on_sent={name: lambda n=n: sent.append(n)})
        if n < 38:
            assert t.enforce_image_limit(40) == 0
    assert t.enforce_image_limit(40) == 17
    t.publish()
    assert sent == list(range(17, 39))
    assert len(t._image_parts) == 24
    assert t._image_parts[0].opening and t._image_parts[1].milestone_key() == 1
    assert len(t.messages) == len(t.recorded) == 24


def test_compact_tool_feedback_preserves_errors_values_and_full_log():
    original = {"cell": 4, "stdout": "", "stderr": "warning", "elapsed_s": 3,
                "value": "0", "exception": "lookup failed", "images": ["x.png"]}
    result = ArmResult(dict(original), images=[b"x"])
    assert json.loads(_tool_result_text(result)) == {
        "stderr": "warning", "value": "0", "exception": "lookup failed",
    }
    assert json.loads(result.text) == original


def test_compact_display_only_changes_new_model_feedback():
    reason = "unreachable: check [1, 2]"
    pause = {"action": "insert", "reason": reason, "step": 4}
    original = {"stdout": "pose [1, 2, 3]\n", "value": repr({"id": 4, "reason": reason}),
                "motion_pause": pause, "stderr": "warning [1, 2]", "exception": reason}
    result = ArmResult(dict(original))
    feedback = json.loads(_tool_result_text(result))
    assert feedback == {**original, "stdout": "pose [1,2,3]\n",
                        "value": "{'id':4,'reason':'unreachable: check [1, 2]'}"}
    assert json.loads(result.text) == original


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


def test_request_ids_follow_each_http_attempt_without_entering_prompt(tmp_path, monkeypatch):
    httpx = pytest.importorskip("httpx")
    sent = []

    def respond(request):
        sent.append(request)
        request.extensions["robodojo_prompt_page"] = f"call_{len(sent):06}.html"
        if len(sent) == 1:
            raise httpx.ReadTimeout("timeout")
        if len(sent) == 2:
            return httpx.Response(503, headers={"X-Request-ID": "req_retry"}, text="busy")
        return httpx.Response(200, headers={"X-Request-ID": "req_ok", "Set-Cookie": "private"},
                              json={"id": "resp_123", "usage": {"prompt_tokens": 100,
                                    "prompt_tokens_details": {"cached_tokens": 80}},
                                    "choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]})

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    toolkit = SimpleNamespace(get_tools_spec=lambda: [], turn_budget_exhausted=False, finish=None,
                              turns=[], robo=SimpleNamespace(_reported_success=lambda: False))
    run_openai_agent("scene", [], toolkit, model="test", base_url="https://example.invalid/v1",
                     api_key="secret", max_turns=2, budget_s=30, out_dir=tmp_path, nudges=0,
                     retries=2, sleep=lambda _: None)
    raw = (tmp_path / "request_log" / "request_ids.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [r["request_id"] for r in rows] == [None, "req_retry", "req_ok"]
    assert [r["status_code"] for r in rows] == [0, 503, 200]
    assert [r["client_request_id"] for r in rows] == [r.headers["x-client-request-id"] for r in sent]
    assert len({r["client_request_id"] for r in rows}) == 3
    assert rows[-1]["response_id"] == "resp_123" and rows[-1]["cached"] == 80
    assert rows[-1]["prompt_page"] == "call_000003.html"
    assert "private" not in raw and "secret" not in raw
    assert len({r.content for r in sent}) == 1
    events = map(json.loads, (tmp_path / "openai_events.jsonl").read_text(encoding="utf-8").splitlines())
    assert [e["request_id"] for e in events if e["type"] == "request"] == [None, "req_retry", "req_ok"]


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
        if len(toolkit.turns) == 1:
            feedback = json.loads(body["messages"][-1]["content"])
            assert feedback["exception"] == "line 1 | ZeroDivisionError: division by zero"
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
    raw = next(e["content"] for e in events if e["type"] == "tool_result")
    assert "Traceback (most recent call last)" in raw and "arms.py" in raw
    for kind in ("tool", "tool_result"):
        assert [e["ok"] for e in events if e["type"] == kind] == [False, True]
    assert ArmResult({"reached": False}).ok
    assert not ArmResult({"error": "unknown tool"}).ok


@pytest.mark.parametrize("first_failure", [
    (500, {"error": "temporary failure"}),
    (400, {"code": "content_policy_violation",
           "message": "Image processing blocked due to content policy violation. trace_id: example"}),
])
def test_initial_images_remain_in_later_provider_requests(tmp_path, first_failure):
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
            return first_failure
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
    assert requests[1] == requests[0]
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


@pytest.mark.parametrize(("code", "message", "expected_requests"), [
    ("content_policy_violation", "Image processing blocked due to content policy violation.", 2),
    ("content_policy_violation", "Text content blocked.", 1),
    ("invalid_image", "Image processing blocked.", 1),
])
def test_planner_stops_after_image_retry_or_other_bad_request(tmp_path, code, message, expected_requests):
    toolkit = SimpleNamespace(
        get_tools_spec=lambda: [], turn_budget_exhausted=False, finish=None, turns=[],
        robo=SimpleNamespace(_reported_success=lambda: False),
    )
    result = run_openai_agent(
        "scene", [], toolkit, model="test", base_url="http://localhost/v1", api_key=None,
        max_turns=4, budget_s=10, out_dir=tmp_path, retries=5, sleep=lambda _: None,
        transport=lambda *_: (400, {"error": {"code": code, "message": message}}),
    )
    assert result["status"] == "error"
    assert result["requests"] == expected_requests
    assert message in result["errors"][-1]
