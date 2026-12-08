"""Wire-context optimization preserves robot boundaries and replay provenance."""
from __future__ import annotations

import io
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from XPolicyLab.policy.SlimAgent.runtime._robot import RobotBase
from XPolicyLab.policy.SlimAgent.runtime.arms import ArmToolkit
from XPolicyLab.policy.SlimAgent.runtime.openai_runtime import IMAGE_NOTE, _Transcript, run_openai_agent


def png(color):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buffer, format="PNG")
    return buffer.getvalue()


def checkpoint(name="grasp", step=1):
    return {"checkpoint_id": f"cp{step}", "native_step": step,
            "milestone": {"name": name, "status": "confirmed"},
            "sam3_detections": [{"large_mask": "not for prompt"}]}


def test_image_retirement_keeps_text_prefix_and_source_metadata(tmp_path):
    transcript = _Transcript(tmp_path, history_image_cameras=["cam_head"], history_milestones_only=True)
    transcript.add({"role": "user", "content": "Task and rules."},
                   [("head", png("red"))], image_cameras=["cam_head"])
    base, _ = transcript.request_projection()
    transcript.add({"role": "assistant", "content": "observe"})
    transcript.add({"role": "user", "content": IMAGE_NOTE},
                   [("checkpoint", png("green")), ("wrist", png("blue"))],
                   image_cameras=["cam_head", "cam_right_wrist"],
                   image_contexts=[checkpoint(), None], image_tool_calls=["a", "a"])
    text_before, visual = transcript.request_projection()
    assert text_before[:len(base)] == base
    transcript.add({"role": "assistant", "content": "recheck"})
    transcript.add({"role": "user", "content": IMAGE_NOTE},
                   [("checkpoint2", png("yellow")), ("head", png("white"))],
                   image_cameras=["cam_head", "cam_head"],
                   image_contexts=[checkpoint(step=2), None], image_tool_calls=["b", "b"])
    text_after, visual = transcript.request_projection()
    assert text_after[:len(text_before)] == text_before
    assert not any(part.get("type") == "image_url" for msg in text_after
                   for part in msg.get("content", []) if isinstance(part, dict))
    body = [*text_after, visual]
    manifest = transcript.request_manifest(3, 1, wire_messages=body)
    assert sum(len(m["images"]) for m in manifest["messages"][:-1]) == 0
    images = manifest["messages"][-1]["images"]
    assert len(images) == 2
    assert images[0]["context"]["checkpoint_id"] == "cp2"
    for item in images:
        assert body[-1]["content"][item["part"]]["type"] == "image_url"
        assert Path(item["image_ref"]).is_file()
    visual_text = "\n".join(part.get("text", "") for part in visual["content"])
    assert "historical checkpoint" in visual_text and "latest observation" in visual_text
    assert "tool_call=b" in visual_text and '"native_step": 2' in visual_text
    assert "large_mask" not in visual_text
    assert "cp1" not in visual_text


class Backend:
    def __init__(self):
        self.actions = []

    def execute_tool(self, name, arguments):
        if name != "view_env_state":
            self.actions.append(name)
        return {"step": len(self.actions), "state": {}, "log": {"result": {"ok": True}}}

    def artifact(self, name, *, step=-1):
        return png("red")

    def sim_frames(self, *, step=-1):
        return []

    def env_steps(self):
        return len(self.actions)

    def solved(self):
        return False


class Robot(RobotBase):
    CAMERAS = ("cam_head",)
    IMAGE_ARTIFACTS = {("cam_head", "high"): "head.png"}
    ON_MOTION_IMAGES = ("head.png",)

    def _state_from_envelope(self, envelope):
        return SimpleNamespace(step=envelope["step"], terminated=False, truncated=False)

    def move(self):
        return self._stateful("move_pose", {}, lambda result: result)


def reply(identifier, name, arguments):
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "content": "", "tool_calls": [{"id": identifier, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}]}}]}


def run(tmp_path, responses, **options):
    backend = Backend()
    toolkit = ArmToolkit(Robot(backend), workspace=tmp_path, images="on-sim-step", feedback="pure")
    requests = []

    def transport(url, body, timeout):
        requests.append(deepcopy(body))
        return 200, responses.pop(0)

    result = run_openai_agent("Task, rules and persistent variables.", [], toolkit,
                              model="offline", base_url="http://unused", api_key=None,
                              max_turns=30, budget_s=60, out_dir=tmp_path / "trace",
                              transport=transport, retries=0, **options)
    return result, requests, toolkit, backend


def assert_complete_tool_groups(messages):
    pending = []
    for message in messages:
        if pending:
            assert message["role"] == "tool"
            assert message["tool_call_id"] in pending
            pending.remove(message["tool_call_id"])
        elif message["role"] == "tool":
            raise AssertionError("orphan tool response")
        if message["role"] == "assistant":
            pending = [call["id"] for call in message.get("tool_calls", [])]
    assert not pending


def test_large_output_is_archived_and_action_refusal_survives_projection(tmp_path):
    responses = [reply("a", "python", {"code": "print('x' * 30000)\nrobo.move()\nrobo.move()"}),
                 reply("b", "finish", {"status": "stuck", "summary": "offline test"})]
    result, requests, toolkit, backend = run(tmp_path, responses, max_context_images=1)
    assert backend.actions == ["move_pose"]
    tools = [m for m in requests[1]["messages"] if m["role"] == "tool"]
    content = json.loads(tools[0]["content"])
    assert len(tools[0]["content"]) <= 3200
    assert content["error"] == "observation_required"
    assert content["action_boundary"]["blocked_calls"] == 1
    archived = json.loads((tmp_path / content["archive_ref"]).read_text(encoding="utf-8"))
    original = json.loads(archived["content"])
    assert len(original["stdout"]) > 30000
    assert "ObservationRequired" in original["exception"]
    assert requests[1]["messages"][-1]["role"] == "user"
    assert sum(p.get("type") == "image_url" for p in requests[1]["messages"][-1]["content"]) == 1
    assert_complete_tool_groups(requests[1]["messages"])
    assert result["options"]["images_at_request_end"] is True


def test_compaction_keeps_protocol_and_allows_skill_reload_and_persistent_variables(tmp_path):
    responses = [reply("guide", "read_skill", {"names": ["grasp"]})]
    responses.extend(reply(f"p{i}", "python", {"code": f"saved = {i}\nprint('round {i} ' + 'z' * 1800)"})
                     for i in range(11))
    responses.extend([reply("again", "read_skill", {"names": ["grasp"]}),
                      reply("value", "python", {"code": "print(saved)"}),
                      reply("done", "finish", {"status": "stuck", "summary": "offline test"})])
    result, requests, toolkit, backend = run(tmp_path, responses, context_max_chars=14000, context_keep_rounds=2)
    assert result["compactions"] >= 1
    assert toolkit._globals["saved"] == 10
    assert not backend.actions
    for request in requests:
        assert_complete_tool_groups(request["messages"])
    second_guide = next(m for m in requests[-2]["messages"] if m.get("tool_call_id") == "again")
    assert json.loads(second_guide["content"])["skills"][0]["status"] == "loaded"
    assert all(row["chars_after"] <= 14000 for row in result["context_profile"])


def test_multiple_guide_calls_cannot_preload_in_one_reply(tmp_path):
    first = reply("one", "read_skill", {"names": ["grasp"]})
    second = reply("two", "read_skill", {"names": ["transport"]})
    first["choices"][0]["message"]["tool_calls"].extend(second["choices"][0]["message"]["tool_calls"])
    result, requests, toolkit, _ = run(tmp_path, [first, reply("end", "finish", {"status": "stuck", "summary": "test"})])
    response = next(m for m in requests[1]["messages"] if m.get("tool_call_id") == "two")
    assert "one current-stage guide" in json.loads(response["content"])["error"]
    assert [item["id"] for item in toolkit.skill_context_state()] == ["grasp"]
    assert_complete_tool_groups(requests[1]["messages"])


def test_oversized_latest_group_stops_before_next_request_and_preserves_usage(tmp_path):
    response = reply("failed", "python", {"code": "raise ValueError('motion not reached')"})
    calls = response["choices"][0]["message"]["tool_calls"]
    for index in range(5):
        calls.extend(reply(f"read{index}", "python", {"code": "print('z' * 3000)"})
                     ["choices"][0]["message"]["tool_calls"])
    response["usage"] = {"prompt_tokens": 123, "completion_tokens": 45}
    result, requests, toolkit, backend = run(tmp_path, [response], context_max_chars=6000)
    assert len(requests) == 1
    assert not backend.actions
    assert result["status"] == "error"
    assert result["provider_error"]["code"] == "context_budget_error"
    assert result["provider_error"]["retryable"] is False
    assert result["input_tokens"] == 123 and result["output_tokens"] == 45
    assert "context_history/" in result["provider_error"]["message"]
    assert (tmp_path / "trace/messages.json").is_file()
