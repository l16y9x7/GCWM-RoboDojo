"""Private policy documentation is loaded on demand without acting on the robot."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from XPolicyLab.policy.SlimRoboHarness.harness import build_slimroboharness_prompt
from XPolicyLab.policy.SlimRoboHarness.runtime._backend import Ledger
from XPolicyLab.policy.SlimRoboHarness.runtime.arms import ArmToolkit
from XPolicyLab.policy.SlimRoboHarness.runtime.openai_runtime import run_openai_agent
from XPolicyLab.policy.SlimRoboHarness.runtime.play import build_prompt
from XPolicyLab.policy.SlimRoboHarness.runtime.prompt import TaskCard, api_reference, knowledge_text
from XPolicyLab.policy.SlimRoboHarness.runtime.robots import get_adapter
from XPolicyLab.policy.SlimRoboHarness.runtime.skills import MAX_RESPONSE_CHARS, SkillLibrary


SKILLS = ("perception", "grasp", "transport", "insertion", "handoff", "recovery")


def _prompt():
    adapter = get_adapter("robodojo_xpl_rgb")
    card = TaskCard(
        suite="arx_x5", task="test", seed=0,
        task_language="Move the object to its destination.", object_names=[],
    )
    return build_slimroboharness_prompt(build_prompt(
        card, budget_s=3600, images="on-sim-step", feedback="pure",
        budget_mode="calls", adapter=adapter,
    ))


def _entries(result):
    assert "error" not in result, result
    return {item["id"]: item for item in result["skills"]}


def test_initial_prompt_is_compact_but_keeps_execution_boundaries():
    prompt = _prompt()
    assert len(prompt) < 26_000
    assert knowledge_text().strip() not in prompt
    assert api_reference().strip() not in prompt
    assert "class ObjectSight(" not in prompt
    assert "class Move(" not in prompt
    for required in (
        "read_skill", "command_target", "needs_verification",
        "robo.move_to", "robo.locate", "cam_head",
    ):
        assert required in prompt
    for skill in SKILLS:
        assert skill in prompt
    # These cross-operation limits must not disappear into optional documents.
    lowered = prompt.lower()
    assert "observer" in lowered
    assert "final state" in lowered
    assert "gripper" in lowered and "verification" in lowered
    assert "historical" in lowered and "current" in lowered


def test_api_detail_filter_only_discloses_requested_methods_and_results():
    reference = api_reference(
        methods=["locate"], result_types=["ObjectSight"], include_overview=False,
    )
    assert "robo.locate(" in reference
    assert "class ObjectSight(" in reference
    assert "robo.move_to(" not in reference
    assert "class Move(" not in reference
    assert "robo.set_gripper(" not in reference
    assert "class Gripper(" not in reference
    assert "ToolError" in reference
    assert "EpisodeFinished" in reference


@pytest.mark.parametrize("name,api", [
    ("perception", "robo.locate("),
    ("grasp", "robo.set_gripper("),
    ("transport", "robo.move_to("),
    ("insertion", "robo.move_to("),
    ("handoff", "robo.set_gripper("),
    ("recovery", "robo.move_to("),
])
def test_each_skill_returns_complete_versioned_details_once(name, api):
    library = SkillLibrary()
    first = _entries(library.read([name]))[name]
    assert first["status"] == "loaded"
    assert api in first["content"]
    assert first["version"]
    assert first["sha256"] == hashlib.sha256(first["content"].encode("utf-8")).hexdigest()
    repeated = _entries(library.read([name]))[name]
    assert repeated["status"] == "already_loaded"
    assert "content" not in repeated
    assert repeated["sha256"] == first["sha256"]
    assert repeated["version"] == first["version"]
    library.reset()
    assert _entries(library.read([name]))[name] == first


def test_batched_documents_fit_wire_limit_and_deferred_docs_are_not_cached():
    library = SkillLibrary()
    pending = list(SKILLS)
    delivered = set()
    for _ in SKILLS:
        result = library.read(pending)
        assert len(json.dumps(result, ensure_ascii=False, indent=2)) <= MAX_RESPONSE_CHARS
        entries = _entries(result)
        assert entries, result
        assert set(entries).isdisjoint(delivered)
        assert all(item["status"] == "loaded" and item["content"] for item in entries.values())
        deferred = result.get("deferred", [])
        assert set(entries).isdisjoint(deferred)
        assert set(entries) | set(deferred) == set(pending)
        delivered.update(entries)
        pending = deferred
        if not pending:
            break
    assert delivered == set(SKILLS)
    assert not pending
    assert all(entry["status"] == "already_loaded"
               for entry in _entries(library.read(list(SKILLS))).values())


@pytest.mark.parametrize("names", [None, "grasp", [], [123], ["../grasp"], ["grasp", "missing"]])
def test_invalid_skill_request_is_rejected_without_loading_partial_results(names):
    library = SkillLibrary()
    rejected = library.read(names)
    assert rejected.get("error")
    assert not rejected.get("skills")
    assert _entries(library.read(["grasp"]))["grasp"]["status"] == "loaded"


class NoRobotAccess:
    def __getattr__(self, name):
        raise AssertionError(f"Document tool touched robot: {name}")


def test_read_skill_has_no_robot_image_or_python_budget_side_effects(tmp_path):
    toolkit = ArmToolkit(NoRobotAccess(), workspace=tmp_path, images="on-sim-step", max_turns=1)

    def no_checkpoints():
        raise AssertionError("Document tool drained milestone images")

    toolkit.image_context_provider = no_checkpoints
    schema = {tool["name"]: tool for tool in toolkit.get_tools_spec()}
    assert "read_skill" in schema
    assert schema["read_skill"]["input_schema"]["properties"]["names"]["type"] == "array"
    before_globals = dict(toolkit._globals)
    first = toolkit.execute_tool("read_skill", {"names": ["grasp"]})
    second = toolkit.execute_tool("read_skill", {"names": ["grasp"]})
    invalid = toolkit.execute_tool("read_skill", {"names": ["missing"]})
    assert _entries(first.result)["grasp"]["status"] == "loaded"
    assert _entries(second.result)["grasp"]["status"] == "already_loaded"
    assert invalid.result.get("error")
    for result in (first, second, invalid):
        assert result.images == []
        assert result.image_cameras == []
        assert result.image_contexts == []
    assert toolkit._cell_index == 0
    assert toolkit.turn_budget_exhausted is False
    assert toolkit.finish is None
    assert toolkit._globals == before_globals
    assert len(toolkit.turns) == 3
    assert all(turn["tool"] == "read_skill" and turn["moved"] is False
               and turn["env_steps"] == 0 for turn in toolkit.turns)


class RuntimeRobot(NoRobotAccess):
    def _reported_success(self):
        return False


def _tool_reply(call_id, name, arguments):
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "content": "",
        "tool_calls": [{"id": call_id, "function": {
            "name": name, "arguments": json.dumps(arguments),
        }}],
    }}]}


def _run_read_twice(tmp_path, toolkit):
    requests = []
    replies = [
        _tool_reply("read_first", "read_skill", {"names": ["grasp"]}),
        _tool_reply("read_again", "read_skill", {"names": ["grasp"]}),
        {"choices": [{"finish_reason": "stop", "message": {"content": "done"}}]},
    ]

    def transport(_url, body, _timeout):
        requests.append(deepcopy(body))
        return 200, replies.pop(0)

    result = run_openai_agent(
        _prompt(), [], toolkit, model="offline", base_url="http://provider.test/v1",
        api_key=None, max_turns=6, budget_s=30, out_dir=tmp_path,
        transport=transport, nudges=0,
    )
    assert result["status"] == "completed"
    assert len(requests) == 3
    assert not replies
    return requests


def test_actual_requests_keep_one_document_and_fresh_conversation_reloads_it(tmp_path):
    toolkit = ArmToolkit(RuntimeRobot(), workspace=tmp_path / "workspace", max_turns=1)
    # Reuse the toolkit as the outer retry loop does; each call starts a new transcript.
    for run in range(2):
        requests = _run_read_twice(tmp_path / f"run_{run}", toolkit)
        specs = {tool["function"]["name"] for tool in requests[0]["tools"]}
        assert "read_skill" in specs
        assert not any(message["role"] == "tool" for message in requests[0]["messages"])
        tool_messages = [message for message in requests[-1]["messages"] if message["role"] == "tool"]
        assert [message["tool_call_id"] for message in tool_messages] == ["read_first", "read_again"]
        first, repeated = [json.loads(message["content"]) for message in tool_messages]
        entry = _entries(first)["grasp"]
        assert entry["status"] == "loaded"
        assert _entries(repeated)["grasp"]["status"] == "already_loaded"
        assert "content" not in _entries(repeated)["grasp"]
        assert entry["content"] not in requests[0]["messages"][0]["content"]
        assert sum("content" in item for message in (first, repeated)
                   for item in message["skills"]) == 1
        assert toolkit._cell_index == 0
        assert toolkit.turn_budget_exhausted is False


class PythonRobot(RuntimeRobot):
    def __init__(self):
        self._ledger = Ledger()
        self._backend = SimpleNamespace(env_steps=lambda: 0)

    def _take_show_requests(self):
        return []


@pytest.mark.parametrize("read_first", [False, True])
def test_document_read_cannot_be_batched_with_uninformed_python_action(tmp_path, read_first):
    toolkit = ArmToolkit(
        PythonRobot(), workspace=tmp_path / "workspace", images="none",
        feedback="pure", max_turns=4,
    )
    read = _tool_reply("read", "read_skill", {"names": ["grasp"]})
    python = _tool_reply("unsafe_batch", "python", {"code": "blocked = True"})
    combined = deepcopy(read)
    read_call = read["choices"][0]["message"]["tool_calls"][0]
    python_call = python["choices"][0]["message"]["tool_calls"][0]
    combined["choices"][0]["message"]["tool_calls"] = (
        [read_call, python_call] if read_first else [python_call, read_call]
    )
    replies = [
        combined,
        _tool_reply("safe_later", "python", {"code": "executed = True"}),
        {"choices": [{"finish_reason": "stop", "message": {"content": "done"}}]},
    ]
    requests = []

    def transport(_url, body, _timeout):
        requests.append(deepcopy(body))
        return 200, replies.pop(0)

    result = run_openai_agent(
        _prompt(), [], toolkit, model="offline", base_url="http://provider.test/v1",
        api_key=None, max_turns=6, budget_s=30, out_dir=tmp_path / "run",
        transport=transport, nudges=0,
    )
    assert result["status"] == "completed"
    messages = {message["tool_call_id"]: json.loads(message["content"])
                for message in requests[-1]["messages"] if message["role"] == "tool"}
    assert messages["unsafe_batch"].get("error")
    assert _entries(messages["read"])["grasp"]["status"] == "loaded"
    assert "error" not in messages["safe_later"]
    assert "exception" not in messages["safe_later"]
    assert "blocked" not in toolkit._globals
    assert toolkit._globals["executed"] is True
    assert toolkit._cell_index == 1
    assert toolkit.robo._backend.env_steps() == 0
