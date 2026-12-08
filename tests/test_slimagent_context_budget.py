"""Model-facing history stays bounded without losing the executable/source record."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from XPolicyLab.policy.SlimAgent.runtime.context_budget import ContextBudget, text_chars


def _round(index, *, output=None, code=None, calls=1):
    tool_calls = [{"id": f"call_{index}_{j}", "type": "function", "function": {
        "name": "python", "arguments": json.dumps({"code": code or f"print({index})"}),
    }} for j in range(calls)]
    return [{"role": "assistant", "content": "", "tool_calls": tool_calls}, *[
        {"role": "tool", "tool_call_id": c["id"], "content": json.dumps(
            output if output is not None else {"cell": index, "stdout": "pose " * 180},
        )} for c in tool_calls
    ]]


def _valid_protocol(messages):
    pending = set()
    for message in messages:
        if message["role"] == "tool":
            assert message["tool_call_id"] in pending
            pending.remove(message["tool_call_id"])
        else:
            assert not pending, "compaction separated an assistant reply from its tool results"
            if message["role"] == "assistant":
                pending.update(call["id"] for call in message.get("tool_calls", []))
                for call in message.get("tool_calls", []):
                    json.loads(call["function"]["arguments"])
    assert not pending


def _read_archive(workspace, relative):
    value = json.loads((workspace / relative).read_text(encoding="utf-8"))
    if isinstance(value, dict) and value.get("format") == "utf-8-json-parts":
        return json.loads("".join((workspace / p).read_text(encoding="utf-8") for p in value["parts"]))
    return value


def test_large_tool_output_keeps_critical_feedback_and_full_archive(tmp_path):
    budget = ContextBudget(tmp_path, tmp_path, tool_max_chars=1200)
    output = {
        "cell": 1, "stdout": "numbers " * 4000 + " holding=None needs_verification " + "numbers " * 4000,
        "error": "observation_required",
        "action_boundary": {"code": "observation_required", "previous_tool": "move_pose",
                            "blocked_calls": 1, "observation_ready": False},
        "observation_missing": "No current image. Further actions remain blocked.",
        "needs_verification": True, "action_ok": False,
    }
    messages = [{"role": "user", "content": "Task and mandatory rules"}, *_round(1, output=output)]
    before = deepcopy(messages)
    result = budget.prepare(messages)
    tool = json.loads(result[-1]["content"])
    assert tool["error"] == "observation_required"
    assert tool["action_boundary"]["observation_ready"] is False
    assert tool["needs_verification"] is True and tool["action_ok"] is False
    assert "remain blocked" in tool["observation_missing"]
    assert _read_archive(tmp_path, tool["archive_ref"]) == messages[-1]
    assert messages == before
    assert text_chars(result) < 3000
    _valid_protocol(result)


def test_long_escaped_stdout_does_not_hide_pending_outcome(tmp_path):
    budget = ContextBudget(tmp_path, tmp_path, tool_max_chars=1500)
    messages = [{"role": "user", "content": "task"}, *_round(1, output={
        "stdout": "x" * 8000 + " Result(status='needs_verification', holding=None) " + "z" * 8000,
    })]
    text = json.loads(budget.prepare(messages)[-1]["content"])
    assert "needs_verification" in text["outcome_excerpt"]
    assert "holding=None" in text["outcome_excerpt"]


def test_compaction_is_bounded_and_preserves_whole_multi_call_rounds(tmp_path):
    budget = ContextBudget(tmp_path, tmp_path, max_chars=9000, keep_rounds=4, tool_max_chars=1400)
    messages = [{"role": "user", "content": "fixed task and safety rules"}]
    for index in range(30):
        messages.extend(_round(index, calls=2))
        view = budget.prepare(messages)
        assert text_chars(view) <= 9000
        assert view[0] == messages[0]
        _valid_protocol(view)
    assert budget.compactions > 0
    assert budget.last_metrics["messages_dropped_total"] > 0
    assert len(view) < len(messages)
    json.dumps(budget.last_metrics)


def test_checkpoint_is_frozen_until_next_high_watermark(tmp_path):
    harness = tmp_path / "harness"
    harness.mkdir()
    plan_file = harness / "plan.json"
    plan_file.write_text(json.dumps({"goal": "nest bowls", "next": "place", "milestones": [
        {"name": "place", "status": "in_progress", "last_note": "holding unverified"},
    ]}), encoding="utf-8")
    budget = ContextBudget(tmp_path, tmp_path, max_chars=9000, keep_rounds=2)
    messages = [{"role": "user", "content": "fixed prompt"}]
    for index in range(12):
        messages.extend(_round(index))
    first = budget.prepare(messages, skill_state=[{"id": "grasp", "detail": "compact"}])
    assert budget.did_compact
    checkpoint = deepcopy(first[1])
    archives_before = set((tmp_path / "context_history").glob("history_*.json"))
    assert len(archives_before) == 1
    parsed = json.loads(checkpoint["content"])
    assert parsed["state_at_checkpoint"]["plan"]["next"] == "place"
    assert "holding unverified" in checkpoint["content"]
    assert "not a current observation" in parsed["notice"]
    plan_file.write_text(json.dumps({"goal": "changed", "next": "finish", "milestones": []}))
    messages.extend(_round(99, output={"stdout": "no movement"}))
    second = budget.prepare(messages)
    assert not budget.did_compact
    assert second[:len(first)] == first
    assert second[1] == checkpoint
    assert set((tmp_path / "context_history").glob("history_*.json")) == archives_before


def test_latest_complete_round_survives_above_soft_compaction_target(tmp_path):
    budget = ContextBudget(tmp_path, tmp_path, max_chars=8000, keep_rounds=4, tool_max_chars=3000)
    messages = [{"role": "user", "content": "fixed prompt " * 100}]
    for index in range(8):
        messages.extend(_round(index, output={"stdout": "old " * 350}))
    # Two tool responses in one reply must remain atomic; they fit the hard cap,
    # while the checkpoint plus this latest group exceeds the 75% target.
    latest = _round(99, output={"stdout": "recent " * 300}, calls=2)
    messages.extend(latest)
    view = budget.prepare(messages)
    assert budget.did_compact
    assert 6000 < text_chars(view) <= 8000
    assert view[-len(latest):] == latest
    _valid_protocol(view)


def test_newly_requested_guide_is_not_evicted_for_growth_headroom(tmp_path):
    budget = ContextBudget(tmp_path, tmp_path, max_chars=8000, keep_rounds=4)
    messages = [{"role": "user", "content": "task"}]
    for index in range(6):
        messages.extend(_round(index))
    guide = _round(7, output={"skills": [{
        "id": "grasp", "status": "loaded", "content": "critical safety rule " * 230,
    }]})
    guide[0]["tool_calls"][0]["function"] = {"name": "read_skill", "arguments": '{"names":["grasp"]}'}
    messages.extend(guide)
    view = budget.prepare(messages)
    assert budget.did_compact
    assert view[-2:] == guide
    assert text_chars(view) <= 8000
    _valid_protocol(view)


def test_large_plan_checkpoint_keeps_current_and_failed_milestones(tmp_path):
    harness = tmp_path / "harness"
    harness.mkdir()
    active = {
        "name": "seat", "status": "blocked", "target": "seat the held bowl",
        "last_note": "holding=None; do not release until new observation verifies seating",
    }
    milestones = [active] + [
        {"name": f"done-{i}", "status": "confirmed", "target": "old target " * 90,
         "last_note": "historical observation " * 60} for i in range(25)
    ]
    (harness / "plan.json").write_text(json.dumps({
        "goal": "complete the stack", "next": "seat", "milestones": milestones,
    }))
    (harness / "memory.json").write_text(json.dumps({"failures": ["old failure " * 80] * 15}))
    budget = ContextBudget(tmp_path, tmp_path, max_chars=7500, keep_rounds=1)
    messages = [{"role": "user", "content": "fixed prompt " * 100}]
    for i in range(12):
        messages.extend(_round(i))
    view = budget.prepare(messages)
    checkpoint = json.loads(view[1]["content"])
    state = checkpoint["state_at_checkpoint"]
    assert state["current_milestone"]["name"] == "seat"
    assert state["current_milestone"]["status"] == "blocked"
    assert "holding=None" in state["current_milestone"]["last_note"]
    assert state["unresolved_failed_blocked"]["seat"]["status"] == "blocked"
    assert text_chars(view) <= 7500


def test_oversized_latest_group_fails_closed_instead_of_hiding_its_first_failure(tmp_path):
    budget = ContextBudget(tmp_path, tmp_path, max_chars=8000, keep_rounds=1, tool_max_chars=3000)
    latest = _round(1, calls=5, output={"stdout": "read-only result " * 170})
    latest[1]["content"] = json.dumps({
        "error": "observation_required", "partial": True,
        "action_boundary": {"code": "observation_required", "observation_ready": False},
        "stdout": "movement status " * 170,
    })
    messages = [{"role": "user", "content": "task"}, *latest]
    with pytest.raises(ValueError, match="Latest complete assistant/tool round") as error:
        budget.prepare(messages)
    assert budget.last_metrics["stop_reason"] == "latest_round_exceeds_context_budget"
    archive = budget.last_metrics["archive_ref"]
    assert archive in str(error.value)
    assert "Stop before another model request or robot action" in str(error.value)
    assert _read_archive(tmp_path, archive) == messages


def test_compact_guides_are_not_truncated_at_python_output_limit(tmp_path):
    budget = ContextBudget(tmp_path, tmp_path, tool_max_chars=600)
    content = json.dumps({"skills": [{"id": "grasp", "status": "loaded", "content": "safety rule " * 500}]})
    messages = [{"role": "user", "content": "task"}, *_round(1)]
    messages[-2]["tool_calls"][0]["function"] = {"name": "read_skill", "arguments": '{"names":["grasp"]}'}
    messages[-1]["content"] = content
    result = budget.prepare(messages)
    assert result[-1]["content"] == content
    assert not budget.invalidated_skills


def test_impossibly_large_guide_is_archived_whole_and_invalidates_delivery(tmp_path):
    budget = ContextBudget(tmp_path, tmp_path, max_chars=8000)
    messages = [{"role": "user", "content": "task"}, *_round(1)]
    messages[-1]["content"] = json.dumps({"skills": [{
        "id": "recovery", "status": "loaded", "content": "critical rule " * 3000,
    }]})
    view = budget.prepare(messages)
    result = json.loads(view[-1]["content"])
    assert budget.invalidated_skills
    assert result["skills"][0]["status"] == "not_in_context"
    assert "content" not in result["skills"][0]
    assert _read_archive(tmp_path, result["archive_ref"]) == messages[-1]
    budget.prepare(messages)
    assert not budget.invalidated_skills, "a request retry must not repeatedly invalidate skill delivery"


def test_enormous_historical_code_is_archived_not_executed_or_split(tmp_path):
    code = "a = '" + "q" * 50000 + "'\nprint(a)"
    budget = ContextBudget(tmp_path, tmp_path, max_chars=8000, tool_max_chars=1200)
    messages = [{"role": "user", "content": "task"}, *_round(1, code=code, output={"stdout": "done"})]
    source = deepcopy(messages)
    view = budget.prepare(messages)
    _valid_protocol(view)
    assert text_chars(view) <= 8000
    historical = json.loads(view[1]["tool_calls"][0]["function"]["arguments"])["code"]
    assert "Historical code omitted" in historical
    assert messages == source
    assert list((tmp_path / "context_history").glob("message_*.json"))


def test_archives_chunk_large_unicode_without_losing_original_output(tmp_path):
    budget = ContextBudget(tmp_path, tmp_path)
    output = {"stdout": "机器人状态" * 100000}
    messages = [{"role": "user", "content": "task"}, *_round(1, output=output)]
    view = budget.prepare(messages)
    result = json.loads(view[-1]["content"])
    assert _read_archive(tmp_path, result["archive_ref"]) == messages[-1]
    assert all(p.stat().st_size <= 1024 * 1024 for p in (tmp_path / "context_history").iterdir())


def test_missing_malformed_or_oversized_workspace_sources_are_not_fabricated(tmp_path):
    harness = tmp_path / "harness"
    harness.mkdir()
    (harness / "plan.json").write_text('{"milestones": null, "next": "inspect"}')
    (harness / "memory.json").write_text("invalid JSON")
    (harness / "ledger.json").write_text("x" * (1024 * 1024 + 1))
    budget = ContextBudget(tmp_path, tmp_path, max_chars=7000, keep_rounds=1)
    messages = [{"role": "user", "content": "task"}]
    for i in range(10):
        messages.extend(_round(i))
    view = budget.prepare(messages)
    checkpoint = json.loads(view[1]["content"])
    assert checkpoint["state_at_checkpoint"]["plan"]["next"] == "inspect"
    assert checkpoint["state_at_checkpoint"]["memory"]["unavailable"] is True
    assert text_chars(view) <= 7000


def test_archive_symlink_is_refused_before_external_write(tmp_path):
    workspace = tmp_path / "workspace"
    external = tmp_path / "outside"
    workspace.mkdir()
    external.mkdir()
    try:
        (workspace / "context_history").symlink_to(external, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable on this host")
    budget = ContextBudget(workspace, workspace)
    with pytest.raises(ValueError, match="symlink"):
        budget.prepare([{"role": "user", "content": "task"}, *_round(1)])
    assert list(external.iterdir()) == []


@pytest.mark.parametrize("kwargs", [{"max_chars": 0}, {"max_chars": True}, {"keep_rounds": 0}, {"tool_max_chars": 100}])
def test_invalid_budgets_fail_before_projection(tmp_path, kwargs):
    with pytest.raises(ValueError):
        ContextBudget(tmp_path, tmp_path, **kwargs)


def test_initial_rules_are_never_silently_truncated(tmp_path):
    budget = ContextBudget(tmp_path, tmp_path, max_chars=4096)
    messages = [{"role": "user", "content": "mandatory " * 400}]
    with pytest.raises(ValueError, match="initial prompt"):
        budget.prepare(messages)
    assert messages[0]["content"] == "mandatory " * 400
