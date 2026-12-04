"""Offline checks of the contract ``robodojo.play`` puts at the head of the prompt."""

from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import pytest

from robodojo import play
from robodojo.arms import arm_contract


def test_the_contract_includes_planning_motion_and_image_context_rules():
    contract = arm_contract(budget_s=60, images="on-primitive")
    assert "## Module 1: Planning and Summary Pattern" in contract
    assert "## Module 2: Planning Principles" in contract
    assert "## Module 3: Motion Rules" in contract
    assert "Plan (before the first tool call" in contract
    assert "Summary (after every tool result)" in contract
    assert "Plan follows planning principles: yes / no / not applicable" in contract
    assert "from opposite sides" in contract
    # the final state comes from the task description, not from a fixed rule
    flat = " ".join(contract.split())
    assert "read the task description for the final state it requires" in flat
    assert "do not open, withdraw or home" in flat
    assert "both arms are home" not in flat and "fully open" not in flat
    assert "### Insertion" in contract
    assert "Only after alignment is confirmed" in contract
    assert "Historical checkpoints show past states" in contract
    assert "SAM3 results apply only to their labelled source images" in contract
    assert "max_context_images" not in contract
    assert "head view and both wrist views" not in contract
    assert "vertically downward orientation" not in contract


@pytest.mark.parametrize(("first", "error_code"), [
    ((403, {"code": 403, "reason": "NOT_ENOUGH_BALANCE", "message": "not enough balance"}),
     "NOT_ENOUGH_BALANCE"),
    ((429, {"error": {"type": "insufficient_quota", "message": "quota exhausted"}}),
     "insufficient_quota"),
    ((503, {"error": "temporarily unavailable"}), None),
])
@pytest.mark.parametrize("runtime", [
    "robodojo.play",
    "XPolicyLab.policy.SlimRoboHarness.runtime.play",
])
def test_provider_failure_and_planner_retry(tmp_path, monkeypatch, first, error_code, runtime):
    play = importlib.import_module(runtime)
    monkeypatch.chdir(tmp_path)
    backend = SimpleNamespace(solved=lambda: False, env_steps=lambda: 0)
    card = SimpleNamespace(task_language="stack bowls", images={})
    host = SimpleNamespace(boot=lambda *_: (None, []), make_backend=lambda _: backend,
                           dump_card=lambda *_: card)
    robot = SimpleNamespace(_reported_success=lambda: False)
    adapter = SimpleNamespace(name="test", host_module=lambda: host, robot_cls=lambda *args, **kwargs: robot)
    monkeypatch.setattr(play, "get_adapter", lambda _: adapter)
    monkeypatch.setattr(play, "build_prompt", lambda *args, **kwargs: "stack bowls")
    waits = []
    monkeypatch.setattr(play.time, "sleep", waits.append)
    success = (200, {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]})
    replies = iter([first, success])
    directory = tmp_path / "run"
    cell = SimpleNamespace(suite="test", task="stack_bowls", seed=0, cuda_device=0, max_episode_steps=10)
    result = play.play_episode(
        cell, directory, model="test", base_url="http://unused", budget_s=30,
        openai_options={"transport": lambda *_: next(replies), "nudges": 0, "retries": 0,
                        "sleep": lambda _: pytest.fail("unexpected transport retry")},
    )
    events = [json.loads(line) for line in (directory / "openai_events.jsonl").read_text().splitlines()]
    requests = [row for row in events if row["type"] == "request"]
    assert json.loads((directory / requests[0]["model_io"] / "response.json").read_text()) == first[1]
    if error_code:
        assert (result["status"], result["planner_attempts"], len(requests)) == ("planner_error", 1, 1)
        assert result["error"] == {"type": "provider_error", "code": error_code, "http_status": first[0],
                                   "message": result["reason"], "retryable": False}
        assert not waits
    else:
        assert result["status"] == "completed" and result["error"] is None
        assert [row["model_io"] for row in requests] == [
            "model_io/request_0001/attempt_01", "model_io/request_0002/attempt_01",
        ]
        assert waits == [15]
