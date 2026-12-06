from __future__ import annotations

import importlib
import inspect
import io
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from GCWM.evidence import MilestoneRecorder
from GCWM.harness import build_harness_prompt, seed_workspace


def test_prompt_shows_matching_numbered_plan_and_progress_dictionaries():
    prompt = build_harness_prompt("")
    blocks = re.findall(r"```json\n(.*?)\n```", prompt, re.S)
    plan, summary = [json.loads(block) for block in blocks]
    assert [item["id"] for item in plan] == [1, 2, 3]
    assert [item["status"] for item in plan] == ["completed", "active", "pending"]
    assert [(m["id"], m["status"]) for m in plan[:2]] == [(m["id"], m["status"]) for m in summary]
    assert "only changed milestones" in prompt
    assert all(m["name"] not in {"survey", "verify"} for m in plan)
    assert all("target" in m and "evidence" in m for m in plan)
    assert all(set(m) == {"id", "status"} for m in summary)
    assert "observation=" not in prompt


def test_workspace_harness_emits_only_explicit_checkpoint_events(tmp_path, monkeypatch):
    seed_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in tuple(sys.modules):
        if name == "harness" or name.startswith("harness."):
            del sys.modules[name]
    harness = importlib.import_module("harness")
    events = []
    importlib.import_module("harness.events").bind(
        lambda kind, payload: events.append((kind, payload)) or {"checkpoint_id": "c1"}
    )

    plan = harness.Plan()
    prompt = build_harness_prompt("")
    for prefix, obj in (("plan", plan), ("verify", harness.Verify())):
        for name, method in inspect.getmembers(obj, inspect.ismethod):
            if name.startswith("_"):
                continue
            sig = inspect.signature(method)
            # The legacy keyword is accepted for replay but omitted from new prompts.
            params = [p for p in sig.parameters.values() if p.name != "observation"]
            signature = str(sig.replace(parameters=params)).replace("'", '"')
            assert f"{prefix}.{name}{signature}" in prompt
    assert plan.set_goal("move the object") == {"goal": "move the object"}
    assert plan.add_milestone("grasp", target="held", evidence="visual confirmation") == {
        "id": 1, "name": "grasp", "status": "pending"}
    assert plan.show()["milestones"][0]["id"] == 1
    assert plan.show()["milestones"][0]["status"] == "pending"
    assert events == []
    assert plan.set_next(1) == {"next": "grasp", "next_id": 1, "status": "active"}
    assert plan.show()["milestones"][0]["status"] == "active"
    progress = harness.Verify().check_result(
        "grasp", {"status": "passed", "observation": "old label"}, observation="old label"
    )
    assert "observation" not in progress and "old label" not in progress["evidence"]
    assert progress["plan_status"] == "active"
    harness.Verify().check("grasp", ok=False, evidence="not yet lifted")
    assert plan.show()["milestones"][0]["status"] == "active"
    check = harness.Verify().check(1, ok=True, evidence="object lifted with gripper",
                                   observation="old label")
    assert "observation" not in check and check["evidence"] == "object lifted with gripper"
    assert (check["milestone_id"], check["milestone"]) == (1, "grasp")
    assert plan.show()["milestones"][0]["status"] == "completed"
    for preview in (dict(feasible=False, reason="collision"), dict(feasible=True),
                    dict(preview=True, feasible=False, steps_used=0, reached=False)):
        report = harness.Verify().check_result(1, preview)
        assert report["status"] == "preview" and report["feasible"] == preview["feasible"]
        assert report["ok"] is None and report["action_ok"] is None
        assert report["plan_status"] == plan.show()["milestones"][0]["status"] == "completed"
    for reached, expected in [(True, "passed"), (False, "failed")]:
        report = harness.Verify().check_result(1, {"reached": reached})
        assert report["status"] == expected and report["plan_status"] == "completed"
        assert plan.show()["milestones"][0]["status"] == "completed"
    # Existing callers can still mark a verified milestone with the old spelling.
    plan.mark("grasp", "confirmed")

    assert [event[0] for event in events] == ["verify.check", "verify.check", "plan.mark"]
    assert events[-1][1]["status"] == "completed"
    assert (tmp_path / "harness/plan.json").is_file()
    assert events[-1][1]["milestone"]["target"] == "held"
    plan.add_milestone("lift", status="not_started")
    assert plan.show()["milestones"][1]["status"] == "pending"
    failure = harness.Verify().check_result("lift", {"blocked": True})
    assert failure["status"] == "failed" and failure["plan_status"] == "active"
    assert events[-1][0] == "verify.check" and events[-1][1]["record"]["ok"] is False
    assert plan.show()["milestones"][1]["status"] == "active"
    plan.add_milestone("lift", target="a separate lift")
    assert plan.set_next(3)["next_id"] == 3
    uncertain = SimpleNamespace(holding=None, opening=0)
    for action in (uncertain, SimpleNamespace(left=uncertain, right=None, reached=True)):
        report = harness.Verify().check_result(3, action)
        assert report["status"] == "needs_verification" and report["ok"] is None
    refused = harness.Verify().check_result(3, dict(preview=False, feasible=False, steps_used=0))
    assert refused["status"] == "failed"
    moved = harness.Verify().check_result(3, dict(reached=True))
    assert moved["status"] == "passed" and moved["plan_status"] == "active"
    plan.mark(3, "completed")
    assert events[-1][1]["milestone"]["id"] == 3
    assert [m["status"] for m in plan.show()["milestones"]] == ["completed", "active", "completed"]
    assert harness.Verify().check_result(2, {"status": "passed"})["milestone_id"] == 2
    harness.Verify().check(2, ok=True, evidence="stable")
    assert plan.show()["next_id"] is None
    harness.Verify().check(1, ok=False, evidence="visibly displaced")
    assert plan.show()["next_id"] == 1 and plan.show()["milestones"][0]["status"] == "active"
    with pytest.raises(KeyError, match="repeat only the check"):
        harness.Verify().check_result("lift move", {"status": "passed"})
    for name in tuple(sys.modules):
        if name == "harness" or name.startswith("harness."):
            del sys.modules[name]


def test_milestone_recorder_uses_only_available_views_at_exact_step(tmp_path):
    workspace = tmp_path / "workspace"
    harness_dir = workspace / "harness"
    harness_dir.mkdir(parents=True)
    (harness_dir / "plan.json").write_text(
        '{"goal":"place object","milestones":[{"name":"place",'
        '"target":"on support","evidence":"stable placement",'
        '"status":"confirmed"}],"next":"place"}',
        encoding="utf-8",
    )

    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), color=(10, 20, 30)).save(buffer, format="PNG")
    png = buffer.getvalue()

    class Robot:
        def state(self):
            return SimpleNamespace(step=7)

        def artifact(self, name, *, step=-1):
            assert step == 7
            if name == "cam_right_wrist.png":
                raise FileNotFoundError(name)
            return png

    recorder = MilestoneRecorder(Robot(), workspace, tmp_path / "result")
    assert recorder.context()["milestone_target"] == "on support"
    checkpoint = recorder(
        "plan.mark",
        {
            "plan": recorder._plan(),
            "milestone": recorder._plan()["milestones"][0],
            "name": "place",
            "status": "confirmed",
        },
    )
    pending = recorder.drain()

    assert checkpoint["native_step"] == 7
    assert checkpoint["milestone_id"] == 1
    assert checkpoint["status"] == "completed"
    assert pending[0][2] == "overview"
    assert pending[0][3]["source"]["cameras"] == ["cam_head", "cam_left_wrist"]
    assert pending[0][3]["milestone"]["name"] == "place"
    assert Path(checkpoint["image_ref"]).read_bytes() == pending[0][1]
    assert Image.open(io.BytesIO(pending[0][1])).size == (960, 528)
    assert (tmp_path / "result/milestones/checks.jsonl").is_file()
    failed = recorder("verify.check", {"record": {"milestone": "place", "ok": False}})
    assert failed["status"] == "active"
    assert recorder.drain()[0][3]["milestone"]["issue"] == "failed"
