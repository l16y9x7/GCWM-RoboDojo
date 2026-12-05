from __future__ import annotations

import importlib
import inspect
import io
import sys
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from GCWM.evidence import MilestoneRecorder
from GCWM.harness import build_harness_prompt, seed_workspace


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
            if not name.startswith("_"):
                signature = str(inspect.signature(method)).replace("'", '"')
                assert f"{prefix}.{name}{signature}" in prompt
    plan.set_goal("move the object")
    plan.add_milestone("grasp", target="held", evidence="visual confirmation")
    plan.mark("grasp", "in_progress")
    assert events == []
    plan.set_next("grasp")
    harness.Verify().check("grasp", ok=True, evidence="object lifted with gripper")
    plan.mark("grasp", "confirmed")

    assert [event[0] for event in events] == ["verify.check", "plan.mark"]
    assert (tmp_path / "harness/plan.json").is_file()
    assert events[-1][1]["milestone"]["target"] == "held"
    for name in tuple(sys.modules):
        if name == "harness" or name.startswith("harness."):
            del sys.modules[name]


def test_milestone_recorder_captures_exact_head_step_and_archives(tmp_path):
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
            assert name == "cam_head.png"
            assert step == 7
            return png

    recorder = MilestoneRecorder(Robot(), workspace, tmp_path / "result")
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
    assert pending[0][2] == "cam_head"
    assert pending[0][3]["milestone"]["name"] == "place"
    assert Path(checkpoint["image_ref"]).read_bytes() == png
    assert (tmp_path / "result/milestones/checks.jsonl").is_file()
