"""Exercise the plan files generated in the per-episode Python workspace."""

import importlib
import json
import sys
from copy import deepcopy

import pytest

from GCWM.harness import seed_workspace
from GCWM.milestone_status import milestone_summary
from GCWM.scene_memory import SceneMemory


@pytest.fixture
def episode(tmp_path, monkeypatch):
    seed_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    def unload():
        for name in tuple(sys.modules):
            if name == "harness" or name.startswith("harness."):
                del sys.modules[name]

    unload()
    harness = importlib.import_module("harness")
    snapshots, events = [], []

    def record(kind, payload):
        events.append((kind, deepcopy(payload)))
        if kind == "milestone.accept":
            return {"verdict": "approved"}

    class RecordingScene(SceneMemory):
        def sync_plan(self, data):
            super().sync_plan(data)
            snapshots.append(deepcopy(data))

    scene = RecordingScene()
    scene.declare(["part", "base"], aliases={"piece": "part"})
    harness.events.bind(record, scene=scene)
    try:
        yield harness, snapshots, events
    finally:
        unload()


def test_bound_milestones_resolve_refs_before_registration(episode):
    harness, snapshots, _ = episode
    plan = harness.Plan()
    initial = plan.path.read_bytes()
    for refs in (None, [], ["unknown"], [("piece", "on", "unknown")]):
        with pytest.raises(ValueError):
            plan.add_milestone(target="settled", refs=refs)
    assert plan.path.read_bytes() == initial and len(snapshots) == 1
    refs = ["piece", ("part", "on", "base"), ("@left", "clear of", "part"), "@right"]
    result = plan.add_milestone(target="settled", refs=refs)
    assert result["refs"] == ["O1", ["O1", "on", "O2"], ["@left", "clear of", "O1"], "@right"]
    assert plan.show(compact=True) == [result]
    raw = json.loads(plan.path.read_text(encoding="utf-8"))
    assert snapshots[-1] == raw
    assert milestone_summary(raw["milestones"][0]) == result


def test_revising_refs_reopens_and_replaces_approval(episode):
    harness, snapshots, events = episode
    plan, verify = harness.Plan(), harness.Verify()
    plan.add_milestone(target="held", refs=[("piece", "held by", "@left")])
    verify.check(1, ok=True, evidence="observed contact")
    scene = harness.events._scene
    assert scene.archive()["goals"][1]["approved"]
    before = plan.show()
    with pytest.raises(ValueError):
        plan.revise(1, target="new", reason="changed", refs=["missing"])
    assert plan.show() == snapshots[-1] == before
    same = plan.revise(1, reason="alias", refs=[("O1", "held by", "@left")])
    assert same["changes"] == {} and same["status"] == "completed"
    change = plan.revise(1, reason="transferred", refs=[("part", "held by", "@right")])
    new = [["O1", "held by", "@right"]]
    assert change == {"id": 1, "status": "active", "changes": {"refs": new}}
    state = plan.show()
    assert state == snapshots[-1] and state["next_id"] == 1
    assert "acceptance" not in state["milestones"][0]
    assert scene.archive()["goals"][1]["refs"] == new
    assert not scene.archive()["goals"][1]["approved"]
    assert state["notes"][-1]["previous"]["refs"] == [["O1", "held by", "@left"]]
    plan.revise(1, reason="new evidence", evidence="follows hand")
    assert plan.show(compact=True)[0]["refs"] == new
    verify.check(1, ok=True, evidence="moved together")
    assert scene.archive()["goals"][1]["approved"]
    reviews = [p["milestone"]["refs"] for kind, p in events if kind == "milestone.accept"]
    assert reviews == [[["O1", "held by", "@left"]], new]


def test_bound_prerequisite_rejects_conflicting_refs(episode):
    harness, snapshots, _ = episode
    plan = harness.Plan()
    plan.add_milestone(target="secured", refs=["part"])
    first = plan.add_milestone("clear", before=1, refs=["part"])
    assert first["refs"] == ["O1"]
    assert plan.add_milestone("clear", before=1, refs=["piece"]) == first
    with pytest.raises(ValueError, match="refs"):
        plan.add_milestone("clear", before=1, refs=["base"])
    assert len(snapshots) == 3
    assert plan.show() == snapshots[-1]
    harness.Verify().check(first["id"], ok=True, evidence="path clear")
    assert snapshots[-1]["next_id"] == 1
    assert [m["status"] for m in snapshots[-1]["milestones"]] == ["completed", "active"]


def test_plan_writes_sync_verification_and_rollback(episode, tmp_path):
    harness, snapshots, _ = episode
    plan = harness.Plan(tmp_path / "harness" / "plan.json")
    verify = harness.Verify(tmp_path / "harness" / "verify.jsonl")
    plan.add_milestone(target="aligned", refs=[("piece", "over", "base")])
    verify.check_result(1, {"reached": True})
    verify.check(1, ok=True, evidence="aligned")
    plan.recheck(1, reason="moved")
    verify.check(1, ok=True, evidence="realigned")
    plan.mark(1, "active")
    plan.mark(1, "completed", note="rechecked")
    verify.check(1, ok=False, evidence="shifted")
    assert [s["milestones"][0]["status"] for s in snapshots[1:]] == [
        "pending", "active", "completed", "active", "completed", "active", "completed", "active"
    ]
    assert plan.show() == snapshots[-1]


def test_auxiliary_files_do_not_change_the_bound_plan(episode):
    harness, snapshots, events = episode
    primary = harness.Plan()
    primary.add_milestone(target="aligned", refs=["part"])
    scratch = harness.Plan("scratch.json")
    scratch.add_milestone(target="aligned", refs=["base"])
    scratch.mark(1, "completed")
    log = harness.Verify("scratch.jsonl")
    log.check(1, ok=True, evidence="trial")
    assert log.recent()[0]["evidence"] == "trial"
    motion = {"reached": True}
    harness.Verify("scratch.jsonl", _action=("move", 1, 2)).check_result(1, motion)
    assert not events and len(snapshots) == 2
    assert primary.show() == snapshots[-1]
    assert harness.Verify().check_result(1, motion)["plan_status"] == "active"
    assert primary.show() == snapshots[-1]


def test_unbinding_restores_the_legacy_summary(episode):
    harness, snapshots, _ = episode
    harness.events.bind(None)
    plan = harness.Plan()
    row = plan.add_milestone(target="aligned")
    assert set(row) == {"id", "target", "evidence", "status"}
    assert plan.show(compact=True) == [row]
    assert not snapshots
