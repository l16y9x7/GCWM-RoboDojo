from __future__ import annotations

import importlib
import inspect
import io
import re
import json
from unittest.mock import Mock
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from GCWM.evidence import MilestoneRecorder
from GCWM.harness import build_harness_prompt, seed_workspace


def test_prompt_example_registers_outcomes_with_harness_methods(episode_harness):
    prompt = build_harness_prompt("")
    blocks = re.findall(r"```python\n(.*?)\n```", prompt, re.S)
    assert len(blocks) == 1
    namespace = {}
    exec(blocks[0], namespace)
    state = namespace["plan"].show()
    milestones = state["milestones"]
    assert state["goal"] and milestones
    shown = json.loads(re.search(r"```json\n(.*?)\n```", prompt, re.S).group(1))
    fields = ("id", "name", "target", "evidence", "status")
    assert [{key: item[key] for key in fields} for item in milestones] == shown
    assert [item["id"] for item in milestones] == list(range(1, len(milestones) + 1))
    assert all(item["target"] and item["evidence"] and item["critical"] for item in milestones)
    assert all(item["status"] in {"pending", "active"} for item in milestones)
    assert state["next_id"] == milestones[0]["id"]
    assert isinstance(namespace["verify"], episode_harness.Verify)


def test_prompt_shows_parallel_milestones_and_independent_completion(episode_harness):
    prompt = build_harness_prompt("")
    blocks = re.findall(r"```json\n(.*?)\n```", prompt, re.S)
    plan, summary = [json.loads(block) for block in blocks]
    assert [item["id"] for item in plan] == [1, 2, 3]
    assert [item["status"] for item in plan] == ["active", "active", "pending"]
    assert summary == [{"id": 1, "status": "completed"}]
    assert "only changed milestones" in prompt
    assert all(m["name"] not in {"survey", "verify"} for m in plan)
    assert all("target" in m and "evidence" in m for m in plan)
    assert "observation=" not in prompt

    tracker = episode_harness.Plan()
    for item in plan:
        tracker.add_milestone(item["name"], target=item["target"], evidence=item["evidence"], status=item["status"])
    tracker.set_next(2)
    episode_harness.Verify().check(1, ok=True, evidence="A stayed on its support after release")
    progress = tracker.show()
    assert progress["next_id"] == 2
    changes = [{"id": new["id"], "status": new["status"]} for old, new in zip(plan, progress["milestones"])
               if old["status"] != new["status"]]
    assert changes == summary


@pytest.fixture
def episode_harness(tmp_path, monkeypatch):
    seed_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in tuple(sys.modules):
        if name == "harness" or name.startswith("harness."):
            del sys.modules[name]
    harness = importlib.import_module("harness")
    importlib.import_module("harness.events").bind(
        lambda kind, payload: {"verdict": "approved", "reason": "observed"} if kind == "milestone.accept" else None
    )
    yield harness
    for name in tuple(sys.modules):
        if name == "harness" or name.startswith("harness."):
            del sys.modules[name]


def test_workspace_harness_emits_only_explicit_checkpoint_events(tmp_path, episode_harness):
    harness = episode_harness
    events = []
    importlib.import_module("harness.events").bind(
        lambda kind, payload: {"verdict": "approved", "reason": "observed"} if kind == "milestone.accept"
        else events.append((kind, payload)) or {"checkpoint_id": "c1"}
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


def test_paired_motion_is_attributed_to_the_selected_milestone_arm(episode_harness):
    plan, verify = episode_harness.Plan(), episode_harness.Verify()
    for name in ("left placement", "right placement", "shared handoff"):
        plan.add_milestone(name)
    events = []
    importlib.import_module("harness.events").bind(lambda kind, payload: events.append(kind))
    # Both TCPs reached tolerance, but only the left arm hit an obstruction.
    pair = SimpleNamespace(
        left=SimpleNamespace(arm="left", reached=True, blocked=True, truncated=True),
        right=SimpleNamespace(arm="right", reached=True, blocked=False, truncated=True),
        reached=False, blocked=True, reason="left arm stopped short", steps_used=19,
    )
    assert verify.check_result(1, pair)["status"] == "needs_arm"
    assert verify.recent() == [] and plan.show()["milestones"][0]["status"] == "pending"
    left = verify.check_result(1, pair, arm="left")
    right = verify.check_result(2, pair, arm="right")
    assert (left["arm"], left["status"], left["ok"]) == ("left", "failed", False)
    assert (right["arm"], right["status"], right["ok"]) == ("right", "passed", True)
    assert left["plan_status"] == right["plan_status"] == "active"
    assert events == ["verify.check"]
    assert verify.check_result(3, pair, arm="both")["status"] == "failed"

    held = {"left": None, "right": {"holding": True, "opening": 0.45}, "reached": True}
    assert verify.check_result(1, held, arm="left")["status"] == "not_executed"
    grip = verify.check_result(2, held)
    assert grip["arm"] == "right" and grip["ok"] is None
    refused = dict(left=None, right=None, reached=False, blocked=True, steps_used=0)
    assert verify.check_result(2, refused, arm="right")["ok"] is None
    assert verify.check_result(3, refused, arm="both")["status"] == "failed"
    assert [event for event in events if event == "milestone.accept"] == []


def test_critical_milestone_paths_fail_closed_and_revisions_need_review(episode_harness):
    plan, verify = episode_harness.Plan(), episode_harness.Verify()
    events = importlib.import_module("harness.events")
    events.bind(None)
    with pytest.raises(ValueError, match="Register"):
        plan.add_milestone("secured", status="confirmed")
    plan.add_milestone("secured", target="secure")
    assert plan.mark(1, "confirmed")["status"] == "active"
    assert verify.check(1, ok=True, evidence="claimed secure")["ok"] is None
    plan.add_milestone("inspect edge", critical=False)
    assert plan.mark(2, "completed")["status"] == "completed"

    calls = []
    def review(kind, payload):
        if kind == "milestone.accept":
            calls.append(payload["milestone"]["target"])
            return {"verdict": "approved", "reason": "edge visible"}
    events.bind(review)
    assert verify.check(1, ok=True, evidence="edge visible")["ok"] is True
    assert plan.mark(1, "completed")["status"] == "completed"
    plan.revise(1, target="both edges secure", reason="second edge became visible")
    assert plan.show()["milestones"][0]["status"] == "active"
    plan.mark(1, "completed")
    assert calls == ["secure", "both edges secure"]


def test_disturbance_reopens_only_affected_outcomes_until_rechecked(tmp_path, episode_harness):
    robot = Mock()
    robot.state.return_value.step = 12
    recorder = MilestoneRecorder(robot, tmp_path, tmp_path / "result")
    reviewer = Mock(return_value={"verdict": "approved"})
    recorder.review_completion = reviewer
    importlib.import_module("harness.events").bind(recorder)
    plan, verify = episode_harness.Plan(), episode_harness.Verify()
    for name, critical in (("first", True), ("second", True), ("support", False)):
        mid = plan.add_milestone(name, target=name, evidence="visible", critical=critical)["id"]
        verify.check(mid, ok=True, evidence="stable on release")
    assert recorder.pending_acceptance() == []
    assert reviewer.call_count == 2

    robot.state.return_value.step = 17
    with pytest.raises(KeyError):
        plan.recheck([1, 99], reason="contact")
    assert recorder.pending_acceptance() == []
    previous_checks = verify.recent()
    assert plan.recheck([1, 3, 1], reason="support shifted") == {"reopened": [1, 3]}
    assert verify.recent() == previous_checks
    assert recorder.pending_acceptance() == [1, 3]
    assert plan.show()["notes"][-1] == {"recheck_ids": [1, 3], "reason": "support shifted", "step": 17}
    assert plan.show()["milestones"][1]["status"] == "completed"
    with pytest.raises(ValueError, match="fresh evidence"):
        plan.mark(1, "completed", note="previous approval")
    reviewer.return_value = {"verdict": "insufficient_evidence"}
    verify.check(1, ok=True, evidence="stable on release")
    assert reviewer.call_count == 3
    assert reviewer.call_args.args[0]["milestone"]["recheck"] == {"reason": "support shifted", "step": 17}
    assert recorder.pending_acceptance() == [1, 3]
    reviewer.return_value = {"verdict": "approved"}
    verify.check(1, ok=True, evidence="new side view shows the part still seated")
    assert recorder.pending_acceptance() == [3]
    verify.check(3, ok=True, evidence="support still aligned in the current view")
    assert reviewer.call_count == 4
    assert recorder.pending_acceptance() == []


def test_insert_prerequisite_and_resume_original_outcome(episode_harness):
    plan, verify = episode_harness.Plan(), episode_harness.Verify()
    plan.add_milestone("independent outcome")
    goal = plan.add_milestone("part secured", evidence="part moves with gripper")["id"]
    plan.set_next(goal)
    verify.check(goal, ok=True, evidence="part held")
    verify.check(goal, ok=False, evidence="part slipped")
    recovery = plan.add_milestone("part accessible", before=goal)
    assert recovery["status"] == "active"
    assert plan.add_milestone("part accessible", before=goal) == recovery
    assert [m["id"] for m in plan.show()["milestones"]] == [1, recovery["id"], goal]
    extra = plan.add_milestone("route clear", before=recovery["id"])
    assert episode_harness.Plan().show()["next_id"] == extra["id"]
    verify.check(extra["id"], ok=True, evidence="route clear")
    assert plan.show()["next_id"] == recovery["id"]
    verify.check(recovery["id"], ok=True, evidence="part accessible")
    state = plan.show()
    assert state["next_id"] == goal
    assert state["milestones"][-1]["status"] == "active"
    assert state["milestones"][-1]["evidence"] == "part moves with gripper"
    assert state["milestones"][0]["status"] == "pending"
    verify.check(goal, ok=True, evidence="part held again")
    assert plan.show()["next_id"] == 1


def test_revise_keeps_id_and_requires_fresh_evidence_for_changed_target(episode_harness):
    plan, verify = episode_harness.Plan(), episode_harness.Verify()
    plan.set_goal("deliver the part")
    original = plan.add_milestone("secure part", target="part held", evidence="lift observed")["id"]
    verify.check(original, ok=True, evidence="part lifted")
    assert plan.revise(original, name="pickup", reason="clarify label")["status"] == "completed"
    fields = {"target": "part supported in gripper", "evidence": "part follows the retreat"}
    change = plan.revise(original, reason="support moved", **fields)
    assert change == {"id": original, "status": "active", "changes": fields}
    assert plan.revise(original, reason="support moved", **fields)["changes"] == {}
    plan.revise(original, name="secure again", reason="clarify active outcome")
    state = episode_harness.Plan().show()
    assert (state["goal"], state["next_id"], state["next"]) == ("deliver the part", original, "secure again")
    assert state["notes"][1]["previous"] == {"target": "part held", "evidence": "lift observed"}
    assert len(state["notes"]) == 3
    assert verify.recent()[0]["milestone_id"] == original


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
    index = json.loads((tmp_path / "result/milestones/checks.jsonl").read_text(encoding="utf-8"))
    archive_image = Path(index["source"]["image_ref"])
    public = json.loads((harness_dir / "checkpoints.jsonl").read_text(encoding="utf-8"))
    assert public == pending[0][3]
    assert public["source"]["image_id"] == checkpoint["image_id"] == archive_image.name
    assert "image_ref" not in public["source"] and "image_ref" not in checkpoint
    assert archive_image.read_bytes() == pending[0][1]
    assert Image.open(io.BytesIO(pending[0][1])).size == (960, 528)
    assert (tmp_path / "result/milestones/checks.jsonl").is_file()
    recorder.robo._ledger = SimpleNamespace(pause_motion=Mock())
    failed = recorder("verify.check", {"record": {"milestone": "place", "arm": "left", "ok": False}})
    recorder.robo._ledger.pause_motion.assert_called_once()
    assert failed["status"] == "active"
    failed_milestone = recorder.drain()[0][3]["milestone"]
    assert failed_milestone["issue"] == "failed"
    assert failed_milestone["verification"]["arm"] == "left"


def test_milestone_image_capture_error_keeps_host_paths_in_archive(tmp_path):
    private_path = str(tmp_path / "task_l1_s0" / "frame.jpg")
    robo = Mock()
    robo.state.side_effect = OSError(private_path)
    workspace = tmp_path / "workspace"
    recorder = MilestoneRecorder(robo, workspace, tmp_path / "result")
    response = recorder("plan.mark", {"name": "inspect"})
    public = json.loads((workspace / "harness/checkpoints.jsonl").read_text(encoding="utf-8"))
    archived = json.loads((recorder.archive / "checks.jsonl").read_text(encoding="utf-8"))
    assert private_path in archived["capture_error"]
    assert response["capture_error"] == public["capture_error"]
    assert private_path not in public["capture_error"]
    assert response["image_id"] is None
