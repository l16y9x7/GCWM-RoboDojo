"""Milestone images are captured synchronously, with truthful SAM provenance."""

from __future__ import annotations

import importlib
import importlib.util
import io
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from XPolicyLab.policy.SlimRoboHarness.runtime._backend import Ledger
from XPolicyLab.policy.SlimRoboHarness.runtime.arms import ArmToolkit
from XPolicyLab.policy.SlimRoboHarness.runtime.hosts.perception_evidence import image_fingerprint

PACKAGE = Path(__file__).resolve().parents[1] / "robodojo_env/XPolicyLab/policy/SlimRoboHarness"


def _load_policy(monkeypatch):
    name = "_milestone_policy_test"
    package = ModuleType(name)
    package.__path__ = [str(PACKAGE)]
    monkeypatch.setitem(sys.modules, name, package)
    modules = {}
    for child in ("evidence", "harness", "play"):
        spec = importlib.util.spec_from_file_location(f"{name}.{child}", PACKAGE / f"{child}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        modules[child] = module
    return SimpleNamespace(**modules)


def _png(color):
    stream = io.BytesIO()
    Image.new("RGB", (3, 2), color).save(stream, format="PNG")
    return stream.getvalue()


class Robot:
    IMAGE_ARTIFACTS = {("cam_head", "high"): "cam_head.png"}
    ON_MOTION_IMAGES = ("cam_head.png",)

    def __init__(self):
        self.step = 0
        self.frames = {index: _png((index * 20, 40, 80)) for index in range(8)}
        self._ledger = Ledger()
        self.perceptions = []
        self.artifact_calls = []
        self.fail_capture = False
        self._backend = SimpleNamespace(
            env_steps=lambda: self.step,
            perception_records=lambda: deepcopy(self.perceptions),
        )

    def state(self):
        return SimpleNamespace(step=self.step)

    def move(self):
        record = self._ledger.open("move_pose", {}, stateful=True)
        self.step += 1
        record.ok = True
        record.summary = {"step": self.step}
        self._ledger.commit(record)

    def artifact(self, name, *, step=-1):
        self.artifact_calls.append((name, step))
        if self.fail_capture:
            raise OSError("head image missing")
        return self.frames[self.step if step == -1 else step]

    def _take_show_requests(self):
        return []

    def _reported_success(self):
        return False


@pytest.fixture
def policy_modules(monkeypatch):
    saved_path = list(sys.path)
    for name in tuple(sys.modules):
        if name in {"harness", "primitives"} or name.startswith(("harness.", "primitives.")):
            monkeypatch.delitem(sys.modules, name)
    modules = _load_policy(monkeypatch)
    yield modules
    for name in tuple(sys.modules):
        if name in {"harness", "primitives"} or name.startswith(("harness.", "primitives.")):
            sys.modules.pop(name, None)
    sys.path[:] = saved_path


@pytest.fixture
def episode(policy_modules, monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    policy_modules.harness.seed_workspace(workspace)
    policy_modules.harness.expose_seeded_packages(workspace)
    monkeypatch.chdir(workspace)
    harness = importlib.import_module("harness")
    events = importlib.import_module("harness.events")
    robo = Robot()
    recorder = policy_modules.evidence.MilestoneRecorder(robo, workspace, tmp_path / "run")
    events.bind(recorder)
    arm = ArmToolkit(robo, workspace=workspace, images="none", feedback="pure")
    arm.image_context_provider = recorder.drain
    yield SimpleNamespace(robo=robo, recorder=recorder, arm=arm, harness=harness,
                          events=events, workspace=workspace)
    events.bind(None)
    policy_modules.harness.release_seeded_packages(workspace)


def test_two_milestones_in_one_cell_capture_their_own_motion_step(episode):
    result = episode.arm.execute_tool("python", {"code": """
import harness
plan = harness.Plan()
plan.set_goal("put the bowl on its target")
plan.add_milestone("pick", target="bowl held")
plan.add_milestone("place", target="bowl over target")
verify = harness.Verify()
robo.move()
first = verify.check("pick", ok=True, evidence="held", observation="bowl lifted")
robo.move()
second = plan.mark("place", "blocked", note="target occupied")
robo.move()
"""})

    assert "exception" not in result.result
    assert "image_context_error" not in result.result
    assert result.image_cameras == ["cam_head", "cam_head"]
    assert result.images == [episode.robo.frames[1], episode.robo.frames[2]]
    first, second = result.image_contexts
    assert first["source"]["native_step"] == 1
    assert first["milestone"]["name"] == "pick"
    assert first["milestone"]["goal"] == "put the bowl on its target"
    assert first["milestone"]["target"] == "bowl held"
    assert first["milestone"]["verification"]["observation"] == "bowl lifted"
    assert first["milestone"]["source"] == "policy_self_check"
    assert second["source"]["native_step"] == 2
    assert second["milestone"]["status"] == "blocked"
    assert second["milestone"]["note"] == "target occupied"
    assert first["checkpoint_id"] != second["checkpoint_id"]
    assert episode.robo.artifact_calls == [("cam_head.png", 1), ("cam_head.png", 2)]
    assert episode.robo.step == 3
    assert episode.recorder.drain() == []
    for checkpoint in result.image_contexts:
        assert Path(checkpoint["source"]["image_ref"]).is_file()
        assert checkpoint["sam3_status"] == "not_run"
    archived = (episode.recorder.archive / "checks.jsonl").read_text(encoding="utf-8")
    mirrored = (episode.workspace / "harness/checkpoints.jsonl").read_text(encoding="utf-8")
    assert archived == mirrored
    assert [json.loads(line) for line in archived.splitlines()] == result.image_contexts


def test_progress_does_not_capture_and_mark_keeps_verification_source(episode):
    plan = episode.harness.Plan()
    plan.add_milestone("pick", target="held")
    plan.mark("pick", "in_progress")
    assert episode.recorder.drain() == []
    verified = episode.harness.Verify().check("pick", ok=False, evidence="slipped")
    episode.robo.move()
    marked = plan.mark("pick", "blocked", note="retry required")
    earlier, latest = episode.recorder.drain()
    assert earlier[3]["milestone"]["status"] == "failed"
    assert marked["checkpoint"]["checkpoint_id"] == latest[3]["checkpoint_id"]
    verification = latest[3]["milestone"]["verification"]
    assert verification["checkpoint_id"] == verified["checkpoint"]["checkpoint_id"]
    assert verification["native_step"] == 0
    assert latest[3]["source"]["native_step"] == 1
    assert verification["ok"] is False


@pytest.mark.parametrize("reported_target", [0.0, 0.25])
def test_command_target_grasp_stays_pending_until_visual_verdict(episode, reported_target):
    """Real seeded primitive -> Verify -> Plan -> image recorder, with synthetic feedback."""
    commands = []
    episode.robo.CLOSE = "close"

    def set_gripper(arm, command):
        commands.append((arm, command))
        episode.robo.move()
        return SimpleNamespace(
            opening=reported_target, holding=None, width_m=None,
            feedback_source="command_target", grasp_status="unknown",
        )

    episode.robo.set_gripper = set_gripper
    result = episode.arm.execute_tool("python", {"code": """
import harness, primitives
plan = harness.Plan()
plan.add_milestone("grasp", target="object held")
sk = primitives.bind(robo)
grip = sk.close("right")
progress = harness.Verify().check_result("grasp", grip)
plan.mark("grasp", progress["plan_status"], note=progress["evidence"])
"""})
    assert "exception" not in result.result
    assert result.image_contexts == []
    assert episode.robo.artifact_calls == []
    assert commands == [("right", "close")]
    row = episode.harness.Verify().recent()[-1]
    assert row["ok"] is None
    assert row["action_ok"] is True
    assert row["status"] == "needs_verification"
    assert row["error"] is None
    assert row["plan_status"] == "in_progress"
    assert "checkpoint" not in row
    assert episode.harness.Plan().show()["milestones"][0]["status"] == "in_progress"
    assert episode.harness.Memory().show()["failures"] == []

    # A later explicit visual verdict creates the milestone image at that step.
    record = episode.harness.Verify().check(
        "grasp", ok=True, evidence="synthetic visual confirmation", observation="object follows fingers",
    )
    captured = episode.recorder.drain()
    assert len(captured) == 1
    checkpoint = captured[0][3]
    assert checkpoint["milestone"]["name"] == "grasp"
    assert checkpoint["milestone"]["status"] == "confirmed"
    assert checkpoint["checkpoint_id"] == record["checkpoint"]["checkpoint_id"]
    assert checkpoint["source"]["native_step"] == 1
    assert commands == [("right", "close")]


def test_passed_primitive_does_not_confirm_milestone_but_failure_keeps_evidence(episode):
    Result = importlib.import_module("primitives.results").Result
    verify = episode.harness.Verify()
    progress = verify.check_result("grasp", Result(True, "goto", "reached pose"))
    assert progress["ok"] is True
    assert progress["plan_status"] == "in_progress"
    assert episode.recorder.drain() == []
    failure = verify.check_result("grasp", Result(False, "goto", "unreachable", error="IK failed"))
    assert failure["plan_status"] == "failed"
    assert failure["ok"] is False
    assert failure["error"] == "IK failed"
    assert episode.recorder.drain()[0][3]["milestone"]["status"] == "failed"


@pytest.mark.parametrize("unknown", [None, "unknown", "false", 0, 1])
def test_explicit_milestone_verdict_rejects_non_boolean_values(episode, unknown):
    with pytest.raises(TypeError, match="verified bool"):
        episode.harness.Verify().check("grasp", ok=unknown, evidence="not verified")
    assert episode.harness.Verify().recent() == []
    assert episode.recorder.drain() == []


def test_failed_capture_is_recorded_without_a_fake_image(episode):
    episode.robo.fail_capture = True
    record = episode.harness.Verify().check("pick", ok=False, evidence="not visible")
    assert "head image missing" in record["checkpoint"]["capture_error"]
    assert episode.recorder.drain() == []
    checkpoint = json.loads((episode.recorder.archive / "checks.jsonl").read_text())
    assert checkpoint["source"]["image_sha256"] is None
    assert "image_ref" not in checkpoint["source"]
    assert checkpoint["milestone"]["verification"]["ok"] is False
    assert not list(episode.recorder.archive.glob("*.png"))


def test_sam_association_requires_camera_frame_and_hash(episode):
    episode.robo.step = 2
    with Image.open(io.BytesIO(episode.robo.frames[2])) as image:
        current_hash = image_fingerprint(image)

    def detection(identity, camera, step, fingerprint, hint=None):
        return {
            "id": identity, "camera": camera, "native_step": step,
            "image_sha256": fingerprint, "milestone_hint": hint,
            "input_image_ref": f"perception/{identity}.png",
            "result": {"found": False, "score": 0.2},
        }

    episode.robo.perceptions = [
        detection("current", "cam_head", 2, current_hash),
        detection("wrist", "cam_right_wrist", 2, "wrist-image"),
        detection("old_identical_pixels", "cam_head", 1, current_hash, "pick"),
        detection("other", "cam_head", 1, "old-other-image", "place"),
        detection("unknown_camera", None, 2, current_hash),
    ]
    episode.harness.Verify().check("pick", ok=False, evidence="needs another measurement")
    checkpoint = episode.recorder.drain()[0][3]
    relations = {record["id"]: record["relation"] for record in checkpoint["sam3_detections"]}
    assert relations == {
        "current": "same_image", "wrist": "same_native_step_other_camera",
        "old_identical_pixels": "earlier_evidence",
    }
    assert checkpoint["sam3_status"] == "recorded"
    assert all(record["result"]["found"] is False for record in checkpoint["sam3_detections"])
    episode.robo.perceptions[0]["result"]["found"] = True
    assert checkpoint["sam3_detections"][0]["result"]["found"] is False


def test_unrelated_sam_is_not_reported_as_not_run(episode):
    episode.robo.perceptions = [{"id": "old", "camera": "cam_head", "native_step": -1,
                                "image_sha256": "old", "milestone_hint": "other"}]
    episode.harness.Verify().check("pick", ok=True, evidence="visual check")
    checkpoint = episode.recorder.drain()[0][3]
    assert checkpoint["sam3_status"] == "no_matching_evidence"
    assert checkpoint["sam3_detections"] == []


def test_context_reads_the_current_plan_and_unbind_stops_capture(episode):
    assert episode.recorder.context()["milestone_hint"] is None
    plan = episode.harness.Plan()
    plan.set_goal("stack bowls")
    plan.add_milestone("pick")
    plan.add_milestone("place")
    plan.set_next("place")
    assert episode.recorder.context() == {"milestone_hint": "place", "goal": "stack bowls"}
    episode.events.bind(None)
    result = episode.harness.Verify().check("place", ok=True, evidence="test")
    assert "checkpoint" not in result
    assert episode.recorder.drain() == []


def test_real_slim_play_binds_perception_context_and_checkpoint_images(
    policy_modules, monkeypatch, tmp_path,
):
    play = policy_modules.play
    monkeypatch.chdir(tmp_path)
    robo = Robot()
    backend = robo._backend
    backend.solved = lambda: True
    enabled = []
    configured = []
    motion_configured = []

    def configure_motion(**options):
        motion_configured.append(options)
        return {"enabled": options["enabled"], "settle_actions": 3}

    host_toolkit = SimpleNamespace(
        close=lambda: None,
        enable_perception_evidence=lambda **options: enabled.append(options),
        configure_gripper_feedback=lambda **options: configured.append(options),
        configure_motion_safety=configure_motion,
    )

    def make_backend(_toolkit):
        assert configured == [{"feedback_source": "command_target"}]
        assert motion_configured == [{"enabled": True}]
        return backend

    host = SimpleNamespace(
        boot=lambda *_args, **_kwargs: (host_toolkit, []),
        make_backend=make_backend,
        dump_card=lambda *_args: SimpleNamespace(task_language="test", images={}),
    )
    adapter = SimpleNamespace(name="robodojo_xpl_rgb", host_module=lambda: host,
                              robot_cls=lambda *_args, **_kwargs: robo)
    monkeypatch.setattr(play, "get_adapter", lambda _name: adapter)
    monkeypatch.setattr(play, "build_prompt", lambda *_args, **_kwargs: "test robot contract")
    captured = []
    bound_modules = []

    def run_agent(_prompt, _paths, toolkit, **_options):
        assert callable(toolkit.image_context_provider)
        result = toolkit.execute_tool("python", {"code": """
import harness
plan = harness.Plan()
plan.add_milestone("pick")
verify = harness.Verify()
robo.move()
verify.check("pick", ok=True, evidence="held")
"""})
        assert "exception" not in result.result
        captured.extend(result.image_contexts)
        assert enabled[0]["context_provider"]()["milestone_hint"] == "pick"
        bound_modules.append(importlib.import_module("harness.events"))
        return {"status": "completed", "returncode": 0, "errors": [], "tool_calls": {}}

    monkeypatch.setattr(play, "run_openai_agent", run_agent)
    cell = SimpleNamespace(suite="test", task="test", seed=0, cuda_device=0, max_episode_steps=10)
    result = play.play_episode(
        cell, tmp_path / "run", model="test", base_url="http://provider.test/v1",
        images="none", feedback="pure",
    )
    assert result["error"] is None
    assert result["gripper_feedback_source"] == "command_target"
    assert result["motion_safety"] == {"enabled": True, "settle_actions": 3}
    assert len(captured) == 1
    assert captured[0]["source"]["native_step"] == 1
    assert Path(result["milestone_evidence"]["index"]).is_file()
    assert bound_modules[0]._sink is None
    assert "harness.events" not in sys.modules


@pytest.mark.parametrize("gripper_supported", [False, True])
def test_slim_rejects_old_runtime_before_constructing_a_robot(
    policy_modules, monkeypatch, tmp_path, gripper_supported,
):
    play = policy_modules.play
    closed = []
    constructed = []
    host_toolkit = SimpleNamespace(close=lambda: closed.append(True))
    if gripper_supported:
        host_toolkit.configure_gripper_feedback = lambda **_kwargs: None
    host = SimpleNamespace(
        boot=lambda *_args, **_kwargs: (host_toolkit, []),
        make_backend=lambda _toolkit: constructed.append(True),
    )
    adapter = SimpleNamespace(name="robodojo_xpl_rgb", host_module=lambda: host)
    monkeypatch.setattr(play, "get_adapter", lambda _name: adapter)
    cell = SimpleNamespace(suite="test", task="test", seed=0, cuda_device=0, max_episode_steps=10)
    result = play.play_episode(cell, tmp_path / "run", model="test")
    assert result["status"] == "boot_error"
    assert "restore the matching bundled SlimRoboHarness.runtime" in result["error"]["message"]
    required = "configure_motion_safety" if gripper_supported else "configure_gripper_feedback"
    assert required in result["error"]["message"]
    assert constructed == []
    assert closed == [True]
