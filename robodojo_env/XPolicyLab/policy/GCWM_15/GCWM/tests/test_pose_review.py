"""Face-sensitive validation on the verifier's actual current RGB sources."""

import json
from types import SimpleNamespace

import pytest

from GCWM._backend import CallRecord
from GCWM.arms import ArmToolkit
from GCWM.evidence import MilestoneRecorder
from GCWM.execution_review import parse_milestone
from GCWM.harness import seed_workspace
from GCWM.openai_runtime import run_openai_agent
from GCWM.play import _use_workspace
from GCWM.pose_review import FACE_PROMPT, pose_review

from .test_views import robot  # noqa: F401

RISK = {"step": 4, "event_id": "E7", "reason": "possible slip"}


def guard(target="Lay the part face up", risk=RISK):
    return pose_review({"target": target}, risk, 6, {"cam_head": b"live", "cam_left_wrist": None})


@pytest.mark.parametrize(
    "target",
    [
        "Lay the piece face up",
        "Keep the printed side down",
        "Face-up and resting",
        "The opening faces upward",
        "Place with the label facing downwards",
        "Part flat, recess up, aligned to the long edge.",
        "Placed flat, cavity up and centered.",
        "Resting with the latch down.",
        "图案朝上",
        "反面向下",
    ],
)
def test_face_review_narrow_trigger(target):
    assert guard(target) is not None
    assert guard(target, None) is None
    assert guard(target, dict(RISK, step=7)) is None


@pytest.mark.parametrize(
    "target",
    [
        "Place on the right side",
        "Released and upright",
        "Gripper facing down",
        "Flat and centered, parallel to y",
        "Raise the item, then release",
        "Open up the gripper",
        "Keep it flat, then lift up the wrist",
        "放到桌上",
    ],
)
def test_face_review_plain_targets_keep_ordinary_verification(target):
    assert guard(target) is None


@pytest.mark.parametrize(
    "check",
    [
        None,
        {},
        4,
        {"view": [], "feature": "indented pocket"},
        {"view": "cam_head@5", "feature": "embossed rim on top"},
        {"view": "cam_left_wrist@6", "feature": "raised rim"},
        {"view": "cam_head@6", "feature": "Face up."},
        {"view": "cam_head@6", "feature": "The object is face up."},
        {"view": "cam_head@6", "feature": "正面朝上"},
    ],
)
def test_face_approval_needs_current_delivered_frame_and_feature(check):
    raw = dict(verdict="approved", reason="Face up.", maintain=["right_open"], face_check=check)
    _, detail = parse_milestone(json.dumps(raw), pose=guard())
    assert detail["verdict"] == "insufficient_evidence"
    assert "maintain" not in detail and "face_check" not in detail


@pytest.mark.parametrize(
    "feature",
    [
        "Cannot tell which face is up.",
        "Flat outline and parallel to y.",
        "Handle points toward the robot, tines point away.",
        "The flat part is centered with the slot on its left.",
        "No logo is visible.",
        "The raised edge might be visible.",
        "I cannot tell if the printed label is visible.",
        "只能确定轮廓和朝向，无法看清凹槽。",
    ],
)
def test_planar_or_uncertain_evidence_cannot_establish_exposed_face(feature):
    raw = dict(
        verdict="approved",
        reason="Face up.",
        face_check=dict(view="cam_head@6", feature=feature),
    )
    _, detail = parse_milestone(json.dumps(raw), pose=guard())
    assert detail["verdict"] == "insufficient_evidence"
    assert "face_check" not in detail


@pytest.mark.parametrize(
    "feature",
    [
        "Asymmetric recessed pocket slopes inward.",
        "The opening exposes the interior cavity.",
        "The stamped logo is legible in the center.",
        "The edge curves upwards on the visible side.",
        "中心可见凸起的圆环。",
        "上面印刷的文字清晰可读。",
    ],
)
def test_distinctive_surface_evidence_survives_unrelated_uncertainty(feature):
    raw = dict(
        verdict="approved",
        reason="Face up. The far corner is hidden.",
        face_check=dict(view="cam_head@6", feature=feature),
    )
    _, detail = parse_milestone(json.dumps(raw), pose=guard())
    assert detail["verdict"] == "approved"
    assert detail["face_check"]["feature"] == feature
    raw["reason"] = "Cannot tell which face is up."
    _, detail = parse_milestone(json.dumps(raw), pose=guard())
    assert detail["verdict"] == "insufficient_evidence"


def test_face_review_preserves_release_distance_and_negative_verdict():
    raw = dict(
        verdict="approved",
        reason="Asymmetric bevel seen.",
        face_check={"view": "cam_head@6", "feature": "raised bevel facing viewer"},
    )
    text = json.dumps(raw)
    reason, detail = parse_milestone(text, pending_release=["left"], pose=guard())
    assert "Release" in reason and "face_check" not in detail
    measurements = SimpleNamespace(validate=lambda refs: ("missing gap", None))
    reason, detail = parse_milestone(text, distances=measurements, pose=guard())
    assert "missing gap" in reason and "face_check" not in detail
    _, detail = parse_milestone(text, pose=guard())
    assert detail["face_check"] == dict(
        step=6, camera="cam_head", event_id="E7", feature="raised bevel facing viewer"
    )
    negative = dict(verdict="not_met", reason="reverse visible", next_check="Reorient.")
    _, detail = parse_milestone(json.dumps(negative), pose=guard())
    assert detail["verdict"] == "not_met"


@pytest.mark.parametrize(
    ("case", "approved"),
    [
        ("missing", False),
        ("stale", False),
        ("uncertain", False),
        ("planar", False),
        ("valid", True),
        ("plain", True),
        ("no_disturbance", True),
    ],
)
def test_pose_approval_runtime(robot, tmp_path, monkeypatch, case, approved):  # noqa: F811
    work, run = tmp_path / "workspace", tmp_path / "run"
    seed_workspace(work)
    toolkit = ArmToolkit(robot, workspace=work, images="on-sim-step", feedback="pure")
    recorder = MilestoneRecorder(robot, work, run)
    toolkit.milestone_recorder, toolkit.image_context_provider = recorder, recorder.drain
    state = SimpleNamespace(step=1, truncated=False, arm=lambda side: SimpleNamespace(gripper=1.0))
    monkeypatch.setattr(robot, "state", lambda: state)
    monkeypatch.setattr(robot, "_latest_state", lambda: state)
    monkeypatch.setattr(robot, "_summary_dict", lambda: {"step": 1, "truncated": False})
    if case != "no_disturbance":
        memory = robot._ledger.memory
        record = CallRecord(
            1,
            "wait",
            {},
            0.0,
            0.1,
            True,
            True,
            env_steps=1,
            summary={"step": 1, "grasp_alerts": {"left": "possible slip"}},
        )
        memory.decision(record, 1, (1, "part", "hold"))
        memory.commit(record, 0)
        assert memory.pose_risk(1) and not memory.pose_risk(2)
    target = "part on table" if case == "plain" else "part face up on table"
    code = (
        "import harness\nplan=harness.Plan()\nverify=harness.Verify()\n"
        f"plan.add_milestone(target={target!r})\n"
        "verify.check(1, ok=True, evidence='face up per actor')"
    )
    actor, reviews = [], []

    def post(url, body, timeout):
        if body["model"] == "actor":
            actor.append(
                [json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"]
            )
            message = (
                {
                    "tool_calls": [
                        {
                            "id": "a",
                            "type": "function",
                            "function": {"name": "python", "arguments": json.dumps({"code": code})},
                        }
                    ]
                }
                if len(actor) == 1
                else {"content": ""}
            )
        else:
            messages = body["messages"]
            reviews.append((messages[0]["content"], json.loads(messages[-1]["content"][0]["text"])))
            verdict = dict(verdict="approved", reason="Face up.")
            if case in ("stale", "valid", "uncertain", "planar"):
                verdict["face_check"] = {
                    "view": "cam_head@0" if case == "stale" else "cam_head@1",
                    "feature": {
                        "uncertain": "Cannot tell which face is up.",
                        "planar": "Flat outline and parallel to y.",
                    }.get(case, "colored inset now visible"),
                }
            message = {"content": json.dumps(verdict)}
        return 200, {"choices": [{"message": message}]}

    with _use_workspace(work):
        import harness.events

        harness.events.bind(recorder)
        stats = run_openai_agent(
            "task",
            [],
            toolkit,
            model="actor",
            base_url="offline",
            api_key=None,
            execution_reviewer_model="reviewer",
            out_dir=run,
            transport=post,
            max_turns=3,
            budget_s=120,
            should_stop=lambda: len(actor) >= 2,
        )
    assert stats["milestone_review_requests"] == len(reviews) == 1
    prompt, context = reviews[0]
    gated = case not in ("plain", "no_disturbance")
    assert (FACE_PROMPT in prompt) == ("face_review" in context) == gated
    if gated:
        assert context["face_review"]["disturbance"] == memory.pose_risk(1)
        assert "cam_head@1" in context["face_review"]["live_views"]
    (report,) = actor[-1][0]["milestone_reviews"]
    (item,) = json.loads((work / "harness/plan.json").read_text(encoding="utf8"))["milestones"]
    assert report["verdict"] == ("approved" if approved else "insufficient_evidence")
    assert item["status"] == ("completed" if approved else "active")
    if case == "valid":
        assert item["acceptance"]["face_check"]["camera"] == "cam_head"
