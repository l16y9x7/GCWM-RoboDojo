"""End-state checks use the same episode workspace as the actor and reviewer."""
import json

import pytest

from GCWM.arms import ArmToolkit
from GCWM.execution_review import parse_milestone

from .test_auto_action_checks import PAIR, episode  # noqa: F401


@pytest.fixture
def run(episode):  # noqa: F811
    dispatch = episode.robot._backend.execute_tool
    raw = {f"{a}_ee_joint_state": 1. for a in ("left", "right")}
    raw.update({f"{a}_arm_joint_state": [0.] * 6 for a in ("left", "right")})
    initial = dict(raw)
    episode.raw, episode.notices, episode.reviews, episode.fields = raw, [], [], {}

    def observe(name, args):
        payload = dispatch(name, args)
        if "state" in payload:
            start = name == "view_env_state" and args.get("step") == 0
            payload["state"] = {"state": initial if start else raw}
            if start:
                payload["step"] = 0
        return payload

    def review(payload):
        mid = payload["milestone"]["id"]
        episode.reviews.append(mid)
        return {"verdict": "approved", "maintain": episode.fields.get(mid, [])}

    episode.robot._backend.execute_tool = observe
    episode.recorder.review_completion = review
    episode.recorder.review_notice = episode.notices.append
    return episode


def test_review_marks_only_explicit_final_conditions():
    def parse(**extra):
        return parse_milestone(json.dumps(dict(verdict="approved", reason="verified", **extra)))[1]

    assert parse() == parse(maintain=[]) == {"verdict": "approved"}
    assert parse(maintain=["right_home", "left_open", "right_home"]) == {
        "verdict": "approved", "maintain": ["right_home", "left_open"]
    }
    assert parse(maintain="left_open") is None
    assert parse(maintain=["unknown"]) is None


def test_wait_reopens_only_final_state_and_preserves_action_owner(run):
    run.fields = {2: ["left_open", "right_open"], 3: ["left_open"]}
    for target in ("historical release, both fully open", "A", "B", "other work"):
        run.plan.add_milestone(target=target)
    result = run.run("""
import harness
verify = harness.Verify()
for mid in (1, 2, 3):
    verify.check(mid, ok=True, evidence='photo')
""")
    assert result.ok, result.result
    run.raw["right_ee_joint_state"] = .185
    result = run.run("robo.wait(1)")
    assert result.ok, result.result
    assert run.history()[-1]["milestone_id"] == run.recorder.context()["milestone_id"] == 4
    assert run.recorder.pending_acceptance() == [2, 4]
    assert run.reviews == [1, 2, 3]
    notice, = run.notices
    assert notice["milestone_id"] == 2 and notice["step"] == 1
    assert "right" in notice["reason"] and "0.185" in notice["reason"]
    item = run.plan.show()["milestones"][1]
    assert item["recheck"]["step"] == 1 and "acceptance" not in item
    with pytest.raises(ValueError, match="fresh evidence"):
        run.plan.mark(2, "completed")
    run.raw["right_ee_joint_state"] = .999
    result = run.run("robo.wait(1)")
    assert result.ok and run.recorder.pending_acceptance() == [2, 4]
    result = run.run("verify.check(2, ok=True, evidence='fresh')")
    assert result.ok and run.recorder.pending_acceptance() == [4]
    assert run.reviews == [1, 2, 3, 2] and len(run.notices) == 1


def test_last_accepted_outcome_can_reopen_without_active_owner(run):
    run.fields = {1: ["right_open"]}
    run.plan.add_milestone(target="A")
    run.plan.mark(1, "completed", note="reviewed")
    assert run.recorder.pending_acceptance() == []
    run.raw["right_ee_joint_state"] = .4
    assert run.run(f"robo.preview_both({PAIR})").ok
    assert run.plan.show()["milestones"][0]["status"] == "completed"
    assert run.run(f"robo.move_both({PAIR})").ok
    assert run.recorder.context()["milestone_id"] == 1
    assert run.plan.show()["milestones"][0]["status"] == "active"
    assert run.recorder.pending_acceptance() == [1]
    assert run.reviews == [1]


def test_expired_end_state_does_not_claim_a_hand_in_a_shared_motion(run):
    run.fields = {1: ["left_open"]}
    run.plan.add_milestone(target="A")
    run.plan.add_milestone(target="B")
    run.plan.mark(1, "completed")
    run.plan.set_next(2)
    run.raw["left_ee_joint_state"] = .3
    result = run.run(f"robo.wait(1)\nrobo.move_both({PAIR})")
    assert result.ok and run.actions[-1] == "move_both", result.result
    assert run.notices[0]["plan_status"] == "pending"
    assert run.history()[-1]["milestone_id"] == 2
    assert run.history()[-1]["arm"] == "both"
    run.plan.mark(2, "completed")
    assert run.recorder.context()["milestone_id"] == 1
    assert run.recorder.pending_acceptance() == [1]


def test_home_uses_initial_joints_and_only_the_required_side(run):
    run.fields = {1: ["left_home"]}
    run.plan.add_milestone(target="A")
    run.raw["left_arm_joint_state"] = [.009] * 6
    assert run.run("robo.wait(1)").ok
    run.plan.mark(1, "completed", note="home")
    run.raw["right_arm_joint_state"] = [.2] * 6
    run.raw["left_ee_joint_state"] = .1
    assert run.run("robo.wait(1)").ok
    assert run.recorder.pending_acceptance() == []
    run.raw["left_arm_joint_state"] = [.012] * 6
    assert run.run("robo.wait(1)").ok
    assert run.plan.show()["milestones"][0]["status"] == "active"
    assert run.recorder.pending_acceptance() == [1]
    assert "left" in run.notices[0]["reason"]


def test_approval_cannot_override_contradictory_measured_opening(run):
    run.fields = {1: ["right_open"]}
    run.raw["right_ee_joint_state"] = .3
    run.plan.add_milestone(target="A")
    change = run.plan.mark(1, "completed", note="claimed")
    assert change["acceptance"]["verdict"] == "not_met"
    assert run.recorder.pending_acceptance() == [1]


@pytest.mark.parametrize("opening,accepted", [(.97, True), (.969, False)])
def test_finish_rechecks_opening_after_physics_settles(run, opening, accepted):
    run.fields = {1: ["left_open", "right_open"]}
    run.plan.add_milestone(target="A")
    run.plan.mark(1, "completed")
    run.raw["left_ee_joint_state"] = opening
    tools = ArmToolkit(run.robot, workspace=run.recorder.workspace, images=False, feedback="pure")
    tools.milestone_recorder = run.recorder
    result = tools.execute_tool("finish", {"status": "success", "summary": "complete"})
    assert "final_hold" in result.result, result.result
    assert (tools.finish is not None) is accepted
    assert result.result.get("pending_milestones", []) == ([] if accepted else [1])
    assert run.reviews == [1]


def test_explicit_recheck_clears_the_previous_requirement(run):
    run.fields = {1: ["right_open"]}
    run.plan.add_milestone(target="A")
    run.plan.mark(1, "completed")
    run.plan.recheck(1, reason="work changed")
    run.fields.clear()
    assert run.run("import harness\nharness.Verify().check(1, ok=True, evidence='fresh')").ok
    run.raw["right_ee_joint_state"] = .3
    assert run.run("robo.wait(1)").ok
    assert run.notices == [] and run.recorder.pending_acceptance() == []
