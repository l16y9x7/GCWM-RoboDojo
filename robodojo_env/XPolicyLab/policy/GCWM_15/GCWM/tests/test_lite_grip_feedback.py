"""A read-only pinch, partial image support and actual motion remain distinct."""
from types import SimpleNamespace as NS

import pytest

from GCWM.arms import ArmToolkit
from GCWM.lite_feedback import action_note, earlier_review, post_close_status

from . import test_lift_flow, test_scene_memory
from .test_lite_grasp_phase import _setup

robot = test_scene_memory.robot


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("condition,status", [
    ("", "possible_lag"),
    ("follows", "motion_consistent"),
    ("untextured", "insufficient_evidence"),
    ("missing", "not_checked"),
    ("static", "insufficient_evidence"),
    ("far_hidden", "insufficient_evidence"),
    ("stale", "not_checked"),
])
def test_follow_is_distinct_from_grip_and_motion(robot, tmp_path, arm, condition, status):
    robot._lite_mode = True
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images=False, feedback="pure")
    motion = test_lift_flow._replay(robot, arm, condition)
    info = motion.summary["lift_follow"][arm]
    assert info["status"] == status
    assert (info["close_step"], info["lift_step"]) == (1, 2)
    result = tools._feedback((0, 0), {}).result
    assert result["motion"]["reached"] and "motion_pause" not in result
    assert result["lift_follow"][arm] == info
    assert ("lift_observation" in result) == (status == "possible_lag")
    assert ("decision" in result) == (status == "possible_lag")
    assert robot._ledger.motion_pause is None
    if status == "possible_lag":
        assert arm + "=dict(hold=True)" in result["decision"]["next"]
        assert "ready flag" not in result["decision"]["next"]


@pytest.mark.parametrize("arm", ["left", "right"])
def test_pinch_review_scoped_to_this_cell_and_endpoint(arm, tmp_path):
    bot, env, marks = _setup(tmp_path, arm)
    assert bot.grasp_check(arm, **marks())["ready"]
    bot.set_gripper(arm, bot.CLOSE)
    ledger = bot._ledger
    ledger.set_context(cell=1)
    before = env.step_count
    normal = bot.grasp_check(arm)
    assert not normal["ready"] and normal["ready_scope"] == "close_only"
    assert not normal["review_first"] and normal["phase"] == "closure_stop"
    assert not ledger.pinch_reviews
    warn = bot.grasp_check(arm, aligned=False)
    assert warn["review_first"] and warn["phase"] == "needs_review"
    assert warn["follow_status"] == "not_checked"
    assert env.step_count == before and ledger.motion_pause is None
    assert not earlier_review(ledger.pinch_reviews, warn["step"])
    later = earlier_review(ledger.pinch_reviews, warn["step"] + 1)
    assert later["reviewed_at"] == {arm: warn["step"]}
    ledger.set_context(cell=2)
    assert not ledger.pinch_reviews


@pytest.mark.parametrize("phase", ["closure_stop", "unconfirmed", "load_declared",
                                   "needs_review", "lost", "releasing"])
def test_post_close_never_grants_carry_or_treats_every_phase_as_failure(phase):
    report = post_close_status("right", 4, phase, {"status": "motion_consistent"})
    assert report["phase"] == phase and report["status"] == "post_close"
    assert report["review_first"] == (phase in ("unconfirmed", "needs_review", "lost", "releasing"))
    assert report["ready"] is False and "carry_ready" not in report
    if phase == "lost":
        assert "empty" in report["next"]
    if phase == "needs_review":
        assert "Inspect" in report["next"]


def test_lag_requests_review_without_loss_and_zero_gap_keeps_thin_object_possible():
    report = post_close_status("left", 4, "load_declared", {"status": "possible_lag"})
    assert report["review_first"] and "both ends" in report["next"]
    result = {"motion": {"step": 4, "arms": {"left": {"gap_mm": 0.0}}}}
    note = action_note(result, NS(summary={"grasp_changes": {"left": 3}}))
    assert note["object_state"]["left"] == "possible_loss"
    assert "thin" in note["next"] and "hold=True" not in note["next"]
