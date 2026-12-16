"""The Lite actor can branch directly on a live goal result."""
import importlib
import re
from dataclasses import replace

import pytest

from GCWM.lite_prompt import ROLE
from GCWM.robodojo import DualMove, Gripper, Move
from .test_harness import episode_harness


@pytest.mark.parametrize("verdict,expected", [
    ("approved", True), ("not_met", False), ("insufficient_evidence", None), (None, None),
])
def test_live_verify_branch_uses_returned_acceptance(episode_harness, verdict, expected):
    plan, verify = episode_harness.Plan(), episode_harness.Verify()
    first = plan.add_milestone(target="Gap inside tolerance")["id"]
    second = plan.add_milestone(target="Return home")["id"]
    plan.set_next(first)
    def review(kind, payload):
        if kind == "milestone.accept" and verdict:
            return dict(verdict=verdict, source="policy_self_check",
                        reason="check clearance", next_check="measure after release")
    importlib.import_module("harness.events").bind(review)
    block, = [b for b in re.findall(r"```python\n(.*?)\n```", ROLE, re.S) if "verify.check(" in b]
    env = dict(verify=verify, plan=plan, mid=first, next_id=second,
               observed_success=True, observed_result_text="visible edges")
    exec(block, env)
    result = env["v"]
    assert result["ok"] is expected
    assert result["accepted"] is (expected is True)
    assert plan.show()["next_id"] == (second if expected else first)
    assert verify.recent(1)[0]["accepted"] is result["accepted"]
    if expected is True:
        duplicate = verify.check(first, ok=True, evidence="later shot")
        assert duplicate["accepted"] is False and duplicate["status"] == "already_completed"
    else:
        assert result["plan_status"] == "active"
        if verdict:
            assert result["reason"] == result["acceptance"]["reason"]
            assert result["acceptance"]["next_check"] == "measure after release"
        # Deliberate replanning remains available, without completing this goal.
        plan.set_next(second)
        assert plan.show()["milestones"][0]["status"] != "completed"


def test_local_and_lost_result_never_authorize_goal_advance(episode_harness):
    plan, verify = episode_harness.Plan(), episode_harness.Verify()
    mid = plan.add_milestone(target="Temporary support", critical=False)["id"]
    assert verify.check_result(mid, {"reached": True})["plan_status"] == "active"
    assert verify.check(mid, ok=True, evidence="resting on support")["accepted"]
    lost = verify.check(mid, ok=False, evidence="shifted")
    assert not lost["accepted"] and lost["plan_status"] == "active"


def test_arm_arrival_is_separate_from_gripper_and_object_outcomes():
    pose = (.1, .1, .9)
    move = Move("left", pose, pose, pose, 0., 0., 90., 0., 0., True, "line", None, None, False, 2, False)
    grip = Gripper("right", "closed", 0., False, None, 2, 2, False)
    pair = DualMove(move, grip, True, False, 2, False, None)
    assert move.tcp_reached and pair.tcp_reached and not pair.right.holding
    assert replace(pair, right=replace(move, arm="right", reached=False)).tcp_reached is False
    assert replace(pair, left=None).tcp_reached is None
    assert replace(pair, left=None, right=None, blocked=True, reached=False).tcp_reached is None
