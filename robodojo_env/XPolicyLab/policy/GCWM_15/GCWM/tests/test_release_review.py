"""Release checks use the assigned hand's feedback, including delayed opening."""

from types import SimpleNamespace

import pytest

from GCWM._backend import CallRecord
from GCWM.execution_review import parse_milestone
from GCWM.release_review import release_review

from .test_flat_release import placement  # noqa: F401

PLACED = dict(id=2, target="Place the object on the support", evidence="Released and stable")


def _record(step, arm, mid, command, **feedback):
    kwargs = dict(arm=arm, gripper=command)
    row = dict(arm=arm, id=mid, status="needs_verification")
    summary = dict(step=step, steps_used=3, milestone_checks=[row], **feedback)
    return CallRecord(step, "grip", kwargs, 0., 0., True, True, summary=summary)


def _robot(*records):
    return SimpleNamespace(_ledger=SimpleNamespace(records=records), _supporting={"left", "right"})


def test_release_review_uses_measured_endpoint_after_delayed_open(
    placement, monkeypatch,  # noqa: F811
):
    robot, scene, marks = placement
    robot.contact_check("right", "release", **marks())
    original = scene.step
    with monkeypatch.context() as delay:
        delay.setattr(scene, "step", lambda a: original({**a, "right_ee_joint_state": [.4]}))
        robot.set_gripper("right", robot.OPEN)
    stroke = next(r for r in reversed(robot._ledger.records) if r.stateful)
    stroke.summary["milestone_checks"] = [dict(arm="right", id=2, status="needs_verification")]
    before = scene.step_count
    review = release_review(robot, PLACED, robot.state().step)
    assert review["pending"] == ["right"]
    assert review["arms"]["right"]["opening"] == .4
    assert review["arms"]["right"]["opening_before"] == .3
    assert scene.step_count == before
    robot.wait(3)
    review = release_review(robot, PLACED, robot.state().step)
    assert review["pending"] == [] and review["arms"]["right"]["opening"] == 1.
    assert review["step"] == stroke.summary["step"]


@pytest.mark.parametrize("side", ["left", "right"])
def test_release_review_rejects_only_verified_holding_for_current_outcome(side):
    record = _record(1, side, 2, 1, opening=.32, holding=True)
    robot = _robot(record)
    assert release_review(robot, PLACED, 1)["pending"] == [side]
    robot._supporting.clear()
    robot._loaded_arms = lambda: {side}
    assert release_review(robot, PLACED, 1)["pending"] == []
    assert not release_review(robot, PLACED, 2)


@pytest.mark.parametrize(
    "target", ["Grip securely", "Hold before release", "保持夹持", "Hold in place"]
)
def test_release_review_leaves_intermediate_grasps_alone(target):
    robot = _robot(_record(1, "right", 2, 1, opening=.32, holding=True))
    assert not release_review(robot, dict(id=2, target=target), 1)
    assert not release_review(_robot(), PLACED, 0)


def test_release_review_does_not_treat_refused_open_as_release():
    closure = _record(1, "right", 2, 1, opening=.35, holding=True)
    refused = _record(2, "right", 2, -1, opening=.35, holding=False)
    refused.summary["steps_used"] = 0
    robot = _robot(closure, refused)
    assert release_review(robot, PLACED, 1)["pending"] == ["right"]
    closure.summary["recording_error"] = "OSError"
    assert not release_review(robot, PLACED, 1)


def test_release_review_does_not_block_completed_or_unrelated_opening():
    opened = _record(1, "right", 2, -1, opening=1., opening_before=.4)
    robot = _robot(opened)
    robot._pending_open = {"left": 1., "right": 1.}
    item = dict(id=2, requires_release=True)
    assert release_review(robot, item, 1)["pending"] == []
    opened.summary["opening"] = .6
    assert release_review(robot, item, 1)["pending"] == ["right"]
    assert not release_review(robot, dict(PLACED, requires_release=False), 1)


def test_release_review_tracks_independent_and_shared_hands_after_reassignment():
    left = _record(1, "left", 2, 1, opening=.35, holding=True)
    right = _record(2, "right", 3, 1, opening=.25, holding=True)
    robot = _robot(left, right)
    assert release_review(robot, PLACED, 2)["pending"] == ["left"]
    args = dict(left=dict(gripper=-1, opening=.6), right=dict(gripper=1))
    arms = dict(left=dict(opening_before=.35, opening=.6), right=dict(opening=.27, holding=True))
    checks = [dict(arm=a, id=i, status="needs_verification") for i, a in enumerate(arms, 2)]
    summary = dict(step=3, arms=arms, milestone_checks=checks)
    pair = CallRecord(2, "move_both", args, 0., 0., True, True, summary=summary)
    robot = _robot(left, right, pair)
    robot._supporting.remove("left")
    report = release_review(robot, PLACED, 3)
    assert report["pending"] == [] and set(report["arms"]) == {"left"}
    summary["milestone_checks"] = [dict(arm="both", id=2, status="needs_verification")]
    assert release_review(robot, PLACED, 3)["pending"] == ["right"]
    summary["milestone_checks"] = [dict(arm="both", id=3, status="needs_verification")]
    assert not release_review(robot, PLACED, 3)


def test_release_review_accepts_partial_open_after_withdrawal():
    release = _record(1, "left", 2, -1, opening=.64, opening_before=.36)
    release.kwargs["opening"] = .64
    move = _record(2, "left", 2, 0)
    move.tool = "move_pose"
    move.kwargs["xyz"] = [0., 0., 1.]
    move.summary["arms"] = {"left": dict(opening=.64)}
    review = release_review(_robot(release, move), PLACED, 2)
    assert review["pending"] == [] and review["step"] == 2
    assert review["arms"]["left"]["jaw_step"] == 1
    assert review["arms"]["left"]["opening"] == .64


def test_release_review_keeps_target_separate_from_before_release_evidence():
    robot = _robot(_record(1, "right", 2, -1, opening=.4, opening_before=.3))
    robot._pending_open = {"right": 1.}
    item = dict(id=2, target="Released and stable",
                evidence="Support before release; after release check stability")
    assert release_review(robot, item, 1)["pending"] == ["right"]
    item["target"] = "Inspect support"
    assert release_review(robot, item, 1)["pending"] == ["right"]
    item["target"] = "Check support before release"
    assert not release_review(robot, item, 1)


@pytest.mark.parametrize(("target", "pending"), [
    ("Both jaws fully open", ["right"]),
    ("Fully open both grippers and hold still", ["right"]),
    ("Right hand completely open", ["right"]),
    ("Left gripper fully open", []),
    ("双爪完全张开", ["right"]),
])
def test_release_review_checks_live_full_open_without_maintain(target, pending):
    robot = _robot()
    feedback = {"left": .97, "right": .9699}
    robot._latest_state = lambda: SimpleNamespace(
        arm=lambda name: SimpleNamespace(gripper=feedback[name])
    )
    item = dict(id=2, target=target, evidence="Check support before release")
    review = release_review(robot, item, 0)
    assert review["pending"] == pending
    _, decision = parse_milestone('{"verdict":"approved","reason":"Looks good."}',
                                  pending_release=review["pending"])
    assert decision["verdict"] == ("insufficient_evidence" if pending else "approved")
    feedback["right"] = .97
    assert release_review(robot, item, 0)["pending"] == []


def test_release_review_uses_measured_full_open_even_after_stroke_is_over(
    placement,  # noqa: F811
):
    robot, scene, marks = placement
    robot.contact_check("right", "release", **marks())
    robot.set_gripper("right", robot.OPEN, opening=.64)
    assert not robot._pending_open
    item = dict(id=2, target="Released, both jaws fully open",
                evidence="View before release; after release verify support")
    before = scene.step_count
    review = release_review(robot, item, robot.state().step)
    assert review["pending"] == ["right"]
    assert review["arms"]["right"]["opening"] == pytest.approx(.64)
    assert scene.step_count == before


@pytest.mark.parametrize("side", ["left", "right"])
def test_release_review_follows_continuous_carry_across_milestones(side):
    grip = _record(1, side, 1, 1, holding=True, opening=.94)
    carry = _record(2, side, 2, 0)
    carry.tool = "move_pose"
    carry.kwargs["xyz"] = [0., 0., 1.]
    carry.summary["arms"] = {side: dict(opening=.94)}
    robot = _robot(grip, carry)
    result = release_review(robot, PLACED, 2)
    assert result["pending"] == [side] and result["arms"][side]["jaw_step"] == 1
    assert not release_review(robot, dict(PLACED, id=1), 2)
    assert not release_review(robot, dict(PLACED, id=3), 2)
    opened = _record(2, side, 1, -1, holding=False, opening=.97)
    carry.summary["step"] = 3
    assert not release_review(_robot(grip, opened, carry), PLACED, 3)


def test_release_review_ignores_other_tasks_hand_during_carry():
    grip = _record(1, "right", 1, 1, holding=True, opening=.4)
    other = _record(2, "left", 4, 1, holding=True, opening=.25)
    args = dict(left=dict(xyz=[0, 0, 1]), right=dict(xyz=[.12, .12, 1]))
    checks = [dict(arm="left", id=4, status="passed"), dict(arm="right", id=2, status="passed")]
    move = CallRecord(3, "move_both", args, 0., 1., True, True,
                      summary=dict(step=3, milestone_checks=checks))
    robot = _robot(grip, other, move)
    assert release_review(robot, PLACED, 3)["pending"] == ["right"]
    opened = _record(4, "right", 2, -1, holding=False, opening=.64)
    assert release_review(_robot(grip, other, move, opened), PLACED, 4)["pending"] == []


def test_release_review_carry_does_not_end_an_unfinished_opening():
    opening = _record(1, "right", 1, -1, opening=.4)
    carry = _record(2, "right", 2, 0)
    carry.tool = "move_pose"
    carry.summary["arms"] = {"right": dict(opening=.4)}
    robot = _robot(opening, carry)
    robot._pending_open = {"right": 1.}
    assert release_review(robot, PLACED, 2)["pending"] == ["right"]
    robot._pending_open.clear()
    carry.summary["arms"]["right"]["opening"] = 1.
    assert not release_review(robot, PLACED, 2)
