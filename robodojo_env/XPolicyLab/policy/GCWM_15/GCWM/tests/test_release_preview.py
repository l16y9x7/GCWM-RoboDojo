"""Release previews must agree with dispatch without issuing, spending or cancelling a stroke."""

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired

from .test_flat_release import _delayed_flat_open, placement  # noqa: F401
from .test_robodojo_colour import (  # noqa: F401
    _check_insert_contacts, _seat_for_release, paired_insert, world,
)
from .test_withdrawal import _retreat, _stage


def _open(robot, arm="right", **kwargs):
    return {a: dict(gripper=robot.OPEN, **kwargs) if arm == a else {"hold": True} for a in robot.ARMS}


def _both_previews(robot, move, expected):
    direct = robot.preview_both(**move)
    route = robot.preview_routes([[move]])
    for result in (direct, route["routes"][0]):
        assert result["feasible"] is expected, result
        assert result["predicted_reached"] is expected, result
        if not expected:
            assert result["geometry_feasible"] is True
            assert result["release_ready"] is False
            assert result["reason"]
    assert (route["next_move"] is not None) is expected
    assert route["selected_index"] == (0 if expected else None)
    return direct


@pytest.mark.parametrize("arm", ["left", "right"])
def test_release_preview_rejects_missing_evidence_without_pausing(placement, arm):
    robot, scene, _ = placement
    scene.grip[arm] = .3
    robot.wait(1)
    before = scene.step_count
    assert robot.state().arm(arm).gripper == pytest.approx(.3)
    robot.contact_check(arm, "release")
    mark = len(robot._ledger.records)
    move = _open(robot, arm)
    result = _both_previews(robot, move, False)
    assert "contact_check" in result["reason"]
    assert not any(x.tool == "pause_open" for x in robot._ledger.records[mark:])
    with pytest.raises(ContactEvidenceRequired):
        robot.move_both(**move)
    assert before == scene.step_count


def test_flat_release_preview_keeps_valid_mark_and_other_hand_free(placement):
    robot, scene, marks = placement
    move = _open(robot)
    _both_previews(robot, move, True)  # ordinary unguarded opening
    robot.contact_check("right", "release", **marks())
    _both_previews(robot, move, True)
    # An in-place xyz request is not the plain gripper command accepted for a flat support.
    same_pose = _open(robot, xyz=robot.state().right.tcp_pos, path="line")
    assert "Flat support" in _both_previews(robot, same_pose, False)["reason"]
    assert not scene.step_count
    assert robot.move_both(**move).reached
    assert robot.state().right.gripper == pytest.approx(1.)


def test_protected_opening_does_not_block_an_unrelated_or_unchanged_command(placement):
    robot, scene, _ = placement
    scene.grip["left"] = .4
    robot.wait(1)
    assert robot.state().left.gripper == pytest.approx(.4)
    robot.contact_check("right", "release")
    _both_previews(robot, _open(robot, opening=robot.state().right.gripper), True)
    valid = _open(robot, "left")
    result = robot.preview_routes([[_open(robot)], [valid]])
    assert result["selected_index"] == 1 and result["next_move"] == valid
    assert robot.move_both(**result["next_move"]).reached


def test_release_preview_rechecks_expired_evidence_after_observer_motion(placement):
    robot, scene, marks = placement
    robot.contact_check("right", "release", **marks())
    assert robot.move_to(np.add(robot.state().left.tcp_pos, [0, 0, .01]), arm="left").reached
    before = scene.step_count
    move = _open(robot)
    _both_previews(robot, move, False)
    robot.contact_check("right", "release", **marks())
    _both_previews(robot, move, True)
    assert before == scene.step_count
    assert robot.move_both(**move).reached


def test_two_arm_preview_checks_both_releases_without_spending_the_other_mark(placement):
    robot, scene, marks = placement
    scene.grip["left"] = .4
    robot.wait(1)
    robot.contact_check("left", "release")
    robot.contact_check("right", "release", **marks())
    both = {arm: dict(gripper=robot.OPEN) for arm in robot.ARMS}
    issue = _both_previews(robot, both, False)
    assert "left" in issue["reason"]
    move = _open(robot)
    _both_previews(robot, move, True)
    assert robot.move_both(**move).reached


def test_preview_preserves_unfinished_approved_stroke(placement, monkeypatch):
    robot, scene, _ = placement
    sent = _delayed_flat_open(placement, monkeypatch, opening=.70)
    _both_previews(robot, _open(robot), False)
    _both_previews(robot, _open(robot, opening=.70), True)
    assert robot._pending_open.get("right") == .70 and not sent
    robot.wait(3)
    assert scene.grip["right"] == pytest.approx(.70)


def test_route_cannot_borrow_current_release_at_a_later_endpoint(placement):
    robot, scene, marks = placement
    robot.contact_check("right", "release", **marks())
    observe = dict(left=dict(xyz=np.add(robot.state().left.tcp_pos, [0, 0, .01])), right={"hold": True})
    move = _open(robot)
    plan = robot.preview_routes([[observe, move], [move]])
    first = plan["routes"][0]
    assert not first["feasible"] and first["failed_segment"] == 1
    assert first["geometry_feasible"] and "new endpoint" in first["reason"]
    assert plan["selected_index"] == 1 and not scene.step_count
    assert robot.move_both(**plan["next_move"]).reached


def test_seated_preview_does_not_clear_a_tip_recheck(paired_insert):
    robot, _, scene, *_ = paired_insert
    _seat_for_release(paired_insert)
    aside = np.array(robot.state().left.tcp_pos) - [.035, .035, 0]
    assert robot.move_to(aside, arm="left", path="line").reached
    assert _check_insert_contacts(paired_insert, "release") == "ready"
    seat = robot._release_supports["right"]
    seat.needs_tip = True
    before = scene.step_count
    move = _open(robot, gap_mm=49)
    _both_previews(robot, move, True)
    assert seat.needs_tip and before == scene.step_count
    assert robot.move_both(**move).reached
    assert not seat.needs_tip


def test_preview_projects_valid_exit_without_granting_live_release(paired_insert):
    robot, _, scene, *_ = paired_insert
    last = _stage(paired_insert)
    first = _retreat(robot, .008)
    move = _open(robot)
    before = scene.step_count
    plan = robot.preview_routes([[first, move], [first, last, move]])
    assert plan["routes"][0]["failed_segment"] == 1
    assert not plan["routes"][0]["feasible"] and plan["selected_index"] == 1
    assert "retreat" in plan["routes"][0]["reason"] and "contact_check" not in plan["routes"][0]["reason"]
    assert before == scene.step_count and robot._withdrawals["right"].previous is None
    assert robot.move_both(**first).reached
    short = _both_previews(robot, move, False)
    assert "Clearance" in short["reason"]
    assert robot.move_both(**last).reached
    _both_previews(robot, move, True)
    assert robot.move_both(**move).reached


def test_missing_seat_after_departure_blocks_open_in_both_previews(paired_insert):
    robot, _, scene, *_ = paired_insert
    move = _stage(paired_insert, clear=False)
    assert robot.move_both(**move).reached
    before = scene.step_count
    opening = _open(robot)
    result = _both_previews(robot, opening, False)
    assert "left the seated position" in result["reason"]
    assert "contact_check" not in result["reason"]
    with pytest.raises(ContactEvidenceRequired):
        robot.move_both(**opening)
    assert before == scene.step_count
