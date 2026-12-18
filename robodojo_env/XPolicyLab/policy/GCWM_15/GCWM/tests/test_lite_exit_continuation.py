"""A released hand can continue straight out, without authorizing another grasp."""

import numpy as np
import pytest

from GCWM._backend import GraspEvidenceRequired

from .test_lite_release_flow import _trial
from .test_robodojo_colour import paired_insert, world  # noqa: F401
from .test_verified_retreat import _lagged_exit
from .test_withdrawal import _retreat


@pytest.mark.parametrize("direct", [False, True])
def test_lite_continue_after_verified_position_miss(paired_insert, monkeypatch, direct):
    robot, _, scene, *_ = paired_insert
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    first = _lagged_exit(paired_insert, monkeypatch, direct=direct)
    assert not first.reached and not first.blocked
    assert robot._ledger.records[-1].summary["verified_exits"] == ["right"]
    robot._ledger.set_context()
    start = scene.step_count
    leg = _retreat(robot, .012, pitch=robot.state().right.pitch)
    assert robot.preview_both(**leg)["feasible"]
    assert robot.preview_routes([[leg]])["selected_index"] == 0
    assert scene.step_count == start
    result = robot.move_to(arm="right", **leg["right"]) if direct else robot.move_both(**leg)
    assert result.reached and result.steps_used > 0
    assert "right" not in robot._loaded_arms()
    assert not robot._release_check_summary()
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)


@pytest.mark.parametrize("explicit", [False, True])
def test_lite_exit_chain_survives_stationary_widening(world, tmp_path, explicit):
    robot, initial = _trial(world, tmp_path)
    wider = dict(left=dict(hold=True), right=dict(gripper=robot.OPEN, opening=.70))
    onward = _retreat(robot, .051)
    beyond = _retreat(robot, .061)
    legs = [initial, wider, onward, beyond]
    steps = world[0].step_count
    # A still-loaded route may project consecutive KEEP legs. Observe
    # actual separation before planning a new opening followed by motion.
    plan = robot.preview_routes([[initial, onward, beyond]])
    assert plan["selected_index"] == 0, plan["routes"][0].get("reason")
    assert robot.preview_routes([legs])["selected_index"] is None
    assert world[0].step_count == steps and "right" in robot._withdrawals
    assert robot.move_both(**initial).reached
    if explicit:
        wider["right"]["xyz"] = robot.state().right.tcp_pos
    assert robot.preview_routes([legs[1:]])["selected_index"] == 0
    if explicit:
        assert robot.move_both(**wider).reached
    else:
        assert robot.set_gripper("right", robot.OPEN, opening=.70).opening == pytest.approx(.70)
    assert robot.wait(1)["steps_used"] == 1
    for leg in legs[2:]:
        assert robot.preview_both(**leg)["feasible"]
        assert robot.move_both(**leg).reached
    assert robot.state().right.gripper == pytest.approx(.70)
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def test_lite_released_hand_cannot_reenter_or_bypass_collision(world, tmp_path):
    robot, initial = _trial(world, tmp_path)
    assert robot.move_both(**initial).reached
    start = world[0].step_count
    good = _retreat(robot, .016)
    lateral = _retreat(robot, .016)
    lateral["right"]["xyz"][0] += .010
    turn = _retreat(robot, .016, roll=robot.state().right.roll + 5)
    backwards = _retreat(robot, -.012)
    bad = [backwards, lateral, turn]
    plan = robot.preview_routes([[m] for m in bad + [good]])
    assert plan["selected_index"] == 3
    assert all(not r["feasible"] for r in plan["routes"][:3])
    for move in bad:
        assert not robot.preview_both(**move)["feasible"]
    assert not robot.preview_routes([[good, backwards]])["routes"][0]["feasible"]
    wrist = robot.state().right
    robot.protect("block", np.add(wrist.tcp_pos, [0, 0, .010]), [.06, .06, .010], margin=0)
    blocked = robot.preview_both(**good)
    assert not blocked["feasible"] and "block" in blocked["reason"]
    assert robot.move_both(**good).blocked
    assert world[0].step_count == start


@pytest.mark.parametrize("new_load", ["payload", "hold"])
def test_lite_exit_ends_at_new_load(world, tmp_path, new_load):
    robot, initial = _trial(world, tmp_path)
    assert robot.move_both(**initial).reached
    leg = _retreat(robot, .014)
    assert robot.preview_both(**leg)["feasible"]
    if new_load == "payload":
        robot.payload("right", [.01] * 3, [0., 0., 0.])
        robot.clear_payload("right")
    else:
        robot.hold("right")
        robot.hold("right", active=False)
    assert not robot.preview_both(**leg)["feasible"]


def test_lite_uncertain_release_explains_retained_load(world, tmp_path):
    robot, initial = _trial(world, tmp_path)
    assert robot.move_both(**initial).reached
    robot.hold("right")
    move = _retreat(robot, .012)
    start = world[0].step_count
    blocked = robot.preview_both(**move)
    assert not blocked["feasible"]
    assert "load record" in blocked["reason"] and "preview=True" in blocked["reason"]
    assert robot.move_both(**move).blocked
    assert world[0].step_count == start and "right" in robot._loaded_arms()
