"""Keep measured insertion geometry separate from release and withdrawal authority."""

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired, ToolError
from GCWM.hosts import robodojo_kinematics as kin

from . import test_robodojo_colour as fixtures
from .test_robodojo_colour import _check_insert_contacts, _measured_insert_case, _seat_for_release
from .test_withdrawal import _stage

paired_insert = fixtures.paired_insert
world = fixtures.world


def _blocked_release(case):
    robot = case[0]
    _seat_for_release(case)
    aside = np.array(robot.state().left.tcp_pos) - [.035, .035, 0]
    assert robot.move_to(aside, arm="left", path="line").reached
    robot.payload("right", [.053, .043, .043], [.021, 0, 0])
    center = np.array(robot.state().right.tcp_pos) - [0, 0, .041]
    robot.protect("fixture", center, [.005] * 3, margin=0)
    assert _check_insert_contacts(case, "release") == "ready"
    return dict(arm="right", obstacle="fixture", body="payload", start=0)


def test_refused_open_preserves_geometry_but_requires_fresh_support(paired_insert):
    robot, _, scene, *_ = paired_insert
    contact = _blocked_release(paired_insert)
    before = robot.held_tip("right")
    start = scene.step_count
    with pytest.raises(ToolError, match="fixture"):
        robot.set_gripper("right", robot.OPEN, gap_mm=49)
    assert scene.step_count == start
    tip = robot.held_tip("right")
    assert tip["status"] == "predicted" and tip["xyz"] == pytest.approx(before["xyz"])
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN, gap_mm=49, contact=contact)
    assert scene.step_count == start
    assert _check_insert_contacts(paired_insert, "release") == "ready"
    assert robot.set_gripper("right", robot.OPEN, gap_mm=49, contact=contact).opening > .6
    assert scene.step_count > start


@pytest.mark.parametrize("recheck", [False, True, "corrected"])
def test_blocked_full_open_keeps_trial_geometry_but_requires_support(paired_insert, recheck):
    robot, _, scene, *_ = paired_insert
    robot._lite_mode = True
    observe = scene.get_obs
    scene.get_obs = lambda: dict(observe(), additional_info={"custom_benchmark": {"benchmark_id": "custom10"}})
    retreat = _stage(paired_insert, clear=False)
    assert _check_insert_contacts(paired_insert, "release") == "ready"
    arm = robot.state().right
    # Only the last part of the opening stroke collides with this fixture.
    obstacle = arm.tcp_pos + kin.rot_from_quat(arm.eef_quat) @ [.151 - kin.TCP_OFFSET, .049, 0.]
    robot.protect("wall", obstacle, [.002] * 3, margin=0.)
    start = scene.step_count
    opening = dict(left={"hold": True}, right={"gripper": robot.OPEN})
    assert not robot.preview_both(**opening)["feasible"]
    with pytest.raises(ToolError, match="wall"):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == start and robot.state().right == arm
    if recheck == "corrected":
        with pytest.raises(ContactEvidenceRequired, match="Missing registered"):
            robot.contact_check("right", "release", camera="cam_head", step=robot.state().step,
                                edges={"first": [100, 100]})
        assert scene.step_count == start
    if recheck:
        assert _check_insert_contacts(paired_insert, "release") == "ready"
        assert not robot.preview_both(**opening)["feasible"]
    robot.clear_payload("right")
    assert robot.preview_both(**retreat)["feasible"] is bool(recheck)
    if not recheck:
        assert not robot.move_both(**retreat).reached
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
        assert scene.step_count == start
        return
    assert robot.move_both(**retreat).reached
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize("mode", ["lost", "unknown", "advanced", "alert", "missing_steps", "grip"])
def test_refusal_must_prove_stationary_undisputed_state(paired_insert, monkeypatch, mode):
    robot, _, scene, *_ = paired_insert
    _blocked_release(paired_insert)
    original = robot._backend.execute_tool

    def dispatch(tool, kwargs):
        result = original(tool, kwargs)
        if tool == "grip":
            if mode == "lost":
                raise ToolError(tool, "lost reply")
            payload = result["log"]["result"]
            if mode == "advanced":
                scene.step_count += 1
            if mode == "alert":
                payload["grasp_alerts"] = {"right": "slip"}
            if mode == "missing_steps":
                payload.pop("steps_used")
            if mode == "grip":
                result["state"]["state"]["right_ee_joint_state"] = [.8]
        return result

    with monkeypatch.context() as patch:
        patch.setattr(robot._backend, "execute_tool", dispatch)
        if mode == "unknown":
            # Keep this contact's epoch valid until the actual dispatch.
            count = robot._backend.env_steps
            patch.setattr(robot._backend, "env_steps",
                          lambda: None if robot._ledger.records[-1].tool == "grip" else count())
        with pytest.raises(ToolError):
            robot.set_gripper("right", robot.OPEN, gap_mm=49)
    assert robot.held_tip("right")["status"] == "unknown"
    assert not any(r.summary.get("verified_exits") for r in robot._ledger)
    with pytest.raises(ContactEvidenceRequired):
        _check_insert_contacts(paired_insert, "release")


@pytest.mark.parametrize("paired", [False, True])
def test_redundant_tip_cleanup_needs_a_measured_exit(world, tmp_path, paired):
    case = _measured_insert_case(world, tmp_path, paired=paired)
    robot, _, scene, *_ = case
    move = _stage(case, travel=.071)
    assert robot.held_tip("right")["status"] == "unknown"
    start = scene.step_count
    for _ in range(2):
        assert robot.held_tip("right", clear=True) == {"status": "cleared"}
    opening = dict(gripper=robot.OPEN)
    assert not robot.preview_both(move["left"], opening)["feasible"]
    assert not any(r.summary.get("verified_exits") for r in robot._ledger)
    assert scene.step_count == start
    if paired:
        # Reading a plan's supporting state must not receive the motion's summary.
        def observe_before_binding(*_):
            robot.state()

        robot._ledger.set_context(cell=1, bind_action=observe_before_binding)
    assert robot.move_both(**move).reached
    assert [(r.tool, r.summary["verified_exits"]) for r in robot._ledger
            if "verified_exits" in r.summary] == [("move_both", ["right"])]
    assert robot.preview_both(move["left"], opening)["feasible"]
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize("mode", ["loaded", "short", "disputed", "new_hold"])
def test_tip_cleanup_never_confers_withdrawal_authority(paired_insert, mode):
    robot, _, scene, *_ = paired_insert
    move = _stage(paired_insert, clear=mode != "loaded", travel=.006 if mode == "short" else .041)
    if mode == "disputed":
        robot.contact_check("right", "release")
    if mode == "new_hold":
        robot.hold("right")
    robot.held_tip("right", clear=True)
    robot.move_both(**move)
    start = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == start
    assert not any(r.summary.get("verified_exits") for r in robot._ledger)


def test_verified_exit_and_final_open_belong_to_the_same_graph_object(world, tmp_path):
    case = _measured_insert_case(world, tmp_path, paired=False, register=False)
    robot, toolkit, _, tips, _, args = case
    memory = robot._ledger.memory
    memory.enable_graph()
    memory.declare(["pin"])
    memory.sync_plan({
        "milestones": [{"id": 1, "status": "active", "target": "fit", "refs": ["O1"]}],
        "next_id": 1,
    })
    robot.protect("pin", tips["first"], [.005] * 3, margin=0)
    contact = dict(arm="right", body="gripper", obstacle="pin", start=0)
    robot.set_gripper("right", robot.CLOSE, contact=contact)
    robot.unprotect("pin")
    step = args["step"] = robot.state().step
    marks = {cam: robot.project(tips["first"], cam) for cam in ("cam_head", "cam_right_wrist")}
    toolkit.state.on_delivery([dict(step=step, images=dict.fromkeys(marks))])()
    assert robot.held_tip("right", marks, step=step)["status"] == "measured"

    retreat = _stage(case)
    assert robot._release_check_summary()["right"]["tracking_exit"]
    for _ in range(2):
        robot.held_tip("right", clear=True)
    cleanup = [e for e in memory.archive()["events"] if e["kind"] == "held_tip_clear"]
    assert len(cleanup) == 2
    assert all(e["exit_reference_retained"] and e["entity"] == "O1" for e in cleanup)
    assert cleanup[-1]["cycle"] == memory.read("O1")["operations"][-1]["cycle"]
    assert robot.move_both(**retreat).reached
    assert robot._ledger.records[-1].summary["verified_exits"] == ["right"]
    assert memory.read("O1")["operations"][-1]["status"] == "withdrawn"
    assert "right" not in robot._release_check_summary()
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)
    assert memory.read("O1")["operations"][-1]["status"] == "fully_open"
