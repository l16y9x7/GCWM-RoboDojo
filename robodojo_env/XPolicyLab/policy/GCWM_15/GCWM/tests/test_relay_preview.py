"""Two-hand plans are hypothetical, including the receiving contact and load."""

from copy import deepcopy

import numpy as np
import pytest

from GCWM._backend import ToolError
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts.transport_preview import _grip_envelope

from .test_strategy_memory import _activate
from .test_transport_preview import _plan, _step, station  # noqa: F401


def stage(robot, side="right"):
    p = _plan(robot, side)
    x = 1 if side == "left" else -1
    peer = "right" if side == "left" else "left"
    path = p["next_approach"]
    p["next_approach"] = dict(
        arm=peer,
        held_span_mm=40,
        approach=path,
        carry=[
            _step(-x * 0.018, -0.215, 0.9, peer, body="payload", obstacle="table"),
            _step(0.23 * x, -0.14, 0.9, peer),
            _step(0.23 * x, -0.14, 0.795, peer, body="payload", obstacle="table", start=0.75),
        ],
        retreat=[_step(0.23 * x, -0.14, 0.9, peer, body="gripper")],
    )
    return p


def direct(robot, side="right"):
    x = 1 if side == "right" else -1
    peer = "right" if side == "left" else "left"
    robot.protect("part", [0.05 * x, -0.19, 0.795], [0.36, 0.04, 0.06], 0.001)

    def leg(a, u, z, touch=None):
        s = _step(u * x, -0.19, z, a)
        s[a].update(yaw=90)
        if touch:
            s["contact"] = dict(
                arm=a, obstacle=touch, body="payload" if touch == "table" else "gripper", start=0.0
            )
        return s

    return dict(
        name="part",
        arm=side,
        held_span_mm=40,
        approach=[leg(side, 0.21, 0.9), leg(side, 0.21, 0.795, "part")],
        carry=[leg(side, 0.21, 0.9, "table"), leg(side, 0.16, 0.85)],
        retreat=[leg(side, 0.16, 0.95, peer + "_payload")],
        next_approach=dict(
            mode="transfer",
            held_span_mm=40,
            approach=[leg(peer, -0.16, 0.95), leg(peer, -0.16, 0.85, side + "_payload")],
            carry=[leg(peer, -0.21, 0.9), leg(peer, -0.21, 0.795, "table")],
            retreat=[leg(peer, -0.21, 0.9, "part")],
        ),
    )


@pytest.mark.parametrize("make", [stage, direct])
@pytest.mark.parametrize("arm", ["left", "right"])
def test_project_complete_relay(station, make, arm):
    robot, host, env = station
    p = make(robot, arm)
    initial = deepcopy((p, host._scene, env.grip))
    row = robot.preview_transport(**p)
    assert row["feasible"] and row["predicted_reached"], (row["failed_stage"], row["reason"])
    assert row["receiver_transport_checked"] and row["next_approach_checked"]
    assert not row["grasp_verified"] and not row["support_verified"]
    assert row["paired_targets"] == sum(step["paired_targets"] for step in row["stages"])
    phases = [stage["stage"] for stage in row["stages"]]
    assert (phases.index("release") < phases.index("next_close")) == (make is stage)
    assert phases[-3:] == ["next_carry", "next_release", "next_retreat"]
    assert row["receiver_grip"]["held_span_mm"] == 40
    if make is direct:
        assert row["transfer_contact"]["obstacle"] == arm + "_payload"
        assert row["transfer_contact"]["arm"] == row["receiver"]
    assert not env.step_count and not robot._loaded_arms() and not host._primitives._holds
    assert (p, host._scene, env.grip) == initial


def test_best_complete_route_selected_instead_of_passing_first_half(station):
    robot, host, env = station
    plan = stage(robot)
    short = deepcopy(plan)
    short["retreat"].pop()
    first = dict(short, next_approach=None)
    assert robot.preview_transport(**first)["predicted_reached"]
    first_pass = robot.preview_transport(**short)
    assert not first_pass["feasible"] and first_pass["failed_stage"] == "next_approach"
    assert not first_pass["receiver_transport_checked"]
    solved = robot.solve_moves([short, plan])
    assert solved["selected_index"] == 1 and solved["preview"]["receiver_transport_checked"]
    assert not solved["motion"] and not env.step_count


def test_receiver_closure_not_supported_at_floating_corners(station):
    robot, _, env = station
    plan = stage(robot)
    plan["next_approach"]["held_span_mm"] = 65
    fail = robot.preview_transport(**plan)
    assert fail["failed_stage"] == "next_close"
    assert fail["grasp_constraints"]["held_span_mm"] == 65
    assert fail["grasp_constraints"]["arm"] == "left"
    assert not env.step_count


def test_explicit_receiver_leg_checks_obstacles_after_receiver_close(station):
    robot, _, env = station
    plan = stage(robot)
    robot.protect("guard", [-0.10, -0.177, 0.877], [0.009, 0.009, 0.011], 0.001)
    first = dict(plan, next_approach=plan["next_approach"]["approach"])
    assert robot.preview_transport(**first)["predicted_reached"]
    result = robot.preview_transport(**plan)
    assert result["failed_stage"] == "next_carry"
    assert result["collision"]["obstacle"] == "guard" and result["collision"]["arm"] == "left"
    assert not result["receiver_transport_checked"] and not env.step_count


@pytest.mark.parametrize("mode", ["transfer", "stage"])
def test_full_occupancy_and_wrong_receiver_rejected_in_opt_in_plans(station, mode):
    robot, _, env = station
    plan = stage(robot)
    plan["next_approach"].update(mode=mode, arm="right")
    with pytest.raises(ValueError, match="other arm"):
        robot.preview_transport(**plan)
    plan["next_approach"]["arm"] = "left"
    robot._supporting.add("left")

    with pytest.raises(ToolError, match="occupied"):
        robot.preview_transport(**plan)
    assert not env.step_count


def test_legacy_approach_unchanged_and_lite_invitation_once(station):
    robot, _, env = station
    plan = stage(robot)
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    plain = dict(plan, next_approach=None)
    eligible = robot.preview_transport(**plain)
    assert eligible["feasible"] and "transfer" in eligible["handoff_hint"]
    assert robot._ledger.preview_search.handoff_hint == eligible["handoff_hint"]
    assert "handoff_hint" not in robot.preview_transport(**plain)
    classic = robot.preview_transport(**dict(plan, next_approach=plan["next_approach"]["approach"]))
    assert classic["next_approach_checked"] and "receiver_transport_checked" not in classic
    assert not env.step_count


def test_handoff_history_preserves_exchange_and_receiver_destination(station):
    robot, _, env = station
    memory = _activate(robot)
    plan = stage(robot)
    result = robot.preview_transport(**plan)
    assert result["feasible"]
    fact = memory.read("part")["facts"]["transport/O1/right/passed"]
    assert fact["exchange"] == plan["carry"][-1]["right"]["xyz"]
    assert fact["destination"] == plan["next_approach"]["carry"][-1]["left"]["xyz"]
    assert fact["receiver"] == "left" and fact["receiver_transport_checked"]
    assert not env.step_count


def test_default_transfer_pose_paths_match_skill(station):
    robot, host, _ = station
    plan = direct(robot)
    robot.preview_transport(**plan)
    row = robot._ledger.records[-1].kwargs
    assert row["retreat"][0]["right"]["path"] == "line"
    assert row["next_approach"]["approach"][-1]["left"]["path"] == "line"
    assert "path" not in plan["retreat"][0]["right"]
    assert "path" not in plan["next_approach"]["approach"][-1]["left"]


def test_local_pad_band_does_not_use_the_whole_diagonal_as_a_required_grasp_width():
    # A long object angled across the grasping axis can have a large global
    # projection even with plenty of room across the actual finger band.
    box = {"size": [0.04, 0.36, 0.06]}
    pose = kin.orientation(90, 25, 0)
    wide = _grip_envelope(box, np.eye(3), pose, None, 60, 40)
    assert 50 < wide["pad_band_bound_mm"] < 60
    assert not wide["local_sweep_verified"] and "advice" not in wide
    narrow = _grip_envelope(box, np.eye(3), pose, None, 45, 40)
    assert "advice" in narrow and not narrow["local_sweep_verified"]


def test_missing_second_contact_does_not_expand_permission_to_touch_a_payload(station):
    robot, host, env = station
    plan = direct(robot)
    plan["next_approach"]["approach"][-1].pop("contact")
    report = robot.preview_transport(**plan)
    assert not report["predicted_reached"]
    assert report["failed_stage"] == "next_approach"
    assert not host._scene["payloads"] and not env.step_count
