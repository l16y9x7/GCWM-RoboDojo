"""Two-hand plans are hypothetical, including the receiving contact and load."""

import json
from copy import deepcopy

import numpy as np
import pytest

from GCWM._backend import ToolError
from GCWM.arms import ArmResult, ArmToolkit
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts.transport_preview import _grip_envelope
from GCWM.openai_runtime import MAX_TEXT_CHARS, _tool_result_text, run_openai_agent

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


@pytest.mark.parametrize("giver,printout", [
    ("left", "print(p['handoff_hint'][:24])"),
    ("right", "print(p['handoff_hint'])"),
])
def test_exchange_advice_survives_same_cell_motion_until_delivered(station, tmp_path, giver, printout):
    robot, _, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    cells = ArmToolkit(robot, workspace=tmp_path, images="none", feedback="pure")
    plan = dict(stage(robot, giver), next_approach=None)
    plan["approach"][0][giver]["speed"] = .35
    preview = f"p=robo.preview_transport(**{plan!r})"
    # Like a short printed preview followed by a move in the same cell.
    code = f"{preview}\n{printout}\nr=robo.move_both(**{plan['approach'][0]!r})"
    sent = []

    def transport(_url, body, _timeout):
        tools = [m["content"] for m in body["messages"] if m["role"] == "tool"]
        sent.append((tools, set(robot._exchange_notices)))
        if len(sent) == 2:
            return 503, "retry"
        if len(tools) == 2:
            robot._reported_success = lambda: True
            return 200, {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}
        fn = {"name": "python", "arguments": json.dumps({"code": preview if tools else code})}
        calls = [{"id": str(len(tools)), "function": fn}]
        return 200, {"choices": [{"message": {"tool_calls": calls}, "finish_reason": "tool_calls"}]}

    run_openai_agent("scene", [], cells, model="test", base_url="http://localhost/v1", api_key=None,
                     max_turns=4, budget_s=30, out_dir=tmp_path, lite_mode=True, transport=transport,
                     nudges=0, retries=1, sleep=lambda _: None)
    assert len(sent) == 4 and sent[1] == sent[2] and env.step_count > 0
    assert [s[1] for s in sent] == [set(), set(), set(), {"part"}]
    first, second = sent[-1][0]
    assert first.count("Check full pad sweep.") == 1 and "robo.transfer" in first
    assert f"for part ({giver} to " in first
    assert "motion" in json.loads(first) and "pace_option" not in json.loads(first)
    assert "motion_pause" not in first and "robo.transfer" not in second


def test_undelivered_exchange_hint_does_not_consume_future_notice(station, tmp_path):
    robot, _, _ = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    cells = ArmToolkit(robot, workspace=tmp_path, images="none", feedback="pure")
    plan = dict(stage(robot), next_approach=None)
    preview = f"p=robo.preview_transport(**{plan!r})"
    failed = cells.execute_tool("python", {"code": preview + "\n1/0"})
    assert "exception" in failed.result and "handoff_hint" not in failed.result
    assert not robot._exchange_notices
    retry = cells.execute_tool("python", {"code": preview})
    assert retry.result["handoff_hint"] in _tool_result_text(retry)


def test_long_wire_output_keeps_action_checks_and_complete_handoff():
    hint = "Changing hands? Check full pad sweep."
    reply = ArmResult(dict(stdout="x" * MAX_TEXT_CHARS + hint,
                           motion={"step": 20}, placement_check={"status": "unknown"},
                           lift_observation={"left": "check"}), handoff_notice=("part", hint))
    text = _tool_result_text(reply)
    assert text.endswith("[truncated]") and text.count(hint) == 1
    assert all(k in text for k in ("motion", "placement_check", "lift_observation"))
    # The audit record still holds the original unmodified printout.
    assert "handoff_hint" not in reply.result and reply.result["stdout"].endswith(hint)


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


def _held_plan(robot, giver="right"):
    route = direct(robot, giver)
    robot.unprotect("part")
    assert robot.move_both(**route["carry"][-1]).reached
    robot.payload_world(giver, [0., -.19, .85], [.36, .04, .06], .001)
    return dict(route["next_approach"], name="part", withdraw=route["retreat"])


@pytest.mark.parametrize("giver", ["left", "right"])
def test_held_transfer_uses_registered_axes_and_projects_both_exits(station, giver):
    robot, host, env = station
    plan = _held_plan(robot, giver)
    saved = deepcopy((plan, host._scene, env.joints, env.grip, env.step_count))
    robot._ledger.set_context(cell=3)
    row = robot.transfer(giver, "plan", plan, preview=True)
    assert row["feasible"] and row["predicted_reached"], row
    assert row["scope"] == "held_transfer" and row["receiver_transport_checked"]
    assert row["geometry_only"] and not row["grasp_verified"] and not row["support_verified"]
    assert [s["stage"] for s in row["stages"]] == [
        "next_approach", "next_close", "release", "retreat", "next_carry",
        "next_release", "next_retreat",
    ]
    assert row["exchange_box"]["center"] == pytest.approx([0., -.19, .85], abs=.001)
    assert row["exchange_box"]["size"] == pytest.approx([.36, .04, .06], abs=.001)
    assert row["predicted_box"]["size"] == pytest.approx([.36, .04, .06], abs=.002)
    assert row["predicted_box"]["center"][0] == pytest.approx(.05 if giver == "left" else -.05,
                                                              abs=.002)
    assert robot._ledger.preview_search.checked == 1
    assert robot._ledger.preview_search.feasible_route is None
    assert saved == (plan, host._scene, env.joints, env.grip, env.step_count)
    assert getattr(robot, "_handoff_contact", None) is None
    assert getattr(robot, "_handoff_release", None) is None
    assert not robot._preapproaches


def test_held_transfer_reports_unreachable_after_handover(station):
    robot, _, env = station
    plan = _held_plan(robot)
    plan["carry"][-1]["left"]["xyz"][0] = -2.
    before = env.step_count
    result = robot.transfer("right", "plan", plan, preview=True)
    assert not result["feasible"] and result["failed_stage"] == "next_carry"
    assert result["failed_segment"] == 1 and not result["receiver_transport_checked"]
    assert result["stages"][-1]["stage"] == "retreat"
    assert env.step_count == before


def test_held_transfer_changes_support_only_in_the_projection(station, monkeypatch):
    from GCWM.hosts import robodojo_tools as tools

    robot, host, _ = station
    plan = _held_plan(robot)
    robot.hold("right")
    holds = deepcopy(host._primitives._holds)
    original_pair = tools._pair
    loads = []

    def observe(*args, **kwargs):
        loads.append(tools._loads(kwargs["projection"], kwargs["scene"], kwargs["loaded_arms"]))
        return original_pair(*args, **kwargs)

    monkeypatch.setattr(tools, "_pair", observe)
    assert robot.transfer("right", "plan", plan, preview=True)["predicted_reached"]
    # Two entry segments, receiver closure, giver release. Then giver exit,
    # two carry segments, receiver release. Final retreat is empty-handed.
    assert loads == [{"right"}] * 4 + [{"left"}] * 4 + [set()]
    assert host._primitives._holds == holds and robot._loaded_arms() == {"right"}
    assert set(host._scene["payloads"]) == {"right"}


def test_single_transfer_preview_advertises_plan_but_makes_no_downstream_claim(station):
    robot, _, env = station
    plan = _held_plan(robot)
    assert robot.move_both(**plan["approach"][0]).reached
    before = env.step_count
    entry = plan["approach"][-1]
    row = robot.transfer("right", "approach", entry["left"], contact=entry["contact"], preview=True)
    assert row["feasible"] and row["predicted_reached"]
    assert row["scope"] == "approach_and_closure_clearance"
    assert "receiver_transport_checked" not in row
    assert "'plan'" in row["next"] and env.step_count == before


def test_held_transfer_requires_complete_geometry_and_budget(station):
    from GCWM.preview_search import PreviewSearchStopped

    robot, _, env = station
    plan = _held_plan(robot)
    before = env.step_count
    robot._ledger.set_context(cell=3)
    search = robot._ledger.preview_search
    search.checked = search.MAX_CANDIDATES
    with pytest.raises(PreviewSearchStopped):
        robot.transfer("right", "plan", plan, preview=True)
    assert search.stopped["reason"] == "candidate_limit"
    robot._ledger.set_context(cell=4)
    with pytest.raises(ValueError, match="carry"):
        missing = {k: v for k, v in plan.items() if k != "carry"}
        robot.transfer("right", "plan", missing, preview=True)
    robot.clear_payload("right")
    with pytest.raises(ToolError, match="current payload"):
        robot.transfer("right", "plan", plan, preview=True)
    with pytest.raises(ValueError, match="preview=True"):
        robot.transfer("right", "plan", plan)
    assert env.step_count == before


@pytest.mark.parametrize("missing", ["right_arm_joint_state", "left_ee_joint_state"])
def test_held_transfer_requires_observed_start(station, monkeypatch, missing):
    robot, _, env = station
    plan = _held_plan(robot)
    before = env.step_count
    obs = env.get_obs()
    del obs["state"][missing]
    monkeypatch.setattr(env, "get_obs", lambda: obs)
    with pytest.raises(ToolError, match="joints and gripper opening"):
        robot.transfer("right", "plan", plan, preview=True)
    assert env.step_count == before
