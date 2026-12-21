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


def _receiver_entry(robot, giver="right"):
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    plan = _held_plan(robot, giver)
    assert robot.move_both(**plan["approach"][0]).reached
    entry = plan["approach"][-1]
    peer = entry["contact"]["arm"]
    entry[peer]["path"] = "line"
    robot._ledger.set_context(cell=3)
    row = robot.preview_both(**entry)
    assert row["predicted_reached"] and "transfer_check" not in row
    assert robot._ledger.preview_search.transfer_check is None
    axis = kin.fk(peer, row["final_joints"][peer])[:3, 1]
    xyz = np.asarray(entry[peer]["xyz"])
    entry[peer]["grasp"] = dict(contacts=[(xyz + t * axis).tolist() for t in (-.02, .02)],
                                width_mm=40, error_mm=1)
    robot._ledger.set_context(cell=4)
    return entry


@pytest.mark.parametrize("giver", ["left", "right"])
def test_ordinary_preview_reports_only_transfer_endpoint_geometry(station, giver):
    robot, _, env = station
    entry = _receiver_entry(robot, giver)
    peer = entry["contact"]["arm"]
    before = env.step_count
    row = robot.preview_both(**entry)
    assert row["predicted_reached"], row
    check = row["transfer_check"]
    assert check["within_2_mm"] and check["closure_clear"] and check["receiver"] == peer
    assert check["position_error_mm"] <= 2 and check["path"] == "line"
    assert robot._ledger.preview_search.checked == 1
    explicit = robot.transfer(giver, "approach", entry[peer], contact=entry["contact"], preview=True)
    assert explicit["predicted_reached"] and "transfer_check" not in explicit
    assert getattr(robot, "_handoff_contact", None) is None and env.step_count == before


def test_ordinary_default_path_explicit_in_receiver_advice(station):
    robot, _, env = station
    entry = _receiver_entry(robot)
    entry["left"].pop("path")
    before = env.step_count
    check = robot.preview_both(**entry)["transfer_check"]
    assert check["path"] == "auto"
    advice = robot._ledger.preview_search.receiver_advice(repr(check))
    assert "path='auto'" in advice["next"]
    assert "path" not in entry["left"] and env.step_count == before


@pytest.mark.parametrize("failure", ["closure", "position"])
def test_transfer_advice_never_overrules_ordinary_routes_or_solve(station, monkeypatch, failure):
    from GCWM.hosts import robodojo_tools as tools

    robot, _, env = station
    entry = _receiver_entry(robot)
    before = env.step_count
    normal = deepcopy(entry)
    normal["left"]["xyz"][0] += .005
    for point in normal["left"]["grasp"]["contacts"]:
        point[0] += .005
    tcp = tools._tcp
    sweep = tools._path_issue

    def near(q):
        return np.linalg.norm(np.asarray(tcp("left", q)) - entry["left"]["xyz"]) < .002

    def biased(arm, q):
        if arm == "left" and near(q):
            return np.asarray(entry["left"]["xyz"]) + [.00379, 0, 0]
        return tcp(arm, q)

    def blocked(primitives, start, target, spans, **kwargs):
        if kwargs.get("progress") == (1., 1.) and near(target["left"]):
            return "test obstruction"
        return sweep(primitives, start, target, spans, **kwargs)

    if failure == "position":
        monkeypatch.setattr(tools, "_tcp", biased)
    else:
        monkeypatch.setattr(tools, "_path_issue", blocked)
    rows = robot.preview_routes([[entry], [normal]])
    assert rows["selected_index"] == 0 and rows["next_move"] == entry
    assert rows["transfer_check"]["passing_indices"] == [1], rows
    first = rows["routes"][0]["transfer_check"]
    assert first["within_2_mm"] is (failure != "position")
    assert first["closure_clear"] is (failure != "closure")
    if failure == "position":
        assert first["position_error_mm"] == 3.79
    else:
        assert first["closure_issue"] == "test obstruction"
    assert robot._ledger.preview_search.transfer_check["preview_number"] == 2
    for candidates in ([entry, normal], [[entry], [normal]]):
        solve = robot.solve_moves(candidates)
        assert solve["checked"] == 1 and solve["selected_index"] == 0
        assert solve["preview"]["transfer_check"] == first and solve["next_move"] == entry
    skill = robot.transfer("right", "approach", entry["left"],
                           contact=entry["contact"], preview=True)
    # The hand can approach before System 2 decides whether to close.
    assert skill["feasible"] and skill["scope"] == "approach_only" and env.step_count == before


def test_failed_entry_gets_optional_full_preview_before_any_transfer(station, tmp_path):
    robot, _, env = station
    entry = _receiver_entry(robot)
    before = env.step_count
    entry["left"]["xyz"][0] = -2.
    cells = ArmToolkit(robot, workspace=tmp_path / "work", images="none", feedback="pure")
    code = f"s=robo.solve_moves([{entry!r}]); print(s['selected_index'])"
    wire = cells.execute_tool("python", {"code": code}).result
    assert "None" in wire["stdout"] and "motion" not in wire, wire
    assert "transfer('right', 'plan'" in wire["transfer_check"]["next"]
    assert "within_2_mm" not in wire["transfer_check"] and env.step_count == before


def test_only_offer_pitch_that_passes_real_transfer_within_original_pose_tolerance(station, monkeypatch):
    from GCWM.hosts import robodojo_tools as tools

    robot, _, env = station
    entry = _receiver_entry(robot)
    arm = entry["left"]
    arm.update(pitch=88, roll=0, angle_tol_deg=4)
    before = deepcopy((entry, env.step_count))
    tcp = tools._tcp

    def off_center(side, q):
        point = tcp(side, q)
        pitch = kin.angles(kin.fk(side, q)[:3, :3])[0]
        if side == "left" and abs(pitch - 88) < .8 and abs(point[2] - arm["xyz"][2]) < .002:
            return (np.array(arm["xyz"]) + [.003, 0, 0]).tolist()
        return point

    monkeypatch.setattr(tools, "_tcp", off_center)
    report = robot.solve_moves([entry])
    check = report["preview"]["transfer_check"]
    option = check["optional_pitch"]
    assert report["checked"] == 1 and report["next_move"] == entry
    assert not check["within_2_mm"] and option["position_error_mm"] <= 2
    assert option["original_angle_error_deg"] <= 4 and option["closure_clear"]
    assert robot.transfer("right", "approach", dict(arm, pitch=option["pitch"]),
                          contact=entry["contact"], preview=True)["predicted_reached"]
    assert (entry, env.step_count) == before
    # No pitch option may claim closure_clear if only its approach is clear.
    monkeypatch.setattr(tools, "_closure_issue", lambda *args: "test obstruction")
    assert "optional_pitch" not in robot.preview_both(**entry)["transfer_check"]
    arm["angle_tol_deg"] = 1
    assert "optional_pitch" not in robot.preview_both(**entry)["transfer_check"]
    arm.pop("pitch")
    arm["angle_tol_deg"] = 4
    assert "optional_pitch" not in robot.preview_both(**entry)["transfer_check"]


@pytest.mark.parametrize("show", ["print(str(q)[:4900])", "print(q['selected_index'])"])
def test_solve_first_leg_keeps_one_forecast_without_authorizing_transfer(station, tmp_path, show):
    robot, _, env = station
    entry = _receiver_entry(robot)
    start = robot.state().arm("left").tcp_pos
    first = _step(start[0], start[1], start[2] + .012, arm="left")
    first["left"]["yaw"] = 90
    before = env.step_count
    cells = ArmToolkit(robot, workspace=tmp_path / "work", images="none", feedback="pure")
    code = f"q=robo.solve_moves([[{first!r},{entry!r}]],execute=True); {show}"
    wire = cells.execute_tool("python", {"code": code}).result
    assert wire["motion"]["reached"] and env.step_count > before, wire
    assert "transfer('right', 'plan'" in wire["transfer_check"]["next"]
    assert getattr(robot, "_handoff_contact", None) is None
    if "str(q)" in show:
        assert wire["stdout"].index("'transfer_check'") < wire["stdout"].index("'motion'")
        assert "closure_clear" not in wire["transfer_check"]
    else:
        assert wire["transfer_check"]["source"] == "candidate 0 before first move"
        assert wire["transfer_check"]["closure_clear"]
    assert "transfer_check" not in cells.execute_tool("python", {"code": "print(1)"}).result


def test_only_one_optional_probe_per_batch_and_host_cancellation_propagates(station, monkeypatch):
    from GCWM.hosts import robodojo_tools as tools
    from GCWM.hosts.robodojo_native import Cancelled

    robot, host, _ = station
    entry = _receiver_entry(robot)
    calls = []

    def no_pose(*args):
        calls.append(args[-1])
        raise RuntimeError("probe unavailable")

    monkeypatch.setattr(tools, "_receiver_position", lambda *args: (None, False, 3.))
    monkeypatch.setattr(tools, "_receiver_option", no_pose)
    report = robot.preview_routes([[entry]] * 4)
    assert calls == ["left"] and report["selected_index"] == 0
    assert all(row["feasible"] and "optional_pitch" not in row["transfer_check"]
               for row in report["routes"])
    with monkeypatch.context() as changes:
        def cancelled(*args):
            raise Cancelled()

        changes.setattr(tools, "_receiver_option", cancelled)
        route, _ = robot._parse_route([entry])
        with pytest.raises(Cancelled):
            tools.preview_both(host._primitives, {a: [0.] * 6 for a in kin.ARMS},
                               scene=host._scene, **route[0])
    monkeypatch.setattr(tools, "_closure_issue", no_pose)
    row = robot.preview_both(**entry)
    assert row["predicted_reached"] and "transfer_check" not in row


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
