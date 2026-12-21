"""Failed hypotheses are useful diagnostics, never live grasp evidence."""

import json
from copy import deepcopy

import numpy as np
import pytest

from GCWM.grasp_geometry import assess_grasp
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_tools as tools

from .test_entry_clearance import REST, _vertical
from .test_strategy_memory import _activate
from .test_transport_preview import _sized_pick, station  # noqa: F401


@pytest.mark.parametrize("depth", [21.01, -18.02])
def test_failed_pad_fit_retains_the_same_signed_interval_in_an_arbitrary_frame(depth):
    tcp = np.array([.183, -.123, .968])
    rot = kin.orientation(33, -16, 78)
    points = tcp + np.array([[depth, -13, 0], [depth, 13, 0]]) @ rot.T / 1000
    grasp = dict(contacts=points.tolist(), width_mm=46.5, error_mm=1.6)
    info = {}
    issue, note = assess_grasp(grasp, tcp, rot, 50.5, lite_mode=True, diagnostics=info)
    assert issue and note is None and info["code"] == "pad_depth"
    assert info["checked_tcp_xyz"] == pytest.approx(tcp)
    assert info["axis"] == pytest.approx(rot[:, 0], abs=.0001)
    lo, hi = info["tcp_shift_mm"]
    assert f"[{lo:g}, {hi:g}]" in issue and lo <= hi and lo * depth > 0
    for delta in (lo, hi):
        assert assess_grasp(grasp, tcp + delta * rot[:, 0] / 1000, rot, 50.5) == (None, None)
    assert info["contact_span_mm"] == 26 and info["required_gap_mm"] == 49.7
    assert info["declared_width_mm"] == 46.5 and info["entry_gap_mm"] == 50.5
    assert "held_span_mm" not in info
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize("arm", kin.ARMS)
def test_preview_sweep_retains_segment_origin_and_obstruction_in_both_interfaces(arm):
    p, scene, pair = _vertical(arm)
    result = tools.preview_both(p, REST, scene=scene, **pair)
    route = tools.preview_routes(p, REST, [[pair]], scene=scene)["routes"][0]
    hit = result["collision"]
    info = result["grasp_constraints"]
    assert not result["feasible"] and not p.env.actions
    assert route["grasp_constraints"] == info
    assert info["arm"] == arm and info["hand_section"] == hit["hand_section"] == "finger_base"
    assert info["code"] == hit["entry"]["status"] == "blocked_before_contact"
    assert info["blocked_tcp_xyz"] == hit["tcp_xyz"] and info["obstacle"] == hit["obstacle"]
    distance = np.dot(np.subtract(info["blocked_tcp_xyz"], info["from_xyz"]), info["axis"]) * 1000
    assert distance == pytest.approx(info["blocked_at_mm"], abs=.003)
    assert info["blocked_at_mm"] < info["pad_advance_mm"][0] < info["pad_advance_mm"][1]
    assert "tcp_shift_mm" not in info


@pytest.mark.parametrize("arm", kin.ARMS)
@pytest.mark.parametrize("lite", [False, True])
def test_lite_transport_failure_reaches_memory_without_creating_live_evidence(station, arm, lite):  # noqa: F811
    robot, _, env = station
    memory = _activate(robot)
    robot._lite_mode = memory.lite_mode = lite
    plan = _sized_pick(robot, arm)
    entry = plan["approach"][-1][arm]
    for row in entry["grasp"]["contacts"]:
        row[2] -= .015
    outcome = robot.preview_transport(**plan)
    info = deepcopy(outcome["grasp_constraints"])
    assert info["code"] == "pad_depth"
    if lite:
        assert outcome["predicted_reached"] and not outcome["grasp_verified"]
        assert "depth" in outcome["grasp_warnings"][arm]
    else:
        assert outcome["failed_stage"] == "approach"
    assert info["entry_gap_mm"] == 54 and info["held_span_mm"] == 40
    assert info["required_gap_mm"] == pytest.approx(42, abs=.2)
    assert robot._ledger.records[-1].summary["grasp_constraints"] == info
    snapshot = memory.version
    key = f"transport/O1/{arm}/" + ("passed" if lite else "blocked")
    first = robot.memory("part")["facts"][key]
    if lite:
        assert "reason" not in first and first["grasp_warnings"] == outcome["grasp_warnings"]
    else:
        assert len(first["reason"]) == 150
    assert first["grasp_constraints"] == info
    assert first["geometry_only"] and "measured_gap_mm" not in first
    outcome["grasp_constraints"].clear()
    context = memory.review_context(1)["strategy_history"][0]
    assert context["grasp_constraints"] == info
    context["grasp_constraints"].clear()

    # An incompatible assumed held span is a separate cause at a different phase.
    for row in entry["grasp"]["contacts"]:
        row[2] += .015
    plan["gap_mm"] = 51
    for _ in range(2):
        result = robot.preview_transport(**plan)
        if lite:
            assert result["predicted_reached"] and not result["grasp_verified"]
            assert "held_span_mm" in result["grasp_warnings"][arm]
        else:
            assert result["failed_stage"] == "close"
        current = result["grasp_constraints"]
        assert current["code"] == "held_span_mismatch" and current["held_span_mm"] == 51
        assert current["contact_span_mm"] == pytest.approx(40, abs=.1)
        assert "tcp_shift_mm" not in current
    if lite:
        assert "grasp_trials" not in robot.memory("part")["facts"][key]
        assert f"transport/O1/{arm}/blocked" not in robot.memory("part")["facts"]
    else:
        trials = robot.memory("part")["facts"][key]["grasp_trials"]
        assert trials["count"] == 3 and trials["other_failure"]["tcp_shift_mm"] == info["tcp_shift_mm"]
        assert trials["min_max"] == dict(entry_gap_mm=[54, 54], held_span_mm=[40, 51], declared_width_mm=[40, 40])
    assert memory.read("part", snapshot)["facts"][key] == first
    robot.protect("stand", [0., .18, .85], [.02] * 3)
    robot.preview_transport(**plan)
    assert "grasp_trials" not in robot.memory("part")["facts"][key]
    plan["gap_mm"] = 40
    success = robot.preview_transport(**plan)
    assert success["predicted_reached"] and "grasp_constraints" not in success
    assert not memory._holds and not robot._grasp_checks and not env.step_count


def test_narrow_gap_does_not_infer_a_safe_depth(station):  # noqa: F811
    robot, _, env = station
    plan = _sized_pick(robot)
    plan["approach"][-1]["right"]["grasp"]["width_mm"] = 59
    result = robot.preview_transport(**plan)
    info = result["grasp_constraints"]
    assert info["code"] == "insufficient_gap" and info["required_gap_mm"] >= 61
    assert info["held_span_mm"] == 40 and info["entry_gap_mm"] == 54
    assert not env.step_count and "tcp_shift_mm" not in info


def test_mixed_fit_failure_keeps_primary_cause_without_a_stale_axial_solution():
    grasp = dict(contacts=[[.015, -.01, 0.], [.015, .01, 0.]], width_mm=20, error_mm=1)
    info = {}
    assess_grasp(grasp, np.zeros(3), np.eye(3), 30., diagnostics=info)
    assert "tcp_shift_mm" in info
    grasp["contacts"][1][2] = .009
    issue, _ = assess_grasp(grasp, np.zeros(3), np.eye(3), 30., diagnostics=info)
    assert "depth" in issue and info["code"] == "pad_depth" and info["also"] == "transverse"
    assert "tcp_shift_mm" not in info
