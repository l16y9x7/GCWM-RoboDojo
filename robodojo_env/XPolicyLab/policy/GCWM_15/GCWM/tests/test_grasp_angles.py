"""Optional preflight suggestions preserve the submitted result and the object frame."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM import grasp_angles as angles
from GCWM import route_options
from GCWM.hosts import robodojo_kinematics as kin

from . import test_transport_preview as fixtures
from .test_delivery_lookahead import _setup

station = fixtures.station
_step = fixtures._step


def _staged(robot, arm):
    public = _setup(robot, arm)
    public.update(retreat=None, next_approach=None)
    x, y, _ = public["carry"][-1][arm]["xyz"]
    robot.protect("stand", [x, y + 0.05, 0.790], [0.15, 0.23, 0.05], 0.0)
    stop = public["carry"][-1]
    stop[arm]["xyz"][2] = 0.848
    stop["contact"]["obstacle"] = "stand"
    rows = [_step(x, y + dy, 0.848, arm) for dy in (0.0, 0.08, 0.01)]
    for row in rows:
        row[arm]["path"] = "line"
    return public, rows


@pytest.mark.parametrize("arm", ["left", "right"])
def test_public_replay_candidate_preserves_partial_scope_and_live_state(station, arm):
    robot, host, env = station
    plan, prior = _staged(robot, arm)
    original = deepcopy((plan, host._scene))
    robot.preview_routes([prior])
    search = robot._ledger.preview_search
    n = len(robot._ledger)
    checked = search.checked
    result = robot.preview_transport(**plan)
    assert result["scope"] == "through_carry"
    assert not result["release_checked"] and not result["retreat_checked"]
    assert len(robot._ledger) == n + 1 and search.checked == checked + 1
    option = result["wrist_option"]
    assert option["goal_source"] == "prior_stroke_hypothesis"
    assert option["grip_source"] == "submitted"
    assert option["geometry_only"] and "next_move" not in result
    assert "'approach':" not in repr(option)
    assert "plan" not in search.wrist_option
    draft = option["plan"]
    assert "contact" not in draft["carry"][-1] and "contact" not in draft["retreat"][0]
    assert "grasp" in draft["approach"][-1][arm]
    passed = robot.preview_transport(**draft)
    assert passed["feasible"] and passed["predicted_reached"]
    assert search.wrist_option is None
    assert [s["stage"] for s in passed["stages"]] == list(angles._PHASES)
    assert not env.step_count and (plan, host._scene) == original
    assert not robot._grasp_checks and not robot._loaded_arms()
    search.geometry_changed()
    assert not search.wrist_option


def test_missing_or_ambiguous_prior_never_invents_an_endpoint(station):
    robot, _, env = station
    plan, prior = _staged(robot, "right")
    result = robot.preview_transport(**plan)
    assert "wrist_option" not in result and result["scope"] == "through_carry"
    assert "Carry only" in result["wrist_scope"]
    competitor = deepcopy(prior)
    competitor[1]["right"]["xyz"][1] += 0.02
    robot._ledger.set_context(cell=3)
    robot.preview_routes([prior, competitor])
    assert "wrist_option" not in robot.preview_transport(**plan) and not env.step_count


def test_ignore_stale_or_sideways_paths(station):
    robot, _, _ = station
    plan, prior = _staged(robot, "left")
    anchor = plan["carry"][-1]["left"]["xyz"]
    path = robot._parse_route(prior)[0]
    preview = SimpleNamespace(
        stateful=False, ok=True, tool="preview_routes", kwargs={"candidates": [path]}
    )
    records = [preview]
    ledger = SimpleNamespace(records=records)
    normal = np.array([0.0, 0.0, 1.0])
    assert angles._stroke(ledger, "left", anchor, normal, 0.02) is not None
    records.append(SimpleNamespace(stateful=True))
    assert angles._stroke(ledger, "left", anchor, normal, 0.02) is None
    records.pop()
    path[-1]["left"]["xyz"][0] += 0.03
    assert angles._stroke(ledger, "left", anchor, normal, 0.02) is None


@pytest.mark.parametrize("arm", ["left", "right"])
def test_grip_change_preserves_each_rigid_object_pose_and_contact_scopes(station, arm):
    robot, _, _ = station
    req = _setup(robot, arm)
    req["carry"][1][arm].update(pitch=61.0, yaw=-28.0, roll=33.0)
    req["carry"][2][arm].update(pitch=55.0, yaw=-40.0, roll=27.0)
    saved = deepcopy(req)
    entry = req["approach"][-1][arm]
    initial = angles._rotation(entry)
    grip = kin.orientation(38.0, 52.0, -11.0)
    shift = np.array([0.002, -0.003, 0.004])
    alt = angles._variant(req, initial, grip, shift, 25.0, "part_faces_hypothesis")
    for old, new in zip(req["carry"], alt["carry"], strict=True):
        expected = angles._rotation(old[arm]) @ initial.T
        actual = angles._rotation(new[arm]) @ grip.T
        assert np.allclose(expected, actual)
        center = np.asarray(entry["xyz"]) + [0.012, -0.009, -0.004]
        before = old[arm]["xyz"] + expected @ (center - entry["xyz"])
        after = new[arm]["xyz"] + actual @ (center - entry["xyz"] - shift)
        assert np.allclose(before, after)
        assert old.get("contact") == new.get("contact")
    assert "grasp" not in alt["approach"][-1][arm] and req == saved


def test_failure_survives_a_missing_or_partial_trial(station, monkeypatch):
    robot, _, _ = station
    plan, _ = _staged(robot, "left")
    plan["carry"][-1]["left"]["xyz"][1] = 0.7
    plan["retreat"] = [_step(-0.08, 0.7, 0.92, "left")]
    count = []

    def probe(req):
        count.append(req)
        return dict(feasible=True, predicted_reached=True, stages=[dict(stage="carry")])

    probe.joints = {"left": [0.0] * 6}
    monkeypatch.setattr(route_options, "transport_probe", lambda _: probe)
    monkeypatch.setattr(angles, "_screen", lambda *_: True)
    result = robot.preview_transport(**plan)
    assert not result["feasible"] and "wrist_option" not in result
    assert len(count) == 2
    assert "wrist_option" not in robot.preview_transport(**plan)
    assert len(count) == 2


def test_coarse_guard_or_unmatched_faces_do_not_author_new_contacts(station):
    robot, _, _ = station
    plan = _setup(robot, "left")
    pose = plan["approach"][-1]["left"]
    plan["gap_mm"] = plan.get("gap_mm", 40.0)
    box = dict(center=pose["xyz"], size=[0.04, 0.03, 0.06])
    basis = angles._rotation(pose)
    assert len(list(angles._sites(plan, box, basis))) == 1
    box["parts"] = [dict(center=[0.0, 0.0, 0.0], size=box["size"])]
    sites = list(angles._sites(plan, box, basis))
    assert len(sites) == 2 and sites[1][2] == 30.0
    box["parts"][0]["size"] = [0.03, 0.03, 0.06]
    assert len(list(angles._sites(plan, box, basis))) == 1


@pytest.mark.parametrize("error,turn", [(0.0, 0.0), (0.05, 0.0), (0.0, 30.0)])
def test_only_a_matching_final_pose_can_be_offered(station, monkeypatch, error, turn):
    robot, _, _ = station
    public = _setup(robot, "right")
    req = dict(
        object_name="part",
        arm="right",
        gap_mm=40.0,
        **{k: robot._parse_route(public[k])[0] for k in ("approach", "carry", "retreat")},
    )
    supplied = req["carry"][-1]["right"]["xyz"]

    def probe(plan):
        assert plan["carry"][-1]["right"]["xyz"] == supplied
        return dict(
            feasible=True,
            predicted_reached=True,
            paired_targets=86,
            stages=[dict(stage=s) for s in angles._PHASES],
            predicted_box=dict(center=np.add(supplied, [error, 0.0, 0.0]), yaw_deg=turn),
        )

    probe.joints = {"right": [0.0] * 6}
    monkeypatch.setattr(route_options, "transport_probe", lambda _: probe)
    monkeypatch.setattr(angles, "_screen", lambda *_: True)
    original = dict(feasible=False, predicted_reached=False, reason="out of reach")
    result = angles.advise_transport(robot, req, original)
    assert ("wrist_option" in result) == (not error and not turn)
    assert "wrist_option" not in original and result["reason"] == "out of reach"
    assert not result["feasible"]


def test_single_transport_solve_reports_partial_and_does_not_dispatch_the_suggestion(station):
    robot, _, env = station
    plan, prior = _staged(robot, "left")
    robot.preview_routes([prior])
    checked = robot._ledger.preview_search.checked
    answer = robot.solve_moves([plan])
    preview = answer["preview"]
    assert answer["selected_index"] == 0 and answer["motion"] is None
    assert answer["next_move"] == plan["approach"][0]
    assert preview["scope"] == "through_carry" and preview["wrist_scope"]
    assert not preview["release_checked"] and not preview["retreat_checked"]
    assert preview["wrist_option"]["goal_source"] == "prior_stroke_hypothesis"
    assert robot._ledger.preview_search.checked == checked + 1
    assert not env.step_count


def test_single_failure_retains_advice_and_batch_success_supersedes_it(station, monkeypatch):
    robot, _, env = station
    plan = _setup(robot, "left")
    goal = plan["carry"][-1]["left"]["xyz"]
    calls = []

    def probe(req):
        calls.append(req)
        return dict(
            feasible=True,
            predicted_reached=True,
            paired_targets=62,
            stages=[dict(stage=s) for s in angles._PHASES],
            predicted_box=dict(center=goal),
        )

    probe.joints = {"left": [0.0] * 6}
    monkeypatch.setattr(route_options, "transport_probe", lambda _: probe)
    monkeypatch.setattr(angles, "_screen", lambda *_: True)
    fail = dict(
        feasible=False,
        predicted_reached=False,
        reason="out of reach",
        failed_stage="carry",
        failed_segment=2,
    )
    results = iter([fail.copy(), fail.copy(), dict(feasible=True, predicted_reached=True)])
    monkeypatch.setattr(robot, "_checked_preview", lambda *_: next(results))
    search = robot._ledger.preview_search
    single = robot.solve_moves([plan], execute=True)
    assert single["selected_index"] is None and single["motion"] is None
    assert single["failure"]["wrist_option"]["goal_source"] == "submitted"
    assert not search.single_transport and search.wrist_option and len(calls) == 1
    second = deepcopy(plan)
    second["approach"][0]["left"]["speed"] = 0.65
    search.wrist_probed = False
    solved = robot.solve_moves([plan, second])
    assert solved["selected_index"] == 1 and solved["failure"] is None
    assert not search.wrist_option and not search.wrist_probed and len(calls) == 1
    assert not env.step_count
