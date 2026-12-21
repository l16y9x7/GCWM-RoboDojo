"""Lookahead is evidence for the actor, never a precondition for movement."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM import grasp_search, transport_search
from GCWM import transport_solver as solver
from GCWM.transport_search import transport_comparison

from .test_strategy_memory import _activate
from .test_transport_preview import _sized_pick, station  # noqa: F401
from .test_transport_solver import long_part


def _setup(robot, arm="right"):
    memory = _activate(robot)
    robot._lite_mode = memory.lite_mode = True
    robot._ledger.preview_plan = lambda: dict(milestone_id=1, milestone_target="seat")
    p = _sized_pick(robot, arm)
    p["next_approach"] = None
    for segment in p["approach"] + p["carry"] + p["retreat"]:
        segment[arm]["roll"] = 0
    return p


def _failed(plan):
    bad = deepcopy(plan)
    bad["carry"][1][plan["arm"]]["xyz"][2] = 2.
    return bad


def _reminders(robot):
    return [x["previous_route"] for x in (robot._ledger.memory.notice() or {}).get("updates", ())
            if "previous_route" in x]


@pytest.mark.parametrize("arm", ["left", "right"])
def test_delivery_failure_survives_passing_lift_then_pickup_but_clears_on_complete_pass(station, arm):
    robot, _, env = station
    p = _setup(robot, arm)
    assert robot.preview_transport(**_failed(p))["failed_stage"] == "carry"
    search = robot._ledger.preview_search
    first = transport_comparison(search.transport_checks)
    assert first["variants"][0]["last_failure"] == "carry"
    assert first["variants"][0]["goal_center_xyz"] == pytest.approx(p["carry"][-1][arm]["xyz"])
    assert robot.preview_transport(**dict(p, carry=p["carry"][:1], retreat=None))["feasible"]
    assert not search.transport_passed
    assert _reminders(robot)[0]["failed_stage"] == "carry"
    robot._ledger.set_context(cell=3)
    assert robot.preview_routes([p["approach"]])["selected_index"] == 0
    assert _reminders(robot)[0]["destination_tcp"] == pytest.approx(p["carry"][-1][arm]["xyz"])
    assert robot.preview_transport(**p)["feasible"]
    assert not _reminders(robot)
    # A worse approach to the same object pose cannot undo a complete pass.
    assert not robot.preview_transport(**_failed(p))["feasible"]
    assert robot._ledger.preview_search.transport_passed
    robot._ledger.set_context(cell=4)
    robot.preview_routes([p["approach"]])
    assert not _reminders(robot) and not env.step_count


@pytest.mark.parametrize("change", ["arm", "item", "goal", "focus", "step", "guard"])
def test_unrelated_pickup_and_invalidated_plans_do_not_inherit_failure(station, change):
    robot, _, _ = station
    p = _setup(robot)
    ledger, memory = robot._ledger, robot._ledger.memory
    assert not robot.preview_transport(**_failed(p))["feasible"]
    route = p["approach"]
    if change == "goal":
        memory.sync_plan(dict(next_id=1, milestones=[dict(id=1, status="active",
                              target="lift", refs=["part"])]))
    elif change == "focus":
        ledger.set_preview_focus("part", "other purpose")
    elif change == "step":
        robot.wait(1)
    elif change == "guard":
        robot.protect("stand", [-.2, .14, .81], [.03] * 3)
    elif change == "arm":
        for s in route:
            s["left"], s["right"] = s["right"], s["left"]
        route[-1]["contact"]["arm"] = "left"
    else:
        route[-1]["contact"]["obstacle"] = "stand"
    ledger.set_context(cell=3)
    memory.pickup_options(1, [route], focus=ledger._current_preview_scope())
    assert not _reminders(robot)


def test_previews_compare_same_object_pose_only_and_ignore_writable_results(station, monkeypatch):
    robot, _, scene = station
    p = _setup(robot)
    goal = p["carry"][-1]["right"]["xyz"]
    predictions = iter(((7., 12), (1.9, 29), (1.2, 45), (0., 1)))

    def preview(tool, args):
        error, cost = next(predictions)
        x, y, z = args["carry"][-1]["right"]["xyz"]
        return dict(feasible=True, predicted_reached=True, paired_targets=cost,
                    predicted_box=dict(center=[x+error/1000, y, z], size=[.04]*3))

    monkeypatch.setattr(robot, "_checked_preview", preview)
    for _ in range(3):
        robot.preview_transport(**p).update(paired_targets=0, feasible=False)
    goal[0] += .01
    robot.preview_transport(**p)
    a, b = transport_comparison(robot._ledger.preview_search.transport_checks)["variants"]
    assert (a["preview_no"], a["paired_targets"], a["center_error_mm"]) == (2, 29, 1.9)
    assert (a["passed"], b["passed"], b["preview_no"]) == (3, 1, 4)
    assert b["goal_center_xyz"][0] - a["goal_center_xyz"][0] == pytest.approx(.01)
    assert not scene.step_count


def test_solver_can_resolve_or_report_an_earlier_delivery_failure(station):
    robot, _, scene = station
    p = _setup(robot)
    p.pop("next_approach")
    assert not robot.solve_transport(**_failed(p), allow_stage=False, allow_transfer=False)["recommended"]
    robot._ledger.set_context(cell=4)
    robot.preview_routes([p["approach"]])
    assert _reminders(robot)[0]["failed_stage"] == "carry"
    assert robot.solve_transport(**p, allow_stage=False, allow_transfer=False)["recommended"] == "direct"
    assert not _reminders(robot) and not scene.step_count


def test_failed_new_entry_does_not_erase_known_delivery_blocker_or_merge_different_support(station, monkeypatch):
    robot, _, _ = station
    p = _setup(robot)
    replies = iter(("retreat", "approach", "release"))
    monkeypatch.setattr(robot, "_checked_preview", lambda *a: dict(
        feasible=False, predicted_reached=False, failed_stage=next(replies), failed_segment=0))
    robot.preview_transport(**p)
    robot.preview_transport(**p)
    robot._ledger.memory.pickup_options(1, [p["approach"]], focus=robot._ledger._current_preview_scope())
    assert _reminders(robot)[0]["failed_stage"] == "retreat"
    p["carry"][-1]["contact"]["obstacle"] = "another_support"
    robot.preview_transport(**p)
    assert not _reminders(robot)
    rows = transport_comparison(robot._ledger.preview_search.transport_checks)["variants"]
    assert [r["checked"] for r in rows] == [2, 1]


def test_receiver_ik_orders_candidates_without_filtering_or_replacing_path_check(monkeypatch):
    attempts = []
    def solve(side, target, joints, **kw):
        attempts.append(target[0, 3])
        return SimpleNamespace(ok=target[0, 3] != 1., collides=False,
                               pos_err_m=.0001, rot_err_deg=.1, q=joints)
    def leg(x):
        return dict(left=dict(xyz=[x, 0., .9], pitch=90, yaw=0., roll=0.))
    def routes(*_):
        for x in (1., 2., 3.):
            yield "stage", dict(id=x, next_approach=dict(carry=[leg(x)], retreat=[leg(1. if x == 2 else 4.)]))
    monkeypatch.setattr(solver, "_candidates", routes)
    monkeypatch.setattr(solver.kin, "solve", solve)
    robot = SimpleNamespace(_latest_state=lambda: SimpleNamespace(arm=lambda _: SimpleNamespace(joints=[])))
    rows = list(solver._screened(None, None, "stage", "left", robot))
    assert [p["id"] for _, p in rows] == [3., 2., 1.]
    assert attempts == [1., 2., 1., 3., 4.]


def test_solver_prefers_more_accurate_full_route_and_retains_other_valid_options(station, monkeypatch):
    robot, _, env = station
    plan, zone = long_part(robot)
    goal = [-.05, -.19, .795]
    def preview(**args):
        mode = (args.get("next_approach") or {}).get("mode", "direct")
        error, steps = dict(direct=(.006, 12), stage=(.0018, 21), transfer=(.0001, 26))[mode]
        return dict(feasible=True, predicted_reached=True, paired_targets=steps,
                    receiver_transport_checked=mode != "direct",
                    predicted_box=dict(center=[goal[0] + error, *goal[1:]]))
    monkeypatch.setattr(robot, "preview_transport", preview)
    result = robot.solve_transport(**plan, receiver_grasp_zone=zone)
    assert result["recommended"] == "stage"
    assert set(result["plans"]) == {"direct", "transfer", "stage"}
    assert solver.summary("part", result)["options"]["direct"]["center_error_mm"] == 6.
    assert not env.step_count


def test_shifted_candidates_use_original_goal_and_full_route_cost(monkeypatch):
    def proposals(*args):
        for dx in (12., 6., 8.):
            yield dx, dict(proposed_center_m=[dx/1000, .1, .85], delta_xy_mm=[dx, 0.])

    def trial(robot, dx, search):
        search.count += 1
        return dict(feasible=True, predicted_reached=True,
                    stages=[dict(stage=s) for s in ("approach", "close", "carry", "release", "retreat")],
                    paired_targets={12.: 4, 6.: 20, 8.: 12}[dx],
                    predicted_box=dict(center=[dx/1000, .1, .85]))
    monkeypatch.setattr(transport_search, "alternatives", proposals)
    monkeypatch.setattr(grasp_search, "_trial", trial)
    search = SimpleNamespace(seconds=0., count=0, remaining=lambda: 3)
    best = grasp_search._complete(None, None, None, None, search)
    assert search.count == 3 and best["plan"] == best["center_error_mm"] == 6.


def test_nearest_shift_respects_rotated_wall_parts_and_not_their_hollow_parent():
    guards = dict(border=dict(center=[0., 0., .8], size=[.14, .14, .02], yaw_deg=90., parts=[
        dict(center=[sign * .065, 0., 0.], size=[.01, .14, .02]) for sign in (-1, 1)
    ] + [dict(center=[0., sign * .065, 0.], size=[.14, .01, .02]) for sign in (-1, 1)]))
    target = np.array([.05, .01, .8])
    points = list(transport_search._centers(target, np.array([.02] * 3), guards))
    assert points[0] is target
    assert points[1] == pytest.approx([.038, .01, .8])


def test_rotated_support_is_evaluated_in_its_local_axes():
    pose = dict(xyz=[.0, .0, .84], pitch=0, yaw=0, roll=0)
    plan = dict(name="top", arm="left", approach=[dict(left=pose)],
                carry=[dict(left=dict(xyz=[0., 0., .88], path="line"))])
    hit = dict(arm="left", body="payload", obstacle="base", path_progress=0.)
    boxes = dict(top=dict(center=pose["xyz"], size=[.09, .02, .04], yaw_deg=45.),
                 base=dict(center=[.0, .0, .8], size=[.12, .03, .04], yaw_deg=45.))
    assert transport_search._support(plan, hit, boxes, 1.)
    boxes["top"]["yaw_deg"] = -45.
    assert not transport_search._support(plan, hit, boxes, 1.)
