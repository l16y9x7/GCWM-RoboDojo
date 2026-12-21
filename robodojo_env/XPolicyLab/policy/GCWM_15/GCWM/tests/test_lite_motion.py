"""Run lite and standard motion policies against the same native offline host."""

# Imported pytest fixtures are injected by their argument names.
# ruff: noqa: F811

import numpy as np
import pytest

from GCWM._backend import GraspEvidenceRequired
from GCWM.arms import ArmToolkit
from GCWM.gripper import opening_for_gap

from .test_flat_release import _delayed_flat_open, placement  # noqa: F401
from .test_insertion_preview import _register
from .test_iteration_previews import _check, _enable, _rows
from .test_release_preview import _both_previews, _open
from .test_robodojo_colour import (  # noqa: F401
    _grasp_entry,
    _insert_marks,
    _measured_insert_case,
    precision_pick,
    world,
)


@pytest.mark.parametrize("lite", [False, True])
def test_measured_approach_and_flat_release(precision_pick, lite):
    robot, scene, _ = precision_pick
    robot._lite_mode = lite
    assert robot.move_to(arm="right", **_grasp_entry()).reached
    close = dict(left=dict(hold=True), right=dict(gripper=robot.CLOSE))
    assert robot.preview_both(**close)["feasible"] is lite
    before = scene.step_count
    if not lite:
        with pytest.raises(GraspEvidenceRequired):
            robot.set_gripper("right", robot.CLOSE)
        assert scene.step_count == before
        return
    assert robot.set_gripper("right", robot.CLOSE).steps_used
    robot.payload("right", [.03, .03, .02])
    assert "right" in robot._precision_release_arms
    _both_previews(robot, _open(robot), True)
    waypoint = dict(left=dict(hold=True), right=dict(xyz=robot.state().right.tcp_pos))
    route = robot.preview_routes([[waypoint, _open(robot)]])
    assert route["routes"][0]["predicted_reached"]
    before = scene.step_count
    moving = _open(robot, xyz=np.add(robot.state().right.tcp_pos, [0, 0, .02]))
    _both_previews(robot, moving, True)
    assert scene.step_count == before
    assert robot.move_both(**moving).reached
    robot.wait(3)
    assert robot.state().right.gripper == pytest.approx(1.)
    assert "right" not in robot._precision_release_arms


@pytest.mark.parametrize("failure", ["dispute", "depth", "narrow", "review"])
def test_lite_close_requires_consistent_geometry(precision_pick, failure):
    """Consistency is required for a positive review, not to attempt the motion."""
    robot, scene, _ = precision_pick
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    assert robot.move_to(arm="right", **_grasp_entry()).reached
    if failure == "depth":
        assert robot.move_to(np.add(robot.state().right.tcp_pos, [0, 0, .009])).reached
    if failure == "dispute":
        action = robot.move_to(arm="right", **_grasp_entry(depth=.007))
        assert action.reached and not action.blocked and "depth" in action.note
    elif failure == "review":
        assert robot.grasp_check("right", aligned=False)["status"] == "needs_view"
    spec = dict(gripper=robot.OPEN, gap_mm=25) if failure == "narrow" else dict(gripper=robot.CLOSE)
    before = scene.step_count
    preview = robot.preview_both(dict(hold=True), spec)
    assert preview["feasible"] and preview["predicted_reached"] and preview["grasp_warnings"]["right"]
    assert scene.step_count == before
    assert robot.move_both(dict(hold=True), spec).reached
    assert scene.step_count > before


def test_lite_omitted_step_still_requires_current_delivered_camera(precision_pick):
    robot, scene, evidence = precision_pick
    robot._lite_mode = True
    marks = evidence("right")
    step = marks.pop("step")
    wrong = robot.grasp_check("right", **dict(marks, camera="cam_left_wrist"))
    stale = robot.grasp_check("right", step=step + 1, **marks)
    for report in (wrong, stale):
        assert not report["ready"] and report["grasp_warnings"]["right"]
    assert robot.grasp_check("right", **marks)["step"] == step
    assert scene.step_count == 0


def test_lite_geometry_replaces_only_redundant_pad_text(precision_pick):
    robot, scene, _ = precision_pick
    robot._lite_mode = True
    assert robot.move_to(arm="right", **_grasp_entry()).reached
    before = scene.step_count
    assert robot.grasp_check("right")["basis"] == "measured_geometry"
    assert robot.grasp_check("right", aligned=True)["status"] == "ready"
    review = robot.grasp_check("right", aligned=True, grasp=_grasp_entry(depth=.007)["grasp"])
    assert not review["ready"] and review["status"] == "needs_review"
    assert "depth" in review["grasp_warnings"]["right"]
    assert robot.preview_both(dict(hold=True), dict(gripper=robot.CLOSE))["feasible"]
    assert scene.step_count == before
    assert robot.set_gripper("right", robot.CLOSE).steps_used


@pytest.mark.parametrize("pair", [True, False])
@pytest.mark.parametrize("problem", ["depth", "width", "unmeasured", "transverse", "opposition", "moving_close"])
def test_lite_pad_fit_is_advice_on_route_and_dispatch(precision_pick, pair, problem):
    robot, scene, _ = precision_pick
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    entry = _grasp_entry(depth=.012 if problem == "depth" else 0., gap=25 if problem == "width" else 52)
    if problem == "unmeasured":
        del entry["grasp"]
    elif problem == "transverse":
        entry["grasp"]["contacts"][:, 1] += .034
    elif problem == "opposition":
        entry["grasp"]["contacts"][0, 0] = entry["grasp"]["contacts"][1, 0] + .002
        entry["gap_mm"] = 88
    elif problem == "moving_close":
        robot.grasp_check("right", aligned=False)
        entry["gripper"] = robot.CLOSE
        del entry["gap_mm"]
    segment = dict(left=dict(hold=True), right=entry)
    route = robot.preview_routes([[segment]])
    assert route["selected_index"] == 0
    for preview in (robot.preview_both(**segment), route["routes"][0]):
        assert preview["feasible"] and preview["predicted_reached"]
        assert preview["grasp_warnings"]["right"]
    assert scene.step_count == 0
    result = robot.move_both(**segment).right if pair else robot.move_to(arm="right", **entry)
    assert result.reached and not result.blocked and result.note and scene.step_count > 0
    if problem != "moving_close":
        assert robot.set_gripper("right", robot.CLOSE).steps_used > 0


def test_lite_close_after_cancel_keeps_physical_limits(precision_pick):
    robot, scene, _ = precision_pick
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    assert robot.move_to(arm="right", **_grasp_entry()).reached
    report = robot.grasp_check("right", grasp=_grasp_entry(depth=.012)["grasp"])
    assert not report["ready"] and "depth" in report["grasp_warnings"]["right"]
    robot.grasp_check("right", cancel=True)
    before = scene.step_count
    with pytest.raises(ValueError, match="88"):
        robot.set_gripper("right", robot.OPEN, gap_mm=90)
    below = _grasp_entry(depth=.012)
    below["xyz"][2] = .72
    assert not robot.preview_both(dict(hold=True), below)["feasible"]
    assert not robot.move_to(arm="right", **below).reached
    assert scene.step_count == before
    assert robot.set_gripper("right", robot.CLOSE).steps_used


@pytest.mark.parametrize("pair", [True, False])
def test_lite_marginal_grasp_reaches_and_closes_with_advice(precision_pick, tmp_path, pair):
    robot, scene, _ = precision_pick
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    hold = dict(hold=True)
    entry = _grasp_entry(depth=.0045)
    approach = dict(left=hold, right=entry)
    close = dict(left=hold, right=dict(gripper=robot.CLOSE))
    routes = robot.preview_routes([[approach], [dict(left=hold, right=_grasp_entry())]])
    assert routes["selected_index"] == 0
    assert "grasp_warnings" not in routes["routes"][1]
    for result in (robot.preview_both(**approach), routes["routes"][0]):
        assert result["predicted_reached"] and "depth" in result["grasp_warnings"]["right"]
    assert scene.step_count == 0
    move = robot.move_both(**routes["next_move"]).right if pair else robot.move_to(arm="right", **entry)
    assert move.reached and "depth" in move.note
    assert robot.grasp_check("right")["status"] == "ready"
    for report in (robot.preview_both(**close), robot.preview_routes([[close]])["routes"][0]):
        assert report["feasible"] and "depth" in report["grasp_warnings"]["right"]
    toolkit = ArmToolkit(robot, workspace=tmp_path / "work", images=False, feedback="pure")
    code = ("robo.move_both(dict(hold=True), dict(gripper=robo.CLOSE))" if pair
            else "robo.set_gripper('right', robo.CLOSE)")
    before = scene.step_count
    response = toolkit.execute_tool("python", {"code": code}).result
    assert scene.step_count > before and not response.get("motion_pause"), response
    assert "depth" in response["grasp_warnings"]["right"]


def test_lite_live_margin_after_entry_and_new_contradiction(precision_pick, tmp_path):
    robot, scene, evidence = precision_pick
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    assert robot.move_to(arm="right", **_grasp_entry()).reached
    measured = _grasp_entry(depth=.0045)["grasp"]
    result = robot.grasp_check("right", grasp=measured, **evidence("right"))
    assert result["status"] == "ready" and "depth" in result["grasp_warnings"]["right"]
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images=False, feedback="pure")
    response = tools.execute_tool("python", {"code": "review = robo.grasp_check('right')"}).result
    assert "depth" in response["grasp_warnings"]["right"] and "motion_pause" not in response
    before = scene.step_count
    coords = _grasp_entry(depth=.0065)["grasp"]["contacts"].tolist()
    code = (f"g=dict(contacts={coords},width_mm=43,error_mm=1)\n"
            "review=robo.grasp_check('right', aligned=True, grasp=g)\n"
            "print(review['ready'])\n"
            "robo.set_gripper('right', robo.CLOSE)")
    response = tools.execute_tool("python", {"code": code}).result
    assert "False" in response["stdout"] and "depth" in response["grasp_warnings"]["right"]
    assert "motion_pause" not in response and "exception" not in response
    assert scene.step_count > before


def test_lite_failed_support_recheck_does_not_freeze_opening(placement, monkeypatch):
    """The check itself does not advance physics or cancel the actor's request."""
    robot, scene, marks = placement
    robot._lite_mode = True
    _delayed_flat_open(placement, monkeypatch)
    bad = dict(marks(), edges={"near": [65, 130], "far": [80, 150]})
    report = robot.contact_check("right", "release", **bad)
    assert report["status"] == "uncertain" and not report["contact_verified"]
    before = scene.step_count
    _both_previews(robot, _open(robot), True)
    assert scene.step_count == before
    robot.wait(3)
    assert scene.grip["right"] == pytest.approx(1.)
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize("paired", [False, True])
def test_lite_measured_insert_keeps_alignment_and_seat_checks(world, tmp_path, paired):
    robot, _, scene, tips, entries, args = _measured_insert_case(world, tmp_path, paired=paired)
    robot._lite_mode = True
    marks = _insert_marks(robot, tips, entries)
    before = scene.step_count
    uncertain = robot.insert(**dict(args, pixel_error_px=2.), **marks, preview=True)
    assert uncertain["alignment"] == "uncertain" and uncertain["feasible"]
    assert uncertain["fit_warning"] and not uncertain["steps_used"]
    if paired:
        missing = dict(first=marks["paired_views"]["first"])
        assert not robot.insert(**args, paired_views=missing)["steps_used"]
    preview = robot.insert(**args, **marks, preview=True)
    assert preview["feasible"] and preview["phase"] == "advance"
    assert scene.step_count == before
    result = robot.insert(**args, **marks)
    assert result["steps_used"] and result["reached"]
    assert result["status"] == "needs_verification" and result["alignment"] == "aligned"
    before = scene.step_count
    _both_previews(robot, _open(robot), True)
    assert scene.step_count == before
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def test_lite_axial_request_moves_but_does_not_certify_lateral_miss(world, tmp_path):
    robot, scene, _, entry = _register(world, tmp_path)
    robot._lite_mode = True
    args = dict(target=entry + [.008, 0., 0.], depth=.012, direction=[0, 0, -1],
                tip_offset=[0, 0, -.01], tolerance=.003)
    start = scene.step_count
    before = robot.insert(**args, preview=True)
    assert before["feasible"] and not before["predicted_reached"] and scene.step_count == start
    after = robot.insert(**args)
    assert not after["blocked"] and not after["reached"] and after["lateral_error"] > .003
    assert scene.step_count > start and "right" not in robot._release_supports
    assert not robot._ledger.motion_pause


def test_lite_unmeasured_insert_uses_requested_geometry(world, tmp_path):
    robot, scene, _, entry = _register(world, tmp_path)
    robot._lite_mode = True
    args = dict(target=entry, depth=.012, direction=[0, 0, -1], tip_offset=[0, 0, -.01])
    start = scene.step_count
    preview = robot.insert(**args, preview=True)
    assert preview["feasible"] and preview["predicted_reached"]
    assert scene.step_count == start
    assert robot.insert(**args)["steps_used"]


@pytest.mark.parametrize("obstacle", [False, True])
def test_lite_uncertain_alignment_uses_requested_axis_and_checks_sweep(world, tmp_path, obstacle):
    robot, _, scene, tips, entries, args = _measured_insert_case(world, tmp_path, paired=False)
    robot._lite_mode = True
    if obstacle:
        robot.protect("wall", robot.state().right.tcp_pos, [.06] * 3, margin=0)
    start = scene.step_count
    result = robot.insert(**dict(args, pixel_error_px=2.), **_insert_marks(robot, tips, entries))
    assert result["alignment"] == "uncertain" and result["fit_warning"]
    assert "right" not in robot._release_supports
    if obstacle:
        assert result["collision"]["obstacle"] == "wall" and scene.step_count == start
    else:
        assert result["reached"] and scene.step_count > start
        assert result["status"] == "needs_verification"


def test_lite_current_measured_insert_supersedes_incomplete_marks(world, tmp_path):
    robot, _, scene, tips, entries, args = _measured_insert_case(world, tmp_path, paired=True)
    robot._lite_mode = True
    marks = _insert_marks(robot, tips, entries)
    before = scene.step_count
    ledger = _enable(robot, tmp_path)
    review = robot.contact_check("right", "insert", step=args["step"], edges={})
    assert review["status"] == "uncertain" and not review["contact_verified"]
    preview = robot.insert(**args, **marks, preview=True)
    assert preview["feasible"] and preview["predicted_reached"]
    _check(ledger, _rows(ledger)[-1], [preview])
    assert scene.step_count == before
    assert robot.insert(**args, **marks)["reached"]
    assert not ledger.motion_pause
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def test_lite_measured_insert_reports_drop_without_certifying_seat(world, tmp_path, monkeypatch):
    scene, _, _ = world
    observe = scene.get_obs
    loss = None

    def feedback():
        if loss is None or scene.step_count < loss:
            scene.grip["right"] = max(scene.grip["right"], opening_for_gap(18))
        obs = observe()
        obs["additional_info"] = {"custom_benchmark": {"benchmark_id": "custom10"}}
        return obs

    monkeypatch.setattr(scene, "get_obs", feedback)
    robot, _, _, tips, entries, args = _measured_insert_case(world, tmp_path, paired=False)
    robot._lite_mode = True
    robot.payload("right", [.01, .01, .02])
    loss = scene.step_count + 2
    result = robot.insert(**args, **_insert_marks(robot, tips, entries))
    assert result["blocked"] and not result["reached"]
    assert result["steps_used"] == 2 and scene.step_count == loss
    assert result["reason"] == "suspected drop: right"
    assert result["grasp_alerts"]["right"]["step_in_action"] == 2
    assert result["grasp_alerts"]["right"]["kind"] == "gap_collapse"
    assert "right" not in robot._release_supports
