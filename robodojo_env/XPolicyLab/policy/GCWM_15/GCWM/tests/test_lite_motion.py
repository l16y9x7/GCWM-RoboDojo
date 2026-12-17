"""Run lite and standard motion policies against the same native offline host."""

# Imported pytest fixtures are injected by their argument names.
# ruff: noqa: F811

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired, GraspEvidenceRequired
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
    _witness_insert,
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
    _both_previews(robot, moving, False)
    with pytest.raises(ContactEvidenceRequired):
        robot.move_both(**moving)
    assert scene.step_count == before
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)
    assert "right" not in robot._precision_release_arms


@pytest.mark.parametrize("failure", ["dispute", "depth", "narrow", "review"])
def test_lite_close_requires_consistent_geometry(precision_pick, failure):
    robot, scene, _ = precision_pick
    robot._lite_mode = True
    assert robot.move_to(arm="right", **_grasp_entry()).reached
    if failure == "depth":
        assert robot.move_to(np.add(robot.state().right.tcp_pos, [0, 0, .009])).reached
    before = scene.step_count
    if failure == "dispute":
        assert robot.move_to(arm="right", **_grasp_entry(depth=.007)).blocked
    elif failure == "review":
        assert robot.grasp_check("right", aligned=False)["status"] == "needs_view"
    spec = dict(gripper=robot.OPEN, gap_mm=25) if failure == "narrow" else dict(gripper=robot.CLOSE)
    assert not robot.preview_both(dict(hold=True), spec)["feasible"]
    with pytest.raises(GraspEvidenceRequired):
        robot.move_both(dict(hold=True), spec)
    assert scene.step_count == before


def test_lite_omitted_step_still_requires_current_delivered_camera(precision_pick):
    robot, scene, evidence = precision_pick
    robot._lite_mode = True
    marks = evidence("right")
    step = marks.pop("step")
    with pytest.raises(GraspEvidenceRequired):
        robot.grasp_check("right", **dict(marks, camera="cam_left_wrist"))
    with pytest.raises(GraspEvidenceRequired):
        robot.grasp_check("right", step=step + 1, **marks)
    assert robot.grasp_check("right", **marks)["step"] == step
    assert scene.step_count == 0


def test_lite_geometry_replaces_only_redundant_pad_text(precision_pick):
    robot, scene, _ = precision_pick
    robot._lite_mode = True
    assert robot.move_to(arm="right", **_grasp_entry()).reached
    before = scene.step_count
    assert robot.grasp_check("right")["basis"] == "measured_geometry"
    assert robot.grasp_check("right", aligned=True)["status"] == "ready"
    with pytest.raises(GraspEvidenceRequired):
        robot.grasp_check("right", aligned=True, grasp=_grasp_entry(depth=.007)["grasp"])
    assert not robot.preview_both(dict(hold=True), dict(gripper=robot.CLOSE))["feasible"]
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)
    assert scene.step_count == before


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
    with pytest.raises(GraspEvidenceRequired, match="depth"):
        robot.grasp_check("right", aligned=True, grasp=_grasp_entry(depth=.0065)["grasp"])
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)
    assert scene.step_count == before


def test_lite_failed_support_recheck_stays_paused(placement, monkeypatch):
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
    assert scene.grip["right"] == pytest.approx(.4)
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize("paired", [False, True])
def test_lite_measured_insert_keeps_alignment_and_seat_checks(world, tmp_path, paired):
    robot, _, scene, tips, entries, args = _measured_insert_case(world, tmp_path, paired=paired)
    robot._lite_mode = True
    marks = _insert_marks(robot, tips, entries)
    before = scene.step_count
    uncertain = robot.insert(**dict(args, pixel_error_px=2.), **marks)
    assert uncertain["alignment"] == "uncertain" and not uncertain["steps_used"]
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


def test_lite_unmeasured_insert_requires_contact_in_preview_and_dispatch(world, tmp_path):
    robot, scene, _, entry = _register(world, tmp_path)
    robot._lite_mode = True
    args = dict(target=entry, depth=.012, direction=[0, 0, -1], tip_offset=[0, 0, -.01])
    start = scene.step_count
    preview = robot.insert(**args, preview=True)
    assert preview["geometry_feasible"] and not preview["feasible"]
    assert "contact_check" in preview["reason"]
    with pytest.raises(ContactEvidenceRequired):
        robot.insert(**args)
    _witness_insert(robot, {"edge": entry})
    assert robot.insert(**args, preview=True)["feasible"]
    assert scene.step_count == start
    assert robot.insert(**args)["steps_used"]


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


def test_lite_measured_insert_still_stops_on_drop(world, tmp_path, monkeypatch):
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
    assert result["blocked"] and result["steps_used"] == 2 and not result["reached"]
    assert result["grasp_alerts"]["right"]["kind"] == "gap_collapse"
    assert "right" not in robot._release_supports
