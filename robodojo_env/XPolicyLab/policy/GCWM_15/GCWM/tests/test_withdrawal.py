"""Checked staged release, measured separation and first-segment dispatch."""
from dataclasses import replace

import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired, GraspEvidenceRequired
from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot, _Withdrawal

from .test_preview_search import PreviewBackend, station  # noqa: F401
from .test_robodojo_colour import (  # noqa: F401
    _check_insert_contacts, _insertion_views, _measured_insert_case, _seat_for_release,
    paired_insert, world,
)


def _stage(case, *, clear=True, travel=.041):
    robot, _, _, _, _, _ = case
    _seat_for_release(case)
    # The observer was very close to the fingers for triangulation. Move it
    # clear of the opening stroke and refresh the support marks.
    aside = np.array(robot.state().left.tcp_pos) - [.035, .035, 0]
    assert robot.move_to(aside, arm="left", path="line").reached
    assert _check_insert_contacts(case, "release") == "ready"
    robot.payload("right", [.053, .043, .043], [.021, 0, 0])
    hold = {"hold": True}
    assert robot.move_both(hold, dict(gripper=robot.OPEN, gap_mm=49)).reached
    if clear:
        robot.clear_payload("right")
    pos = np.array(robot.state().right.tcp_pos)
    return dict(left=hold, right=dict(xyz=pos + [0., 0., travel], path="line"))


@pytest.mark.parametrize("direct", [False, True])
def test_checked_partial_release_can_open_after_measured_withdrawal(paired_insert, direct):
    robot, _, scene, *_ = paired_insert
    move = _stage(paired_insert)
    start = scene.step_count
    plan = robot.preview_routes([[move]])
    assert plan["selected_index"] == 0
    assert scene.step_count == start and "right" in robot._release_supports
    if direct:
        assert robot.move_to(arm="right", **move["right"]).reached
    else:
        assert robot.move_both(**plan["next_move"]).reached
    assert "right" not in robot._release_supports and "right" not in robot._loaded_arms()
    assert not robot.preview_both(move["left"], dict(xyz=np.array(robot.state().right.tcp_pos) - [0, 0, .04]))["feasible"]
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize("mode", ["clear_only", "still_registered", "shallow", "renew", "disputed", "turn"])
def test_partial_release_requires_real_separation(paired_insert, mode):
    robot, _, scene, *_ = paired_insert
    move = _stage(paired_insert, clear=mode != "still_registered", travel=.009 if mode == "shallow" else .041)
    if mode == "renew":
        robot.payload("right", [.053, .043, .043], [.021, 0, 0])
    if mode == "disputed":
        robot.contact_check("right", "release")
    if mode == "turn":
        move["right"]["roll"] = robot.state().right.roll + 5
    if mode != "clear_only":
        robot.move_both(**move)
    start = scene.step_count
    assert "right" in robot._release_supports
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == start


def test_cancelled_pick_preserves_only_the_verified_exit(paired_insert):
    robot, _, scene, *_ = paired_insert
    move = _stage(paired_insert)
    robot.grasp_check("right", cancel=True)
    before = scene.step_count
    for change in ({"path": "joint"}, {"roll": 12},
                   {"xyz": np.array(robot.state().right.tcp_pos) + [.03, 0, .001]}):
        pair = dict(move, right={**move["right"], **change})
        assert not robot.preview_both(**pair)["feasible"]
        assert robot.preview_routes([[pair]])["next_move"] is None
        assert not robot.move_both(**pair).reached and scene.step_count == before
    assert robot.move_both(**move).reached
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def test_measured_exit_short_of_payload_keeps_support(paired_insert):
    robot, _, scene, *_ = paired_insert
    move = _stage(paired_insert, travel=.014)
    assert robot.move_both(**move).reached
    before = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == before


@pytest.mark.parametrize("dispute", [False, True])
def test_remeasured_grasp_can_exit_but_new_slip_stops_it(paired_insert, dispute):
    robot, _, scene, tips, *_ = paired_insert
    robot.held_tip("right", clear=True)
    marks = {cam: robot.project(tips["first"], cam) for cam in ("cam_head", "cam_right_wrist")}
    assert robot.held_tip("right", marks, step=robot.state().step)["status"] == "measured"
    move = _stage(paired_insert)
    if dispute:
        robot.held_tip("right", clear=True)
        start = scene.step_count
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
        assert scene.step_count == start
        return
    assert robot.move_both(**move).reached
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def _closed_pad_push(world, tmp_path, monkeypatch, mode):
    scene, _, _ = world
    original = scene.get_obs

    def observe():
        obs = original()
        if mode != "command":
            obs["additional_info"] = {"custom_benchmark": {"benchmark_id": "custom10"}}
        # The actuator can squeeze past zero. Report the actual mechanical stop.
        readout = obs["state"]["right_ee_joint_state"]
        readout[0] = max(readout[0], (21 if mode == "thin" else 20) / 108)
        return obs

    monkeypatch.setattr(scene, "get_obs", observe)
    case = _measured_insert_case(world, tmp_path, paired=False, register=False)
    robot, _, _, tips, entries, args = case
    if mode != "tip":
        tips["first"] = np.array(robot.state().right.tcp_pos) - [0, 0, .016]
        entries["first"] = tips["first"] - [0, 0, .024]
    paired = mode in ("paired", "second_off_pad")
    if paired:
        tips["first"][0] -= .005
        entries["first"][0] -= .005
        tips["second"] = tips["first"] + [.01 if mode == "paired" else .025, 0, 0]
        entries["second"] = tips["second"] - [0, 0, .024]
    if mode == "load":
        robot.payload("right", [.02, .01, .01])
    if mode == "side":
        # A wrist-axis retreat alone need not clear the push direction.
        args["direction"] = [1, 0, 0]
        entries["first"] = tips["first"] + [.024, 0, 0]
    if mode == "hold":
        robot.hold("right")
    if mode == "paired":
        # The preceding grasp once had a nonzero measured width.
        robot._supporting.add("right")
    robot.held_tip("right", clear=True)
    views = _insertion_views(robot, tips, entries)
    marks = {cam: pair[0] for cam, pair in views["first"].items()}
    registration = robot.held_tip("right", marks, step=args["step"],
                                  required_pairs=list(tips) if paired else None)
    assert registration["status"] == "measured"
    stroke = dict(args, target=entries["first"], tolerance=.008,
                  **(dict(paired_views=views) if paired else dict(views=views["first"])))
    assert robot.insert(**stroke, preview=True)["feasible"]
    camera = "cam_right_wrist"
    edges = {k: robot.project(point, camera) for k, point in entries.items()}
    assert robot.contact_check("right", "insert", step=args["step"], camera=camera,
                               edges=edges)["status"] == "ready"
    assert robot.insert(**stroke)["reached"]
    if mode in ("paired", "hold"):
        assert "right" in robot._supporting
    return robot


@pytest.mark.parametrize("mode", [
    "push", "paired", "second_off_pad", "command", "thin", "load", "tip",
    "shallow", "dispute", "hold", "side",
])
def test_only_measured_empty_pad_push_can_open_after_retreat(world, tmp_path, monkeypatch, mode):
    scene = world[0]
    robot = _closed_pad_push(world, tmp_path, monkeypatch, mode)
    if mode == "dispute":
        robot.held_tip("right", clear=True)
    up = .008 if mode == "shallow" else .04
    target = np.add(robot.state().right.tcp_pos, [0, 0, up])
    assert robot.move_to(target, arm="right", path="line").reached
    if mode in ("push", "paired"):
        assert "right" not in robot._loaded_arms()
        assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)
    else:
        if mode == "hold":
            assert "right" in robot._supporting
        start = scene.step_count
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
        assert scene.step_count == start


def _retreat(robot, metres, **angles):
    goal = np.add(robot.state().right.tcp_pos, [0, 0, metres])
    return dict(left={"hold": True}, right=dict(xyz=goal, path="line", **angles))


@pytest.mark.parametrize(
    "review", ["stable", "uncertain", "shift", "cleanup", "gap_change", "open_first"])
def test_partial_release_review_then_withdrawal(paired_insert, monkeypatch, review):
    robot, toolkit, scene, _, entries, _ = paired_insert
    robot._lite_mode = True
    exit_move = _stage(paired_insert, clear=False)
    observe = scene.get_obs
    scene.get_obs = lambda: dict(observe(), additional_info={"custom_benchmark": {"benchmark_id": "custom10"}})
    robot.wait(1)
    camera = "cam_left_wrist"
    texture = np.random.default_rng(43).integers(0, 256, (480, 640, 3), dtype=np.uint8)

    def mark(shift=0):
        step = robot.state().step
        toolkit.state.on_delivery([dict(step=step, images={camera: None})])()
        edges = {k: robot.project(v, camera) for k, v in entries.items()}
        center = np.rint(np.mean(list(edges.values()), axis=0)).astype(int)
        y, x = center - [14, 0]
        edges.update(load=[y + shift, x], support=center + [14, 0])
        image = texture.copy()
        image[y-7+shift:y+8+shift, x-7:x+8] = texture[y-7:y+8, x-7:x+8]
        monkeypatch.setattr(robot, "image", lambda *args, **kw: image)
        return robot.contact_check("right", "release", camera=camera, step=step, edges=edges)

    assert mark()["status"] == "ready"
    robot.set_gripper("right", robot.OPEN, gap_mm=55)
    start = scene.step_count
    if review == "uncertain":
        assert _check_insert_contacts(paired_insert, "release") == "ready"
        assert robot._ledger.records[-1].summary["seating_confirmed"] is None
    else:
        assert mark(7 if review == "shift" else 0)["seating_confirmed"] is (review != "shift")
    assert scene.step_count == start
    if review == "open_first":
        assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)
    if review == "cleanup":
        robot.held_tip("right", clear=True)
    robot.clear_payload("right")
    if review == "shift":
        assert not robot.preview_both(**exit_move)["feasible"]
        assert not robot.move_both(**exit_move).reached
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
        assert scene.step_count == start
        return
    assert robot.preview_routes([[exit_move]])["selected_index"] == 0
    if review == "gap_change":
        # Inject a measured closing drift during the withdrawal, after the
        # support check passed. A valid plan cannot override real feedback.
        step = scene.step
        monkeypatch.setattr(scene, "step", lambda action: step({**action, "right_ee_joint_state": [.61]}))
        robot.move_both(**exit_move)
        assert robot.state().right.gripper == pytest.approx(.61)
        assert not any(r.summary.get("verified_exits") for r in robot._ledger)
        start = scene.step_count
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
        assert scene.step_count == start
        return
    assert robot.move_both(**exit_move).reached
    if review != "open_first":
        assert robot._ledger.records[-1].summary["verified_exits"] == ["right"]
        assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def test_recheck_during_short_retreat_neither_opens_nor_loses_progress(paired_insert):
    robot, _, scene, *_ = paired_insert
    last = _stage(paired_insert)
    assert robot.move_both(**_retreat(robot, .008)).reached
    start = scene.step_count
    with pytest.raises(ContactEvidenceRequired, match="Clearance"):
        _check_insert_contacts(paired_insert, "release")
    with pytest.raises(ContactEvidenceRequired, match="Clearance"):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == start
    assert robot.move_both(**last).reached
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize("bad_marks", [False, True])
def test_unverified_partial_opening_keeps_the_seat_available_for_recovery(world, tmp_path, bad_marks):
    scene = world[0]
    observe = scene.get_obs

    def feedback():
        obs = observe()
        joint = obs["state"]["right_ee_joint_state"]
        joint[0] = max(joint[0], .544)
        return dict(obs, additional_info={"custom_benchmark": {"benchmark_id": "custom10"}})

    scene.get_obs = feedback
    case = _measured_insert_case(world, tmp_path, paired=True)
    robot = case[0]
    robot._lite_mode = True
    _seat_for_release(case)
    assert robot.move_to(np.subtract(robot.state().left.tcp_pos, [.035, .035, 0]), arm="left", path="line").reached
    assert _check_insert_contacts(case, "release") == "ready"
    robot.payload("right", [.053, .043, .043], [.021, 0, 0])
    # A sub-tolerance trial cannot establish release. Incomplete optional
    # marks cannot invalidate measured jaw travel on a wider trial.
    robot.set_gripper("right", robot.OPEN, opening=.70 if bad_marks else .571)
    if bad_marks:
        check = robot.contact_check("right", "release", camera="cam_head", step=robot.state().step,
                                    edges={"first": [100, 100]})
        assert check["status"] == "uncertain" and "Missing registered" in check["reason"]
    else:
        assert _check_insert_contacts(case, "release") == "ready"
    move = _retreat(robot, .04)
    assert robot.preview_both(**move)["feasible"]  # still transporting the load
    robot.clear_payload("right")
    start = scene.step_count
    assert robot.preview_both(**_retreat(robot, .001))["feasible"]
    if bad_marks:
        assert robot.preview_both(**move)["feasible"]
        assert robot.move_both(**move).reached
        assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)
        return
    assert "in place" in robot.preview_both(**move)["reason"]
    assert robot.preview_routes([[move]])["selected_index"] is None
    assert not robot.move_both(**move).reached
    assert scene.step_count == start
    assert _check_insert_contacts(case, "release") == "ready"
    release = dict(left={"hold": True}, right=dict(gripper=robot.OPEN))
    assert robot.preview_routes([[release]])["selected_index"] == 0
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)
    assert robot.preview_routes([[move]])["selected_index"] == 0
    assert robot.move_both(**move).reached


@pytest.mark.parametrize("mode", ["push", "paired"])
@pytest.mark.parametrize("split", [False, True])
def test_push_exit_keeps_original_reference_and_accepts_current_pitch(
        world, tmp_path, monkeypatch, mode, split):
    robot = _closed_pad_push(world, tmp_path, monkeypatch, mode)
    end = _retreat(robot, .040, **({} if split else {"pitch": robot.state().right.pitch}))
    if split:
        assert robot.move_to(arm="right", **_retreat(robot, .008)["right"]).reached
        with pytest.raises(ContactEvidenceRequired):
            robot.set_gripper("right", robot.OPEN)
    assert robot.move_to(arm="right", **end["right"]).reached
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize("angle, direct", [(None, False), ("pitch", True), ("yaw", False), ("roll", True)])
def test_staged_exit_matches_multileg_preview_and_never_authorizes_a_pick(paired_insert, angle, direct):
    robot, _, scene, *_ = paired_insert
    _stage(paired_insert)
    if direct:
        robot.grasp_check("right", cancel=True)
    wrist = robot.state().right
    angles = {angle: getattr(wrist, angle) + (360 if angle == "roll" else 0)} if angle else {}
    first, last = (_retreat(robot, dz, **angles) for dz in (.008, .040))
    before = scene.step_count
    plan = robot.preview_routes([[first, last]])
    assert plan["selected_index"] == 0
    assert scene.step_count == before and "right" in robot._release_supports
    for leg in (plan["next_move"], last):
        assert robot.preview_both(**leg)["feasible"]
        result = robot.move_to(arm="right", **leg["right"]) if direct else robot.move_both(**leg)
        assert result.reached
    assert "right" not in robot._release_supports
    assert not robot.preview_routes([[first]])["routes"][0]["feasible"]
    before = scene.step_count
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper("right", robot.CLOSE)
    assert scene.step_count == before
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def test_exit_preview_checks_each_leg_without_consuming_the_exit(paired_insert):
    robot, _, scene, *_ = paired_insert
    _stage(paired_insert)
    first, last = (_retreat(robot, dz) for dz in (.012, .040))
    # Both endpoints are behind the original seat. The second leg itself
    # must still back out, without turning or entering another grasp.
    reverse, lateral = (_retreat(robot, dz) for dz in (.005, .013))
    lateral["right"]["xyz"][0] += .008
    turn = _retreat(robot, .040, roll=robot.state().right.roll + 5)
    before = scene.step_count
    routes = [[first, bad] for bad in (reverse, lateral, turn)]
    plan = robot.preview_routes([*routes, [first, last]])
    assert plan["selected_index"] == 3
    assert [r["failed_segment"] for r in plan["routes"][:3]] == [1, 1, 1]
    assert robot.preview_routes([[first, last, first]])["routes"][0]["failed_segment"] == 2
    assert scene.step_count == before
    assert robot.move_both(**first).reached
    before = scene.step_count
    assert not robot.preview_both(**reverse)["feasible"]
    with pytest.raises(ContactEvidenceRequired):
        robot.move_both(**reverse)
    for bad in (lateral, turn):
        assert not robot.preview_both(**bad)["feasible"]
        assert not robot.move_both(**bad).reached
    assert scene.step_count == before
    assert robot.move_both(**last).reached
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


@pytest.mark.parametrize("change", ["load", "slip"])
def test_staged_exit_loses_authority_on_new_evidence(paired_insert, change):
    robot, _, scene, *_ = paired_insert
    _stage(paired_insert)
    last = _retreat(robot, .040)
    assert robot.move_both(**_retreat(robot, .008)).reached
    if change == "load":
        robot.payload("right", [.053, .043, .043], [.021, 0, 0])
        robot.clear_payload("right")
    else:
        robot.held_tip("right", clear=True)
    robot.move_both(**last)
    before = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == before


def test_split_exit_uses_measured_progress_even_when_target_reached(paired_insert, monkeypatch):
    robot, _, scene, *_ = paired_insert
    _stage(paired_insert)
    origin = robot.state().right.tcp_pos
    last = _retreat(robot, .0208)
    assert robot.move_both(**_retreat(robot, .014)).reached
    start = np.array(scene.joints["right"])
    step = scene.step

    def lag(action):
        joints = start + .88 * (action["right_arm_joint_state"] - start)
        return step({**action, "right_arm_joint_state": joints})

    with monkeypatch.context() as patch:
        patch.setattr(scene, "step", lag)
        assert robot.move_both(**last).reached
    # The reached tolerance straddles the 20.5 mm pad + payload clearance.
    assert .019 < robot.state().right.tcp_pos[2] - origin[2] < .0205
    before = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == before
    assert robot.move_both(**_retreat(robot, .020)).reached
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.)


def test_exit_tracks_only_the_moving_hand_and_ends_on_home(paired_insert):
    robot, _, scene, *_ = paired_insert
    _stage(paired_insert)
    first, last = (_retreat(robot, dz) for dz in (.008, .040))
    observer = dict(left=dict(xyz=np.add(robot.state().left.tcp_pos, [0, 0, .01]), path="line"),
                    right={"hold": True})
    assert robot.preview_routes([[observer, first, last]])["selected_index"] == 0
    assert robot.move_both(**first).reached
    assert robot.home("left").steps_used > 0
    assert robot.preview_both(**last)["feasible"]
    assert robot.home("right", preview=True)["feasible"] and "right" in robot._withdrawals
    assert robot.home("right").steps_used > 0
    assert "right" not in robot._withdrawals
    before = scene.step_count
    with pytest.raises(ContactEvidenceRequired):
        robot.set_gripper("right", robot.OPEN)
    assert scene.step_count == before


def test_oblique_exit_does_not_accumulate_small_turns(paired_insert):
    robot = paired_insert[0]
    rotation = kin.orientation(36., 24., -8.)
    wrist = replace(robot.state().left, eef_quat=kin.quat_wxyz(rotation))
    axis = rotation[:, 0]
    exit_check = _Withdrawal(wrist, near_face=0.)

    def leg(distance, turn):
        return dict(xyz=wrist.tcp_pos - distance * axis, gripper=robot.KEEP, path="line", roll=-8. + turn)

    early = exit_check.advance(leg(.007, .7))
    assert early and not early.cleared()
    assert early.advance(leg(.035, .7)).cleared()
    assert early.advance(leg(.035, 1.4)) is None
    off_axis = replace(wrist, tcp_pos=leg(.035, .7)["xyz"], eef_quat=kin.quat_wxyz(kin.orientation(36., 24., -6.6)))
    assert early.advance(leg(.035, .7), off_axis) is None


def test_preview_selects_first_complete_route_in_one_cell(station, monkeypatch):
    cell, backend = station
    preview = backend.preview

    def checked(segments):
        result = preview(segments)
        result["predicted_reached"] = result["feasible"] and len(segments) < 3
        return result

    monkeypatch.setattr(backend, "preview", checked)
    cell("""
batch = robo.preview_routes([[clear, blocked], [clear]*3, dict(name='usable', segments=[clear,clear]), [clear]])
assert batch["selected_index"] == 2
assert batch["next_move"] == clear
clear["right"]["gap_mm"] = 77
if batch["next_move"]:
    r = robo.move_both(**batch["next_move"])
""")
    assert len(backend.moves) == 1
    assert backend.moves[0]["right"]["opening"] == pytest.approx((34 + 20) / 108)


def test_preview_never_dispatches_legacy_or_failed_candidates():
    backend = PreviewBackend()
    robot = RobodojoOfficialColourRobot(backend)
    for x in (-.1, .1):
        report = robot.preview_routes([[dict(left={"hold": True}, right={"xyz": [x, 0, .95]})]])
        assert report["next_move"] is None and report["selected_index"] is None
    assert not backend.moves


@pytest.mark.parametrize("push,minimum_mm", [(True, 15.), (False, 20.5)])
def test_short_exit_pause_reports_only_current_measured_clearance(world, tmp_path, monkeypatch, push, minimum_mm):
    if push:
        robot = _closed_pad_push(world, tmp_path, monkeypatch, "push")
    else:
        case = _measured_insert_case(world, tmp_path, paired=True)
        _stage(case)
        robot = case[0]
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images=False, feedback="pure")

    def blocked_open():
        before = world[0].step_count
        reply = tools.execute_tool("python", {"code": "robo.set_gripper('right', robo.OPEN)"})
        pause = reply.result["motion_pause"]
        assert pause["kind"] == "contact_evidence_required" and world[0].step_count == before
        return pause["reason"]

    start = robot.state().right
    assert "robo.contact_check" in blocked_open()
    assert robot.move_both(**_retreat(robot, .008)).reached
    axis = kin.rot_from_quat(start.eef_quat)[:, 0]
    measured = 1000 * axis @ np.subtract(start.tcp_pos, robot.state().right.tcp_pos)
    for _ in range(2):
        reason = blocked_open()
        assert f"{measured:.2f} mm" in reason and f">{minimum_mm:.2f} mm" in reason
        assert "robo.KEEP" in reason and "robo.contact_check" not in reason
    robot.held_tip("right", clear=True)
    assert "robo.contact_check" in blocked_open()
