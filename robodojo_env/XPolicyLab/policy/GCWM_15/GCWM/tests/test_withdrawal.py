"""Checked staged release, measured separation and first-segment dispatch."""
import numpy as np
import pytest

from GCWM._backend import ContactEvidenceRequired, GraspEvidenceRequired
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_preview_search import PreviewBackend, station  # noqa: F401
from .test_robodojo_colour import _check_insert_contacts, _seat_for_release, paired_insert, world  # noqa: F401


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
