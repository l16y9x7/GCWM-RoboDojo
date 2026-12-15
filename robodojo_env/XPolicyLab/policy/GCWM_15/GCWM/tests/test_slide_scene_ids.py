"""A detector label may identify a stroke, but cannot grant collision permission."""

from dataclasses import replace

import pytest

from GCWM.hosts import slide_guard
from GCWM.hosts.robodojo_scene import validate_contact

from . import test_slide_motion as rig

slide_rig = rig.slide_rig


def _move(box, y):
    move = rig._segment(y)
    move["contact"]["obstacle"] = box
    return move


def _trial(robot, box):
    robot.objects(["blue panel", "other"], aliases={"panel": "O1"})
    robot._ledger.memory.sync_plan({
        "milestones": [{"id": 1, "refs": ["O1"], "target": "Move panel", "status": "pending"}],
        "next_id": 1,
    })
    rig._setup(robot)
    if box != "panel":
        robot.unprotect("panel")
        robot.protect(box, [.2, -.231, .785], [.64, .04, .04], margin=0)
    assert robot.move_both(**_move(box, -.25)).reached


@pytest.mark.parametrize(("box", "label"), [
    ("O1", "O1"), ("O1", "panel"), ("panel", "blue panel"), ("blue_panel", "panel"),
])
def test_slide_resolves_unique_whole_object_fit(slide_rig, monkeypatch, box, label):
    robot, _ = slide_rig
    _trial(robot, box)
    move = _move(box, -.20)
    assert not robot.preview_both(**move)["predicted_reached"]
    rig._locate_fit(robot, monkeypatch)
    robot.locate(label)
    assert robot.scene()["obstacles"][box]["center"][1] == pytest.approx(-.216)
    assert robot.memory("O1")["facts"]["proxy/" + box]["center"][1] == pytest.approx(-.216)
    with pytest.raises(ValueError):
        validate_contact(robot.scene(), _move("blue panel", -.20)["contact"])
    assert robot.preview_both(**move)["predicted_reached"]
    assert robot.move_both(**move).reached


def test_slide_alias_contradiction_revokes_followed_stroke(slide_rig, monkeypatch):
    robot, scene = slide_rig
    monkeypatch.setattr(slide_guard, "observe_slide", lambda *a, **kw: dict(
        status="followed", measured_xy=[0., .015], yaw_deg=0.))
    _trial(robot, "O1")
    move = _move("O1", -.20)
    assert robot.preview_both(**move)["predicted_reached"]
    before = scene.step_count
    rig._locate_fit(robot, monkeypatch, center_xyz=[.2, -.231, .785])
    robot.locate("panel")
    assert "stalled" in robot.preview_both(**move)["reason"]
    assert robot.move_both(**move).steps_used == 0
    assert scene.step_count == before


@pytest.mark.parametrize(("box", "label"), [("O1/edge", "panel"), ("O1", "other")])
def test_slide_does_not_borrow_parent_or_neighbour_fit(slide_rig, monkeypatch, box, label):
    robot, scene = slide_rig
    _trial(robot, box)
    before = scene.step_count
    rig._locate_fit(robot, monkeypatch)
    robot.locate(label)
    assert robot.scene()["obstacles"][box]["center"][1] == pytest.approx(-.231)
    move = _move(box, -.20)
    reason = robot.preview_both(**move)["reason"]
    assert "not verified" in reason
    if "/" in box:
        assert "robo.locate" not in reason
    assert robot.move_both(**move).steps_used == 0
    assert scene.step_count == before


def test_slide_rejects_ambiguous_active_strokes(slide_rig, monkeypatch):
    robot, _ = slide_rig
    _trial(robot, "O1")
    rig._panel(robot)
    strokes = robot._backend.toolkit._primitives._slides
    strokes["panel"] = replace(strokes["O1"], name="panel")
    rig._locate_fit(robot, monkeypatch)
    robot.locate("panel")
    assert not strokes["panel"].verified and not strokes["O1"].verified
    robot.unprotect("panel")
    robot.locate("panel")
    assert not strokes["panel"].verified and strokes["O1"].verified
