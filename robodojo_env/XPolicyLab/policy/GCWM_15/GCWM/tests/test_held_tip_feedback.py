"""Distinguish endpoint mistakes from bad tip observations without granting a measurement."""

import pytest

from .test_robodojo_colour import (
    _insertion_views,
    _measured_insert_case,
    world,  # noqa: F401
)


def test_held_tip_missing_step_can_retry_same_marks(world, tmp_path):
    robot, _, scene, tips, entries, _ = _measured_insert_case(world, tmp_path, paired=False, register=False)
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    views = _insertion_views(robot, tips, entries)["first"]
    marks = {camera: pair[0] for camera, pair in views.items()}
    step, before = robot.state().step, scene.step_count
    missing = robot.held_tip("right", marks)
    assert missing["status"] == "unknown"
    assert "missing step" in missing["reason"].lower()
    assert f"step={step}" in missing["reason"] and "step=robo.state().step" in missing["reason"]
    assert robot.held_tip("right")["status"] == "unknown"
    measured = robot.held_tip("right", marks, step=robot.state().step)
    assert measured["status"] == "measured"
    assert measured["xyz"] == pytest.approx(tips["first"])
    assert scene.step_count == before


@pytest.mark.parametrize("case, hint", [
    ("stale", "not current"),
    ("boolean", "integer"),
    ("one_camera", "distinct cameras"),
    ("wrong_shape", "views={camera:"),
])
def test_held_tip_invalid_input_explains_what_to_fix(world, tmp_path, case, hint):
    robot, _, scene, tips, entries, args = _measured_insert_case(world, tmp_path, paired=False)
    views = _insertion_views(robot, tips, entries)["first"]
    marks = {camera: pair[0] for camera, pair in views.items()}
    step, before = args["step"], scene.step_count
    endpoint = {"stale": step - 1, "boolean": True}.get(case, step)
    supplied = {"one_camera": {"cam_head": marks["cam_head"]}, "wrong_shape": list(marks.items())}
    invalid = robot.held_tip("right", supplied.get(case, marks), step=endpoint)
    assert invalid["status"] == "unknown"
    assert hint in invalid["reason"] and f"step={step}" in invalid["reason"]
    assert robot.held_tip("right")["status"] == "unknown"
    assert robot.held_tip("right", marks, step=step)["status"] == "measured"
    assert scene.step_count == before
