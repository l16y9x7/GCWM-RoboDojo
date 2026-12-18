"""Repeated projections save geometry work without becoming visual evidence."""

from unittest.mock import patch

import numpy as np
import pytest

from GCWM import geometry
from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_sight as sight
from GCWM.measurements import ProjectionHistory

from . import test_robodojo_colour as colour
from .test_visual_batch import _case

world = colour.world


def test_repeat_plane_preserves_shape_calibration_and_inputs(world, tmp_path):
    robot, scene, _, args = _case(world, tmp_path)
    robot._ledger.set_context(cell=1)
    step = args["step"]
    rc = [256, 355]
    with patch.object(geometry, "intersect_plane", wraps=geometry.intersect_plane) as solve:
        a = robot.intersect_plane(rc, .8)
        expected = a.copy()
        a[:] = 0
        robot._ledger.set_context(cell=2)
        np.testing.assert_array_equal(robot.intersect_plane(rc, .8, step=step), expected)
        assert solve.call_count == 1 and "R1" in robot._visual_marks.reuse_hint(2)
        assert robot.intersect_plane([rc], .8).shape == (1, 3)
        assert robot._visual_marks.reuse_hint(2) is None
        assert robot.intersect_plane(rc, .81)[2] == pytest.approx(.81)
        assert robot.intersect_plane(rc, point=[0, 0, .8], normal=[0, 0, 1])[2] == pytest.approx(.8)
        view = sight.head_view()
        view.fx *= 2
        with patch.object(robot, "_view", return_value=view):
            assert not np.allclose(robot.intersect_plane(rc, .8), expected)
        assert solve.call_count == 5
        rc[0] = -2
        with pytest.raises(ValueError, match="outside"):
            robot.intersect_plane(rc, .8)
    assert scene.step_count > 0 and not robot._held_points


def test_repeated_project_still_marks_provenance_and_misses_after_motion(world, tmp_path):
    robot, _, _, args = _case(world, tmp_path)
    robot._ledger.set_context(cell=1)
    xyz = args["target"]
    with patch.object(geometry, "project", wraps=geometry.project) as solve:
        rc = robot.project(xyz)
        original = rc.copy()
        rc[:] = 0.
        robot._projections = ProjectionHistory()
        robot._ledger.set_context(cell=2)
        np.testing.assert_array_equal(robot.project(xyz), original)
        assert solve.call_count == 1 and robot._projections.copied("cam_head", original)
        robot.wait(1)
        robot._ledger.set_context(cell=3)
        np.testing.assert_array_equal(robot.project(xyz), original)
        assert solve.call_count == 2
        assert robot._visual_marks.reuse_hint(3) is None
        robot.project(xyz, step=args["step"])
        assert solve.call_count == 3


def test_triangulation_recomputes_provenance_on_exact_hit(world, tmp_path):
    robot, _, views, args = _case(world, tmp_path)
    points = [(cam, pair, args["step"]) for cam, pair in views["first"].items()]
    robot._ledger.set_context(cell=11)
    with patch.object(geometry, "triangulate", wraps=geometry.triangulate) as solve:
        first = robot.triangulate(points)
        original = first["xyz"].copy()
        first["xyz"][:] = 0.
        assert "provenance" not in first
        for name, pixels, _ in points:
            robot._projections.remember(name, pixels)
        robot._ledger.set_context(cell=12)
        copied = robot.triangulate(points)
        np.testing.assert_array_equal(copied["xyz"], original)
        assert copied["provenance"] == "projection" and solve.call_count == 1
        row, = robot.measure_candidates([dict(views=views["first"])], step=args["step"])
        assert row["status"] == "predicted" and not row["evidence_id"]
        assert robot.held_tip("right", row)["status"] == "unknown"
        assert not robot._held_points and not robot._contact_evidence
        robot.triangulate(points[::-1])
        assert solve.call_count == 2


def test_geometry_memo_is_lite_only_and_does_not_repeat_wrong_hint(world, tmp_path):
    robot, _, _, args = _case(world, tmp_path)
    with patch.object(geometry, "project", wraps=geometry.project) as solve:
        robot._ledger.set_context(cell=1)
        robot._lite_mode = False
        for _ in range(2):
            robot.project(args["target"])
        assert solve.call_count == 2
        robot._lite_mode = True
        for _ in range(2):
            robot.project(args["target"])
        assert solve.call_count == 3
        assert robot._visual_marks.reuse_hint(1) is None
        robot._ledger.set_context(cell=2)
        robot.project(args["target"])
        assert robot._visual_marks.reuse_hint(2)
        assert robot._visual_marks.reuse_hint(3) is None
        robot.project(args["target"] - [0., .0001, 0.])
        assert robot._visual_marks.reuse_hint(2) is None


def test_geometry_reuse_feedback_keeps_work_and_skips_mixed_inputs(world, tmp_path):
    robot, scene, _, _ = _case(world, tmp_path)
    before = scene.step_count
    toolkit = ArmToolkit(robot, workspace=tmp_path, images="on-sim-step", feedback="pure")

    def cell(code):
        reply = toolkit.execute_tool("python", {"code": code})
        assert reply.ok and not reply.result.get("motion_pause")
        return reply.result

    repeat = "print(robo.intersect_plane((210, 340), z=.80))"
    original = cell(repeat)
    assert "visual_reuse" not in original
    replay = cell(repeat + "; print('continue')")
    assert replay["stdout"] == original["stdout"] + "continue\n"
    assert "R1" in replay["visual_reuse"]
    assert "visual_reuse" not in cell(repeat + "; robo.intersect_plane((210, 341), z=.80)")
    assert "visual_reuse" not in cell("print('unrelated')")
    assert scene.step_count == before
