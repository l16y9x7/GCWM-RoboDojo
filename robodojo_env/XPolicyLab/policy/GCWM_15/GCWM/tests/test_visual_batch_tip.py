"""Lite suggests vector input only for points with matching geometric assumptions."""

from unittest.mock import patch

import numpy as np
import pytest

from GCWM import geometry
from GCWM.arms import ArmToolkit

from .test_robodojo_colour import world  # noqa: F401
from .test_visual_batch import _case


@pytest.fixture
def session(world, tmp_path):
    robot, scene, _, _ = _case(world, tmp_path)
    start = scene.step_count
    tools = ArmToolkit(robot, workspace=tmp_path, images="none", feedback="pure")

    def call(code):
        out = tools.execute_tool("python", {"code": code})
        assert out.ok and not out.result.get("exception") and not out.result.get("motion_pause"), out.result
        return out.result

    yield robot, call
    assert scene.step_count == start


def test_batch_tip_works_on_cached_points_and_is_not_repeated(session):
    _, call = session

    def loop(i, j):
        return f"pts = [robo.intersect_plane((210,c), z=.8) for c in range({i},{j})]"

    with patch.object(geometry, "intersect_plane", wraps=geometry.intersect_plane) as solve:
        assert "visual_batch" not in call(loop(300, 304))
        assert "visual_batch" not in call(loop(304, 308))
        out = call(loop(300, 308))
        assert solve.call_count == 8
        assert "intersect_plane" in out["visual_batch"] and "plane" in out["visual_batch"]
        assert "visual_reuse" in out
        assert "visual_batch" not in call(loop(300, 308))
    call("assert np.allclose(pts, robo.intersect_plane([(210,c) for c in range(300,308)], z=.8))")


def test_batch_tip_uses_historical_frame_without_caching_old_solutions(session):
    _, call = session
    code = "pts = [robo.intersect_plane((210,c), z=.8, step=0) for c in range(300,312)]"
    with patch.object(geometry, "intersect_plane", wraps=geometry.intersect_plane) as solve:
        assert "intersect_plane" in call(code)["visual_batch"]
        assert "visual_reuse" not in call(code)
        assert solve.call_count == 24


def test_no_batch_tip_for_mixed_views_heights_frames_or_vectorized_rows(session):
    _, call = session
    for code in (
        "[robo.intersect_plane((210,300), z=.8) for i in range(20)]",
        "[robo.intersect_plane((210,c), z=.5+c*.001) for c in range(300,320)]",
        "[robo.intersect_plane((210,c), point=[0,0,.8], normal=[.001*c,0,1]) for c in range(300,320)]",
        "[robo.intersect_plane((210,c), z=.8, step=c%2-1) for c in range(300,312)]",
        "[robo.intersect_plane([[210,c],[211,c]], z=.8) for c in range(300,312)]",
        "[robo.project([c*.0001,0,.8], camera='cam_head' if c%2 else 'cam_right_wrist') "
        "for c in range(300,312)]",
    ):
        assert "visual_batch" not in call("pts = " + code)
    assert "visual_batch" not in call("print('next')")


def test_projection_and_paired_correspondence_tips_preserve_geometry(session):
    _, call = session
    out = call("xyz = [[.25+i*.0005,-.15,.89] for i in range(10)]\n"
               "left = [robo.project(x) for x in xyz]\n"
               "right = robo.project(xyz, camera='cam_right_wrist')")
    assert "robo.project" in out["visual_batch"] and "N×3" in out["visual_batch"]
    mixed = call("rows = [robo.triangulate([('cam_head',a),('cam_right_wrist',b)][::1 if i%2 else -1]) "
                 "for i,(a,b) in enumerate(zip(left,right))]")
    assert "visual_batch" not in mixed
    out = call("def fit(a,b):\n"
               "    return robo.triangulate([('cam_head',a),('cam_right_wrist',b)])['xyz']\n"
               "rows = [fit(a,b) for a,b in zip(left,right)]")
    assert "triangulate" in out["visual_batch"] and "same order" in out["visual_batch"]
    call("assert np.allclose(rows, fit(left,right))")


def test_batch_tip_is_lite_only(session):
    robot, call = session
    robot._lite_mode = False
    assert "visual_batch" not in call("points = [robo.project([.01*i,0,.8]) for i in range(12)]")
