"""Planning-only comparison of stationary marks across recorded views."""

import json

import numpy as np
import pytest

from GCWM import geometry
from GCWM.hosts.robodojo_sight import View, intrinsic_matrix
from GCWM.measurements import ProjectionHistory

from .test_outline_vision import Camera


class Poses(Camera):
    def __init__(self):
        super().__init__()
        self.now = 4
        self._projections = ProjectionHistory()
        self.overlays = []

    def _view(self, camera, step):
        assert camera == "cam_right_wrist"
        pose = np.eye(4)
        pose[:3, 3] = [.05 * step, 0., 1.3]
        return View(intrinsic_matrix(350), pose)

    def inspect_views(self, panels):
        self.overlays.extend(panels)
        return {"unavailable": [dict(panel=2, reason="view missing")]}


def sample(robot, xyz, steps=(0, 2, 4)):
    cam = "cam_right_wrist"
    return [(cam, geometry.project(robot._view(cam, at), xyz), at) for at in steps]


def test_historical_same_camera_combines_all_views_and_planes_without_evidence():
    robot = Poses()
    xyz = [[.102, .04, .79], [.09, -.01, .79]]
    observations = sample(robot, xyz)
    observations[-1] = observations[-1][:2]
    row, = robot.measure_candidates([dict(observations=observations, plane=.79)], step=4)
    assert row["sources"] == [f"cam_right_wrist@{i}" for i in (0, 2, 4)]
    assert row["status"] == "conditional" and row["evidence_id"] is None
    assert not robot.overlays
    for point, target in zip(row["points"], xyz, strict=True):
        assert np.allclose(point["xyz"], target)
        assert np.allclose(point["plane_xyz"], target)
        assert np.allclose(point["error_px"], 0)
        assert point["plane_spread_mm"] < 1e-8 and point["position_error_mm"] > 0
        assert len(point["pairs"]) == 3
        assert all(pair["pair_consistent"] for pair in point["pairs"])
    assert "pairs" not in repr(row)
    assert json.loads(json.dumps(row, allow_nan=False)) == row


def test_pair_cannot_hide_conflicting_third_observation_or_shift_neighbor():
    robot = Poses()
    observations = sample(robot, [[.1, -.03, .8], [.05, .02, .79]])
    observations[-1][1][0, 0] += 30
    row, = robot.measure_candidates([dict(observations=observations, plane=.8)], step=4)
    broken, valid = row["points"]
    assert row["status"] == "mixed"
    assert not broken["consistent"] and broken["status"] == "unknown"
    assert broken["pairs"][0]["pair_consistent"]
    assert broken["pairs"][0]["all_errors_px"] == pytest.approx([0, 0, 30])
    assert broken["plane_spread_mm"] > 40
    assert "all_errors_px" in repr(row)
    assert valid["consistent"] and np.allclose(valid["xyz"], [.05, .02, .79])


def test_prediction_and_overlay_provenance_are_kept_per_view():
    robot = Poses()
    observations = sample(robot, [.07, .0, .8], steps=(0, 4))
    robot._projections.remember(*observations[0][:2])
    row, = robot.measure_candidates([dict(observations=observations)], step=4, overlay=True)
    assert row["status"] == "predicted" and row["points"][0]["projected_views"] == [0]
    assert [panel["step"] for panel in robot.overlays] == [0, 4]
    assert row["overlay_errors"] == {"cam_right_wrist@4": "view missing"}
    assert row["evidence_id"] is None


def test_single_observation_tilted_plane_and_invalid_rows_isolated():
    robot = Poses()
    xyz = [.075, .04, .79]
    observations = sample(robot, xyz, steps=(0,))
    plane = dict(point=xyz, normal=[.3, 1, 2])
    rows = robot.measure_candidates([
        dict(observations=observations),
        dict(observations=observations * 2),
        dict(observations=[(*observations[0][:2], 5)], plane=plane),
        dict(observations=observations, plane=plane),
    ], step=4)
    assert [r["status"] for r in rows] == ["unknown"] * 3 + ["conditional"]
    assert np.allclose(rows[-1]["points"][0]["plane_xyz"], [xyz])


def test_degenerate_and_invalid_points_return_reasons():
    robot = Poses()
    observations = sample(robot, [[.1, .0, .8], [.12, .0, .8]], steps=(0, 4))
    observations[0][1][0, 0] = -2
    observations[0][1][1] = observations[1][1][1]
    row, = robot.measure_candidates([dict(observations=observations)], step=4)
    assert row["status"] == "unknown"
    assert "outside" in row["points"][0]["reason"]
    assert "parallax" in row["points"][1]["reason"]
    assert not robot.overlays


def test_missing_point_keeps_its_index_and_cannot_shift_the_next_point():
    robot = Poses()
    xyz = [[.08, 0, .81], [.10, .02, .77], [.12, -.03, .78]]
    observations = sample(robot, xyz)
    cam, rc, at = observations[0]
    observations[0] = cam, [rc[0], None, rc[2]], at
    row, = robot.measure_candidates([dict(observations=observations)], step=4)
    a, b, c = row["points"]
    assert np.allclose(a["xyz"], xyz[0]) and np.allclose(c["xyz"], xyz[2])
    assert b["status"] == "unknown" and "xyz" not in b
    json.dumps(row, allow_nan=False)
