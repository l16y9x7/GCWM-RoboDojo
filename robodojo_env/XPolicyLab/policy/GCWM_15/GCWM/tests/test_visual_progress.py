"""Relative motion is a read-only estimate, never a grasp or insertion verdict."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM import geometry
from GCWM.hosts.robodojo_sight import View, intrinsic_matrix
from GCWM.measurements import ProjectionHistory
from GCWM.visual_batch import VisualMarks

from .test_outline_vision import Camera


class Demo(Camera):
    def __init__(self):
        super().__init__()
        self.now = 4
        self._projections = ProjectionHistory()
        self._visual_marks = VisualMarks()
        self.tiles = []

    def _view(self, camera, step):
        pose = np.eye(4)
        pose[:3, 3] = {
            "head": [-.16, 0, 1.2],
            "left": [.1 + step * .01, 0, 1.2],
        }[camera]
        return View(intrinsic_matrix(360), pose)

    def state(self, step=-1):
        rot = [1, 0, 0, 0] if step < 2 else [.7071, 0, 0, .7071]
        hand = SimpleNamespace(tcp_pos=[0, 0, .8 if step < 2 else .785], eef_quat=rot)
        return SimpleNamespace(step=self.now if step == -1 else step, arm=lambda _: hand)

    def inspect_views(self, tiles):
        self.tiles += tiles
        return {}


def marks(robot, xyz, t):
    return [(c, geometry.project(robot._view(c, t), xyz), t) for c in ("head", "left")]


def test_two_endpoints_report_signed_turn_and_hand_residual_not_tcp_slip():
    r = Demo()
    a = marks(r, [[.02, 0, .8], [.12, 0, .8]], 0)
    b = marks(r, [[0, .02, .785], [0, .12, .785]], 4)
    row, = r.measure_candidates([dict(before=a, after=b, axis=[0, 0, -2], arm="left")],
                                step=4, overlay=True)
    assert row["status"] == "conditional" and row["evidence_id"] is None
    assert row["along_axis_mm"] == pytest.approx([15, 15])
    assert row["line_turn_deg"] == pytest.approx(-90)
    assert 0 < row["turn_error_deg"] < 90
    assert np.all(np.array(row["axial_error_mm"]) <= row["error_mm"])
    assert row["tcp_delta_mm"] == pytest.approx([0, 0, -15])
    assert row["vs_rigid_hand_mm"] == pytest.approx([0, 0], abs=1e-6)
    assert np.allclose(row["delta_xyz_mm"], [[-20, 20, -15], [-120, 120, -15]])
    assert [t["step"] for t in r.tiles] == [0, 0, 4, 4]
    assert not r._visual_marks._items
    assert json.loads(json.dumps(row, allow_nan=False)) == row
    assert "evidence_id" not in repr(row)


def test_stationary_feature_when_hand_moves_is_not_mistaken_for_axial_progress():
    r = Demo()
    a = marks(r, [0, 0, .8], 0)
    b = marks(r, [0, 0, .8], 4)
    rows = r.measure_candidates([
        dict(before=a, after=b, axis=[0, 0, 1], arm="right", pixel_error_px=v)
        for v in [1., 2.]
    ], step=4)
    assert rows[0]["vs_rigid_hand_mm"] == pytest.approx([15])
    assert rows[0]["along_axis_mm"] == pytest.approx([0], abs=1e-6)
    assert rows[1]["axial_error_mm"][0] > rows[0]["axial_error_mm"][0] > 0
    assert "line_turn_deg" not in rows[1]


def test_fixed_camera_only_reports_pixels_and_rejects_moved_viewpoint():
    r = Demo()
    a = marks(r, [0, 0, .8], 0)
    b = marks(r, [.02, .01, .8], 4)
    ok, bad = r.measure_candidates([
        dict(before=[a[0]], after=[b[0][:2]], arm="left", axis=[0, 0, 1]),
        dict(before=[a[1]], after=[b[1]])
    ], step=4)
    assert np.allclose(ok["delta_rc_px"], [[-9, 18]])
    assert ok["error_per_coord_px"] == 4
    assert "tcp_delta_rc_px" in ok and "along_axis_mm" not in ok
    assert "vs_rigid_hand_mm" not in ok
    assert bad["status"] == "unknown" and "moved" in bad["reason"]


def test_invalid_correspondences_never_fall_back_to_favorable_motion():
    r = Demo()
    a = marks(r, [0, 0, .8], 0)
    b = marks(r, [.1, 0, .8], 4)
    wrong = marks(r, [.1, 0, .8], 4)
    wrong[0][1][0] += 50
    rows = r.measure_candidates([
        dict(before=b, after=a),
        dict(before=a, after=wrong),
        dict(before=a, after=b, axis=[0., 0., 0.]),
        dict(before=a, after=b, pixel_error_px=0),
        dict(before=a, after=marks(r, [[0, 0, .8], [.1, 0, .8]], 4)),
        dict(before=[("head", [-1, 0], 0)], after=[b[0]]),
        dict(before=a, after=b),
    ], step=4)
    assert all(x["status"] == "unknown" and "delta_xyz_mm" not in x for x in rows[:-1])
    assert rows[-1]["status"] == "conditional"
    r._projections.remember(*a[0][:2])
    row, = r.measure_candidates([dict(before=a, after=b)], step=4)
    assert row["status"] == "predicted" and "delta_xyz_mm" not in row


def test_short_or_axial_segment_yields_no_unreliable_turn():
    r = Demo()
    a = marks(r, [[0, 0, .8], [0, 0, .81]], 0)
    b = marks(r, [[0, 0, .79], [0, 0, .8]], 4)
    row, = r.measure_candidates([dict(before=a, after=b, axis=[0, 0, 1])], step=4)
    assert row["along_axis_mm"] == pytest.approx([-10, -10])
    assert "line_turn_deg" not in row and "turn_note" in row


def test_same_step_or_earlier_data_has_no_change_tip_and_new_endpoint_has_one():
    r = Demo()
    vm = r._visual_marks
    for i, at in enumerate([1, 1, 0, 1, 3, 4], 1):
        m = marks(r, [.02, 0, .8], at)
        views = [(c, at, r._view(c, at)) for c, rc, t in m]
        lm = SimpleNamespace(current_cell=i, memory=SimpleNamespace(step=4, physical_epoch=4))
        fit = vm.solve(lm, "triangulate", views, [rc for c, rc, t in m],
                       lambda: geometry.triangulate(
                           [(r._view(c, t), rc) for c, rc, t in m], precision=True))
        vm.precision(i, views, fit, 4)
        assert bool(vm.batch_hint(i)) == (i == 5)
