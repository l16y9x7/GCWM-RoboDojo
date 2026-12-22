"""Placement geometry is descriptive, never permission to open a gripper."""
from copy import deepcopy
import json

import numpy as np
import pytest

from GCWM.placement_geometry import placement_geometry, proxy_placement


def plane(center=(0, 0, 0), normal=(0, 0, 1), **info):
    return dict(center_xyz=center, normal=normal, **info)


def test_tilted_contact_face_and_foot_have_different_offsets():
    face = plane([.010, 0, .041], [3, 0, 4], depth_m=.05, foot_radius_m=.02,
                 source="two views", error_mm=1.25, step=3)
    ref = plane(radius_m=.045, source="rim", error_mm=.5)
    snapshot = deepcopy(face)
    r = placement_geometry(face, ref)
    assert face == snapshot
    assert r["offset_mm"] == 10 and r["center_delta_xyz_mm"] == [-10, 0, 0]
    assert r["tilt_deg"] == 36.87 and r["plane_gap_mm"] == 41
    assert r["foot_delta_xyz_mm"] == [20, 0, 0] and r["foot_offset_mm"] == 20
    assert r["foot_gap_mm"] == 1 and r["foot_gap_range_mm"] == [-11, 13]
    assert r["foot_margin_lower_mm"] == 5 and "projected_margin_lower_mm" not in r
    assert r["input_error_sum_mm"] == 1.75 and r["sources"] == ["two views", "rim"]
    assert r["step"] == 3 and r["status"] == "estimated"
    assert not {"ready", "allowed", "stable", "confirmed", "evidence_id"}.intersection(r)
    json.dumps(r, allow_nan=False)


def test_support_frame_can_be_vertical_and_underconstrained_dimensions_stay_absent():
    face = plane([.050, .008, -.006], [1, 0, 0])
    r = placement_geometry(face, plane(normal=(1, 0, 0)))
    assert r["tilt_deg"] == 0 and r["plane_gap_mm"] == 50
    assert r["offset_mm"] == 10 and r["center_delta_xyz_mm"] == [0, -8, 6]
    assert not any("foot" in key or "margin" in key or "error" in key for key in r)
    assert placement_geometry(plane(normal=[0, 0, -1]), plane())["tilt_deg"] == 180


def test_projected_nonuniform_polygon_uses_area_centroid_not_vertex_average():
    base = np.array([[-20, -30, 0], [20, -30, 0], [20, 30, 0], [-20, 30, 0]]) / 1000.
    face = np.vstack([base[0], np.linspace(base[1], base[2], 10), base[3], base[0]]) * .5
    face += [.013, .004, .002]
    r = placement_geometry(dict(outline_xyz=face[::-1]), dict(outline_xyz=base))
    assert r["center_delta_xyz_mm"] == [-13., -4., 0.]
    assert r["projected_margin_mm"] == -3
    assert r["tilt_deg"] == 0 and r["plane_gap_mm"] == 2


def test_registration_does_not_conflate_rim_or_gap_with_verified_support():
    r = placement_geometry(plane([.01, 0, .02], [3, 0, 4], radius_m=.02),
                           plane(radius_m=.025))
    assert r["projected_margin_lower_mm"] == -5
    assert "foot_gap_range_mm" not in r and "projected_margin_mm" not in r


@pytest.mark.parametrize("source", [
    {"normal": [1, 0, 0]}, plane(normal=[0, 0, 0]), plane(foot_radius_m=.01),
    plane(radius_m=np.nan), plane(error_mm=-1), plane(step=4), plane(depth_m=-1),
    {"outline_xyz": [[0, 0, 0], [1, 0, 0], [2, 0, 0]]},
    {"outline_xyz": [[0, 0, 0], [1, 0, 0], [1, 1, .1], [0, 1, 0]]},
])
def test_invalid_or_stale_evidence_has_no_estimate(source):
    with pytest.raises(ValueError):
        placement_geometry(source, plane(step=5))


def layers():
    ring = [dict(center=[.04 * np.cos(t), .04 * np.sin(t), .03])
            for t in np.linspace(0, np.pi * 2, 8, endpoint=False)]
    return [*ring, dict(center=[0, 0, -.02])]


def test_world_proxy_from_wrist_and_registered_sections_is_advisory():
    tilt = np.array([[.8, 0, .6], [0, 1, 0], [-.6, 0, .8]])
    moving = dict(parts=layers(), offset=[.015, 0, 0], axes=np.eye(3))
    base = dict(parts=layers(), center=[0, 0, .005])
    r = proxy_placement(moving, base, [.005, 0, .06], tilt)
    assert r["tilt_deg"] == 36.87
    assert r["offset_mm"] == 5 and r["center_delta_xyz_mm"] == [-5, 0, 0]
    assert r["plane_gap_mm"] == 0 and "proxy" in r["scope"]
    # An updated box without sections no longer carries this estimate.
    assert proxy_placement(dict(offset=moving["offset"]), base, [.005, 0, .06], tilt) is None
    moving["parts"].pop(1)
    assert proxy_placement(moving, base, [.005, 0, .06], tilt) is None


def test_tall_axial_proxy_and_horizontal_axis_ambiguity():
    parts = layers()
    parts[-1]["center"][-1] = -.22
    moving = dict(parts=parts, offset=[0, 0, 0])
    base = dict(parts=layers(), center=[0, 0, 0])
    row = proxy_placement(moving, base, [0, 0, .25], np.eye(3))
    assert row["tilt_deg"] == 0 and row["plane_gap_mm"] == 0
    horizontal = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    assert proxy_placement(moving, base, [0, 0, .25], horizontal) is None
