"""Observed landmark changes at two recorded times. Never authorize a motion or a goal."""

import numpy as np

from . import geometry
from .hosts.robodojo_kinematics import rot_from_quat
from .measurements import check_precision
from .view_comparison import read_views


def _line_turn(points, errors, axis):
    """Orientation of an ordered pair of features, not the object's full rotation."""
    lines = points[:, 1] - points[:, 0]
    if axis is not None:
        lines -= np.outer(lines @ axis, axis)
    radii = errors[:, :2].sum(axis=1)
    lengths = np.linalg.norm(lines, axis=1)
    if np.any(lengths <= radii):
        return dict(turn_note="First two marks too close to resolve a turn.")
    u, v = lines / lengths[:, None]
    cross = np.cross(u, v)
    angle = np.arctan2(np.linalg.norm(cross) if axis is None else cross @ axis, u @ v)
    return dict(line_turn_deg=float(np.degrees(angle)),
                turn_error_deg=float(np.degrees(np.arcsin(radii / lengths)).sum()))


def _fit(views, coords, pixels, axis):
    """Independent reconstruction per endpoint. A view's residual adds to its pixel floor."""
    observations = list(zip(views.values(), coords, strict=True))
    fit = geometry.triangulate(observations)
    if not fit["consistent"].all():
        raise ValueError("Weak parallax or conflicting marks. Check correspondence at each step.")
    points = fit["xyz"]
    bounds = [geometry.position_uncertainty(list(views.values()), pt, err, pixels, axis)
              for pt, err in zip(points, fit["error_px"], strict=True)]
    return points * 1000, np.array(bounds) * 1000


def _same_camera(a, b):
    return (a.shape == b.shape and (a.fx, a.fy, a.cx, a.cy) == (b.fx, b.fy, b.cx, b.cy)
            and np.allclose(a.pose, b.pose, rtol=0., atol=1e-9))


def _arm_change(robot, arm, times, result, *, points=None, view=None):
    """Compare with measured rigid tool motion. An off-center point also moves during a turn."""
    hands = [robot.state(at).arm(arm) for at in times]
    tcp = np.array([h.tcp_pos for h in hands])
    if view is not None:
        rc = geometry.project(view, tcp)
        # Perspective and depth can differ. No slip estimate from two image displacements.
        result["tcp_delta_rc_px"] = (rc[1] - rc[0]).tolist()
        return
    rot0, rot1 = (rot_from_quat(h.eef_quat) for h in hands)
    expected = (points[0] - tcp[0] * 1000) @ rot0 @ rot1.T + tcp[1] * 1000
    result["tcp_delta_mm"] = ((tcp[1] - tcp[0]) * 1000).tolist()
    result["vs_rigid_hand_mm"] = np.linalg.norm(points[1] - expected, axis=1).tolist()


def change(robot, step, *, before, after, axis=None, arm=None, pixel_error_px=2.):
    """Row i tracks the same landmark over time. No projections or motion targets as evidence."""
    check_precision(None, None, pixel_error_px)
    if axis is not None:
        axis = np.asarray(axis, float)
        if axis.shape != (3,) or not 0 < np.linalg.norm(axis) < np.inf:
            raise ValueError("axis needs a finite nonzero world 3-vector.")
        axis = axis / np.linalg.norm(axis)
    if arm is not None and arm not in ("left", "right"):
        raise ValueError("arm must be 'left' or 'right'.")
    earlier, later = (read_views(robot, step, views) for views in (before, after))
    first, last = earlier[0], later[0]
    times = [max(at for _, at in views) for views in (first, last)]
    if times[0] >= min(at for _, at in last):
        raise ValueError("Every before step must precede every after step.")
    if len(earlier[1][0]) != len(later[1][0]):
        raise ValueError("Match the number and order of marks before and after.")
    panels = {key: (None, marks) for views, coords in (earlier, later)
              for key, marks in zip(views, coords, strict=True)}
    if any(robot._projections.copied(cam, rc) for (cam, _), (_, rc) in panels.items()):
        return dict(status="predicted", reason="Use observed marks at both times."), panels

    result = dict(status="conditional", sources=[
        [f"{cam}@{at}" for cam, at in views] for views in (first, last)])
    if len(first) == len(last) == 1:
        view = next(iter(first.values()))
        if next(iter(first))[0] != next(iter(last))[0] or not _same_camera(view, next(iter(last.values()))):
            raise ValueError("Camera moved. Supply two views per endpoint for world displacement.")
        x, y = earlier[1][0], later[1][0]
        geometry._rays(view, np.vstack((x, y)))  # Same bounds and original-pixel checks as stereo.
        result.update(delta_rc_px=(y - x).tolist(), error_per_coord_px=2 * float(pixel_error_px),
                      scope="Image displacement only. Depth and world motion unresolved.")
        points = None
    else:
        view = None
        a, b = (_fit(*group, pixel_error_px, axis) for group in (earlier, later))
        points = np.stack((a[0], b[0]))
        errors = np.stack((a[1], b[1]))
        delta = points[1] - points[0]
        if axis is not None:
            result.update(axis=axis.tolist(), along_axis_mm=(delta @ axis).tolist(),
                          axial_error_mm=errors[:, :, 1].sum(axis=0).tolist())
            errors = errors[:, :, 0]
        result.update(delta_xyz_mm=delta.tolist(), error_mm=errors.sum(axis=0).tolist())
        if len(delta) >= 2:
            result.update(_line_turn(points, errors, axis))
    if arm is not None:
        result.update(arm=arm, hand_steps=times)
        try:
            _arm_change(robot, arm, times, result, points=points, view=view)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            result["hand_note"] = str(exc)
    return result, panels
