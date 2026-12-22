"""Read-only, relative placement estimates. No seat, release or contact verdict."""

from copy import deepcopy

import numpy as np

from .hosts.robodojo_scene import box_axes
from .outline_geometry import _polygon, compare_outlines


def _number(value, shape):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Expected finite numbers of the stated dimensions.")
    return a.astype(float, copy=False)


def _basis(n):
    u = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
    u /= np.linalg.norm(u)
    return np.column_stack((u, np.cross(n, u)))


def _surface(spec, moving):
    if not isinstance(spec, dict):
        raise ValueError("Supply moving and support geometry dictionaries.")
    sizes = {"radius_m", "error_mm"}
    if moving:
        sizes.update(("depth_m", "foot_radius_m"))
    if spec.keys() - sizes - {"center_xyz", "normal", "outline_xyz", "source", "step"}:
        raise ValueError("Use center_xyz + normal or outline_xyz with optional dimensions and source.")
    for key in sizes & spec.keys():
        value = float(_number(spec[key], ()))
        if value < 0 or (value == 0 and "radius" in key):
            raise ValueError(f"Invalid {key}.")
    if "foot_radius_m" in spec and "depth_m" not in spec:
        raise ValueError("Supply depth_m to locate the foot.")
    if "source" in spec and not isinstance(spec["source"], str):
        raise ValueError("Use text for source.")
    n = None
    if "normal" in spec:
        n = _number(spec["normal"], (3,))
        length = np.linalg.norm(n)
        if not 0 < length < np.inf:
            raise ValueError("Supply a nonzero normal.")
        n = n / length
    if "outline_xyz" not in spec:
        if n is None or "center_xyz" not in spec:
            raise ValueError("Supply center_xyz + normal or an ordered world outline_xyz.")
        return _number(spec["center_xyz"], (3,)), n, None
    if "radius_m" in spec or "center_xyz" in spec:
        raise ValueError("Use one face representation, a full outline or a center and normal.")
    vertices = spec["outline_xyz"]
    if np.ndim(vertices) != 2 or not 3 <= len(vertices) <= 512:
        raise ValueError("Use 3–512 ordered 3D boundary vertices.")
    points = _number(vertices, (len(vertices), 3))
    origin = points.mean(0)
    if n is None:
        _, scales, axes = np.linalg.svd(points - origin, full_matrices=False)
        if scales[1] <= scales[0] * 1e-8:
            raise ValueError("Need noncollinear boundary points.")
        n = axes[-1] if axes[-1, 2] >= 0 else -axes[-1]
        if "depth_m" in spec and abs(n[2]) < 1e-8:
            raise ValueError("Supply an outward normal to locate the foot of a vertical face.")
    basis = _basis(n)
    # Reject an inconsistent plane rather than projecting a folded shape as one face.
    residual = (points - origin) @ n
    if np.ptp(residual) > max(1e-8, 2 * spec.get("error_mm", 0.) / 1000.):
        raise ValueError("Nonplanar outline. Check vertices or supply the measured error_mm.")
    # Area centroid is invariant to sampling density and vertex winding.
    xy = _polygon((points - origin) @ basis) / 1000.
    nxt = np.roll(xy, -1, axis=0)
    weights = xy[:, 0] * nxt[:, 1] - xy[:, 1] * nxt[:, 0]
    centroid = (weights @ (xy + nxt)) / (3 * weights.sum())
    return origin + basis @ centroid, n, origin + xy @ basis.T


def _offset(point, origin, axis):
    delta = (origin - point) * 1000.
    gap = -float(delta @ axis)
    shift = delta + gap * axis
    return round(float(np.linalg.norm(shift)), 2), shift.round(2).tolist(), round(gap, 2)


def _angle(n, axis):
    return round(float(np.degrees(np.arctan2(np.linalg.norm(np.cross(n, axis)), n @ axis))), 2)


def placement_geometry(moving, support, *, step=None):
    """Compare a moving face with a reference plane in world metres.

    Each dict supplies center_xyz and normal (pointing away from the foot), or
    an ordered outline_xyz (upwards by default). Optional source, step, error_mm
    and radius_m for circles. Moving depth_m locates the foot along -normal,
    with optional foot_radius_m. Deltas center a feature in the support plane
    at fixed attitude. Positive gaps are on the support normal side.
    """
    center, n, outline = _surface(moving, True)
    target, axis, region = _surface(support, False)
    for spec in (moving, support):
        if "step" in spec:
            if type(spec["step"]) is not int or spec["step"] < 0:
                raise ValueError("Use a nonnegative observation step.")
            if step is None:
                step = spec["step"]
            if step != spec["step"]:
                raise ValueError("Placement inputs refer to different observations.")
    offset, shift, gap = _offset(center, target, axis)
    result = dict(status="estimated", scope="Geometry only. Support and stability unverified.",
                  offset_mm=offset, center_delta_xyz_mm=shift, plane_gap_mm=gap,
                  tilt_deg=_angle(n, axis))
    if step is not None:
        result["step"] = step
    if "source" in moving or "source" in support:
        result["sources"] = [moving.get("source"), support.get("source")]
    if "error_mm" in moving and "error_mm" in support:
        result["input_error_sum_mm"] = float(moving["error_mm"]) + float(support["error_mm"])
    if outline is not None and region is not None and abs(n @ axis) > 1e-8:
        basis = _basis(axis)
        m = compare_outlines((outline - target) @ basis, (region - target) @ basis, error_mm=0.)
        result["projected_margin_mm"] = round(m["containment_margin_mm"], 2)
    # A tilted circle projects to an ellipse inside a disk of the same radius.
    # A negative lower bound alone does not prove an overhang.
    if "radius_m" in moving and "radius_m" in support:
        result["projected_margin_lower_mm"] = round(
            1000. * (float(support["radius_m"]) - float(moving["radius_m"])) - offset, 2)
    if "depth_m" in moving:
        foot = center - n * moving["depth_m"]
        off, delta, distance = _offset(foot, target, axis)
        result.update(foot_offset_mm=off, foot_delta_xyz_mm=delta, foot_gap_mm=distance)
        if "foot_radius_m" in moving:
            radius = 1000. * float(moving["foot_radius_m"])
            dz = float(np.linalg.norm(np.cross(n, axis))) * radius
            result["foot_gap_range_mm"] = [round(distance - dz, 2), round(distance + dz, 2)]
            if "radius_m" in support:
                result["foot_margin_lower_mm"] = round(
                    1000. * float(support["radius_m"]) - off - radius, 2)
    return result


def _layer_axis(box, center, axes):
    """Only infer an axis from unambiguous, coaxial layers of part centers."""
    parts = box.get("parts")
    if not parts or len(parts) < 4:
        return None
    points = np.asarray([part["center"] for part in parts]) @ (axes @ box_axes(box)).T
    # A full symmetric section has two equal transverse moments. Test the
    # section centers too, so a truncated or off-axis guard gives no advice.
    mean = points.mean(0)
    _, s, v = np.linalg.svd(points - mean, full_matrices=False)
    if s[0] - s[1] < 1e-6 * s[0] and s[2] < .99 * s[1]:
        n = v[-1]
    elif s[1] - s[2] < 1e-6 * s[1] and s[1] < .99 * s[0]:
        n = v[0]
    else:
        return None
    if abs(n[2]) < 1e-6:  # No upper/lower ordering for a horizontal axis.
        return None
    if n[2] < 0:
        n = -n
    height = points @ n
    layers = np.split(np.argsort(height), np.flatnonzero(np.diff(np.sort(height)) > 1e-7) + 1)
    if len(layers) < 2 or len(layers[-1]) < 3:
        return None
    for indices in layers:
        offsets = points[indices] - mean
        lateral = offsets - np.outer(offsets @ n, n)
        radii = np.linalg.norm(lateral, axis=1)
        if (np.linalg.norm(lateral.mean(0)) > 1e-7 or np.ptp(radii) > 1e-7
                or (len(indices) < 3 and radii.max() > 1e-7)):
            return None
    return center + points[layers[0]].mean(0), center + points[layers[-1]].mean(0), n


def proxy_placement(payload, support, tcp_xyz, tcp_axes):
    """Compare registered section centers only. No physical surfaces inferred."""
    try:
        axes = _number(tcp_axes, (3, 3))
        center = _number(tcp_xyz, (3,)) + axes @ payload["offset"]
        subject = _layer_axis(payload, center, axes)
        target = _layer_axis(support, _number(support["center"], (3,)), np.eye(3))
        if subject is None or target is None:
            return None
        lower, _, n = subject
        _, upper, axis = target
        offset, shift, gap = _offset(lower, upper, axis)
        return dict(scope="proxy layers only", tilt_deg=_angle(n, axis),
                    offset_mm=offset, center_delta_xyz_mm=shift, plane_gap_mm=gap)
    except (TypeError, ValueError, KeyError, ArithmeticError, np.linalg.LinAlgError):
        return None


def placement_preview(robot, commands, report):
    """Read the start of an actual preview, never a hypothetical route end or a prior pose."""
    from .hosts.robodojo_kinematics import rot_from_quat

    ledger = robot._ledger
    memory, search = ledger.memory, ledger.preview_search
    contact = commands.get("contact") or {}
    state = robot._last_state
    checks = {}
    for arm in robot.ARMS:
        cmd = commands.get(arm, {})
        payload = memory._facts.get("load/" + arm)
        if not payload or payload.get("status") != "estimated":
            continue
        opening = cmd.get("gripper") == robot.OPEN
        target = None
        if contact.get("body") == "payload" and contact.get("arm") == arm:
            target = contact.get("obstacle")
        support = memory.boxes.get(target)
        note = {}
        if (support and payload.get("parts") and state is not None and state.step == memory.step
                and support.get("shape", {}).get("parts") and "recheck_offset" not in support):
            wrist = state.arm(arm)
            box = dict(support["shape"], center=support["center"])
            estimate = proxy_placement(payload, box, wrist.tcp_pos, rot_from_quat(wrist.eef_quat))
            if estimate:
                note.update(estimate, relative_to=target, at="current pose, before move")
        if opening:
            note["release_scope"] = ("Opening tests hand motion only. Support and stability unverified. "
                                     "Optional geometry: measure_candidates row placement=[moving,support].")
        if note:
            note["step"] = memory.step
            checks[arm] = note
            if search is not None:
                search.placement_checks[arm] = (memory.version, deepcopy(note))
    if checks:
        report["placement_check"] = checks


def placement_hint(robot, printed):
    """Expose one estimate even if a batch solver only printed the winning index."""
    search = robot._ledger.preview_search
    if not search or not search.placement_checks:
        return
    memory = robot._ledger.memory
    live = {a: note for a, (version, note) in search.placement_checks.items()
            if version == memory.version and note["step"] == memory.step and repr(note) not in printed}
    if live:
        return live
