"""Read-only geometry on calibrated RGB views, in world metres and original pixels."""

import numpy as np

UNRESOLVED_SIGN = "Gap is within the estimated pixel error"


def _points(value, size):
    a = np.asarray(value, dtype=float)
    if a.ndim not in (1, 2) or a.shape[-1] != size or not a.size or not np.isfinite(a).all():
        raise ValueError(f"Expected one finite {size}-vector or a nonempty N×{size} array")
    return a


def _rays(view, rc, *, observation=None):
    rc = _points(rc, 2)
    outside = np.any((rc < 0) | (rc >= view.shape), axis=-1)
    if np.any(outside):
        index = int(np.argmax(outside))
        row, col = rc.reshape(-1, 2)[index]
        height, width = view.shape
        source = f"observations[{observation}] " if observation is not None else ""
        pixel = f"rc[{index}]" if rc.ndim == 2 else "rc"
        raise ValueError(
            f"{source}{pixel} = ({row}, {col}) is outside the original camera image. "
            f"Use (row, col) with 0 <= row < {height} and 0 <= col < {width}."
        )
    return view.rays(rc[..., 0], rc[..., 1])


def project(view, xyz):
    row, col, depth = view.project(_points(xyz, 3))
    if np.any(depth <= 1e-9):
        raise ValueError("Point at or behind the camera")
    return np.stack((row, col), axis=-1)


def intersect_plane(view, rc, z, point, normal):
    if z is not None:
        if point is not None or normal is not None:
            raise ValueError("Supply either z or point and normal")
        point, normal = [0, 0, float(z)], [0, 0, 1]
    p, n = _points(point, 3), _points(normal, 3)
    if p.ndim != 1 or n.ndim != 1 or np.linalg.norm(n) == 0:
        raise ValueError("Supply one plane point and a nonzero normal")
    n = n / np.linalg.norm(n)
    rays = _rays(view, rc)
    denom = rays @ n
    if np.any(np.abs(denom) < 1e-6):
        raise ValueError("Ray parallel to plane")
    depth = ((p - view.pos) @ n) / denom
    if np.any(depth <= 0):
        raise ValueError("Plane intersection at or behind the camera")
    return view.pos + rays * depth[..., None]


def triangulate(observations, *, precision=False):
    """Fit stationary points, optionally reporting their local sensitivity to image marks.

    sensitivity_mm_per_px: largest single-view 3D response per pixel of mark motion.
    position_error_mm: first-order envelope for independent row/column errors of
    ±(1 px + that view's reprojection residual). Neither accounts for a mistaken
    match, moving object or camera calibration error. No change to consistency.
    """
    if len(observations) < 2:
        raise ValueError("Supply at least two views of the same point(s)")
    rays = [_rays(view, rc, observation=i) for i, (view, rc) in enumerate(observations)]
    if len({r.shape for r in rays}) != 1:
        raise ValueError("Match the number and order of points in all views")
    # (..., views, 3). Minimise summed squared perpendicular distances to rays.
    d = np.stack(rays, axis=-2)
    norms = np.linalg.norm(d, axis=-1, keepdims=True)
    d /= norms
    origins = np.stack([view.pos for view, _ in observations])
    cosine = np.min(np.abs(d @ d.swapaxes(-1, -2)), axis=(-2, -1))
    angle = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
    if np.any(angle < 1) or np.max(np.linalg.norm(origins - origins[0], axis=1)) < 1e-6:
        raise ValueError("Insufficient parallax. Use a more separated camera position")
    planes = np.eye(3) - d[..., :, None] * d[..., None, :]
    rhs = (planes @ origins[..., None]).sum(axis=-3)
    matrix = planes.sum(axis=-3)
    xyz = np.linalg.solve(matrix, rhs)[..., 0]
    errors = np.stack([
        np.linalg.norm(project(view, xyz) - rc, axis=-1) for view, rc in observations
    ], axis=-1)
    # A coarse diagnostic only. Similar rays or wrong correspondences can still fit.
    result = dict(xyz=xyz, error_px=errors, angle_deg=angle,
                  consistent=(angle >= 5) & (errors.max(axis=-1) <= 5))
    if precision:
        # Differentiate the same line-distance solve, including off-ray residuals.
        # Raw pinhole ray directions are affine in (row, column). Normalization
        # projects each derivative into the plane perpendicular to the unit ray.
        raw = np.stack([np.stack((-v.rot[:, 1] / v.fy, v.rot[:, 0] / v.fx), axis=1)
                        for v, _ in observations])
        derivative = (planes @ raw) / norms[..., None]
        offset = xyz[..., None, :] - origins
        # A dx = (d' dᵀ + d d'ᵀ)(x - camera) for each view and pixel coordinate.
        local = (derivative * np.sum(d * offset, axis=-1)[..., None, None]
                 + d[..., None] * np.sum(derivative * offset[..., None], axis=-2, keepdims=True))
        jac = np.linalg.solve(matrix[..., None, :, :], local) * 1000.
        result["sensitivity_mm_per_px"] = np.linalg.norm(jac, ord=2, axis=(-2, -1)).max(axis=-1)
        bounds = np.sum(np.abs(jac) * (errors + 1.)[..., None, None], axis=(-3, -1))
        result["position_error_mm"] = np.linalg.norm(bounds, axis=-1)
    return result


def marks_distinct(observations, pixel_error_px):
    """The two pixel uncertainty boxes do not overlap in any selected view."""
    return all(np.max(np.abs(np.diff(rc, axis=0))) > 2 * pixel_error_px for _, rc in observations)


def indistinguishable_features(points, errors, other_points, other_errors):
    """Compare like landmarks across pairs using their individual 3D error radii."""
    distance = np.linalg.norm(np.subtract(points, other_points), axis=1)
    return distance <= np.add(errors, other_errors)


def precision_rank(distinct, lateral, axial, position, tolerance, axial_tolerance):
    """Rank predicted and observed camera sets by uncertainty, never apparent alignment."""
    ratio = position if tolerance is None else lateral / tolerance
    if axial_tolerance is not None:
        ratio = max(ratio, axial / axial_tolerance)
    return not distinct, ratio, position


def position_uncertainty(views, xyz, residuals, pixel_error_px=2., axis=None):
    """First-order spatial bounds for the same pixel model in tip and gap measurements."""
    increment = 1e-5
    offsets = np.eye(3) * increment
    jacobian = np.vstack([
        ((project(view, xyz + offsets) - project(view, xyz - offsets)) / (2 * increment)).T
        for view in views
    ])
    inverse = np.linalg.pinv(jacobian)
    pixel_bounds = np.repeat(pixel_error_px + residuals, 2)
    position = float(np.linalg.norm(np.abs(inverse) @ pixel_bounds))
    if axis is None:
        return position
    axial = float(np.abs(axis @ inverse) @ pixel_bounds)
    transverse = (np.eye(3) - np.outer(axis, axis)) @ inverse
    lateral = float(np.linalg.norm(np.abs(transverse) @ pixel_bounds))
    return position, axial, min(position, lateral)


def approach_gap(observations, direction, pixel_error_px):
    """Signed separation from a visible moving feature to its destination along a world axis."""
    axis = _points(direction, 3)
    if axis.shape != (3,) or not np.isfinite(np.linalg.norm(axis)) or np.linalg.norm(axis) == 0:
        raise ValueError("Supply one nonzero world direction pointing into the approach")
    axis = axis / np.linalg.norm(axis)
    if not np.isfinite(pixel_error_px) or pixel_error_px <= 0:
        raise ValueError("pixel_error_px must be positive")
    if any(np.shape(rc) != (2, 2) for _, rc in observations):
        raise ValueError("Each view needs two original (row, col) pixels: "
                         "moving feature, then destination")
    try:
        fit = triangulate(observations)
    except ValueError as exc:
        return {"status": "unknown", "reason": str(exc)}
    result = {"min_ray_angle_deg": float(fit["angle_deg"].min()),
              "max_reprojection_error_px": float(fit["error_px"].max())}
    if not fit["consistent"].all():
        return {**result, "status": "unknown",
                "reason": "Weak parallax or disagreeing pixel matches"}
    tip, surface = fit["xyz"]
    delta = surface - tip
    gap = float(delta @ axis)
    views = [view for view, _ in observations]
    axial_errors = []
    lateral_errors = []
    position_errors = []
    for xyz, residuals in zip(fit["xyz"], fit["error_px"], strict=True):
        position, axial, transverse = position_uncertainty(
            views, xyz, residuals, pixel_error_px, axis)
        position_errors.append(position)
        axial_errors.append(axial)
        lateral_errors.append(transverse)
    lateral = delta - gap * axis
    error = sum(axial_errors)
    result.update(gap_m=gap, error_m=error, position_error_m=sum(position_errors),
                  position_errors_m=position_errors, lateral_error_m=sum(lateral_errors),
                  lateral_errors_m=lateral_errors,
                  distinct_views=sum(marks_distinct([obs], pixel_error_px) for obs in observations),
                  direction=axis.tolist(), axial_errors_m=axial_errors,
                  tip_xyz=tip.tolist(), surface_xyz=surface.tolist(),
                  lateral_offset_m=float(np.linalg.norm(lateral)),
                  lateral_delta_xyz=lateral.tolist())
    if abs(gap) <= error:
        return {**result, "status": "unknown", "reason": UNRESOLVED_SIGN}
    return {**result, "status": "measured"}


def landmark_travel(previous, current):
    """Signed travel of the same two marked features across a short translation."""
    if any(m and m.get("provenance") == "projection" for m in (previous, current)):
        return {"status": "unknown", "reason": "Travel requires two observed endpoints."}
    if previous is None or previous["step"] >= current["step"]:
        return {"status": "unknown",
                "reason": "Use an earlier numbered measurement of the same pair"}
    if "tip_xyz" not in previous or "tip_xyz" not in current:
        return {"status": "unknown", "reason": "Both endpoints need two triangulated landmarks"}
    axis = current["direction"]
    if not np.allclose(axis, previous["direction"], atol=1e-7, rtol=0):
        return {"status": "unknown", "reason": "Use the same world direction for both measurements"}
    before, after = (np.array([m["tip_xyz"], m["surface_xyz"]]) for m in (previous, current))
    tip, surface = (after - before) @ axis
    errors = np.add(previous["axial_errors_m"], current["axial_errors_m"])
    delta = float(surface - tip)
    error = float(errors.sum())
    return {"status": "measured", "from_step": previous["step"], "to_step": current["step"],
            "tip_m": float(tip), "surface_m": float(surface),
            "error_m_per_landmark": errors.tolist(),
            "surface_minus_tip_bounds_m": [delta - error, delta + error]}


def check_projection(view, xyz, observed, image):
    rc = project(view, xyz)
    result = dict(rc=rc, in_frame=np.all((rc >= 0) & (rc < view.shape), axis=-1))
    if observed is not None:
        observed = _points(observed, 2)
        if observed.shape != rc.shape:
            raise ValueError("Supply one observed (row, col) per projected point")
        result["error_px"] = np.linalg.norm(rc - observed, axis=-1)
    if image is not None:
        from PIL import Image, ImageDraw

        canvas = Image.fromarray(image).copy()
        if canvas.size != tuple(reversed(view.shape)):
            raise ValueError("Overlay requires the original camera resolution")
        draw = ImageDraw.Draw(canvas)
        if observed is not None:
            for r, c in np.atleast_2d(observed):
                draw.ellipse((c - 6, r - 6, c + 6, r + 6), outline="yellow", width=2)
        for i, (r, c) in enumerate(np.atleast_2d(rc)):
            if 0 <= r < canvas.height and 0 <= c < canvas.width:
                draw.line((c - 4, r, c + 4, r), fill="cyan", width=2)
                draw.line((c, r - 4, c, r + 4), fill="cyan", width=2)
                draw.text((c + 6, r + 3), str(i), fill="cyan", stroke_width=1, stroke_fill="black")
        result["image"] = np.asarray(canvas)
    return result
