"""Advisory RGB measurements on explicit pairs of features, without state changes."""

import numpy as np

from . import geometry


def _unit(vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or np.any(length < 1e-10):
        raise ValueError("Degenerate feature or plane normal")
    return vectors / length


def _on_plane(view, rc, plane):
    shape = rc.shape[:-1] + (3,)
    points = geometry.intersect_plane(
        view, rc.reshape(-1, 2), None, plane["point"], plane["normal"]
    )
    incidence = np.abs(_unit(points - view.pos) @ _unit(np.asarray(plane["normal"], float)))
    if incidence.min() < np.sin(np.radians(5)):
        raise ValueError("Grazing view of the assumed plane")
    return points.reshape(shape)


def _check_order(rays):
    # Exchanging a pair along the epipolar direction can yield a perfect
    # reprojection with an entirely spurious depth gap. Compare the apparent
    # separation in world coordinates so facing cameras can reverse image order.
    rays = _unit(rays)
    apparent = _unit(rays[:, 1] - rays[:, 0])
    if (apparent @ apparent.T).min() <= 0:
        raise ValueError("Ambiguous feature order. Check correspondences or use a plane")


def _centers(views, rc, plane, eps):
    observations = list(zip(views, rc, strict=True))
    if not geometry.marks_distinct(observations, eps):
        raise ValueError("Contour centers overlap within pixel uncertainty")
    if plane is None:
        _check_order(np.stack([geometry._rays(v, marks) for v, marks in observations]))
        fit = geometry.triangulate(observations)
        if not fit["consistent"].all() or fit["error_px"].max() > 2 * eps:
            raise ValueError("Weak parallax or disagreeing contour centers")
        pair = fit["xyz"]
        error = sum(geometry.position_uncertainty(views, xyz, residuals, eps)
                    for xyz, residuals in zip(pair, fit["error_px"], strict=True))
    else:
        positions = np.stack([_on_plane(v, marks, plane) for v, marks in observations])
        pair = positions.mean(axis=0)
        corners = eps * np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        bounds = []
        for v, marks in observations:
            if np.linalg.norm(geometry.project(v, pair) - marks, axis=-1).max() > min(5, 2 * eps):
                raise ValueError("Contour centers disagree on the assumed plane")
            samples = _on_plane(v, marks[:, None, :] + corners, plane)
            bounds.append(np.linalg.norm(samples - pair[:, None, :], axis=-1))
        error = np.max(bounds, axis=(0, 2)).sum()
    return np.linalg.norm(pair[1] - pair[0]), error, {}


def _line_support(views, marks, eps):
    """Fit a 3D line to image-line planes. Endpoints only delimit visible intervals."""
    rays = _unit(np.stack([geometry._rays(v, m) for v, m in zip(views, marks, strict=True)]))
    normals = _unit(np.cross(rays[:, 0], rays[:, 1]))
    if np.abs(normals @ normals.T).min() > np.cos(np.radians(5)):
        raise ValueError("Weak line parallax. Move the camera across the edge or use a plane")
    origins = np.stack([v.pos for v in views])
    _, _, axes = np.linalg.svd(normals)
    direction = axes[-1]
    transverse = axes[:2].T
    rhs = (normals * origins).sum(axis=1)
    origin = transverse @ np.linalg.lstsq(normals @ transverse, rhs, rcond=None)[0]
    # Closest point on the fitted line to each independently observed endpoint ray.
    projected = direction - (rays @ direction)[..., None] * rays
    denom = (projected**2).sum(axis=-1)
    if denom.min() < np.sin(np.radians(5))**2:
        raise ValueError("Edge viewed nearly end-on")
    t = (projected * (origins[:, None, :] - origin)).sum(axis=-1) / denom
    support = origin + t[..., None] * direction
    for v, xyz, pixels in zip(views, support, marks, strict=True):
        if np.linalg.norm(geometry.project(v, xyz) - pixels, axis=-1).max() > min(5, 2 * eps):
            raise ValueError("Edge directions disagree across views")
    return support


def _line_error(views, xyz, basis, normals, residual, eps):
    """Map image-line offsets to uncertainty across the common cross section."""
    delta = 1e-5 * basis
    jacobian = np.stack([
        (geometry.project(v, xyz + delta) - geometry.project(v, xyz - delta)) @ n / 2e-5
        for v, n in zip(views, normals, strict=True)
    ])
    if np.linalg.cond(jacobian) > 50 or np.linalg.norm(jacobian) < 1e-8:
        raise ValueError("Ill-conditioned edge measurement")
    bounds = eps * np.abs(normals).sum(axis=-1) + residual
    return np.abs(np.linalg.pinv(jacobian)) @ bounds


def _edges(views, rc, plane, eps, *, save_section=False):
    spans = rc[:, :, 1] - rc[:, :, 0]
    if np.linalg.norm(spans, axis=-1).min() < max(5, 4 * eps):
        raise ValueError("Selected edge too short for the pixel uncertainty")
    normals = _unit(spans)[..., ::-1] * [1, -1]
    if plane is None:
        segments = np.stack([_line_support(views, rc[:, i], eps) for i in range(2)], axis=1)
    else:
        segments = np.stack([_on_plane(v, marks, plane)
                             for v, marks in zip(views, rc, strict=True)])
    directions = _unit((segments[:, :, 1] - segments[:, :, 0]).reshape(-1, 3))
    if np.abs(directions @ directions.T).min() < np.cos(np.radians(6)):
        raise ValueError("Selected edges are not approximately parallel in 3D")
    axis = np.linalg.svd(directions, full_matrices=False)[2][0]
    along = segments @ axis
    lo, hi = along.min(axis=-1).max(), along.max(axis=-1).min()
    if hi <= lo:
        raise ValueError("Edges have no common visible span")
    widths, errors, projections = [], [], []
    for station in (lo, (lo + hi) / 2, hi):
        ratio = (station - along[:, :, 0]) / (along[:, :, 1] - along[:, :, 0])
        points = segments[:, :, 0] + ratio[..., None] * (segments[:, :, 1] - segments[:, :, 0])
        pair = points.mean(axis=0)
        if save_section and len(widths) == 1:
            section = pair.copy()
        pixels = np.stack([geometry.project(v, pair) for v in views])
        projections.append(pixels)
        residual = np.abs(((pixels - rc[:, :, 0]) * normals).sum(axis=-1))
        if residual.max() > min(5, 2 * eps):
            raise ValueError("Edge reprojections disagree across views")
        spacing = np.abs(((pixels[:, ::-1] - pixels) * normals).sum(axis=-1))
        if np.any(spacing <= 2 * eps * np.abs(normals).sum(axis=-1)):
            raise ValueError("Edges unresolved in the common visible span")
        delta = pair[1] - pair[0]
        width = np.linalg.norm(delta)
        basis = _unit(delta)[None, :]
        if plane is None:
            _check_order(np.stack([pair - v.pos for v in views]))
            basis = np.vstack((basis, _unit(np.cross(axis, delta))))
        # A depth offset perpendicular to the width only affects distance at
        # second order. Bound the far corner of the entire error rectangle.
        bounds = sum(_line_error(views, pair[i], basis, normals[:, i], residual[:, i], eps)
                     for i in range(2))
        widths.append(width)
        errors.append(np.hypot(width + bounds[0], bounds[-1] if plane is None else 0) - width)
    if np.linalg.norm(projections[-1] - projections[0], axis=-1).min() < 2 * eps:
        raise ValueError("Insufficient common visible span")
    error = max(errors) + max(abs(w - widths[1]) for w in widths)
    extras = dict(overlap_mm=round(float(hi - lo) * 1000, 2))
    if save_section and plane is None:
        extras["section_xyz"] = section.tolist()
    return widths[1], error, extras


def measure_features(selections, *, plane=None, pixel_error_px=2.0, save_section=False):
    """Measure the same ordered pair in each (view, first, second) selection.

    A supplied world plane is an assumption. Silhouette centroids may shift with
    perspective. Pixel error (floor 0.5 px) excludes calibration, correspondence
    and plane errors.
    """
    try:
        selections = list(selections)
        if not selections:
            raise ValueError("Select a pair of features")
        views = [v for v, _, _ in selections]
        if plane is None and len(views) < 2:
            raise ValueError("Use two separated views or supply an explicit world plane")
        if any(np.linalg.norm(v.pos - w.pos) < 1e-6
               for i, v in enumerate(views) for w in views[:i]):
            raise ValueError("Use distinct camera positions")
        candidates = [c for _, a, b in selections for c in (a, b)]
        kinds = {c["kind"] for c in candidates}
        if kinds == {"edge"}:
            field, shape, metric = "rc", (2, 2), "edge_spacing"
            if any(float(c.get("support", 4)) < 4 for c in candidates):
                raise ValueError("Weak edge support")
        elif kinds == {"contour"}:
            field, shape, metric = "center_rc", (2,), "center_distance"
        else:
            raise ValueError("Select only edges or only contours")
        rc = np.asarray([[a[field], b[field]] for _, a, b in selections], dtype=float)
        if rc.shape != (len(views), 2, *shape) or not np.isfinite(rc).all():
            raise ValueError("Invalid feature pixels")
        eps = float(pixel_error_px)
        residuals = np.asarray([c.get("residual_px", 0) for c in candidates], dtype=float)
        if (not np.isfinite(eps) or eps <= 0 or not np.isfinite(residuals).all()
                or residuals.min() < 0):
            raise ValueError("Invalid pixel uncertainty")
        eps = max(eps, 0.5) + residuals.max()
        if metric == "edge_spacing":
            width, error, extras = _edges(views, rc, plane, eps, save_section=save_section)
        else:
            width, error, extras = _centers(views, rc, plane, eps)
        if not np.isfinite([width, error]).all() or width <= error:
            raise ValueError("Distance unresolved within estimated pixel error")
        conditional = plane is not None or metric == "center_distance"
        if metric == "center_distance":
            extras["assumption"] = "Contour centroids mark the same points despite perspective."
        return dict(status="conditional" if conditional else "measured", advisory=True,
                    metric=metric, distance_mm=round(float(width) * 1000, 2),
                    error_mm=round(float(error) * 1000, 2), assumed_plane=plane is not None,
                    error_model="Pixel and fit only. Verify matching features, pose and plane.",
                    **extras)
    except (ValueError, TypeError, KeyError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(status="unknown", reason=str(exc), advisory=True)
