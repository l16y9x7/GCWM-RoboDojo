"""Refine a pair of visible corners on one original RGB image, without scene priors."""

import numpy as np

_RADIUS = 9  # One pixel of padding for the derivative stencil.
_GRID = np.indices((2 * _RADIUS - 1,) * 2).reshape(2, -1).T - (_RADIUS - 1)


def _fit(points, gradients, seed, radius):
    """Intersect local edge tangents by weighted least squares in (row, col)."""
    centre = seed
    for i in range(6):
        distance = np.linalg.norm(points - centre, axis=1)
        weights = np.clip(radius - distance, 0, 1)
        if i:
            # Near the vertex the two blurred edges bias each other's normals.
            weights *= np.clip(distance - 1, 0, 1)
        normals = gradients * weights[:, None, None]
        a = normals.reshape(-1, 2)
        b = np.einsum("ikj,ij->ik", normals, points).ravel()
        gram = a.T @ a
        weak, strong = np.linalg.eigvalsh(gram)
        if weak < max(3 * 15**2, 0.10 * strong):
            return None  # A single edge cannot constrain motion along it.
        previous, centre = centre, np.linalg.solve(gram, a.T @ b)
        if i and np.linalg.norm(centre - previous) < 0.01:
            break
    else:
        return None

    residual = a @ centre - b
    width = np.linalg.norm(residual) / np.sqrt(weak + strong)
    # Each pixel contributes one score, keeping its RGB channels together.
    scores = (a * residual[:, None]).reshape(-1, 3, 2).sum(axis=1)
    sensitivity = np.linalg.norm(np.linalg.solve(gram, scores.T))
    return centre, width, sensitivity


def _corner(image, mark, limit):
    if (mark < _RADIUS).any() or (mark > np.array(image.shape[:2]) - 1 - _RADIUS).any():
        return "too close to the image border"
    anchor = np.rint(mark).astype(int)
    r, c = anchor
    patch = image[r - _RADIUS : r + _RADIUS + 1, c - _RADIUS : c + _RADIUS + 1].astype(float)
    if not np.isfinite(patch).all() or patch.min() < 0 or patch.max() > 255:
        return "invalid RGB samples"
    if image.dtype.kind == "f" and patch.max() <= 1:
        patch *= 255

    # Sobel derivatives per channel preserve chromatic edges. The mixed difference
    # of a 2x2 block has twice the standard deviation of independent pixel noise.
    noise = np.median(np.abs(np.diff(np.diff(patch, axis=0), axis=1))) / (2 * 0.6745)
    dr = patch[2:] - patch[:-2]
    dc = patch[:, 2:] - patch[:, :-2]
    gradients = np.stack((dr[:, :-2] + 2 * dr[:, 1:-1] + dr[:, 2:],
                          dc[:-2] + 2 * dc[1:-1] + dc[2:]), axis=-1).reshape(-1, 3, 2) / 8
    strength = np.linalg.norm(gradients, axis=(1, 2)) / np.sqrt(3)
    peak = strength.max()
    if peak < max(12, 4 * noise):
        return "weak or noisy contrast"
    keep = strength >= max(3, 0.09 * peak, 2.5 * noise)
    points, gradients = _GRID[keep], gradients[keep]
    seed = mark - anchor
    inner = _fit(points, gradients, seed, 5.0)
    outer = _fit(points, gradients, seed, 7.5)
    if inner is None or outer is None:
        return "two stable edge directions required"
    centre, width, sensitivity = outer
    # Use the same per-coordinate pixel bounds as the triangulation Jacobian.
    shift = np.max(np.abs(centre - seed))
    if shift > min(limit, 2.5):
        return "corner too far from mark"
    spread = np.linalg.norm(centre - inner[0])
    if max(width, inner[1]) > 1 or spread > 0.35:
        return "inconsistent corner across windows"

    # Checkerboard crossings also yield precise intersections, but the two
    # sides of each edge reverse polarity. Require a distinct corner.
    near = gradients[np.linalg.norm(points - centre, axis=1) <= 5]
    total = np.linalg.norm(near, axis=(1, 2)).sum()
    if np.linalg.norm(near.sum(axis=0)) < 0.25 * total:
        return "ambiguous crossing"

    # Include the outer rim to detect neighbouring edges in repeated patterns.
    offsets = np.einsum("ikj,ij->ik", gradients, points - centre)
    off_axis = np.linalg.norm(offsets, axis=1) > 2 * np.sqrt(3) * strength[keep]
    if np.count_nonzero(off_axis & (strength[keep] > 0.4 * peak)) >= 3:
        return "competing edges near mark"

    # Heuristic pixel uncertainty. Keep a half-pixel sampling allowance even
    # on clean edges, then account for scale disagreement and local image noise.
    error = max(0.5, 2 * sensitivity) + spread + noise / peak
    if error >= limit:
        return "no tighter pixel estimate"
    return anchor + centre, float(error)


def refine_marks(image, rc, pixel_error_px=2.0):
    """Refine [tip_rc, surface_rc] together or preserve both original annotations.

    The estimate covers local image evidence only. The caller must independently
    check correspondence across views and camera geometry before using it.
    """
    image = np.asarray(image)
    points = np.asarray(rc, dtype=float)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype.kind not in "uif":
        raise ValueError("Expected an original RGB image")
    if points.shape != (2, 2) or not np.isfinite(points).all():
        raise ValueError("Expected two finite (row, col) marks")
    uncertainty = np.asarray(pixel_error_px)
    if uncertainty.ndim or uncertainty.dtype.kind not in "uif":
        raise ValueError("pixel_error_px must be a number")
    limit = float(uncertainty)
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("pixel_error_px must be positive and finite")

    def unchanged(reason):
        return dict(rc=points.tolist(), pixel_error_px=limit, refined=False, reason=reason)

    corners = []
    error = 0.0
    for label, mark in zip(("tip", "surface"), points, strict=True):
        result = _corner(image, mark, limit)
        if isinstance(result, str):
            return unchanged(f"{label} - {result}")
        corner, bound = result
        corners.append(corner)
        error = max(error, bound)
    if np.linalg.norm(corners[1] - corners[0]) <= 2 * error:
        return unchanged("indistinguishable corners")
    return dict(rc=np.asarray(corners).tolist(), pixel_error_px=error, refined=True,
                reason="two isolated corners stable across windows")
