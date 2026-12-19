"""Planar clearance between two observed simple outlines. No scene mutations."""

from __future__ import annotations

import numpy as np

_EPS = 1e-9  # millimetres, only for numerical contact
_BLOCK = 256  # maximum number of split intervals per point-to-edge matrix


def _numeric(value):
    arr = np.asarray(value)
    if arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
        raise ValueError("Expected finite numbers")
    return arr.astype(float, copy=False)


def _edges(p):
    return np.roll(p, -1, axis=0) - p


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _project(points, polygon):
    """Distance, segment coordinate and signed line distance for each vertex/edge."""
    e = _edges(polygon)
    v = points[:, None] - polygon
    length2 = np.einsum("ij,ij->i", e, e)
    t = np.clip(np.einsum("ijk,jk->ij", v, e) / length2, 0.0, 1.0)
    return np.linalg.norm(v - t[..., None] * e, axis=2), t, _cross(e, v) / np.sqrt(length2)


def _straddles(side):
    sign = np.where(abs(side) <= _EPS, 0.0, np.sign(side))
    return sign * np.roll(sign, -1, axis=0) < 0


def _polygon(value):
    p = _numeric(value) * 1000.0
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("Use N x 2 world XY vertices in metres")
    if np.linalg.norm(p[0] - p[-1]) <= _EPS:
        p = p[:-1]
    if len(p) < 3 or np.min(np.linalg.norm(_edges(p), axis=1)) <= _EPS:
        raise ValueError("Use three or more distinct vertices")
    # Every vertex belongs to exactly its two adjacent edges. This also detects
    # repeated points, tangencies and collinear backtracking missed by crossing tests.
    dist, _, side = _project(p, p)
    crosses = _straddles(side)
    if np.any((dist <= _EPS).sum(axis=1) != 2) or (crosses & crosses.T).any():
        raise ValueError("Expected a simple, nondegenerate polygon")
    return p


def _inside(points, polygon, side):
    # Half-open horizontal ray test, valid in either winding order.
    y = polygon[:, 1]
    above = y > points[:, 1:2]
    rises = np.roll(y, -1) > y
    hits = (above != np.roll(above, -1, axis=1)) & ((side > 0) == rises)
    return hits.sum(axis=1) % 2 == 1


def _center_margin(a, b):
    """Nominal area centroid of A versus B, independent of edge sampling density."""
    # Work relative to a local origin for small objects far from the world origin.
    p = a - a[0]
    q = np.roll(p, -1, axis=0)
    weights = _cross(p, q)
    center = a[0] + ((p + q) * weights[:, None]).sum(axis=0) / (3 * weights.sum())
    distance, _, side = _project(center[None], b)
    gap = float(distance.min())
    if gap <= _EPS:
        return 0.0
    return gap if _inside(center[None], b, side)[0] else -gap


def _refine_outside(left, right, b, best):
    """Refine only outside intervals. Keep coordinates, never distance matrices, on the stack."""
    pending = [(left, right, 0)]
    while pending:
        lo, hi, depth = pending.pop()
        dl, dr = _project(lo, b)[0], _project(hi, b)[0]
        # Distance to each B segment is convex. Its larger endpoint value
        # bounds the full interval. Take the tightest of all segment bounds.
        best = max(best, dl.min(axis=1).max(), dr.min(axis=1).max())
        split = np.maximum(dl, dr).min(axis=1) > best + 1e-7  # mm
        if not split.any() or depth == 63:
            continue
        lo, hi = lo[split], hi[split]
        mid = (lo + hi) / 2
        lo, hi = np.vstack((lo, mid)), np.vstack((mid, hi))
        for start in range(0, len(lo), _BLOCK):
            section = slice(start, start + _BLOCK)
            pending.append((lo[section], hi[section], depth + 1))
    return best


def _outside_depth(a, b, ab, ba, crossings, contact):
    d, _, side = ab
    outside = ~_inside(a, b, side)
    signed = np.where(outside, 1.0, -1.0) * d.min(axis=1)
    best = signed.max(initial=0.0)
    e = _edges(b)
    turns = _cross(e, np.roll(e, -1, axis=0))
    # Distance to a convex region is convex along each edge of A.
    if (turns >= 0).all() or (turns <= 0).all() or (not contact and not outside.any()):
        return best

    # Split at every crossing and every vertex of B touching an edge of A.
    # This finds narrow excursions through notches even when all A vertices fit.
    k, h = np.nonzero(ba[0] <= _EPS)
    cuts = np.unique(np.r_[np.arange(len(a) + 1), crossings, h + ba[1][k, h]])
    starts = np.minimum(cuts.astype(int), len(a) - 1)
    points = a[starts] + (cuts - starts)[:, None] * _edges(a)[starts]
    # Signed distance changes by at most the distance travelled. At each
    # cut it is known from a vertex or zero at an intersection. This rules
    # out short excursions before building any interval-by-edge matrices.
    endpoint = np.where(cuts == cuts.astype(int), signed[cuts.astype(int) % len(a)], _EPS)
    length = np.linalg.norm(np.diff(points, axis=0), axis=1)
    possible = np.flatnonzero(endpoint[:-1] + endpoint[1:] + length > 2 * best)
    for start in range(0, len(possible), _BLOCK):
        idx = possible[start : start + _BLOCK]
        left, right = points[idx], points[idx + 1]
        mid = (left + right) / 2
        distances, _, signs = _project(mid, b)
        keep = ~_inside(mid, b, signs) & (distances.min(axis=1) > _EPS)
        if keep.any():
            best = _refine_outside(left[keep], right[keep], b, best)
    return best


def compare_outlines(a, b, *, error_mm, axis=None, limits_mm=None, axis_error_mm=None):
    """Compare ordered world XY polygons (m). The first is the object.

    Edge gap is unsigned boundary distance. Margin is the minimum signed
    clearance along A's entire boundary, positive inside B. Center margin is
    a nominal centroid diagnostic only and never determines containment. An optional axis
    measures signed separation from A's furthest to B's nearest support.
    Touching an uncertainty bound is borderline. None omits one interval bound.
    """
    a, b = _polygon(a), _polygon(b)
    error = _numeric(error_mm)
    if error.ndim or error < 0:
        raise ValueError("Use a nonnegative error_mm")
    error = float(error)
    ab, ba = _project(a, b), _project(b, a)
    i, j = np.nonzero(_straddles(ab[2]) & _straddles(ba[2]).T)
    t = ab[2][i, j] / (ab[2][i, j] - ab[2][(i + 1) % len(a), j])
    if len(i):
        gap = 0.0
        p = q = a[i[0]] + t[0] * _edges(a)[i[0]]
    else:
        reverse = ba[0].min() < ab[0].min()
        (dist, u, _), x, y = (ba, b, a) if reverse else (ab, a, b)
        v, w = np.unravel_index(dist.argmin(), dist.shape)
        gap = float(dist[v, w])
        p, q = x[v], y[w] + u[v, w] * _edges(y)[w]
        if reverse:
            p, q = q, p
        if gap <= _EPS:
            gap = 0.0
    depth = _outside_depth(a, b, ab, ba, i + t, gap == 0.0)
    margin = float(-depth if depth > _EPS else gap)
    result = dict(
        edge_gap_mm=gap,
        containment_margin_mm=margin,
        center_margin_mm=_center_margin(a, b),
        error_mm=error,
        closest_xy_m=(np.array([p, q]) / 1000.0).tolist(),
        containment=(
            "inside"
            if margin > error + _EPS
            else "outside"
            if margin < -error - _EPS
            else "borderline"
        ),
    )
    if result["center_margin_mm"] > 0 and result["containment"] != "inside":
        result["containment_note"] = (
            "Centroid inside. Full outline extends outside."
            if result["containment"] == "outside"
            else "Centroid inside. Full outline clearance is unresolved within error."
        )
    if axis is not None:
        direction = _numeric(axis)
        if direction.shape != (2,) or not (0 < np.linalg.norm(direction) < np.inf):
            raise ValueError("Use a nonzero XY axis")
        direction = direction / np.linalg.norm(direction)
        gap = result["axis_gap_mm"] = float((b @ direction).min() - (a @ direction).max())
        if axis_error_mm is not None:
            axial = _numeric(axis_error_mm)
            if axial.ndim or axial < 0:
                raise ValueError("Use a nonnegative axis_error_mm")
            error = result["axis_error_mm"] = float(axial)
    if limits_mm is not None:
        if not isinstance(limits_mm, tuple | list | np.ndarray) or np.shape(limits_mm) != (2,):
            raise ValueError("Use [lower_mm, upper_mm]")
        lo, hi = limits_mm
        if lo is None and hi is None:
            raise ValueError("Supply at least one bound")
        lo = -np.inf if lo is None else float(_numeric(lo))
        hi = np.inf if hi is None else float(_numeric(hi))
        if hi < lo:
            raise ValueError("Use ordered spacing limits")
        result["spacing"] = (
            "within"
            if lo + _EPS < gap - error and gap + error < hi - _EPS
            else "outside"
            if gap + error < lo - _EPS or gap - error > hi + _EPS
            else "borderline"
        )
    return result
