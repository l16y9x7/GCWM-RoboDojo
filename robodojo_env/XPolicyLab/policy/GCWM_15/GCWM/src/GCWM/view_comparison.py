"""Stationary correspondences across recorded camera poses, for planning only."""

from itertools import combinations

import numpy as np

from . import geometry


def _fit(marks):
    fit = geometry.triangulate(marks, precision=True)
    return {k: v.tolist() for k, v in fit.items() if k != "sensitivity_mm_per_px"}


def _pairs(marks):
    """Check each two-view estimate against *all* other marks, keeping input indices."""
    for i, j in combinations(range(len(marks)), 2):
        try:
            fit = _fit([marks[i], marks[j]])
        except (ValueError, np.linalg.LinAlgError) as exc:
            yield dict(using=[i, j], reason=str(exc))
            continue
        errors = []
        for view, rc in marks:
            try:
                errors.append(float(np.linalg.norm(geometry.project(view, fit["xyz"]) - rc)))
            except ValueError:  # Behind a camera other than the two used to fit it.
                errors.append(None)
        # A pair can be internally consistent even when another view disagrees.
        del fit["error_px"]
        fit["pair_consistent"] = fit.pop("consistent")
        yield dict(using=[i, j], **fit, all_errors_px=errors)


def _point(marks, plane):
    if not all(np.isfinite(rc).all() for _, rc in marks):
        return dict(status="unknown", reason="Use finite (row,col) pixels for each view.")
    result = dict(status="conditional")
    if len(marks) > 1:
        try:
            result.update(_fit(marks))
            if not result["consistent"]:
                result.update(status="unknown", reason="Weak parallax or conflicting marks.")
        except (ValueError, np.linalg.LinAlgError) as exc:
            result.update(status="unknown", reason=str(exc))
        if len(marks) > 2:
            result["pairs"] = list(_pairs(marks))
    if plane is not None:
        hits = []
        for i, (view, rc) in enumerate(marks):
            try:
                hits.append(geometry.intersect_plane(view, rc, *plane).tolist())
            except ValueError as exc:
                hits.append(None)
                result.setdefault("plane_errors", {})[i] = str(exc)
        result["plane_xyz"] = hits
        valid = np.array([p for p in hits if p is not None])
        if len(valid) > 1:
            result["plane_spread_mm"] = float(np.linalg.norm(
                valid[:, None] - valid[None, :], axis=-1).max() * 1000)
        if not len(valid) and "xyz" not in result:
            result["status"] = "unknown"
    return result


def read_views(robot, step, observations):
    """Validate matching rows and resolve camera poses at their original endpoints."""
    cameras, coords = {}, []
    for item in observations:
        if len(item) not in (2, 3):
            raise ValueError("Use (camera, rc[, step]) per view.")
        name, rc = item[:2]
        at = item[2] if len(item) == 3 else step
        if isinstance(at, bool) or not isinstance(at, int | np.integer) or not -1 <= at <= step:
            raise ValueError(f"Use a recorded step from 0 to {step}, or -1 for latest.")
        key = name, step if at == -1 else int(at)
        if key in cameras:
            raise ValueError("Each (camera, step) needs one set of matching rows.")
        cameras[key] = robot._view(*key)
        if isinstance(rc, tuple | list) and any(p is None for p in rc):
            # Missing marks must not shift the rows after them in just one view.
            rc = [(np.nan, np.nan) if p is None else p for p in rc]
        pixels = np.asarray(rc, dtype=float)
        if pixels.ndim not in (1, 2) or pixels.shape[-1] != 2 or not pixels.size:
            raise ValueError("Use one (row,col) point or matching N×2 rows per view.")
        coords.append(pixels.reshape(-1, 2))
    if not cameras:
        raise ValueError("Supply at least one observation.")
    if len({len(rc) for rc in coords}) != 1:
        raise ValueError("Match the number and order of points in all views.")
    return cameras, coords


def compare(robot, step, *, observations, plane=None):
    """Same point order across cameras. Historical estimates are never current evidence."""
    if plane is not None:
        if isinstance(plane, dict):
            if set(plane) != {"point", "normal"}:
                raise ValueError("Use plane=z in metres or plane=dict(point=xyz, normal=xyz).")
            plane = None, plane["point"], plane["normal"]
        else:
            plane = float(plane), None, None
    cameras, coords = read_views(robot, step, observations)
    if len(cameras) == 1 and plane is None:
        raise ValueError("Use at least two views or supply a plane.")
    points = []
    for pixels in zip(*coords, strict=True):
        point = _point(list(zip(cameras.values(), pixels, strict=True)), plane)
        copied = [i for i, ((cam, _), rc) in enumerate(zip(cameras, pixels, strict=True))
                  if robot._projections.copied(cam, rc)]
        if copied:
            point.update(status="predicted", projected_views=copied)
        points.append(point)
    sources = [f"{cam}@{at}" for cam, at in cameras]
    states = {p["status"] for p in points}
    result = dict(sources=sources, points=points,
                  status=states.pop() if len(states) == 1 else "mixed")
    return result, {key: (None, rc) for key, rc in zip(cameras, coords, strict=True)}


def compact(row):
    """Show joint and plane results. Pairwise diagnostics remain available in Python."""
    shown = dict(row, points=[])
    shown.pop("evidence_id", None)
    for point in row["points"]:
        item = {k: v for k, v in point.items() if k != "pairs"}
        if "pairs" in point and point.get("consistent") is not True:
            item["pairs"] = [
                dict(using=p["using"], all_errors_px=[
                    None if e is None else round(e, 2) for e in p["all_errors_px"]
                ]) if "all_errors_px" in p else p for p in point["pairs"]
            ]
        for key in ("xyz", "plane_xyz", "error_px", "angle_deg",
                    "plane_spread_mm", "position_error_mm"):
            if key in item and (key != "plane_xyz" or "plane_errors" not in item):
                item[key] = np.round(item[key], 6 if key.endswith("xyz") else 3).tolist()
        shown["points"].append(item)
    return shown
