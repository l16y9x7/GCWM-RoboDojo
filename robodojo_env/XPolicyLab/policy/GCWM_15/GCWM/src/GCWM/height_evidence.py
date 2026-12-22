"""Alternate preflight geometry from public multi-view observations, never execution state."""

from collections import Counter, defaultdict
from copy import deepcopy
from math import cos, dist, isfinite, radians, sin

import numpy as np

from .geometry import position_uncertainty


def _footprint(box):
    """Match the local (not the axis-aligned enclosing) dimensions."""
    shape = box.get("shape", box)
    return (*box["center"], *shape["size"], shape.get("yaw_deg", 0.0))


def _rim(points, width, depth):
    """Reject duplicate points, a lone edge and conflicting height intervals."""
    if len(points) < 3:
        return
    xy = np.asarray([p[:2] for p in points]) / (width, depth)
    if any(xy.max(axis=0) < 0.25) or any(xy.min(axis=0) > -0.25):
        return
    if np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)[1] < 0.25:
        return
    low = max(z - error for _, _, z, error in points)
    high = min(z + error for _, _, z, error in points)
    if low <= high:
        return float(np.median([p[2] for p in points])), low, high


class HeightEvidence:
    """Small per-episode evidence cache. Points alone do not establish object identity."""

    def __init__(self):
        self._marks = {}
        self._locations = {}
        self._since = {}
        self._serial = 0
        self._announced = {}
        self._cached = None

    def forget(self, oid, step):
        self._since[oid] = step, self._serial
        self._locations.pop(oid, None)
        self._announced.pop(oid, None)
        self._cached = None

    def located(self, oid, step, fact, top):
        self._cached = None
        self._locations.pop(oid, None)
        if (
            fact["status"] == "measured"
            and fact["extent"]
            and min(fact["extent"]) > 0
            and isinstance(top, int | float)
            and isfinite(top)
        ):
            self._locations[oid] = step, fact["center"], fact["extent"], top, fact["views"]

    def triangulated(self, fit, cameras, current):
        if fit.get("provenance") == "projection" or fit.get("projected_views"):
            return
        steps = {current if n == -1 else n for _, n, _ in cameras}
        if len(steps) != 1 or len({name for name, _, _ in cameras}) < 2:
            return
        step = int(steps.pop())
        if not 0 <= step <= current:
            return
        views = [view for _, _, view in cameras]
        xyz = np.asarray(fit["xyz"]).reshape(-1, 3)
        residuals = np.asarray(fit["error_px"]).reshape(-1, len(views))
        for i in np.flatnonzero(fit["consistent"])[:64]:
            point = xyz[i]
            try:
                _, error, _ = position_uncertainty(
                    views, point, residuals[i], axis=np.array([0.0, 0.0, 1.0])
                )
            except (ValueError, np.linalg.LinAlgError):
                continue
            if not isfinite(error):
                continue
            self._serial += 1
            key = (step, *np.round(point, 4))
            self._marks[key] = self._serial, tuple(point), error
            if len(self._marks) > 128:
                self._marks.pop(next(iter(self._marks)))
            self._cached = None

    def _corners(self, boxes):
        # A point near multiple projected footprints has no unambiguous owner.
        groups = defaultdict(lambda: defaultdict(list))
        for (step, *_), (serial, (px, py, z), error) in self._marks.items():
            hits = []
            for name, (x, y, _, w, d, _, yaw) in boxes.items():
                c, s = cos(radians(yaw)), sin(radians(yaw))
                u, v = c * (px - x) + s * (py - y), c * (py - y) - s * (px - x)
                pad = min(0.010, min(w, d) * 0.15)
                if abs(u) <= w / 2 + pad and abs(v) <= d / 2 + pad:
                    hits.append((name, u, v, max(abs(u) / w, abs(v) / d)))
            if len(hits) == 1 and hits[0][3] >= 0.35:
                name, u, v, _ = hits[0]
                groups[name][step].append((u, v, z, error, serial))
        return groups

    def comparisons(self, memory):
        if not self._locations and not self._marks:
            return {}
        if self._cached is not None and self._cached[0] == memory.version:
            return self._cached[1]
        heights = {}
        owners = Counter(memory.owners.values())
        boxes = {name: _footprint(box) for name, box in memory.boxes.items()}
        groups = self._corners(boxes)
        for name, (x, y, z, w, d, h, _) in boxes.items():
            oid = memory.owners.get(name)
            box = memory.boxes[name]
            if (
                not oid
                or owners[oid] != 1
                or name in memory._inferred
                or box.get("shape", box).get("parts")
                or any(hold.get("entity") == oid for hold in memory._holds.values())
            ):
                continue
            top = z + h / 2
            # Compare only an underestimated solid. Never shrink a box or fill a cavity.
            required = top + max(0.005, box["margin"])
            candidate = None
            if oid in self._locations:
                step, center, extent, observed, views = self._locations[oid]
                if (
                    dist(center[:2], (x, y)) <= min(w, d) * 0.20
                    and abs((observed - extent[2]) - (z - h / 2)) <= 0.010
                    and all(
                        0.75 <= a / b <= 1.25
                        for a, b in zip(sorted(extent[:2]), sorted((w, d)), strict=True)
                    )
                ):
                    candidate = dict(step=step, observed_top_m=observed, views=views)
            first, after = self._since.get(oid, (0, 0))
            for step, points in sorted(groups[name].items(), reverse=True):
                if step < first or (candidate and step < candidate["step"]):
                    break
                fresh = [p[:4] for p in points if p[4] > after]
                estimate = _rim(fresh, w, d)
                if not estimate:
                    continue
                observed, low, high = estimate
                if candidate and candidate["step"] == step:
                    # Do not resolve contradictory same-frame sources by picking the taller one.
                    if not low <= candidate["observed_top_m"] <= high:
                        candidate = None
                elif low > required:
                    candidate = dict(
                        step=step, observed_top_m=round(observed, 5), points=len(fresh)
                    )
                else:
                    candidate = None
                break
            if candidate and candidate["observed_top_m"] > required:
                heights[name] = dict(obstacle=name, registered_top_m=round(top, 5), **candidate)
        self._cached = memory.version, heights
        return heights

    def publish(self, memory):
        """Merge with an XY warning and queue only distinct discrepancies."""
        for name, note in self.comparisons(memory).items():
            oid = memory.owners[name]
            xy = memory.boxes[name]["center"][:2]
            key = (*xy, note["registered_top_m"], note["observed_top_m"])
            old = self._announced.get(oid)
            if old and dist(old, key) < 0.005:
                continue
            existing = memory._notices.get(oid)
            if (
                isinstance(existing, dict)
                and existing.get("entity") == name
                and "proxy_center" in existing
            ):
                existing.update({k: v for k, v in note.items() if k != "obstacle"})
            else:
                memory._notices[("top", name)] = dict(
                    **note,
                    proxy_xy=[round(v, 4) for v in xy],
                    next="Box unchanged. Check the measured top before carrying across it.",
                )

    def delivered(self, memory, updates):
        """Three updates fit in one reply. A hidden notice may still be useful later."""
        for note in updates:
            if isinstance(note, dict) and "registered_top_m" in note:
                name = note.get("obstacle", note.get("entity"))
                if name in memory.boxes:
                    xy = memory.boxes[name]["center"][:2]
                    self._announced[memory.owners[name]] = (
                        *xy,
                        note["registered_top_m"],
                        note["observed_top_m"],
                    )


def compare_height_scene(memory, scene):
    """Return an independent taller-box scene for a diagnostic preview only."""
    if (
        not getattr(memory, "lite_mode", False)
        or not scene
        or not hasattr(memory, "height_evidence")
    ):
        return None, []
    alternate, notes = None, []
    for name, note in memory.height_evidence.comparisons(memory).items():
        box = scene.get("obstacles", {}).get(name)
        if (
            not box
            or box.get("parts")
            or box.get("memory_guard")
            or _footprint(box) != _footprint(memory.boxes[name])
        ):
            continue
        if alternate is None:
            alternate = deepcopy(scene)
        target = alternate["obstacles"][name]
        bottom = box["center"][2] - box["size"][2] / 2
        top = note["observed_top_m"]
        target["center"] = [*box["center"][:2], (bottom + top) / 2]
        target["size"] = [*box["size"][:2], top - bottom]
        notes.append(note.copy())
    return alternate, notes
