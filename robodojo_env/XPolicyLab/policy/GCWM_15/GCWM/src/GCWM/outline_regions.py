"""Conditional XY fit for one placement goal. Never changes motion or acceptance."""

import re
from copy import deepcopy

import numpy as np

from . import geometry
from .outline_vision import measure_outlines

# Only an explicitly named usable area is a region. In particular, do not
# treat a container, a wall, a support surface or its padded box as its interior.
_INNER = re.compile(
    r"\b(?:inner|interior|usable|allowed|target|placement|drop|destination|goal)"
    r"[\s_-]+(?:area|boundary|limits?|polygon|region|zone|footprint)\b"
    r"|(?:目标|放置|可用|允许|内部)区域|内边界",
    re.I,
)
_INSIDE = re.compile(
    r"\b(?:inside|contained|within|into|in) (?:[\w-]+ ){0,3}"
    r"(?:region|zone|compartment|bin|tray|box|boundary|container|area|outline|footprint)\b"
    r"|区域内|格内|框内|盒内|箱内",
    re.I,
)
_RELATION = re.compile(r"^(?:in|inside|within|contained in|fits? in|包含于|位于内部)$", re.I)


def containment_goal(item):
    """Accept either the regular placement text or an explicit graph relation."""
    refs = item.get("refs") or ()
    return bool(
        _INSIDE.search(item.get("target") or item.get("name") or "")
        or (
            len(refs) == 1
            and isinstance(refs[0], tuple | list)
            and len(refs[0]) == 3
            and _RELATION.fullmatch(str(refs[0][1]).strip())
        )
    )


def _context(robot, step, item=None):
    memory = robot._ledger.memory
    if memory.step != step:
        return
    if item is None:
        item = memory._goals.get(memory.active_goal)
    if not item or not containment_goal(item):
        return
    refs = item.get("refs") or ()
    if len(refs) == 1 and isinstance(refs[0], list | tuple) and len(refs[0]) == 3:
        if not _RELATION.fullmatch(str(refs[0][1]).strip()):
            return
        refs = refs[0][::2]
    if len(refs) != 2 or not all(isinstance(r, str) for r in refs):
        return
    pair = tuple(memory.lookup(r) for r in refs)
    if not all(pair) or pair[0] == pair[1]:
        return
    mid = item.get("id", item.get("milestone_id"))
    return (step, memory.physical_epoch, memory.geometry, mid, item.get("target"), pair)


def _proxies(memory, oid):
    return [
        (name, memory.boxes[name])
        for name, owner in memory.owners.items()
        if owner == oid and name in memory.boxes
    ]


def _declared_area(memory, oid):
    proxies = _proxies(memory, oid)
    if len(proxies) != 1:
        return
    name, box = proxies[0]
    labels = [name] + [key for key, value in memory.entities.items() if value == oid]
    if not any(_INNER.search(label.replace("_", " ")) for label in labels):
        return
    if name in memory.guards or "recheck_offset" in box:
        return
    center = np.asarray(box["center"][:2])
    half = np.asarray(box["size"][:2]) / 2
    xy = center + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    # Never enlarge the destination by collision padding.
    return dict(xy=xy.tolist(), error_mm=box.get("margin", 0) * 1000)


def _summary(row):
    return {
        key: deepcopy(row[key])
        for key in (
            "step",
            "containment",
            "containment_margin_mm",
            "center_margin_mm",
            "error_mm",
            "containment_note",
            "second_view",
            "graph_check",
            "observer_option",
            "advisory",
        )
        if key in row
    }


def remember_regions(robot, step, candidates, rows):
    """Retain an unambiguous explicit inner polygon only for this goal/endpoint.

    A comparison batch is not a selection. Multiple object candidates can
    share a polygon, but their fits cannot stand in for the actor's choice.
    """
    key = _context(robot, step)
    if key is None:
        return
    # A new explicit observation supersedes an earlier failed attempt. Within
    # a batch all rows are alternatives, regardless of ordering.
    region = None
    choices = []
    for spec, row in zip(candidates, rows, strict=True):
        if (
            not isinstance(spec, dict)
            or spec.get("axis") is not None
            or spec.get("limits_mm") is not None
        ):
            continue
        pair = spec.get("outlines")
        if not isinstance(pair, tuple | list) or len(pair) not in (1, 2):
            continue
        if len(pair) == 1:
            a = pair[0]
            b, _, _ = _known(robot, key)
        else:
            a, b = pair
        if not isinstance(a, dict) or not isinstance(b, dict) or "xy" not in b or "xy" in a:
            continue
        if row.get("status") != "conditional":
            # A failed retry cannot leave an older valid fit in force.
            robot._outline_region = key, False, None
            return
        area = dict(xy=np.asarray(b["xy"], float).tolist(), error_mm=float(b.get("error_mm", 0)))
        if region is not None and region != area:
            robot._outline_region = key, False, None
            return
        region = area
        choices.append(_summary(row))
    if choices:
        detail = choices[0] if len(choices) == 1 else None
        robot._outline_region = key, region, detail


def _known(robot, key):
    previous, region, detail = getattr(robot, "_outline_region", (None, None, None))
    if previous == key:
        return region, detail, "submitted_xy"
    return _declared_area(robot._ledger.memory, key[-1][1]), None, "declared_area"


def current_area(robot, step):
    key = _context(robot, step)
    if key:
        region, _, _ = _known(robot, key)
        if region:
            return region
    raise ValueError("No unambiguous inner XY boundary for this goal. Supply both outlines.")


def _visible_faces(robot, step, box, region):
    """Use a registered box only to find a complete RGB contour of matching extent."""
    center, size = np.asarray(box["center"]), np.asarray(box["size"])
    z = center[2] + size[2] / 2
    corners = center[:2] + size[:2] * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.8
    images = {}
    for camera in robot.CAMERAS:
        try:
            view = robot._view(camera, step)
            rc = geometry.project(view, np.column_stack((corners, np.full(4, z))))
            lo = np.maximum(0, np.floor(rc.min(0))).astype(int)
            hi = np.minimum(view.shape, np.ceil(rc.max(0)) + 1).astype(int)
            if min(hi - lo) < 10:
                continue
            roi = [*lo[::-1], *hi[::-1]]
            spec = dict(roi=roi, z=z, z_error_mm=box.get("margin", 0) * 1000)
            row = measure_outlines(
                robot, step, [spec, region], camera=camera, images=images, expected_box=box
            )
            yield dict(_summary(row), camera=camera, top_z_m=round(float(z), 6))
        except Exception:
            # Missing image, clipped contour or non-unique foreground.
            continue


def containment_advice(robot, item, step):
    key = _context(robot, step, item)
    if not key:
        return
    subject, target = key[-1]
    memory = robot._ledger.memory
    if any(h.get("entity") in (subject, target) for h in memory._holds.values()):
        return
    area, previous, source = _known(robot, key)
    if area is False:
        return (
            "Inner boundary ambiguous or latest outline unavailable. Check the intended XY region."
        )
    if area is None:
        return
    base = dict(refs=[subject, target], step=step, boundary=source, advisory=True)
    if previous:
        return {**base, **previous, "basis": "current outline hypothesis"}
    proxies = _proxies(memory, subject)
    if len(proxies) == 1:
        name, box = proxies[0]
        if name not in memory.guards and "recheck_offset" not in box:
            results = list(_visible_faces(robot, step, box, area))
            if results:
                lo = max(r["containment_margin_mm"] - r["error_mm"] for r in results)
                hi = min(r["containment_margin_mm"] + r["error_mm"] for r in results)
                if lo > hi:
                    return dict(base, containment="unknown", reason="Conflicting visible outlines.")
                # Select by precision only. Never pick the most favorable margin.
                fit = min(results, key=lambda r: r["error_mm"])
                return {**base, **fit, "basis": "visible face at estimated height"}
    return dict(
        base,
        containment="unknown",
        reason="No unique current outline. Compare a complete contour with the inner region.",
    )
