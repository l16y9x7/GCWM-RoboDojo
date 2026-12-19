"""Episode-local selections on original RGB frames. No motion or contact grants."""

from collections import deque
from copy import deepcopy
from numbers import Integral

import numpy as np


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _roi(box, image):
    h, w = image.shape[:2]
    if box is None:
        return 0, 0, w, h
    if (
        isinstance(box, tuple | list | np.ndarray)
        and np.shape(box) == (4,)
        and all(map(_integer, box))
    ):
        x, y, right, bottom = map(int, box)
        if 0 <= x < right <= w and 0 <= y < bottom <= h and min(right - x, bottom - y) >= 8:
            return x, y, right, bottom
    raise ValueError(f"Use integer roi=(x0,y0,x1,y1) inside {w}x{h}, at least 8x8, end exclusive.")


def _pairs(value):
    if isinstance(value, list | tuple) and value and isinstance(value[0], str):
        value = [value]
    if not (
        isinstance(value, list | tuple)
        and 1 <= len(value) <= 3
        and all(
            isinstance(pair, list | tuple)
            and len(pair) == 2
            and all(isinstance(k, str) for k in pair)
            for pair in value
        )
    ):
        raise ValueError("Supply one pair of IDs per view, e.g. [('E1','E2'),('E5','E6')].")
    return [list(pair) for pair in value]


class VisionCandidates:
    """Retain coordinates, never images. A retired ID never refers to a newer detection."""

    def __init__(self):
        self._batches = deque(maxlen=16)
        self._serial = 0
        self._drawing = 0

    def _draw(self, robot, batch, image, selected=()):
        from .vision_overlay import draw_candidates

        png, _ = draw_candidates(image, batch["roi"], batch["candidates"],
                                 selected=selected, guide_rc=batch.get("guide_rc"))
        self._drawing += 1
        label = f"features_{batch['step']}_{batch['camera']}_{self._drawing}.png"
        robot._show_requests.append((label, None, png))
        return label

    def detect(self, robot, kind, roi, camera, step, limit, overlay, **opts):
        from .vision_features import detect_contours, detect_edges

        if _integer(limit) and getattr(robot, "_lite_mode", False):
            limit = min(limit, 12)
        if not _integer(limit) or not 1 <= limit <= 12:
            raise ValueError("limit must be an integer from 1 to 12.")
        if not _integer(step) or step < -1:
            raise ValueError("Use step=-1 or a recorded endpoint number.")
        if kind == "edge" and opts["direction"] not in ("any", "vertical", "horizontal"):
            raise ValueError("direction must be any, vertical or horizontal.")
        if kind == "contour" and opts["shape"] not in ("auto", "contour", "ellipse", "rectangle"):
            raise ValueError("shape must be auto, contour, ellipse or rectangle.")
        if camera not in robot.CAMERAS:
            raise ValueError(f"camera must be one of {robot.CAMERAS}")
        index = robot._latest_state().step if step == -1 else int(step)
        image = robot.image(camera, step=index)
        box = _roi(roi, image)
        detect = detect_edges if kind == "edge" else detect_contours
        boundaries = []
        if kind == "contour":
            opts["boundaries"] = boundaries
        items = detect(image, box, limit=int(limit), **opts)
        for item in items:
            self._serial += 1
            item.update(id=kind[0].upper() + str(self._serial), kind=kind)
        batch = dict(camera=camera, step=index, roi=list(box), candidates=items)
        if items:
            if overlay:
                batch["overlay"] = self._draw(robot, batch, image)
            paths = {}
            if boundaries:
                paths = {c["id"]: rc for c, rc in zip(items, boundaries, strict=True)}
            self._batches.append(dict(batch, boundaries=paths))
        else:
            batch["reason"] = "No matching features. Check the crop, filter or view."
        return deepcopy(batch)

    def boundary(self, name, step):
        for batch in reversed(self._batches):
            if batch["step"] == step and name in batch.get("boundaries", {}):
                return batch["camera"], batch["boundaries"][name]
        raise ValueError("Select a current retained contour ID, not an edge or stale detection.")

    def measure(self, robot, pairs, plane, pixel_error_px, overlay, record):
        from .vision_geometry import measure_features

        compare = isinstance(pairs, dict)
        if compare and (
            not 1 <= len(pairs) <= 12
            or not all(isinstance(k, str) and k.strip() and len(k) <= 64 for k in pairs)
        ):
            raise ValueError("Use 1–12 short, named alternatives.")
        if record is not None and (
            compare or not isinstance(record, list | tuple) or len(record) != 2
        ):
            raise ValueError("Record just one chosen proposal with record=(object_id, label).")
        step = robot._latest_state().step
        by_id = {c["id"]: (b, c) for b in self._batches for c in b["candidates"]}
        selected = set()
        views = {}

        def evaluate(value):
            try:
                group = _pairs(value)
            except ValueError as exc:
                return dict(step=step, status="unknown", advisory=True, reason=str(exc))
            result = dict(step=step, pairs=group, cameras=[], status="unknown", advisory=True)
            selections = []
            for first, second in group:
                if first == second or first not in by_id or second not in by_id:
                    return dict(result, reason="Choose two distinct, retained IDs per view.")
                (a, left), (b, right) = by_id[first], by_id[second]
                camera = a["camera"]
                if a["step"] != step or b["step"] != step:
                    return dict(result, reason="Stale frame. Detect again at the current step.")
                if b["camera"] != camera or camera in result["cameras"]:
                    return dict(result, reason="Pair within a camera. Use a dict for alternatives.")
                if camera not in views:
                    views[camera] = robot._view(camera, step)
                result["cameras"].append(camera)
                selections.append((views[camera], left, right))
            selected.update(k for pair in group for k in pair)
            result.update(measure_features(selections, plane=plane, pixel_error_px=pixel_error_px))
            if (len(group) == 1 and plane is not None and getattr(robot, "_lite_mode", False)
                    and all(item["kind"] == "contour" for item in selections[0][1:])):
                from .outline_vision import on_common_plane

                result["outline"] = on_common_plane(
                    self, group[0], step, selections[0][0], plane, pixel_error_px)
            return result

        if compare:
            out = dict(
                step=step, alternatives={k: evaluate(v) for k, v in pairs.items()}, advisory=True
            )
        else:
            out = evaluate(pairs)
        if overlay:
            out["overlays"] = [
                self._draw(robot, batch, robot.image(batch["camera"], step=step), selected)
                for batch in self._batches
                if any(c["id"] in selected for c in batch["candidates"])
            ]
        if record is not None and out["status"] in {"measured", "conditional"}:
            source = {k: by_id[k][1] for k in sorted(selected)}
            evidence = dict(out, features=source, pixel_error_px=float(pixel_error_px))
            if plane is not None:
                evidence["plane"] = {
                    k: np.asarray(plane[k], float).tolist() for k in ("point", "normal")
                }
            out["record"] = robot._ledger.memory.record_feature(*record, evidence)
        return out
