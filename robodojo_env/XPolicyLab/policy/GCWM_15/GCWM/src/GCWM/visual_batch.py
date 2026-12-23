"""Compare visual hypotheses without recording the alternatives as observations."""

from copy import deepcopy
from secrets import token_hex

import numpy as np

from .measurements import measure_gap


_BATCH_AT = 8
_BATCH_TIPS = {
    "project": "Batch xyz (N×3) in one robo.project call per camera and step.",
    "intersect_plane": "Batch rc (N×2) in one robo.intersect_plane call per camera, step and plane.",
    "triangulate": "Batch matching rc rows (N×2 per view, same order) in one robo.triangulate call.",
}


class VisualMarks:
    """Keep the original pixels behind a selected result, scoped to one robot and endpoint."""

    def __init__(self):
        self.step = None
        self._items = {}
        self._pixels = {}
        self._endpoint = None
        self._solutions = {}
        self._cell = None
        self._sources = set()
        self._point_groups = {}
        self._batch_tips_sent = set()
        self._stereo_at = self._change_cell = None
        self._precision = None
        self._opening_marks = set()
        self._plane_marks = {}
        self._plane_cell = None
        self._compared = set()

    def planar_samples(self, ledger, rc, z, camera, step):
        """Small repeated sets of measured pixels can identify a region, never a grasp or a goal."""
        if ledger.current_cell is None or camera != "cam_head" or z is None:
            return
        points = np.asarray(rc, float).reshape(-1, 2)
        if len(points) > 128:
            return
        when = ledger.memory.step if step == -1 else step
        if when == 0:
            if len(self._opening_marks) < 256:
                self._opening_marks.update(map(tuple, points))
            return
        if when != ledger.memory.step or len(self._opening_marks) < 4:
            return
        if self._plane_cell != ledger.current_cell:
            self._plane_cell = ledger.current_cell
            self._plane_marks.clear()
        key = (when, float(z))
        if len(self._plane_marks) < 8 or key in self._plane_marks:
            marks = self._plane_marks.setdefault(key, set())
            if len(marks) < 128:
                marks.update(map(tuple, points))

    def planar_hint(self, robot):
        if not self._plane_marks or self._plane_cell != robot._ledger.current_cell:
            return
        from .outline_registration import revisit

        for key, points in self._plane_marks.items():
            if len(points) < 4:
                continue
            try:
                note = revisit(robot, *key, list(points), list(self._opening_marks), self._compared)
            except Exception:
                # Extra commentary cannot invalidate the caller's completed geometry or action.
                continue
            if note:
                return note

    def precision(self, cell, cameras, fit, current):
        """Keep one local conditioning diagnostic even if user code only reads xyz."""
        from .hosts.robodojo_kinematics import IK_POS_TOL_M

        scales = np.asarray(fit["sensitivity_mm_per_px"]).ravel()
        if cell is None or not scales.size or not np.isfinite(scales).all():
            return
        if "change" not in self._batch_tips_sent and np.asarray(fit["consistent"]).all():
            times = [current if step == -1 else step for _, step, _ in cameras]
            if self._stereo_at is not None and min(times) > self._stereo_at:
                self._change_cell = cell
            self._stereo_at = max(self._stereo_at or 0, max(times))
        index = int(scales.argmax())
        scale = float(scales[index])
        if scale <= IK_POS_TOL_M * 1000:
            return
        if self._precision and self._precision[0] == cell and self._precision[1] >= scale:
            return
        views = [f"{cam}@{current if step == -1 else step}" for cam, step, _ in cameras]
        error = float(np.asarray(fit["position_error_mm"]).flat[index])
        point = np.asarray(fit["xyz"]).reshape(-1, 3)[index]
        self._precision = (cell, scale, dict(
            views=views, xyz_mm=(point * 1000).round(1).tolist(),
            sensitivity_mm_per_px=round(scale, 2), position_error_mm=round(error, 2),
        ))

    def precision_hint(self, cell, printed):
        if self._precision and self._precision[0] == cell:
            _, _, hint = self._precision
            if "sensitivity_mm_per_px" in printed and "position_error_mm" in printed:
                return
            return dict(**hint, note="Most sensitive point in this call. Local 3D error assumes "
                        "±1 px per axis plus reprojection residuals. For finer corrections "
                        "prefer wider parallax over relabelling the same views.")

    def solve(self, ledger, operation, cameras, inputs, compute):
        """Memoize small pure geometry solves. No image access, evidence IDs or permissions."""
        endpoint = ledger.memory.physical_epoch, ledger.memory.step
        if endpoint != self._endpoint:
            self._endpoint = endpoint
            self._solutions.clear()
            self._point_groups.clear()
        cell = ledger.current_cell
        if self._cell != cell:
            self._cell = cell
            self._sources.clear()
            self._point_groups.clear()
        key = self._solve_key(operation, cameras, inputs, endpoint[1])
        if key is None or any(step not in (-1, endpoint[1]) for _, step, _ in cameras):
            self._sources.add(None)
            result = compute()
        elif key in self._solutions:
            source, result = self._solutions[key]
            self._sources.add(source)
            result = deepcopy(result)
        else:
            self._sources.add(cell)
            result = compute()
            if len(self._solutions) >= 256:
                self._solutions.pop(next(iter(self._solutions)))
            self._solutions[key] = cell, deepcopy(result)
        if cell is not None and key is not None and operation not in self._batch_tips_sent:
            self._track_points(*key)
        return result

    def _track_points(self, operation, calibration, args):
        """Only suggest combining distinct single points that share all other arguments."""
        count = len(calibration) if operation == "triangulate" else 1
        points = args[:count]
        if not points or any(p is None or len(p[0]) != 1 for p in points):
            return
        group = operation, calibration, args[count:]
        if group not in self._point_groups and len(self._point_groups) >= 64:
            return
        seen = self._point_groups.setdefault(group, set())
        if len(seen) < _BATCH_AT:
            seen.add(points)

    def batch_hint(self, cell):
        """One short suggestion per method per episode, including memoized scalar calls."""
        if cell is None or self._cell != cell:
            return
        for (method, _, _), seen in self._point_groups.items():
            if len(seen) >= _BATCH_AT and method not in self._batch_tips_sent:
                self._batch_tips_sent.add(method)
                return _BATCH_TIPS.get(method)
        if self._change_cell == cell and "change" not in self._batch_tips_sent:
            self._batch_tips_sent.add("change")
            return ("Same feature across moves? robo.measure_candidates([dict(before=A,after=B,"
                    "axis=direction,arm=side)],step=s). A,B each [(cam,rc,step),...] "
                    "with 2+ views, or one fixed camera for pixel shift. Axis and arm optional.")

    @staticmethod
    def _solve_key(operation, cameras, inputs, current):
        # Camera order matters: triangulation reports residuals in that order.
        calibration = []
        for name, step, view in cameras:
            if not isinstance(step, (int, np.integer)) or not hasattr(view, "pose"):
                return None
            calibration.append((str(name), current if step == -1 else int(step),
                                view.shape, view.fx, view.fy, view.cx, view.cy,
                                view.pose.tobytes()))
        args = []
        for value in inputs:
            if value is None:
                args.append(None)
                continue
            try:
                a = np.asarray(value)
            except (TypeError, ValueError, OverflowError):
                return None
            if a.dtype.kind not in "iuf" or a.size > 256:
                return None
            args.append((a.shape, a.dtype.str, a.tobytes()))
        return operation, tuple(calibration), tuple(args)

    def reuse_hint(self, cell):
        """Only flag a cell whose geometry inputs all came from earlier cells."""
        if (self._cell != cell or not self._sources
                or None in self._sources or cell in self._sources):
            return None
        origin = f"R{next(iter(self._sources))}" if len(self._sources) == 1 else "earlier cells"
        return f"Same geometry inputs as {origin}. Reused calculations add no new observation."

    def save(self, row, views, *, camera=None, error=None):
        if row.get("projected_views") or row["status"] not in ("marked", "measured"):
            return
        if self.step != row["step"]:
            self.step = row["step"]
            self._items.clear()
            self._pixels.clear()
        key = token_hex(6)
        if camera is None:
            # A new error assumption or axis may change a calculation, but the
            # cameras still supplied exactly the same observations. Keep each
            # calculation's own uncertainty when the caller selects a row.
            signature = tuple(sorted((cam, np.asarray(rc, float).shape,
                                      np.asarray(rc, float).tobytes())
                                     for cam, rc in views.items()))
            first = self._pixels.setdefault(signature, key)
            if first != key:
                row["same_pixels_as"] = first
        self._items[key] = (deepcopy(views), camera, error)
        row["evidence_id"] = key

    @staticmethod
    def is_row(value):
        return isinstance(value, dict) and isinstance(value.get("status"), str) and (
            "evidence_id" in value or "measurement_id" in value)

    def read(self, row, current, step, purpose):
        key = row.get("evidence_id")
        if not isinstance(key, str) or key not in self._items:
            raise ValueError("Select a measured row or supply original current marks.")
        if (self.step != current or type(row.get("step")) is not int or row["step"] != current
                or step is not None and (type(step) is not int or step != current)):
            raise ValueError(f"Marks must match the current step={current}.")
        views, camera, error = self._items[key]
        if purpose == "contact":
            if camera is None:
                raise ValueError("Contact needs named marks, not an inferred contact from a gap.")
            return deepcopy(views), camera
        if camera is not None:
            raise ValueError("Select corresponding points in at least two cameras.")
        if purpose == "tip":
            return {cam: np.atleast_2d(rc)[0].tolist() for cam, rc in views.items()}
        if any(np.shape(rc) != (2, 2) for rc in views.values()):
            raise ValueError("Insert needs [tip_rc, entrance_rc] in each view.")
        return deepcopy(views), error

    def insertion(self, groups, current, step, pixel_error_px):
        """A raw neighbor never borrows the endpoint of a selected pair."""
        if not any(map(self.is_row, groups.values())):
            return groups, step, pixel_error_px
        from .measurements import check_precision

        check_precision(None, None, pixel_error_px)
        resolved = {}
        for label, item in groups.items():
            if self.is_row(item):
                resolved[label], error = self.read(item, current, step, "insert")
                if error is not None:
                    pixel_error_px = max(pixel_error_px, error)
            elif step is None:
                raise ValueError("Supply step for raw views mixed with selected measurements.")
            else:
                resolved[label] = item
        return resolved, current, pixel_error_px


_BAD_INPUT = (ValueError, KeyError, TypeError, IndexError, ArithmeticError, np.linalg.LinAlgError, OSError)


def _triangulate(robot, views, step):
    def fit(points):
        result = robot.triangulate([(cam, rc, step) for cam, rc in points.items()])
        status = "measured" if np.all(result["consistent"]) else "unknown"
        if result.get("projected_views"):
            status = "predicted"
        return dict(status=status, **{k: v.tolist() if hasattr(v, "tolist") else v
                                      for k, v in result.items()})

    try:
        return fit(views)
    except _BAD_INPUT:
        # A single out-of-view point can invalidate a vectorized solve. Keep the
        # original correspondence indices and never shift one camera's rows.
        sizes = {len(rc) for rc in views.values()}
        if len(sizes) != 1 or not any(isinstance(p, (tuple, list, np.ndarray))
                                      for rc in views.values() for p in rc):
            raise
        points = []
        for i in range(sizes.pop()):
            try:
                points.append(fit({cam: rc[i] for cam, rc in views.items()}))
            except _BAD_INPUT as exc:
                points.append(dict(status="unknown", reason=str(exc)))
        return dict(status="unknown", points=points, reason="Check individual correspondences.")


def _axis_fit(robot, views, back_rc, result, step, pixels):
    """Two points on the same part define its axis independently of the wrist."""
    from . import geometry

    if ("tip_xyz" not in result or "lateral_delta_xyz" not in result
            or result.get("projected_views")):
        return dict(reason="Need observed tip and entry in consistent views.")
    if not isinstance(back_rc, dict) or back_rc.keys() != views.keys():
        return dict(reason="Provide a rear point in each view of the same tip.")
    obs = []
    for name, pair in views.items():
        rc = np.asarray(back_rc[name], float)
        if (rc.shape != (2,) or robot._projections.copied(name, rc)
                or np.max(np.abs(np.subtract(rc, pair[0]))) <= 2 * pixels):
            return dict(reason="Rear mark needs visible separation from the tip.")
        obs.append((robot._view(name, step), rc))
    back = geometry.triangulate(obs)
    if not back["consistent"]:
        return dict(reason="Rear marks disagree across views.")
    span = np.subtract(result["tip_xyz"], back["xyz"])
    length = np.linalg.norm(span)
    noise = result["position_errors_m"][0] + geometry.position_uncertainty(
        [v for v, _ in obs], back["xyz"], back["error_px"], pixels)
    if noise >= length:
        return dict(reason="Axis length is within the marking uncertainty.")
    axis = np.asarray(result["direction"])
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(span, axis)), span @ axis))
    return dict(tilt_deg=round(float(angle), 2),
                tilt_error_deg=round(float(np.degrees(np.arcsin(noise / length))), 2))


def _candidate(robot, step, overlay, images, *, views=None, camera=None, marks=None, roi=None,
               boxes=None, direction=None, limit=8, pixel_error_px=2., tolerance=None,
               axial_tolerance=None, refine=False, outlines=None, axis=None, limits_mm=None,
               back_rc=None, register=None, placement=None, _pending=None):
    if register is not None or placement is not None:
        other = (views, marks, roi, boxes, direction, tolerance, axial_tolerance,
                 outlines, axis, limits_mm, back_rc)
        if any(v is not None for v in other) or refine or (register is not None and placement is not None):
            raise ValueError("Use a separate row for each registration or placement estimate.")
        if placement is not None:
            from .placement_geometry import placement_geometry

            if not isinstance(placement, (list, tuple)) or len(placement) != 2 or camera is not None:
                raise ValueError("Use placement=[moving, support] in world coordinates.")
            return placement_geometry(*placement, step=step), {}
        from .outline_registration import register as register_pair

        try:
            return register_pair(robot, step, register, camera, pixel_error_px, images), {}
        except (ImportError, RuntimeError) as exc:
            raise ValueError(f"Outline unavailable: {exc}") from exc
    if back_rc is not None and (views is None or direction is None or outlines is not None):
        raise ValueError("back_rc accompanies views of tip and entry with direction.")
    if outlines is not None:
        from .outline_vision import measure_outlines

        incompatible = (views, marks, roi, boxes, direction, tolerance, axial_tolerance)
        if any(v is not None for v in incompatible) or refine:
            raise ValueError("Use a separate row for outlines, with optional axis and limits_mm.")
        try:
            if isinstance(outlines, (tuple, list)) and len(outlines) == 1 and axis is limits_mm is None:
                from .outline_regions import current_area
                try:
                    region = current_area(robot, step)
                except ValueError as exc:
                    from .outline_memory import single_face

                    return single_face(robot, step, outlines[0], camera, pixel_error_px,
                                       images, _pending, str(exc)), {}
                outlines = [outlines[0], region]
            return measure_outlines(
                robot, step, outlines, camera=camera, axis=axis, limits_mm=limits_mm,
                pixel_error_px=pixel_error_px, overlay=overlay, images=images, pending=_pending), {}
        except ImportError as exc:
            raise ValueError("Outline detector unavailable") from exc
    if axis is not None or limits_mm is not None:
        raise ValueError("axis and limits_mm belong to an outlines row.")
    if views is None and marks is None:
        result = robot.edges(roi, camera=camera, step=step, direction=direction or "any",
                             limit=limit, overlay=overlay)
        return dict(result, status="detected" if result["candidates"] else "unknown"), {}
    if views is None:
        if not isinstance(marks, dict) or not marks or not all(isinstance(k, str) and k.strip() for k in marks):
            raise ValueError("Use named contact marks.")
        shape = robot._view(camera, step).shape
        rc = np.asarray(list(marks.values()), dtype=float)
        if rc.shape != (len(marks), 2) or not np.all((rc >= 0) & (rc < shape)):
            raise ValueError("Use original in-frame (row,col) marks.")
        result = dict(status="marked", step=step, camera=camera, names=list(marks))
        if robot._projections.copied(camera, rc):
            result.update(status="predicted", projected_views=[camera])
        robot._visual_marks.save(result, dict(zip(marks, rc.tolist())), camera=camera)
        return result, {camera: (roi, rc)}
    if not isinstance(views, dict) or not views or marks is not None or camera is not None:
        raise ValueError("Use views={camera:rc,...} or camera and named marks.")
    if direction is None:
        result = _triangulate(robot, views, step)
    else:
        if type(refine) is not bool:
            raise ValueError("refine must be a bool")
        result = measure_gap(
            {cam: (robot._view(cam, step), rc) for cam, rc in views.items()},
            direction, pixel_error_px, tolerance=tolerance, axial_tolerance=axial_tolerance,
            projections=robot._projections,
            image_for=(lambda cam: robot.image(cam, step=step)) if refine else None)
        result.pop("_refined_rc", None)
        if back_rc is not None:
            try:
                result["axis_fit"] = _axis_fit(robot, views, back_rc, result, step, pixel_error_px)
            except _BAD_INPUT as exc:
                result["axis_fit"] = dict(reason=str(exc))
    result["step"] = step
    result.setdefault("cameras", list(views))
    if boxes is not None and not isinstance(boxes, dict):
        raise ValueError("Use boxes={camera:roi,...}.")
    robot._visual_marks.save(result, views, error=pixel_error_px if direction is not None else None)
    return result, {cam: ((boxes or {}).get(cam), rc) for cam, rc in views.items()}


def _containment_review(row):
    """Summarize full-boundary fits without promoting one favorable plane."""
    fits = [row] + [row[k] for k in ("second_view", "graph_check") if k in row]
    # Keep the verdicts calculated before rounding. The span is for display.
    states = {fit["containment"] for fit in fits}
    low = min(f["containment_margin_mm"] - f["error_mm"] for f in fits)
    high = max(f["containment_margin_mm"] + f["error_mm"] for f in fits)
    return dict(status=row["containment"] if states in ({"inside"}, {"outside"}) else "uncertain",
                margin_range_mm=[round(low, 3), round(high, 3)])


def outline_display(row):
    """Show one advisory conclusion. Keep the raw fields accessible with dict(row)."""
    if row.get("status") != "conditional" or "containment_margin_mm" not in row:
        return dict(row)
    if not isinstance(row, _OutlineResult):
        row = _OutlineResult(row)
    fields = ["index", "step", "advisory"]
    if "axis_gap_mm" in row:
        fields += ["spacing_review", "axis_gap_mm", "axis_error_mm", "axis"]
    elif "spacing_review" in row:
        fields += ["spacing_review", "edge_gap_mm", "error_mm"]
    else:
        fields += ["containment_review", "containment_margin_mm", "error_mm"]
        # Two camera outlines without limits can also ask for nearest distance.
        if not row.get("sources") or row["sources"][-1].get("source") != "supplied_xy":
            fields.append("edge_gap_mm")
    if row.get("containment_note") and ("axis_gap_mm" in row or "spacing_review" in row):
        fields += ["containment", "containment_margin_mm", "error_mm", "center_margin_mm", "containment_note"]
    fields += ["observer_option", "height_sensitivity", "assumption", "overlay_note", "overlays"]
    shown = {k: row[k] for k in fields if k in row}
    if "assumption" in row.get("graph_check", {}):
        shown["graph_check"] = {"assumption": row["graph_check"]["assumption"]}
    return shown


def _input_note(spec):
    """Point out an explicit option the selected branch could not use."""
    if any(k in spec for k in ("observations", "before", "after")):
        return None
    controls = ("pixel_error_px", "tolerance", "axial_tolerance", "refine")
    if spec.get("register") is not None or spec.get("placement") is not None:
        branch, unused = ("Registration", ("limit",)) if spec.get("register") is not None else (
            "Placement", ("limit", "pixel_error_px"))
    elif spec.get("outlines") is not None:
        branch, unused = "Outlines", ("limit",)
    elif spec.get("views") is not None:
        branch, unused = "Gap", ("limit", "roi")
        if spec.get("direction") is None:
            branch, unused = "Triangulation", unused + controls
    elif spec.get("marks") is not None:
        branch, unused = "Marks", ("direction", "boxes", "limit") + controls
    else:
        branch, unused = "Edges", ("boxes",) + controls
    ignored = [key for key in unused if spec.get(key) is not None
               and not (key == "refine" and spec[key] is False)]
    if not ignored:
        return None
    note = f"{branch} ignored {', '.join(ignored)}."
    if branch == "Triangulation" and any(key in controls for key in ignored):
        note += " For a gap use direction and [tip_rc, surface_rc] per view."
    elif "roi" in ignored:
        note += " Use boxes per camera for overlay crops."
    return note


class _DisplayRow(dict):
    """Attach input feedback to Lite prints without adding Python result keys."""

    def __init__(self, row, note=None):
        super().__init__(row)
        self._note = note
        self._fields = frozenset(self)

    def __repr__(self):
        # A caller adding or removing keys has explicitly composed a new output.
        if self.keys() != self._fields:
            return dict.__repr__(self)
        shown = outline_display(self) if isinstance(self, _OutlineResult) else dict(self)
        if self._note:
            shown["input_note"] = self._note
        return repr(shown)


class _OutlineResult(_DisplayRow):
    def __init__(self, row, note=None):
        if "axis_gap_mm" not in row and "spacing_review" not in row:
            row = dict(row, containment_review=_containment_review(row))
        super().__init__(row, note)


class _ComparisonResult(dict):
    def __repr__(self):
        from .view_comparison import compact

        return repr(compact(self)) if "points" in self else dict.__repr__(self)


class _ChangeResult(dict):
    def __repr__(self):
        return repr({k: np.round(v, 3).tolist() if k.endswith(("_mm", "_px", "_deg")) else v
                     for k, v in self.items() if k != "evidence_id"})


def measure_candidates(robot, candidates, step, overlay=False):
    """Only the caller can select a hypothesis. A row is never an action or approval."""
    if type(step) is not int or step < 0:
        raise ValueError("Use the current numbered image endpoint as step.")
    current = robot.state().step
    if step != current:
        raise ValueError(f"Use the current numbered image endpoint as step. Got {step}, current {current}. "
                         "Re-mark moving features on the current frame. "
                         "For static points use observations=[(camera, rc, original_step), ...] "
                         "inside each candidate, or intersect_plane / triangulate at the original step.")
    if type(overlay) is not bool:
        raise ValueError("overlay must be a bool")
    rows, panels, images, observations = [], {}, {}, []
    lite = getattr(robot, "_lite_mode", False)
    notes = {}
    for index, spec in enumerate(candidates):
        row = dict(index=index, step=step, status="unknown", evidence_id=None)
        rows.append(row)
        try:
            pending = []
            if isinstance(spec, dict) and ("before" in spec or "after" in spec):
                from .visual_progress import change

                result, crops = change(robot, step, **spec)
                if lite and isinstance(getattr(robot, "_visual_marks", None), VisualMarks):
                    robot._visual_marks._batch_tips_sent.add("change")
            elif isinstance(spec, dict) and "observations" in spec:
                from .view_comparison import compare

                result, crops = compare(robot, step, **spec)
            else:
                result, crops = _candidate(robot, step, overlay, images, _pending=pending, **spec)
        except _BAD_INPUT as exc:
            row["reason"] = str(exc)
            if lite and getattr(exc, "outline_hint", None):
                notes[index] = exc.outline_hint
            continue
        row.update(result)
        if lite and isinstance(spec, dict) and (note := _input_note(spec)):
            notes[index] = note
        if pending:
            observations.append((row, pending[0]))
        if overlay:
            for source, (box, rc) in crops.items():
                try:
                    cam, at = source if isinstance(source, tuple) else (source, step)
                    label = f"{cam}@{at}" if isinstance(source, tuple) else cam
                    key = (cam, at, None if box is None else tuple(box))
                    pts = np.array(rc, dtype=float, ndmin=2)
                    if pts.ndim != 2 or pts.shape[1] != 2 or not np.all(np.isfinite(pts)):
                        raise ValueError("Expected finite (row,col) points.")
                    # Shared landmarks have one label per crop. Candidate indices
                    # still refer to the caller's original correspondence order.
                    labels, owners = panels.setdefault(key, ({}, []))
                    owners.append((row, label))
                    row.setdefault("overlay", {})[label] = [
                        labels.setdefault(tuple(pt), len(labels)) for pt in pts.tolist()]
                except _BAD_INPUT as exc:
                    row.setdefault("overlay_errors", {})[label] = str(exc)
    tiles = [dict(camera=cam, step=at, bbox=box, marks=list(labels))
             for (cam, at, box), (labels, _) in panels.items()]
    for i in range(0, len(tiles), 6):
        info = robot.inspect_views(tiles[i:i+6])
        for issue in info.get("unavailable", ()):
            panel = tiles[i + issue["panel"] - 1]
            cam = panel["camera"]
            for row, label in panels[cam, panel["step"], panel["bbox"]][1]:
                row.setdefault("overlay_errors", {})[label] = issue["reason"]
    if isinstance(candidates, (tuple, list)) and any(
        isinstance(spec, dict) and spec.get("outlines") is not None for spec in candidates
    ):
        from .outline_regions import remember_regions
        from .outline_memory import finish_batch

        try:
            finish_batch(robot, step, observations)
        except Exception:
            # Optional graph/observer services cannot invalidate a measurement.
            pass
        try:
            remember_regions(robot, step, candidates, rows)
        except (AttributeError, *_BAD_INPUT):
            # No graph or malformed optional context must not change the
            # per-row result or let a previous request supply the answer.
            if hasattr(robot, "_outline_region"):
                robot._outline_region = None, None, None
    if lite:
        for index, row in enumerate(rows):
            if "containment_margin_mm" in row:
                rows[index] = _OutlineResult(row, notes.get(index))
            elif "sources" in row and "points" in row:
                rows[index] = _ComparisonResult(row)
            elif "delta_xyz_mm" in row or "delta_rc_px" in row:
                rows[index] = _ChangeResult(row)
            elif index in notes:
                rows[index] = _DisplayRow(row, notes[index])
    return rows
