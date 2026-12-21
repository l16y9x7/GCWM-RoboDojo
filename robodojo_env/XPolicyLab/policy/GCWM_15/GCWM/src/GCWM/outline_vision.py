"""Advisory footprint measurements on a selected RGB endpoint, in world metres."""

import numpy as np

from . import geometry
from .vision_candidates import _roi
from .vision_features import _edge_samples, detect_contours
from .vision_geometry import _on_plane


class _OutlineIssue(ValueError):
    """Keep the original error text and carry extra context for Lite displays."""

    def __init__(self, message, hint):
        super().__init__(message)
        self.outline_hint = hint


def _clipped(message, image, box, low_rc, high_rc):
    """An ROI can be widened on a cropped side, but never beyond the frame."""
    x, y, right, bottom = box
    h, w = image.shape[:2]
    sides = ("top", "left", "bottom", "right")
    touched = (*low_rc, *high_rc)
    frame = (y == 0, x == 0, bottom == h, right == w)
    hits = [s for s, hit in zip(sides, touched, strict=True) if hit]
    frame_sides = [s for s, edge in zip(sides, frame, strict=True) if edge and s in hits]
    crop_sides = [s for s in hits if s not in frame_sides]
    hints = []
    if crop_sides:
        hints.append(f"Include a border at ROI {', '.join(crop_sides)}.")
    if frame_sides:
        hints.append(f"Frame {', '.join(frame_sides)} reached. Check another view.")
    return _OutlineIssue(message, " ".join(hints))


def _circle_samples(view, image, box, z):
    """Use all azimuths of a circular face. A side silhouette is not its rim."""
    import cv2

    x, y, right, bottom = box
    tile = image[y:bottom, x:right]
    edges = cv2.Canny(cv2.GaussianBlur(tile, (3, 3), 0), 18, 45, L2gradient=True)
    edges[[0, -1], :] = edges[:, [0, -1]] = 0
    if np.count_nonzero(edges) < 18:
        raise ValueError("No supported circular boundary")
    points, _, _ = _edge_samples(tile, edges)
    rc = points[:, ::-1] + [y, x]
    plane = dict(point=[0, 0, z], normal=[0, 0, 1])
    centre = np.array([(bottom + y - 1) / 2, (right + x - 1) / 2])
    samples = _on_plane(view, centre + [[0, 0], [1, 0], [0, 1]], plane)[:, :2]
    pixel = np.linalg.norm(samples[1:] - samples[0], axis=1)
    span = min(pixel * tile.shape[:2])
    xy = _on_plane(view, rc, plane)[:, :2]
    # Fixed sampling bounds runtime on textured surfaces. A hypothesis must
    # explain angular coverage, not just many points on one bright arc.
    rng = np.random.default_rng(0)
    if len(xy) > 1600:
        xy = xy[rng.choice(len(xy), 1600, replace=False)]
    a, b, c = xy[rng.integers(len(xy), size=(3, 1536))]
    u, v = b - a, c - a
    det = 2 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    valid = abs(det) > (0.08 * span) ** 2
    off = np.sum(u * u, axis=1)[:, None] * v - np.sum(v * v, axis=1)[:, None] * u
    off = off[:, ::-1] * [1, -1] / np.where(valid, det, 1)[:, None]
    centers = a + off
    radii = np.linalg.norm(off, axis=1)
    valid &= (
        (radii > 0.225 * span)
        & (radii < 0.54 * span)
        & (np.linalg.norm(centers - samples[0], axis=1) < 0.38 * span)
    )
    centers, radii = centers[valid], radii[valid]
    if not len(centers):
        raise ValueError("No circle in this ROI. Include the entire rim and a small border.")
    residual = abs(np.linalg.norm(xy[None, :] - centers[:, None], axis=2) - radii[:, None])
    tol = 1.25 * pixel.max()
    rows, cols = np.nonzero(residual < tol)
    delta = xy[cols] - centers[rows]
    bins = np.floor(np.arctan2(delta[:, 1], delta[:, 0]) * 18 / np.pi).astype(int) % 36
    strengths = np.zeros((len(radii), 36))
    np.maximum.at(strengths, (rows, bins), 1 - (residual[rows, cols] / tol) ** 2)
    scores = strengths.sum(axis=1) * (0.8 + 0.5 * radii / span)
    k = int(scores.argmax())
    if scores[k] < 25:
        raise ValueError("Insufficient rim coverage. Check occlusion or plane height.")
    center, radius = centers[k], radii[k]
    for _ in range(3):
        delta = xy - center
        distance = np.linalg.norm(delta, axis=1)
        mask = abs(distance - radius) < tol
        if mask.sum() < 12 or not np.all(distance[mask] > 0):
            raise ValueError("Degenerate ring")
        mat = np.column_stack((delta[mask] / distance[mask, None], np.ones(mask.sum())))
        change = np.linalg.lstsq(mat, distance[mask] - radius, rcond=None)[0]
        center = center + change[:2]
        radius = radius + change[2]
    # Check the actual fitted rim against image edges, including the near side.
    angle = np.arange(72) * np.pi / 36
    ring = center + radius * np.stack((np.cos(angle), np.sin(angle)), axis=1)
    pixels = geometry.project(view, np.column_stack((ring, np.full(len(ring), z))))
    low = np.any(pixels < [y + 1, x + 1], axis=0)
    high = np.any(pixels >= [bottom - 1, right - 1], axis=0)
    if low.any() or high.any():
        raise _clipped("Rim clipped at crop or frame boundary", image, box, low, high)
    # Bound the comparison cost independently of image texture.
    edge_rc = np.column_stack(np.nonzero(edges)) + [y, x]
    if len(edge_rc) > 4000:
        edge_rc = geometry.project(view, np.column_stack((xy, np.full(len(xy), z))))
    d = np.linalg.norm(pixels[:, None] - edge_rc, axis=2).min(axis=1)
    supported = d <= 1.75
    if supported.mean() < 0.82 or not supported.reshape(12, 6).any(axis=1).all():
        raise ValueError("Circular outline has an unsupported sector. Check another view.")
    competing = np.linalg.norm(centers - center, axis=1) + abs(radii - radius) > 3 * tol
    if np.any(competing & (scores > 0.93 * scores[k])):
        raise ValueError("Ambiguous rings. Select the intended boundary by ID.")
    # A circular graphic on a flat face can have perfect angular support.
    # Keep explicit ring queries available, but skip automatic outer-edge advice.
    enclosed = False
    for outer in detect_contours(image, box, shape="rectangle", limit=4):
        polygon = np.asarray(outer["rc"], np.float32)
        if all(cv2.pointPolygonTest(polygon, tuple(p), False) >= 0 for p in pixels):
            enclosed = True
            break
    return pixels, dict(
        enclosed_by_rectangle=enclosed,
        coverage=round(float(supported.mean()), 3),
        radius_mm=round(radius * 1000, 2),
        center_xy_m=center.round(6).tolist(),
        residual_px=round(float(np.percentile(d, 90)), 2),
    )


def _silhouette_component(image, roi):
    """Return the doubled contour, pre-closing mask and touched sides."""
    import cv2

    x, y, right, bottom = roi
    tile = image[y:bottom, x:right].astype(np.float32)
    border = np.concatenate((tile[0], tile[-1], tile[:, 0], tile[:, -1]))
    delta = np.linalg.norm(tile - np.median(border, axis=0), axis=2)
    _, mask = cv2.threshold(np.minimum(delta, 255).astype(np.uint8), 0, 255, cv2.THRESH_OTSU)
    if not mask.any() or np.median(delta[mask != 0]) < 24:
        raise ValueError("Weak silhouette contrast")
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # Trace around narrow foreground pixels instead of out and back through
    # their centres. This preserves a thin prong as a nonzero-width region.
    expanded = cv2.resize(closed, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    choices, _ = cv2.findContours(expanded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ranked = sorted(choices, key=cv2.contourArea, reverse=True)
    if (
        not ranked
        or cv2.contourArea(ranked[0]) < 80
        or (len(ranked) > 1 and cv2.contourArea(ranked[1]) > 0.2 * cv2.contourArea(ranked[0]))
    ):
        raise ValueError("Isolate a single silhouette on a contrasting background")
    rc = ranked[0][:, 0, ::-1]
    low = (rc <= 0).any(axis=0)
    high = (rc >= np.array(expanded.shape) - 1).any(axis=0)
    return rc, mask, low, high


def _same_silhouette(first, retry, offset):
    """Check identity in the original crop before accepting an extended outline."""
    import cv2

    def foreground(component):
        rc, raw, _, _ = component
        selected = np.zeros_like(raw)
        cv2.fillPoly(selected, [(rc[:, ::-1] // 2).copy()], 1)
        return (selected & raw).astype(bool)

    old, new = foreground(first), foreground(retry)
    dx, dy = offset
    inner = np.s_[dy:dy + old.shape[0], dx:dx + old.shape[1]]
    shared = old & new[inner]
    # A different border colour can change segmentation even within the old ROI.
    if not shared.any() or shared.sum() < 0.9 * (old | new[inner]).sum():
        return False
    # Closing can bridge a gap to a neighbour. Each new piece must already
    # connect to the original foreground before that operation.
    count, labels = cv2.connectedComponents(new.astype(np.uint8))
    outside = new.copy()
    outside[inner] = False
    anchored = np.zeros(count, dtype=bool)
    anchored[labels[inner][shared]] = True
    return bool(anchored[labels[outside]].all())


def _silhouette(image, roi):
    """Retry a tight crop once on this frame, only along the touched sides."""
    first = _silhouette_component(image, roi)
    rc, _, low, high = first
    x, y, right, bottom = roi
    if low.any() or high.any():
        error = _clipped("Silhouette clipped at image or ROI edge", image, roi, low, high)
        h, w = image.shape[:2]
        if (low & [y == 0, x == 0]).any() or (high & [bottom == h, right == w]).any():
            raise error
        pad = 4
        expanded = (
            max(0, x - pad) if low[1] else x,
            max(0, y - pad) if low[0] else y,
            min(w, right + pad) if high[1] else right,
            min(h, bottom + pad) if high[0] else bottom,
        )
        try:
            retry = _silhouette_component(image, expanded)
        except ValueError:
            raise error from None
        rc, _, low, high = retry
        if low.any() or high.any():
            raise _clipped(str(error), image, expanded, low, high)
        if not _same_silhouette(first, retry, (x - expanded[0], y - expanded[1])):
            raise error
        x, y = expanded[:2]
    return (rc - 0.5) / 2 + [y, x]


def _compact(rc):
    """Limit segment count without ignoring the corresponding simplification error."""
    import cv2

    tolerance = 0.5
    raw = np.asarray(rc, dtype=np.float32)
    while True:
        points = cv2.approxPolyDP(raw, tolerance, True).reshape(-1, 2)
        if len(points) <= 128:
            return points.astype(float), tolerance
        tolerance *= 1.5


def _project_face(view, rc, plane, eps, height_mm=0.0, axis=None):
    """Propagate a radial pixel error and plane height error separately, in mm."""
    if not np.isfinite([eps, height_mm]).all() or eps <= 0 or height_mm < 0:
        raise ValueError("Use positive pixel error and nonnegative height error")
    if rc.ndim != 2 or rc.shape[1] != 2 or not 3 <= len(rc) <= 256:
        raise ValueError("Use 3–256 ordered boundary points in original (row,col) pixels.")
    xyz = _on_plane(view, rc, plane)
    # Bound the homography over a pixel disk. Its denominator is affine,
    # and a ray at the image boundary may still have an off-image error disk.
    rays = view.rays(*rc.T)
    jac = np.stack((view.rot[:, 0] / view.fx, -view.rot[:, 1] / view.fy), axis=1)
    n = np.asarray(plane["normal"], float)
    n = n / np.linalg.norm(n)
    den = rays @ n
    e = max(eps, 0.5)
    nearest = abs(den) - e * np.linalg.norm(n @ jac)
    if np.any(nearest <= 0):
        raise ValueError("Plane estimate too close to grazing incidence")
    numerator = jac - rays[:, :, None] * (n @ jac) / den[:, None, None]
    depth = abs((np.asarray(plane["point"]) - view.pos) @ n)
    lateral = rays - den[:, None] * n

    def bound(j, slope):
        scale = np.linalg.norm(j, ord=2, axis=(1, 2))
        return float(((1000 * depth * e * scale + height_mm * slope) / nearest).max())

    error = bound(numerator, np.linalg.norm(lateral, axis=1) + e * np.linalg.norm(jac, ord=2))
    # With fixed image marks a parallel plane shift moves each intersection
    # along its own ray. Only the part tangent to the plane changes its footprint.
    slope = lateral / den[:, None]
    if axis is None:
        return xyz, error, error, slope
    u = np.r_[axis, 0.0]
    axial = bound(u[None, :] @ numerator, abs(lateral @ u) + e * np.linalg.norm(u @ jac))
    return xyz, error, axial, slope


def _height_sensitivity(a, b, axis):
    """Fixed-mark XY displacement bound and signed axis-gap change per +1 mm in z."""
    maximum, axial = [], []
    for source, sign in ((a, -1), (b, 1)):
        xy, _, _, _, _, slope = source
        if slope is None:  # World XY coordinates do not depend on a camera plane.
            maximum.append(0.0)
            axial.append(0.0)
            continue
        speed = np.linalg.norm(slope, axis=1).max()
        maximum.append(float(np.ceil(speed * 1000) / 1000))
        if axis is not None:
            # Horizontal reprojection scales the polygon about the camera,
            # so the extreme vertex remains a support while the plane is in front.
            index = np.argmin(sign * (xy @ axis))
            axial.append(round(float(sign * (slope[index] @ axis)), 4))
    result = dict(max_xy_mm_per_mm=maximum)
    if axis is not None:
        result["axis_gap_mm_per_mm"] = axial
    return result


def _compare(a, b, error, axis=None, limits_mm=None, axis_error=None):
    from .outline_geometry import compare_outlines

    result = compare_outlines(
        a, b, error_mm=error, axis=axis, limits_mm=limits_mm, axis_error_mm=axis_error
    )
    # Classify on full precision, never round into a pass.
    result["closest_xy_m"] = np.round(result["closest_xy_m"], 6).tolist()
    for key, value in result.items():
        if key.endswith("_mm"):
            result[key] = round(value, 3)
    return dict(result, status="conditional", advisory=True)


def on_common_plane(features, ids, step, view, plane, eps):
    """Supplement the existing centre-distance result; never change it."""
    try:
        n = np.asarray(plane["normal"], float)
        if n.shape != (3,) or not np.isfinite(n).all() or not np.linalg.norm(n):
            raise ValueError("Use a nonzero plane normal")
        n = n / np.linalg.norm(n)
        basis = np.linalg.svd(n[None, :])[2][1:].T
        points, error = [], 0.0
        for name in ids:
            rc, tol = _compact(features.boundary(name, step)[1])
            if not float(eps) > 0:
                raise ValueError("Use positive pixel error")
            xyz, bound, _, _ = _project_face(view, rc, plane, float(eps) + tol)
            points.append(xyz @ basis)
            error += bound
        result = _compare(*points, error)
        origin = n * (np.asarray(plane["point"], float) @ n)
        result["closest_xyz_m"] = (
            (np.asarray(result.pop("closest_xy_m")) @ basis.T + origin).round(6).tolist()
        )
        return result
    except (TypeError, KeyError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(status="unknown", reason=str(exc), advisory=True)


def _source(robot, step, spec, camera, eps, images, axis, *, budgets=None):
    """One explicit world boundary, selected contour, marked face or tight RGB crop."""
    if not isinstance(spec, dict) or len(spec.keys() & {"id", "roi", "rc", "xy"}) != 1:
        raise ValueError(
            "Choose one of roi, id, ordered rc pixels, or world xy vertices per outline."
        )
    args = dict(spec)
    uncertainty = float(args.pop("error_mm", 0.0))
    if not np.isfinite(uncertainty) or uncertainty < 0:
        raise ValueError("Use a nonnegative boundary error_mm.")
    if "xy" in args:
        if budgets is not None:
            budgets.append(None)
        xy = np.asarray(args.pop("xy"), float)
        if args or xy.ndim != 2 or xy.shape[1] != 2 or not 3 <= len(xy) <= 256:
            raise ValueError("Use 3–256 world xy vertices in metres and optional error_mm.")
        info = dict(source="supplied_xy", error_mm=uncertainty)
        return xy, uncertainty, info, None, uncertainty, None
    if "z" not in args:
        raise ValueError("Supply this boundary's own plane height z in metres.")
    z = float(args.pop("z"))
    height_mm = float(args.pop("z_error_mm", 0.0))
    plane = dict(point=[0.0, 0.0, z], normal=[0.0, 0.0, 1.0])
    if not np.isfinite(z):
        raise ValueError("Invalid plane height")
    camera = args.pop("camera", camera)
    info = {}
    if "id" in args:
        source = args.pop("id")
        cam, rc = robot._features.boundary(source, step)
        if camera is not None and cam != camera:
            raise ValueError("Selected ID belongs to another camera")
        camera = cam
        rc, tol = _compact(rc)
        eps += tol
    camera = camera or "cam_head"
    view = robot._view(camera, step)
    if "rc" in args:
        source = "supplied_rc"
        rc = np.asarray(args.pop("rc"), float)
    elif "roi" in args:
        if camera not in images:
            images[camera] = robot.image(camera, step=step)
        image = images[camera]
        box = _roi(args.pop("roi"), image)
        source = args.pop("shape", "contour")
        if source == "circle":
            rc, info = _circle_samples(view, image, box, z)
            eps = max(eps, info["residual_px"])
            uncertainty += info["radius_mm"] * (1 - np.cos(np.pi / len(rc)))
        elif source == "silhouette":
            rc, tol = _compact(_silhouette(image, box))
            eps += tol + 1.0  # one-pixel closing radius
        elif source in ("contour", "rectangle", "ellipse"):
            raw = []
            choices = detect_contours(image, box, shape=source, limit=2, boundaries=raw)
            if not choices:
                raise ValueError("No supported closed outline. Check crop, contrast or occlusion.")
            if len(choices) > 1 and choices[1]["area_px"] > 0.6 * choices[0]["area_px"]:
                raise ValueError("Multiple comparable outlines. Choose an ID from robo.contours.")
            rc, tol = _compact(raw[0])
            eps += tol
            info["coverage"] = choices[0]["edge_fraction"]
        else:
            raise ValueError(
                "Use contour, silhouette, circle, ellipse or rectangle in a tight ROI."
            )
    if args:
        raise ValueError("Unknown outline fields: " + str(list(args)))
    xyz, error, axial, slope = _project_face(view, rc, plane, eps, height_mm, axis)
    if budgets is not None:
        budgets.append((eps, uncertainty))
    info.update(
        source=source,
        camera=camera,
        vertices=len(rc),
        z=z,
        z_error_mm=height_mm,
        error_mm=round(error + uncertainty, 3),
    )
    return xyz[:, :2], error + uncertainty, info, (camera, rc), axial + uncertainty, slope[:, :2]


def _second_view(robot, step, sources, images, axis, limits_mm, budgets):
    """Check the submitted image marks at independently supported plane heights.

    The original answer describes the caller's hypothesis. A comparison using
    different heights is a separate estimate, never a change to that hypothesis.
    """
    from .outline_stereo import estimate_height

    fits = {
        label: estimate_height(robot, step, source, images, pixel_error_px=max(2.0, budget[0]))
        for label, source, budget in zip(("A", "B"), sources, budgets, strict=True)
        if source[3] is not None
    }
    return at_heights(robot, step, sources, axis, limits_mm, budgets, fits)


def at_heights(robot, step, sources, axis, limits_mm, budgets, fits):
    """Reproject the same marks. Each alternative keeps its source and uncertainty."""
    estimates = {}
    xy, errors, along = [], [], []
    for label, source, budget in zip(("A", "B"), sources, budgets, strict=True):
        points, error, meta, marks, axial, _ = source
        if marks is not None:
            eps, extra = budget
            camera, rc = marks
            fit = fits.get(label)
            if fit is not None:
                z, uncertainty = fit["z"], fit["z_error_mm"]
                if (
                    not np.isfinite([z, uncertainty]).all()
                    or uncertainty < 0
                    or (uncertainty == 0 and fit.get("source") != "proxy_estimate")
                    or fit.get("camera") == camera
                ):
                    return
                plane = dict(point=[0, 0, z], normal=[0, 0, 1])
                xyz, bound, axis_bound, _ = _project_face(
                    robot._view(camera, step),
                    rc,
                    plane,
                    eps,
                    max(uncertainty, meta["z_error_mm"]),
                    axis,
                )
                points = xyz[:, :2]
                # Preserve the original segmentation and calibration budget.
                error, axial = max(error, bound + extra), max(axial, axis_bound + extra)
                estimates[label] = fit
            else:
                estimates[label] = None
        xy.append(points)
        errors.append(error)
        along.append(axial)
    if not any(estimates.values()):
        return
    updated = _compare(*xy, sum(errors), axis, limits_mm, sum(along))
    if limits_mm is None and axis is None:
        fields = (
            "containment_margin_mm",
            "center_margin_mm",
            "containment",
            "error_mm",
            "containment_note",
            "edge_gap_mm",
        )
    elif axis is not None:
        fields = ("axis_gap_mm", "axis_error_mm", "spacing")
    else:
        fields = ("edge_gap_mm", "error_mm", "spacing")
    return dict(heights=estimates, advisory=True, **{k: updated[k] for k in fields if k in updated})


def _spacing_review(row, limits):
    """Display the range covered by the reported hypotheses, never pool their errors."""
    axis = "axis_gap_mm" in row
    gap, err = ("axis_gap_mm", "axis_error_mm") if axis else ("edge_gap_mm", "error_mm")
    estimates = [row] + [row[k] for k in ("second_view", "graph_check") if k in row]
    lower, upper = [None if v is None else float(v) for v in limits]
    low = min(m[gap] - m[err] for m in estimates)
    high = max(m[gap] + m[err] for m in estimates)
    if not axis:
        low = max(0., low)
    # Keep the full-precision classifications from compare_outlines. Opposite
    # misses are conflicting hypotheses even when both rows say "outside".
    states = {m["spacing"] for m in estimates}
    if states == {"within"}:
        status = "within"
    elif states == {"outside"} and (
        (lower is not None and high <= lower) or (upper is not None and low >= upper)
    ):
        status = "outside"
    else:
        status = "uncertain"
    review = dict(status=status, required_mm=[lower, upper],
                  estimated_mm=[round(low, 3), round(high, 3)])
    if status == "uncertain":
        issues = []
        if lower is not None and low <= lower:
            issues.append("possibly below minimum")
        if upper is not None and high >= upper:
            issues.append("possibly above maximum")
        stereo = row.get("second_view", {}).get("heights", {})
        prior = row.get("graph_check", {}).get("heights", {})
        missing = []
        for label, src in zip("AB", row["sources"], strict=True):
            fit = stereo.get(label)
            if fit and fit.get("prior_head") == "arm_occlusion":
                issues.append(f"{label} stationary across frames unconfirmed")
            if "camera" not in src or fit:
                continue
            ref = prior.get(label) or {}
            if ref.get("source") not in ("stereo_history", "relative_to_base"):
                missing.append(label)
        if missing:
            issues.append("unverified height " + ", ".join(missing))
        review["unresolved"] = issues or ["limit overlaps measurement error"]
        review["finding"] = "The estimate alone cannot confirm spacing."
    return review


def measure_outlines(
    robot,
    step,
    outlines,
    *,
    camera=None,
    pixel_error_px=2.0,
    axis=None,
    limits_mm=None,
    overlay=False,
    images=None,
    expected_box=None,
    pending=None,
):
    """Measure two footprints without generating an action, contact ID or approval."""
    if not isinstance(outlines, tuple | list) or len(outlines) != 2:
        raise ValueError("Supply two outlines, object first.")
    ids = [s["id"] for s in outlines if isinstance(s, dict) and "id" in s]
    if len(ids) > len(set(ids)):
        raise ValueError("Select two distinct contour IDs.")
    eps = float(pixel_error_px)
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("Use positive pixel_error_px")
    if axis is not None:
        axis = np.asarray(axis, float)
        if axis.shape != (2,) or not 0 < np.linalg.norm(axis) < np.inf:
            raise ValueError("Use a nonzero XY axis")
        axis = axis / np.linalg.norm(axis)
    if images is None:
        images = {}
    from .outline_memory import check_inferred_id, enrich, finish_batch, prepare_faces

    specs = outlines
    outlines = prepare_faces(robot, step, specs)
    budgets = []

    def read_face(label, spec):
        try:
            return _source(robot, step, spec, camera, eps, images, axis, budgets=budgets)
        except ValueError as exc:
            hint = getattr(exc, "outline_hint", "")
            if isinstance(spec, dict) and "shape" in spec and "roi" not in spec:
                hint = "shape applies only to roi. Omit shape for rc, xy or id."
            raise _OutlineIssue(str(exc), f"Outline {label}. {hint}".rstrip()) from exc

    try:
        a = read_face("A", outlines[0])
    except _OutlineIssue as first:
        # Two clipped crops on the same delivered image can be fixed together.
        # Never fetch another camera or replace the original failure to do this.
        other = outlines[1]
        if (pending is not None and getattr(robot, "_lite_mode", False)
                and all(isinstance(spec, dict) and "roi" in spec for spec in outlines)):
            try:
                if (other.get("camera", camera) or "cam_head") in images:
                    read_face("B", other)
            except _OutlineIssue as second:
                detail = second.outline_hint
                if detail == "Outline B.":
                    detail += f" {second}"
                first.outline_hint += " " + detail
            except Exception:
                # An optional second diagnosis must not mask the first error.
                pass
        raise
    b = read_face("B", outlines[1])
    for spec, source in zip(specs, (a, b), strict=True):
        check_inferred_id(robot, spec, source)
    if a[3] is None and b[3] is None:
        raise ValueError("At least one outline must refer to the current image.")
    if expected_box is not None:
        size = np.asarray(expected_box["size"][:2])
        center = np.asarray(expected_box["center"][:2])
        span = np.ptp(a[0], axis=0)
        midpoint = (a[0].min(0) + a[0].max(0)) / 2
        if np.any(abs(span - size) > 0.25 * size) or np.any(abs(midpoint - center) > 0.25 * size):
            raise ValueError("Visible outline disagrees with registered extent or center.")
    result = _compare(a[0], b[0], a[1] + b[1], axis, limits_mm, a[4] + b[4])
    result.update(
        sources=[a[2], b[2]],
        step=step,
        height_sensitivity=_height_sensitivity(a, b, axis),
        assumption="Fixed marks at stated heights. Sensitivity per +1 mm in A,B order.",
    )
    if any("z" in spec and "z_error_mm" not in spec for spec in outlines):
        result["assumption"] += " Omitted z_error_mm counts as zero. Check uncertain heights."
    if axis is not None:
        result["axis"] = np.asarray(axis, float).tolist()
    try:
        alternative = _second_view(robot, step, (a, b), images, axis, limits_mm, budgets)
    except Exception:
        # An optional view can be missing at this endpoint. A failed comparison
        # must not erase or promote a valid single-view measurement.
        alternative = None
    if alternative:
        result["second_view"] = alternative
    else:
        result["assumption"] += " No independent height match."
    try:
        note = enrich(robot, step, specs, (a, b), axis, limits_mm, budgets, result)
    except Exception:
        # Optional priors must not hide a valid single-view result.
        note = None
    if limits_mm is not None:
        result = dict(spacing_review=_spacing_review(result, limits_mm), **result)
    try:
        if pending is None:
            finish_batch(robot, step, [(result, note)], record=False)
        else:
            pending.append(note)
    except Exception:
        # Optional priors and planning may be unavailable on image-only hosts.
        # The caller's original comparison is independent of both.
        pass
    if overlay:
        result["overlays"] = []
        for cam in dict.fromkeys(v[3][0] for v in (a, b) if v[3] is not None):
            if cam not in images:
                images[cam] = robot.image(cam, step=step)
            items = [
                dict(id=label, kind="contour", rc=v[3][1].tolist())
                for label, v in zip(("A", "B"), (a, b), strict=True)
                if v[3] is not None and v[3][0] == cam
            ]
            h, w = images[cam].shape[:2]
            rc = np.vstack([v["rc"] for v in items])
            pad = 10
            guide = None
            if a[3] is None or b[3] is None:
                reference, face = (a, b) if a[3] is None else (b, a)
                z = face[2]["z"]
                xy = reference[0]
                r, c, depth = robot._view(cam, step).project(
                    np.column_stack((xy, np.full(len(xy), z)))
                )
                if np.all(depth > 0) and np.max(np.abs([r, c])) < 1e6:
                    guide = np.column_stack((r, c)).tolist()
                    result["overlay_note"] = f"Cyan: supplied XY region projected at z={z:g} m."
                    pad += int(np.ptp(rc, axis=0).max() * 0.25)
            lo = np.maximum(0, rc.min(axis=0).astype(int) - pad)
            hi = np.minimum([h, w], rc.max(axis=0).astype(int) + pad + 1)
            batch = dict(
                step=step, camera=cam, roi=[*lo[::-1], *hi[::-1]], candidates=items, guide_rc=guide
            )
            result["overlays"].append(robot._features._draw(robot, batch, images[cam]))
    return result


def _face_window(view, center, size, *, round_face):
    """Search near an estimated proxy. Observed edges still come from RGB."""
    z = center[2] + size[2] / 2 if round_face else center[2]
    scale = 0.8 if round_face else 0.5
    corners = center[:2] + scale * size[:2] * np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    r, c, depth = view.project(np.column_stack((corners, np.full(4, z))))
    if min(depth) <= 0:
        return
    # Leave background around silhouettes even for a 40% span underestimate.
    pad = 0 if round_face else max(4, int(np.ceil(.2 * max(np.ptp(r), np.ptp(c)))))
    return [
        int(c.min()) - pad, int(r.min()) - pad, int(c.max()) + 1 + pad, int(r.max()) + 1 + pad
    ], z


def _compatible_rim(src, prior, width):
    return (
        not src["enclosed_by_rectangle"]
        and 0.85 * width <= 2 * src["radius_mm"] / 1000 <= 1.15 * width
        and np.linalg.norm(prior - src["center_xy_m"]) <= 0.5 * width
    )


def round_face_spacing(robot, refs, step, limits):
    """Find two compatible outer rims. Proxies define search windows, not observed edges."""
    memory = robot._ledger.memory
    if memory.step != step or any(h.get("entity") in refs for h in memory._holds.values()):
        return
    view = robot._view("cam_head", step)
    specs, expected = [], []
    for oid in refs:
        names = [k for k, owner in memory.owners.items() if owner == oid and k in memory.boxes]
        if len(names) != 1 or names[0] in memory.guards or memory.lookup(names[0]) != oid:
            return
        box = memory.boxes[names[0]]
        center, size = np.asarray(box["center"]), np.asarray(box["size"])
        if min(size[:2]) < 0.8 * max(size[:2]) or "recheck_offset" in box:
            return
        window = _face_window(view, center, size, round_face=True)
        if not window:
            return
        roi, z = window
        specs.append(dict(roi=roi, shape="circle", z=z, z_error_mm=box.get("margin", 0) * 1000))
        expected.append((center[:2], size[:2].mean()))
    result = measure_outlines(robot, step, specs, limits_mm=limits)
    for src, (prior, width) in zip(result["sources"], expected, strict=True):
        if not _compatible_rim(src, prior, width):
            return
    other = result.get("second_view")
    if result["containment"] != "outside" or (
        result["spacing"] == "within" and (not other or other.get("spacing") == "within")
        and result.get("graph_check", {}).get("spacing", "within") == "within"
        and "observer_option" not in result
    ):
        return
    return dict(
        step=step,
        refs=list(refs),
        top_z_m=[round(float(src["z"]), 5) for src in result["sources"]],
        limits_mm=limits,
        edge_gap_mm=result["edge_gap_mm"],
        error_mm=result["error_mm"],
        height_sensitivity=result["height_sensitivity"],
        **({"second_view": other} if other else {}),
        **{k: result[k] for k in ("spacing_review", "graph_check", "observer_option")
           if k in result},
        spacing=result["spacing"],
        advisory=True,
        next="Assumes round rims and proxy heights. Check heights or a second view.",
    )
