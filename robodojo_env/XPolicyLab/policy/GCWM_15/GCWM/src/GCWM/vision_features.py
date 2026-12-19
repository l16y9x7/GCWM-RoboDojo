"""Local RGB line and outline proposals. Detection confers no physical or contact status."""

import numpy as np


def _edge_samples(rgb, mask):
    """Get points at the local gradient peak, including nearly isoluminant boundaries."""
    import cv2

    y, x = np.nonzero(mask)
    dx = cv2.Sobel(rgb, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(rgb, cv2.CV_32F, 0, 1)
    channel = (dx[y, x] ** 2 + dy[y, x] ** 2).argmax(axis=1)
    g = np.column_stack((dx[y, x, channel], dy[y, x, channel]))
    normal = g / np.maximum(1, np.linalg.norm(g, axis=1, keepdims=True))

    # Parabolic peak along the major gradient axis. Use no samples outside the ROI.
    horizontal = (abs(g[:, 0]) >= abs(g[:, 1])).astype(int)
    step = np.column_stack((horizontal, 1 - horizontal))
    peak = []
    for shift in (-1, 0, 1):
        ix = x + shift * step[:, 0]
        iy = y + shift * step[:, 1]
        peak.append(np.hypot(dx[iy, ix, channel], dy[iy, ix, channel]))
    a, b, c = peak
    offset = np.clip(0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-6), -0.5, 0.5)
    points = np.column_stack((x, y)) + step * offset[:, None]
    # Report polarity in luminance where possible, regardless of the strongest channel.
    weights = np.array([0.299, 0.587, 0.114])
    luma = np.column_stack((dx[y, x] @ weights, dy[y, x] @ weights))
    return points, normal, luma


def _fit_edge(seed, points, normals, luma, min_length):
    """Refit Hough seeds to contiguous edge samples, without bridging long occlusions."""
    import cv2

    a, b = seed.reshape(2, 2)
    axis = b - a
    axis = axis / np.linalg.norm(axis)
    middle = (a + b) / 2
    for _ in range(2):
        n = np.array([axis[1], -axis[0]])
        idx = np.flatnonzero((abs(points @ n - middle @ n) <= 1.4) & (abs(normals @ n) >= 0.85))
        if len(idx) < min_length * 0.6:
            return
        along = points[idx] @ axis
        order = np.argsort(along)
        # Adjacent pixels can be sqrt(2) apart. Allow a small gap for antialiasing.
        runs = np.split(order, np.flatnonzero(np.diff(along[order]) > 4.5) + 1)
        chosen = min(runs, key=lambda run: abs(along[run] - middle @ axis).min())
        fit = points[idx[chosen]]
        if len(fit) < min_length * 0.6 or abs(along[chosen] - middle @ axis).min() > 4:
            return
        vx, vy, x, y = cv2.fitLine(fit.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        axis = np.array([vx, vy])
        middle = np.array([x, y])

    along = (fit - middle) @ axis
    low, high = along.min(), along.max()
    length = high - low
    if length < min_length or len(fit) < 0.6 * length:
        return
    ends = middle + np.outer([low, high], axis)
    n = np.array([axis[1], -axis[0]])
    if n[np.argmax(abs(n))] < 0:
        n = -n
    contrast = np.median(luma[idx[chosen]] @ n)
    polarity = "color_change"
    if abs(contrast) >= 8:
        polarity = "dark_to_light" if contrast > 0 else "light_to_dark"
    residual = float(np.sqrt(np.mean(((fit - middle) @ n) ** 2)))
    return ends, residual, len(fit), polarity


def _same_line(candidate, kept):
    """Only merge near-collinear segments with substantial common support."""
    for a, b in kept:
        axis = b - a
        length = np.linalg.norm(axis)
        axis /= length
        if abs((candidate - a) @ np.array([axis[1], -axis[0]])).max() > 1.3:
            continue
        lo, hi = sorted((candidate - a) @ axis)
        if min(hi, length) - max(lo, 0) >= 0.6 * min(length, hi - lo):
            return True
    return False


def detect_edges(image, roi, *, direction="any", limit=8):
    """Find straight edges in a validated xyxy ROI. Return absolute (row, col) endpoints.

    Polarity follows increasing column for vertical edges and increasing row for
    horizontal edges. Residual is RMS image distance, not physical uncertainty.
    """
    import cv2

    x0, y0, x1, y1 = roi
    rgb = image[y0:y1, x0:x1]
    if min(rgb.shape[:2]) < 3:
        return []
    mask = cv2.Canny(rgb, 32, 72, L2gradient=True)
    mask[[0, -1], :] = mask[:, [0, -1]] = 0
    min_length = int(np.clip(min(rgb.shape[:2]) // 10, 7, 18))
    seeds = cv2.HoughLinesP(
        mask.copy(), 1, np.pi / 180, min_length, minLineLength=min_length, maxLineGap=3
    )
    if seeds is None:
        return []
    lines = seeds.reshape(-1, 4).astype(float)
    dx, dy = np.abs(lines[:, 2:] - lines[:, :2]).T
    use = np.ones(len(lines), bool)
    if direction == "vertical":
        use = dx <= 0.5 * dy
    elif direction == "horizontal":
        use = dy <= 0.5 * dx
    order = np.argsort(-np.hypot(dx, dy), kind="stable")
    if not use.any():
        return []
    samples = _edge_samples(rgb, mask)
    fits = []
    # Keep the same search budget if a caller asks for more candidates on the same ROI.
    for seed in lines[order[use[order]][:72]]:
        fit = _fit_edge(seed, *samples, min_length)
        if fit:
            fits.append(fit)
    kept, results = [], []
    for ends, residual, count, polarity in sorted(fits, key=lambda f: -f[2] / (1 + f[1])):
        # A seed near the angular cutoff can move outside it during refinement.
        width, height = abs(ends[1] - ends[0])
        if direction == "vertical" and width > 0.5 * height:
            continue
        if direction == "horizontal" and height > 0.5 * width:
            continue
        if _same_line(ends, kept):
            continue
        kept.append(ends)
        rc = ends[:, ::-1] + [y0, x0]
        rc = np.clip(rc, [y0, x0], [y1 - 1, x1 - 1])
        major = np.argmax(abs(rc[1] - rc[0]))
        if rc[0, major] > rc[1, major]:
            rc = rc[::-1]
        results.append(
            dict(
                rc=rc.round(2).tolist(),
                length_px=round(float(np.linalg.norm(rc[1] - rc[0])), 2),
                residual_px=round(residual, 2),
                support=count,
                polarity=polarity,
            )
        )
        if len(results) >= limit:
            break
    return results


def _shape(contour, area):
    import cv2

    _, (w, h), _ = cv2.minAreaRect(contour)
    if w * h > 0 and area / (w * h) >= 0.90:
        return "rectangle"
    if len(contour) >= 8:
        (x, y), (w, h), angle = cv2.fitEllipse(contour)
        if min(w, h) > 0 and 0.9 <= area / (np.pi * w * h / 4) <= 1.1:
            c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            uv = (contour[:, 0] - [x, y]) @ np.array([[c, -s], [s, c]])
            radius = np.linalg.norm(uv * [2 / w, 2 / h], axis=1)
            if np.percentile(abs(radius - 1), 90) < 0.11:
                return "ellipse"
    return "contour"


def detect_contours(image, roi, *, shape="auto", limit=8, boundaries=None):
    """Propose closed outlines in descending area order. Retain nested boundaries."""
    import cv2

    x0, y0, x1, y1 = roi
    tile = image[y0:y1, x0:x1]
    if min(tile.shape[:2]) < 3:
        return []
    # Suppress single-pixel aliasing that can break a closed rim at sharp corners.
    mask = cv2.Canny(cv2.GaussianBlur(tile, (3, 3), 0), 32, 72, L2gradient=True)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    # Preserve fine nested edges. Also try closing isolated 1–2 pixel breaks
    # where shading or a reflection interrupts an otherwise supported outline.
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    extra, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    results, kept = [], []
    for c in sorted([*contours, *extra], key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(c)
        if area < 16:
            break
        x, y, w, h = cv2.boundingRect(c)
        if x == 0 or y == 0 or x + w == x1 - x0 or y + h == y1 - y0:
            continue
        perimeter = cv2.arcLength(c, True)
        if area < perimeter or area < 0.5 * cv2.contourArea(cv2.convexHull(c)):
            continue
        # Canny traces both borders of a one-pixel stroke. A real inner rim
        # enclosed by a larger outline must still be selectable on its own.
        bounds = np.array([x, y, x + w, y + h])
        if any(abs(box - bounds).max() <= 1 and area >= 0.8 * a for box, a in kept):
            continue
        support = np.count_nonzero(mask[c[:, 0, 1], c[:, 0, 0]]) / len(c)
        if support < 0.9:
            continue
        # Closing can shorten a sharp corner without creating a distinct rim.
        if support < 1 and any(abs(box - bounds).max() <= 3 and area >= 0.92 * a
                               for box, a in kept):
            continue
        kind = _shape(c, area) if shape != "contour" else "contour"
        if shape != "auto" and kind != shape:
            continue
        tolerance = max(0.65, 0.003 * perimeter)
        points = cv2.approxPolyDP(c, tolerance, True)
        while len(points) > 32:
            tolerance *= 1.4
            points = cv2.approxPolyDP(c, tolerance, True)
        if len(points) < 3:
            continue
        if boundaries is not None:
            # Keep the observed contour separate from the compact display polygon.
            boundaries.append(c[:, 0, ::-1].copy() + [y0, x0])
        kept.append((bounds, area))
        m = cv2.moments(c)
        center = [round(y0 + m["m01"] / m["m00"], 2), round(x0 + m["m10"] / m["m00"], 2)]
        results.append(
            dict(
                rc=(points[:, 0, ::-1] + [y0, x0]).tolist(),
                center_rc=center,
                shape=kind,
                area_px=area,
                edge_fraction=round(support, 3),
            )
        )
        if len(results) >= limit:
            break
    return results
