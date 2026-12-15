"""Advisory wrist-image check at a measured pre-approach, never grasp evidence."""

from io import BytesIO

import numpy as np
from PIL import Image

from .hosts import robodojo_kinematics as kin
from .hosts import robodojo_sight as sight


def _edges(image, row, col, width):
    """Find sustained vertical contrast across a narrow band, independent of colour."""
    y, x = round(row), round(col)
    dy, dx = max(5, round(width / 10)), round(1.5 * width)
    h, w = image.shape[:2]
    if y - dy < 0 or y + dy >= h or x - dx < 0 or x + dx >= w:
        return []
    band = image[y-dy:y+dy+1, x-dx:x+dx+1, :3].astype(float)
    # Require contrast on at least three quarters of rows. A two-pixel
    # neighbourhood accommodates antialiasing and small perspective slopes.
    contrast = np.abs(band[:, 4:] - band[:, :-4]).max(axis=2)
    cols = np.flatnonzero((contrast >= 32).mean(axis=0) >= .75)
    groups = np.split(cols, np.flatnonzero(np.diff(cols) > 4) + 1)
    return [int(round(np.median(g))) + x - dx + 2 for g in groups if len(g)]


def edge_conflict(wrist, grasp, gap_mm, image):
    """Flag a centre on a boundary only when no visible pair fits the proposed pinch."""
    if "surface_mm" in grasp or not gap_mm:
        return None
    rot = kin.rot_from_quat(wrist.eef_quat)
    marks = np.asarray(grasp["contacts"])
    center = marks.mean(axis=0)
    local = (marks - wrist.tcp_pos) @ rot * 1000
    error = grasp["error_mm"]
    width = max(grasp["width_mm"], abs(local[1, 1] - local[0, 1]))
    # Bent approaches and offset waypoints have no reason to be centred yet.
    if (min(local[:, 0]) <= (kin.TIP_OFFSET - kin.TCP_OFFSET) * 1000 + error
            or abs(local[:, 1].mean()) > error + 1 or max(abs(local[:, 2])) > error + 2
            or abs(local[1, 0] - local[0, 0]) > error + 2 or width + 2 * error > gap_mm):
        return None
    view = sight.wrist_view([*wrist.eef_pos, *wrist.eef_quat])
    if image.shape[:2] != view.shape:
        return None
    row, col, depth = view.project(center)
    if depth <= 0:
        return None
    rows, cols, _ = view.project(center + np.array([[-.5], [.5]]) * rot[:, 1] * width / 1000)
    span = abs(cols[1] - cols[0])
    if span < 32 or abs(rows[1] - rows[0]) > 1:
        return None
    edges = _edges(image, row, col, span)
    if not 2 <= len(edges) <= 7:
        return None
    # A centred pair is a plausible alternative even when there is a seam
    # through the middle. Decline to diagnose texture or a hollow centre.
    margin = span * (gap_mm - width) / (2 * width) + 2
    uncertainty = span * error / width
    candidates = []
    for i, a in enumerate(edges):
        for b in edges[i+1:]:
            if not .75 * span <= b - a <= 1.35 * span:
                continue
            offset = abs((a + b) / 2 - col)
            if offset <= margin:
                return None
            if offset > margin + uncertainty and min(abs(a - col), abs(b - col)) <= .12 * span:
                candidates.append((a, b))
    if not candidates:
        return None
    return dict(row=round(row), projected_center_col=round(col),
                edge_columns=sorted({v for pair in candidates for v in pair}))


def check_waypoint(capture, state, summary, arm, grasp):
    """Use only the just-executed endpoint. Missing imagery cannot fail a motion."""
    step = summary.get("step")
    gap = summary.get("arms", {}).get(arm, {}).get("gap_mm")
    if (not gap or not summary.get("reached") or not summary.get("steps_used")
            or summary.get("truncated") or summary.get("blocked") or capture is None
            or state is None or state.step != step):
        return None
    camera = f"cam_{arm}_wrist"
    try:
        if capture.index(-1) != step:
            return None
        data = capture.snapshot(step).get(camera)
        if not data:
            return None
        with Image.open(BytesIO(data)) as im:
            evidence = edge_conflict(state.arm(arm), grasp, gap, np.asarray(im.convert("RGB")))
    except (OSError, AttributeError, ValueError, IndexError, TypeError, KeyError, ArithmeticError):
        return None
    if evidence:
        return dict(arm=arm, step=step, camera=camera, **evidence,
                    next="Possible off-centre entry. A wrist edge crosses the planned centre. "
                         "Check both visible sides of the intended feature against the jaw opening "
                         "before advancing. Remeasure and preview a centred path if needed. "
                         "Rounded projections are not independent observations.")
    return None
