"""Check a candidate section against the current RGB pair, without changing guards."""

from itertools import product

import numpy as np

from .geometry import project


def _samples(view, center, size, plane, normal, round_section):
    # Sample the visible end and both silhouette tangents. An end matching
    # a rim alone says nothing about a taper down to the pads.
    angle = np.arange(72) * (2 * np.pi / 72)
    ring = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    half = plane @ size / 2
    toward = plane @ (view.pos - center)
    distance = np.linalg.norm(toward)
    if distance <= np.linalg.norm(half):
        return
    u = toward / distance
    side = np.array([-u[1], u[0]])
    if round_section:
        radius = max(half)
        ring *= radius
        tangent = radius / distance
        ends = radius * (u * tangent + np.outer([-1., 1.], side) * np.sqrt(1 - tangent**2))
    else:
        ring *= half / np.max(np.abs(ring), axis=1)[:, None]
        slope = (ring @ side) / (distance - ring @ u)
        ends = ring[[slope.argmin(), slope.argmax()]]
    height = normal @ size
    face = np.sign((view.pos - center) @ normal) * normal * height / 2
    sides = (ends @ plane)[:, None] + np.linspace(-.35, .35, 12)[None, :, None] * normal * height
    points = np.vstack((ring @ plane + face, sides.reshape(-1, 3)))
    pixels = project(view, center + points)
    if (np.any(pixels < 3) or np.any(pixels >= np.array(view.shape) - 3)
            or np.linalg.norm(pixels[72] - pixels[83]) < 6):
        return
    return points


def _fit(views, center, size, plane, normal, rounded):
    import cv2

    # Search translation around the measured envelope, never resize a guard
    # to make a route pass. Cap distances so an occluded edge cannot dominate.
    shifts = np.array(list(product((-2., 0., 2.), repeat=3))) * .001
    models = [_samples(v, center, size, plane, normal, rounded) for v, _ in views]
    if any(p is None for p in models):
        return
    best = center
    for scale in (1., .5):
        centers = best + shifts * scale
        errors = []
        for (view, field), points in zip(views, models, strict=True):
            rc = project(view, (centers[:, None] + points).reshape(-1, 3)).reshape(len(centers), -1, 2)
            errors.append(cv2.remap(field, rc[:, :, ::-1].astype("f"), None, cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=50))
        d = np.minimum(errors, 4.)
        costs = .5 * (d[:, :, :72].mean((0, 2)) + d[:, :, 72:].mean((0, 2)))
        index = costs.argmin()
        best = centers[index]
    matched = d[:, index] <= 2
    support = min(matched[:, :72].mean(axis=1).min(), matched[:, 72:].reshape(-1, 12).mean(axis=1).min())
    return float(costs[index]), float(support), best


def observed_section(robot, box, pose, rotation):
    """Return an RGB-supported geometric hypothesis, never evidence of a physical grip."""
    import cv2

    memory = robot._ledger.memory
    capture = getattr(robot._backend, "_capture", None)
    if capture is None or capture.index(-1) != memory.step:
        return
    available = capture.delivered_endpoint_cameras(memory.step)
    if len(available) < 2:
        return
    center, size = (np.asarray(box[k], dtype=float) for k in ("center", "size"))
    # A transverse extrusion may point along any world axis. Only an aligned
    # box supports this inference. Oblique profiles remain available manually.
    i = int(abs(rotation[:, 2]).argmax())
    if abs(rotation[i, 2]) < .9999:
        return
    normal = np.eye(3)[i]
    plane = np.delete(np.eye(3), i, axis=0)
    widths = plane @ size
    error = pose["grasp"]["error_mm"]
    if abs(pose["xyz"][i] - center[i]) + error / 1000 >= size[i] / 2:
        return
    # Select separated delivered views with end and side visibility.
    cameras = []
    for camera in sorted(available):
        view = robot._view(camera, memory.step)
        ray = view.pos - center
        distance = np.linalg.norm(ray)
        if abs(ray[i]) <= size[i] / 2 or view.project(center)[2] <= np.linalg.norm(size) / 2:
            continue
        pixel_mm = distance * 1000 / min(view.fx, view.fy)
        if min(widths) * 1000 / pixel_mm >= 12:
            cameras.append((camera, view, ray / distance, pixel_mm))
    if len(cameras) < 2:
        return
    pairs = [(a, b) for j, a in enumerate(cameras) for b in cameras[:j]
             if abs(a[2] @ b[2]) < .98]
    if not pairs:
        return
    pair = min(pairs, key=lambda p: (p[0][3] + p[1][3]) / np.linalg.norm(np.cross(p[0][2], p[1][2])))
    views = []
    for camera, view, _, _ in pair:
        rgb = robot.image(camera, step=memory.step)
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (*view.shape, 3):
            return
        edge = cv2.Canny(rgb, 32, 72, L2gradient=True)
        views.append((view, cv2.distanceTransform(255 - edge, cv2.DIST_L2, 5)))
    flat = _fit(views, center, size, plane, normal, False)
    circle = (_fit(views, center, size, plane, normal, True)
              if np.ptp(widths) <= .05 * max(widths) else None)
    if flat is None or (circle and abs(circle[0] - flat[0]) < .3):
        return
    rounded = bool(circle and circle[0] < flat[0])
    score, support, fitted = circle if rounded else flat
    if score > 1.25 or support < .65 or np.max(np.abs(fitted - center)) >= .003 - 1e-9:
        return
    if not rounded and min(abs(rotation[:, :2]).max(axis=0)) < .9999:
        return
    # Do not reduce the actor's uncertainty or infer a narrower shape than
    # the submitted contacts. The fit is local to this step and orientation.
    error = max(error, min(p[3] for p in pair) * 2, 1.)
    contacts = np.asarray(pose["grasp"]["contacts"])
    if (np.any(abs(contacts - center) > size / 2 + error / 1000)
            or np.ptp(contacts @ rotation[:, 1]) * 1000 <= 2 * error
            or abs(pose["xyz"][i] - fitted[i]) + error / 1000 >= size[i] / 2):
        return
    if rounded:
        radius = max(widths) * 500
        points = (contacts - fitted) @ plane.T
        if (pose["grasp"]["width_mm"] > 2 * (radius + error)
                or np.max(abs(np.linalg.norm(points, axis=1) * 1000 - radius)) > error):
            return
        shape = dict(radius_mm=radius)
    else:
        dimensions = abs(rotation[:, :2]).T @ size * 1000
        dimensions[1] = max(dimensions[1], pose["grasp"]["width_mm"])
        shape = dict(size_mm=dimensions.tolist())
    fitted[i] = pose["xyz"][i]
    profile = dict(center_xyz=fitted.tolist(), error_mm=float(error), **shape)
    evidence = dict(step=memory.step, cameras=[p[0] for p in pair],
                    section="circle" if rounded else "rectangle", edge_error_px=round(score, 2),
                    edge_support=round(support, 2))
    return profile, evidence
