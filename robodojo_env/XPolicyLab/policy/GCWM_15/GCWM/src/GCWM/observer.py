"""Rank free-wrist views for measurement. Only projections are known before moving."""

import numpy as np

from . import geometry
from .hosts import robodojo_kinematics as kin


def payload_screens_surface(view, wrist, payload, surfaces, pixels):
    """Does the entire marking window for an entry cross the unpadded load?

    A fitted box may contain empty space. Use this only to avoid silently
    relying on an extra camera, never as evidence of actual visibility.
    """
    rotation = kin.rot_from_quat(wrist.eef_quat)
    center = wrist.tcp_pos + rotation @ payload["offset"]
    axes = rotation @ payload.get("axes", np.eye(3))
    half = np.asarray(payload["size"]) / 2
    start = (view.pos - center) @ axes
    if np.all(np.abs(start) <= half):
        return False
    corners = pixels * np.array([[-1, -1, 1, 1], [-1, 1, -1, 1]])
    for row, col, depth in zip(*view.project(surfaces)):
        rays = (view.rays(row + corners[0], col + corners[1]) @ axes) * depth
        # All endpoints must lie beyond one face. A mark on the load itself
        # or one straddling its boundary is not a reliable occlusion cue.
        ends = start + rays
        if not ((ends.min(axis=0) > half) | (ends.max(axis=0) < -half)).any():
            continue
        parallel = np.abs(rays) < 1e-12
        if (parallel & (np.abs(start) >= half)).any():
            continue
        divisor = np.where(parallel, 1., rays)
        a, b = (-half - start) / divisor, (half - start) / divisor
        # One common interior slice across all four corners covers the
        # convex footprint. Exclude grazing and intersections past the mark.
        enter = np.where(parallel, -np.inf, np.minimum(a, b)).max()
        leave = np.where(parallel, np.inf, np.maximum(a, b)).min()
        if max(enter, 0.) < min(leave, 1.):
            return True
    return False


class ViewPrecision:
    """Evaluate a single camera set for all feature pairs, in world metres."""

    def __init__(self, points, direction, tolerance, axial_tolerance, pixel_error_px):
        self.pairs = points[:len(points) // 2 * 2].reshape(-1, 2, 3)
        axis = np.asarray(direction, float) if direction is not None else points[1] - points[0]
        length = np.linalg.norm(axis)
        if axis.shape != (3,) or not 0 < length < np.inf:
            raise ValueError("Provide a nonzero direction for the approach")
        self.axis = axis / length
        self.tolerance = tolerance
        self.axial = axial_tolerance
        self.pixels = pixel_error_px

    def evaluate(self, views):
        lateral = axial = position = 0.
        angle = 90.
        distinct = spatially_distinct = True
        previous = []
        for pair in self.pairs:
            observations = [(view, geometry.project(view, pair)) for view in views.values()]
            distinct &= geometry.marks_distinct(observations, self.pixels)
            fit = geometry.approach_gap(observations, self.axis, self.pixels)
            # A near-zero gap can have unknown sign but still have a valid error bound.
            if "lateral_error_m" not in fit:
                return (True, float("inf"), float("inf")), dict(
                    precision_ok=False, cameras=list(views), predicted_lateral_error_m=None,
                    predicted_axial_error_m=None, reason=fit["reason"])
            marks = np.stack([rc for _, rc in observations])
            errors = fit["position_errors_m"]
            for other_marks, other, bounds in previous:
                # Require both a visible distinction and separable 3D error bounds.
                if np.any(np.max(np.abs(marks - other_marks), axis=(0, 2)) <= 2 * self.pixels):
                    distinct = False
                if geometry.indistinguishable_features(pair, errors, other, bounds).any():
                    spatially_distinct = False
            previous.append((marks, pair, errors))
            lateral = max(lateral, fit["lateral_error_m"])
            axial = max(axial, fit["error_m"])
            position = max(position, fit["position_error_m"])
            angle = min(angle, fit["min_ray_angle_deg"])
        rank = geometry.precision_rank(
            distinct and spatially_distinct, lateral, axial, position, self.tolerance, self.axial)
        result = dict(precision_ok=False, cameras=list(views), ray_angle_deg=round(angle, 1),
                      predicted_lateral_error_m=lateral, predicted_axial_error_m=axial)
        if not distinct:
            result["reason"] = "Projected feature pairs overlap within pixel uncertainty"
        elif not spatially_distinct:
            result["reason"] = "3D uncertainty overlaps between features of different pairs"
        elif lateral > self.tolerance:
            result["reason"] = "Predicted lateral error exceeds tolerance"
        elif self.axial is not None and axial >= self.axial:
            result["reason"] = "Predicted axial error must be below axial_tolerance"
        else:
            result["precision_ok"] = True
        return rank, result

    def best(self, camera, view, fixed):
        """The stationary reference remains in frame even if another pair is sharper."""
        options = [{camera: view, name: other} for name, other in fixed.items()]
        if len(fixed) > 1:
            options.append({camera: view, **fixed})
        return min((self.evaluate(group) for group in options), key=lambda item: item[0])


def shortlist(candidates, arm, state, *, joint_feedback=False):
    """Cheap probes near departure and at the endpoint, before full swept-path checks."""
    wrist = state.arm(arm)
    joints = {name: state.arm(name).joints for name in kin.ARMS}
    spans = {name: (state.arm(name).gripper,) * 2 for name in kin.ARMS}
    start = kin.fk(arm, wrist.joints)
    probe = np.eye(4)
    target = np.eye(4)
    origin = kin.tcp(start)
    found = 0
    for candidate in candidates[:32]:
        _, _, spec = candidate
        target[:3, :3] = kin.orientation(spec["pitch"], spec["yaw"], spec["roll"])
        target[:3, 3] = spec["xyz"]
        # Reject early singularities even for otherwise reachable target poses.
        q = wrist.joints
        for fraction, iterations in ((.05, 12), (.25, 12), (1., 20)):
            probe[:3, :3] = kin.slerp(start[:3, :3], target[:3, :3], fraction)
            probe[:3, 3] = origin + fraction * (target[:3, 3] - origin)
            step = kin.solve(arm, probe, q, iterations=iterations)
            if not step.ok or step.collides:
                break
            q = step.q
        else:
            endpoint = {**joints, arm: q}
            if kin.pair_path_issue(endpoint, endpoint, spans, joint_feedback=joint_feedback):
                continue
            yield candidate
            found += 1
            if found == 4:
                return
