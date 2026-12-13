"""Rank free-wrist views for measurement. Only projections are known before moving."""

import numpy as np

from . import geometry
from .hosts import robodojo_kinematics as kin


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
