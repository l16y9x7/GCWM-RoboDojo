"""Contact geometry for the colour policy, using calibrated RGB and arm poses."""

from dataclasses import dataclass

import numpy as np

from .hosts import robodojo_kinematics as kin
from .hosts import robodojo_sight as sight
from .preview_search import preview_passed


@dataclass
class InsertionPath:
    entry: np.ndarray
    axis: np.ndarray
    local_tip: np.ndarray
    depth: float
    tolerance: float

    def same_geometry(self, other):
        return all(np.allclose(a, b, rtol=0, atol=1e-6) for a, b in (
            (self.entry, other.entry), (self.axis, other.axis), (self.local_tip, other.local_tip),
            (self.depth, other.depth), (self.tolerance, other.tolerance),
        ))

    def advances(self, wrist, spec):
        """Does the requested tip segment travel inward through the registered opening?"""
        rotation = kin.rot_from_quat(wrist.eef_quat)
        start = np.asarray(wrist.tcp_pos) + rotation @ self.local_tip - self.entry
        if any(spec.get(k) is not None for k in ("pitch", "yaw", "roll")):
            angles = [spec[k] if spec.get(k) is not None else getattr(wrist, k)
                      for k in ("pitch", "yaw", "roll")]
            rotation = kin.orientation(*angles)
        end = np.asarray(spec["xyz"]) + rotation @ self.local_tip - self.entry
        delta = end - start
        gain = float(delta @ self.axis)
        if gain <= 1e-8:
            return False
        # Restrict the segment to the depth of the opening, including its uncertainty.
        depth = float(start @ self.axis)
        first = max(0., (-self.tolerance - depth) / gain)
        last = min(1., (self.depth + self.tolerance - depth) / gain)
        if first > last:
            return False
        lateral = start - depth * self.axis
        drift = delta - gain * self.axis
        drift_sq = float(drift @ drift)
        nearest = np.clip(-(lateral @ drift) / drift_sq, first, last) if drift_sq > 1e-16 else first
        return np.linalg.norm(lateral + nearest * drift) <= self.tolerance


@dataclass
class InsertionCorridor:
    """Keep the requested geometry separate from a validated visual refinement."""

    request: InsertionPath
    measured: InsertionPath | None = None
    step: int | None = None

    def advances(self, wrist, spec):
        return self.request.advances(wrist, spec) or (
            self.measured is not None and self.measured.advances(wrist, spec)
        )


def view_quality(view, reference, points):
    """Smallest triangulation angle if all landmarks project into both images."""
    for camera in (view, reference):
        rows, cols, depth = camera.project(points)
        if np.any(depth <= 0) or np.any(rows < 4) or np.any(cols < 4):
            return 0.
        if np.any(rows >= camera.shape[0] - 4) or np.any(cols >= camera.shape[1] - 4):
            return 0.
    a, b = points - view.pos, points - reference.pos
    cosine = np.abs((a * b).sum(axis=1)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return float(np.degrees(np.arccos(np.clip(cosine, 0, 1))).min())


def observer_pose(robot, arm, points, reference):
    state = robot.state()
    wrist = state.arm(arm)
    center = points.mean(axis=0)
    camera = f"cam_{arm}_wrist"
    ref = robot._view(reference, state.step)
    candidates = []
    # Keep the camera upright, moving around the contact instead of through it.
    for pitch in (30., 60.):
        for yaw in dict.fromkeys((wrist.yaw, -65., 0., 65.)):
            rot = kin.orientation(pitch, yaw, 0.)
            ray = -(rot @ sight.WRIST_MOUNT[:3, :3])[:, 2]
            for distance in (.20, .28):
                flange = center - distance * ray - rot @ sight.WRIST_MOUNT[:3, 3]
                view = sight.wrist_view([*flange, *kin.quat_wxyz(rot)])
                quality = view_quality(view, ref, points)
                tcp = flange + kin.TCP_OFFSET * rot[:, 0]
                travel = float(np.linalg.norm(tcp - wrist.tcp_pos))
                if quality >= 10.:
                    spec = dict(xyz=tcp.tolist(), pitch=pitch, yaw=yaw, roll=0., path="line")
                    candidates.append((quality / (1 + 4 * travel), spec))
    for _, spec in sorted(candidates, key=lambda v: -v[0])[:6]:
        pair = {side: spec if side == arm else {"hold": True} for side in robot.ARMS}
        plan = robot.preview_both(**pair)
        if not preview_passed(plan):
            continue
        # Check view quality using the wrist pose reached by the plan.
        q = plan["final_joints"][arm]
        flange = kin.fk(arm, q)
        actual = sight.wrist_view([*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])])
        quality = view_quality(actual, ref, points)
        if quality >= 10.:
            return dict(feasible=True, camera=camera, step=state.step, move_both=pair,
                        ray_angle_deg=round(quality, 1), planned_steps=plan["paired_targets"])
    return dict(feasible=False, camera=camera, step=state.step,
                reason="No feasible view among the shortlisted wrist paths")


def pair_alignment(measurements, tolerance):
    """Check every declared tip/opening correspondence using fresh approach_gap results."""
    pairs = []
    landmarks = []
    for index, measurement in enumerate(measurements):
        pair = dict(index=index, aligned=False)
        pairs.append(pair)
        # A gap within axial uncertainty still has a usable lateral fit at the mouth.
        # Weak parallax, bad pixel matches and stale steps return no position bound.
        if "position_error_m" not in measurement:
            pair["reason"] = measurement.get("reason", "Unresolved landmarks")
            continue
        position_error = measurement["position_error_m"]
        lateral_error = measurement["lateral_error_m"]
        drift = measurement["lateral_offset_m"]
        points = np.array([measurement["tip_xyz"], measurement["surface_xyz"]])
        bounds = np.asarray(measurement["position_errors_m"])
        if not (np.isfinite(points).all() and np.isfinite(bounds).all()
                and np.isfinite([drift, position_error, lateral_error]).all()):
            pair["reason"] = "Unresolved landmark geometry"
            continue
        pair.update(lateral_offset_m=drift, lateral_error_m=lateral_error,
                    position_error_m=position_error)
        if drift + lateral_error <= tolerance:
            pair["aligned"] = True
        else:
            pair["reason"] = "Lateral offset plus measurement uncertainty exceeds tolerance"
        for other, locations, errors in landmarks:
            # The model must mark a distinct physical feature and entrance for each pair.
            unresolved = np.linalg.norm(points - locations, axis=1) <= bounds + errors
            if np.any(unresolved):
                feature = "tips" if unresolved[0] else "entrances"
                reason = f"Indistinguishable {feature} in pairs {other['index'] + 1} and {index + 1}"
                other.update(aligned=False, reason=reason)
                pair.update(aligned=False, reason=reason)
        landmarks.append((pair, points, bounds))
    if not pairs:
        return dict(aligned=False, pairs=pairs, reason="Supply all tip/entrance pairs")
    for pair in pairs:
        if not pair["aligned"]:
            reason = f"Pair {pair['index'] + 1}: {pair['reason']}"
            return dict(aligned=False, pairs=pairs, reason=reason)
    return dict(aligned=True, pairs=pairs)


SLIPPED_TIP = "Tip moved relative to the gripper. Stabilize the grasp and remeasure with held_tip in two current views"


def alignment_action(measurement, predicted, entry, axis, tolerance, previous, *, paired=False,
                     depth=None, gaps=()):
    """One feedback action per observed endpoint. Do not move sideways in contact."""
    tip = np.asarray(measurement["tip_xyz"])
    centre = np.asarray(measurement["surface_xyz"])
    error = measurement["position_error_m"]
    if np.linalg.norm(tip - predicted) > tolerance + error:
        return "stop", SLIPPED_TIP
    lateral_error = measurement["lateral_error_m"] if paired else error
    if lateral_error > tolerance or (not paired and error == tolerance):
        return "stop", "Measurement uncertainty exceeds the insertion tolerance"
    if np.linalg.norm(centre - entry) > tolerance + error:
        return "stop", "Entrance moved or the selected landmark changed"
    delta = centre - tip
    gap = float(delta @ axis)
    sideways = delta - gap * axis
    drift = float(np.linalg.norm(sideways))
    if previous:
        if previous["phase"] == "advance":
            if not previous.get("reached") or measurement["step"] <= previous["step"]:
                return "stop", "Inspect the previous stroke and remeasure at a new endpoint"
            if depth is None or depth <= previous["depth"] or depth + gap <= measurement["error_m"]:
                return "stop", "Use a deeper absolute target measured from the entrance"
            if gap + measurement["error_m"] >= 0 or abs(gap + previous["depth"]) > tolerance + measurement["error_m"]:
                return "stop", "Confirm the previous insertion depth from fresh views before advancing"
            if not gaps or len(gaps) != len(previous["gaps"]) or any(
                before - after <= error_before + error_after
                for (before, error_before), (after, error_after) in zip(previous["gaps"], gaps)
            ):
                return "stop", "Remeasure inward progress at every contact before advancing"
            if drift + lateral_error > tolerance:
                return "stop", "Lost alignment after entry. Check the grasp and withdraw before correcting"
        if previous["phase"] == "retreat" and gap <= previous["gap"] + error:
            return "stop", "Withdrawal made no measurable progress"
        if previous["phase"] == "align" and drift >= previous["drift"] - lateral_error:
            return "stop", "Lateral correction made no measurable progress"
    if drift + lateral_error <= tolerance:
        return "advance", None
    if drift <= lateral_error or drift > 5 * tolerance:
        return "stop", "Lateral offset is unresolved or too large for a local correction"
    if previous and previous["count"] >= 2:
        return "stop", "Local correction budget spent"
    clearance = 3 * tolerance + error
    if gap < clearance:
        if clearance - gap > 5 * tolerance:
            return "stop", "Too far inside for a local withdrawal"
        return "retreat", -(clearance - gap + error) * axis
    return "align", sideways
