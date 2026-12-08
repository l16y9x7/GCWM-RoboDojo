"""Simulator-independent geometry and sampled stability for tableware placement.

Coordinates are env-local metres; quaternions are wxyz. For the converted
cutlery, +Y points from the handle to the functional end and +Z faces up.
Left/right/back mean world -X/+X/+Y, from the robot's side of the table.
"""
from dataclasses import dataclass
from itertools import combinations
from typing import Mapping

import numpy as np

LABELS = ("plate", "cup", "fork", "spoon")


@dataclass(frozen=True)
class PlacementState:
    position: np.ndarray
    quaternion: np.ndarray
    local_vertices: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    supported: bool
    released: bool


@dataclass(frozen=True)
class RelationLimits:
    cutlery_gap: tuple[float, float] = (0.015, 0.055)
    cup_gap: tuple[float, float] = (0.020, 0.060)
    center_alignment: float = 0.035
    pair_clearance: float = 0.005
    support_height_error: float = 0.008
    table_edge_margin: float = 0.005
    upright_degrees: float = 10.0
    heading_degrees: float = 15.0
    parallel_degrees: float = 10.0
    linear_speed: float = 0.015
    angular_speed: float = 0.15


def rotation_matrix(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError("A finite, nonzero wxyz quaternion is required")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def _vector(value, size):
    value = np.asarray(value, dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"Expected a finite vector of length {size}")
    return value


def assess_arrangement(
    states: Mapping[str, PlacementState], table_height, table_xy_bounds,
    *, grippers_open: bool, limits: RelationLimits = RelationLimits(),
):
    """Evaluate the present placement; missing geometry/contact/velocity fails closed.

    Distance constraints are edge-to-edge gaps of world-projected collision
    bounds, not fixed center distances assuming an arbitrary plate diameter.
    Contact evidence is mandatory in addition to bottom-height and footprint
    checks. This function does not claim temporal stability; see StableHold.
    """
    result = {"complete": False, "items": {name: False for name in LABELS}, "reasons": [], "metrics": {}}
    bounds, rotations = {}, {}
    try:
        table_xy_bounds = np.asarray(table_xy_bounds, dtype=float)
        if table_xy_bounds.shape != (2, 2) or not np.isfinite(table_xy_bounds).all():
            raise ValueError("Invalid table bounds")
        if not np.isfinite(table_height) or np.any(table_xy_bounds[1] <= table_xy_bounds[0]):
            raise ValueError("Invalid tabletop")
        for name in LABELS:
            state = states[name]
            pos = _vector(state.position, 3)
            rotations[name] = rotation_matrix(state.quaternion)
            vertices = np.asarray(state.local_vertices, dtype=float)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all():
                raise ValueError(f"Missing collision vertices for {name}")
            world = vertices @ rotations[name].T + pos
            bounds[name] = np.stack((world.min(axis=0), world.max(axis=0)))
            if np.any(bounds[name][1] - bounds[name][0] <= 1e-6):
                raise ValueError(f"Degenerate collision bounds for {name}")
            linear = np.linalg.norm(_vector(state.linear_velocity, 3))
            angular = np.linalg.norm(_vector(state.angular_velocity, 3))
            bottom_gap = float(bounds[name][0, 2] - table_height)
            on_table = (abs(bottom_gap) <= limits.support_height_error
                        and np.all(bounds[name][0, :2] >= table_xy_bounds[0] + limits.table_edge_margin)
                        and np.all(bounds[name][1, :2] <= table_xy_bounds[1] - limits.table_edge_margin))
            upright = rotations[name][2, 2] >= np.cos(np.deg2rad(limits.upright_degrees))
            quiet = linear <= limits.linear_speed and angular <= limits.angular_speed
            result["items"][name] = bool(state.supported and state.released and grippers_open and on_table and upright and quiet)
            result["metrics"][name] = {"bottom_gap_m": bottom_gap, "linear_speed_m_s": float(linear),
                                       "angular_speed_rad_s": float(angular), "up_dot": float(rotations[name][2, 2])}
            if not result["items"][name]:
                result["reasons"].append(f"{name}: requires upright, quiet, released tabletop support")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        result["items"] = {name: False for name in LABELS}
        result["reasons"].append(f"invalid_state: {exc}")
        return result

    centers = {name: box.mean(axis=0) for name, box in bounds.items()}
    gaps = {
        "fork": bounds["plate"][0, 0] - bounds["fork"][1, 0],
        "spoon": bounds["spoon"][0, 0] - bounds["plate"][1, 0],
        "cup": bounds["cup"][0, 1] - bounds["plate"][1, 1],
    }
    for name in ("fork", "spoon", "cup"):
        gap_range = limits.cup_gap if name == "cup" else limits.cutlery_gap
        lateral_axis = 0 if name == "cup" else 1
        aligned = abs(centers[name][lateral_axis] - centers["plate"][lateral_axis]) <= limits.center_alignment
        relation = gap_range[0] <= gaps[name] <= gap_range[1] and aligned
        if name != "cup":
            relation = relation and rotations[name][1, 1] >= np.cos(np.deg2rad(limits.heading_degrees))
        result["items"][name] = bool(result["items"][name] and result["items"]["plate"] and relation)
        result["metrics"][name]["edge_gap_m"] = float(gaps[name])
        if not relation:
            result["reasons"].append(f"{name}: wrong side, gap, center alignment or handle direction")

    parallel_dot = float(np.dot(rotations["fork"][:, 1], rotations["spoon"][:, 1]))
    parallel = parallel_dot >= np.cos(np.deg2rad(limits.parallel_degrees))
    separated = True
    for a, b in combinations(LABELS, 2):
        xy_separation = np.maximum(bounds[a][0, :2] - bounds[b][1, :2], bounds[b][0, :2] - bounds[a][1, :2])
        if np.max(xy_separation) < limits.pair_clearance:
            separated = False
            result["reasons"].append(f"{a}/{b}: overlapping or touching projected bounds")
    if not parallel:
        result["reasons"].append("fork/spoon: not parallel")
    result["metrics"]["parallel_dot"] = parallel_dot
    result["complete"] = bool(all(result["items"].values()) and parallel and separated)
    return result


class StableHold:
    """Require three distinct physics-time samples spanning 0.3 s at one pose.

    Reward and score queries in the same physics step are idempotent. A failed
    placement, clock reset or excessive cumulative drift restarts the window.
    This is sampled stability, not a claim of continuous contact telemetry.
    """
    def __init__(self, duration=0.3, min_samples=3, position_tolerance=0.002, angle_degrees=2.0):
        self.duration = float(duration)
        self.min_samples = int(min_samples)
        self.position_tolerance = float(position_tolerance)
        self.angle_degrees = float(angle_degrees)
        self.reset()

    def reset(self):
        self.start = self.last_time = None
        self.samples = 0
        self.anchors = {}
        self.ready = False

    def observe(self, time_seconds, states, qualified):
        if not qualified or time_seconds is None or not np.isfinite(time_seconds):
            self.reset()
            return False
        try:
            poses = {name: (_vector(states[name].position, 3).copy(),
                            _vector(states[name].quaternion, 4).copy()) for name in LABELS}
            if any(np.linalg.norm(q) < 1e-8 for _, q in poses.values()):
                raise ValueError("Invalid quaternion")
        except (KeyError, TypeError, ValueError, AttributeError):
            self.reset()
            return False
        if self.last_time is not None and time_seconds < self.last_time:
            self.reset()
        if self.last_time is not None:
            for name, (pos, quat) in poses.items():
                old_pos, old_quat = self.anchors[name]
                dot = abs(np.dot(quat, old_quat) / (np.linalg.norm(quat) * np.linalg.norm(old_quat)))
                angle = np.rad2deg(2 * np.arccos(np.clip(dot, -1, 1)))
                if np.linalg.norm(pos - old_pos) > self.position_tolerance or angle > self.angle_degrees:
                    self.reset()
                    break
        if self.last_time == time_seconds:
            return self.ready
        if self.start is None:
            self.start, self.anchors = float(time_seconds), poses
        self.last_time = float(time_seconds)
        self.samples += 1
        self.ready = self.samples >= self.min_samples and self.last_time - self.start >= self.duration - 1e-9
        return self.ready
