"""Episode-local camera positions at which a contact measurement failed."""

from collections import deque

import numpy as np

from .hosts import robodojo_kinematics as kin
from .hosts import robodojo_sight as sight

_COS_10 = np.cos(np.deg2rad(10.))


def _unit(vector):
    length = np.linalg.norm(vector)
    return vector / length if length else None


def _near(a, b, metres=.012, degrees=6.):
    return (np.linalg.norm(a.pos - b.pos) <= metres
            and kin.rotation_error(a.rot, b.rot) <= degrees)


def _pose(state, arm):
    wrist = state.arm(arm)
    if hasattr(wrist, "eef_pos"):
        return wrist.eef_pos, wrist.eef_quat
    flange = kin.fk(arm, wrist.joints)
    return flange[:3, 3], kin.quat_wxyz(flange[:3, :3])


class Observation:
    """Snapshot the two hands and only paired landmarks, excluding framing-only points."""

    def __init__(self, state, arm, points, direction):
        self.step = state.step
        self.arm = arm
        pos, quat = _pose(state, arm)
        self.view = sight.wrist_view([*pos, *quat])
        working = "right" if arm == "left" else "left"
        self.tcp = np.array(state.arm(working).tcp_pos)
        self.rotation = kin.rot_from_quat(_pose(state, working)[1])
        self.pairs = None
        if points is not None and np.size(points) >= 6:
            xyz = np.array(points, dtype=float).reshape(-1, 3)
            self.pairs = xyz[:len(xyz) // 2 * 2].reshape(-1, 2, 3)
            if direction is None:
                direction = xyz[1] - xyz[0]
        self.axis = _unit(np.asarray(direction, float)) if direction is not None else None

    def matches(self, other):
        if self.arm != other.arm or np.linalg.norm(self.tcp - other.tcp) > .008:
            return False
        if kin.rotation_error(self.rotation, other.rotation) > 5.:
            return False
        if self.axis is not None and other.axis is not None and self.axis @ other.axis < _COS_10:
            return False
        if self.pairs is None or other.pairs is None:
            return True
        # A single failed pair also applies when inspecting a larger collection.
        errors = np.linalg.norm(self.pairs[:, None] - other.pairs, axis=-1)
        return np.any(np.max(errors, axis=-1) <= .010)

    def priority(self, view, failed):
        """Exclude unchanged viewpoints and prefer a fresh bearing after a failure."""
        if _near(self.view, view, .003, 3.) or any(_near(old, view) for old in failed):
            return None
        if not failed:
            return 0
        center = self.pairs.mean(axis=(0, 1))
        ray = _unit(view.pos - center)
        if ray is None:
            return None
        for old in failed:
            previous = _unit(old.pos - center)
            if previous is not None and ray @ previous >= _COS_10:
                return 1
        return 0


class ObservationHistory:
    def __init__(self):
        self._failed = deque(maxlen=24)
        self._plans = deque(maxlen=8)

    def clear(self, arm=None):
        for records in (self._failed, self._plans):
            keep = [item for item in records if arm is not None and item[0].arm != arm]
            records.clear()
            records.extend(keep)

    def failed_views(self, current):
        # Several feature pairs can fail in the same image.
        views = []
        for observed, view in self._failed:
            if observed.matches(current) and not any(_near(view, other) for other in views):
                views.append(view)
        return views

    def remember(self, start, predicted):
        # Forecasts only identify a later failed observation if triangulation fails entirely.
        if any(old.step == start.step and old.matches(start) and _near(view, predicted)
               for old, view in self._plans):
            return
        self._plans.append((start, predicted))

    def record(self, state, arm, points=None, direction=None):
        observed = Observation(state, arm, points, direction)
        if observed.pairs is None:
            for start, predicted in reversed(self._plans):
                if (observed.step > start.step and start.matches(observed)
                        and _near(predicted, observed.view, .010, 5.)
                        and not _near(start.view, observed.view, .003, 3.)):
                    observed.pairs = start.pairs
                    observed.axis = start.axis
                    break
            else:
                return False
        if any(_near(view, observed.view) for view in self.failed_views(observed)):
            return False
        self._failed.append((observed, observed.view))
        return True
