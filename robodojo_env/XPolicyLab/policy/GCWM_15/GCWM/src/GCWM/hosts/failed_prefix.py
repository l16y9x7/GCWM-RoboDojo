"""One synchronous batch only. Reuse a rejected projection, never a pass."""

import json
from copy import deepcopy

import numpy as np

from ..gripper import measured_joints


def _numeric(value):
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()
    raise TypeError


class FailedPrefixes:
    """Key on host inputs after validation, not the actor's names or error text."""

    def __init__(self):
        self._failures = {}
        self.hits = 0

    def transport_keys(self, host, start_joints, projected, scene, loaded, *,
                       object_name, arm, gap_mm, approach, carry, retreat):
        scope = ("transport", object_name, arm, gap_mm, retreat is None)
        # A close depends on the complete approach and requested held span.
        # Retreat and handoff can depend on extra intent outside these legs.
        segments = [(phase, i, target)
                    for phase, legs in (("approach", approach), ("close", [None]), ("carry", carry))
                    for i, target in enumerate(legs)]
        return self.keys(host, start_joints, projected, scene, loaded, scope, segments)

    def keys(self, host, start_joints, projected, scene, loaded, scope, segments):
        memory = projected._scene_memory
        if (not getattr(memory, "lite_mode", False) or projected._slides
                or not isinstance(loaded, (tuple, list, set, frozenset))):
            return {}
        pace = getattr(memory, "pace_uncertain", None)
        # Keep the order of solids: it can determine which collision is reported.
        # Include feedback as well as step. Geometry can change without motion.
        inputs = (
            scope, getattr(memory, "physical_epoch", None), getattr(memory, "step", None),
            projected.state, start_joints, scene, tuple(loaded), projected._holds,
            projected._grip_commands, projected._grip_readback, projected._uncertain_grips,
            measured_joints(host._last_obs), [pace(a) for a in ("left", "right")] if pace else None,
        )
        keys = {}
        try:
            prefix = (id(host), json.dumps(inputs, default=_numeric, allow_nan=False))
            for stage, i, segment in segments:
                prefix += ((stage, i, json.dumps(segment, default=_numeric, allow_nan=False)),)
                keys[stage, i] = prefix
        except (TypeError, ValueError, RecursionError):
            return {}  # Unknown extensions follow the original unshared path.
        return keys

    def lookup(self, host, keys):
        for key in keys.values():
            if key in self._failures:
                host._check_cancelled()
                self.hits += 1
                return deepcopy(self._failures[key])

    def remember(self, keys, report):
        stage = report.get("failed_stage", "route")
        key = keys.get((stage, report.get("failed_segment")))
        if key and report.get("predicted_reached") is False and not report.get("interrupted"):
            self._failures[key] = deepcopy(report)
