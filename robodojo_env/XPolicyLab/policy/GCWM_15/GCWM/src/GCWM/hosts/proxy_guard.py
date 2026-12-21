"""Check edits to a blocked object's outer extent against the original sweep."""

from dataclasses import dataclass, field

import numpy as np

from .robodojo_scene import uses_local_geometry, world_size


def _bounds(box):
    center = np.asarray(box["center"])
    half = world_size(box) * .5
    return center - half, center + half


def _owner(memory, name):
    return (memory.lookup(name, part=True) if memory is not None else None) or name.partition("/")[0]


@dataclass
class BlockedBounds:
    """Per episode. A refused path is evidence about a box, not about a missing margin."""

    blocked: dict = field(default_factory=dict)

    def _active_extents(self, scene, memory):
        # A corrected dormant box has no effect on the planner. Ignore numerical
        # noise from rebuilding the same intersection in centre/size form.
        active = self.compare(scene, memory).get("_prior_bounds", {})
        return {(arm, name): tuple(np.round(np.concatenate(_bounds(box)), 12))
                for arm, boxes in active.items() for name, box in boxes.items()}

    def record(self, tool, args, result, scene, memory):
        """Report a changed planning extent when a new sight corrects blocked bounds."""
        if tool == "locate":
            if self.blocked and result.get("found"):
                previous = self._active_extents(scene, memory)
                self._observe(args.get("text_prompt"), result, memory)
                return previous != self._active_extents(scene, memory)
            return
        if not self.blocked and not result.get("collision") and not result.get("routes"):
            return
        if result.get("steps_used"):
            # Moving the observation hand alone does not resolve a disputed fit.
            for arm, name in list(self.blocked):
                spec = args.get(arm) or {}
                if (args.get("arm") in (arm, "both") or "xyz" in spec or spec.get("gripper")
                        or "opening" in spec):
                    self.blocked.pop((arm, name))
            return
        # A hypothetical placement or transfer is not the current geometry.
        if args.get("layout") is not None or tool == "preview_transport":
            return
        for reply in result.get("routes", [result]):
            hit = reply.get("collision") or {}
            arm, name = hit.get("arm"), hit.get("obstacle")
            box = scene["obstacles"].get(name)
            if box and uses_local_geometry(box):
                # An outer bound is not evidence of solid material in an
                # opening or at the empty corners of a rotated component.
                continue
            if (arm in ("left", "right") and box and not box.get("memory_guard")
                    and not hit.get("requires_remeasurement")):
                old = dict(center=tuple(box["center"]), size=tuple(world_size(box)), margin=0.)
                self.blocked.setdefault((arm, name), (old, frozenset(scene["obstacles"])))

    def _observe(self, label, sight, memory):
        if (not label or not sight.get("found") or (sight.get("views") or 0) < 2
                or sight.get("geometry_error") or sight.get("height_guess")):
            return
        size = [sight.get(k) for k in ("length_m", "width_m", "height_m")]
        if not all(isinstance(v, (float, int)) and np.isfinite(v) and v > 0 for v in size):
            return
        center = np.asarray(sight.get("center_xyz"), dtype=float)
        heading = sight.get("long_axis_deg")
        if (center.shape != (3,) or not np.isfinite(center).all()
                or not isinstance(heading, (int, float)) or not np.isfinite(heading)):
            return
        heading = np.radians(heading)
        c, s = abs(np.cos(heading)), abs(np.sin(heading))
        x, y, z = size
        extent = np.array([x * c + y * s, x * s + y * c, z])
        for key, (box, known) in list(self.blocked.items()):
            if _owner(memory, key[1]) != _owner(memory, label):
                continue
            # A multi-view fit can constrain the outside of a parent, never fill
            # a hole deliberately represented by separate parts.
            lo, hi = _bounds(box)
            low = np.maximum(lo, center - extent / 2)
            high = np.minimum(hi, center + extent / 2)
            if np.all(high > low):
                measured = dict(center=(low + high) / 2, size=high - low, margin=0.)
                self.blocked[key] = measured, known
            else:
                self.blocked.pop(key)

    def compare(self, scene, memory):
        """Keep a second hypothesis only for lost outer bounds, not valid partitions."""
        if not self.blocked:
            return scene
        boxes = scene["obstacles"]
        prior = {}
        for (arm, name), (old, known) in self.blocked.items():
            if name in boxes and (uses_local_geometry(boxes[name])
                                  or np.all(world_size(boxes[name]) >= np.asarray(old["size"]) - 1e-6)):
                continue
            owner = _owner(memory, name)
            low, high = _bounds(old)
            parts = []
            for part, box in boxes.items():
                if box.get("memory_guard"):
                    continue
                lo, hi = _bounds(box)
                if not np.all(np.minimum(hi, high) > np.maximum(lo, low) + 1e-6):
                    continue
                if part != name and part in known:
                    # A neighbouring object that was already there isn't a replacement.
                    continue
                if (_owner(memory, part) == owner or
                        (name not in boxes and np.all(lo >= low - 1e-6) and np.all(hi <= high + 1e-6))):
                    if uses_local_geometry(box):
                        parts.clear()  # A refined replacement cannot be checked as a solid envelope.
                        break
                    parts.append((lo, hi))
            if not parts:
                continue  # Explicit removal. Retain history in case of re-registration.
            lo, hi = zip(*parts)
            span = np.max(hi, axis=0) - np.min(lo, axis=0)
            if np.any(span < np.asarray(old["size"]) - 1e-6):
                prior.setdefault(arm, {})[name] = old
        return dict(scene, _prior_bounds=prior) if prior else scene
