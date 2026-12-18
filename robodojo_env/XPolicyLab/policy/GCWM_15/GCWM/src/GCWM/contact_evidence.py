"""Tie visual evidence to the observed grasp and intended contacts."""

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .contact_identity import independently_visible
from .gripper import MAX_GAP_MM
from .hosts import robodojo_kinematics as kin


@dataclass
class ContactWitness:
    step: int
    epoch: tuple
    views: dict  # Each label keeps the camera geometry that supplied its pixel.
    marks: dict
    flat_support: bool = False
    # Opt in only while checking fresh marks. Never store predictions as evidence.
    guide: dict | None = None
    # The path actually checked, if known. A region check alone has no bound entry.
    path: object | None = None
    sources: dict | None = None

    def _matches(self, label, xyz, radius):
        """Distance from this sight line to an expected world point, allowing pixel rounding."""
        view = self.views[label]
        row, col, depth = view.project(np.asarray(xyz))
        if depth <= 0:
            return False
        if not (0 <= row < view.shape[0] and 0 <= col < view.shape[1]):
            return False
        # A 2 px marking allowance per coordinate, plus the point's spatial uncertainty.
        ray = view.rays(*self.marks[label])
        delta = np.subtract(xyz, view.pos)
        separation = np.linalg.norm(np.cross(delta, ray)) / np.linalg.norm(ray)
        allowed = radius + 2 * depth * np.hypot(1 / view.fx, 1 / view.fy)
        if self.guide is not None and self.guide.get("diagnose") and separation > allowed:
            miss = float(separation - allowed)
            if miss < self.guide.get("miss", float("inf")):
                self.guide.update(miss=miss, nearest=label, distance=float(separation),
                                  allowed=float(allowed), expected_rc=(float(row), float(col)))
        return separation <= allowed

    def entry_diagnosis(self, corridor):
        """Describe this comparison only. A predicted pixel never counts as a mark."""
        guide = self.guide
        cell = corridor.source_cell
        source = f"R{cell}" if cell is not None else "current plan"
        if "nearest" in guide:
            label = guide["nearest"]
            camera = (self.sources or {}).get(label, "that view")
            row, col = guide["expected_rc"]
            detail = (f"nearest {str(label)[:48]} ray {guide['distance'] * 1000:.2f} mm, "
                      f"allowed {guide['allowed'] * 1000:.2f} mm. "
                      f"Expected near ({row:.1f},{col:.1f}) in {camera}.")
        else:
            detail = "Entry outside the submitted views. Choose another view."
        xyz = ", ".join(f"{v:.4f}" for v in guide["entry"])
        return f"Entry from {source}: {detail} Target ({xyz}) m. Confirm a visible edge."

    def _hits_payload(self, label, centre, rotation, payload, grip_z):
        """For flat support, intersect the load box at or below the grip."""
        view = self.views[label]
        _, _, depth = view.project(centre)
        if depth <= 0:
            return False
        padding = payload["margin"] + 2 * depth * np.hypot(1 / view.fx, 1 / view.fy)
        half = np.asarray(payload["size"]) / 2 + padding
        start = (view.pos - centre) @ rotation
        direction = view.rays(*self.marks[label])
        ray = direction @ rotation
        active = np.abs(ray) > 1e-12
        if np.any(np.abs(start[~active]) > half[~active]):
            return False
        low = (-half[active] - start[active]) / ray[active]
        high = (half[active] - start[active]) / ray[active]
        enter = np.minimum(low, high).max(initial=0.)
        leave = np.maximum(low, high).min()
        # A conservative load box can enclose its own camera. Rays that only
        # clip the box above the fingers say nothing about support below it.
        lowest = view.pos[2] + min(direction[2] * enter, direction[2] * leave)
        return enter <= leave and lowest <= grip_z + padding

    def _same_support(self, a, b, regions):
        """Do two different views plausibly mark the very same point on this load?"""
        va, vb = self.views[a], self.views[b]
        if va is vb:
            return False  # Already checked in image coordinates.
        ra, rb = va.rays(*self.marks[a]), vb.rays(*self.marks[b])
        depths, _, rank, _ = np.linalg.lstsq(np.column_stack([ra, -rb]), vb.pos - va.pos, rcond=None)
        if rank < 2:
            return self._matches(a, vb.pos + rb, 0.)
        if min(depths) <= 0:
            return False
        point = (va.pos + depths[0] * ra + vb.pos + depths[1] * rb) / 2
        return (any(np.linalg.norm(point - centre) <= radius for centre, radius in regions)
                and self._matches(a, point, 0.) and self._matches(b, point, 0.))

    def check_named(self, labels, entries):
        """Match every required mark to its own fixed entrance in its submitted view."""
        if len(labels) != len(entries):
            return "Remeasure all registered entrances before checking contact"
        for label, (point, radius) in zip(labels, entries, strict=True):
            if not self._matches(label, point, radius):
                if self.guide is not None:
                    self.guide.update(entry=point, label=label)
                return f"Mark the visible entrance for {label} in its selected image"
        return None

    def check_entries(self, corridor, labels, reference=None, *, seat=None, wrist=None):
        """Bind named marks individually. A direct stroke has a single entry."""
        entries = corridor.entrances if corridor.step == self.step else None
        if labels and reference is not None and (not entries or len(entries) < len(labels)):
            # A new path or an extra label may precede its first measured preview.
            # Check every known entrance now. Dispatch checks the complete set again.
            if reference.same_step(self.step) or reference.same_target(
                    corridor.request.entry, corridor.request.tolerance):
                known = reference.entrances(labels, self.step)
                if known:
                    return self.check_named(tuple(known), tuple(known.values()))
        if not entries:
            entries = [(corridor.request.entry, corridor.request.tolerance)]
            if labels:
                labels = labels[:1]  # Only the reference is known before measurement.
        if labels:
            return self.check_named(labels, entries)
        if not any(self._matches(label, *entries[0]) for label in self.marks):
            if self.guide is not None:
                self.guide["entry"] = entries[0][0]
            if seat and corridor.measured is None and seat.same_guide(corridor.request, wrist):
                return seat.local_issue(self, wrist)
            return "Mark the original entrance of the requested stroke. A distant stop alone cannot verify it"
        return None

    def check_region(self, wrist, anchors, payload, *, required=()):
        """Before a target exists, check proximity only. Recheck the entry before dispatch."""
        if self.flat_support:
            # A clear support needs multiple visible edges. A single plausible mark
            # cannot vouch for the rest of the footprint.
            required = self.marks
        # Each finger is at most half a full span from the grip centre.
        regions = [(point, MAX_GAP_MM / 2000) for point in anchors]
        if payload:
            tcp_rotation = kin.rot_from_quat(wrist.eef_quat)
            centre = wrist.tcp_pos + tcp_rotation @ payload["offset"]
            # The offset is in TCP coordinates even when the box axes differ.
            box_rotation = tcp_rotation @ payload["axes"] if "axes" in payload else tcp_rotation
            regions.append((centre, np.linalg.norm(payload["size"]) / 2 + payload["margin"]))

        def near(label):
            # The bounding sphere of a long load can fill the entire wrist image.
            if self.flat_support and payload:
                return (any(self._matches(label, *region) for region in regions[:-1])
                        or self._hits_payload(label, centre, box_rotation, payload, wrist.tcp_pos[2]))
            return any(self._matches(label, *region) for region in regions)

        for label in required:
            if not near(label):
                return f"Mark the support for {label} near the working hand, tip or payload"
        if self.flat_support and any(self._same_support(a, b, regions)
                                     for a, b in combinations(self.marks, 2)):
            return "Mark separate support edges. Two views of one contact count only once"
        if not required and not any(near(label) for label in self.marks):
            return "No marked contact near the working hand, registered tip or payload"
        return None


@dataclass
class SeatedContacts:
    """Static entrances and the rigid tips used for the completed stroke."""

    labels: tuple
    entries: tuple
    axis: np.ndarray
    tolerance: float
    tcp: np.ndarray
    opening: float
    local_tips: np.ndarray
    registered: bool
    needs_tip: bool = False
    guide_rotation: np.ndarray | None = None

    @property
    def reference_tip(self):
        return self.local_tips[0]

    def at_fingertips(self):
        """All measured contacts must fit the closed pad ends, not a projecting load."""
        reach = kin.TIP_OFFSET - kin.TCP_OFFSET
        distances = np.linalg.norm(self.local_tips - [reach, 0., 0.], axis=1)
        return bool(np.all(distances <= min(reach, self.tolerance + kin.IK_POS_TOL_M)))

    @classmethod
    def capture(cls, labels, path, before, after, measurements, *, registered):
        if measurements is None:
            # A direct stroke has an explicit entrance and one TCP-relative tip.
            entries = ((tuple(path.entry), path.tolerance),)
            local = path.local_tip[None, :].copy()
        else:
            entries = tuple((tuple(m["surface_xyz"]), m["position_errors_m"][1])
                            for m in measurements)
            tips = np.array([m["tip_xyz"] for m in measurements])
            local = (tips - before.tcp_pos) @ kin.rot_from_quat(before.eef_quat)
        seat = cls(labels, entries, path.axis.copy(), path.tolerance, np.array(after.tcp_pos),
                   after.gripper, local, registered)
        if measurements is None and not labels and not registered:
            # A directly specified tip may travel beyond the entrance. Only use
            # local support once the entire grasp-to-tip span has passed it.
            rotation = kin.rot_from_quat(after.eef_quat)
            travel = (seat.tcp - path.entry) @ seat.axis
            lead = (rotation @ seat.reference_tip) @ seat.axis
            margin = 2 * path.tolerance
            if lead > margin and travel > max(lead, kin.TIP_OFFSET - kin.TCP_OFFSET) + margin:
                seat.guide_rotation = kin.rot_from_quat(before.eef_quat)
                if not seat.at_guide(after):
                    seat.guide_rotation = None
        return seat

    def same_guide(self, path, wrist):
        # A later stroke may increase the target depth, not redefine the fit.
        if (self.guide_rotation is None or self.tolerance != path.tolerance
                or not np.allclose(self.entries[0][0], path.entry, rtol=0, atol=1e-6)
                or not np.allclose(self.axis, path.axis, rtol=0, atol=1e-6)):
            return False
        if np.allclose(self.reference_tip, path.local_tip, rtol=0, atol=1e-6):
            return True
        # Repeating the identical world offset after small wrist tracking error
        # can change its local representation. Never accept a new offset by proximity.
        current = kin.rot_from_quat(wrist.eef_quat)
        return (np.linalg.norm(path.local_tip - self.reference_tip) <= self.tolerance
                and np.allclose(current @ path.local_tip, self.guide_rotation @ self.reference_tip,
                                rtol=0, atol=1e-6))

    def at_guide(self, wrist):
        return (self.guide_rotation is not None and not self.needs_tip
                and abs(self.opening - wrist.gripper) <= .03
                and kin.rotation_error(self.guide_rotation, kin.rot_from_quat(wrist.eef_quat))
                <= kin.IK_ROT_TOL_DEG and not self.pose_issue(wrist, None))

    def local_issue(self, witness, wrist):
        """Two separate visible contacts on the verified section of the same guide."""
        if not self.at_guide(wrist):
            return "Mark the original entrance. The last confirmed contact is no longer valid here"
        entry = np.asarray(self.entries[0][0])
        tip = wrist.tcp_pos + kin.rot_from_quat(wrist.eef_quat) @ self.reference_tip
        front = entry + self.axis * ((tip - entry) @ self.axis)
        support = entry + self.axis * ((wrist.tcp_pos - entry) @ self.axis)
        # Require unambiguous, independently marked contacts in ONE image.
        # Two cameras showing a single point cannot certify a second support.
        for a, b in combinations(witness.marks, 2):
            if witness.views[a] is not witness.views[b] or a.strip().casefold() == b.strip().casefold():
                continue
            if np.max(np.abs(np.subtract(witness.marks[a], witness.marks[b]))) <= 4:
                continue
            ends = [(witness._matches(key, front, self.tolerance),
                     witness._matches(key, support, self.tolerance)) for key in (a, b)]
            if set(ends) == {(True, False), (False, True)}:
                return None
        if witness.guide is not None:
            witness.guide.update(front=front, support=support)
        return ("Mark the original entrance, or in one current image mark both the leading contact "
                "and a separate support along the same axis at the grip. A stop alone is insufficient")

    def check(self, witness, labels, wrist, registration):
        if labels != self.labels:
            return "Check all registered supports against the completed insertion"
        if labels:
            issue = witness.check_named(labels, self.entries)
            if issue:
                return issue
        elif not any(witness._matches(label, *self.entries[0]) for label in witness.marks):
            if witness.guide is not None:
                witness.guide["entry"] = self.entries[0][0]
            if registration is not None or self.guide_rotation is None:
                return "Mark the original entrance for the seated tip. A stop alone cannot verify it"
            issue = self.local_issue(witness, wrist)
            if issue:
                return issue

        issue = self.pose_issue(wrist, registration)
        if not issue:
            self.needs_tip = False
        return issue

    def pose_issue(self, wrist, registration):
        """Check the grasp separately from the current image's entrance evidence."""
        if np.linalg.norm(wrist.tcp_pos - self.tcp) > self.tolerance:
            return "Working hand left the seated position. Recheck insertion before release"
        # A partial opening ends the grip registration. Retain its last known geometry
        # throughout staged release, including when the observer changes pose.
        local = self.local_tips
        axial_error = 0.
        if registration is None:
            if self.needs_tip or (self.registered and wrist.gripper <= self.opening):
                return "Remeasure the held tip before release"
        else:
            if registration.recheck:
                return "Remeasure the held tip before release"
            shift = registration.local - self.reference_tip
            displacement = np.linalg.norm(shift)
            if displacement > self.tolerance:
                return "Held tip shifted relative to the grasp. Recheck seating before release"
            # An unchanged landmark reproduces the accepted stroke. A new fit must
            # still put each tip inside its entrance across its axial error interval.
            if displacement > 1e-6:
                axial_error = registration.axial_error_m
            local = local + shift
        tips = local @ kin.rot_from_quat(wrist.eef_quat).T + wrist.tcp_pos
        for index, (tip, (entry, _)) in enumerate(zip(tips, self.entries, strict=True)):
            delta = tip - entry
            depth = delta @ self.axis
            if depth <= 0 or np.linalg.norm(delta - depth * self.axis) > self.tolerance:
                name = self.labels[index] if self.labels else "tip"
                return f"Recheck seating of {name} at its entrance before release"
            if depth <= axial_error:
                return ("Tip depth is within measurement uncertainty. "
                        "Remeasure the tip from better separated views before release")
        return None


@dataclass
class _Pair:
    """First reliable registration of one mating feature in a rigid grasp."""

    step: int
    axis: np.ndarray
    local_tip: np.ndarray
    tip_source: dict
    marks: dict
    endpoint: dict


@dataclass
class ContactReference:
    """Retain each label's own grasp coordinates and first marks in the latest image."""

    entry: np.ndarray
    pairs: dict[int | str, _Pair]

    def _keys(self, labels, count=None):
        # The same leading point can start unlabeled and later gain companion pairs.
        if labels:
            return (0, *labels[1:])
        return self.pairs.keys() if count is None else range(count)

    @classmethod
    def capture(cls, wrist, entry, axis, measurements, labels=()):
        result = cls(entry.copy(), {})
        result.remember(measurements, wrist=wrist, axis=axis, labels=labels)
        return result

    def same_target(self, entry, tolerance):
        return np.linalg.norm(self.entry - entry) <= tolerance

    def entrances(self, labels, step):
        known = {}
        for label, key in zip(labels, self._keys(labels), strict=True):
            pair = self.pairs.get(key)
            if pair:
                m = pair.endpoint if pair.endpoint["step"] == step else pair.marks
                known[label] = (m["surface_xyz"], m["position_errors_m"][1])
        return known

    def same_step(self, step, labels=()):
        """These marks can contradict a repeat, never corroborate it."""
        if self.pairs[0].endpoint["step"] != step:
            return None
        return [self.pairs[k].endpoint if k in self.pairs else None for k in self._keys(labels)]

    def sources(self, wrist, entry, axis, tolerance, step, labels=()):
        prior = self.at(wrist, entry, axis, tolerance, step, labels)
        repeated = self.same_step(step, labels) if self.same_target(entry, tolerance) else None
        return prior, repeated

    def remember(self, measurements, *, wrist=None, axis=None, labels=(), entry=None,
                 tolerance=None):
        retarget = entry is not None and not self.same_target(entry, tolerance)
        if retarget:
            self.entry = entry.copy()
        step = measurements[0]["step"]
        for key, marks in zip(self._keys(labels, len(measurements)), measurements, strict=True):
            pair = self.pairs.get(key)
            if pair is None or retarget:
                snapshot = dict(deepcopy(marks), step=step)
                rotation = kin.rot_from_quat(wrist.eef_quat)
                if pair is None:
                    local = (marks["tip_xyz"] - np.asarray(wrist.tcp_pos)) @ rotation
                    source = snapshot
                else:
                    # Update only the fixed entrance. A small accepted edit must not move
                    # the carried landmark or widen its error budget on subsequent checks.
                    local, source = pair.local_tip, pair.tip_source
                    snapshot["tip_xyz"] = rotation @ local + wrist.tcp_pos
                    for field in ("position_errors_m", "lateral_errors_m"):
                        if field in source and field in snapshot:
                            snapshot[field] = [source[field][0], snapshot[field][1]]
                    if "lateral_errors_m" in snapshot:
                        snapshot["lateral_error_m"] = sum(snapshot["lateral_errors_m"])
                self.pairs[key] = _Pair(step, axis.copy(), local, source, snapshot, snapshot)
            elif step > pair.endpoint["step"]:
                pair.endpoint = dict(deepcopy(marks), step=step)

    def at(self, wrist, entry, axis, tolerance, step, labels=()):
        same_target = self.same_target(entry, tolerance)
        if same_target and step <= self.pairs[0].step:
            return None
        rotation = kin.rot_from_quat(wrist.eef_quat)
        previous = []
        for key in self._keys(labels):
            pair = self.pairs.get(key)
            if pair is None or not independently_visible(pair.tip_source):
                previous.append(None)
                continue
            tip = rotation @ pair.local_tip + wrist.tcp_pos
            if not same_target:
                # A rigid tip stays with the hand. Its old entrance says nothing about a new target.
                previous.append(dict(pair.tip_source, tip_xyz=tip, tip_only=True))
            elif step <= pair.step:
                previous.append(None)
            else:
                previous.append(dict(pair.marks, tip_xyz=tip,
                                     conflict_only=not np.allclose(pair.axis, axis)))
        return previous
