"""Preflight and observation of supported translations with an empty hand."""

from dataclasses import dataclass

import numpy as np

from ..gripper import at_closed_stop, joint_gap_mm, measured_joints
from ..slide_observation import matches_stroke, observe_slide, slide_outcome
from . import robodojo_kinematics as kin
from .layout_geometry import shifted_scene
from .robodojo_scene import solids, uses_local_geometry, world_size
from .slide_contact import clear_retraction, withdrawing
from .slide_geometry import finger_gap, finger_gaps, long_contact_entry, sweep_issue
from .slide_pose import SlidePose, merge_pose, update_pose

_SUGGESTED_TRIAL_M = .020
_TRIAL_ADVICE = (f"Optional first trial: about {_SUGGESTED_TRIAL_M * 1000:g} mm if contact response is unknown. "
                 "Longer strokes are allowed.")
# Existing tolerance for a free-space approach that penetrates the proxy
# before its endpoint. Never used to limit travel from a contacted edge.
_APPROACH_OVERRUN_M = .022


class EdgeRequired(str):
    """The intended trial begins clear of the registered object."""


def _edge_gap(pose, fingers, box):
    # Only for estimating contact. All route collision checks retain the full margins.
    centers, half = fingers
    raw = centers[4:], half[4:] - kin._HAND_MARGIN
    return min(kin._box_gaps(pose, raw, frame, shape).min()
               for _, frame, shape in solids(box, padded=False))


def edge_routes(primitives, scene, contact, specs, start, spans):
    """Propose a short retreat followed by first contact and a separate trial."""
    arm, name = contact["arm"], contact["obstacle"]
    other = "right" if arm == "left" else "left"
    spec = specs[arm]
    if (name in getattr(primitives, "_slides", {}) or not specs[other].get("hold")
            or spec.get("path") != "line" or arm in getattr(primitives, "_uncertain_grips", {})
            or any(k in spec for k in ("_entry_refusal", "_approach_grasp", "grasp", "opening"))):
        return
    measured = measured_joints(primitives._last_obs)
    actual, target = spans[arm]
    if spec.get("gripper") or abs(target - actual) > .001:
        # Only for an alternative after a refused stroke. Repeating an already
        # attained end stop is a hold, even with commanded closing overtravel.
        # A clipped zero span or an inferred KEEP setpoint alone cannot prove it.
        previous = (getattr(primitives, "_grip_commands", None) or {}).get(arm)
        memory = getattr(primitives, "_scene_memory", None)
        if (not measured or previous != target
                or not ((target == 0 and at_closed_stop(actual)) or (target == 1 and abs(actual - 1) <= 1e-6))
                or (memory is not None and arm in memory.watched_arms())):
            return
        spec = dict(spec, gripper=0)
    pose = kin.fk(arm, start[arm])
    # A caller may spell out the current orientation. Keep those angles on
    # every proposed leg. A real wrist change requires a new approach plan.
    rotation = pose[:3, :3]
    requested, _ = kin.requested_orientation(rotation, spec.get("pitch"), spec.get("yaw"), spec.get("roll"))
    if kin.rotation_error(rotation, requested) > kin.IK_ROT_TOL_DEG:
        return
    origin = kin.tcp(pose)
    delta = np.subtract(spec["xyz"], origin)
    length = np.linalg.norm(delta[:2])
    if abs(delta[2]) > kin.IK_POS_TOL_M or length <= kin.IK_POS_TOL_M:
        return
    delta[2] = 0
    direction = delta / length
    box = scene["obstacles"][name]
    fingers = kin._hand_boxes(spans[arm], joint_feedback=measured)

    def leg(distance, dz, fraction):
        xyz = (origin + direction * distance + [0., 0., dz]).tolist()
        return {arm: dict(spec, xyz=xyz), other: dict(hold=True), "contact": dict(contact, start=fraction)}

    # At most two options. A lower edge is a separate, explicit candidate.
    for dz in (0., -kin._HAND_MARGIN):
        for along in np.arange(.0005, length - .001, .0005):
            trial = pose.copy()
            trial[:3, 3] += direction * along + [0., 0., dz]
            if _edge_gap(trial, fingers, box) <= 0:
                yield [leg(-.012, 0., 0.), leg(along, dz, .4), leg(min(length, along + .0095), dz, 0.)]
                break


def checked_edge(route, projected, scene, measured, requested):
    """Confirm the final FK poses still model an edge followed by forward travel."""
    arm = route[1]["contact"]["arm"]
    box = scene["obstacles"][route[1]["contact"]["obstacle"]]
    _, (q, span), (end, _) = projected
    pose = kin.fk(arm, q)
    gap = _edge_gap(pose, kin._hand_boxes((span, span), joint_feedback=measured), box)
    line = np.subtract(route[2][arm]["xyz"], route[1][arm]["xyz"])
    direction = line / np.linalg.norm(line)
    final = kin.tcp(kin.fk(arm, end))
    travel = (final - kin.tcp(pose)) @ direction
    return bool(-.0005 <= gap <= 0 and .001 <= travel <= .010
                and (final - requested) @ direction <= 1e-8)


def _head(obs):
    return ((obs.get("vision") or {}).get("cam_head") or {}).get("color")


def _tcp(arm, joints):
    return kin.tcp(kin.fk(arm, joints[arm]))


def _from_contact(arm, start, targets, span, box, measured):
    """Separate a free approach from the part that could actually push the object."""
    previous = start
    for i, target in enumerate(targets):
        delta = np.subtract(target[arm], previous[arm])
        # Bound finger travel between samples by the same contact tolerance.
        n = max(1, int(np.ceil(kin._REACH @ np.abs(delta) / kin.IK_POS_TOL_M)))
        for j in range(1, n + 1):
            q = previous[arm] + (j / n) * delta
            if finger_gap(arm, q, span, box, joint_feedback=measured) > kin.IK_POS_TOL_M:
                continue
            if j == n:
                return target, targets[i + 1:]
            contact = {a: previous[a] + (j / n) * np.subtract(target[a], previous[a]) for a in kin.ARMS}
            return contact, targets[i:]
        previous = target
    return previous, []


@dataclass
class Stroke:
    """One planned stroke. Only a real dispatch can change the episode's history."""

    name: str
    arm: str
    origin: np.ndarray
    center: np.ndarray
    delta: np.ndarray
    measured: bool
    status: str = "uncertain"
    pose: SlidePose | None = None
    observed_center: np.ndarray | None = None
    completed: bool = False
    advice: str | None = None
    projected: bool = False
    registered_xy: np.ndarray | None = None
    lite: bool = False
    approaching: bool = False

    @property
    def verified(self):
        return (self.completed and slide_outcome(self.status) == "confirmed"
                and self.observed_center is not None)

    def matches_box(self, box):
        return (self.verified
                and np.linalg.norm(self.observed_center - box["center"]) <= kin.IK_POS_TOL_M
                and matches_stroke(np.subtract(box["center"][:2], self.center), self.delta))

    @property
    def unanchored(self):
        # Completing a movement says nothing about the object's absolute pose.
        return self.completed and not self.verified and slide_outcome(self.status) != "contradicted"

    def at_endpoint(self, arm, tcp):
        return (self.arm == arm and
                np.linalg.norm(tcp[:2] - self.origin[:2] - self.delta) <= kin.IK_POS_TOL_M)

    def continuation_scene(self, scene):
        """Only project from an unchanged registry when the absolute pose is missing."""
        registered = self.center if self.registered_xy is None else self.registered_xy
        if self.unanchored and np.array_equal(registered, scene["obstacles"][self.name]["center"][:2]):
            return self.forecast(scene)
        return scene

    def forecast(self, scene):
        """Use the hypothesized end pose for collision checks on a private copy only."""
        xy = scene["obstacles"][self.name]["center"][:2]
        return shifted_scene(scene, self.name, self.center + self.delta - xy)[0]

    def live_issue(self, actual, target, spans, scene):
        # Either arm can lag its command. Check the interval from measured joints.
        position = _tcp(self.arm, actual)[:2]
        xy = scene["obstacles"][self.name]["center"][:2]
        if self.approaching and (position - self.origin[:2]) @ self.delta < 0.:
            actual, remaining = _from_contact(self.arm, actual, [target], spans[self.arm],
                                              scene["obstacles"][self.name], self.measured)
            if not remaining:
                return None
            position = _tcp(self.arm, actual)[:2]
        current, _ = shifted_scene(scene, self.name, self.center - xy + position - self.origin[:2])
        _, sweep = shifted_scene(current, self.name, _tcp(self.arm, target)[:2] - position,
                                  allow_departure=self.lite)
        if not sweep["clear"]:
            return _blocked(self.name, sweep)
        return sweep_issue(self.arm, current["obstacles"][self.name], actual, [target],
                           spans, current, joint_feedback=self.measured)

    def begin(self, primitives):
        # Record before dispatch. A lost reply must not permit a blind retry.
        if not hasattr(primitives, "_slides"):
            primitives._slides = {}
        primitives._slides[self.name] = self
        obs = primitives._last_obs
        head = _head(obs)
        # The simulator may reuse its buffers. Snapshot only the input to
        # the visual comparison, never store an image in episode history.
        joints = {k: np.array(v, copy=True) for k, v in obs["state"].items()
                  if k.endswith("_joint_state")}
        return (None if head is None else np.array(head, copy=True)), joints

    def finish(self, primitives, scene, result, snapshot):
        obs = primitives._last_obs
        box = scene["obstacles"][self.name]
        joints = obs["state"][f"{self.arm}_arm_joint_state"]
        self.delta = kin.tcp(kin.fk(self.arm, joints))[:2] - self.origin[:2]
        before, state = snapshot
        report = {"object": self.name, "status": "uncertain"}
        self.completed = bool(result.get("reached") and not result.get("blocked"))
        if self.completed and before is not None:
            view_box = dict(box, center=[*self.center, box["center"][2]], size=world_size(box).tolist())
            report.update(observe_slide(before, _head(obs), view_box, self.delta,
                                        states=(state, obs["state"])))
        self.status = report["status"]
        if "measured_xy" in report:
            travel = np.asarray(report.pop("measured_xy"))
            report["travel_mm"] = (travel * 1000).round(2).tolist()
            if slide_outcome(self.status) == "confirmed":
                updated, self.pose = update_pose(box, travel, report["yaw_deg"], self.pose)
                if self.registered_xy is None:
                    self.observed_center = np.array(updated["center"])
                    report["center"] = updated["center"]
                else:
                    # Relative flow after an unobserved stroke cannot anchor
                    # the old absolute center. Keep measured rotation only.
                    updated["center"] = box["center"]
                scene["obstacles"][self.name] = updated
                report["size"] = updated["size"]
        if not self.completed or slide_outcome(self.status) == "contradicted":
            report["next"] = self.recovery(primitives)
        result["slide"] = report
        return result

    def recovery(self, primitives=None):
        catalog = getattr(getattr(primitives, "_scene_memory", None), "catalog", None)
        if (slide_outcome(self.status) == "contradicted" or not self.completed
                or (catalog is not None and not catalog.lookup(self.name))):
            return "Back away and re-establish contact."
        return (f"Remeasure with robo.locate({self.name!r}) in two agreeing views, or back away "
                "and re-establish contact. A protect update alone cannot verify a slide.")

    def remeasure(self, scene, result):
        """Accept only a live, object-specific fit produced after this finished trial."""
        if (not self.completed or slide_outcome(self.status) == "contradicted" or self.pose is None
                or not result.get("found") or result.get("views", 0) < 2
                or result.get("geometry_error") or result.get("height_guess")):
            return
        box = scene["obstacles"].get(self.name)
        if box is None or result.get("center_xyz") is None:
            return
        xyz = np.asarray(result["center_xyz"], dtype=float)
        dims = np.array([result.get(k) for k in ("length_m", "width_m", "height_m")], dtype=float)
        heading = result.get("long_axis_deg")
        if (xyz.shape != (3,) or heading is None or not np.isfinite(heading)
                or not np.isfinite(xyz).all() or not np.isfinite(dims).all() or min(dims) <= 0):
            return
        # A locate fit has its own principal axes. Compare the same axes modulo
        # 180 degrees, including a box whose originally longer side was Y.
        size = np.asarray(self.pose.size)
        if size[1] > size[0]:
            dims = dims[[1, 0, 2]]
            heading -= 90.
        if (np.any(abs(dims - size) > np.maximum(.005, .10 * size))
                or abs(xyz[2] - box["center"][2]) > .005):
            return
        travel = xyz[:2] - self.center
        yaw = (heading - self.pose.yaw_deg + 90.) % 180. - 90.
        if not matches_stroke(travel, self.delta) or abs(yaw) > 5:
            self.status = "stalled" if np.linalg.norm(travel) < .003 else "drift"
            self.observed_center = None
            return
        if uses_local_geometry(box):
            # An observed principal axis only fixes heading modulo 180 degrees.
            # Apply the small correction, retaining component identity and offsets.
            box, self.pose = update_pose(box, (0., 0.), yaw, self.pose)
            placed = dict(box, size=np.maximum(size, dims).tolist())
        else:
            self.pose = SlidePose(tuple(np.maximum(size, dims)), self.pose.margin, heading)
            placed = dict(box, size=self.pose.world_size())
        self.observed_center = xyz.copy()
        self.status = "followed"
        scene["obstacles"][self.name] = dict(placed, center=xyz.tolist())


def observe_location(primitives, scene, result):
    """Called only on the host's live locate result, never a caller-supplied box."""
    label = result.get("text_prompt", "").strip().casefold()
    catalog = getattr(getattr(primitives, "_scene_memory", None), "catalog", None)
    if catalog is None:
        candidates = [s for name, s in primitives._slides.items() if name.casefold() == label]
    else:
        # SAM sees a visual label even for locate("O1"). Resolve identity here
        # only. Contact and continuation still require the exact obstacle key.
        oid = catalog.lookup(label)
        if not oid:
            return
        candidates = [s for name, s in primitives._slides.items()
                      if name in scene["obstacles"] and catalog.lookup(name) == oid]
    if len(candidates) == 1:
        stroke = candidates[0]
        previous = scene["obstacles"].get(stroke.name)
        stroke.remeasure(scene, result)
        current = scene["obstacles"].get(stroke.name)
        if current is not None and current != previous:
            return dict(name=stroke.name, **current)


def retain_extent(primitives, scene, name):
    """A registry edit may add clearance but cannot confirm motion or erase measured rotation."""
    prior = primitives._slides.get(name)
    if prior is not None:
        boxes = scene["obstacles"]
        boxes[name], prior.pose = merge_pose(boxes[name], prior.pose)


def _blocked(name, sweep):
    return f"Slide of {name!r} blocked by {', '.join(sweep['blockers'])}. Change the route."


def clear_departed(source, scene, contact, joints, spans):
    """A real separation ends the stroke. A new contact starts with a fresh trial."""
    history = getattr(source, "_slides", {})
    name, arm = contact["obstacle"], contact["arm"]
    previous = history.get(name)
    if previous is None or previous.arm != arm:
        return
    box = scene["obstacles"].get(name)
    if box is None or finger_gap(arm, joints[arm], spans[arm], box,
                                 joint_feedback=previous.measured) > kin.IK_POS_TOL_M:
        del history[name]


def layout_origin(scene, prior, segment, state, loads):
    """Use the same local start for a named contact shift as for an actual stroke."""
    contact = segment.get("contact") or {}
    arm = prior.arm
    if (contact.get("obstacle") != prior.name or contact.get("body") != "gripper"
            or contact.get("arm") != arm or arm in loads
            or "xyz" not in segment[arm] or segment[arm].get("grasp")):
        return scene
    tcp = kin.tcp(kin.fk(arm, state[f"{arm}_arm_joint_state"]))
    return prior.continuation_scene(scene) if prior.at_endpoint(arm, tcp) else scene


def prepare(primitives, source, scene, contact, specs, loads, start, targets, spans):
    """Identify Slide by its existing contact/KEEP contract, never by task or object name."""
    if not contact or contact.get("body") != "gripper":
        return None, None
    name, arm = contact["obstacle"], contact["arm"]
    spec = specs.get(arm, {})
    if ("xyz" not in spec or spec.get("grasp") or arm in loads
            or name not in scene["obstacles"]):
        return None, None
    # Repeating an already attained OPEN is physically the same stroke as KEEP.
    # Leave actual changes of jaw width to the existing grasp and release checks.
    actual, command = spans[arm]
    if spec.get("gripper") and abs(joint_gap_mm(actual) - joint_gap_mm(command)) > .1:
        return None, None
    layout = getattr(source, "slide_layout", None)
    if layout is not None:
        original, row = layout
        if not row or name != row["support"]:
            return None, None
        scene = original
    box = scene["obstacles"][name]
    center = np.asarray(box["center"][:2])
    prior = getattr(source, "_slides", {}).get(name)
    initial = _tcp(arm, start)
    requested = np.subtract(spec["xyz"], initial)
    delta = requested[:2]
    length = np.linalg.norm(delta)
    if length < 1e-6:
        return None, None
    at_endpoint = prior is not None and prior.at_endpoint(arm, initial)
    registered_xy = None
    if layout is None and at_endpoint:
        predicted = prior.continuation_scene(scene)
        if predicted is not scene:
            registered_xy = center
            scene = predicted
            box = scene["obstacles"][name]
            center = np.asarray(box["center"][:2])
    measured = measured_joints(primitives._last_obs)
    gaps = finger_gaps(arm, start[arm], spans[arm], box, joint_feedback=measured)
    gap = float(gaps.min())
    lite = getattr(getattr(primitives, "_scene_memory", None), "lite_mode", False) is True
    # Short steps back through the old box do not establish a new contact.
    same_edge = at_endpoint or (prior is not None and prior.arm == arm and gap <= kin.IK_POS_TOL_M)
    continuing = at_endpoint and prior.delta @ delta > 0
    # A predominantly vertical lift or descent remains an ordinary movement.
    # Small height changes during a horizontal stroke must still pass the checks.
    vertical = abs(requested[2])
    if vertical > kin.IK_POS_TOL_M and vertical >= length:
        return None, None
    approaching = vertical > kin.IK_POS_TOL_M and not same_edge and gap > kin.IK_POS_TOL_M
    if (not lite or layout is not None) and (approaching or (
            float(contact["start"]) > 0 and (not continuing or layout is not None))):
        if layout is not None or not long_contact_entry(
                arm, start, targets, spans[arm], box, _APPROACH_OVERRUN_M, joint_feedback=measured):
            return None, None
        if not lite and gap > kin.IK_POS_TOL_M:
            return None, EdgeRequired(f"Slide of {name!r}: fingers start clear and traverse the box. "
                                      "Approach the edge first, then slide with start=0.")
        # A late contact declaration cannot exempt an existing edge from the sweep.
    if (layout is None and prior is None and gap > kin.IK_POS_TOL_M
            and clear_retraction(arm, start, targets, spans, box, scene, joint_feedback=measured)):
        return None, None
    if layout is None and not continuing and withdrawing(
            arm, start, targets, spans[arm], box, joint_feedback=measured,
            prior=prior if same_edge else None):
        return None, None
    free_approach = lite and gap > kin.IK_POS_TOL_M and layout is None
    if free_approach:
        # Don't invent an obstacle translation while the fingers are clear.
        # The ordinary arm, jaw and static-scene sweep still covers the entire approach.
        start, targets = _from_contact(arm, start, targets, spans[arm], box, measured)
        if not targets:
            return None, None
        initial = _tcp(arm, start)
        delta = np.subtract(spec["xyz"][:2], initial[:2])
        length = np.linalg.norm(delta)
    if layout is not None:
        delta = np.asarray(row["shift_xy"])
        if not np.any(delta):
            return None, None
        sweep = row["sweep"]
        sweep["slide"] = True
    else:
        _, sweep = shifted_scene(scene, name, delta, allow_departure=lite)
    if not sweep["clear"]:
        return None, _blocked(name, sweep)
    if not lite and gap > kin.IK_POS_TOL_M:
        return None, EdgeRequired(f"Slide of {name!r}: finger envelope starts {gap * 1000:.2f} mm clear of the box. "
                      f"Guard gaps {gaps[0]*1000:.2f}/{gaps[1]*1000:.2f} mm. "
                      "If the margin blocks entry, preview a short retreat and re-approach the edge "
                      "with late contact. Confirm contact before a separate start=0 trial.")
    issue = sweep_issue(arm, box, start, targets, spans, scene, joint_feedback=measured,
                        delta_xy=delta if layout is not None else None)
    if issue:
        if layout is not None:
            sweep.update(clear=False, blockers=[issue.details["arm"] + "_" + issue.details["body"]])
        return None, issue
    if not lite and same_edge and not (prior.projected or prior.unanchored or prior.matches_box(box)):
        advice = prior.recovery(primitives)
        if not prior.completed:
            issue = "previous stroke incomplete or reply missing"
        elif prior.verified:
            issue = "registered box disagrees with observed travel"
        else:
            issue = prior.status
        return None, f"Slide of {name!r} not verified ({issue}). {advice}"
    if layout is not None:
        return None, None
    # A short trial can be useful on a new edge. Its length is not a motion limit.
    straight = continuing and prior.delta @ delta >= .98 * length * np.linalg.norm(prior.delta)
    advice = _TRIAL_ADVICE if not straight and length > _SUGGESTED_TRIAL_M else None
    motion = _tcp(arm, targets[-1]) - initial
    initial_rotation = kin.fk(arm, start[arm])[:3, :3]

    def level(q):
        pose = kin.fk(arm, q[arm])
        return (abs(kin.tcp(pose)[2] - initial[2]) <= kin.IK_POS_TOL_M and
                kin.rotation_error(initial_rotation, pose[:3, :3]) <= kin.IK_ROT_TOL_DEG)

    # A declared finger contact can also be a pivot or a retreat. Always
    # check the sweep, but infer planar travel only for a matching path.
    planar = np.linalg.norm(motion[:2] - delta) <= kin.IK_POS_TOL_M and all(map(level, targets))
    if not planar and not lite:
        return None, "Slide needs a level line with fixed wrist. Check the predicted endpoint."
    # A nearly tangential path may clip a corner even if the ideal shift clears it.
    current = scene
    previous = initial[:2]
    for q in targets:
        position = _tcp(arm, q)[:2]
        current, sweep = shifted_scene(current, name, position - previous, allow_departure=lite)
        if not sweep["clear"]:
            return None, _blocked(name, sweep)
        previous = position
    if not planar:
        return None, None
    pose = (prior.pose if prior is not None else None) or SlidePose(
        tuple(box["size"]), box["margin"], box.get("yaw_deg", 0.))
    return Stroke(name, arm, initial, center, motion[:2], measured, pose=pose,
                  advice=advice, registered_xy=registered_xy, lite=lite, approaching=free_approach), None
