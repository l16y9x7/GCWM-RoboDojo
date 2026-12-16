"""Evidence for a fit, distinct from contact visibility and actuator arrival."""

from dataclasses import dataclass

import numpy as np

from .gripper import joint_gap_mm
from .hosts import robodojo_kinematics as kin


def changed_plan(old, new, *, measured):
    # Same precision as InsertionPath.same_geometry. The first visual refinement
    # is allowed; callers only report a *replacement* of an accepted estimate.
    names = {"entry": "target", "axis": "direction", "local_tip": "tip_offset",
             "depth": "depth", "tolerance": "tolerance"}
    fields = [name for key, name in names.items()
              if not np.allclose(getattr(old, key), getattr(new, key), atol=1e-6, rtol=0)]
    depth = (f"depth {1000 * old.depth:g} to {1000 * new.depth:g} mm" if "depth" in fields
             else f"current depth {1000 * new.depth:g} mm")
    if measured:
        fields.append("measured contacts")
    change = depth if fields == ["depth"] else f"{', '.join(fields)} ({depth})"
    return (f"Insert evidence expired. Changed {change}. "
            "Preview the final plan first, then contact_check, then insert with the same arguments")


def _tip_geometry(wrist, seated, corridor):
    """A rigid-grasp estimate, never a measurement of the released load."""
    if seated:
        entries = np.asarray([p for p, _ in seated.entries])
        tips, axis, tolerance = seated.local_tips, seated.axis, seated.tolerance
    elif corridor:
        path = corridor.measured or corridor.request
        entries, tips, axis, tolerance = path.entry, path.local_tip[None], path.axis, path.tolerance
    else:
        return {}, False
    delta = wrist.tcp_pos + tips @ kin.rot_from_quat(wrist.eef_quat).T - entries
    depths = delta @ axis
    lateral = np.linalg.norm(delta - depths[:, None] * axis, axis=1).max()
    estimate = dict(tip_source="rigid_grasp_estimate",
                    min_tip_depth_mm=round(float(depths.min()) * 1000, 2),
                    max_lateral_mm=round(float(lateral) * 1000, 2))
    suspect = depths.min() <= 0 or lateral > tolerance
    # A later exploratory preview cannot redefine a completed stroke's target.
    if corridor and not seated:
        estimate["requested_depth_mm"] = round(float(path.depth) * 1000, 2)
        suspect = suspect or depths.min() + tolerance < path.depth
    return estimate, bool(suspect)


_RADIUS = 5


def _shift(template, image, before, after):
    """Find a distinctive RGB feature and corroborate its new mark independently."""
    try:
        import cv2
    except ImportError:
        return None
    search = 16
    r = _RADIUS + search
    y, x = before
    if y < r or x < r or y + r >= image.shape[0] or x + r >= image.shape[1]:
        return None
    region = image[y-r:y+r+1, x-r:x+r+1]
    try:
        scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    except cv2.error:
        return None
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    offset = np.array([i, j]) - search
    peak = scores[i, j]
    scores[max(i-2, 0):i+3, max(j-2, 0):j+3] = 0
    if (peak < .85 or peak - scores.max() < .08 or np.max(np.abs(offset)) >= search
            or np.linalg.norm(before + offset - after) > 2):
        return None
    return offset


@dataclass
class SeatProbe:
    """Keep just two disjoint RGB patches from a delivered pre-unloading view."""
    step: int
    wrist: object
    measured: bool
    camera: str
    pose: np.ndarray
    points: np.ndarray
    templates: tuple

    @classmethod
    def capture(cls, witness, wrist, sources, images, measured):
        if "load" not in sources or sources["load"] != sources.get("support"):
            return None
        camera = sources["load"]
        points = np.rint([witness.marks[key] for key in ("load", "support")]).astype(int)
        image = images[camera]
        r = _RADIUS
        if (image.ndim != 3 or np.max(np.abs(points[0] - points[1])) <= 2*r
                or np.any(points < r) or np.any(points + r >= image.shape[:2])):
            return None
        patches = tuple(image[y-r:y+r+1, x-r:x+r+1, :3].copy() for y, x in points)
        if any(np.max(patch.std(axis=(0, 1))) < 8 for patch in patches):
            return None
        return cls(witness.step, wrist, measured, camera, witness.views["load"].pose.copy(), points, patches)

    def relative_motion(self, now, images):
        if (now is None or now.step <= self.step or self.camera != now.camera
                or now.wrist.gripper <= self.wrist.gripper + .03
                or not np.allclose(self.pose, now.pose, atol=1e-6, rtol=0)
                or np.linalg.norm(np.subtract(now.wrist.tcp_pos, self.wrist.tcp_pos)) > kin.IK_POS_TOL_M
                or kin.rotation_error(kin.rot_from_quat(self.wrist.eef_quat),
                                      kin.rot_from_quat(now.wrist.eef_quat)) > kin.IK_ROT_TOL_DEG):
            return None
        load, support = (_shift(patch, images[self.camera][:, :, :3], start, end)
                         for patch, start, end in zip(self.templates, self.points, now.points, strict=True))
        if load is None or support is None or np.linalg.norm(support) > 1:
            return None
        return round(float(np.linalg.norm(load - support)), 2)


def review_seat(witness, wrist, sources, images, seated, corridor, previous, *,
                measured, anchors, payload):
    probe = SeatProbe.capture(witness, wrist, sources, images, measured)
    # Optional extra marks must themselves be near the fit. A third, valid
    # entrance mark does not make unrelated background patches informative.
    if probe:
        if seated:
            anchors = list(anchors) + [point for point, _ in seated.entries]
        elif corridor:
            anchors = [*anchors, corridor.request.entry]
        if witness.check_region(wrist, anchors, payload, required=("load", "support")):
            probe = None
    estimate, suspect = _tip_geometry(wrist, seated, corridor)
    result = dict(status="uncertain", reason="Visible contact alone cannot establish support.",
                  next="Check seat depth. If unclear, mark 'load' and 'support' features in one fixed "
                       "view before and after easing the grip in place.", **estimate)
    if previous:
        drift = previous.relative_motion(probe, images)
        if drift is not None:
            result.update(relative_shift_px=drift, camera=previous.camera, from_step=previous.step)
            if drift > 4:
                result.update(status="contradicted", reason="Load shifted relative to the support.",
                              next="Stop opening. Check alignment and settle the load before a fresh observation.")
            elif (drift <= 1 and not suspect and previous.measured and measured
                  and joint_gap_mm(previous.wrist.gripper) > 1):
                result.update(status="confirmed", reason="Stable relative contact in this view during unloading.",
                              next="Keep the wrist still and check the final pose after release.")
            else:
                result.update(reason="Stable support remains unresolved after partial opening.",
                              next="Inspect depth and load pose from a clear view before further opening.")
    if suspect and result["status"] == "uncertain":
        result.update(reason="Tip estimate is short of the requested fit or outside tolerance.",
                      next="Verify the actual tip and entry before opening. Re-align if needed.")
    return result, probe
