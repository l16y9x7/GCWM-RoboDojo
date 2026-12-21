"""Track planar rotation without repeatedly rotating an axis-aligned enclosure."""

from dataclasses import dataclass, replace
from math import cos, radians, sin

from .robodojo_scene import box_axes, uses_local_geometry


@dataclass(frozen=True)
class SlidePose:
    """Full lengths in the frame of the first measurement and rotation since then."""

    size: tuple[float, float, float]
    margin: float
    yaw_deg: float = 0.

    def _project(self, x, y):
        angle = radians(self.yaw_deg)
        c, s = abs(cos(angle)), abs(sin(angle))
        return c * x + s * y, s * x + c * y

    def world_size(self):
        x, y, z = self.size
        return [*self._project(x, y), z]


def merge_pose(box, prior_pose):
    """Keep the measured centre and preserve the known extents on re-registration."""
    if prior_pose is None:
        return box, None
    if uses_local_geometry(box):
        # A local shape is registered in its own frame, never a measured world AABB.
        margin = max(box["margin"], prior_pose.margin)
        return dict(box, margin=margin), SlidePose(tuple(box["size"]), margin, box.get("yaw_deg", 0.))

    # Back-project only NEW extent beyond the current enclosure into the
    # original frame. Projecting the whole world box back would inflate each
    # registration, even with no change in the measurements.
    extra = [max(0., new - old) for new, old in zip(box["size"], prior_pose.world_size(), strict=True)]
    dx, dy = prior_pose._project(*extra[:2])
    x, y, z = prior_pose.size
    pose = replace(prior_pose, size=(x + dx, y + dy, z + extra[2]),
                   margin=max(box["margin"], prior_pose.margin))
    return dict(box, size=pose.world_size(), margin=pose.margin), pose


def update_pose(box, travel, yaw_deg, prior_pose=None):
    """Apply one observed translation and signed yaw increment to a protected part."""
    pose = prior_pose or SlidePose(tuple(box["size"]), box["margin"], box.get("yaw_deg", 0.))
    pose = replace(pose, yaw_deg=pose.yaw_deg + float(yaw_deg))
    x, y, z = box["center"]
    center = [x + float(travel[0]), y + float(travel[1]), z]
    if "axes" in box:
        axes = box_axes(dict(yaw_deg=yaw_deg)) @ box_axes(box)
        return dict(box, center=center, axes=axes.tolist(), margin=pose.margin), pose
    if "parts" in box or "yaw_deg" in box:
        return dict(box, center=center, yaw_deg=pose.yaw_deg, margin=pose.margin), pose
    return dict(box, center=center, size=pose.world_size(), margin=pose.margin), pose
