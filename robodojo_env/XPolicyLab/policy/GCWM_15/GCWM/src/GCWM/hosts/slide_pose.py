"""Track planar rotation without repeatedly rotating an axis-aligned enclosure."""

from dataclasses import dataclass, replace
from math import cos, radians, sin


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
    pose = prior_pose or SlidePose(tuple(box["size"]), box["margin"])
    pose = replace(pose, yaw_deg=pose.yaw_deg + float(yaw_deg))
    x, y, z = box["center"]
    center = [x + float(travel[0]), y + float(travel[1]), z]
    return dict(box, center=center, size=pose.world_size(), margin=pose.margin), pose
