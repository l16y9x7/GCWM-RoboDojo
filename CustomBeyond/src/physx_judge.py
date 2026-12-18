"""Translate native PhysX transforms, velocities and reported contacts to referee inputs."""

import math
from functools import lru_cache

import numpy as np
from env.scene_manager.contact_monitor import (
    acquire_contact_processing,
    release_contact_processing,
)
from omni.physx import get_physx_simulation_interface
from pxr import PhysicsSchemaTools

from forge import ORIGIN, ROOT, show_beacon
from judge import Judge


@lru_cache(maxsize=1024)
def labels(collider):
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    if path.startswith(ROOT + "/"):
        p = path[len(ROOT) + 1 :].split("/")
        return (p[0], p[-1])
    for i, s in enumerate(("left", "right")):
        if f"/robot{i}/" in path:
            for k in (0, 1):
                if f"/link{7 + k}/" in path + "/":
                    n = s + "_finger" + str(k)
                    return n, n
            return s + "_arm", s + "_arm"
    return None, None


def matrix(x, y, z, w):
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class PhysXJudge(Judge):
    def __init__(self, env):
        super().__init__(env.spec)
        self.env = env
        self.dt = env.dt
        self.shown = False
        self.reported = []
        self.dynamic = [n for n, obj in self.objects.items() if obj["dynamic"]]
        self.pos = {n: np.array(obj["position"]) for n, obj in self.objects.items()}
        self.rot = {
            n: matrix(*obj["quaternion"][1:], obj["quaternion"][0])
            for n, obj in self.objects.items()
        }
        self.vel = {}
        self.robot = {s + "_" + p for s in ("left", "right") for p in ("arm", "finger0", "finger1")}
        acquire_contact_processing()
        self.events_sub = get_physx_simulation_interface().subscribe_contact_report_events(
            self._on_contact
        )

    def _on_contact(self, headers, data):
        for h in headers:
            if h.num_contact_data <= 0:
                continue
            a, x = labels(h.collider0)
            b, y = labels(h.collider1)
            if not a:
                a, x = labels(h.actor0)
            if not b:
                b, y = labels(h.actor1)
            if a and b and a != b:
                self.reported.append((a, b, x, y))

    def bind(self):
        import omni.physics.tensors as tensors

        self.sim = tensors.create_simulation_view("numpy")
        self.views = {n: self.sim.create_rigid_body_view(ROOT + "/" + n) for n in self.dynamic}
        if not all(view.count == 1 for view in self.views.values()):
            raise RuntimeError("Missing dynamic object")
        self.sample()

    def before_step(self):
        self.reported.clear()

    def reveal(self):
        if not self.shown:
            show_beacon(self.env.stage)
            self.shown = True

    def sample(self):
        for n, view in self.views.items():
            pose = view.get_transforms()[0].astype(float)
            self.pos[n] = pose[:3] - ORIGIN
            self.rot[n] = matrix(*pose[3:])
            self.vel[n] = view.get_velocities()[0].astype(float)
            if not (np.isfinite(pose).all() and np.isfinite(self.vel[n]).all()):
                raise FloatingPointError(n)
        self.touch = set()
        self.geom_contacts = set()
        self.hand = set()
        for a, b, x, y in self.reported:
            self.touch.add((a, b))
            self.geom_contacts.add((x, y))
            if a in self.robot:
                self.hand.add(b)
            if b in self.robot:
                self.hand.add(a)

    def tick(self):
        if self.failure:
            return
        self.sample()
        self.elapsed += self.dt
        if self.task == "drawer_return":
            self.slide = self.pos["drawer"][1] - self.meta["center"][1]
            self.slide_vel = self.vel["drawer"][1]
        if self.task == "balance_probe":
            self.tilt = math.atan2(self.rot["scale"][0, 2], self.rot["scale"][2, 2])
        if self.task == "orbit_pick":
            self.spin = self.vel["rotor"][5]
        rm = self.env.robot_manager
        aims = []
        self.arm_speed = 0.0
        for r, key in zip(rm.robot_list, rm.robot_key):
            lo, hi = r.gripper_scale
            q = key.data.joint_pos[0].cpu().numpy()
            aims.append((float(q[r.gripper_joint_indices[0]]) - lo) / (hi - lo))
            self.arm_speed = max(self.arm_speed, float(key.data.joint_vel[0].abs().max()))
        self.left_opening, self.right_opening = aims
        self.finish_tick()

    def detach(self):
        self.events_sub = None
        self.views = {}
        self.sim = None
        self.env = None
        release_contact_processing()
