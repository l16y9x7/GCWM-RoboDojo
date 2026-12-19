"""Opt-in timing of already planned motions, independent of scene/task names."""

from __future__ import annotations

from itertools import chain

import numpy as np

from . import robodojo_kinematics as kin

# These choose interpolation density only. No move is refused by this module.
FREE = 1.0
CARRY = 0.55
CAUTIOUS = 0.35
CONTACT = 0.25
MIN_AIR_M = 0.06
MIN_LOAD_M = 0.03


def phase(arm, start, ways, *, spec, scene, contact, coupled, loads, opening, command,
          uncertain=False):
    """Check the entire untimed line, including its first pose, before reducing subdivision.

    No positive claim of object stability is made here. A load box is only an
    estimate. Changes of grasp, lift-off, roll and other coupled operations keep
    conservative timing even when the final waypoint has ample clearance.
    """
    if contact or spec.get("grasp") or spec.get("_approach_grasp"):
        return "contact", CONTACT
    if (coupled or uncertain or not ways or not 0 <= opening <= 1
            or spec.get("gripper") == 1 or spec.get("opening") is not None):
        return "guarded", CAUTIOUS
    payload = (scene or {}).get("payloads", {}).get(arm)
    if loads:
        # A projected grasp retains the expected contact span, whereas a
        # live squeeze retains the close setpoint.
        if (loads != {arm} or payload is None or command not in (0, opening)
                or not 0 < opening < 1 or spec.get("gripper", 0) != 0):
            return "guarded", CAUTIOUS
        axes = np.asarray(payload.get("axes", np.eye(3)))
        half = np.asarray(payload["size"]) / 2
    elif (payload is not None or opening < .95 or not .95 <= command <= 1
          or abs(opening - command) > .01):
        return "guarded", CAUTIOUS

    first = kin.fk(arm, start)
    if payload:
        # A long horizontal lever is liable to swing when driven at one end.
        # Reserve the faster carry option for grasps over the middle half of
        # the projected footprint. A vertical offset alone is not a lever.
        rot = first[:3, :3]
        reach = np.abs(rot @ axes) @ half
        if np.any(np.abs(rot @ payload["offset"])[:2] > .5 * reach[:2]):
            return "guarded", CAUTIOUS
    for pose in chain((first,), (kin.fk(arm, q) for q in ways)):
        tcp = kin.tcp(pose)
        if tcp[2] < kin.TABLE_Z + MIN_AIR_M:
            return "guarded", CAUTIOUS
        if payload is not None:
            rot = pose[:3, :3]
            bottom = (tcp[2] + rot[2] @ payload["offset"]
                      - np.abs(rot[2] @ axes) @ half - payload.get("margin", 0.))
            if (bottom < kin.TABLE_Z + MIN_LOAD_M
                    or kin.rotation_error(first[:3, :3], rot) > 5):
                return "guarded", CAUTIOUS
    return ("carry", CARRY) if payload is not None else ("free", FREE)
