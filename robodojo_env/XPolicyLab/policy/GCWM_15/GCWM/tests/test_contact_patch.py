"""A tiled surface can be one contact patch without making the entire object free."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_tools as tools
from GCWM.hosts.layout_geometry import world_payload
from GCWM.hosts.robodojo_scene import update_scene
from .test_robodojo_motion import _Primitives, _SimArms

REST = {a: np.zeros(6) for a in kin.ARMS}
CLOSED = dict.fromkeys(kin.ARMS, (0., 0.))


def check(scene, contact, *, spans=CLOSED, binding=None, lite=True, end=None):
    if end is None:
        # A stationary load can clear padding independently of contact.
        end = dict(REST)
        for side in scene["payloads"]:
            end[side] = np.array([0., .001, 0., 0., 0., 0.])
    return kin.pair_path_issue(REST, end, spans, scene=scene, contact=contact,
                               lite_mode=lite, contact_binding=binding)


def support(side="left", *, spacing=.024, separation=.002, yaw=0., ledge=0., start=REST):
    pose = kin.fk(side, start[side])
    tcp = kin.tcp(pose)
    center = tcp + .14 * pose[:3, 0]
    held = world_payload(center, [.09, .085, .020], .002, tcp, pose[:3, :3])
    scene = update_scene({}, "payload", arm=side, **held)
    tiles = [dict(center=[i * spacing, 0, ledge if i == 1 else 0],
                  size=[.024, .050, .016]) for i in (-1, 0, 1)]
    update_scene(scene, "protect", name="workpiece", center=center - [0, 0, .018 + separation],
                 yaw_deg=yaw, parts=tiles, size=[.12, .06, .04], margin=.002)
    return scene, dict(arm=side, body="payload", obstacle="workpiece", start=0.)


@pytest.mark.parametrize("side,yaw", [("left", 45.), ("right", -60.)])
def test_same_plane_padding_survives_bound_sweeps_and_reordering(side, yaw):
    scene, contact = support(side, yaw=yaw)
    for _ in range(2):
        binding = {}
        assert check(scene, contact, binding=binding) is None
        assert binding == {"part": 0} and "part" not in contact
        assert check(scene, contact, binding=binding) is None
        assert check(scene, dict(contact, part=0), binding=binding).details["part"] == 1
        assert check(scene, contact, lite=False).details["part"] == 1
        scene["obstacles"]["workpiece"]["parts"].reverse()


@pytest.mark.parametrize("options", [dict(spacing=.025), dict(ledge=.001), dict(separation=-.001)])
def test_patch_does_not_bridge_a_slot_step_or_physical_penetration(options):
    scene, contact = support(**options)
    assert check(scene, contact).details["part"] == (2 if "ledge" in options else 1)


def test_patch_respects_contact_identity_window_and_other_obstacles():
    scene, contact = support()
    for other in [None, dict(contact, start=.1), dict(contact, body="gripper")]:
        assert check(scene, other).details["part"] == 0
    tiles = scene["obstacles"]["workpiece"]
    tiles["recheck_offset"] = [.002, 0., 0.]
    assert check(scene, contact).details["part"] == 1
    del tiles["recheck_offset"]
    scene["obstacles"]["other"] = deepcopy(tiles)
    assert check(scene, contact).details["obstacle"] == "other"


def test_live_waypoint_checks_keep_the_same_contact_scope_as_preview():
    start = dict(REST, left=np.array([0., .85, .84, -.58, .05, .12]))
    scene, contact = support(separation=.008, start=start)
    env = _SimArms()
    env.joints = start.copy()
    env.grip = dict.fromkeys(kin.ARMS, .05)
    env.block["left"] = .05
    host = _Primitives(env)
    host._scene_memory = SimpleNamespace(lite_mode=True, watched_arms=lambda: set())
    host._grip_commands = dict.fromkeys(kin.ARMS, 0.)
    goal = kin.tcp(kin.fk("left", start["left"])) - [0, 0, .006]
    args = dict(scene=scene, left=dict(xyz=goal, path="line", speed=.18, gripper=0),
                right=dict(hold=True))
    assert not tools.preview_both(host, start, contact=dict(contact, part=0), **args)["feasible"]
    preview = tools.preview_both(host, start, contact=contact, **args)
    assert preview["predicted_reached"] and preview["paired_targets"] > 1
    motion = tools.move_both(host, start, contact=contact, **args)
    assert motion["reached"] and motion["steps_used"] == preview["paired_targets"]


def seam(side="left", gap=0.):
    pose = kin.fk(side, REST[side])
    tiles = [dict(center=[0., 0., i * (.003 + gap / 2)], size=[.006, .006, .006]) for i in (-1, 1)]
    scene = update_scene({}, "protect", name="edge", center=kin.tcp(pose), size=[.02] * 3,
                         margin=.001, parts=tiles)
    return scene, dict(arm=side, body="gripper", obstacle="edge", start=0.)


@pytest.mark.parametrize("side", kin.ARMS)
def test_tip_can_close_across_seam_and_settle_in_same_stroke(side):
    scene, contact = seam(side)
    env = _SimArms()
    host = _Primitives(env)
    host._scene_memory = SimpleNamespace(lite_mode=True, watched_arms=lambda: set())
    result = tools.grip(host, arm=side, scene=scene, contact=contact)
    assert not result.get("blocked") and result["steps_used"] > 1 and result["opening"] == 0.
    assert check(scene, contact).details["part"] == 1  # no permission inherited


def test_tip_exception_is_local_not_a_sweep_or_a_chain_of_tiles():
    spans = dict(CLOSED, left=(.5, 0.))
    scene, contact = seam()
    assert check(scene, contact, spans=spans) is None
    assert check(scene, dict(contact, part=0), spans=spans).details["part"] == 1
    assert check(scene, contact, spans=dict(CLOSED, left=(0., .5))).details["part"] == 1
    assert check(scene, contact, spans=spans, end=dict(REST, left=np.ones(6) * .001)).details["part"] == 1
    assert check(*seam(gap=.0001), spans=spans).details["part"] == 1
    tile = scene["obstacles"]["edge"]
    tile["size"][2] = .04
    tile["parts"].append(dict(center=[0., 0., .009], size=[.006] * 3))
    assert check(scene, contact, spans=spans).details["part"] == 2
