"""Opposite-arm motion does not re-enter a fixed load's existing support."""
# ruff: noqa: F811 -- use the existing offline robot fixture by name.

from types import SimpleNamespace

import pytest

from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_tools as tools

from .test_scene_motion import rig  # noqa: F401


def _setup(rig, fixed="right"):
    host, home = rig
    host._scene_memory = SimpleNamespace(lite_mode=True, physical_epoch=0, step=0,
                                        watched_arms=lambda: set())
    host._grip_commands = {fixed: 0.}
    host.env.get_obs()["state"][fixed + "_ee_joint_state"] = [.4]
    pose = kin.fk(fixed, home[fixed])
    center = kin.tcp(pose) + pose[:3, :3] @ [.11, 0., 0.]
    scene = kin.update_scene({}, "payload", arm=fixed, size=[.02]*3,
                             offset=[.11, 0., 0.], margin=.001)
    kin.update_scene(scene, "protect", name="fixture", center=center + [0., 0., -.016],
                     size=[.014]*3, margin=.001)
    other = "left" if fixed == "right" else "right"
    goal = dict(xyz=[.25 if other == "right" else -.25, 0., .95], pitch=45)
    return host, home, scene, {fixed: dict(hold=True), other: goal}


@pytest.mark.parametrize("fixed", kin.ARMS)
def test_keep_load_support_during_opposite_motion_only(rig, fixed):
    host, home, scene, segment = _setup(rig, fixed)
    assert tools.preview_both(host, home, **segment, scene=scene)["predicted_reached"]
    later = {fixed: dict(gripper=-1, opening=.8)}
    later["left" if fixed == "right" else "right"] = dict(hold=True)
    route, = tools.preview_routes(host, home, [[segment, later]], scene=scene)["routes"]
    assert route["failed_segment"] == 1 and route["collision"]["body"] == "payload"
    assert not host.env.actions
    action = tools.move_both(host, home, **segment, scene=scene)
    assert action["reached"] and action["steps_used"] > 1
    for step in host.env.actions:
        assert step[fixed + "_arm_joint_state"] == home[fixed]
        assert step[fixed + "_ee_joint_state"] == [0.]
    assert tools.move_both(host, home, **later, scene=scene)["steps_used"] == 0


@pytest.mark.parametrize("fixed", kin.ARMS)
def test_single_arm_moves_and_insertion_share_the_same_support_check(rig, fixed):
    host, home, scene, segment = _setup(rig, fixed)
    arm = "left" if fixed == "right" else "right"
    assert tools.move_pose(host, home, arm=arm, scene=scene, **segment[arm])["reached"]
    start = kin.tcp(kin.fk(arm, host.env.get_obs()["state"][arm + "_arm_joint_state"]))
    args = dict(arm=arm, entry_xyz=start, direction=[0, 1, 0], depth=.01,
                tip_offset=[0, 0, 0], speed=1., tolerance=.003, scene=scene)
    assert tools.insert(host, preview=True, **args)["predicted_reached"]
    assert tools.insert(host, **args)["reached"]


@pytest.mark.parametrize("case", [
    "normal_policy", "change_pose", "jaw_stroke", "both_idle", "active_load", "different_hold",
    "uncertain_box", "second_hypothesis", "arm", "other_path", "other_payload", "table",
    "missing_feedback", "inferred_close",
])
def test_stationary_support_does_not_change_other_collisions(rig, case):
    host, home, scene, segment = _setup(rig)
    box = scene["obstacles"]["fixture"]
    expected = "fixture"
    if case == "normal_policy":
        host._scene_memory.lite_mode = False
    elif case == "change_pose":
        segment["right"] = dict(xyz=kin.tcp(kin.fk("right", home["right"])) + [0., 0., -.01])
    elif case == "jaw_stroke":
        host._grip_commands["right"] = .8
        host._grip_readback = {"right": .4}
    elif case == "missing_feedback":
        del host.env.get_obs()["state"]["right_ee_joint_state"]
    elif case == "inferred_close":
        host._grip_commands["right"] = .8  # No grip readback linking it to the current opening.
    elif case == "both_idle":
        segment["left"] = dict(hold=True)
    elif case == "active_load":
        segment["right"] = dict(gripper=-1, opening=.8)
    elif case == "different_hold":
        host._holds = {"right": ([.0001] + [0.] * 5, 0.)}
    elif case == "uncertain_box":
        box["memory_guard"] = True
    elif case == "second_hypothesis":
        box["recheck_offset"] = [.0001, 0., 0.]
    elif case == "arm":
        expected = "palm"
        hand = kin.fk("right", home["right"])
        kin.update_scene(scene, "protect", name=expected,
                         center=(hand @ [.07, 0., 0., 1.])[:3], size=[.01]*3, margin=0.)
    elif case == "other_path":
        expected = "target"
        kin.update_scene(scene, "protect", name=expected, center=segment["left"]["xyz"],
                         size=[.12]*3, margin=0.)
    elif case == "other_payload":
        expected = "right payload"
        kin.update_scene(scene, "payload", arm="left", size=[.01]*3,
                         offset=[.11, -.585, 0.], margin=0.)
    elif case == "table":
        expected = "table"
        kin.update_scene(scene, "payload", arm="right", size=[.02]*3,
                         offset=[.11, 0., -.16], margin=0.)
    preview = tools.preview_both(host, home, **segment, scene=scene)
    assert not preview["feasible"] and preview["collision"]["obstacle"] == expected
    result = tools.move_both(host, home, **segment, scene=scene)
    assert result["collision"] == preview["collision"] and not host.env.actions


@pytest.mark.parametrize("mode", ["jitter", "drift", "new_part"])
def test_anchor_is_fixed_across_live_rechecks_and_scoped_to_each_part(rig, mode):
    host, home, scene, segment = _setup(rig)
    center = scene["obstacles"]["fixture"]["center"]
    parts = [dict(center=[0., 0., 0.], size=[.014]*3)]
    if mode == "new_part":
        # A tiny drift can bring a *different* component into contact.
        scene["payloads"]["right"]["margin"] = 0.
        parts.append(dict(center=[-.01703, 0., .016], size=[.014]*3))
    kin.update_scene(scene, "protect", name="fixture", center=center,
                     size=[.06]*3, margin=0., parts=parts)
    assert tools.preview_both(host, home, **segment, scene=scene)["predicted_reached"]
    step = host.env.step

    def feedback(action):
        result = step(action)
        n = len(host.env.actions) if mode == "drift" else 1
        # Coarse link travel at .0007 exceeds one sweep interval. The actual
        # load at this pose travels less, until a second increment accumulates.
        host.env.get_obs()["state"]["right_arm_joint_state"] = [.0007*n] + [0.] * 5
        return result

    host.env.step = feedback
    result = tools.move_both(host, home, **segment, scene=scene)
    if mode == "jitter":
        assert result["reached"] and result["steps_used"] > 3
    else:
        assert result["blocked"] and 0 < result["steps_used"] < 5
        assert result["collision"]["part"] == (1 if mode == "new_part" else 0)
