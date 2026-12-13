"""Synthetic X5A swept-hand checks in the link frame, without a task or simulator."""
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.gripper import opening_for_gap
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_tools as tools

REST = {arm: [0.] * 6 for arm in kin.ARMS}
HOLD = {arm: {"hold": True} for arm in kin.ARMS}
OPENING = opening_for_gap(40.)


def rig():
    state = {f"{a}_arm_joint_state": q.copy() for a, q in REST.items()}
    state.update({f"{a}_ee_joint_state": [OPENING] for a in kin.ARMS})
    obs = {"state": state, "additional_info": {"custom_benchmark": {"benchmark_id": "custom10"}}}
    actions = []

    def step(action):
        actions.append(action)
        state.update(action)
        return None, 0, False, {}

    env = SimpleNamespace(get_obs=lambda: obs, step=step, actions=actions)
    return SimpleNamespace(env=env, _check_cancelled=lambda: None)


def obstacle(arm, xyz_mm):
    pose = kin.fk(arm, REST[arm])
    p = pose[:3, 3] + pose[:3, :3] @ np.asarray(xyz_mm) / 1000
    return kin.update_scene({}, "protect", name="post", center=p, size=[.001] * 3, margin=0.)


@pytest.mark.parametrize("gap", [0., 17., 40., 52., 88.])
def test_joint_envelope_uses_mesh_extent_and_fixed_padding(gap):
    opening = opening_for_gap(gap) if gap else 0.
    centers, half = kin._hand_boxes((opening, opening), joint_feedback=True)
    for index in (4, 10):
        outside = abs(centers[index, 1]) + half[index, 1]
        assert outside * 1000 == pytest.approx(gap / 2 + 38 + 1.5)
    # Feedback only affects the fingers. A fully open stroke has identical bounds.
    legacy = kin._hand_boxes((opening, opening))
    for a, b in zip((centers, half), legacy, strict=True):
        n = len(a) if gap == 88. else 4
        np.testing.assert_allclose(a[:n], b[:n])


@pytest.mark.parametrize("arm", kin.ARMS)
@pytest.mark.parametrize("sign", [-1, 1])
def test_measured_joints_resolve_clearance_but_unmarked_or_unknown_sources_do_not(arm, sign):
    p = rig()
    # Between the measured and command-only outer bounds, beyond the palm.
    scene = obstacle(arm, [95, 66 * sign, 0])
    assert tools.preview_both(p, REST, **HOLD, scene=scene)["feasible"]
    assert tools.preview_routes(p, REST, [[HOLD, HOLD]], scene=scene)["routes"][0]["feasible"]
    assert not p.env.actions
    assert tools.move_both(p, REST, **HOLD, scene=scene)["reached"]
    assert tools.wait(p, scene=scene)["steps_used"] == 1
    actions = len(p.env.actions)
    for metadata in ({}, {"custom_benchmark": {"benchmark_id": "unknown"}}):
        p.env.get_obs()["additional_info"] = metadata
        preview = tools.preview_both(p, REST, **HOLD, scene=scene)
        assert not preview["feasible"]
        assert preview["collision"]["hand_section"] == "finger_base"
        assert tools.move_both(p, REST, **HOLD, scene=scene)["collision"] == preview["collision"]
        assert tools.wait(p, scene=scene)["blocked"]
        assert len(p.env.actions) == actions


@pytest.mark.parametrize("arm", kin.ARMS)
@pytest.mark.parametrize("initial,command", [(1., OPENING), (OPENING, 1.)])
def test_unsettled_jaw_preserves_both_ends_and_interior_of_stroke(arm, initial, command):
    p = rig()
    p.env.get_obs()["state"][f"{arm}_ee_joint_state"] = [initial]
    p._grip_commands = {arm: command}
    p._grip_readback = {arm: initial}
    # A retained target and a fresh command both have to protect the swept volume.
    for point in ([95, 66, 0], [148, 34, 0]):
        scene = obstacle(arm, point)
        assert not tools.preview_both(p, REST, **HOLD, scene=scene)["feasible"]
        assert tools.move_both(p, REST, **HOLD, scene=scene)["blocked"]
        assert tools.grip(p, arm=arm, gripper=-1, opening=command, scene=scene)["blocked"]
    assert not p.env.actions


@pytest.mark.parametrize("value", [None, [], [float("nan")], [-.1], [1.1]])
def test_unavailable_joint_measurement_never_creates_clearance(value):
    p = rig()
    p.env.get_obs()["state"]["left_ee_joint_state"] = value
    scene = obstacle("left", [95, 76, 0])
    assert tools.wait(p, scene=scene)["blocked"]
    assert not p.env.actions


@pytest.mark.parametrize("section,point", [
    ("finger_base", [95, 59, 0]),
    ("finger_middle", [115, -39, 0]),
    ("finger_tip", [148, 24, 0]),
    ("palm", [74, 81, 0]),
    ("camera", [83, 41, 60]),
])
def test_first_collision_identifies_local_hand_section_and_world_pose(section, point):
    p = rig()
    scene = obstacle("right", point)
    report = tools.preview_routes(p, REST, [[HOLD]], scene=scene)["routes"][0]
    c = report["collision"]
    pose = kin.fk("right", REST["right"])
    assert c["hand_section"] == section
    assert c["tcp_xyz"] == pytest.approx(kin.tcp(pose), abs=1.e-6)
    assert c["approach_axis"] == pytest.approx(pose[:3, 0], abs=1.e-6)
    assert c["sweep_margin_mm"] == 0.
    if section == "finger_base":
        assert c["hand_section_width_mm"] == 119.
    assert tools.move_both(p, REST, **HOLD, scene=scene)["collision"] == c
    assert not p.env.actions
