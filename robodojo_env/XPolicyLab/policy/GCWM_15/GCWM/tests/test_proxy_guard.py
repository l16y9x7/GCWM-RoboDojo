"""A refused collision cannot be removed merely by thinning the colliding box."""

from types import SimpleNamespace

import pytest

from GCWM.hosts.proxy_guard import BlockedBounds
from GCWM.hosts.robodojo_native import NativeToolkit
from GCWM.hosts.robodojo_scene import update_scene
from GCWM.scene_memory import SceneMemory


@pytest.fixture
def host(tmp_path):
    state = {f"{arm}_arm_joint_state": [0.] * 6 for arm in ("left", "right")}
    state.update({f"{arm}_ee_joint_state": [1.] for arm in ("left", "right")})
    env = SimpleNamespace(get_obs=lambda: {"state": state})
    return NativeToolkit(env, None, tmp_path)


def protect(host, height, name="part", **changes):
    args = dict(center=[.25, 0., .91], size=[.08, .08, height], margin=0.)
    return host.execute_tool("scene", dict(op="protect", name=name, **{**args, **changes}))


TARGET = dict(left=dict(hold=True), right=dict(xyz=[.25, 0., .95], pitch=45))


@pytest.mark.parametrize("mode", ["same", "reregister", "rename", "parts"])
def test_reduction_after_a_block_rechecks_the_old_extent_on_the_actual_path(host, mode):
    protect(host, .12)
    route = dict(candidates=[[TARGET]])
    assert not host.execute_tool("preview_routes", route)["routes"][0]["feasible"]
    if mode != "same":
        host.execute_tool("scene", dict(op="unprotect", name="part"))
    if mode == "parts":
        for sign in (-1, 1):
            protect(host, .02, f"part/{sign}", center=[.25 + sign * .02, 0., .91],
                    size=[.04, .08, .02])
    else:
        protect(host, .02, "replacement" if mode == "rename" else "part")
    before = host.execute_tool("scene", dict(op="scene"))
    assert not host.execute_tool("preview_both", TARGET)["feasible"]
    preview = host.execute_tool("preview_routes", route)["routes"][0]
    assert preview["collision"]["requires_remeasurement"] and preview["collision"]["reduced_bounds"]
    assert "Recheck" in preview["reason"]
    dispatch = host.execute_tool("move_both", TARGET)["log"]["result"]
    assert dispatch["steps_used"] == 0 and dispatch["collision"] == preview["collision"]
    assert host.execute_tool("scene", dict(op="scene")) == before
    assert host.execute_tool("preview_both", dict(TARGET, right=dict(xyz=[.25, -.16, 1.03])))["feasible"]


@pytest.mark.parametrize("case", ["no_failure", "translated", "measured", "margin", "explicit_removal"])
def test_uncontested_or_corrected_geometry_is_usable(host, case):
    protect(host, .02 if case == "margin" else .12, margin=.05 if case == "margin" else 0.)
    if case != "no_failure":
        assert not host.execute_tool("preview_both", TARGET)["feasible"]
    if case == "translated":
        protect(host, .12, center=[-.3, .1, .81])
    elif case == "explicit_removal":
        host.execute_tool("scene", dict(op="unprotect", name="part"))
    else:
        protect(host, .02)
    if case == "measured":
        sight = dict(found=True, center_xyz=[.25, 0., .91], length_m=.08, width_m=.08,
                     height_m=.02, long_axis_deg=0., views=1)
        host._tools["locate"] = lambda **_: sight.copy()
        host.execute_tool("locate", dict(text_prompt="part"))
        assert not host.execute_tool("preview_both", TARGET)["feasible"]
        sight["views"] = 2
        host.execute_tool("locate", dict(text_prompt="other"))
        assert not host.execute_tool("preview_both", TARGET)["feasible"]
        host.execute_tool("locate", dict(text_prompt="part"))
    assert host.execute_tool("preview_both", TARGET)["feasible"]


def test_explicit_removal_ignores_unrelated_preexisting_inner_boxes(host):
    protect(host, .12)
    protect(host, .02, "other")
    assert not host.execute_tool("preview_both", TARGET)["feasible"]
    host.execute_tool("scene", dict(op="unprotect", name="part"))
    assert host.execute_tool("preview_both", TARGET)["feasible"]
    protect(host, .02, "part")
    assert not host.execute_tool("preview_both", TARGET)["feasible"]


def test_stationary_squeeze_allows_observer_motion_but_new_path_keeps_checking(host):
    plan = host.execute_tool("preview_both", TARGET)
    right = plan["final_joints"]["right"]
    state = host._primitives.env.get_obs()["state"]
    state.update(right_arm_joint_state=right, right_ee_joint_state=[.28])
    host._primitives._holds["right"] = (right, 0.)
    observer = dict(right=dict(hold=True), left=dict(xyz=[-.25, 0., .99], pitch=45))
    protect(host, .12)
    assert not host.execute_tool("preview_both", observer)["feasible"]
    protect(host, .02)
    assert host.execute_tool("preview_both", observer)["feasible"]
    active = dict(TARGET, right=dict(xyz=[.255, 0., .95], pitch=45))
    assert host.execute_tool("preview_both", active)["collision"]["reduced_bounds"]


def test_complete_partition_unchanged_and_other_arm_cannot_clear_reduced_bounds():
    memory = SceneMemory()
    memory.declare(["slab"], aliases={"surface": "slab"})
    tracker = BlockedBounds()
    box = dict(center=[0., 0., .86], size=[.16, .08, .02], margin=0.)
    scene = update_scene({}, "protect", name="slab", **box)
    tracker.record("preview_insert", {}, dict(collision=dict(arm="left", obstacle="slab")), scene, memory)
    update_scene(scene, "unprotect", name="slab")
    for i in (-1, 1):
        update_scene(scene, "protect", name=f"surface/{i}", center=[i * .04, 0., .86],
                     size=[.08, .08, .02])
    assert tracker.compare(scene, memory) is scene
    for i in (-1, 1):
        scene["obstacles"][f"surface/{i}"]["size"][2] = .01
    tracker.record("move_both", dict(left={"hold": True}, right={"xyz": [.3, 0., .93]}),
                   dict(steps_used=9), scene, memory)
    assert "slab" in tracker.compare(scene, memory)["_prior_bounds"]["left"]
    tracker.record("move_pose", dict(arm="left"), dict(steps_used=9), scene, memory)
    assert tracker.compare(scene, memory) is scene
