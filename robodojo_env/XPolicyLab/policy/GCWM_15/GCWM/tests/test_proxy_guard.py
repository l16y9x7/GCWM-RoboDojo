"""A refused collision cannot be removed merely by thinning the colliding box."""

from types import SimpleNamespace

import pytest

from GCWM.hosts.proxy_guard import BlockedBounds
from GCWM.hosts.robodojo_native import NativeBackend, NativeToolkit
from GCWM.hosts.robodojo_scene import update_scene
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot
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


def test_lite_prior_extent_is_advisory_but_current_shape_blocks(host):
    robot = RobodojoOfficialColourRobot(NativeBackend(host))
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    protect(host, .12)
    assert host.execute_tool("preview_both", TARGET)["collision"]["obstacle"] == "part"
    protect(host, .02)
    assert host.execute_tool("preview_both", TARGET)["feasible"]
    memory = robot._ledger.memory
    assert memory._notices["bounds_edit"]["former_bounds"] == ["part"]
    assert "_prior_bounds" not in host._scene
    protect(host, .12, name="real")
    assert host.execute_tool("preview_both", TARGET)["collision"]["obstacle"] == "real"


def test_lite_candidate_only_updates_the_notice():
    memory = SceneMemory()
    memory.lite_mode = True
    oid = memory.entity("part", part=True)
    memory.boxes["part"] = dict(center=[0., 0., .8], size=[.08, .08, .04], margin=.001)
    memory.owners["part"] = oid
    fact = dict(status="candidate", center=[.018, 0., .8], error_mm=2.,
                cameras=["cam_head", "cam_left_wrist"], event_id="E1")
    memory._facts["candidate/" + oid] = fact
    memory._reconcile("part", {})
    memory._check_center("part")
    assert oid in memory._notices and memory.projection_key() == ({}, {})
    memory._facts["position/" + oid] = dict(fact, status="measured", extent=[.08, .08, .04], event_id="E2")
    memory._reconcile("part", {})
    assert memory.boxes["part"]["recheck_offset"] == pytest.approx([.018, 0., 0.])


def test_only_a_change_to_the_effective_prior_revises_the_plan(host):
    robot = RobodojoOfficialColourRobot(NativeBackend(host))
    ledger = robot._ledger
    ledger.set_context(cell=1)
    robot.preview_focus("part", "approach")
    for h in (.12, .02):
        robot.protect("part", [.25, 0., .91], [.08, .08, h], 0.)
        assert not robot.preview_both(**TARGET)["feasible"]
    version = ledger.preview_history.geometry_version
    sight = dict(found=True, center_xyz=[.25, 0., .91], length_m=.08, width_m=.08,
                 height_m=.02, long_axis_deg=0., views=1)
    host._tools["locate"] = lambda **_: sight
    robot.locate("part")
    assert ledger.preview_history.geometry_version == version
    assert robot.preview_both(**TARGET)["collision"]["reduced_bounds"]
    sight["views"] = 2
    robot.locate("part")
    assert ledger.preview_history.geometry_version == ledger.memory.geometry == version + 1
    assert "prior_bounds_changed" not in sight
    assert not any(row["current_state"] for row in robot.preview_history())
    assert robot.preview_both(**TARGET)["feasible"]
    robot.locate("part")
    assert ledger.preview_history.geometry_version == version + 1
    current = [row for row in robot.preview_history() if row["current_state"]]
    assert len(current) == 1 and current[0]["passed"] == 1 and not current[0]["failed"]
    assert all("bounds_recheck" not in row for row in robot.preview_history())


def test_prior_extent_update_compares_active_geometry_and_ignores_identical_fit(host):
    protect(host, .12)
    assert not host.execute_tool("preview_both", TARGET)["feasible"]
    fit = dict(found=True, center_xyz=[.25, 0., .91], length_m=.08, width_m=.08,
               height_m=.10, long_axis_deg=0., views=2)
    host._tools["locate"] = lambda **_: fit
    # Still covered by the registered box. There is no second sweep yet.
    assert "prior_bounds_changed" not in host.execute_tool("locate", dict(text_prompt="part"))
    protect(host, .02)
    assert host.execute_tool("preview_both", TARGET)["collision"]["reduced_bounds"]
    fit["height_m"] = .08
    assert "prior_bounds_changed" not in host.execute_tool("locate", dict(text_prompt="other"))
    assert host.execute_tool("locate", dict(text_prompt="part"))["prior_bounds_changed"]
    assert "prior_bounds_changed" not in host.execute_tool("locate", dict(text_prompt="part"))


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
    assert preview["collision"]["prior_span_mm"] == [80., 80., 120.]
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
