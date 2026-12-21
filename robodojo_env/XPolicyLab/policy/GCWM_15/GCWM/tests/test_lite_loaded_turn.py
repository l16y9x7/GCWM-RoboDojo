"""A requested turn and excess winding along the path are different decisions."""

import pytest

from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_tools as tools
from GCWM.scene_memory import SceneMemory

from .test_loaded_motion import BEFORE, LIMIT, TARGETS, TURN, approach, segment, setup_arm


def _dual(start, lite):
    env, host, rest = setup_arm(start)
    host._scene_memory = SceneMemory()
    host._scene_memory.lite_mode = lite
    return env, host, rest


@pytest.mark.parametrize("lite", [False, True])
@pytest.mark.parametrize("pitch", [35, 45])
def test_dual_turn_threshold_is_only_a_standard_policy_rule(lite, pitch):
    env, host, rest = _dual([0.] * 6, lite)
    goal = dict(xyz=[.25, -.15, .95], pitch=pitch, yaw=0., roll=0.)
    pair = dict(left=dict(hold=True), right=goal)
    preview = tools.preview_both(host, rest, **pair, loaded_arms=kin.ARMS)
    route = tools.preview_routes(host, rest, [[pair]], loaded_arms=kin.ARMS)["routes"][0]
    assert not env.actions
    move = tools.move_both(host, rest, **pair, loaded_arms=kin.ARMS)
    if not lite and pitch == 45:
        assert not preview["feasible"] and not route["feasible"]
        assert move["blocked"] and "Both hands carry" in move["reason"]
        assert not env.actions
    else:
        assert preview["predicted_reached"] and route["predicted_reached"]
        assert move["reached"] and env.actions
        assert env.joints["right"] == pytest.approx(preview["final_joints"]["right"])


@pytest.mark.parametrize("lite", [False, True])
def test_dual_load_single_arm_dispatch_keeps_the_loaded_ik_branch(lite):
    env, host, rest = _dual(BEFORE, lite)
    preview = tools.preview_both(host, rest, **segment(TURN), loaded_arms=kin.ARMS)
    motion = tools.move_pose(host, rest, arm="left", **TURN, loaded_arms=kin.ARMS)
    if lite:
        assert preview["predicted_reached"] and motion["reached"]
        assert env.joints["left"] == pytest.approx(preview["final_joints"]["left"])
        # This endpoint has a second, unloaded solution near the opposite limit.
        assert env.joints["left"][5] > 3.
    else:
        assert not preview["feasible"] and "Both hands carry" in motion["reason"]
        assert not env.actions


@pytest.mark.parametrize("hazard", ["winding", "collision"])
def test_lite_dual_turn_still_rejects_unsafe_paths(hazard):
    env, host, rest = _dual(LIMIT if hazard == "winding" else BEFORE, True)
    if hazard == "winding":
        pair = approach(*TARGETS[0])[0]
        scene, reason = None, "loaded wrist"
    else:
        pair = segment(TURN)
        scene = kin.update_scene({}, "protect", name="wall", center=TURN["xyz"],
                                 size=[.12] * 3, margin=0.)
        reason = "wall"
    args = dict(loaded_arms=kin.ARMS, scene=scene)
    preview = tools.preview_both(host, rest, **pair, **args)
    move = tools.move_both(host, rest, **pair, **args)
    if hazard == "winding":
        assert preview["feasible"] and move["steps_used"] and move["reached"]
        assert "Wrist travel" in move["left"]["note"]
        return
    single = tools.move_pose(host, rest, arm="left", **pair["left"], **args)
    assert not preview["feasible"] and reason in preview["reason"]
    for result in move, single:
        assert not result["reached"] and reason in result["reason"]
        assert result["steps_used"] == 0
    assert not env.actions
