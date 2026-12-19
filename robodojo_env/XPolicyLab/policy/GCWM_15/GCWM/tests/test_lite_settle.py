"""A settling hold is not a new stroke or permission for a subsequent move."""
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.arms import ArmToolkit
from GCWM.hosts import robodojo_kinematics as kin, robodojo_tools as tools
from .test_flat_release import placement  # noqa: F401
from .test_robodojo_colour import Scene


def _box(env, arm, palm=False):
    pose = kin.fk(arm, env.joints[arm])
    center = pose @ ([.07, 0., 0., 1.] if palm else [.147, .048, 0., 1.])
    return dict(center=list(center[:3]), size=[.006] * 3, margin=.001)


def _rig(arm):
    env = Scene([])
    host = SimpleNamespace(env=env, _check_cancelled=lambda: None)
    return host, dict(obstacles={"part": _box(env, arm)}, payloads={})


@pytest.mark.parametrize("arm", ["left", "right"])
def test_released_static_wait_does_not_authorize_motion(arm):
    host, scene = _rig(arm)
    assert tools.wait(host, 3, scene=scene)["steps_used"] == 0
    result = tools.wait(host, 3, scene=scene, released_arms=[arm])
    assert result["steps_used"] == host.env.step_count == 3
    state = host.env.state()
    q, g = tools._hold_targets(host, state)
    q[arm][0] += .001
    assert tools._observed_issue(host, state, q, g, scene)
    assert tools.wait(host, scene=scene)["steps_used"] == 0


@pytest.mark.parametrize("case", ["load", "support", "stroke", "uncertain", "palm", "second", "other", "guard"])
def test_wait_keeps_other_collision_checks(case):
    host, scene = _rig("left")
    if case == "support":
        host._holds = {"right": (host.env.joints["right"], 1.)}
    elif case == "stroke":
        host._grip_commands = {"left": .8}
    elif case == "uncertain":
        host._uncertain_grips = {"left": .98}
    elif case == "palm":
        scene["obstacles"]["part"] = _box(host.env, "left", palm=True)
    elif case == "second":
        scene["obstacles"]["second"] = _box(host.env, "left")
    elif case == "guard":
        scene["obstacles"]["part"]["memory_guard"] = True
    result = tools.wait(host, 3, scene=scene, released_arms=["right" if case == "other" else "left"],
                        loaded_arms=["left"] if case == "load" else [])
    assert result["steps_used"] == host.env.step_count == 0


@pytest.mark.parametrize("delta,expected", [(1e-5, 3), (.003, 1)])
def test_wait_resamples_only_stationary_released_hand(delta, expected):
    host, scene = _rig("right")
    scene["_prior_bounds"] = {"right": scene["obstacles"].copy()}
    scene["obstacles"]["part"] = dict(scene["obstacles"]["part"], center=[0., 0., 2.])
    step = host.env.step

    def feedback(action):
        result = step(action)
        if host.env.step_count == 1:
            host.env.joints["right"][0] += delta
        return result

    host.env.step = feedback
    result = tools.wait(host, 3, scene=scene, released_arms=["right"])
    assert result["steps_used"] == host.env.step_count == expected


@pytest.mark.parametrize("change", ["extra", "different", "closing"])
def test_settling_rechecks_each_new_frame(change):
    host, scene = _rig("left")
    step = host.env.step

    def feedback(action):
        result = step(action)
        if change == "closing":
            host.env.grip["left"] = .95
        else:
            scene["obstacles"]["extra"] = _box(host.env, "left")
            if change == "different":
                del scene["obstacles"]["part"]
        return result

    host.env.step = feedback
    result = tools.wait(host, 4, scene=scene, released_arms=["left"])
    assert result["blocked"] and result["steps_used"] == 1


def test_settle_option_and_new_frame_via_lite(placement, tmp_path):
    robot, env, _ = placement
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    actor = ArmToolkit(robot, workspace=tmp_path / "w", images="on-sim-step", feedback="pure")
    release = actor.execute_tool("python", {"code": "robo.set_gripper('right',robo.OPEN)"})
    assert "robo.wait(" in release.result["motion"]["settle_option"]
    start = env.step_count
    assert start == next(r.env_steps for r in robot._ledger.records if r.stateful)
    box = _box(env, "right")
    robot.protect("part", **box)
    end = actor.execute_tool("python", {"code": "robo.wait(3)\nrobo.show()"})
    assert end.ok and end.images and env.step_count == start + 3
    assert "settle_option" not in end.result["motion"]
    assert end.result["motion"]["step"] > release.result["motion"]["step"]
    assert np.allclose(env.joints["right"], 0)
