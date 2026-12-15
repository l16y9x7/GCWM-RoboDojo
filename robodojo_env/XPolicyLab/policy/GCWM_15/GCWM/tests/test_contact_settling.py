"""A checked segment can take several simulation steps to settle."""
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.hosts import robodojo_tools as host

from .test_robodojo_colour import Scene


class LaggedArm(Scene):
    """Follow four fifths of each new command. A repeated command normally settles."""

    def __init__(self, obstacles, case):
        super().__init__([])
        self.joints["left"] = [-.91618, 2.379422, .930483, 1.448584, -.915148, -.000787]
        self.obstacles, self.case, self.last = obstacles, case, None

    def step(self, action):
        before = np.array(self.joints["left"])
        goal = np.array(action["left_arm_joint_state"])
        _, reward, done, info = super().step(action)
        if not np.array_equal(goal, self.last):
            self.joints["left"] = (before + .8 * (goal - before)).tolist()
            if host._pose_of("left", goal)[1, 3] > .01:
                if self.case == "stalled_joint":
                    self.joints["left"][-1] = before[-1]
                if self.case == "new_obstacle":
                    self.obstacles["extra"] = self.obstacles["edge"].copy()
        self.last = goal
        return self.get_obs(), reward, done, info


@pytest.mark.parametrize("tool", ["move_both", "move_pose", "insert"])
@pytest.mark.parametrize("case", ["late_contact", "too_early", "new_obstacle", "stalled_joint"])
def test_contact_rechecked_on_settling(tool, case):
    scene = dict(obstacles={"edge": dict(center=[-.009, .109, .788], size=[.215, .17, .055], margin=.001)},
                 payloads={})
    env = LaggedArm(scene["obstacles"], case)
    p = SimpleNamespace(env=env, _check_cancelled=lambda: None)
    move = dict(xyz=[-.01, .018, .805], pitch=0, yaw=0, path="line", gripper=-1)
    contact = dict(arm="left", body="gripper", obstacle="edge", start=.98 if case == "too_early" else .85)
    checks = dict(scene=scene, contact=contact)
    if tool == "move_both":
        args = dict(left=move, right=dict(hold=True), **checks)
        preview = host._preview_pair(p, env.joints.copy(), **args)
        assert preview["feasible"] == (case != "too_early") and env.step_count == 0
        result = host._pair(p, env.joints.copy(), **args, preview=False, handoff=None)
    elif tool == "move_pose":
        result = host.move_pose(p, env.joints.copy(), arm="left", **move, **checks)
    else:
        tip = host._pose_of("left", env.joints["left"])[:3, 3] + [0, .012, 0]
        args = dict(arm="left", entry_xyz=tip + [0, .066, 0], direction=[0., 1., 0.], depth=.007,
                    tip_offset=[0, .012, 0], speed=1., tolerance=.0025, **checks)
        preview = host.insert(p, preview=True, **args)
        assert preview["feasible"] == (case != "too_early") and env.step_count == 0
        result = host.insert(p, **args)

    assert result["reached"] == (case == "late_contact"), result
    steps = 8 if tool == "insert" else 5
    if case == "late_contact":
        assert env.step_count == steps
    else:
        assert result["blocked"] and env.step_count == (0 if case == "too_early" else steps - 1)
        assert result["collision"]["obstacle"] == ("extra" if case == "new_obstacle" else "edge")


@pytest.mark.parametrize("arm", host.ARMS)
def test_settle_progress_is_local_to_the_contact_arm(arm):
    q = np.array([-.8, 2.4, 1.1, 1.4, -.8, 0.])
    delta = np.array([.03, .025, .065, -.035, .03, 0.])
    interval = (.75, 1.)
    origin = {arm: q}
    end = {arm: q + delta}
    contact = dict(arm=arm, body="payload", obstacle="edge", start=.85)

    def window(actual, first=origin, request=contact):
        return host._settle_progress(interval, request, first, {arm + "_arm_joint_state": actual}, end)

    moved = q + .8 * delta
    assert window(moved) == (.85, 1.)
    assert window(moved, first=None) == interval
    assert window(moved, first={"opposite": q}) == interval
    assert window(q + .25 * delta) == interval
    assert window(q - delta) == interval
    assert window(q + 1.1 * delta) == interval
    assert window(q + delta * [.9, .9, .41, .9, .9, .9]) == interval
    assert window(moved, request=None) == interval
    assert window(moved, request=dict(contact, start=1.)) == interval
    assert window(moved, request=dict(contact, body="gripper", obstacle="right_payload")) == interval
    assert window(moved, first=end) == interval
