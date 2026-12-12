"""Exercise scene checks through the motion tools without starting Isaac."""
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_tools as tools


@pytest.fixture
def rig():
    home = {a: [0.] * 6 for a in kin.ARMS}
    state = {f"{a}_arm_joint_state": q.copy() for a, q in home.items()}
    state.update({f"{a}_ee_joint_state": [1.] for a in kin.ARMS})
    actions = []

    def step(action):
        actions.append(action)
        state.update(action)
        return None, 0, False, {}

    env = SimpleNamespace(get_obs=lambda: {"state": state}, step=step, actions=actions)
    return SimpleNamespace(env=env, _check_cancelled=lambda: None), home


def protect(center, size=.02):
    return kin.update_scene({}, "protect", name="post", center=center, size=[size]*3, margin=0.)


def test_single_and_pair_refuse_before_first_action(rig):
    p, home = rig
    goal = dict(xyz=[.25, .0, .95], pitch=45)
    scene = protect(goal["xyz"], .12)
    move = tools.move_pose(p, home, **goal, scene=scene)
    assert move["blocked"] and "post" in move["reason"]
    pair = dict(left=dict(hold=True), right=goal, scene=scene)
    preview = tools.preview_both(p, home, **pair)
    assert not preview["feasible"] and "post" in preview["reason"]
    assert preview["collision"]["obstacle"] == "post"
    assert 0 < preview["collision"]["path_progress"] <= 1
    assert tools.move_both(p, home, **pair)["collision"] == preview["collision"]
    assert not p.env.actions


def test_grip_checks_sweep_and_limits_permission_to_one_command(rig):
    p, home = rig
    scene = protect(kin.tcp(kin.fk("right", home["right"])))
    assert tools.grip(p, scene=scene)["blocked"]
    assert not p.env.actions
    allow = dict(arm="right", body="gripper", obstacle="post", start=0.)
    assert tools.grip(p, scene=scene, contact=allow)["steps_used"] > 0
    assert tools.grip(p, gripper=-1, scene=scene)["blocked"]


def test_route_preview_chains_pose_and_jaw_sweep_from_one_observation(rig, monkeypatch):
    p, home = rig
    held = dict(hold=True)
    goal = dict(xyz=[.25, .0, .95], pitch=45, gripper=-1, opening=.6)
    move = dict(left=held, right=goal)
    stay = dict(left=held, right=held)
    sweeps = []
    original = kin.pair_path_issue

    def trace(start, target, spans, **kwargs):
        sweeps.append((list(start["right"]), spans["right"]))
        return original(start, target, spans, **kwargs)

    monkeypatch.setattr(kin, "pair_path_issue", trace)
    first, second = tools.preview_routes(p, home, [[move, stay], [stay]])["routes"]
    assert first["feasible"] and second["feasible"]
    endpoint, span = sweeps[-2]
    assert not np.allclose(endpoint, home["right"])
    assert span == (.6, .6)
    assert sweeps[-1] == (home["right"], (1., 1.))
    assert p.env.get_obs()["state"]["right_arm_joint_state"] == home["right"]
    assert not p.env.actions

    p.env.get_obs()["state"]["right_ee_joint_state"] = [.4]
    p._holds = {"right": (home["right"], 0.)}
    move_loaded = dict(left=held, right=dict(xyz=goal["xyz"], pitch=goal["pitch"]))
    carry = tools.preview_routes(p, home, [[move_loaded, stay]])["routes"][0]
    assert carry["feasible"]
    assert sweeps[-1][1] == (.4, 0.)
    assert not np.allclose(sweeps[-1][0], home["right"])
    assert p._holds["right"] == (home["right"], 0.)
    assert not p.env.actions


def test_route_stops_at_first_precision_miss_and_checks_other_candidates(rig):
    p, home = rig
    hold = dict(hold=True)
    target = dict(xyz=[.25, 0, .95], pitch=45)
    strict = dict(left=hold, right=dict(target, position_tol_mm=.001))
    normal = dict(left=hold, right=target)
    unreachable = dict(left=hold, right=dict(xyz=[3., .1, .9]))
    miss, clear = tools.preview_routes(p, home, [
        [dict(left=hold, right=hold), strict, unreachable], [normal],
    ])["routes"]
    assert miss["feasible"] and not miss["predicted_reached"]
    assert miss["failed_segment"] == 1 and "right" in miss["reason"]
    assert clear["feasible"] and clear["predicted_reached"]
    assert clear["right"] == miss["right"]
    assert not p.env.actions


def test_insert_and_home_refuse_scene_conflicts(rig):
    p, home = rig
    assert tools.move_pose(p, home, [.25, -.15, .93], pitch=90)["reached"]
    p.env.actions.clear()
    tcp = kin.tcp(kin.fk("right", p.env.get_obs()["state"]["right_arm_joint_state"]))
    scene = protect(tcp, .12)
    args = dict(arm="right", entry_xyz=tcp, direction=[0, 1, 0], depth=.02,
                tip_offset=[0, 0, 0], speed=1., tolerance=.003, scene=scene)
    for preview in (True, False):
        assert tools.insert(p, preview=preview, **args)["collision"]["obstacle"] == "post"
        assert tools.home(p, home, scene=scene, preview=preview)["collision"]["obstacle"] == "post"
    assert tools.wait(p, scene=scene)["blocked"]
    assert not p.env.actions


def test_deviation_is_checked_before_next_command(rig):
    p, home = rig
    # A stationary partner unexpectedly moves into an obstacle after the first action.
    drift = np.array([.7, 0., 0., 0., 0., 0.])
    scene = protect(kin.tcp(kin.fk("left", drift)), .12)
    step = p.env.step

    def displaced(action):
        result = step(action)
        p.env.get_obs()["state"]["left_arm_joint_state"] = drift.tolist()
        return result

    p.env.step = displaced
    result = tools.move_pose(p, home, [.25, -.15, .93], pitch=90, scene=scene)
    assert result["blocked"] and "post" in result["reason"]
    assert len(p.env.actions) == result["steps_used"] == 1
