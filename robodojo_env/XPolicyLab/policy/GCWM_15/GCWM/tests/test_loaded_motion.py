"""Replays of a loaded wrist near opposite joint limits, with no simulator or model."""

import numpy as np
import pytest

from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_tools as tools

from .test_robodojo_motion import _Primitives, _SimArms

# sim_0546d3a78ab44944. Start of cell 106 recovered from commands 444–445,
# then the measured cell 107 endpoint before the four cell 113 candidates.
BEFORE = [-.637255609, 1.549493551, 1.673332453, -1.693671346, .001916928, .886770070]
LIMIT = [-.180660769, .356068194, .211840227, .120711245, .692107081, -3.098596573]
TURN = dict(xyz=[-.15, -.249, .973], pitch=1., yaw=-50., roll=180., speed=.45)
TARGETS = [
    ([.03, -.294, .809], 35, -60, 145),
    ([-.04, -.305, .843], 58, -70, 138),
    ([-.09, -.285, .864], 75, -75, 100),
    ([.025, -.27, .863], 75, -45, 76),
]
LOADED = ("left",)


def setup_arm(start):
    env = _SimArms()
    env.joints["left"] = list(start)
    env.grip["left"] = .35
    return env, _Primitives(env), {a: [0.] * 6 for a in kin.ARMS}


def segment(spec):
    return dict(left=spec, right=dict(hold=True))


def approach(xyz, pitch, yaw, roll):
    pose = dict(pitch=pitch, yaw=yaw, roll=roll)
    return [segment(dict(xyz=[*xyz[:2], .968], speed=.45, **pose)),
            segment(dict(xyz=xyz, path="line", speed=.31, position_tol_mm=5., **pose))]


def test_loaded_path_selects_short_turn_and_predicts_the_next_segments():
    env, host, rest = setup_arm(BEFORE)
    routes = [[segment(TURN), *approach(*target)] for target in TARGETS]
    plans = tools.preview_routes(host, rest, routes, loaded_arms=LOADED)["routes"]
    assert all(p["feasible"] and p["predicted_reached"] for p in plans)
    assert [p["paired_targets"] for p in plans] == [120, 113, 119, 145]
    preview = tools.preview_both(host, rest, **segment(TURN), loaded_arms=LOADED)
    assert preview["approximate"] and preview["left"]["angle_error_deg"] == pytest.approx(3.22)
    assert preview["final_joints"]["left"][5] > 3
    assert not env.actions
    motion = tools.move_both(host, rest, **segment(TURN), loaded_arms=LOADED)
    assert motion["reached"] and motion["left"]["path"] == "line"
    assert env.joints["left"] == pytest.approx(preview["final_joints"]["left"])
    points = [kin.tcp(kin.fk("left", v["left_arm_joint_state"])) for v in env.actions]
    origin = kin.tcp(kin.fk("left", BEFORE))
    assert max(np.linalg.norm(p - origin) for p in points) < .002
    count = len(points)
    for spec in routes[0][1:]:
        assert tools.move_both(host, rest, **spec, loaded_arms=LOADED)["reached"]
    assert len(env.actions) == plans[0]["paired_targets"]
    poses = [kin.fk("left", a["left_arm_joint_state"])[:3, :3] for a in env.actions[count-1:]]
    assert max(kin.rotation_error(poses[0], rot) for rot in poses) < 46


def test_unloaded_motion_preserves_the_original_branch():
    _, host, rest = setup_arm(BEFORE)
    preview = tools.preview_both(host, rest, **segment(TURN))
    assert preview["predicted_reached"]
    assert preview["final_joints"]["left"][5] < -3


def test_slowing_a_turn_cannot_switch_the_wrist_branch():
    state = dict(left_arm_joint_state=BEFORE)
    endpoints = []
    for speed in (1., .05):
        ways, _, _, detail = tools._prepare_move(
            state, {"left": [0.] * 6}, "left", **dict(TURN, speed=speed), loaded=True,
        )
        assert detail["path"] == "line"
        endpoints.append(ways[-1])
    assert endpoints[0][5] > 3 and endpoints[1] == pytest.approx(endpoints[0])


def test_loaded_path_refuses_excess_winding_before_sending_any_command():
    env, host, rest = setup_arm(LIMIT)
    routes = [approach(*target) for target in TARGETS]
    plans = tools.preview_routes(host, rest, routes, loaded_arms=LOADED)["routes"]
    for plan in plans:
        assert not plan["feasible"] and plan["failed_segment"] == 0
        assert "loaded wrist" in plan["reason"] and "regrasp" in plan["reason"]
    spec = routes[0][0]
    dual = tools.move_both(host, rest, **spec, loaded_arms=LOADED)
    single = tools.move_pose(host, rest, arm="left", **spec["left"], loaded_arms=LOADED)
    for result in (dual, single):
        assert result["blocked"] and result["steps_used"] == 0
        assert "loaded wrist" in result["reason"]
    assert not env.actions
    # An empty arm may still take the joint-space route, as may the unloaded peer.
    assert tools.preview_both(host, rest, **spec, loaded_arms=("right",))["predicted_reached"]


def test_right_wrist_uses_scene_load_and_allows_a_large_required_turn():
    env, host, rest = setup_arm([0.] * 6)
    env.joints["right"] = LIMIT.copy()
    scene = kin.update_scene({}, "payload", arm="right", size=[.012] * 3)
    goal = dict(approach(*TARGETS[0])[0]["left"], xyz=[.63, -.294, .968])
    preview = tools.preview_both(host, rest, dict(hold=True), goal, scene=scene)
    assert not preview["feasible"] and "loaded wrist" in preview["reason"]
    move = tools.move_pose(host, rest, **goal, scene=scene)
    assert move["blocked"] and move["steps_used"] == 0 and not env.actions
    env.joints["right"] = BEFORE.copy()
    host._last_obs = None
    required = dict(TURN, xyz=[.45, -.249, .973])
    result = tools.move_pose(host, rest, **required, scene=scene)
    assert result["reached"] and result["path"] == "line" and env.joints["right"][5] > 3


@pytest.mark.parametrize("precision", [dict(angle_tol_deg=2.), dict(position_tol_mm=.1)])
def test_loaded_path_honours_explicit_tolerances_in_preview_and_dispatch(precision):
    env, host, rest = setup_arm(BEFORE)
    spec = dict(TURN, **precision)
    preview = tools.preview_both(host, rest, **segment(spec), loaded_arms=LOADED)
    assert preview["predicted_reached"] and preview["final_joints"]["left"][5] < -3
    single = tools.move_pose(host, rest, arm="left", **spec, loaded_arms=LOADED)
    assert single["reached"]
    assert env.joints["left"] == pytest.approx(preview["final_joints"]["left"])


def test_loaded_turn_cannot_override_strict_miss_or_obstacle():
    env, host, rest = setup_arm(BEFORE)
    target = segment(dict(TURN, angle_tol_deg=1.))
    miss = tools.preview_both(host, rest, **target, loaded_arms=LOADED)
    assert not miss["predicted_reached"] and "angle" in miss["reason"]
    assert not tools.move_both(host, rest, **target, loaded_arms=LOADED)["reached"]
    scene = kin.update_scene({}, "protect", name="block", center=TURN["xyz"],
                             size=[.12, .12, .12], margin=0.)
    blocked = tools.preview_both(host, rest, **segment(TURN), scene=scene, loaded_arms=LOADED)
    assert not blocked["feasible"] and "block" in blocked["reason"]
    rejected = tools.move_both(host, rest, **segment(TURN), scene=scene, loaded_arms=LOADED)
    assert not rejected["reached"]
    assert not env.actions


def _turn_with_post(y):
    env, host, rest = setup_arm(BEFORE)
    env.grip["left"] = .673
    scene = kin.update_scene({}, "payload", arm="left", size=[.034, .092, .168],
                             offset=[.009, .022, -.050], margin=.003)
    scene = kin.update_scene(scene, "protect", name="post", center=[-.15, y, .912],
                             size=[.03, .03, .29], margin=0.)
    return env, host, rest, dict(scene=scene, loaded_arms=LOADED)


def test_loaded_turn_retries_a_clear_branch_in_preview_and_dispatch():
    env, host, rest, checks = _turn_with_post(-.40)
    # The post blocks the preferred positive wrist branch. Tightening the angle
    # tolerance used to be the only way to discover the clear negative branch.
    preview = tools.preview_both(host, rest, **segment(TURN), **checks)
    route = tools.preview_routes(host, rest, [[segment(TURN)]], **checks)["routes"][0]
    assert not env.actions
    for plan in (preview, route):
        assert plan["feasible"] and plan["predicted_reached"], plan
        assert plan["left"]["angle_error_deg"] == pytest.approx(1.54)
        assert plan["paired_targets"] == 60
    assert preview["final_joints"]["left"][5] < -3
    dual = tools.move_both(host, rest, **segment(TURN), **checks)
    other, host, rest, checks = _turn_with_post(-.40)
    single = tools.move_pose(host, rest, arm="left", **TURN, **checks)
    for sim, result in ((env, dual), (other, single)):
        assert result["reached"] and len(sim.actions) == preview["paired_targets"]
        assert sim.joints["left"] == pytest.approx(preview["final_joints"]["left"])


def test_loaded_turn_blocks_before_dispatch_when_post_also_hits_payload():
    # The post now obstructs the gripper on one branch and the payload on the other.
    env, host, rest, checks = _turn_with_post(-.38)
    preview = tools.preview_both(host, rest, **segment(TURN), **checks)
    route = tools.preview_routes(host, rest, [[segment(TURN)]], **checks)["routes"][0]
    for plan in (preview, route):
        assert not plan["feasible"] and plan["collision"]["obstacle"] == "post"
    dual = tools.move_both(host, rest, **segment(TURN), **checks)
    single = tools.move_pose(host, rest, arm="left", **TURN, **checks)
    for result in (dual, single):
        assert result["blocked"] and result["steps_used"] == 0
        assert result["collision"]["obstacle"] == "post"
    assert not env.actions


def test_loaded_turn_never_substitutes_a_swing_for_a_required_line():
    env, host, rest, checks = _turn_with_post(-.40)
    line = dict(TURN, path="line")
    preview = tools.preview_both(host, rest, **segment(line), **checks)
    assert not preview["feasible"] and preview["collision"]["obstacle"] == "post"
    assert tools.move_pose(host, rest, arm="left", **line, **checks)["blocked"]
    assert not env.actions


def test_loaded_fallback_keeps_the_other_arm_and_projects_the_next_segment():
    env, host, rest, checks = _turn_with_post(-.40)
    first = dict(left=TURN, right=dict(xyz=[.25, -.15, .93], pitch=90))
    second = dict(left=dict(hold=True), right=dict(xyz=[.25, -.15, .95]))
    plan = tools.preview_both(host, rest, **first, **checks)
    route = tools.preview_routes(host, rest, [[first, second]], **checks)["routes"][0]
    assert plan["predicted_reached"] and route["predicted_reached"] and not env.actions
    assert plan["joint_targets"]["left"] > plan["joint_targets"]["right"] > 1
    assert tools.move_both(host, rest, **first, **checks)["reached"]
    for arm in kin.ARMS:
        assert env.joints[arm] == pytest.approx(plan["final_joints"][arm])
    assert tools.move_both(host, rest, **second, **checks)["reached"]
    assert len(env.actions) == route["paired_targets"]


def test_normal_line_reuses_existing_seed_search_without_extra_route_scoring(monkeypatch):
    env, host, rest = setup_arm(LIMIT)
    env.joints["left"][5] = 2.
    target = dict(xyz=(kin.tcp(kin.fk("left", env.joints["left"])) + [0, 0, .005]).tolist())
    calls = []
    solve = kin.solve

    def record(*args, **kwargs):
        calls.append(args[2])
        return solve(*args, **kwargs)

    monkeypatch.setattr(kin, "solve", record)
    monkeypatch.setattr(tools, "_path_travel", lambda *_: pytest.fail("unexpected branch scoring"))
    result = tools.preview_both(host, rest, **segment(target), loaded_arms=LOADED)
    assert result["predicted_reached"]
    # Current, one wrist alternative, initial joints, six perturbations, one line sample.
    assert len(calls) == 10
