"""The host's own RoboDojo kinematics and tools, against recorded poses and a joint-level fake."""

from __future__ import annotations

import math
from typing import Any

import pytest

np = pytest.importorskip("numpy")

from GCWM.hosts import robodojo_kinematics as kin  # noqa: E402
from GCWM.hosts import robodojo_tools as tools  # noqa: E402
from GCWM.robodojo import _move_args, gripper_angles  # noqa: E402

#: (arm, the six joints, the reported end-effector pose [x, y, z, w, qx, qy, qz]) from RoboDojo
#: runs: the start pose and three far from it per arm.
RECORDED = [
    ("left", [0, 0, 0, 0, 0, 0], [-0.299529, -0.3523, 0.9215, 0.707, 0, 0, 0.707214]),
    (
        "left",
        [-0.463398, 1.478828, 1.433324, -1.684324, 0.396853, 0.65755],
        [-0.187647, -0.251156, 1.079924, 0.743492, -0.295802, 0.598789, 0.034236],
    ),
    (
        "left",
        [-0.992635, 1.840495, 1.219056, -0.865604, 0.10427, 0.155253],
        [-0.021588, -0.272402, 0.926642, 0.730915, -0.170437, 0.649313, 0.12291],
    ),
    (
        "left",
        [0.050997, 0.215586, 0.163312, -0.364276, 0.171936, -0.743844],
        [-0.299566, -0.352105, 0.926144, 0.623485, -0.416651, -0.115607, 0.651386],
    ),
    ("right", [0, 0, 0, 0, 0, 0], [0.300471, -0.3523, 0.9215, 0.707, 0, 0, 0.707214]),
    (
        "right",
        [4.589652, 0.134254, 1.759569, 1.221606, -1.130783, -0.163558],
        [-0.081483, -0.377174, 1.165678, 0.080724, -0.58861, -0.80436, 0.005223],
    ),
    (
        "right",
        [-0.163935, 2.309968, 1.016312, 1.604508, -0.169491, -0.958521],
        [0.362536, -0.044351, 0.869725, 0.659467, -0.241512, -0.434965, 0.563543],
    ),
    (
        "right",
        [-0.262874, 1.693729, 1.048803, -0.924472, -0.00046, 0.932941],
        [0.373659, -0.177829, 0.928281, 0.694764, -0.13139, 0.694625, 0.132421],
    ),
]


def _pose(xyz, pitch, yaw, roll=0.0):
    t = np.eye(4)
    t[:3, :3] = kin.orientation(pitch, yaw, roll)
    t[:3, 3] = xyz
    return t


# -- kinematics ------------------------------------------------------------------


def test_fk_reproduces_the_poses_the_simulator_reported():
    for arm, q, pose in RECORDED:
        t = kin.fk(arm, q)
        assert np.linalg.norm(t[:3, 3] - pose[:3]) < 0.001, (arm, q)
        assert kin.rotation_error(t[:3, :3], kin.rot_from_quat(pose[3:])) < 0.5, (arm, q)
    start = kin.fk("left", [0] * 6)
    assert kin.angles(start[:3, :3]) == pytest.approx((0, 0, 0), abs=0.1)  # level, away
    assert kin.tcp(start) == pytest.approx((-0.2995, -0.2073, 0.9215), abs=1e-3)


def test_angles_are_the_convention_the_robot_reports():
    rng = np.random.default_rng(3)
    for _ in range(200):
        pitch, yaw, roll = rng.uniform(-85, 85), rng.uniform(-179, 179), rng.uniform(-179, 179)
        rot = kin.orientation(pitch, yaw, roll)
        assert kin.angles(rot) == pytest.approx((pitch, yaw, roll), abs=1e-6)
        assert gripper_angles(kin.quat_wxyz(rot)) == pytest.approx((pitch, yaw, roll), abs=1e-4)
    down = kin.orientation(90, 30, 0)
    assert down[:, 0] == pytest.approx((0, 0, -1), abs=1e-9)  # pointing straight down
    # the fingers close along the line at ``yaw`` from +x: grasp_yaw is that line
    assert abs(down[:, 1] @ (math.cos(math.radians(30)), math.sin(math.radians(30)), 0)) == (
        pytest.approx(1.0)
    )
    level = kin.orientation(0, 90, 0)
    assert level[:, 0] == pytest.approx((-1, 0, 0), abs=1e-9)  # yaw +90: towards the robot's left


def test_ik_solves_top_grasps_in_front_of_each_arm():
    for arm, x in (("left", -0.2), ("right", 0.2)):
        for yaw in (0.0, 45.0, 90.0):
            target = _pose((x, -0.15, 0.82), 90, yaw)
            res = kin.best_solution(arm, target, [0.0] * 6)
            assert res.ok and not res.collides, (arm, yaw, res)
            end = kin.fk(arm, res.q)
            assert np.linalg.norm(kin.tcp(end) - target[:3, 3]) < 0.002
            assert kin.rotation_error(end[:3, :3], target[:3, :3]) < 1.0


def test_line_path_keeps_the_grasp_point_on_the_line():
    above = kin.best_solution("right", _pose((0.25, -0.15, 0.95), 90, 0), [0.0] * 6)
    q0 = above.q
    p0 = kin.tcp(kin.fk("right", q0))
    target = _pose(p0 + np.array([0.0, 0.05, -0.12]), 90, 0)  # a descent, pointing down
    ways, why = kin.line_path("right", q0, target)
    assert why is None and len(ways) == math.ceil(0.13 / 0.02)
    points = [kin.tcp(kin.fk("right", q)) for q in ways]
    direction = (target[:3, 3] - p0) / np.linalg.norm(target[:3, 3] - p0)
    for prev, point in zip([p0, *points], points, strict=False):
        assert np.linalg.norm(point - prev) <= 0.0205
        off = (point - p0) - ((point - p0) @ direction) * direction
        assert np.linalg.norm(off) < 0.003
    assert np.linalg.norm(points[-1] - target[:3, 3]) < 0.002


def test_poses_in_the_table_are_flagged():
    below = _pose((0.25, -0.15, kin.TABLE_Z - 0.02), 90, 0)
    res = kin.best_solution("right", below, [0.0] * 6)
    assert not res.ok or res.collides
    assert kin.clearance_violations("right", [0.0] * 6) == []


# -- a joint-level simulator fake ------------------------------------------------


class _SimArms:
    """Six-joint arms that turn each joint at most 0.2 rad per action, as RoboDojo's do.

    A gripper moves 0.3 of its range per action towards the command and, closing, stops at
    ``block[arm]`` (an object between the fingers).
    """

    def __init__(self, step_limit: int = 500) -> None:
        self.joints = {arm: [0.0] * 6 for arm in kin.ARMS}
        self.grip = {arm: 1.0 for arm in kin.ARMS}
        self.block: dict[str, float] = {}
        self.step_count, self.step_limit = 0, step_limit
        self.actions: list[dict[str, list[float]]] = []
        self.vision: dict[str, Any] = {}

    def get_obs(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for arm in kin.ARMS:
            state[f"{arm}_arm_joint_state"] = tuple(self.joints[arm])
            state[f"{arm}_ee_joint_state"] = [self.grip[arm]]
        return {"state": state, "vision": self.vision}

    def step(self, action: dict[str, list[float]]):
        self.actions.append(action)
        self.step_count += 1
        for arm in kin.ARMS:
            goal = action[f"{arm}_arm_joint_state"]
            self.joints[arm] = [
                now + max(-0.2, min(0.2, g - now))
                for now, g in zip(self.joints[arm], goal, strict=True)
            ]
            want = action[f"{arm}_ee_joint_state"][0]
            now = self.grip[arm]
            nxt = now + max(-0.3, min(0.3, want - now))
            if want < now and arm in self.block:
                nxt = max(nxt, self.block[arm])
            self.grip[arm] = nxt
        status = {"step": self.step_count, "step_limit": self.step_limit}
        return self.get_obs(), 0.0, False, {"status": status}


class _Primitives:
    def __init__(self, env: _SimArms, sam3: Any = None) -> None:
        self.env = env
        self.sam3_client = sam3
        self._last_obs = None
        self.checked = 0

    def _check_cancelled(self) -> None:
        self.checked += 1


@pytest.fixture
def sim():
    env = _SimArms()
    return env, _Primitives(env), {arm: [0.0] * 6 for arm in kin.ARMS}


def _now(env: _SimArms, arm: str) -> np.ndarray:
    return kin.fk(arm, env.joints[arm])


def _at_table_edge(sim, arm="left", clearance=.00199):
    env, prims, _ = sim
    z = kin.TABLE_Z + kin.TIP_OFFSET - kin.TCP_OFFSET + clearance
    target = _pose([-.214 if arm == "left" else .214, -.079, z], 90, 82)
    seed = kin.best_solution(arm, target, [0.] * 6)
    result = kin.solve(arm, target, seed.q, pos_tol=1e-8, rot_tol_deg=1e-6)
    assert result.ok and kin.clearance_violations(arm, result.q) == ["fingertips"]
    env.joints[arm] = result.q
    env.grip[arm] = .429
    prims._grip_commands = {arm: .398}
    prims._grip_readback = {arm: .429}
    prims._last_obs = env.get_obs()
    return target[:3, 3]


@pytest.mark.parametrize("arm", kin.ARMS)
@pytest.mark.parametrize("clearance", [.00199, .0016])
def test_table_margin_allows_only_checked_lift_from_feedback(sim, arm, clearance):
    env, prims, home = sim
    xyz = _at_table_edge(sim, arm, clearance)
    spec = dict(xyz=xyz + [0, 0, .055], path="line", gripper=0)
    pair = {a: spec if a == arm else dict(hold=True) for a in kin.ARMS}
    assert tools.preview_both(prims, home, **pair)["feasible"]
    assert not env.actions
    assert tools.move_both(prims, home, **pair)["reached"]
    assert all(step[f"{arm}_ee_joint_state"] == [.398] for step in env.actions)
    assert not kin.clearance_violations(arm, env.joints[arm])


def test_table_margin_home_can_lift_but_not_through_obstacle(sim):
    env, prims, home = sim
    _at_table_edge(sim)
    assert tools.home(prims, home, preview=True)["feasible"]
    scene = {}
    pose = _now(env, "left")
    kin.update_scene(scene, "protect", name="fixture", size=[.005] * 3, margin=0,
                     center=pose[:3, 3] + [0, 0, .04])
    refused = tools.home(prims, home, scene=scene)
    assert "fixture" in refused["reason"] and not env.actions
    assert tools.home(prims, home)["reached"] and env.actions


@pytest.mark.parametrize("offset,grip", [
    ([0, 0, 0], 0), ([0, 0, -.01], 0), ([.02, 0, .005], 0),
    ([0, 0, .055], 1), ([0, 0, .055], -1),
])
def test_table_margin_keeps_stationary_descent_sideways_and_jaw_guards(sim, offset, grip):
    env, prims, home = sim
    xyz = _at_table_edge(sim)
    pair = dict(left=dict(xyz=xyz + offset, gripper=grip, path="line"), right=dict(hold=True))
    assert not tools.preview_both(prims, home, **pair)["feasible"]
    assert not tools.move_both(prims, home, **pair)["reached"]
    assert not env.actions


def test_table_margin_lift_rejects_intersecting_hand_and_new_low_target(sim):
    env, prims, home = sim
    xyz = _at_table_edge(sim, clearance=.0014)
    assert not tools.home(prims, home)["reached"] and not env.actions
    xyz = _at_table_edge(sim)
    low = env.joints.copy()
    ways, why = kin.line_path("left", low["left"], _pose(xyz + [0, 0, .02], 90, 82))
    assert why is None
    high = dict(low, left=ways[-1])
    assert "table" in kin.pair_path_issue(high, low)


def test_table_margin_lift_cannot_clip_the_side_of_the_table(sim):
    _, _, home = sim
    start = kin.solve("left", _pose([0, -.60955, .776], 90, 0),
                      [-2.06, 2.05, 1.5, -1, 0, -2.06], pos_tol=1e-8, rot_tol_deg=1e-6)
    end = kin.solve("left", _pose([0, -.60805, .786], 90, 0), start.q,
                    pos_tol=1e-8, rot_tol_deg=1e-6)
    assert start.ok and end.ok
    spans = dict(left=(.429, .429), right=(1., 1.))
    boxes = kin._hand_boxes(spans["left"])
    assert not kin._hand_hits_table(kin.fk("left", start.q), boxes)
    assert not kin._hand_hits_table(kin.fk("left", end.q), boxes)
    mid = np.array(start.q) + .1 * np.subtract(end.q, start.q)
    assert kin._hand_hits_table(kin.fk("left", mid), boxes)
    issue = kin.pair_path_issue(dict(home, left=start.q), dict(home, left=end.q), spans, retained=("left",))
    assert "table" in issue


@pytest.mark.parametrize("clearance", [.00199, .00201, .0021, .0023])
def test_table_margin_tilted_pad_can_lift_on_both_sides_of_threshold(sim, clearance):
    env, prims, home = sim
    z = kin.TABLE_Z + (kin.TIP_OFFSET - kin.TCP_OFFSET) * math.sin(math.radians(88)) + clearance
    pose = _pose([-.214, -.079, z], 88, 82)
    result = kin.solve("left", pose, [-.2267, 2.05, 1.5, -1.02, 0, -1.66],
                       pos_tol=1e-8, rot_tol_deg=1e-5)
    assert result.ok
    env.joints["left"] = result.q
    env.grip["left"] = .429
    pair = dict(left=dict(xyz=pose[:3, 3] + [0, 0, .055], path="line"), right=dict(hold=True))
    assert tools.preview_both(prims, home, **pair)["feasible"]
    assert tools.move_both(prims, home, **pair)["reached"]


@pytest.mark.parametrize("register", [False, True])
def test_table_margin_single_arm_requires_keep_even_without_scene(sim, register):
    env, prims, home = sim
    xyz = _at_table_edge(sim)
    scene = {}
    if register:
        kin.update_scene(scene, "protect", name="part", size=[.01] * 3, margin=0, center=xyz)
    contact = dict(arm="left", obstacle="part", body="gripper", start=0) if register else None
    assert tools.grip(prims, arm="left", scene=scene, contact=contact)["blocked"]
    assert tools.wait(prims, scene=scene)["blocked"]
    args = dict(xyz=xyz + [0, 0, .055], arm="left", path="line", scene=scene, contact=contact)
    assert tools.move_pose(prims, home, gripper=-1, **args)["blocked"]
    assert not env.actions
    assert tools.move_pose(prims, home, gripper=0, **args)["reached"]


@pytest.mark.parametrize("path", ["line", "joint"])
def test_speed_preserves_waypoints_and_partial_opening(sim, path):
    env, prims, start = sim
    # Start away from the straight-arm singularity.
    spec = dict(xyz=[.25, -.15, .93], pitch=90)
    assert tools.move_pose(prims, start, **spec)["reached"]
    q = env.joints["right"].copy()
    env.actions.clear()
    spec = dict(xyz=[.25, -.15, .87], path=path, gripper=-1, opening=.45)
    assert tools.move_pose(prims, start, **spec)["reached"]
    normal = env.actions.copy()
    env.actions.clear()
    env.joints["right"] = q
    assert tools.move_pose(prims, start, speed=.5, **spec)["reached"]
    assert len(env.actions) == 2 * len(normal)
    assert env.actions[1::2] == normal
    assert all(a["right_ee_joint_state"] == [.45] for a in env.actions)


def test_insert_tracks_sideways_tip_and_stops_on_stall(sim):
    env, prims, start = sim
    assert tools.move_pose(prims, start, [.25, -.15, .93], pitch=90)["reached"]
    tcp = kin.tcp(_now(env, "right"))
    offset = np.array([.01, .02, -.03])
    entry = tcp + offset + [0., .015, 0.]
    args = dict(arm="right", entry_xyz=entry, direction=[0., 1., 0.], depth=.02,
                tip_offset=offset, speed=.25, tolerance=.003)
    before = len(env.actions)
    preview = tools.insert(prims, **args, preview=True)
    assert preview["feasible"] and len(env.actions) == before
    actual = tools.insert(prims, **args)
    assert actual["reached"] and actual["steps_used"] == preview["planned_steps"]
    assert actual["estimated_depth"] == pytest.approx(.02, abs=.003)
    assert kin.tcp(_now(env, "right")) == pytest.approx(tcp + [0., .035, 0.], abs=.003)
    env.joints["right"] = list(kin.best_solution("right", _pose(tcp, 90, 0), start["right"]).q)
    frozen = env.joints["right"].copy()
    step = env.step

    def stalled(action):
        result = step(action)
        env.joints["right"] = frozen.copy()
        return result

    env.step = stalled
    outcome = tools.insert(prims, **args)
    assert not outcome["reached"] and "stalled" in outcome["reason"]


def test_move_both_overlaps_paths_and_holds_shorter_arm(sim):
    env, prims, start = sim
    specs = {"left": dict(xyz=[-0.25, -0.15, 0.90], pitch=90, yaw=0),
             "right": dict(xyz=[0.25, 0.0, 0.95], pitch=45)}
    single = {}
    for arm, spec in specs.items():
        alone = _SimArms()
        result = tools.move_pose(_Primitives(alone), start, arm=arm, **spec)
        assert result["reached"]
        single[arm] = alone.actions
    pair = tools.move_both(prims, start, **specs)
    assert pair["reached"] and not pair["blocked"], pair
    assert len(single["left"]) != len(single["right"])
    assert pair["steps_used"] == len(env.actions) == max(map(len, single.values()))
    for i, action in enumerate(env.actions):
        for arm, trace in single.items():
            key = f"{arm}_arm_joint_state"
            assert action[key] == pytest.approx(trace[min(i, len(trace) - 1)][key])


def test_move_both_refuses_both_before_acting(sim):
    env, prims, start = sim
    result = tools.move_both(prims, start, {"gripper": 1}, {"xyz": [10, 0, 1]})
    assert result["blocked"] and "right" in result["reason"]
    same = dict(xyz=[0, -0.15, 0.90], pitch=90, yaw=0)
    result = tools.move_both(prims, start, same, same)
    assert "too close" in result["reason"] and result["steps_used"] == 0
    assert env.actions == []


def _high_line_targets(pitch, *, left=None, right=None):
    common = dict(path="line", pitch=pitch, roll=0)
    return {
        "left": _move_args([-.28, -.235, 1.], yaw=9, **common, **(left or {})),
        "right": _move_args([.29, -.25, 1.], yaw=18, **common, **(right or {})),
    }


def test_feasible_line_that_misses_both_targets_is_blocked_before_motion(sim):
    env, prims, start = sim
    specs = _high_line_targets(90)
    pair = tools.preview_both(prims, start, **specs)
    route = tools.preview_routes(prims, start, [[specs]])["routes"][0]
    assert route["failed_segment"] == 0
    for preview in (pair, route):
        assert preview["feasible"] and preview["approximate"]
        assert preview["predicted_reached"] is False
        for arm, mm, deg in (("left", 16.14, 3.88), ("right", 18.44, 4.42)):
            assert preview[arm]["position_error_mm"] == pytest.approx(mm, abs=.1)
            assert preview[arm]["angle_error_deg"] == pytest.approx(deg, abs=.1)
    assert not env.actions

    both = tools.move_both(prims, start, **specs)
    single = tools.move_pose(prims, start, arm="left", **specs["left"])
    for result in (both, single):
        assert result["blocked"] is True and result["reached"] is False
        assert result["steps_used"] == 0 and "mm" in result["reason"]
    assert not env.actions


@pytest.mark.parametrize(
    ("pitch", "approximate", "left_limits"),
    [
        (85, False, None),
        (87, True, None),
        # The right arm would fail if it inherited the left arm's tighter limits.
        (87, True, dict(position_tol_mm=6, angle_tol_deg=1.5)),
    ],
)
def test_line_within_each_arms_tolerances_executes(sim, pitch, approximate, left_limits):
    env, prims, start = sim
    specs = _high_line_targets(pitch, left=left_limits)
    preview = tools.preview_both(prims, start, **specs)
    assert preview["feasible"] and preview["predicted_reached"]
    assert preview["approximate"] is approximate
    assert not env.actions
    result = tools.move_both(prims, start, **specs)
    assert result["reached"] and not result["blocked"]
    assert result["steps_used"] == len(env.actions) > 0
    for arm, spec in specs.items():
        endpoint = _now(env, arm)
        error_mm = 1000 * np.linalg.norm(kin.tcp(endpoint) - spec["xyz"])
        target = kin.orientation(pitch, spec["yaw"], spec["roll"])
        error_deg = kin.rotation_error(endpoint[:3, :3], target)
        assert preview[arm]["position_error_mm"] == pytest.approx(error_mm, abs=.01)
        assert preview[arm]["angle_error_deg"] == pytest.approx(error_deg, abs=.01)


@pytest.mark.parametrize("tolerance", [dict(position_tol_mm=6), dict(angle_tol_deg=1.5)])
def test_tighter_right_tolerance_blocks_both_arms_and_single_move(sim, tolerance):
    env, prims, start = sim
    # At 87 degrees only the right endpoint misses these limits (7.70 mm, 2.07 deg).
    specs = _high_line_targets(87, right=tolerance)
    preview = tools.preview_both(prims, start, **specs)
    assert preview["feasible"] and not preview["predicted_reached"]
    both = tools.move_both(prims, start, **specs)
    assert "right" in both["reason"]
    single = tools.move_pose(prims, start, arm="right", **specs["right"])
    for result in (both, single):
        assert result["blocked"] and not result["reached"] and result["steps_used"] == 0
    assert not env.actions


@pytest.mark.parametrize("paired", [False, True])
def test_measured_arrival_respects_strict_angle_after_passing_preflight(sim, monkeypatch, paired):
    env, prims, start = sim
    target = _high_line_targets(85, right=dict(angle_tol_deg=.26))["right"]
    hold = dict(hold=True)
    predicted = tools.preview_both(prims, start, hold, target)
    assert predicted["predicted_reached"] and not env.actions
    step = env.step

    def track_with_small_error(command):
        _, reward, done, info = step(command)
        env.joints["right"][0] += .004  # Small joint drift after the command is sent.
        return env.get_obs(), reward, done, info

    monkeypatch.setattr(env, "step", track_with_small_error)
    if paired:
        result = tools.move_both(prims, start, hold, target)["right"]
    else:
        result = tools.move_pose(prims, start, arm="right", **target)
    assert env.actions and not result["reached"]
    assert .26 < result["orientation_error_deg"] < 5


def test_move_both_preserves_squeeze_and_stops_on_truncation(sim):
    env, prims, start = sim
    env.block["left"] = 0.2
    tools.grip(prims, arm="left", gripper=1)
    env.actions.clear()
    env.step_limit = env.step_count + 3
    pair = tools.move_both(prims, start, dict(xyz=[-0.25, -0.15, 0.90], pitch=90),
                           dict(gripper=-1, opening=0.5))
    assert pair["steps_used"] == len(env.actions) == 3
    assert not pair["reached"] and pair["reason"] == "episode ended"
    assert all(a["left_ee_joint_state"] == [0.0] for a in env.actions)
    assert pair["right"]["opening"] == pytest.approx(0.5)


def test_close_hands_distinguish_tip_clearance_and_opening_stroke():
    left = np.eye(4)
    right = np.diag([-1., -1., 1., 1.])
    closed = kin._hand_boxes((0., 0.))
    stroke = kin._hand_boxes((0., 1.))
    # Opposed tips with a 14 mm gap. Old wrist spheres overlapped here.
    right[:3, 3] = (.330, 0., 0.)
    assert not kin._hands_overlap(left, stroke, right, stroke)
    right[:3, 3] = (.306, 0., 0.)
    assert kin._hands_overlap(left, closed, right, closed)
    right[1, 3] = .035
    assert not kin._hands_overlap(left, closed, right, closed)
    assert kin._hands_overlap(left, closed, right, stroke)


def test_tilted_fingers_can_hit_table_even_when_center_is_clear():
    pose = np.eye(4)
    pose[:3, :3] = kin.orientation(45, 0, 90)
    pose[2, 3] = kin.TABLE_Z + .135
    assert not kin._hand_hits_table(pose, kin._hand_boxes((0., 0.)))
    assert kin._hand_hits_table(pose, kin._hand_boxes((0., 1.)))


def test_pair_checks_between_clear_endpoints():
    # Both wrists sweep through the middle of the workspace at the same time.
    def pose(offset):
        return {arm: [yaw + offset, 2.23, 2.28, -1.62, 0, yaw]
                for arm, yaw in (("left", -0.785), ("right", 0.785))}

    start, end = pose(-1), pose(1)
    assert not kin.pair_path_issue(start, start)
    assert not kin.pair_path_issue(end, end)
    assert "too close" in kin.pair_path_issue(start, end)


def test_move_both_pauses_partner_when_one_arm_stalls(sim):
    env, prims, start = sim
    step = env.step

    def stalled(action):
        result = step(action)
        env.joints["left"] = [0.0] * 6
        return result

    env.step = stalled
    result = tools.move_both(prims, start, dict(xyz=[-0.25, -0.15, 0.90], pitch=90),
                             dict(xyz=[0.25, 0.0, 0.95], pitch=45))
    assert result["blocked"] and "left" in result["reason"]
    assert result["left"]["blocked"]
    assert not result["reached"]
    assert env.actions[-1]["right_arm_joint_state"] == env.actions[-2]["right_arm_joint_state"]


def test_move_pose_points_down_over_a_spot_and_holds_the_other_arm(sim):
    env, prims, start = sim
    r = tools.move_pose(prims, start, [0.25, -0.15, 0.90], arm="right", pitch=90, yaw=0, gripper=-1)
    assert r["reached"] and r["ik_error"] is None and "blocked" not in r, r
    assert r["path"] in ("line", "joint") and r["steps_used"] == len(env.actions) == prims.checked
    assert r["dist_to_target_m"] <= 0.01 and r["orientation_error_deg"] <= 5.0
    assert r["final_angles"]["pitch"] == pytest.approx(90, abs=5)
    end = _now(env, "right")
    assert kin.tcp(end) == pytest.approx((0.25, -0.15, 0.90), abs=0.01)
    assert end[:3, 0] == pytest.approx((0, 0, -1), abs=0.09)
    for action in env.actions:
        assert action["left_arm_joint_state"] == [0.0] * 6  # the other arm holds
        assert action["right_ee_joint_state"] == [1.0]  # open, as commanded
        assert action["left_ee_joint_state"] == [1.0]  # the measured opening
    for a, b in zip(env.actions, env.actions[1:], strict=False):
        jump = max(
            abs(x - y)
            for x, y in zip(a["right_arm_joint_state"], b["right_arm_joint_state"], strict=True)
        )
        assert jump <= tools.JOINT_STEP_RAD + 1e-9
    # angles left out keep their value: a plain descent stays pointing down
    down = tools.move_pose(prims, start, [0.25, -0.15, 0.84], arm="right", path="line")
    assert (
        down["reached"]
        and down["path"] == "line"
        and down["steps_used"] <= 6 + tools.SETTLE_ACTIONS
    )
    assert down["target_angles"]["pitch"] == pytest.approx(90, abs=5)
    assert _now(env, "right")[:3, 0] == pytest.approx((0, 0, -1), abs=0.09)


def test_bottle_pick_preserves_roll_from_pregrasp_to_closure(sim):
    env, prims, start = sim
    hold = {"hold": True}
    # v108 dustbin L0 yellow bottle: the old planner picked roll=180 at this open pregrasp.
    pregrasp = dict(xyz=[.209, -.239, .85], pitch=5, yaw=90, roll=0, gripper=-1, opening=.907)
    want = kin.orientation(5, 90, 0)
    preview = tools.preview_both(prims, start, hold, pregrasp)
    assert preview["feasible"] and not env.actions
    planned = kin.fk("right", preview["final_joints"]["right"])
    assert kin.rotation_error(planned[:3, :3], want) < 1
    assert tools.move_both(prims, start, hold, pregrasp)["reached"]
    assert kin.rotation_error(_now(env, "right")[:3, :3], want) < 1

    count = len(env.actions)
    # At the recorded final entry a joint-space swing can meet the endpoint
    # but cannot hold this wrist orientation throughout the approach.
    long_entry = dict(xyz=[.124, -.239, .872], path="auto")
    preview = tools.preview_both(prims, start, hold, long_entry)
    assert not preview["feasible"] and "orientation" in preview["reason"]
    assert not tools.move_both(prims, start, hold, long_entry)["reached"]
    assert len(env.actions) == count
    # Omit all angles for the straight entry, then close without moving the wrist.
    entry = dict(xyz=[.15, -.239, .85], path="line")
    assert tools.move_both(prims, start, hold, entry)["reached"]
    env.block["right"] = .45
    assert tools.grip(prims, "right", 1)["holding"]
    for action in env.actions[count:]:
        rotation = kin.fk("right", action["right_arm_joint_state"])[:3, :3]
        assert kin.rotation_error(rotation, want) < 2


@pytest.mark.parametrize("arm,q,xyz,angles,turn", [
    ("right", [.106365, 1.297359, 1.317791, -1.591153, .000002, -.172585],
     [.25, -.236, .96], (60, 45, 80), 58.7),
    ("right", [.106365, 1.297359, 1.317791, -1.591153, .000002, -.172585],
     [.27, -.254, .93], (50, 105, -60), 150.9),
    ("right", [-.331940, 1.554025, 1.309953, -1.75, -.562008, 2.943295],
     [.27, -.25, .915], (28, 15, 45), 172.5),
    ("left", [-.046105, 2.254901, 2.265661, -1.581667, 0., -.054153],
     [-.27, -.05, .915], (28, -45, -45), 62.0),
])
def test_dual_load_view_turns_stop_before_dispatch(sim, arm, q, xyz, angles, turn):
    # v113 recorded lid placements. The second hand is occupied at each turn.
    env, prims, start = sim
    env.joints[arm] = q
    target = dict(xyz=xyz, pitch=angles[0], yaw=angles[1], roll=angles[2])
    segment = dict(left=dict(hold=True), right=dict(hold=True))
    segment[arm] = target
    both = ("left", "right")
    preview = tools.preview_both(prims, start, **segment, loaded_arms=both)
    route = tools.preview_routes(prims, start, [[segment]], loaded_arms=both)["routes"][0]
    for check in (preview, route):
        assert not check["feasible"] and "Both hands carry" in check["reason"]
    assert route["failed_segment"] == 0
    pair = tools.move_both(prims, start, **segment, loaded_arms=both)
    single = tools.move_pose(prims, start, arm=arm, **target, loaded_arms=both)
    for result in (pair, single):
        assert result["blocked"] and not result["reached"] and result["steps_used"] == 0
        assert "Both hands carry" in result["reason"]
    assert single["orientation_error_deg"] == pytest.approx(turn, abs=.1)
    assert not env.actions


def test_dual_load_turn_uses_physical_rotation_and_projected_start(sim):
    env, prims, start = sim
    held = dict(hold=True)
    both = ("left", "right")
    goal = dict(xyz=[.25, -.15, .95], pitch=35, yaw=0, roll=0)
    first = dict(left=held, right=goal)
    second = dict(left=held, right=dict(goal, roll=360))
    change = dict(left=held, right=dict(goal, pitch=-25))
    same, turned = tools.preview_routes(prims, start, [[first, second], [first, change]],
                                        loaded_arms=both)["routes"]
    assert same["feasible"] and same["predicted_reached"]
    assert not turned["feasible"] and turned["failed_segment"] == 1
    assert "Both hands carry" in turned["reason"]
    assert tools.preview_both(prims, start, held, dict(goal, pitch=90), loaded_arms=("right",))["feasible"]
    assert tools.move_both(prims, start, **first, loaded_arms=both)["reached"]
    assert tools.move_pose(prims, start, arm="right", xyz=[.25, -.15, .96], loaded_arms=both)["reached"]
    count = len(env.actions)
    miss = tools.move_pose(prims, start, arm="right", xyz=[3., 0., .9], pitch=0,
                           loaded_arms=both)
    assert not miss["reached"] and miss["ik_error"] and len(env.actions) == count


def test_preview_reports_half_turn_as_an_alternative_only(sim):
    env, prims, start = sim
    hold = {"hold": True}
    arm, joints, _ = RECORDED[-1]
    env.joints[arm] = joints.copy()
    pose = _now(env, arm)
    xyz = (kin.tcp(pose) - [.04, 0, 0]).tolist()
    pitch, yaw, roll = kin.angles(pose[:3, :3])
    target = dict(xyz=xyz, pitch=pitch, yaw=yaw, roll=roll + 180, path="line")

    preview = tools.preview_both(prims, start, hold, target)
    assert not preview["feasible"] and "right roll=0" in preview["reason"]
    route = tools.preview_routes(prims, start, [[dict(left=hold, right=target)]])["routes"][0]
    assert not route["feasible"] and route["failed_segment"] == 0
    assert "right roll=0" in route["reason"]
    actual = tools.move_both(prims, start, hold, target)
    assert not actual["reached"] and actual["steps_used"] == 0
    single = tools.move_pose(prims, start, arm=arm, **target)
    assert not single["reached"] and single["steps_used"] == 0
    assert not env.actions
    assert tools.preview_both(prims, start, hold, {**target, "roll": roll})["feasible"]

    # A nearly open gripper can still support a wide load. Its two orientations
    # are physically different; preview must not suggest exchanging the jaws.
    prims._holds = {}
    tools.hold(prims, arm)
    loaded = tools.preview_both(prims, start, hold, target)
    assert not loaded["feasible"] and "right roll=0" not in loaded["reason"]


def test_preview_suggests_half_turn_for_a_feasible_path_outside_angle_tolerance(sim):
    env, prims, start = sim
    target = dict(xyz=[.25, 0, .95], pitch=45, yaw=0, roll=175, angle_tol_deg=.2)
    segment = dict(left={"hold": True}, right=target)
    alternative = dict(segment, right=dict(target, roll=-5))

    pair = tools.preview_both(prims, start, **segment)
    routes = tools.preview_routes(prims, start, [[segment], [alternative]])["routes"]
    for preview in (pair, routes[0]):
        assert preview["feasible"] and not preview["predicted_reached"]
        assert preview["right"]["angle_error_deg"] > target["angle_tol_deg"]
        assert "right roll=-5" in preview["reason"]
    assert routes[0]["failed_segment"] == 0
    assert routes[1]["predicted_reached"]
    assert target["roll"] == 175
    assert tools.move_both(prims, start, **segment)["blocked"]
    assert not env.actions


def test_move_pose_never_swaps_the_fingers_of_a_gripper_that_holds_something(sim):
    env, prims, start = sim
    assert tools.move_pose(prims, start, [0.25, -0.15, 0.90], arm="right", pitch=90, yaw=0)[
        "reached"
    ]
    env.block["right"] = 0.40  # an object between the fingers
    assert tools.grip(prims, "right", 1)["holding"]
    wrist = env.joints["right"][5]
    turn = tools.move_pose(prims, start, [0.25, -0.15, 0.90], arm="right", pitch=90, yaw=90)
    assert turn["reached"] and "note" not in turn
    assert abs(env.joints["right"][5] - wrist) == pytest.approx(math.pi / 2, abs=0.1)  # turned


def test_move_pose_refuses_what_it_cannot_do_and_moves_nothing(sim):
    env, prims, start = sim
    far = tools.move_pose(prims, start, [1.5, 0.0, 0.9], arm="right")
    assert far["reached"] is False and far["steps_used"] == 0 and far["path"] is None
    assert far["ik_error"].startswith("out of reach") and env.actions == []
    assert far["final_xyz"] == pytest.approx(kin.tcp(_now(env, "right")), abs=1e-3)
    sunk = tools.move_pose(prims, start, [0.25, -0.15, kin.TABLE_Z - 0.03], arm="right", pitch=90)
    assert sunk["reached"] is False and sunk["ik_error"] and env.actions == []
    line = tools.move_pose(prims, start, [1.5, 0.0, 0.9], arm="right", path="line")
    assert line["ik_error"].startswith("out of reach")  # the target itself, not the line
    assert "error" in tools.move_pose(prims, start, [0, 0, 1], arm="middle")
    assert "error" in tools.move_pose(prims, start, [0, 0, 1], path="curve")
    assert "error" in tools.move_pose(prims, start, [0, 1], arm="left")
    assert env.actions == []


def test_move_pose_names_what_is_reachable_instead_and_takes_a_near_miss(sim):
    env, prims, start = sim
    high = tools.move_pose(prims, start, [0.30, -0.10, 1.00], arm="right", pitch=90, yaw=0)
    assert high["steps_used"] == 0 and env.actions == []  # straight down is out of reach at z 1.0
    assert high["ik_error"].startswith("out of reach")
    assert "reachable instead: pitch=" in high["ik_error"]
    # a pose the arm misses by a centimetre is taken, and the result says so
    near = None
    for y in np.arange(0.0, 0.2, 0.005):
        t = _pose((0.30, y, 0.80), 90, 0)
        res = kin.best_solution("right", t, [0.0] * 6, extra_seeds=[[0.0] * 6])
        if not res.ok and res.pos_err_m <= 0.012 and res.rot_err_deg <= 5 and not res.collides:
            near = float(y)
            break
    assert near is not None
    r = tools.move_pose(prims, start, [0.30, near, 0.80], arm="right", pitch=90, yaw=0)
    assert r["ik_error"] is None and "closest one" in r["note"] and r["steps_used"] > 0
    assert r["dist_to_target_m"] <= 0.013


def test_move_pose_reports_an_arm_that_was_stopped(sim):
    env, prims, start = sim
    stuck = env.step

    def held_back(action):  # something stops joint 2 of the right arm
        joint = env.joints["right"][1]
        out = stuck(action)
        env.joints["right"][1] = joint
        return out

    env.step = held_back
    r = tools.move_pose(prims, start, [0.25, -0.15, 0.90], arm="right", pitch=90, path="joint")
    assert r["reached"] is False and "something is in the way" in r["blocked"]


def test_keep_squeezes_what_the_last_command_closed_on(sim):
    env, prims, start = sim
    env.block["right"] = 0.40
    assert tools.grip(prims, "right", 1)["holding"]  # fingers stopped at 0.40
    before = len(env.actions)
    assert tools.move_pose(prims, start, [0.25, -0.15, 0.95], arm="right", pitch=90)["reached"]
    keep = [a["right_ee_joint_state"] for a in env.actions[before:]]
    assert keep and all(k == [0.0] for k in keep)  # still commanded closed, not 0.40
    assert all(a["left_ee_joint_state"] == [1.0] for a in env.actions[before:])  # never commanded
    # someone else (the VLA) opened it fully in between: follow, do not close it again
    env.grip["right"] = 1.0
    del env.block["right"]
    tools.move_pose(prims, start, [0.25, -0.15, 0.92], arm="right", path="line")
    assert env.actions[-1]["right_ee_joint_state"] == [1.0]


def test_grip_opens_part_way_and_keep_holds_that_opening(sim):
    env, prims, start = sim
    tools.grip(prims, "right", 1)
    half = tools.grip(prims, "right", -1, opening=0.5)
    assert half["gripper"] == "open" and half["opening"] == pytest.approx(0.5)
    assert half["width_m"] is None and not half["holding"]
    tools.move_pose(prims, start, [0.25, -0.15, 0.90], arm="right", pitch=90)
    assert env.actions[-1]["right_ee_joint_state"] == [0.5]
    assert "error" in tools.grip(prims, "right", 1, opening=0.5)  # a close takes no opening
    assert "error" in tools.grip(prims, "right", -1, opening=0.0)
    assert "error" in tools.grip(prims, "right", -1, opening="wide")


def test_short_paired_move_keeps_opening_during_next_approach(sim):
    env, prims, start = sim
    assert tools.move_pose(prims, start, [.25, -.15, .93], pitch=90)["reached"]
    xyz = kin.tcp(_now(env, "right"))
    target = .8796296296296297
    env.grip["right"] = .43257
    paired = tools.move_both(prims, start, {"hold": True},
                             {"xyz": xyz.tolist(), "gripper": -1, "opening": target})
    assert paired["reached"] and paired["steps_used"] == 1
    assert env.grip["right"] == pytest.approx(.73257)
    env.actions.clear()
    assert tools.move_pose(prims, start, xyz - [0, 0, .03], arm="right")["reached"]
    assert env.actions and all(a["right_ee_joint_state"] == [target] for a in env.actions)
    assert env.grip["right"] == pytest.approx(target)


@pytest.mark.parametrize("supported", [False, True])
def test_pause_open_freezes_one_gap_during_wait_and_observation(sim, supported):
    env, prims, start = sim
    prims._holds = {}
    env.block["left"] = .4
    tools.grip(prims, "left", 1)
    tools.grip(prims, "right", 1)
    assert tools.move_pose(prims, start, [.25, -.15, .93], pitch=90)["reached"]
    xyz = kin.tcp(_now(env, "right"))
    assert tools.move_pose(prims, start, xyz, gripper=-1)["steps_used"] == 1
    assert env.grip["right"] == pytest.approx(.3)
    if supported:
        tools.hold(prims, "right")
    before = env.step_count
    assert tools.pause_open(prims, "right")["opening"] == pytest.approx(.3)
    assert env.step_count == before
    assert tools.wait(prims, 4)["steps_used"] == 4
    assert tools.move_pose(prims, start, [-.25, -.15, .93], arm="left", pitch=90)["reached"]
    for action in env.actions[before:]:
        assert action["right_ee_joint_state"] == pytest.approx([.3])
        assert action["left_ee_joint_state"] == [0.]  # keep squeezing
    assert tools.grip(prims, "right", -1)["opening"] == 1.


def test_keep_respects_external_close_after_partial_open(sim):
    env, prims, start = sim
    assert tools.grip(prims, "right", -1, opening=.75)["opening"] == .75
    env.grip["right"] = env.block["right"] = .30  # an external controller grasped an object
    assert tools.move_pose(prims, start, [.25, -.15, .93], arm="right", pitch=90)["reached"]
    assert env.actions[-1]["right_ee_joint_state"] == [0.0]
    assert env.grip["right"] == .30


def test_lost_open_reply_keeps_measured_gap_and_other_arms_squeeze(sim, monkeypatch):
    env, prims, start = sim
    prims._holds = {}
    env.block["left"] = .4
    tools.grip(prims, "left", 1)
    tools.hold(prims, "left")
    tools.grip(prims, "right", 1)
    step = env.step

    def lose_reply(action):
        step(action)
        raise TimeoutError("reply lost after action")

    with monkeypatch.context() as patch:
        patch.setattr(env, "step", lose_reply)
        with pytest.raises(TimeoutError):
            tools.grip(prims, "right", -1, opening=.88)
    assert env.grip["right"] == pytest.approx(.3)
    assert tools.wait(prims, 1)["steps_used"] == 1
    assert env.actions[-1]["right_ee_joint_state"] == pytest.approx([.3])
    assert env.actions[-1]["left_ee_joint_state"] == [0.]
    assert "left" in prims._holds
    assert tools.move_pose(prims, start, [.25, -.15, .93], arm="right", pitch=90)["reached"]
    assert env.grip["right"] == pytest.approx(.3)


def test_unconfirmed_gap_with_stale_feedback_needs_explicit_target(sim, monkeypatch):
    env, prims, _ = sim
    tools.grip(prims, "right", 1)

    def lose_before_action(action):
        raise TimeoutError("delivery unknown")

    with monkeypatch.context() as patch:
        patch.setattr(env, "step", lose_before_action)
        with pytest.raises(TimeoutError):
            tools.grip(prims, "right", -1, opening=.88)
    previous = len(env.actions)
    with pytest.raises(RuntimeError, match="Unconfirmed right gripper command"):
        tools.wait(prims, 1)
    assert len(env.actions) == previous
    assert tools.grip(prims, "right", -1, opening=.88)["opening"] == pytest.approx(.88)


def test_lost_reply_during_unchanged_opening_retains_target(sim, monkeypatch):
    env, prims, start = sim
    assert tools.move_pose(prims, start, [.25, -.15, .93], pitch=90)["reached"]
    endpoint = kin.tcp(_now(env, "right"))
    tools.grip(prims, "right", 1)
    assert tools.move_both(prims, start, {"hold": True}, {
        "xyz": endpoint.tolist(), "gripper": -1, "opening": .88,
    })["steps_used"] == 1
    assert env.grip["right"] == pytest.approx(.3)
    step = env.step

    def lose_reply(action):
        step(action)
        raise TimeoutError("lost reply for KEEP")

    with monkeypatch.context() as patch:
        patch.setattr(env, "step", lose_reply)
        with pytest.raises(TimeoutError):
            tools.move_pose(prims, start, endpoint, arm="right")
    assert env.grip["right"] == pytest.approx(.6)
    assert tools.move_pose(prims, start, endpoint, arm="right")["reached"]
    assert env.actions[-1]["right_ee_joint_state"] == pytest.approx([.88])


def test_lost_paired_stroke_holds_each_changed_hand_at_its_observed_gap(sim, monkeypatch):
    env, prims, start = sim
    tools.grip(prims, "right", 1)
    tools.grip(prims, "left", -1)
    step = env.step

    def lose_pair_reply(action):
        step(action)
        raise TimeoutError("lost pair reply")

    with monkeypatch.context() as patch:
        patch.setattr(env, "step", lose_pair_reply)
        with pytest.raises(TimeoutError):
            tools.move_both(prims, start, {"gripper": 1}, {"gripper": -1, "opening": .88})
    assert tools.wait(prims, 1)["steps_used"] == 1
    assert env.actions[-1]["left_ee_joint_state"] == pytest.approx([.7])
    assert env.actions[-1]["right_ee_joint_state"] == pytest.approx([.3])


def test_grip_runs_a_full_stroke_and_reports_what_it_holds(sim):
    env, prims, _start = sim
    env.joints["left"] = [0.1, 0.2, 0.3, 0.0, 0.0, 0.0]
    empty = tools.grip(prims, "right", 1)
    assert empty["gripper"] == "closed" and empty["opening"] == 0.0
    assert empty["holding"] is None and empty["width_m"] is None
    assert empty["opening_before"] == 1.0
    assert 2 <= empty["steps_used"] <= tools.GRIP_MAX_ACTIONS
    assert empty["status"] == {"step": env.step_count, "step_limit": 500}
    for action in env.actions:  # neither arm moves
        assert action["left_arm_joint_state"] == [0.1, 0.2, 0.3, 0.0, 0.0, 0.0]
        assert action["right_arm_joint_state"] == [0.0] * 6
    opened = tools.grip(prims, "right", -1)
    assert opened["opening"] == 1.0 and not opened["holding"] and opened["width_m"] is None
    env.block["right"] = 0.30  # RoboDojo's 3.5 cm block held across two faces
    held = tools.grip(prims, "right", 1)
    assert held["holding"] and held["opening"] == pytest.approx(0.30)
    assert held["width_m"] == pytest.approx(0.035, abs=0.0005)
    tools.grip(prims, "right", -1)
    env.block["right"] = 0.433  # the same block across its diagonal
    assert tools.grip(prims, "right", 1)["width_m"] == pytest.approx(
        0.035 * math.sqrt(2), abs=0.0005
    )
    tools.grip(prims, "right", -1)
    env.block["right"] = 0.03  # something thin
    thin = tools.grip(prims, "right", 1)
    assert thin["holding"] and thin["width_m"] == pytest.approx(0.0056, abs=0.0005)
    assert "error" in tools.grip(prims, "right", 0)


def test_custom_joint_feedback_is_distinct_from_official_close(sim, monkeypatch):
    from GCWM.grasp_review import _warning

    env, prims, start = sim
    raw_obs = env.get_obs
    info = {"robodojo": {}, "custom_benchmark": {"benchmark_id": "custom10"}}
    monkeypatch.setattr(env, "get_obs", lambda: {**raw_obs(), "additional_info": info})
    env.block.update(left=10 / 54, right=.595)
    pair = tools.move_both(prims, start, {"gripper": 1}, {"gripper": 1})
    assert pair["left"]["holding"] is None and pair["left"]["width_m"] is None
    assert pair["right"]["holding"] and pair["right"]["width_m"] == pytest.approx(.0443)
    assert _warning(.595, .185, True) == "nearly closed"
    assert _warning(.185, .185, False) is None
    assert tools.grip(prims, "right", 1)["width_m"] == pytest.approx(.0443)
    # The same raw number has a different meaning on the official wire.
    info.pop("custom_benchmark")
    assert tools.grip(prims, "right", 1)["width_m"] == pytest.approx(.0672)


def test_home_stops_at_episode_limit_and_reports_interruption(sim):
    env, prims, start = sim
    assert tools.move_pose(prims, start, [.25, -.15, .90], pitch=90)["reached"]
    env.step_limit = env.step_count + 2
    back = tools.home(prims, start)
    assert back["steps_used"] == 2 and env.step_count == env.step_limit
    assert not back["reached"] and not back["blocked"] and back["reason"] == "episode ended"


def test_home_lifts_first_then_brings_both_arms_back(sim):
    env, prims, start = sim
    assert tools.move_pose(prims, start, [0.25, -0.15, 0.84], arm="right", pitch=90)["reached"]
    before = len(env.actions)
    back = tools.home(prims, start)
    assert back["reached"] and back["max_joint_error_rad"] <= tools.HOME_TOL_RAD
    assert back["lifted_m"] == {"right": tools.HOME_LIFT_M}
    first = kin.tcp(kin.fk("right", env.actions[before + 1]["right_arm_joint_state"]))
    assert first[2] > 0.84 and first[:2] == pytest.approx((0.25, -0.15), abs=0.005)  # up first
    assert env.joints["right"] == pytest.approx([0.0] * 6, abs=tools.HOME_TOL_RAD)


# -- what an object's surface points come to (``object_geometry``) ------------------------

TABLE_DEPTH = 1.0  # the camera is 1 m above the table, looking straight down


def _points(cam, mask):
    """World points of a mask's pixels through a synthetic scene's depth along the optical axis
    (Isaac cameras look along -Z): the surface points ``object_geometry`` is given for an object
    of that shape."""

    rows, cols = np.nonzero(mask)
    depth = np.asarray(cam["distance_to_image_plane"], dtype=np.float64)
    k = np.asarray(cam["intrinsic_matrix"], dtype=np.float64)
    t = np.asarray(cam["extrinsic_matrix"], dtype=np.float64)
    d = depth[rows, cols]
    ok = np.isfinite(d) & (d > 0)
    r, c, d = rows[ok], cols[ok], d[ok]
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    p = np.stack([(c - cx) / fx * d, -(r - cy) / fy * d, -d, np.ones_like(d)])
    return (t @ p)[:3].T


def _overhead(box_center, length, width, height, heading_deg):
    """An overhead camera (Isaac convention: looks along -Z) over one box on the table."""

    rows, cols, f = 240, 320, 300.0
    k = [[f, 0, cols / 2], [0, f, rows / 2], [0, 0, 1]]
    ext = np.eye(4)
    ext[:3, 3] = (box_center[0], box_center[1], kin.TABLE_Z + TABLE_DEPTH)
    r, c = np.mgrid[0:rows, 0:cols]
    top_depth = TABLE_DEPTH - height
    x = (c - cols / 2) / f * top_depth
    y = -(r - rows / 2) / f * top_depth
    h = math.radians(heading_deg)
    along = x * math.cos(h) + y * math.sin(h)
    across = -x * math.sin(h) + y * math.cos(h)
    mask = (np.abs(along) <= length / 2) & (np.abs(across) <= width / 2)
    depth = np.where(mask, top_depth, TABLE_DEPTH)
    cam = {
        "color": np.zeros((rows, cols, 3), np.uint8),
        "distance_to_image_plane": depth,
        "intrinsic_matrix": k,
        "extrinsic_matrix": ext.tolist(),
    }
    return cam, mask


def test_the_geometry_of_a_turned_block():
    cam, mask = _overhead((0.1, -0.1), 0.10, 0.04, 0.05, 30.0)
    obj = tools.object_geometry(_points(cam, mask))
    assert obj["center_xyz"][:2] == pytest.approx((0.1, -0.1), abs=0.005)
    assert obj["top_z"] == pytest.approx(kin.TABLE_Z + 0.05, abs=0.002)
    assert obj["height_m"] == pytest.approx(0.05, abs=0.002)
    assert obj["center_xyz"][2] == pytest.approx(kin.TABLE_Z + 0.025, abs=0.002)
    assert obj["length_m"] == pytest.approx(0.10, abs=0.01)
    assert obj["width_m"] == pytest.approx(0.04, abs=0.01)
    assert obj["long_axis_deg"] == pytest.approx(30, abs=2)
    assert obj["grasp_yaw"] == pytest.approx(-60, abs=2)  # the fingers close across it
    flat, flat_mask = _overhead((0.1, -0.1), 0.10, 0.04, 0.001, 0.0)
    assert tools.object_geometry(_points(flat, flat_mask)) is None  # too little above the table


def _render(shapes, rows=480, cols=640, f=400.0):
    """The head camera's view of boxes, upright cylinders and cones on the table, ray cast.

    The camera sits where RoboDojo's does (above the robot's edge of the table, looking down
    the table), so it sees an object's top and the sides that face it.  Returns the camera
    dict (depth along the optical axis) and, per pixel, the index of the shape it shows (-1:
    the table).
    """

    pos, target = np.array([0.0, -0.41, 1.308]), np.array([0.0, 0.05, kin.TABLE_Z])
    back = (pos - target) / np.linalg.norm(pos - target)  # Isaac cameras look along -Z
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    ext = np.eye(4)
    ext[:3, 0], ext[:3, 1], ext[:3, 2], ext[:3, 3] = right, np.cross(back, right), back, pos
    r, c = np.mgrid[0:rows, 0:cols]
    ray = np.stack([(c - cols / 2) / f, -(r - rows / 2) / f, -np.ones((rows, cols))], axis=-1)
    d = ray @ ext[:3, :3].T  # world direction per unit of depth
    hit = np.full((rows, cols), np.inf)
    owner = np.full((rows, cols), -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for index, shape in enumerate(shapes):
            cx, cy = shape["center"]
            z0 = kin.TABLE_Z + shape.get("base", 0.0)
            if "size" in shape:
                lx, ly, h = shape["size"]
                a = math.radians(shape.get("yaw", 0.0))
                to_box = np.array(
                    [[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]
                )
                o = to_box @ (pos - np.array([cx, cy, z0 + h / 2]))
                db = d @ to_box.T
                half = np.array([lx / 2, ly / 2, h / 2])
                t1, t2 = (-half - o) / db, (half - o) / db
                near, far = np.minimum(t1, t2).max(axis=-1), np.maximum(t1, t2).min(axis=-1)
                t = np.where((near <= far) & (near > 0), near, np.inf)
            else:  # a cylinder, or a cone frustum when "top_radius" differs: radius = r0 + rk * t
                rad, h = shape["radius"], shape["height"]
                top_rad = shape.get("top_radius", rad)
                slope = (top_rad - rad) / h
                r0, rk = rad + slope * (pos[2] - z0), slope * d[..., 2]
                ox, oy = pos[0] - cx, pos[1] - cy
                qa = d[..., 0] ** 2 + d[..., 1] ** 2 - rk**2
                qb = 2 * (ox * d[..., 0] + oy * d[..., 1] - r0 * rk)
                disc = qb**2 - 4 * qa * (ox**2 + oy**2 - r0**2)
                side = (-qb - np.sqrt(np.where(disc >= 0, disc, np.nan))) / (2 * qa)
                z = pos[2] + side * d[..., 2]
                side = np.where((disc >= 0) & (side > 0) & (z >= z0) & (z <= z0 + h), side, np.inf)
                cap = (z0 + h - pos[2]) / d[..., 2]
                px, py = pos[0] + cap * d[..., 0] - cx, pos[1] + cap * d[..., 1] - cy
                on_cap = (cap > 0) & (px**2 + py**2 <= top_rad**2)
                t = np.minimum(side, np.where(on_cap, cap, np.inf))
            owner = np.where(t < hit, index, owner)
            hit = np.minimum(hit, t)
        table = (kin.TABLE_Z - pos[2]) / d[..., 2]
    owner = np.where(hit < table, owner, -1)
    cam = {
        "color": np.zeros((rows, cols, 3), np.uint8),
        "distance_to_image_plane": np.minimum(hit, table),
        "intrinsic_matrix": [[f, 0, cols / 2], [0, f, rows / 2], [0, 0, 1]],
        "extrinsic_matrix": ext.tolist(),
    }
    return cam, owner


def _head_view(shapes):
    cam, owner = _render(shapes)
    return cam, owner >= 0


def _located(shapes, mask=None):
    cam, seen = _head_view(shapes)
    mask = seen if mask is None else mask
    assert mask.sum() > 200
    return tools.object_geometry(_points(cam, mask))


@pytest.mark.parametrize(
    ("x", "y", "yaw"),
    [
        (0.378, -0.169, 0.0),
        (0.244, -0.228, 0.0),
        (-0.3, -0.1, 0.0),
        (0.0, -0.1, 0.0),
        (0.3, -0.1, 20.0),
        (-0.2, 0.05, -35.0),
    ],
)
def test_the_geometry_has_the_faces_of_a_cube_the_head_camera_sees_from_the_side(x, y, yaw):
    # Off the camera's axis two side faces are in view.  Their pixels all fall on two edges of
    # the footprint, and the principal axis of the pixels is then the cube's diagonal, so an
    # estimate that follows that axis returns a grasp_yaw about 45 degrees off the faces.
    # The fingers have to close across two faces.
    obj = _located([{"center": (x, y), "size": (0.035, 0.035, 0.035), "yaw": yaw}])
    off_a_face = (obj["grasp_yaw"] - yaw) % 90.0
    assert min(off_a_face, 90.0 - off_a_face) <= 3.0
    assert obj["center_xyz"][:2] == pytest.approx((x, y), abs=0.003)
    assert obj["length_m"] == pytest.approx(0.035, abs=0.003)
    assert obj["width_m"] == pytest.approx(0.035, abs=0.003)
    assert obj["top_z"] == pytest.approx(kin.TABLE_Z + 0.035, abs=0.002)


def test_the_geometry_of_a_long_box_the_head_camera_sees_from_the_side():
    obj = _located([{"center": (0.25, -0.1), "size": (0.10, 0.04, 0.05), "yaw": 30.0}])
    assert obj["long_axis_deg"] == pytest.approx(30, abs=2)
    assert obj["grasp_yaw"] == pytest.approx(-60, abs=2)
    assert obj["length_m"] == pytest.approx(0.10, abs=0.004)
    assert obj["width_m"] == pytest.approx(0.04, abs=0.004)
    assert obj["center_xyz"][:2] == pytest.approx((0.25, -0.1), abs=0.003)


def test_the_geometry_completes_the_far_side_of_a_round_object():
    # A necked cylinder: the camera sees the near half of the body and shoulder and all of the narrow
    # top, so the visible points end at the neck.  Each slice of the body is an arc, which is
    # the circle.
    centre = (0.3, 0.0)
    bottle = [
        {"center": centre, "radius": 0.035, "height": 0.10},
        {"center": centre, "radius": 0.035, "top_radius": 0.010, "height": 0.03, "base": 0.10},
        {"center": centre, "radius": 0.010, "height": 0.07, "base": 0.13},
    ]
    obj = _located(bottle)
    assert obj["center_xyz"][:2] == pytest.approx(centre, abs=0.003)
    assert obj["length_m"] == pytest.approx(0.07, abs=0.004)
    assert obj["width_m"] == pytest.approx(0.07, abs=0.004)
    assert obj["top_z"] == pytest.approx(kin.TABLE_Z + 0.20, abs=0.003)
    # the visible points by themselves stop at the neck: 1 cm towards the camera, 2 cm short
    cam, mask = _head_view(bottle)
    seen = _points(cam, mask)
    _heading, _length, width, mid = tools._footprint(seen[:, :2])
    assert np.linalg.norm(mid - centre) > 0.008 and width < 0.052


def _arcs(centres, radius=0.04, per_slice=40):
    """Surface points of the near half (towards -y) of one circle per 1 cm of height."""

    turn = np.linspace(math.radians(190), math.radians(350), per_slice)
    return np.vstack(
        [
            np.c_[
                cx + radius * np.cos(turn),
                cy + radius * np.sin(turn),
                np.full(per_slice, kin.TABLE_Z + 0.009 + 0.01 * i),
            ]
            for i, (cx, cy) in enumerate(centres)
        ]
    )


def test_circles_that_do_not_share_an_axis_complete_nothing():
    upright = _arcs([(0.3, 0.0)] * 6)
    assert len(tools._far_side(upright)) == 6 * 90
    # one slice off the axis is a misfit: it is dropped, the others still count
    one_off = _arcs([(0.3, 0.0)] * 5 + [(0.33, 0.0)])
    assert len(tools._far_side(one_off)) == 5 * 90
    # A body that is round, but not about one upright axis: only some of its slices fit
    # circles that share an axis, and fitting those would overstate its width.
    lying = _arcs([(0.30, 0.0), (0.30, 0.0), (0.315, 0.0), (0.33, 0.0), (0.345, 0.0), (0.36, 0.0)])
    assert len(tools._far_side(lying)) == 0
    geo = tools.object_geometry(lying)
    assert geo["width_m"] == pytest.approx(0.033, abs=0.004)  # the near arcs, nothing behind them


def test_the_geometry_adds_nothing_behind_a_flat_sided_object():
    # a plate standing across the view, and a box with a corner towards the camera: neither
    # slice is an arc, and the top covers the footprint
    plate = _located([{"center": (0.0, 0.05), "size": (0.20, 0.02, 0.15)}])
    assert plate["width_m"] == pytest.approx(0.02, abs=0.004)
    assert plate["center_xyz"][:2] == pytest.approx((0.0, 0.05), abs=0.003)
    box = _located([{"center": (0.2, 0.0), "size": (0.06, 0.06, 0.12), "yaw": 45.0}])
    assert box["length_m"] == pytest.approx(0.06, abs=0.004)
    assert box["width_m"] == pytest.approx(0.06, abs=0.004)
    assert box["center_xyz"][:2] == pytest.approx((0.2, 0.0), abs=0.003)


def test_the_geometry_lays_a_t_along_its_bar_not_along_its_smallest_rectangle():
    # A T is clearly longer one way: its principal axes are its bar and its stem.  The
    # smallest rectangle around a trimmed T sits askew (12 degrees on RoboDojo's push-T block).
    yaw, at = 30.0, np.array([0.1, -0.15])
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    turn = np.array([[c, -s], [s, c]])
    bar = {"center": tuple(at + turn @ (0.0, 0.018)), "size": (0.08, 0.02, 0.015), "yaw": yaw}
    stem = {"center": tuple(at + turn @ (0.0, -0.010)), "size": (0.02, 0.036, 0.015), "yaw": yaw}
    obj = _located([bar, stem])
    assert obj["long_axis_deg"] == pytest.approx(yaw, abs=3)
    assert obj["center_xyz"][:2] == pytest.approx(tuple(at), abs=0.003)
    assert obj["length_m"] == pytest.approx(0.08, abs=0.004)
    assert obj["width_m"] == pytest.approx(0.056, abs=0.004)


def test_the_geometry_leaves_out_what_the_object_stands_on():
    # the mask of a cube on a low pad takes a strip of the pad behind it along
    centre = (-0.115, -0.2)
    pad = {"center": centre, "size": (0.08, 0.08, 0.0055)}
    cube = {"center": centre, "size": (0.035, 0.035, 0.035), "base": 0.0055}
    cam, owner = _render([pad, cube])
    mask = owner == 1
    rows, cols = np.nonzero(owner == 0)
    on_pad = _points(cam, owner == 0)
    strip = (np.abs(on_pad[:, 0] - centre[0]) < 0.02) & (on_pad[:, 1] > centre[1] + 0.0175)
    strip &= on_pad[:, 1] < centre[1] + 0.032
    assert strip.sum() > 20
    mask[rows[strip], cols[strip]] = True
    obj = _located([pad, cube], mask)
    assert obj["center_xyz"][:2] == pytest.approx(centre, abs=0.003)
    assert obj["length_m"] == pytest.approx(0.035, abs=0.004)
    assert obj["top_z"] == pytest.approx(kin.TABLE_Z + 0.0405, abs=0.002)
    # a flat thing has no foot to leave out: all of it is measured
    flat = _located([{"center": (0.1, -0.1), "size": (0.10, 0.04, 0.01), "yaw": 20.0}])
    assert flat["length_m"] == pytest.approx(0.10, abs=0.004)
    assert flat["width_m"] == pytest.approx(0.04, abs=0.004)


def test_a_footprint_of_a_few_points_in_a_row_is_still_a_rectangle():
    row = np.array([[0.1 + 0.004 * i, -0.1, kin.TABLE_Z + 0.02] for i in range(12)])
    geo = tools.object_geometry(row)
    assert geo["long_axis_deg"] == pytest.approx(0, abs=1)
    assert geo["length_m"] == pytest.approx(0.046, abs=0.004) and geo["width_m"] <= 0.004
