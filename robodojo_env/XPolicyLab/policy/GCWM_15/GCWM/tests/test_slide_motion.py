"""Slide contact and clearance in the kinematic fixture, without object dynamics."""

import pytest

from GCWM.arms import ArmToolkit, _motion_outcome
from GCWM.gripper import OVERTRAVEL_MM, STROKE_MM
from GCWM.hosts import robodojo_native as native
from GCWM.hosts import slide_guard
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import Scene, Segmenter


@pytest.fixture
def slide_rig(tmp_path):
    scene = Scene([])
    toolkit = native.NativeToolkit(scene, Segmenter(scene), tmp_path)
    return RobodojoOfficialColourRobot(native.NativeBackend(toolkit)), scene


@pytest.mark.parametrize("direction", [1, -1], ids=["push", "pull"])
def test_slide_only_allows_contact_with_the_chosen_object(slide_rig, direction):
    robot, scene = slide_rig
    assert robot.move_to([.25, -.15, .795], arm="right", pitch=90, yaw=0, roll=0).reached
    # Put one open finger behind the near edge or beyond the far edge.
    robot.protect("part", [.297, -.15 + direction * .034, .785], [.04] * 3, margin=0)
    goal = [.25, -.15 + direction * .015, .795]
    move = dict(left=dict(hold=True), right=dict(xyz=goal, path="line", gripper=robot.KEEP))
    before = scene.step_count
    assert robot.preview_both(**move)["collision"]["obstacle"] == "part"
    move["contact"] = dict(arm="right", body="gripper", obstacle="part", start=0)

    # The other finger must still clear its neighbour over the whole stroke.
    robot.protect("neighbour", [.203, -.15 + direction * .028, .785], [.015, .01, .04], margin=0)
    collision = robot.preview_both(**move)["collision"]
    assert collision["obstacle"] == "neighbour" and 0 < collision["path_progress"] < 1
    blocked = robot.move_both(**move)
    assert blocked.blocked and blocked.collision == collision
    assert scene.step_count == before

    robot.unprotect("neighbour")
    # A short wall beyond the part blocks its travel even when the hand clears it.
    pose = dict(move, right=dict(move["right"], xyz=robot.state().right.tcp_pos))
    delta = [0, direction * .015]
    robot.protect("wall", [.297, -.15 + direction * .067, .785], [.04, .01, .04], margin=0)
    result = robot.preview_layouts("part", [pose], shifts_xy=[delta])
    assert result["layouts"][1]["sweep"]["blockers"] == ["wall"]
    assert 1 not in result["passing_indices"]
    assert "Index 0" not in result["advice"] and "No slide passes" in result["advice"]
    hand = robot.preview_both(**move)
    assert not hand["feasible"] and "wall" in hand["reason"]
    assert robot.move_both(**move).steps_used == 0
    assert robot.move_to(**move["right"], arm="right", contact=move["contact"]).steps_used == 0
    assert scene.step_count == before

    robot.unprotect("wall")
    result = robot.preview_layouts("part", [pose], shifts_xy=[delta])
    assert 1 in result["passing_indices"]
    preview = robot.preview_both(**move)
    assert preview["feasible"] and preview["predicted_reached"]
    assert robot.move_both(**move).reached and scene.step_count > before
    assert robot.state().right.tcp_pos == pytest.approx(goal, abs=.002)
    assert scene.grip["right"] == pytest.approx(1.)


def _segment(y):
    return dict(left=dict(hold=True), right=dict(xyz=[.2, y, .795], path="line"),
                contact=dict(arm="right", body="gripper", obstacle="panel", start=0))


def test_lite_nonplanar_contact_is_not_a_required_slide(slide_rig):
    robot, scene = slide_rig
    _setup(robot)
    cmd = _segment(-.25)
    cmd["right"]["xyz"][2] += .006
    before = scene.step_count
    assert "level line" in robot.preview_both(**cmd)["reason"]
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    assert robot.preview_both(**cmd)["feasible"]
    robot.protect("wall", [.04, -.20, .785], [.02] * 3, margin=0)
    assert "wall" in robot.preview_both(**cmd)["reason"]
    assert not robot.move_both(**cmd).steps_used and scene.step_count == before
    robot.unprotect("wall")
    assert robot.move_both(**cmd).reached
    assert "panel" not in robot._backend.toolkit._primitives._slides


def _panel(robot, y=-.231, margin=0):
    robot.protect("panel", [.2, y, .785], [.64, .04, .04], margin=margin)


def _setup(robot, height=.92):
    assert robot.move_to([-.15, -.168, height], arm="left", pitch=90, yaw=0, roll=0).reached
    assert robot.move_to([.2, -.265, .795], arm="right", pitch=90, yaw=0, roll=0).reached
    _panel(robot)


@pytest.mark.parametrize("height,load", [(.795, False), (.92, True), (.92, False)])
def test_slide_sweep_agrees_in_layout_preview_and_dispatch(slide_rig, height, load, monkeypatch):
    robot, scene = slide_rig
    _setup(robot, height)
    # This test isolates sweep geometry with a measured follow-through.
    monkeypatch.setattr(slide_guard, "observe_slide", lambda *a, **kw: dict(
        status="followed", measured_xy=[0., .015], yaw_deg=0.))
    if load:
        robot.payload("left", [.144, .084, .025], [.072, 0, 0])
    assert robot.move_both(**_segment(-.25)).reached
    _panel(robot, -.216)
    safe = height > .8 and not load
    layout = robot.preview_layouts("panel", [_segment(-.25)], shifts_xy=[[0, .096]])
    assert layout["layouts"][1]["sweep"]["clear"] is safe
    assert (1 in layout["passing_indices"]) is safe
    move = _segment(-.154)
    before = scene.step_count
    preview = robot.preview_both(**move)
    assert preview["predicted_reached"] is safe
    if not safe:
        hit = preview["collision"]
        assert hit["arm"] == "left" and hit["body"] == ("payload" if load else "gripper")
        assert 0 < hit["path_progress"] < 1
    assert robot.preview_routes([[move]])["routes"][0]["predicted_reached"] is safe
    assert robot.move_both(**move).reached is safe
    assert (scene.step_count > before) is safe


@pytest.mark.parametrize("arm,sign", [("right", 1), ("left", -1)])
def test_checked_slide_setup_is_sequential_and_does_not_step(slide_rig, tmp_path, arm, sign):
    robot, env = slide_rig
    x, y = sign * .22, -.18
    assert robot.move_to([x, y, .795], arm=arm, pitch=90, yaw=0, roll=0).reached
    robot.protect("part", [x, y + sign * .042, .785], [.15, .04, .04], margin=.002)
    before = env.step_count
    move = dict(left=dict(hold=True), right=dict(hold=True),
                contact=dict(arm=arm, body="gripper", obstacle="part", start=0))
    move[arm] = dict(xyz=[x, y + sign * .017, .795], path="line")
    tools = ArmToolkit(robot, workspace=tmp_path, images=False)
    code = f"v=robo.preview_both(**{move!r});print(v)"
    out = tools.execute_tool("python", {"code": code})
    assert out.ok and "clear of the box" in out.result["stdout"]
    assert "_edge_routes" not in out.result["stdout"]
    option = out.result["scene_memory"]["updates"][-1]["slide_setup"]
    route = [option["next_move"], *option["then"]]
    assert option["geometry_only"] and option["arm"] == arm
    assert (route[0][arm]["xyz"][1] - y) * sign < 0
    assert 0 < (route[2][arm]["xyz"][1] - route[1][arm]["xyz"][1]) * sign <= .010
    assert (route[2][arm]["xyz"][1] - y) * sign <= .0171
    assert robot.preview_routes([route])["routes"][0]["slide_segments"] == [2]
    assert env.step_count == before
    edit = "robo.protect('extra', [0., 0., .79], [.03]*3)"
    after = tools.execute_tool("python", {"code": code + "\n" + edit})
    assert after.ok and "slide_setup" not in str(after.result.get("scene_memory"))
    assert env.step_count == before


@pytest.mark.parametrize("arm,sign", [("right", 1), ("left", -1)])
@pytest.mark.parametrize("operation", ["preview_both", "move_both"])
def test_explicit_slide_setup_after_short_approach(slide_rig, tmp_path, arm, sign, operation):
    robot, env = slide_rig
    x, y = sign * .22, -.18
    assert robot.move_to([x, y, .795], arm=arm, pitch=90, yaw=0, roll=0).reached
    robot.protect("part", [x, y + sign * .042, .785], [.15, .04, .04], margin=.002)
    before = env.step_count
    move = dict(left=dict(hold=True), right=dict(hold=True),
                contact=dict(arm=arm, body="gripper", obstacle="part", start=0))
    move[arm] = dict(xyz=[x, y + sign * .017, .795], path="line", pitch=90, yaw=0, roll=0)
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    code = f"v=robo.{operation}(**{move!r}); print(v)"
    out = tools.execute_tool("python", {"code": code})
    assert "clear of the box" in str(out.result) and "_edge_routes" not in str(out.result)
    if operation == "move_both":
        assert out.result["motion_pause"]["action"] == "move_both"
        assert out.result["motion"]["blocked"]
    setup = out.result["scene_memory"]["updates"][-1]["slide_setup"]
    legs = [setup["next_move"], *setup["then"]]
    assert setup["geometry_only"] and len(legs) == 3
    assert all([s[arm][k] for k in ("pitch", "yaw", "roll")] == [90, 0, 0] for s in legs)
    assert robot.preview_routes([legs])["routes"][0]["slide_segments"] == [2]
    assert env.step_count == before

    # A new scene invalidates even an otherwise valid zero-motion recovery.
    changed = tools.execute_tool("python", {"code": code + "\nrobo.protect('extra', [0., 0., .79], [.03]*3)"})
    assert "slide_setup" not in str(changed.result)
    move[arm]["pitch"] = 85
    turned = tools.execute_tool("python", {"code": f"print(robo.preview_both(**{move!r}))"})
    assert "slide_setup" not in str(turned.result)
    assert env.step_count == before


@pytest.mark.parametrize("arm,sign", [("right", 1), ("left", -1)])
@pytest.mark.parametrize("gripper", [1, 0, -1], ids=["closed", "keep_closed", "fully_open"])
def test_slide_setup_holds_a_confirmed_end_stop(tmp_path, arm, sign, gripper):
    class Measured(Scene):
        def get_obs(self):
            return dict(super().get_obs(), additional_info=dict(custom_benchmark=dict(benchmark_id="custom10")))

    env = Measured([])
    x, y = sign * .22, -.18
    # Reach a pose first, then seed the measured jaw and its actual previous
    # drive command independently of the kinematic fixture's aperture model.
    approach = RobodojoOfficialColourRobot(native.NativeBackend(native.NativeToolkit(env, Segmenter(env), tmp_path)))
    assert approach.move_to([x, y, .795], arm=arm, pitch=90, yaw=0, roll=0).reached
    env.grip[arm] = 1. if gripper == -1 else OVERTRAVEL_MM / STROKE_MM
    kit = native.NativeToolkit(env, Segmenter(env), tmp_path)
    prior = float(gripper == -1)
    kit._primitives._grip_commands = {arm: prior}
    kit._primitives._grip_readback = env.grip.copy()
    robot = RobodojoOfficialColourRobot(native.NativeBackend(kit))
    robot.protect("part", [x, y + sign * .042, .785], [.15, .04, .04], margin=.002)
    before = env.step_count
    move = dict(left=dict(hold=True), right=dict(hold=True),
                contact=dict(arm=arm, body="gripper", obstacle="part", start=0))
    move[arm] = dict(xyz=[x, y + sign * .017, .795], path="line", gripper=gripper)
    tools = ArmToolkit(robot, workspace=tmp_path, images=False, feedback="pure")
    out = tools.execute_tool("python", {"code": f"print(robo.preview_both(**{move!r}))"}).result
    assert "clear of the box" in out["stdout"] and "'feasible': False" in out["stdout"]
    setup = out["scene_memory"]["updates"][-1]["slide_setup"]
    legs = [setup["next_move"], *setup["then"]]
    assert all(leg[arm]["gripper"] == robot.KEEP for leg in legs)
    assert setup["geometry_only"] and robot.preview_routes([legs])["routes"][0]["slide_segments"] == [2]
    assert env.step_count == before and kit._primitives._grip_commands[arm] == prior


@pytest.mark.parametrize("case", ["pending", "missing", "partial", "clipped", "unmeasured",
                                   "uncertain", "watched", "sized", "grasp"])
def test_slide_setup_requires_independent_stop_evidence(case):
    from types import SimpleNamespace

    obs = dict(additional_info=dict(custom_benchmark=dict(benchmark_id="custom10")))
    p = SimpleNamespace(_last_obs={} if case == "unmeasured" else obs,
                        _grip_commands={} if case == "missing" else {"left": float(case == "pending")},
                        _uncertain_grips={"left"} if case == "uncertain" else set(),
                        _scene_memory=SimpleNamespace(watched_arms=lambda: {"left"} if case == "watched" else set()))
    actual = {"partial": .2, "clipped": 0.}.get(case, OVERTRAVEL_MM / STROKE_MM)
    spec = dict(xyz=[-.22, -.197, .795], path="line", gripper=1)
    if case == "sized":
        spec["opening"] = .2
    if case == "grasp":
        spec["grasp"] = {"width_m": .04}
    # Missing evidence must stop the proposal before consulting the route solver.
    contact = dict(arm="left", obstacle="part", body="gripper", start=0)
    assert not list(slide_guard.edge_routes(p, {}, contact, dict(left=spec, right=dict(hold=True)),
                                            {}, {"left": (actual, 0.)}))


def test_slide_requires_an_edge_even_with_a_generous_obstacle_margin(slide_rig):
    robot, scene = slide_rig
    _setup(robot)
    _panel(robot, -.211, margin=.020)
    before = scene.step_count
    move = _segment(-.25)
    reason = robot.preview_both(**move)["reason"]
    assert "clear of the box" in reason and "re-approach" in reason
    assert not robot.preview_routes([[move]])["routes"][0]["feasible"]
    assert not robot.move_both(**move).reached and scene.step_count == before


@pytest.mark.parametrize("arm,sign", [("right", 1), ("left", -1)])
def test_delayed_contact_must_not_traverse_an_obstacle(slide_rig, arm, sign):
    robot, env = slide_rig
    x, y = sign * .22, -.18
    assert robot.move_to([x, y, .795], arm=arm, pitch=90, yaw=0, roll=0).reached
    robot.protect("part", [x, y + sign * .064, .785], [.15, .04, .04], margin=.001)

    def command(distance):
        move = dict(left=dict(hold=True), right=dict(hold=True),
                    contact=dict(arm=arm, body="gripper", obstacle="part", start=.05))
        move[arm] = dict(xyz=[x, y + sign * distance, .795], path="line")
        return move

    before = env.step_count
    direct, approach = command(.105), command(.031)
    assert robot.preview_both(**approach)["predicted_reached"]
    assert "Slide" in robot.preview_both(**direct).get("reason", "")
    diagonal = command(.105)
    diagonal[arm]["xyz"][2] += .003
    assert "Slide" in robot.preview_both(**diagonal).get("reason", "")
    assert robot.preview_routes([[direct], [approach]])["selected_index"] == 1
    assert not robot.move_both(**direct).reached and env.step_count == before
    assert robot.move_both(**approach).reached


def _locate_fit(robot, monkeypatch, **changes):
    # Stub the camera fit at the host boundary. The agent cannot supply these fields.
    result = dict(found=True, views=2, center_xyz=[.2, -.216, .785], height_m=.04,
                  length_m=.64, width_m=.04, long_axis_deg=0., score=.97)
    result.update(changes)
    monkeypatch.setitem(robot._backend.toolkit._tools, "locate",
                        lambda text_prompt, **kw: dict(result, text_prompt=text_prompt))


def test_slide_continuation_keeps_predictions_local(slide_rig):
    robot, scene = slide_rig
    _setup(robot)
    trial, continuation = _segment(-.25), _segment(-.20)
    before = scene.step_count
    strokes = robot._backend.toolkit._primitives._slides
    direct = robot.preview_both(**continuation)
    assert direct["predicted_reached"] and "Optional" in direct["slide_advice"]
    assert "20 mm" in direct["slide_advice"]
    combined = robot.preview_routes([[trial, continuation], [continuation, _segment(-.15)]])["routes"]
    assert all(row["slide_segments"] == [0, 1] and row["predicted_reached"] for row in combined)
    assert "slide_advice" not in combined[0]
    assert combined[1]["slide_advice"] == direct["slide_advice"]
    assert not strokes and scene.step_count == before
    assert robot.move_to(**trial["right"], arm="right", contact=trial["contact"]).reached
    assert not strokes["panel"].verified
    assert "next" not in robot._ledger.records[-1].summary["slide"]
    assert "slide_advice" not in robot.preview_both(**continuation)
    assert robot.move_both(**continuation).reached
    assert robot.move_both(**_segment(-.15)).reached
    assert not strokes["panel"].verified
    assert robot.scene()["obstacles"]["panel"]["center"][1] == pytest.approx(-.231)


def test_followup_sweep_uses_projected_endpoint_but_never_commits_it(slide_rig):
    robot, scene = slide_rig
    _setup(robot)
    # The obstacle lies beyond either individual shift, within their sum.
    robot.protect("barrier", [.43, -.128, .785], [.02, .01, .04], margin=0)
    first, second = _segment(-.21), _segment(-.16)
    rows = robot.preview_routes([[first, second], [first]])["routes"]
    assert rows[0]["failed_segment"] == 1 and "barrier" in rows[0]["reason"]
    assert rows[1]["predicted_reached"]
    assert robot.move_both(**first).reached
    before = scene.step_count
    assert "barrier" in robot.preview_both(**second)["reason"]
    layout = robot.preview_layouts("panel", [first], shifts_xy=[[0, .05]])
    assert layout["layouts"][0]["center_source"] == "projected_from_hand"
    assert layout["layouts"][1]["sweep"]["blockers"] == ["barrier"]
    plain = robot.preview_layouts("panel", [dict(left=first["left"], right=first["right"])],
                                  shifts_xy=[[0, .05]])
    assert plain["layouts"][0]["center"][1] == pytest.approx(-.231)
    assert "center_source" not in plain["layouts"][0]
    assert robot.move_both(**second).steps_used == 0
    assert scene.step_count == before
    robot.unprotect("barrier")
    layout = robot.preview_layouts("panel", [first], shifts_xy=[[0, .05]])
    assert 1 in layout["passing_shift_indices"]
    assert layout["layouts"][1]["center"][1] == pytest.approx(-.126, abs=.002)
    assert robot.move_both(**second).reached
    assert robot.scene()["obstacles"]["panel"]["center"][1] == pytest.approx(-.231)


@pytest.mark.parametrize("obstacle_y, clear", [(-.083, False), (-.031, True)])
def test_unobserved_motion_then_multileg_preview_accumulates_each_shift_once(slide_rig, obstacle_y, clear):
    robot, scene = slide_rig
    _setup(robot)
    robot.protect("barrier", [.43, obstacle_y, .785], [.02, .01, .04], margin=0)
    assert robot.move_both(**_segment(-.21)).reached
    before = scene.step_count
    # Start at the predicted -.176 m. The two route endpoints place the
    # panel near -.131 m and -.086 m, never -.031 m or the initial -.231 m.
    first, second = _segment(-.165), _segment(-.120)
    both, short = robot.preview_routes([[first, second], [first]])["routes"]
    assert both["predicted_reached"] is clear and short["predicted_reached"]
    if not clear:
        assert both["failed_segment"] == 1 and "barrier" in both["reason"]
    assert robot.scene()["obstacles"]["panel"]["center"][1] == pytest.approx(-.231)
    assert scene.step_count == before


def test_relative_follow_after_missing_track_does_not_invent_absolute_pose(slide_rig, monkeypatch):
    robot, _ = slide_rig
    _setup(robot)
    assert robot.move_both(**_segment(-.22)).reached

    def track(before, after, box, delta, **kwargs):
        # The visual search starts near the predicted object, not its original box.
        assert box["center"][1] == pytest.approx(-.186, abs=.002)
        return dict(status="followed", measured_xy=delta, yaw_deg=1.)

    monkeypatch.setattr(slide_guard, "observe_slide", track)
    assert robot.move_both(**_segment(-.175)).reached
    report = robot._ledger.records[-1].summary["slide"]
    assert report["status"] == "followed" and report["travel_mm"][1] == pytest.approx(45., abs=2.)
    assert "center" not in report and "next" not in report
    assert robot.scene()["obstacles"]["panel"]["center"][1] == pytest.approx(-.231)
    stroke = robot._backend.toolkit._primitives._slides["panel"]
    assert not stroke.verified and stroke.pose.yaw_deg == 1.
    _locate_fit(robot, monkeypatch, center_xyz=[.2, -.141, .785], long_axis_deg=1.)
    robot.locate("panel")
    assert stroke.verified
    assert robot.scene()["obstacles"]["panel"]["center"][1] == pytest.approx(-.141)


@pytest.mark.parametrize("reply_lost", [True, False])
def test_incomplete_slide_still_prevents_silent_retry(slide_rig, reply_lost):
    robot, scene = slide_rig
    _setup(robot)
    assert robot.move_both(**_segment(-.25)).reached
    prior = robot._backend.toolkit._primitives._slides["panel"]
    prior.completed = False
    if reply_lost:
        # begin stores the requested delta before any feedback arrives.
        prior.delta[1] = .050
    before = scene.step_count
    reason = robot.preview_both(**_segment(-.20))["reason"]
    assert "incomplete or reply missing" in reason and "uncertain" not in reason
    assert robot.move_both(**_segment(-.20)).steps_used == 0
    assert before == scene.step_count


@pytest.mark.parametrize("fields", [
    dict(found=False), dict(views=1), dict(height_guess="rough"), dict(geometry_error="hidden"),
    dict(center_xyz=[.2, -.231, .785]), dict(long_axis_deg=8.), dict(length_m=.1),
])
def test_predicted_box_never_replaces_current_slide_evidence(slide_rig, monkeypatch, fields):
    robot, scene = slide_rig
    _setup(robot)
    _locate_fit(robot, monkeypatch)
    robot.locate("panel")  # Prior observation.
    assert robot.move_both(**_segment(-.25)).reached
    before = scene.step_count
    robot.locate("another panel")
    _locate_fit(robot, monkeypatch, **fields)
    robot.locate("panel")
    _panel(robot, -.216)
    stroke = robot._backend.toolkit._primitives._slides["panel"]
    assert not stroke.verified
    contradicted = "center_xyz" in fields or "long_axis_deg" in fields
    assert (stroke.status in ("drift", "stalled")) is contradicted
    assert robot.move_both(**_segment(-.20)).reached is not contradicted
    assert (scene.step_count == before) is contradicted


def test_live_locate_reuses_center_without_a_second_protect(slide_rig, monkeypatch):
    robot, _ = slide_rig
    _setup(robot)
    assert robot.move_both(**_segment(-.25)).reached
    _locate_fit(robot, monkeypatch, center_xyz=[.2, -.2164, .785])
    robot.locate("panel")
    assert robot.scene()["obstacles"]["panel"]["center"][1] == pytest.approx(-.2164)
    assert robot.move_both(**_segment(-.20)).reached


@pytest.mark.parametrize("travel", [0., .015])
def test_two_view_masks_distinguish_stall_from_slide(slide_rig, travel):
    # Exercise the real pose fit with the rig's ray-cast masks. In both cases
    # the hand arrives and the requested registry edit is identical.
    robot, scene = slide_rig
    assert robot.move_to([.25, -.15, .795], arm="right", pitch=90, yaw=0, roll=0).reached
    size = [.06, .04, .04]
    scene.shapes.append(dict(center=[.297, -.116], size=size))
    robot.protect("the cube", [.297, -.116, .785], size, margin=0)

    def move(y):
        return robot.move_both(left=dict(hold=True), right=dict(xyz=[.25, y, .795], path="line"),
                               contact=dict(arm="right", obstacle="the cube", body="gripper", start=0))

    assert move(-.135).reached
    scene.shapes[0]["center"][1] += travel
    robot.protect("the cube", [.297, -.101, .785], size, margin=0)
    fit = robot.locate("the cube")
    assert fit.views >= 2 and not fit.note
    assert bool(move(-.085).steps_used) is bool(travel)


def test_contradictory_remeasurement_revokes_previous_follow(slide_rig, monkeypatch):
    robot, _ = slide_rig
    _setup(robot)
    monkeypatch.setattr(slide_guard, "observe_slide", lambda *a, **kw: dict(
        status="followed", measured_xy=[0., .015], yaw_deg=0.))
    assert robot.move_both(**_segment(-.25)).reached
    _locate_fit(robot, monkeypatch, center_xyz=[.2, -.231, .785])
    robot.locate("panel")
    _panel(robot, -.216)
    assert robot.move_both(**_segment(-.20)).steps_used == 0


def test_same_cell_forecast_is_not_visual_evidence(slide_rig, tmp_path):
    robot, scene = slide_rig
    _setup(robot)
    tools = ArmToolkit(robot, workspace=tmp_path / "work", feedback="pure", images="none")
    before = scene.step_count
    reply = tools.execute_tool("python", {"code": """
def slide(y):
    return robo.move_both(dict(hold=True), dict(xyz=[.2,y,.795], path='line'),
                          contact=dict(arm='right', body='gripper', obstacle='panel', start=0))
a = slide(-.25)
print(robo.locate('panel').found)
robo.protect('panel', [.2,-.216,.785], [.64,.04,.04], margin=0)
b = slide(-.20)
"""})
    assert "False" in reply.result["stdout"]
    assert not reply.result["motion"]["blocked"]
    assert scene.step_count - before > 1
    assert not robot._backend.toolkit._primitives._slides["panel"].verified


def test_wait_preserves_slide_feedback(slide_rig, tmp_path, monkeypatch):
    robot, _ = slide_rig
    _setup(robot)
    monkeypatch.setattr(slide_guard, "observe_slide", lambda *a, **kw: dict(
        status="stalled", measured_xy=[0., 0.], yaw_deg=0.))
    tools = ArmToolkit(robot, workspace=tmp_path / "work", feedback="pure", images="none")
    reply = tools.execute_tool("python", {"code": """
a = robo.move_both(dict(hold=True), dict(xyz=[.2,-.25,.795], path='line'),
                   contact=dict(arm='right', body='gripper', obstacle='panel', start=0))
robo.wait(1)
"""})
    motion = reply.result["motion"]
    assert motion["action"] == "wait"
    assert motion["previous_slide"]["object"] == "panel"
    assert motion["previous_slide"]["status"] == "stalled"


@pytest.mark.parametrize("status", ["followed", "confirmed", "stalled", "drift", "contradicted"])
def test_slide_uses_current_frames_and_reports_measured_travel(slide_rig, monkeypatch, status):
    robot, scene = slide_rig
    _setup(robot)
    observations = []

    def observe(before, after, box, delta, *, states):
        observations.append((before[0, 0, 1], after[0, 0, 1]))
        assert delta == pytest.approx([0, .015], abs=.002)
        return dict(status=status, measured_xy=[0, .014 if status in ("followed", "confirmed") else 0], yaw_deg=0)

    monkeypatch.setattr(slide_guard, "observe_slide", observe)
    initial = scene.step_count
    assert robot.preview_both(**_segment(-.25))["predicted_reached"]
    assert not observations
    assert robot.move_both(**_segment(-.25)).reached
    assert observations == [(initial, scene.step_count)]
    record = robot._ledger.records[-1]
    report = _motion_outcome(record, measurements=True)["slide"]
    assert report["status"] == status
    if status in ("followed", "confirmed"):
        assert robot.scene()["obstacles"]["panel"]["center"][1] == pytest.approx(-.217)
        assert robot.preview_both(**_segment(-.20))["predicted_reached"]
    else:
        assert "next" in report
        _panel(robot, -.216)
        assert robot.move_both(**_segment(-.20)).steps_used == 0
    assert robot.move_both(**_segment(-.29)).reached  # withdrawal stays possible
    approach = _segment(-.25)
    approach["contact"]["start"] = .4
    assert robot.move_both(**approach).reached
    assert "slide_advice" in robot.preview_both(**_segment(-.20))
    assert robot.preview_both(**_segment(-.235))["predicted_reached"]
