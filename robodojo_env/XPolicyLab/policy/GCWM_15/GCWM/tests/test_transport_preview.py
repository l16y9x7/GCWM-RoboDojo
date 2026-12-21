"""End-to-end projection with real IK, jaw sweeps and no environment actions."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from GCWM._backend import GraspEvidenceRequired, ToolError
from GCWM.hosts import robodojo_native as native
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import Scene, Segmenter


@pytest.fixture
def station(tmp_path):
    env = Scene([])
    host = native.NativeToolkit(env, Segmenter(env), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    robot._ledger.set_context(cell=2)
    return robot, host, env


def _step(x, y, z, arm="right", *, body=None, obstacle="part", start=0.0):
    step = dict(left=dict(hold=True), right=dict(hold=True))
    step[arm] = dict(xyz=[x, y, z], pitch=90, yaw=0)
    if body:
        step["contact"] = dict(arm=arm, body=body, obstacle=obstacle, start=start)
    return step


def _plan(robot, arm="right"):
    sign = 1 if arm == "right" else -1
    x, y, u, v, z = 0.23 * sign, -0.14, 0.018 * sign, -0.215, 0.795
    other = "left" if arm == "right" else "right"
    robot.protect("part", [x, y, z], [0.04, 0.04, 0.06], 0.001)
    return dict(
        name="part",
        arm=arm,
        gap_mm=40,
        approach=[_step(x, y, 0.90, arm), _step(x, y, z, arm, body="gripper", start=0.45)],
        carry=[
            _step(x, y, 0.90, arm, body="payload", obstacle="table"),
            _step(u, v, 0.90, arm),
            _step(u, v, z, arm, body="payload", obstacle="table", start=0.75),
        ],
        retreat=[_step(u, v, 0.90, arm, body="gripper"), _step(0.31 * sign, -0.13, 0.91, arm)],
        next_approach=[_step(u, v, 0.90, other), _step(u, v, z, other, body="gripper", start=0.45)],
    )


@pytest.mark.parametrize("arm", ["right", "left"])
def test_lite_transport_keeps_pad_advice_on_projected_approach(station, arm):
    robot, _, scene = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    plan = _plan(robot, arm)
    pose = plan["approach"][-1][arm]
    x, y, z = pose["xyz"]
    pose["grasp"] = dict(contacts=[[x + dx, y, z - .0045] for dx in (-.02, .02)],
                         width_mm=40, error_mm=1)
    result = robot.preview_transport(**plan)
    assert result["feasible"] and result["predicted_reached"], result
    assert "depth" in result["grasp_warnings"][arm] and not result["grasp_verified"]
    assert scene.step_count == 0


@pytest.mark.parametrize("arm", ["right", "left"])
def test_transport_projects_both_support_changes_without_authorizing_motion(station, arm):
    robot, host, env = station
    plan = _plan(robot, arm)
    saved = deepcopy((plan, host._scene, env.grip))
    result = robot.preview_transport(**plan)
    assert result["feasible"] and result["predicted_reached"], result
    assert [s["stage"] for s in result["stages"]] == [
        "approach",
        "close",
        "carry",
        "release",
        "retreat",
        "next_approach",
    ]
    assert result["paired_targets"] == sum(s["paired_targets"] for s in result["stages"])
    box = result["predicted_box"]
    assert result["next_approach_checked"]
    assert box["center"] == pytest.approx(plan["carry"][-1][arm]["xyz"], abs=0.002)
    assert box["size"] == pytest.approx([0.04, 0.04, 0.06], abs=0.0004)
    assert box["margin"] == 0.001
    assert (
        result["geometry_only"] and not result["support_verified"] and not result["grasp_verified"]
    )
    assert "next_move" not in result and robot._ledger.preview_search.feasible_route is None
    assert robot._ledger.preview_search.checked == 1 and not robot.preview_history()
    assert not host._primitives._holds and not robot._loaded_arms() and not robot._grasp_checks
    assert env.step_count == 0 and (plan, host._scene, env.grip) == saved


@pytest.mark.parametrize(
    "point,stage,index,body",
    [
        ([0.23, -0.14, 0.91], "approach", 1, "gripper"),
        ([0.10, -0.177, 0.877], "carry", 1, "payload"),
        ([0.07, -0.215, 0.8], "release", 0, "gripper"),
    ],
)
def test_transport_reports_first_blocked_sweep(station, point, stage, index, body):
    robot, host, env = station
    plan = _plan(robot)
    robot.protect("block", point, [0.009, 0.009, 0.011], 0.001)
    saved = deepcopy(host._scene)
    result = robot.preview_transport(**plan)
    assert not result["feasible"] and not result["predicted_reached"]
    assert (result["failed_stage"], result["failed_segment"]) == (stage, index), result
    assert result["collision"]["body"] == body and result["collision"]["obstacle"] == "block"
    assert "Pickup boxes" not in result["reason"]
    assert host._scene == saved and env.step_count == 0


@pytest.mark.parametrize("stage,arm", [("retreat", "right"), ("next_approach", "left")])
def test_transport_checks_placed_part_against_both_hands(station, stage, arm):
    robot, host, env = station
    plan = _plan(robot)
    plan[stage] = [_step(0.06, -0.215, 0.795, arm)]
    result = robot.preview_transport(**plan)
    assert result["failed_stage"] == stage and result["collision"]["obstacle"] == "part", result
    assert result["collision"]["arm"] == arm
    assert host._scene["obstacles"]["part"]["center"][0] == 0.23 and env.step_count == 0


def test_transport_rechecks_next_arm_from_projected_retreat(station):
    robot, _, env = station
    plan = _plan(robot)
    plan["retreat"][-1] = _step(0.23, -0.14, 0.90)
    before = robot.preview_transport(**{**plan, "next_approach": None})
    assert before["feasible"] and before["stages"][-1]["stage"] == "retreat"
    after = robot.preview_transport(**plan)
    assert after["failed_stage"] == "next_approach" and "arms" in after["reason"]
    assert before["stages"] == after["stages"] and env.step_count == 0


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("blocked", [False, True])
def test_transport_omitted_retreat_is_a_staging_preview(station, arm, blocked):
    robot, host, env = station
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    plan = _plan(robot, arm)
    del plan["retreat"], plan["next_approach"]
    plan["held_span_mm"] = plan.pop("gap_mm")
    if blocked:
        robot.protect("block", [.10 if arm == "right" else -.10, -.177, .877],
                      [.009, .009, .011], .001)
    saved = deepcopy((plan, host._scene, env.grip))
    actual = robot.preview_transport(**plan)
    assert actual == robot.preview_transport(**plan, retreat=None)
    assert actual["scope"] == "through_carry"
    assert actual["release_checked"] is actual["retreat_checked"] is False
    assert actual["support_verified"] is False and "predicted_box" not in actual
    assert actual["feasible"] is (not blocked)
    if blocked:
        assert actual["failed_stage"] == "carry" and actual["collision"]["obstacle"] == "block"
    else:
        assert [s["stage"] for s in actual["stages"]] == ["approach", "close", "carry"]
        assert actual["predicted_reached"]
    assert (plan, host._scene, env.grip) == saved
    assert not env.step_count and not host._primitives._holds


def test_staging_preview_cannot_skip_to_next_approach(station):
    robot, _, env = station
    plan = _plan(robot)
    del plan["retreat"]
    with pytest.raises(ToolError, match="next_approach needs a retreat"):
        robot.preview_transport(**plan)
    assert env.step_count == 0


@pytest.mark.parametrize("arm", ["right", "left"])
def test_lite_transport_history_does_not_reserve_hand_or_replace_payload(station, arm):
    robot, _, env = station
    robot._lite_mode = True
    plan = _plan(robot, arm)
    robot._precision_release_arms.add(arm)
    robot._slipped_grasps.add(arm)
    assert robot.preview_transport(**plan)["predicted_reached"]
    assert arm in robot._loaded_arms()
    robot.payload(arm, [.04] * 3)
    with pytest.raises(ToolError, match="occupied"):
        robot.preview_transport(**plan)
    assert env.step_count == 0


def test_transport_rejects_floating_pickup_and_occupied_arms(station):
    robot, _, env = station
    plan = _plan(robot)
    result = robot.preview_transport(**{**plan, "gap_mm": 60})
    assert result["failed_stage"] == "close" and "pad contacts" in result["reason"]
    for arm in ("left", "right"):
        robot._supporting.add(arm)
        with pytest.raises(ToolError, match="occupied"):
            robot.preview_transport(**plan)
        robot._supporting.remove(arm)
    assert env.step_count == 0


def test_paired_next_approach_cannot_hide_occupied_hand(station):
    robot, _, env = station
    plan = _plan(robot)
    plan["next_approach"][-1]["right"] = _step(.25, -.14, .90)["right"]
    robot._supporting.add("left")
    with pytest.raises(ToolError, match="occupied"):
        robot.preview_transport(**plan)
    assert not env.step_count


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("offset,description", [
    (.018, "[8.0, 6.0, 6.0] mm XYZ before padding"),
    (.024, "only with padding"),
])
def test_transport_diagnoses_existing_box_overlap_at_pickup(station, arm, offset, description):
    robot, host, env = station
    plan = _plan(robot, arm)
    x = (-1 if arm == "left" else 1) * .23
    robot.protect("near", [x, -.14 + offset, .772], [.008, .008, .006], .002)
    saved = deepcopy(host._scene)
    result = robot.preview_transport(**plan)
    assert result["failed_stage"] == "carry" and result["failed_segment"] == 0, result
    assert result["collision"]["path_progress"] == 0
    assert "Pickup boxes 'part' and 'near'" in result["reason"] and description in result["reason"]
    assert not result["predicted_reached"] and not result["feasible"]
    assert host._scene == saved and env.step_count == 0


def test_transport_rejects_release_while_carrying(station):
    robot, _, env = station
    plan = _plan(robot)
    plan["carry"][-1]["right"].update(gripper=robot.OPEN, gap_mm=44)
    with pytest.raises(ToolError, match="opening fixed"):
        robot.preview_transport(**plan)
    assert env.step_count == 0


def _sized_pick(robot, arm="right"):
    plan = _plan(robot, arm)
    pre, entry = plan["approach"]
    pre[arm].update(gripper=robot.OPEN, gap_mm=54)
    x, y, z = entry[arm]["xyz"]
    entry[arm]["grasp"] = dict(
        contacts=[[x - 0.020, y, z], [x + 0.020, y, z]], width_mm=40, error_mm=1
    )
    return plan


@pytest.mark.parametrize("arm", ["left", "right"])
def test_transport_uses_validated_pad_depth_without_moving_or_growing_box(station, arm):
    robot, host, env = station
    plan = _sized_pick(robot, arm)
    entry = plan["approach"][-1][arm]
    x, y, z = entry["xyz"]
    robot.protect("part", [x, y, z - .010], [.04, .04, .014], .001)
    plan.update(retreat=None, next_approach=None, carry=plan["carry"][:1])
    for point in entry["grasp"]["contacts"]:
        point[2] -= .0035
    saved = deepcopy((plan, host._scene))
    checked = robot.preview_transport(**plan)
    assert checked["predicted_reached"] and checked["geometry_only"], checked
    assert not checked["grasp_verified"] and not robot._grasp_checks
    assert (plan, host._scene) == saved and env.step_count == 0
    # Central pad locations alone miss this thin box. No marks means no exception.
    plan["approach"][0][arm].pop("gap_mm")
    entry.pop("grasp")
    fallback = robot.preview_transport(**plan)
    assert fallback["failed_stage"] == "close" and "outside" in fallback["reason"]


@pytest.mark.parametrize("gap", [26, 51])
def test_transport_rejects_held_span_inconsistent_with_measured_contacts(station, gap):
    robot, _, env = station
    plan = _sized_pick(robot)
    result = robot.preview_transport(**{**plan, "gap_mm": gap})
    assert result["failed_stage"] == "close" and "held span" in result["reason"]
    assert "entry gap" in result["reason"] and env.step_count == 0


def test_transport_checks_both_marks_against_raw_box(station):
    robot, _, env = station
    plan = _sized_pick(robot)
    entry = plan["approach"][-1]["right"]
    x, y, z = entry["xyz"]
    robot.protect("part", [x, y, z], [.04, .04, .004], .01)
    entry["grasp"]["contacts"][0][2] += .006
    result = robot.preview_transport(**plan)
    assert result["failed_stage"] == "close" and "Measured pad" in result["reason"], result
    assert env.step_count == 0


def test_table_lift_hint_is_not_a_contact_exception(station):
    robot, _, env = station
    plan = _plan(robot)
    lift = plan["carry"][0]
    contact = lift.pop("contact")
    report = robot.preview_transport(**plan)
    assert report["failed_stage"] == "carry" and "table" in report["reason"]
    assert "lift" in report["reason"] and "contact" not in lift
    lift["contact"] = contact
    assert robot.preview_transport(**plan)["predicted_reached"] and env.step_count == 0


@pytest.mark.parametrize("arm", ["left", "right"])
def test_transport_checked_approach_needs_no_duplicate_preview(station, arm):
    robot, _, env = station
    plan = _sized_pick(robot, arm)
    original = deepcopy(plan)
    result = robot.preview_transport(**plan)
    assert result["predicted_reached"] and result["geometry_only"]
    assert not result["grasp_verified"] and not result["support_verified"]
    assert plan == original and not robot._grasp_checks and not env.step_count
    pre, entry = plan["approach"]
    if arm == "left":
        first = robot.move_to(arm=arm, **pre[arm])
    else:
        first = robot.move_both(**pre)
    assert first.reached and first.steps_used == env.step_count > 0
    assert robot.move_both(**entry).reached
    before = env.step_count
    with pytest.raises(GraspEvidenceRequired):
        robot.set_gripper(arm, robot.CLOSE)
    assert env.step_count == before


@pytest.mark.parametrize("arm", ["left", "right"])
def test_transport_refuses_sized_approach_without_entry_geometry(station, arm):
    robot, _, env = station
    plan = _sized_pick(robot, arm)
    pre, entry = plan["approach"]
    del entry[arm]["grasp"]
    result = robot.preview_transport(**plan)
    assert not result["feasible"] and not result["predicted_reached"]
    assert result["failed_stage"] == "approach" and result["failed_segment"] == 0
    assert "Supply grasp" in result["reason"]
    assert robot.move_both(**pre).steps_used == 0 and not env.step_count


@pytest.mark.parametrize("change", ["scene", "aperture", "blocked_later", "poor_fit", "motion"])
def test_transport_reuses_only_current_exact_waypoint_of_a_passing_chain(station, change):
    robot, _, env = station
    plan = _sized_pick(robot)
    pre, entry = plan["approach"]
    if change == "blocked_later":
        plan["next_approach"] = [_step(0.06, -0.215, 0.795, "left")]
    if change == "poor_fit":
        entry["right"]["grasp"]["width_mm"] = 56
    result = robot.preview_transport(**plan)
    if change == "blocked_later":
        assert result["failed_stage"] == "next_approach"
    elif change == "poor_fit":
        assert result["failed_stage"] == "approach" and result["failed_segment"] == 1
    else:
        assert result["predicted_reached"]
        if change == "scene":
            robot.protect("distant", [-0.25, -0.2, 0.8], [0.02] * 3)
        elif change == "motion":
            robot.wait(1)
        else:
            pre["right"]["gap_mm"] = 53
    before = env.step_count
    assert robot.move_both(**pre).blocked and env.step_count == before


def test_transport_preserves_insert_guard_on_later_approach_segment(station):
    robot, _, env = station
    plan = _sized_pick(robot)
    robot._insert_corridors["right"] = SimpleNamespace(
        advances=lambda wrist, spec: spec["xyz"][2] < wrist.tcp_pos[2] and spec["xyz"][2] < 0.8
    )
    result = robot.preview_transport(**plan)
    assert not result["predicted_reached"] and not result["insert_ready"]
    assert result["failed_stage"] == "approach" and result["failed_segment"] == 1
    assert "_segment_starts" not in result and not robot._preapproaches and not env.step_count
