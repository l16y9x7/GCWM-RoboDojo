"""Synthetic motion checks for a rigid collection of boxes with an open interior."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.gripper import opening_for_gap
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_tools as tools
from GCWM.hosts.layout_geometry import attach_pickup, shifted_scene, world_payload
from GCWM.hosts.proxy_guard import BlockedBounds
from GCWM.hosts.robodojo_scene import box_axes, solids, update_scene, world_size
from GCWM.hosts.slide_geometry import finger_gap, sweep_issue
from GCWM.hosts.slide_pose import update_pose
from GCWM.hosts.transport_preview import _pick_issue, _placed_box
from GCWM.preview_history import PreviewHistory
from .test_preview_history import add, blocked, waypoint
from .test_scene_memory import robot

REST = {a: np.zeros(6) for a in kin.ARMS}
CLOSED = {a: (0., 0.) for a in kin.ARMS}
HAND = kin.fk("left", REST["left"])
TCP = kin.tcp(HAND)
SIDES = [dict(center=[x, 0., 0.], size=[.008, .018, .018]) for x in (-.04, .04)]
OUTER = [.1, .02, .02]


def _slot(center=TCP, **options):
    args = dict(name="slot", center=center, size=OUTER, margin=0., parts=SIDES)
    return update_scene({}, "protect", **(args | options))


def _issue(scene, contact=None):
    return kin.pair_path_issue(REST, REST, spans=CLOSED, scene=scene, contact=contact)


def test_public_scene_and_attached_box_are_independent(robot):
    center = [.1, .1, .8]
    args = dict(center=center, size=OUTER, margin=.001, parts=deepcopy(SIDES), yaw_deg=15)
    scene = robot.protect("slot", **args)
    assert scene["obstacles"]["slot"]["parts"] == SIDES
    load = robot.payload_world("right", **args)["payloads"]["right"]
    args["parts"].clear()
    scene["obstacles"]["slot"]["parts"].clear()
    assert robot.scene()["obstacles"]["slot"]["parts"] == load["parts"] == SIDES
    wrist = robot.state().right
    rotation = kin.rot_from_quat(wrist.eef_quat)
    assert rotation @ load["axes"] == pytest.approx(box_axes(dict(yaw_deg=15)))


@pytest.mark.parametrize("arguments", [
    dict(parts=[]), dict(parts=[{}]), dict(parts=[dict(SIDES[0], yaw=1)]),
    dict(parts=[dict(SIDES[0], center=[0., 0., 1.])]),
    dict(parts=[dict(SIDES[0], size=[0., .02, .02])]),
    dict(parts=[dict(SIDES[0], size=[.04, .01, .01], yaw_deg=90)]),
    dict(parts=[dict(SIDES[0], yaw_deg=np.nan)]), dict(yaw_deg=np.inf),
])
def test_validate_local_bounds_before_replacing_existing_geometry(arguments):
    scene = _slot()
    prior = deepcopy(scene)
    with pytest.raises(ValueError):
        update_scene(scene, "protect", name="slot", center=TCP, size=OUTER, **arguments)
    assert scene == prior


def test_yaw_rotates_the_physical_box_and_aabb_does_not_fill_the_slot():
    args = dict(name="rail", center=TCP + [.03, 0, 0], size=[.064, .006, .006], margin=0.)
    assert _issue(update_scene({}, "protect", **args))
    rotated = update_scene({}, "protect", yaw_deg=90, **args)
    assert _issue(rotated) is None
    assert world_size(rotated["obstacles"]["rail"]) == pytest.approx([.006, .064, .006])
    assert _issue(_slot(parts=None))
    assert _issue(_slot()) is None
    assert _issue(_slot(yaw_deg=90)).details["part"] == 0


@pytest.mark.parametrize("shape", [dict(yaw_deg=30), dict(parts=SIDES), dict(axes=np.eye(3).tolist())])
def test_blocked_outer_bounds_never_fill_a_refined_shape(shape):
    tracker = BlockedBounds()
    hit = dict(collision=dict(arm="left", obstacle="slot"))
    coarse = _slot(parts=None, size=[.2, .2, .2])
    refined = _slot(parts=None)
    refined["obstacles"]["slot"].update(shape)
    tracker.record("preview_both", {}, hit, refined, None)
    assert not tracker.blocked
    tracker.record("preview_both", {}, hit, coarse, None)
    assert tracker.blocked and tracker.compare(refined, None) is refined
    refined["obstacles"]["slot/side"] = refined["obstacles"].pop("slot")
    assert tracker.compare(refined, None) is refined


def test_pad_support_does_not_assume_solid_material_in_a_hole():
    state = dict(left_ee_joint_state=[1.])
    shape = _slot()["obstacles"]["slot"]
    assert _pick_issue(state, "left", HAND, shape, opening_for_gap(80)) is None
    assert _pick_issue(state, "left", HAND, shape, opening_for_gap(30))[0] == "pads_outside_box"


def test_rotated_corner_clearance_and_local_padding_are_both_checked():
    # A thin diagonal crosses the square envelope, but misses the held object.
    center = TCP + HAND[:3, :3] @ [.15, 0., 0.]
    scene = update_scene({}, "payload", arm="left", size=[.002] * 3, offset=[.15, 0., 0.])
    args = dict(name="rail", center=center + [.02, -.02, 0], size=[.1, .004, .004], yaw_deg=45)
    update_scene(scene, "protect", margin=0., **args)
    assert _issue(scene) is None
    update_scene(scene, "protect", margin=.026, **args)
    assert _issue(scene).details["body"] == "payload"


def test_unqualified_contact_binds_only_one_component_and_reports_the_actual_part():
    permit = dict(arm="left", body="gripper", obstacle="slot", start=0.)
    scene = _slot(TCP + [.04, 0., 0.])
    hit = _issue(scene)
    assert hit.details["part"] == hit.contact_candidate["part"] == 0
    assert _issue(scene, hit.contact_candidate) is None
    assert _issue(scene, permit) is None
    assert _issue(scene, dict(permit, part=1)).details["part"] == 0
    both = _slot(parts=[dict(piece, center=[x, 0., 0.]) for piece, x in zip(SIDES, (-.003, .003))])
    assert _issue(both, permit).details["part"] == 1
    for part in (True, -1, 2, 1.5):
        with pytest.raises(ValueError, match="part"):
            _issue(scene, dict(permit, part=part))


def test_preview_history_keeps_explicit_part_zero_distinct_from_another_surface():
    history = PreviewHistory()
    for i in (0, 1):
        permit = dict(arm="right", body="gripper", obstacle="fixture", start=.5, part=i)
        add(history, blocked(), [dict(waypoint(.1), contact=permit)])
    assert sorted(row["allowed_contacts"][0]["part"] for row in history.summary()) == [0, 1]


def test_recheck_offset_uses_the_same_component_geometry():
    scene = _slot()
    scene["obstacles"]["slot"]["recheck_offset"] = [-.04, 0., 0.]
    hit = _issue(scene)
    assert hit.details["requires_remeasurement"] and hit.details["part"] == 1
    assert hit.contact_candidate is None


def test_implicit_permission_cannot_jump_across_a_gap_during_one_move():
    scene = _slot()
    permit = dict(arm="left", body="gripper", obstacle="slot", start=0.)
    start = dict(REST, left=np.array([.17, 0, 0, 0, 0, 0]))
    end = dict(REST, left=-start["left"])
    assert not kin.pair_path_issue(start, REST, CLOSED, scene=scene, contact=permit)
    assert not kin.pair_path_issue(REST, end, CLOSED, scene=scene, contact=permit)
    states = {f"{a}_arm_joint_state": q for a, q in start.items()}
    host = SimpleNamespace(_last_obs=dict(state=states), _check_cancelled=lambda: None)
    route = {a: [REST[a], end[a]] for a in kin.ARMS}
    _, (hit, _) = tools._checked_segment(host, start, route, {}, {}, CLOSED, scene, permit)
    assert hit.details["part"] == 1 and "part" not in permit


def test_handoff_contact_binds_only_the_selected_load_component():
    right = kin.fk("right", REST["right"])
    center = kin.tcp(right) + [.04, 0., 0.]
    held = world_payload(center, OUTER, 0., TCP, HAND[:3, :3], source=dict(parts=SIDES))
    scene = update_scene({}, "payload", arm="left", **held)
    hit = _issue(scene)
    assert hit.contact_candidate == dict(arm="right", obstacle="left_payload", body="gripper",
                                         start=0., part=0)
    assert not _issue(scene, hit.contact_candidate)
    assert _issue(scene, dict(hit.contact_candidate, part=1)).details["part"] == 0


@pytest.mark.parametrize("moving_slot", [True, False])
def test_translation_through_rotated_slot_or_wall_between_clear_endpoints(moving_slot):
    scene = _slot([0., 0., .8], yaw_deg=90)
    moving = "slot" if moving_slot else "pin"
    direction = -1 if moving_slot else 1
    for y in (0., .04):
        update_scene(scene, "protect", name="pin", center=[-.1, y, .8], size=[.002] * 3, margin=0.)
        assert shifted_scene(scene, moving, [0., 0.])[1]["clear"]
        end, report = shifted_scene(scene, moving, [direction * .2, 0.])
        assert shifted_scene(end, moving, [0., 0.])[1]["clear"]
        assert report["clear"] == (y == 0.)
        assert end["obstacles"]["slot"]["parts"] == SIDES


def test_attachment_rotation_handoff_and_placement_transform_local_parts_once():
    scene = _slot(TCP + [.02, .16, 0.], yaw_deg=27,
                  parts=[dict(piece, size=[.006] * 3, yaw_deg=15) for piece in SIDES])
    source = deepcopy(scene["obstacles"]["slot"])
    attach_pickup(scene, dict(arm="left", name="slot", xyz=TCP), HAND[:3, :3])
    sweep = kin._SceneSweep(scene, None, None, {})
    load = scene["payloads"]["left"]
    twist = np.eye(4)
    twist[:3, :3] = kin.orientation(16, 28, 39)
    twist[:3, 3] = [.01, -.03, .2]
    placed = _placed_box(source, load, np.asarray(load["axes"]).T, twist @ HAND)
    carried = sweep.load_solids("left", twist @ HAND)
    other = kin.fk("right", REST["right"])
    picked = world_payload(placed["center"], placed["size"], 0., kin.tcp(other),
                           other[:3, :3], source=placed)
    taken = kin._SceneSweep(dict(payloads=dict(right=picked)), None, None, {}).load_solids("right", other)
    for (i, initial, _), (_, after, _), (_, held, _), (_, again, _) in zip(
            solids(source), solids(placed), carried, taken, strict=True):
        assert i in (0, 1)
        assert after == pytest.approx(twist @ initial)
        assert held == pytest.approx(after)
        assert again == pytest.approx(after)
    assert placed["size"] == source["size"]


def test_payload_opening_is_free_and_its_wall_sweeps_a_thin_obstacle():
    scene = _slot(TCP + HAND[:3, :3] @ [.16, 0., 0.],
                  parts=[dict(piece, size=[.002] * 3) for piece in SIDES])
    source = scene["obstacles"]["slot"]
    attach_pickup(scene, dict(arm="left", name="slot", xyz=TCP), HAND[:3, :3])
    args = dict(name="pin", size=[.002] * 3, margin=0.)
    update_scene(scene, "protect", center=source["center"], **args)
    assert _issue(scene) is None
    update_scene(scene, "protect", center=solids(source)[0][1][:3, 3], **args)
    low = dict(REST, left=np.array([-.019, 0, 0, 0, 0, 0]))
    high = dict(REST, left=-low["left"])
    for q in (low, high):
        assert kin.pair_path_issue(q, q, scene=scene) is None
    hit = kin.pair_path_issue(low, high, scene=scene)
    assert hit.details["body"] == "payload" and 0. < hit.details["path_progress"] < 1.


def test_slide_uses_physical_parts_and_preserves_signed_angles():
    scene = _slot(yaw_deg=1)
    box = scene["obstacles"]["slot"]
    assert finger_gap("left", REST["left"], (0., 0.), box, joint_feedback=False) > 0.
    assert sweep_issue("right", box, REST, [REST], CLOSED, scene, joint_feedback=False) is None
    hit = sweep_issue("right", box, REST, [REST], CLOSED, scene, joint_feedback=False, delta_xy=(.08, 0))
    assert hit.details["arm"] == "left" and hit.details["part"] == 0
    shifted, pose = update_pose(box, [.01, .02], 2.)
    final, _ = update_pose(shifted, [-.01, -.02], -3., pose)
    assert final["parts"] == SIDES and final["size"] == OUTER
    assert box_axes(final) == pytest.approx(np.eye(3))
    assert final["center"] == pytest.approx(TCP)
