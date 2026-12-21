"""Relative placements describe desired outcomes and never change the physical scene."""

from copy import deepcopy

import numpy as np
import pytest

from GCWM._backend import Ledger
from GCWM.hosts.robodojo_scene import box_axes
from GCWM.relative_goal import reference_box

from .test_scene_memory import call, close, measure

IDENTITY = np.eye(3).tolist()
GOAL = [0.04, 0.10, 0.86]


def place(log, name="O2", x=0.0, yaw=0.0):
    call(log, "scene", dict(op="protect", name=name, center=[x, 0.1, 0.8],
                            size=[0.12, 0.08, 0.05], yaw_deg=yaw, margin=0.002))


def plan():
    return dict(next_id=1, milestones=[
        dict(id=1, name="first", refs=["O1", "O2"], status="active"),
        dict(id=2, name="second", refs=["O3", "O4"], status="pending"),
    ])


@pytest.fixture
def log():
    ledger = Ledger()
    mem = ledger.memory
    mem.lite_mode = True
    mem.declare(["piece", "support", "other", "base"])
    mem.sync_plan(plan())
    for name, x in (("O1", -.3), ("O2", 0.), ("O3", -.2), ("O4", .3)):
        place(ledger, name, x)
    mem.begin_cell()
    return ledger


def goal(mem, oid="O1", snapshot=None):
    return mem.read(oid, snapshot)["facts"].get("placement/" + oid)


def test_relative_goal_tracks_3d_orientation_and_keeps_observations_separate(log):
    m = log.memory
    place(log, yaw=90)
    before = deepcopy(m.boxes)
    tilt = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    assert m.remember_placement("O1", "O2", GOAL, tilt)
    assert m.boxes == before and m.notice() is None
    original = m.version
    intent = goal(m)
    assert intent["status"] == "planned"
    assert intent["local_center_m"] == pytest.approx([0, -.04, .06])
    assert m.read("support")["facts"]["placement/O1"] == intent
    assert m.remember_placement("O1", "O2", GOAL, tilt) and m.version == original

    place(log, x=.12, yaw=180)
    updated = goal(m)
    assert updated["target_center_m"] == pytest.approx([.12, .14, .86])
    np.testing.assert_allclose(updated["target_axes"], box_axes(dict(yaw_deg=90)) @ tilt, atol=1e-9)
    assert goal(m, snapshot=original) == intent
    assert m.notice()["updates"][0]["placement"] == "O1"
    assert "position/O1" not in m.read("O1")["facts"]
    assert m.boxes["O1"] == before["O1"]
    m.begin_cell()
    place(log, x=.12, yaw=180)
    assert goal(m) == updated and m.notice() is None


@pytest.mark.parametrize("initial_yaw", [0., 20.])
def test_observed_slide_accumulates_and_ambiguous_motion_expires_target(log, initial_yaw):
    m = log.memory
    place(log, yaw=initial_yaw)
    m.remember_placement("O1", "O2", GOAL, IDENTITY)
    for n, status in enumerate(("followed", "confirmed"), 1):
        slide = dict(object="O2", status=status, center=[n * .02, .1, .8],
                     size=[.13, .09, .05], yaw_deg=4.)
        call(log, "move_pose", dict(arm="left"), dict(step=n, slide=slide), n=3)
    rot = box_axes(dict(yaw_deg=8.))
    np.testing.assert_allclose(goal(m)["target_axes"], rot, atol=1e-9)
    np.testing.assert_allclose(goal(m)["target_center_m"], [.04, .1, .8] + rot @ [.04, 0., .06])
    anchor = reference_box(m, "O2")
    np.testing.assert_allclose(anchor["center"], [.04, .1, .8])
    np.testing.assert_allclose(anchor["size"], [.12, .08, .05])
    np.testing.assert_allclose(anchor["axes"], box_axes(dict(yaw_deg=initial_yaw + 8.)))
    call(log, "move_pose", dict(arm="left"),
         dict(step=3, slide=dict(object="O2", status="uncertain")), n=3)
    assert goal(m)["status"] == "needs_review" and "target_center_m" not in goal(m)
    assert reference_box(m, "O2") is None
    assert not m.remember_placement("O1", "O2", GOAL, IDENTITY)


@pytest.mark.parametrize("change", ["unprotect", "changed", "grasp", "conflict"])
def test_lost_reference_withdraws_only_the_world_estimate(log, change):
    m = log.memory
    m.remember_placement("O1", "O2", GOAL, IDENTITY)
    m._transport_intent = (m._goal_key(), "O1", "left", dict(base=GOAL))
    if change == "unprotect":
        call(log, "scene", dict(op="unprotect", name="O2"))
    elif change == "changed":
        m.observe("support", evidence="cam_head", changed=True)
    elif change == "conflict":
        measure(log, "O2", x=.04)
    else:
        close(log, name="O2")
        m.loss("right", 2)
    intent = goal(m)
    assert intent["status"] == "needs_review"
    assert intent["local_center_m"] == pytest.approx([.04, 0, .06])
    assert "target_center_m" not in intent and "target_axes" not in intent
    assert m.transport_target("O1", "left") is None
    assert any(n.get("placement") == "O1" for n in m.notice()["updates"] if isinstance(n, dict))
    m.begin_cell()
    place(log, x=.04)
    assert goal(m)["target_center_m"] == pytest.approx([.08, .1, .86])


def test_replace_only_the_named_item_and_retire_goals_independently(log):
    m = log.memory
    m.remember_placement("O1", "O2", GOAL, IDENTITY)
    m.remember_placement("O3", "O4", [.3, .1, .85], IDENTITY)
    assert goal(m, "O3")["milestone_id"] == 2
    m.remember_placement("O1", "O4", [.32, .1, .9], IDENTITY)
    place(log, "O2", x=.02)
    assert m.notice() is None
    place(log, "O4", x=.24)
    assert goal(m)["target_center_m"] == pytest.approx([.26, .1, .9])
    assert goal(m, "O3")["target_center_m"] == pytest.approx([.24, .1, .85])
    prior = m.version
    goals = plan()
    goals["milestones"][0]["status"] = "completed"
    goals["next_id"] = 2
    m.sync_plan(goals)
    assert goal(m) is None and goal(m, snapshot=prior) and goal(m, "O3")
    assert all(n.get("placement") != "O1" for n in m.notice()["updates"] if isinstance(n, dict))
    goals["milestones"][1]["target"] = "different target"
    m.sync_plan(goals)
    assert goal(m, "O3") is None


def test_large_disagreement_does_not_need_a_second_collision_box(log):
    m = log.memory
    assert m.remember_placement("O1", "O2", GOAL, IDENTITY)
    measure(log, "O2", x=.25)
    assert "O2" not in m.guards and "target_center_m" not in goal(m)
    assert not m.remember_placement("O1", "O2", GOAL, IDENTITY)
    measure(log, "O2", found=False)
    assert "target_center_m" not in goal(m)
    assert reference_box(m, "O2") is None
    place(log, x=.25)
    assert goal(m)["target_center_m"] == pytest.approx([.29, .1, .86])


def test_unrelated_motion_and_source_grasp_do_not_move_the_destination(log):
    m = log.memory
    m.remember_placement("O1", "O2", GOAL, IDENTITY)
    original = goal(m)
    close(log, name="O1")
    call(log, "scene", dict(op="unprotect", name="O1"))
    call(log, "wait", {}, dict(step=2), n=1)
    place(log, "O4", x=.26)
    assert goal(m) == original


def test_invalid_or_non_lite_requests_leave_no_trace(log):
    m = log.memory
    before = m.version
    assert not m.remember_placement("O1", "O1", GOAL, IDENTITY)
    assert not m.remember_placement("O1", "absent", GOAL, IDENTITY)
    assert not m.remember_placement("O1", "O2", [np.nan, 0, 0], IDENTITY)
    assert not m.remember_placement("O1", "O2", GOAL, -np.eye(3))
    m.lite_mode = False
    assert not m.remember_placement("O1", "O2", GOAL, IDENTITY)
    assert m.version == before and m.notice() is None
