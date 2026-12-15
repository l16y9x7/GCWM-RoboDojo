from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts.layout_geometry import attach_pickup
from .test_scene_graph import graph
from .test_scene_memory import robot, box, call


@pytest.mark.parametrize("arm,other", [("left", "right"), ("right", "left")])
def test_world_box_round_trip_and_graph(robot, arm, other):
    robot.protect("nearby", [.01, .1, .8], [.01, .01, .03])
    robot.payload(other, [.03, .04, .02])
    original = robot.scene()
    wrist = robot.state().arm(arm)
    rotation = kin.rot_from_quat(wrist.eef_quat)
    center = np.asarray(wrist.tcp_pos) + [.03, -.017, -.009]
    size = [.12, .09, .03]
    result = robot.payload_world(arm, center, size, margin=.002)
    load = result["payloads"][arm]
    assert result["obstacles"] == original["obstacles"]
    assert result["payloads"][other] == original["payloads"][other]
    assert rotation @ load["axes"] == pytest.approx(np.eye(3))
    assert rotation @ load["offset"] + wrist.tcp_pos == pytest.approx(center)
    assert load["size"] == size and load["margin"] == .002
    fact = robot._ledger.memory._facts["load/" + arm]
    assert fact["status"] == "estimated"
    assert all(fact[k] == load[k] for k in ("axes", "offset", "size", "margin"))
    assert not robot._contact_evidence and not any(r.stateful for r in robot._ledger.records)
    trial = dict(obstacles=dict(item=dict(center=center, size=size, margin=.002)), payloads={})
    attach_pickup(trial, dict(arm=arm, name="item", xyz=wrist.tcp_pos), rotation)
    assert trial["payloads"][arm] == load
    result["payloads"][arm]["axes"][0][0] += 1
    assert robot.scene()["payloads"][arm] == trial["payloads"][arm]
    robot.clear_payload(arm)
    assert robot.scene() == original


def test_near_face_projects_the_padded_box_on_withdrawal(robot):
    wrist = robot.state().left
    robot.payload_world("left", wrist.tcp_pos, [.031, .042, .081], margin=.003)
    check = SimpleNamespace(near_face=None)
    robot._withdrawals["left"] = check
    robot.clear_payload("left")
    corners = (np.array(list(np.ndindex(2, 2, 2))) - .5) * [.037, .048, .087]
    assert check.near_face == pytest.approx(min(corners @ kin.rot_from_quat(wrist.eef_quat)[:, 0]))


def test_legacy_load_replaces_world_axes(robot):
    robot.payload_world("left", [.1, .1, .85], [.06, .07, .09])
    robot.payload("left", [.1, .2, .3], [.01, .02, .03])
    assert robot.scene()["payloads"]["left"] == dict(
        offset=[.01, .02, .03], size=[.1, .2, .3], margin=0.)
    assert "axes" not in robot._ledger.memory._facts["load/left"]


def test_world_box_notice_only_before_transport(graph):
    box(graph, "O1")
    graph.set_context(cell=2)
    call(graph, "grip", dict(arm="left", gripper=1, contact=dict(
        arm="left", body="gripper", obstacle="O1", start=0)),
        dict(step=1, holding=True, arms=dict(left=dict(gap_mm=20))), n=3)
    before = deepcopy(graph.memory._holds)
    note = graph.memory.notice()["updates"][0]
    assert note["world_box"] == "O1" and "payload_world('left'" in note["next"]
    call(graph, "scene", dict(op="payload", arm="left", offset=[0, 0, 0],
                              size=[.03, .02, .01], margin=.001, axes=np.eye(3).tolist()))
    assert not graph.memory.notice() and graph.memory._holds == before
    fact = graph.memory._facts["load/left"]
    assert fact["entity"] == "O1" and fact["cycle"] == before["left"]["cycle"]
