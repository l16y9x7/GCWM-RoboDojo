"""Flat support rays must hit the load in its own frame, below the grip."""

from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.contact_evidence import ContactWitness
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_sight as sight
from GCWM.hosts.layout_geometry import world_payload


TCP = np.array([0., 0., .86])


def _support(rotation, payload, near, far):
    pose = np.eye(4)
    pose[2, 3] = 1.86
    view = sight.View(sight.intrinsic_matrix(800.), pose)
    marks = {"near": view.project(near)[:2], "far": view.project(far)[:2]}
    witness = ContactWitness(1, (), dict.fromkeys(marks, view), marks, flat_support=True)
    wrist = SimpleNamespace(tcp_pos=TCP, eef_quat=kin.quat_wxyz(rotation))
    return witness.check_region(wrist, [TCP], payload)


@pytest.mark.parametrize("axes", [None, np.eye(3).tolist()])
def test_flat_support_keeps_legacy_tcp_aligned_payload(axes):
    payload = dict(size=[.24, .03, .012], offset=[0., 0., -.02], margin=.001)
    if axes is not None:
        payload["axes"] = axes
    centre = TCP + payload["offset"]
    near = centre - [.11, 0., 0.]
    assert _support(np.eye(3), payload, near, centre + [.11, 0., 0.]) is None
    assert "support for far" in _support(np.eye(3), payload, near, centre + [0., .11, 0.])


def test_flat_support_rotates_with_tcp_after_box_registration():
    quarter_turn = kin.orientation(0, 0, 0)
    payload = dict(size=[.24, .03, .012], offset=[0., 0., -.02], margin=.001,
                   axes=quarter_turn.tolist())
    centre = TCP + payload["offset"]
    across = (centre - [.11, 0., 0.], centre + [.11, 0., 0.])
    along = (centre - [0., .11, 0.], centre + [0., .11, 0.])
    assert _support(np.eye(3), payload, *along) is None
    assert "support for near" in _support(np.eye(3), payload, *across)
    assert _support(quarter_turn, payload, *across) is None
    assert "support for near" in _support(quarter_turn, payload, *along)


def test_flat_support_keeps_eccentric_offset_in_tcp_frame():
    rotation = kin.orientation(60, 15, 20)
    offset = np.array([.025, -.065, -.05])
    centre = TCP + offset
    payload = world_payload(centre, [.24, .03, .012], .001, TCP, rotation)
    near, far = centre - [.11, 0., 0.], centre + [.11, 0., 0.]
    assert _support(rotation, payload, near, far) is None
    assert "support for far" in _support(rotation, payload, near, far + [0., -.04, 0.])
    # A larger bounding sphere or re-centering the load at the TCP would pass this mark.
    assert "support for far" in _support(rotation, payload, near, TCP + [.11, 0., -.05])


def test_tilted_grasp_turns_the_entire_offset_box_about_the_tcp():
    pickup = kin.orientation(60, 15, 20)
    turn = kin.orientation(0, -50, 0)
    offset = np.array([0., .06, -.045])
    payload = world_payload(TCP + offset, [.24, .03, .012], .001, TCP, pickup)
    original = offset + np.array([[-.11, 0., 0.], [.11, 0., 0.]])
    rotated = TCP + original @ turn.T
    assert _support(turn @ pickup, payload, *rotated) is None
    assert _support(turn @ pickup, payload, *(TCP + original)) is not None


def test_flat_support_does_not_accept_a_rotated_box_entirely_above_grip():
    payload = dict(size=[.24, .03, .012], offset=[0., 0., .04], margin=.001,
                   axes=kin.orientation(0, 0, 0).tolist())
    centre = TCP + payload["offset"]
    assert "support for near" in _support(np.eye(3), payload, centre - [0., .11, 0.],
                                          centre + [0., .11, 0.])
