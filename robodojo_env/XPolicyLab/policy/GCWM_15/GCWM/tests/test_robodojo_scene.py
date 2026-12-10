"""Synthetic geometry checks. No simulator state or task-specific fixtures."""

import pytest

np = pytest.importorskip("numpy")

from GCWM.hosts import robodojo_kinematics as kin  # noqa: E402

REST = {a: np.zeros(6) for a in kin.ARMS}
POSE = kin.fk("left", REST["left"])
SMALL = [.002] * 3


def local(x, y=0, z=0):
    return kin.tcp(POSE) + POSE[:3, :3] @ [x, y, z]


def protect(scene, point, name="fixture"):
    return kin.update_scene(scene, "protect", name=name, center=point, size=SMALL, margin=0)


def issue(scene, **kwargs):
    return kin.pair_path_issue(REST, REST, scene=scene, **kwargs)


def test_local_registry_snapshot_validation_and_removal():
    scene = {}
    snapshot = protect(scene, local(0))
    snapshot["obstacles"].clear()
    assert "fixture" in issue(scene)
    assert not issue({})
    for value in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            kin.update_scene(scene, "protect", name="fixture", center=[0]*3, size=[1, 1, value])
    kin.update_scene(scene, "unprotect", name="fixture")
    assert not issue(scene)


def test_contact_is_limited_to_named_fingers_and_motion_interval():
    scene = {}
    protect(scene, local(0))
    permit = dict(arm="left", obstacle="fixture", body="gripper", start=.8)
    assert "left gripper" in issue(scene, contact=permit, progress=(.7, .79))
    assert not issue(scene, contact=permit, progress=(.8, 1))
    protect(scene, local(0), "neighbor")
    assert "neighbor" in issue(scene, contact=permit, progress=(.8, 1))
    kin.update_scene(scene, "unprotect", name="neighbor")
    protect(scene, local(-.070))
    assert issue(scene, contact=permit, progress=(.8, 1))  # palm remains protected
    with pytest.raises(ValueError):
        issue(scene, contact=dict(permit, obstacle="unknown"))


def test_payload_moves_with_tcp_and_sweeps_between_clear_endpoints():
    scene = {}
    point = local(.16)
    protect(scene, point)
    assert not issue(scene)
    kin.update_scene(scene, "payload", arm="left", offset=[.16, 0, 0], size=SMALL, margin=0)
    a = dict(REST, left=np.array([-.019, 0, 0, 0, 0, 0]))
    b = dict(REST, left=-a["left"])
    assert not kin.pair_path_issue(a, a, scene=scene)
    assert not kin.pair_path_issue(b, b, scene=scene)
    reason = kin.pair_path_issue(a, b, scene=scene)
    assert "left payload" in reason and "path_progress" in reason and "clearance_mm" in reason
    assert reason.details["obstacle"] == "fixture" and 0 < reason.details["path_progress"] < 1
    permit = dict(arm="left", body="payload", obstacle="fixture", start=.25)
    assert not kin.pair_path_issue(a, b, scene=scene, contact=permit)
    kin.update_scene(scene, "clear_payload", arm="left")
    assert not issue(scene)


def test_payload_table_handoff_and_other_payload():
    scene = {}
    kin.update_scene(scene, "payload", arm="left", size=SMALL, offset=[0, 0, -.16])
    assert "table" in issue(scene)
    assert not issue(scene, contact=dict(arm="left", body="payload", obstacle="table", start=0))
    right = kin.fk("right", REST["right"])
    offset = POSE[:3, :3].T @ (kin.tcp(right) - kin.tcp(POSE))
    kin.update_scene(scene, "payload", arm="left", size=SMALL, offset=offset)
    assert "right gripper" in issue(scene)
    permit = dict(arm="right", body="gripper", obstacle="left_payload", start=0)
    assert not issue(scene, contact=permit)
    kin.update_scene(scene, "payload", arm="right", size=SMALL)
    assert "right payload" in issue(scene, contact=permit)


def test_jaw_sweep_and_forearm_are_checked():
    scene = {}
    protect(scene, local(.008, .040))
    assert not issue(scene, spans=dict.fromkeys(kin.ARMS, (0., 0.)))
    assert "gripper" in issue(scene, spans=dict.fromkeys(kin.ARMS, (0., 1.)))
    protect(scene, kin.frames("left", REST["left"])[2][:3, 3])
    assert "left arm" in issue(scene)
