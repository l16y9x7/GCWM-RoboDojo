"""Rigid, off-centre payloads in the host's real forward kinematics."""

from itertools import product

import numpy as np
import pytest

from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts.slide_geometry import sweep_issue

REST = {a: np.zeros(6) for a in kin.ARMS}
POSE = {a: kin.fk(a, REST[a]) for a in kin.ARMS}
RX = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
RY = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
THIN = [.003, .12, .003]


def _local(arm, xyz):
    return kin.tcp(POSE[arm]) + POSE[arm][:3, :3] @ xyz


def _register(scene, arm, center, size=THIN, **options):
    offset = POSE[arm][:3, :3].T @ (center - kin.tcp(POSE[arm]))
    return kin.update_scene(scene, "payload", arm=arm, offset=offset, size=size, **options)


def _issue(scene, **kwargs):
    return kin.pair_path_issue(REST, REST, scene=scene, **kwargs)


@pytest.mark.parametrize("axes", [
    None, [1, 0, 0], np.eye(4), np.diag([1, 1, -1]), np.diag([1, 1, 1.001]),
    np.diag([1, 1, np.nan]), np.diag([1, 1, np.inf]), [[1, .001, 0], [0, 1, 0], [0, 0, 1]],
    np.diag([2, .5, 1]), np.diag([0, 1, 1]),
])
def test_payload_rejects_nonrotations_without_mutating_previous_load(axes):
    scene = {}
    before = kin.update_scene(scene, "payload", arm="left", size=THIN)
    assert before["payloads"]["left"] == dict(size=THIN, offset=[0., 0., 0.], margin=0.)
    with pytest.raises(ValueError, match="axes"):
        kin.update_scene(scene, "payload", arm="left", size=THIN, axes=axes)
    assert scene == before
    with pytest.raises(ValueError, match="axes"):
        _issue({"payloads": {"left": dict(before["payloads"]["left"], axes=axes)}})


def test_frame_is_rigid_in_tcp_coordinates_and_reach_includes_every_padded_corner():
    scene = {}
    offset = [.22, -.07, .04]
    axes = kin.orientation(36, 23, -52)
    snapshot = kin.update_scene(scene, "payload", arm="left", offset=offset,
                                size=THIN, margin=.008, axes=axes)
    assert snapshot["payloads"]["left"]["axes"] == axes.tolist()
    snapshot["payloads"]["left"]["axes"][0][0] = 99
    sweep = kin._SceneSweep(scene, None, None, {})
    wrist = kin.fk("left", np.array([.6, .8, -.4, .7, -.5, -.9]))
    box = sweep.load_pose("left", wrist)
    center, half = sweep.loads["left"]
    local = np.array(list(product((-1., 1.), repeat=3))) * (np.array(THIN) / 2 + .008)
    expected = kin.tcp(wrist) + (offset + local @ axes.T) @ wrist[:3, :3].T
    observed = box[:3, 3] + (center + np.sign(local) * half) @ box[:3, :3].T
    np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)
    radius = np.linalg.norm(expected - wrist[:3, 3], axis=1).max()
    np.testing.assert_allclose(sweep.reach["left"], kin._REACH + radius - .19, atol=1e-12, rtol=0)


def test_table_contact_window_and_legacy_shape():
    scene = {}
    center = _local("left", [.16, 0, 0])
    for opts in ({}, {"axes": np.eye(3)}):
        _register(scene, "left", center, [.004, .32, .004], **opts)
        assert _issue(scene) is None
    _register(scene, "left", center, [.004, .32, .004], axes=RX)
    contact = dict(arm="left", obstacle="table", body="payload", start=.8)
    assert _issue(scene, contact=contact, progress=(0, .7)).details["obstacle"] == "table"
    assert _issue(scene, contact=contact, progress=(.8, 1)) is None


def test_midsegment_loaded_sweep_and_protected_box():
    scene = {}
    center = _local("left", [.16, 0, 0])
    target = center + [0, 0, .05]
    avoid = [(target-.001, target+.001)]
    _register(scene, "left", center)
    assert _issue(scene, avoid=avoid) is None
    _register(scene, "left", center, axes=RX)
    assert _issue(scene, avoid=avoid).details["obstacle"] == "home avoid box"
    kin.update_scene(scene, "protect", name="post", center=target, size=[.002]*3, margin=0)
    a = dict(REST, left=np.array([-.019, 0, 0, 0, 0, 0]))
    b = dict(REST, left=-a["left"])
    assert not kin.pair_path_issue(a, a, scene=scene)
    assert not kin.pair_path_issue(b, b, scene=scene)
    hit = kin.pair_path_issue(a, b, scene=scene)
    assert hit.details["obstacle"] == "post" and 0 < hit.details["path_progress"] < 1


def test_slanted_box_and_measurement_recheck_use_same_axes():
    scene = {}
    center = _local("left", [.16, 0, 0])
    c = np.sqrt(.5)
    _register(scene, "left", center, axes=[[1, 0, 0], [0, c, -c], [0, c, c]])
    # Two corners of the enclosing AABB. Only the second is inside the OBB.
    target = _local("left", [.16, .036, -.036])
    kin.update_scene(scene, "protect", name="test", center=target, size=[.003]*3, margin=0)
    assert _issue(scene) is None
    scene["obstacles"]["test"]["recheck_offset"] = [0, 0, .072]
    assert _issue(scene).details["requires_remeasurement"]


@pytest.mark.parametrize("body", ["arm", "gripper"])
def test_rotated_box_checks_other_arm_and_preserves_finger_contact_exception(body):
    scene = {}
    if body == "arm":
        center = kin.frames("right", REST["right"])[-2][:3, 3] + [0, 0, .15]
        size = [.19, .004, .004]
    else:
        center = kin.tcp(POSE["right"]) + [0, .1, 0]
        size = [.004, .01, .21]
    _register(scene, "left", center, size)
    assert _issue(scene) is None
    _register(scene, "left", center, size, axes=RY)
    assert _issue(scene).details["obstacle"] == "right " + body
    permit = dict(arm="right", body="gripper", obstacle="left_payload", start=0)
    assert bool(_issue(scene, contact=permit)) == (body == "arm")


def test_both_payload_frames_matter_for_mutual_overlap():
    scene = {}
    for left, right in product((False, True), repeat=2):
        _register(scene, "left", np.array([0., 0., .93]), **({"axes": RX} if left else {}))
        _register(scene, "right", np.array([0., 0., 1.03]), **({"axes": RX} if right else {}))
        hit = _issue(scene)
        if left and right:
            assert hit.details["obstacle"] == "right payload"
        else:
            assert hit is None


@pytest.mark.parametrize("arm,other", [("left", "right"), ("right", "left")])
def test_slide_crosses_only_rotated_opposite_load(arm, other):
    scene = {}
    panel = dict(center=[-.05, 0., .98], size=[.004]*3, margin=0.)
    scene["obstacles"] = {"panel": panel}

    def slide():
        return sweep_issue(arm, panel, REST, [REST], dict.fromkeys(kin.ARMS, (1., 1.)), scene,
                           joint_feedback=True, delta_xy=(.10, 0.))

    _register(scene, other, np.array([0., 0., .93]))
    assert slide() is None
    _register(scene, other, np.array([0., 0., .93]), axes=RX)
    assert slide().details["body"] == "payload"
