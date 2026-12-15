"""Object motion relative to both arms, including the working hand's free finger."""

import numpy as np
import pytest

from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts.slide_geometry import finger_gap, finger_gaps, sweep_issue

OPEN = dict.fromkeys(kin.ARMS, (1., 1.))
REST = {arm: [0.] * 6 for arm in kin.ARMS}


def _down(arm, y, z=.795, *, x=None):
    target = np.eye(4)
    target[:3, :3] = kin.orientation(90, 0, 0)
    if x is None:
        x = -.15 if arm == "left" else .2
    target[:3, 3] = [x, y, z]
    solution = kin.solve(arm, target, REST[arm], pos_tol=1e-5, rot_tol_deg=.001)
    assert solution.ok
    return solution.q


def _issue(box, start, end, *, delta=None, payloads=None, arm="right"):
    scene = dict(obstacles=dict(panel=box), payloads=payloads or {})
    return sweep_issue(arm, box, start, [end], OPEN, scene,
                       joint_feedback=True, delta_xy=delta)


@pytest.mark.parametrize("direction", [1, -1], ids=["push", "pull"])
@pytest.mark.parametrize(("arm", "other"), [("right", "left"), ("left", "right")])
def test_panel_meets_opposite_hand_or_payload_midstroke(direction, arm, other):
    y = -.198 - direction * .048
    panel = dict(center=[0, y, .785], size=[.64, .04, .04], margin=0)
    start = {other: _down(other, -.198), arm: _down(arm, y - direction * .034)}
    end = {**start, arm: _down(arm, y + direction * .062)}
    assert _issue(panel, start, start, arm=arm) is None
    moved = dict(panel, center=[0, y + direction * .096, .785])
    assert _issue(moved, end, end, arm=arm) is None
    for issue in (_issue(panel, start, end, arm=arm),
                  _issue(panel, start, start, arm=arm, delta=[0, direction * .096])):
        assert issue.details["arm"] == other and issue.details["body"] == "gripper"
        assert issue.details["obstacle"] == "panel" and 0 < issue.details["path_progress"] < 1
    start[other] = end[other] = _down(other, -.198, .92)
    assert _issue(panel, start, end, arm=arm) is None
    load = dict(offset=[.132, -.08, 0], size=[.04, .022, .04], margin=.002)
    issue = _issue(panel, start, end, arm=arm, payloads={other: load})
    assert issue.details["arm"] == other and issue.details["body"] == "payload"


def test_slide_checks_links_between_samples_when_both_endpoints_and_midpoint_clear():
    box = dict(center=[.2, -.45, .79], size=[.01, .01, .025], margin=0.)
    # Only the left arm base lies on the path. The box reaches it well past halfway.
    for x in (.2, -.125, -.45):
        assert _issue(dict(box, center=[x, -.45, .79]), REST, REST) is None
    issue = _issue(box, REST, REST, delta=[-.65, 0])
    assert issue.details["arm"] == "left" and issue.details["body"] == "arm"
    assert .5 < issue.details["path_progress"] < 1.


def test_parallel_arm_must_cross_at_the_same_time_to_block_slide():
    panel = dict(center=[.2, -.246, .785], size=[.64, .04, .04], margin=0)
    start = dict(left=_down("left", -.198), right=_down("right", -.280))
    end = dict(left=_down("left", -.052), right=_down("right", -.184))
    assert _issue(panel, start, end) is None  # The opposite hand has already moved away.
    start["left"] = _down("left", -.12)
    end["left"] = _down("left", -.216)
    assert _issue(panel, start, end).details["body"] == "gripper"


def test_finger_gap_excludes_object_margin_and_the_palm():
    q = _down("right", -.28)
    box = dict(center=[.2, -.234, .785], size=[.64, .04, .04], margin=.02)
    gap = finger_gap("right", q, (1., 1.), box, joint_feedback=True)
    assert gap == pytest.approx(.0065, abs=1e-5)
    box["center"][1] -= .012
    assert finger_gap("right", q, (1., 1.), box, joint_feedback=True) < 0
    pose = kin.fk("right", q)
    centre = pose[:3, 3] + pose[:3, 0] * .064
    palm = dict(center=centre, size=[.005] * 3, margin=0.)
    assert finger_gap("right", q, (1., 1.), palm, joint_feedback=True) > 0


@pytest.mark.parametrize("arm,x", [("left", -.15), ("right", .15)])
def test_slide_cannot_cross_own_base_even_with_clear_endpoints(arm, x):
    start = {**REST, arm: _down(arm, -.331, x=x)}
    end = {**REST, arm: _down(arm, -.501, x=x)}
    panel = dict(center=[x, -.365, .785], size=[.36, .04, .04], margin=0.)
    moved = dict(panel, center=[x, -.535, .785])
    assert _issue(panel, start, start, arm=arm) is None
    assert _issue(moved, end, end, arm=arm) is None
    for delta in (None, (0., -.17)):
        hit = _issue(panel, start, end, arm=arm, delta=delta)
        assert hit.details["arm"] == arm and hit.details["body"] == "arm"
        assert 0 < hit.details["path_progress"] < 1
        narrow = dict(panel, size=[.18, .04, .04])
        assert _issue(narrow, start, end, arm=arm, delta=delta) is None


@pytest.mark.parametrize("side", [-1, 1])
def test_only_finger_already_at_the_edge_can_touch_the_part(side):
    q = _down("right", -.28)
    start = dict(REST, right=q)
    box = dict(center=[.2 + side * .047, -.28, .785], size=[.012, .02, .04], margin=0.)
    gaps = finger_gaps("right", q, OPEN["right"], box, joint_feedback=True)
    assert gaps.min() < 0 < gaps.max()
    assert _issue(box, start, start, delta=(-side * .035, 0.)) is None
    hit = _issue(box, start, start, delta=(-side * .12, 0.))
    assert hit.details["arm"] == "right" and hit.details["body"] == "gripper"
    assert .5 < hit.details["path_progress"] < 1


def test_working_palm_is_still_checked_when_the_part_moves():
    # Cross the outer rail away from link6 and the two fingers.
    pose = kin.fk("right", REST["right"])
    centre = pose[:3, 3] + pose[:3, :3] @ [.079, .12, 0.]
    box = dict(center=centre, size=[.005] * 3, margin=0.)
    assert _issue(box, REST, REST) is None
    hit = _issue(box, REST, REST, delta=(.05, 0.))
    assert hit.details["arm"] == "right" and hit.details["body"] == "gripper"
