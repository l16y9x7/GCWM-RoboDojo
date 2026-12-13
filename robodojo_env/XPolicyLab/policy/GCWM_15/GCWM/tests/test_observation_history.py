"""Scope failed views to the measured target, working pose and episode."""

from types import SimpleNamespace

import numpy as np

from GCWM import contact
from GCWM.observation_history import Observation, ObservationHistory

POINTS = np.array([[-.18, 0., .86], [-.18, 0., .84]])
AXIS = [0, 0, -1]


def _state(step=1, shift=0., working=0., rotation=0.):
    def arm(side):
        position = np.array([shift if side == "left" else working, -.1, 1.])
        angle = np.radians(rotation if side == "right" else 0.) / 2
        return SimpleNamespace(tcp_pos=position, eef_pos=position, yaw=0.,
                               eef_quat=(np.cos(angle), 0., 0., np.sin(angle)))

    return SimpleNamespace(step=step, arm=arm)


def _observation(state, points=POINTS, axis=AXIS):
    return Observation(state, "left", points, axis)


def test_matches_failed_pair_among_other_pairs_only_with_same_working_pose():
    history = ObservationHistory()
    assert history.record(_state(), "left", POINTS, AXIS)
    query = np.vstack([POINTS + [.03, 0., 0.], POINTS + .001, [0., 0., .85]])
    assert len(history.failed_views(_observation(_state(working=.001), query))) == 1
    assert not history.failed_views(_observation(_state(working=.03)))
    assert not history.failed_views(_observation(_state(rotation=15.)))
    assert not history.failed_views(_observation(_state(), POINTS + .04))
    assert not history.failed_views(_observation(_state(), axis=[1, 0, 0]))
    assert not history.failed_views(Observation(_state(), "right", POINTS, AXIS))


def test_no_xyz_backfill_needs_an_arrival_and_matching_working_pose():
    history = ObservationHistory()
    start = _observation(_state())
    arrived = _state(step=2, shift=.1)
    forecast = _observation(arrived).view
    history.remember(start, forecast)
    history.remember(start, forecast)
    assert not history.failed_views(start)
    assert not history.record(_state(step=2), "left")
    assert not history.record(_state(step=2, shift=-.1), "left")
    assert not history.record(_state(step=2, shift=.1, working=.05), "left")
    assert not history.record(arrived, "left", None, [1, 0, 0])
    assert history.record(arrived, "left", None, AXIS)
    assert not history.record(arrived, "left", POINTS, AXIS)
    assert len(history.failed_views(start)) == 1
    history.clear("left")
    assert not history.failed_views(start)
    assert not history.record(arrived, "left", None, AXIS)


def test_current_pose_and_failed_pose_cannot_be_revisited():
    history = ObservationHistory()
    a, b, c = _state(), _state(2, shift=.1), _state(3, shift=-.1)
    assert history.record(a, "left", POINTS)
    current = _observation(b)
    failed = history.failed_views(current)
    assert current.priority(current.view, failed) is None
    assert current.priority(_observation(_state(shift=.001)).view, failed) is None
    assert current.priority(_observation(c).view, failed) == 0
    assert history.record(b, "left", POINTS)
    current = _observation(c)
    assert current.priority(_observation(a).view, history.failed_views(current)) is None
    assert current.priority(_observation(b).view, history.failed_views(current)) is None


def test_another_distance_on_the_same_bearing_is_a_lower_priority():
    history = ObservationHistory()
    assert history.record(_state(), "left", POINTS)
    other = POINTS + [.03, 0., 0.]
    assert history.record(_state(), "left", other)
    current = _observation(_state(2, shift=.1), np.vstack([POINTS, other]))
    failed = history.failed_views(current)
    assert len(failed) == 1
    center = current.pairs.mean(axis=(0, 1))
    further = SimpleNamespace(pos=center + 1.5 * (failed[0].pos - center), rot=failed[0].rot)
    assert current.priority(further, failed) == 1
    assert current.priority(_observation(_state(shift=-.1)).view, failed) == 0


def test_history_is_bounded_and_cleared_per_episode():
    history = ObservationHistory()
    for i in range(30):
        assert history.record(_state(i, shift=i * .02), "left", POINTS)
    assert len(history.failed_views(_observation(_state()))) == 24
    history.clear()
    assert not history.failed_views(_observation(_state()))


def test_predicted_endpoint_cannot_be_current_pose_even_if_requested_move_differs():
    from GCWM.hosts import robodojo_kinematics as kin
    from GCWM.hosts import robodojo_sight as sight

    state = _state()
    left = state.arm("left")
    flange = kin.fk("left", [0.] * 6)
    left.eef_pos = flange[:3, 3]
    left.eef_quat = kin.quat_wxyz(flange[:3, :3])
    left.tcp_pos = kin.tcp(flange)
    right = state.arm("right")
    state.arm = lambda side: left if side == "left" else right
    robot = SimpleNamespace(
        state=lambda: state, ARMS=kin.ARMS, _view=lambda *_: sight.head_view(),
        preview_both=lambda **_: dict(feasible=True, paired_targets=1,
                                      final_joints={"left": [0.] * 6}),
    )
    result = contact.observer_pose(robot, "left", POINTS, "cam_head")
    assert not result["feasible"] and "No new" in result["reason"]
