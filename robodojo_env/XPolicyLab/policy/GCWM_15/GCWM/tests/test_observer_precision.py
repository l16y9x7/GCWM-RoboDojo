"""Free-wrist precision forecasts use endpoint FK and never move the robot."""

from types import SimpleNamespace

import numpy as np
import pytest

from GCWM import contact, geometry
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_sight as sight
from GCWM.observer import ViewPrecision, payload_screens_surface

PAIR = np.array([[-.18, 0., .86], [-.18, 0., .84]])


@pytest.mark.parametrize("xyz,size,expected", [
    ([0, 0, -.15], [.05, .05, .04], True),
    ([.04, 0, -.15], [.02, .12, .04], False),  # only padded box intersects
    ([0, 0, -.15], [.0005, .05, .04], False),  # sub-window sliver
    ([0, 0, -.30], [.04, .04, .04], False),  # surface inside
    ([0, 0, 0], [.04, .04, .04], False),  # lens inside
    ([0, 0, -.40], [.04, .04, .04], False),  # beyond surface
])
def test_load_screen_requires_full_crossing(xyz, size, expected):
    view = sight.View(sight.intrinsic_matrix(sight.WRIST_FOCAL_PX), np.eye(4))
    wrist = SimpleNamespace(tcp_pos=np.zeros(3), eef_quat=[1., 0., 0., 0.])
    load = dict(offset=xyz, size=size, margin=.05)
    surfaces = np.array([[0., 0., -.3]])
    assert payload_screens_surface(view, wrist, load, surfaces, 2.) is expected
    if xyz[0]:
        load["axes"] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        assert payload_screens_surface(view, wrist, load, surfaces, 2.)


def _camera(joints):
    flange = kin.fk("left", joints)
    return sight.wrist_view([*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])])


class _Robot:
    ARMS = kin.ARMS
    CAMERAS = ("cam_head", "cam_left_wrist")
    calls = 0

    def state(self):
        def arm(side):
            joints = (0.,) * 6
            return SimpleNamespace(joints=joints, tcp_pos=kin.tcp(kin.fk(side, joints)),
                                   yaw=0., gripper=1.)

        return SimpleNamespace(arm=arm, step=8)

    def _view(self, camera, step):
        assert camera == "cam_head" and step == 8
        return sight.head_view()

    def preview_both(self, left, right):
        assert right == {"hold": True}
        self.calls += 1
        goal = np.eye(4)
        goal[:3, :3] = kin.orientation(left["pitch"], left["yaw"], left["roll"])
        goal[:3, 3] = left["xyz"]
        path, issue = kin.line_path("left", self.state().arm("left").joints, goal)
        if issue:
            return {"feasible": False}
        self.predicted_view = _camera(path[-1])
        return dict(feasible=True, paired_targets=len(path), final_joints={"left": path[-1]})


def test_optional_wrist_behind_load_does_not_supply_precision():
    class Robot(_Robot):
        CAMERAS = (*_Robot.CAMERAS, "cam_right_wrist")

        def state(self):
            state = super().state()
            original = state.arm
            state.arm = lambda side: original(side) if side == "left" else SimpleNamespace(
                tcp_pos=PAIR[1], eef_pos=PAIR[1] - [kin.TCP_OFFSET, 0., 0.],
                eef_quat=[1., 0., 0., 0.], gripper=.5, joints=(0.,) * 6)
            return state

        def _view(self, camera, step):
            if camera == "cam_head":
                return sight.head_view()
            pose = np.eye(4)
            pose[:3, 3] = PAIR[1] + [.035, 0., .135]
            return sight.View(sight.intrinsic_matrix(sight.WRIST_FOCAL_PX), pose)

    load = dict(offset=[.0175, 0., .0675], size=[.024, .024, .04])

    def plan(ref="cam_head", tol=.02, **kw):
        return contact.observer_pose(Robot(), "left", PAIR, ref, tolerance=tol, **kw)

    screened = plan(payloads={"right": load})
    assert screened["occlusion_risk"]["camera"] == "cam_right_wrist"
    assert screened["cameras"] == ["cam_left_wrist", "cam_head"] and screened["precision_ok"]
    assert "occlusion_risk" not in plan()
    explicit = plan("cam_right_wrist", payloads={"right": load})
    assert "occlusion_risk" not in explicit and "cam_right_wrist" in explicit["cameras"]
    strict = plan(tol=.001, payloads={"right": load})
    assert not strict["precision_ok"] and "move_both" not in strict


def test_precision_checks_all_pairs_at_predicted_pose():
    robot = _Robot()
    points = np.vstack((PAIR, PAIR + [.03, 0., 0.], [-.13, .05, .85]))
    result = contact.observer_pose(robot, "left", points, "cam_head", tolerance=.02)
    assert result["feasible"] and result["precision_ok"] and 1 <= robot.calls <= 4
    assert result["cameras"] == ["cam_left_wrist", "cam_head"]
    errors = []
    for pair in (points[:2], points[2:4]):
        views = [robot.predicted_view, sight.head_view()]
        observations = [(v, geometry.project(v, pair)) for v in views]
        errors.append(geometry.approach_gap(observations, [0, 0, -1], 2.))
    assert result["predicted_lateral_error_m"] == pytest.approx(max(
        fit["lateral_error_m"] for fit in errors), abs=1e-10)
    assert result["predicted_axial_error_m"] == pytest.approx(max(
        fit["error_m"] for fit in errors), abs=1e-10)


def test_unreachable_precision_is_not_an_unreachable_route():
    robot = _Robot()
    plan = contact.observer_pose(robot, "left", PAIR, "cam_head", tolerance=.001)
    assert plan["feasible"] and not plan["precision_ok"] and "lateral" in plan["reason"]
    assert "move_both" not in plan
    assert plan["predicted_lateral_error_m"] > .001 and robot.calls == 1
    points = np.vstack([PAIR, [10., 10., 10.]])
    no_view = contact.observer_pose(robot, "left", points, "cam_head", tolerance=.001)
    assert not no_view["feasible"] and not no_view["precision_ok"] and robot.calls == 1


def test_axial_limit_is_optional_and_strict():
    views = {"cam_left_wrist": _camera([0.] * 6), "cam_head": sight.head_view()}
    _, plan = ViewPrecision(PAIR, None, .03, None, 2.).evaluate(views)
    assert plan["precision_ok"]
    bound = plan["predicted_axial_error_m"]
    _, strict = ViewPrecision(PAIR, None, .03, bound, 2.).evaluate(views)
    assert not strict["precision_ok"] and "axial" in strict["reason"]


def test_two_labels_cannot_reuse_a_single_visible_tip():
    views = {"cam_left_wrist": _camera([0.] * 6), "cam_head": sight.head_view()}
    duplicate = np.vstack([PAIR, PAIR + [[0., 0., 0.], [.02, 0., 0.]]])
    _, plan = ViewPrecision(duplicate, None, .03, None, 2.).evaluate(views)
    assert not plan["precision_ok"] and "overlap" in plan["reason"]


def test_overlapping_pixels_preclude_precision_even_with_good_parallax():
    views = {"cam_left_wrist": _camera([0.] * 6), "cam_head": sight.head_view()}
    close = np.array([PAIR[0], PAIR[0] - [0., 0., .001]])
    assert contact.view_quality(*views.values(), close) > 10.
    _, report = ViewPrecision(close, None, .05, None, 2.).evaluate(views)
    assert not report["precision_ok"] and "overlap" in report["reason"]


@pytest.mark.parametrize("spacing, expected", [(.004, False), (.005, True)])
def test_forecast_checks_same_feature_radii_as_insertion(spacing, expected):
    views = {}
    for camera, x in (("left", -.055), ("right", .055)):
        pose = np.eye(4)
        pose[:3, 3] = [x, 0., .94]
        views[camera] = sight.View(sight.intrinsic_matrix(sight.WRIST_FOCAL_PX), pose)
    pair = np.array([[0., 0., .824], [0., 0., .8]])
    points = np.vstack([pair, pair + [spacing, 0., 0.]])
    check = ViewPrecision(points, [0., 0., -1.], .003, .01, 2.)
    _, report = check.evaluate(views)
    fits = [geometry.approach_gap([(v, geometry.project(v, p)) for v in views.values()],
                                  check.axis, 2.) for p in check.pairs]
    assert report["predicted_lateral_error_m"] < .003
    assert report["predicted_axial_error_m"] < .01
    assert report["precision_ok"] == contact.pair_alignment(fits, .003)["aligned"] == expected
    if not expected:
        assert "3D" in report["reason"]
