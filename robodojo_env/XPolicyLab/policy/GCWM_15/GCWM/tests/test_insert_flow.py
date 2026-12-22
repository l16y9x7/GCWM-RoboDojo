"""Insertion evidence is independent of the actuator result and release policy."""

from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import pytest

from GCWM.hosts import robodojo_sight as sight
from GCWM.insert_flow import observe_insert
from GCWM.lift_flow import _project

from .test_insertion_preview import _register
from .test_robodojo_colour import _witness_insert, world  # noqa: F401


def _sample(direction, ratio, *, distance=.024, loading=True, stale=False):
    """A sliding striped part and an independently moving jaw in the head view."""
    cv = pytest.importorskip("cv2")
    view = sight.head_view()
    axis = np.asarray(direction)
    origin = np.array([.01, .08, .94])
    travel = distance * axis
    unit = _project(view, origin) - _project(view, origin - .1 * axis)
    unit /= np.linalg.norm(unit)
    across = np.array([-unit[1], unit[0]])
    states, images, masks = [], [], []

    def pt(at, forward, side):
        return np.rint(at + unit * forward + across * side).astype(int)

    for i in (0, 1):
        tcp = origin + travel * i
        pinch = _project(view, tcp)
        tip = _project(view, origin - .1 * axis + travel * i * ratio)
        image = np.full((*view.shape, 3), 40, np.uint8)
        if loading:
            cv.line(image, pt(tip, 3, 0), pt(tip, 95, 0), (220, 155, 70), 12)
            for n in (5, 13, 21):
                cv.line(image, pt(tip, n, -6), pt(tip, n, 6), (100, 95, 80), 2)
        cv.line(image, pt(pinch, 0, -25), pt(pinch, 0, 25), (230, 230, 230), 12)
        for n in (-8, 0, 8):
            cv.circle(image, pt(pinch, 0, n), 3, (15, 15, 15), -1)
        mask = np.zeros(view.shape, np.uint8)
        cv.line(mask, pt(pinch, 0, -25), pt(pinch, 0, 25), 1, 21)
        masks.append(mask.astype(bool))
        wrist = SimpleNamespace(tcp_pos=tcp, eef_quat=(1., 0., 0., 0.), joints=[0]*6, eef_pos=tcp, gripper=.5)
        states.append(SimpleNamespace(arm=lambda a, w=wrist: w, step=i))
        images.append(image)

    box = dict(offset=[0, 0, 0], size=np.where(axis != 0, .20, .030), cycle=1, status="estimated")
    memory = SimpleNamespace(_holds={"left": dict(status="assumed", cycle=1)}, _facts={"load/left": box})
    capture = Mock()
    capture.snapshot.side_effect = lambda i: {"cam_head": images[0 if stale else i]}
    robot = SimpleNamespace(_backend=SimpleNamespace(_capture=capture), _ledger=SimpleNamespace(memory=memory),
                            _last_state=states[1])
    with patch.object(sight, "robot_pixels", side_effect=masks):
        result = observe_insert(robot, states[0], dict(arm="left", direction=direction))
    assert capture.snapshot.call_args_list == [call(0), call(1)]
    return result


@pytest.mark.parametrize("direction", ([0, 0, -1], [1, 0, 0], [-1, 0, 0]))
@pytest.mark.parametrize("ratio", [0., .25, .8, 1.])
def test_lag_and_periodic_pattern_controls(direction, ratio):
    hint = _sample(direction, ratio)
    if ratio > .5:
        assert hint is None  # Repeated stripes can give sparse flow the wrong displacement.
    else:
        assert hint["status"] == "possible_lag" and hint["tracks"] >= 3
        assert hint["observed_px"] == pytest.approx(hint["expected_px"] * ratio, abs=1)
        assert hint["hand_advance_mm"] == 24.
        estimate = hint["axial_only_estimate_mm"]
        assert estimate["load_travel"] == pytest.approx(24 * ratio, abs=2)
        assert estimate["lag_vs_hand"] == pytest.approx(24 * (1 - ratio), abs=2)
        assert hint["camera"] == "cam_head" and hint["arm"] == "left"
        assert (hint["from_step"], hint["step"]) == (0, 1)


@pytest.mark.parametrize("kwargs", [dict(stale=True), dict(loading=False), dict(distance=.003)])
def test_no_evidence_has_no_advice(kwargs):
    assert _sample([0, 0, -1], .25, **kwargs) is None


def test_no_advice_for_another_grasp_cycle_or_unavailable_capture():
    capture = Mock()
    capture.snapshot.side_effect = IOError("no frame")
    memory = SimpleNamespace(_holds={"right": dict(status="assumed", cycle=5)},
                             _facts={"load/right": dict(status="estimated", cycle=4)})
    robot = SimpleNamespace(_backend=SimpleNamespace(_capture=capture), _ledger=SimpleNamespace(memory=memory),
                            _last_state=SimpleNamespace(step=15))
    args = dict(arm="right", direction=[0, 0, -1])
    assert observe_insert(robot, SimpleNamespace(step=14), args) is None
    capture.snapshot.assert_not_called()
    memory._facts["load/right"]["cycle"] = 5
    assert observe_insert(robot, SimpleNamespace(step=14), args) is None
    capture.snapshot.assert_called_once_with(14)


def test_lag_keeps_reached_and_existing_seat_permissions(world, tmp_path):
    robot, scene, _, entry = _register(world, tmp_path)
    robot._lite_mode = True
    _witness_insert(robot, {"edge": entry})
    args = dict(target=entry, depth=.012, direction=[0, 0, -1], tip_offset=[0, 0, -.01])
    hint = dict(arm="right", status="possible_lag")
    start = scene.step_count
    with patch("GCWM.insert_flow.observe_insert", return_value=hint) as observe:
        assert "insert_observation" not in robot.insert(**args, preview=True)
        observe.assert_not_called()
        result = robot.insert(**args)
        observe.assert_called_once()
    assert result["reached"] and scene.step_count - start == result["steps_used"]
    assert "right" in robot._release_supports and not robot._ledger.motion_pause
    assert result["insert_observation"] == hint
    result["insert_observation"].clear()
    assert robot._ledger.records[-1].summary["insert_observation"] == hint
