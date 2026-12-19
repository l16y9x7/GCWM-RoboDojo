"""Trial-lift parallax checks stay separate from motion and release permission."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.arms import ArmToolkit
from GCWM.grasp_review import changed_grasp
from GCWM.gripper import opening_for_gap
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_sight as sight
from GCWM.lift_flow import _project
from GCWM.openai_runtime import _tool_result_text

from .test_scene_memory import call, robot  # noqa: F401

cv = pytest.importorskip("cv2")


def _example(arm, *, follows=False):
    """A textured flat strip seen by the fixed camera, held near either end."""
    sign = -1 if arm == "left" else 1
    tcp = np.array([sign * .28, -.11, .78])
    raised = tcp + [0., 0., .035]
    view = sight.head_view()
    pinch, lifted = _project(view, np.array([tcp, raised]))
    x, y = map(round, pinch)
    first = np.full((480, 640, 3), 70, dtype=np.uint8)
    j = x - 81 if sign > 0 else x - 5
    texture = np.random.default_rng(54).integers(50, 250, (15, 86, 3), dtype=np.uint8)
    first[y - 7:y + 8, j:j + 86] = texture
    end = pinch + [-sign * 85, 0]
    src = np.float32([pinch, pinch + [0, 15], end])
    dst = np.float32([lifted, lifted + [0, 15], end + ([4 * sign, -9] if follows else [0, 0])])
    after = cv.warpAffine(first, cv.getAffineTransform(src, dst), (640, 480))

    def measurement(point):
        state = {arm + "_ee_pose": [*(point - [kin.TCP_OFFSET, 0., 0.]), 1., 0., 0., 0.],
                 arm + "_ee_joint_state": [opening_for_gap(20)]}
        return {"state": state, "joint_feedback": True}

    samples = [None, first, after, after]
    capture = SimpleNamespace(
        records=[{}, measurement(tcp), measurement(raised), measurement(raised)],
        snapshot=lambda i: {"cam_head": samples[i]},
    )
    payload = dict(arm=arm, op="payload", offset=[-sign * .08, 0., 0.], size=[.202, .064, .018])
    return capture, samples, payload


def _replay(agent, arm, condition=""):
    capture, samples, payload = _example(arm, follows=condition == "follows")
    if condition == "untextured":
        samples[1][:] = samples[2][:] = 128
    if condition == "missing":
        samples[2] = None
    if condition == "static":
        samples[2] = samples[1]
    if condition == "far_hidden":
        # The only texture visible across the lift is close to the pinch.
        col = round(_project(sight.head_view(), np.array([-.28, -.11, .78]))[0])
        samples[2][:, col + 20:] = 128
    if condition == "bad_bytes":
        samples[2] = b"corrupt"
    if condition == "turn":
        capture.records[2]["state"][arm + "_ee_pose"][3:] = [.96592583, .25881905, 0., 0.]
    if condition == "short":
        capture.records[2]["state"][arm + "_ee_pose"][2] -= .03
    if condition == "thick":
        payload["size"][-1] = .15
    if condition == "jaw":
        capture.records[2]["state"][arm + "_ee_joint_state"] = [opening_for_gap(5)]
    ledger = agent._ledger
    ledger.set_context(cell=1, check_motion=lambda r: changed_grasp(
        capture, ledger.records, r.summary["step"], {}))
    if condition == "stale":
        call(ledger, "scene", payload)
    call(ledger, "grip", dict(arm=arm, gripper=1), dict(step=1, holding=True), n=2)
    if condition != "stale":
        call(ledger, "scene", payload)
    if condition == "cleared":
        call(ledger, "scene", dict(op="clear_payload", arm=arm))
    motion = call(ledger, "move_both", {arm: {"gripper": 0}, "loaded_arms": [arm]},
                  dict(step=2, reached=True), n=4)
    return motion


@pytest.mark.parametrize("arm", ["left", "right"])
def test_trial_lag_is_visible_after_another_action_and_never_pauses(robot, tmp_path, arm):  # noqa: F811
    robot._lite_mode = True
    tools = ArmToolkit(robot, workspace=tmp_path / "work", images=False, feedback="pure")
    motion = _replay(robot, arm)
    assert "grasp_changes" not in motion.summary and "lift_warnings" not in motion.summary
    hint = motion.summary["lift_observation"][arm]
    assert robot._ledger.memory.pace_uncertain(arm)
    assert hint["lift_mm"] == 35.0 and hint["lag_px"] > 4 and hint["tracks"] >= 3
    assert "known support" in hint["recovery"] and "confirm support before release" in hint["recovery"]
    assert "balance point" in hint["recovery"] and "short lift" in hint["recovery"]
    assert "both ends" in hint["recovery"]
    assert "next_move" not in hint
    # Points are delivered in row/column order. The far tip moves less than
    # the features by the pinch on either arm.
    feature = hint["far_feature_rc"]
    sign = -1 if arm == "left" else 1
    pinch = _project(sight.head_view(), np.array([sign * .28, -.11, .78]))
    row, col = feature["close"]
    assert abs(row - pinch[1]) < 9 and sign * (pinch[0] - col) > 35
    assert np.linalg.norm(np.subtract(feature["close"], feature["lift"])) < np.linalg.norm(hint["near_xy_px"])
    call(robot._ledger, "wait", {"steps": 1}, dict(step=3), n=1)
    result = json.loads(_tool_result_text(tools._feedback((0, 0), {})))
    assert result["lift_observation"][arm] == hint
    assert "motion_pause" not in result and robot._ledger.motion_pause is None
    call(robot._ledger, "grip", dict(arm=arm, gripper=-1),
         dict(step=4, holding=False, opening=1., arms={arm: dict(opening=1.)}), n=2)
    assert not robot._ledger.memory.pace_uncertain(arm)


@pytest.mark.parametrize("condition", [
    "follows", "static", "untextured", "missing", "bad_bytes", "turn", "short", "thick",
    "stale", "cleared", "far_hidden",
])
def test_weak_or_irrelevant_evidence_is_silent(robot, condition):  # noqa: F811
    motion = _replay(robot, "left", condition)
    assert "lift_observation" not in motion.summary and robot._ledger.motion_pause is None


def test_advice_does_not_replace_a_measured_gap_change(robot):  # noqa: F811
    motion = _replay(robot, "right", "jaw")
    assert "right" in motion.summary["lift_observation"]
    assert "narrowed" in robot._ledger.motion_pause["reason"]
