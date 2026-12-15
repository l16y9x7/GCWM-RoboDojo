"""The first lift may rotate a load without narrowing the measured gap."""

from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from GCWM._backend import Ledger
from GCWM.grasp_review import changed_grasp, grasp_review
from GCWM.gripper import opening_for_gap


def _wrist(angle=0, shade=0, background=(125, 80, 70)):
    image = Image.new("RGB", (640, 480), background)
    draw = ImageDraw.Draw(image)
    colour = (64 + shade, 160 + shade, 211 + shade)
    draw.ellipse((242, 240, 398, 384), fill=colour)
    draw.rectangle((302, 64, 338, 305), fill=colour)
    return image.rotate(angle, center=(320, 312), fillcolor=background)


def _lift(arm="left", height=.026, turn=False, after=None):
    first = _wrist()
    current = _wrist(22) if after is None else after
    def measure(z, quat):
        state = {arm + "_ee_pose": [0., 0., z, *quat],
                 arm + "_ee_joint_state": [opening_for_gap(40)]}
        return {"state": state, "joint_feedback": True}

    pose = [1., 0., 0., 0.]
    other = [.96592583, .25881905, 0., 0.] if turn else pose
    frames = [None, first, current, current]
    capture = SimpleNamespace(
        records=[{}, measure(.85, pose), measure(.85 + height, other), measure(.95, other)],
        snapshot=lambda i: {f"cam_{arm}_wrist": frames[i]},
    )
    def call(i):
        return SimpleNamespace(
            stateful=True, tool="grip" if i == 1 else "move_both",
            summary={"step": i, "steps_used": 5},
            kwargs=dict(arm=arm, gripper=1) if i == 1 else {arm: {"gripper": 0}},
        )
    return capture, [call(i) for i in range(1, 4)]


@pytest.mark.parametrize("arm", ["left", "right"])
def test_test_lift_flags_far_end_rotation_once_at_constant_gap(arm):
    capture, actions = _lift(arm)
    warning = changed_grasp(capture, actions[:2], 2, {})
    assert warning.starts == {arm: 1}
    assert "far end" in warning.reason and arm in actions[1].summary["lift_warnings"]
    assert changed_grasp(capture, actions, 3, {}) is None


@pytest.mark.parametrize("kwargs", [
    {"height": .004}, {"turn": True}, {"after": _wrist()},
    {"after": _wrist(1, shade=10, background=(128, 110, 70))},
    {"after": Image.new("RGB", (640, 480), "white")},
    {"after": b"corrupt"}, {"after": Image.new("RGB", (40, 30))},
])
def test_lift_does_not_assume_slip_without_visible_relative_change(kwargs):
    capture, actions = _lift(**kwargs)
    assert changed_grasp(capture, actions[:2], 2, {}) is None
    assert "lift_warnings" not in actions[1].summary


def test_lift_does_not_reuse_an_earlier_grasp_or_override_jaw_warnings():
    capture, actions = _lift()
    actions[1].kwargs["left"]["gripper"] = -1
    assert changed_grasp(capture, actions[:2], 2, {}) is None
    actions[1].kwargs["left"]["gripper"] = 0
    capture.records[2]["state"]["left_ee_joint_state"] = [opening_for_gap(10)]
    warning = changed_grasp(capture, actions[:2], 2, {})
    assert "opening narrowed" in warning.reason and "lift_warnings" not in actions[1].summary


def test_visual_lift_pause_includes_existing_images_and_preserves_owner():
    capture, actions = _lift()
    capture.frame_info = lambda step: []
    ledger = Ledger()
    reviewed = {}
    ledger.set_context(cell=1, check_motion=lambda record: changed_grasp(
        capture, ledger.records, record.summary["step"], reviewed))
    for action in actions[:2]:
        record = ledger.open(action.tool, action.kwargs, stateful=True)
        record.summary.update(action.summary)
        ledger.commit(record)
    assert ledger.records[-1].summary["grasp_changes"] == {"left": 1}
    assert "far end" in ledger.motion_pause["reason"]
    first, end, _, sheet, caption = grasp_review(capture, ledger.records, 2, True, reviewed)
    assert (first, end) == (1, 2) and sheet and "far end" in caption
    assert grasp_review(capture, ledger.records, 2, True, reviewed) == ()
