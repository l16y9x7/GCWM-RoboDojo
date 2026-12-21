"""After release only the planner decides whether a visual cue warrants a correction."""

from types import SimpleNamespace

import numpy as np
import pytest

from GCWM import placement
from GCWM.hosts import robodojo_kinematics as kin
from GCWM.hosts import robodojo_sight as sight


@pytest.fixture
def replay(monkeypatch):
    """A wrist sees the load before release, but the head can see it only after exit."""
    pytest.importorskip("cv2")

    def run(case="", arm="left", size=.035, color=(210, 30, 90)):
        rot = kin.orientation(75., 0., 0.)
        center = np.array([.04, -.05, .81])
        wrist = SimpleNamespace(eef_pos=center - rot[:, 0] * kin.TCP_OFFSET, tcp_pos=center,
                                eef_quat=kin.quat_wxyz(rot), joints=(0.,) * 6, gripper=.5)
        away = SimpleNamespace(**{**vars(wrist), "tcp_pos": center + [0., 0., .1]})
        box = dict(offset=[0.] * 3, size=[size] * 3, axes=rot.T)
        start = SimpleNamespace(step=1, arm=lambda _: wrist)
        after = SimpleNamespace(step=2, arm=lambda _: away)
        before = np.zeros((*sight.IMAGE_SHAPE, 3), dtype=np.uint8)
        head, hand = before.copy(), before.copy()
        hand[200:425, 215:425] = color
        mask = np.zeros(sight.IMAGE_SHAPE, dtype=bool)
        d = round(size * 750)
        h = round(size * 250)
        target = np.s_[210-h:210+h, 339+d-h:339+d+h]
        head[target] = color
        if case == "multiple":
            head[210-h:210+h, 339-d-h:339-d+h] = color
        if case == "preexisting":
            before[target] = color
        if case == "still_present":
            head[210-h:210+h, 339-h:339+h] = color
        if case == "reflection":
            mask[target] = True
        if case == "occluded":
            mask[210-2*h:210+2*h, 339-2*h:339+2*h] = True
        if case == "tiny":
            head[target] = 0
            head[210:212, 339+d:341+d] = color
        if case == "weak":
            hand[:] = 180
        if case == "distant":
            head[target] = 0
            head[210-h:210+h, 339+3*d-h:339+3*d+h] = color
        frames = {1: {"cam_head": before}, 2: {"cam_head": head}}
        if case != "missing":
            frames[1][f"cam_{arm}_wrist"] = hand
        calls = []

        def snapshot(robot, step):
            calls.append(step)
            return frames[step]

        monkeypatch.setattr(placement.views, "snapshot", snapshot)
        monkeypatch.setattr(sight, "robot_pixels", lambda *a, **k: mask)
        robot = SimpleNamespace(_last_state=after, _release_views={arm: (1, "O3", start, box)},
                                _ledger=SimpleNamespace(memory=SimpleNamespace(_holds={})),
                                OPEN=-1, CLOSE=1)
        record = SimpleNamespace(kwargs={}, summary={})
        placement.watch_release(robot, start, record, {arm: {"xyz": away.tcp_pos}})
        assert record.summary["release_observation"][arm]["status"] == "uncertain"
        assert calls == [1, 2] and not robot._release_views
        return record.summary.get("release_change", {}).get(arm)

    return run


@pytest.mark.parametrize(("arm", "size", "color"), [
    ("left", .035, (255, 0, 0)), ("right", .055, (40, 150, 250)),
])
def test_exit_reports_only_appearance_residual(replay, arm, size, color):
    cue = replay(arm=arm, size=size, color=color)
    assert (cue["entity"], cue["from_step"], cue["step"]) == ("O3", 1, 2)
    assert cue["camera"] == "cam_head"
    assert cue["expected_rc"] == pytest.approx([210, 339], abs=1)
    assert cue["residual_px"] == pytest.approx(round(size * 750), abs=1)
    assert cue["observed_rc"][1] > cue["expected_rc"][1]
    assert "status" not in cue and "shift_mm" not in cue


@pytest.mark.parametrize("case", [
    "multiple", "preexisting", "still_present", "reflection", "occluded", "tiny", "weak",
    "distant", "missing",
])
def test_no_exit_advice_from_ambiguous_or_missing_evidence(replay, case):
    assert replay(case) is None


def test_color_match_never_competes_with_a_direct_motion_estimate(replay, monkeypatch):
    monkeypatch.setattr(placement, "footprint_motion",
                        lambda *a: dict(status="uncertain", shift_mm=4., yaw_deg=1.))
    assert replay() is None


@pytest.mark.parametrize("camera", ["cam_left_wrist", "cam_head"])
def test_visual_change_is_recorded_without_pausing_the_next_action(monkeypatch, camera):
    wrist = SimpleNamespace(tcp_pos=(0., 0., 0.), gripper=.4)
    start = SimpleNamespace(step=4, arm=lambda _: wrist)
    end = SimpleNamespace(step=5, arm=lambda _: SimpleNamespace(tcp_pos=wrist.tcp_pos, gripper=1.))
    ledger = SimpleNamespace(memory=SimpleNamespace(_holds={}), motion_pause="other protection")
    robot = SimpleNamespace(_last_state=end, _release_views={"left": (2, "O4", start, {})},
                            _ledger=ledger, OPEN=-1, CLOSE=1)
    record = SimpleNamespace(kwargs={}, summary={})
    outcome = dict(status="contradicted", camera=camera)
    monkeypatch.setattr(placement.views, "snapshot", lambda *a: {"cam_head": None})
    monkeypatch.setattr(placement, "_robot_state", lambda *a: {})
    monkeypatch.setattr(placement, "_changed_wrist",
                        lambda *a: None if camera == "cam_head" else outcome)
    monkeypatch.setattr(placement, "footprint_motion", lambda *a: outcome)
    placement.watch_release(robot, start, record, {"left": {"gripper": robot.OPEN}})
    assert record.summary == {"release_observation": {"left": dict(
        entity="O4", from_step=4, cycle=2, **outcome)}}
    assert ledger.motion_pause == "other protection"
