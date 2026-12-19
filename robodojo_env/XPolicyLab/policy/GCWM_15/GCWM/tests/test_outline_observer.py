"""A proposed change of camera is advisory and cannot alter motion or actor history."""

import json

import pytest

from GCWM.hosts import robodojo_native as native
from GCWM.outline_observer import suggest_observer
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_robodojo_colour import Scene, Segmenter


@pytest.fixture
def pair(tmp_path):
    env = Scene([])
    host = native.NativeToolkit(env, Segmenter(env), tmp_path)
    robot = RobodojoOfficialColourRobot(native.NativeBackend(host))
    robot._ledger.set_context(cell=1)
    robot._lite_mode = True
    robot._ledger.memory.lite_mode = True
    robot.state()
    return robot, env


TARGETS = [("outer", [0, -.08, .79], .05), ("upper", [0, .06, .82], .04)]


def test_observer_move_is_preflighted_without_actor_search_or_motion(pair):
    robot, env = pair
    before = robot.preview_history()
    # Historical camera snapshots can have joint vectors without an encoder flag.
    del robot._joint_feedback
    advice = suggest_observer(robot, TARGETS)
    assert advice and advice["step"] == 0 and advice["planned_steps"] > 0
    assert min(advice["projected_rim_fraction"].values()) > advice["best_current_min_fraction"]
    assert advice["ray_angle_deg"] >= 10
    assert robot.preview_history() == before
    assert robot._ledger.stateful_calls() == 0 and env.step_count == 0
    assert robot._ledger.motion_pause is None
    command = json.loads(json.dumps(advice))["move_both"]
    active = advice["camera"].split("_")[1]
    for arm, spec in command.items():
        if arm == active:
            assert "gripper" not in spec
        else:
            assert spec == {"hold": True}
    preview = robot.preview_both(**command)
    assert preview["feasible"] and preview["predicted_reached"]
    assert preview["paired_targets"] == advice["planned_steps"]
    assert robot.move_both(**command).reached
    assert env.step_count > 0
    # Repeating the same question after adopting the view should not send
    # the model into an alternating sequence of equivalent poses.
    assert suggest_observer(robot, TARGETS) is None


@pytest.mark.parametrize("arm", ["left", "right"])
def test_free_observer_only(pair, arm):
    robot, env = pair
    robot.payload(arm, [.02, .02, .02])
    advice = suggest_observer(robot, TARGETS)
    assert advice and advice["move_both"][arm] == {"hold": True}
    other = "left" if arm == "right" else "right"
    robot._ledger.memory._holds[other] = {"status": "releasing"}
    assert suggest_observer(robot, TARGETS) is None
    assert env.step_count == 0


def test_blocked_or_disputed_hands_propose_no_action(pair):
    robot, env = pair
    robot._supporting.add("left")
    robot._disputed_holds.add("right")
    assert suggest_observer(robot, TARGETS) is None
    assert env.step_count == 0


def test_observer_keeps_collision_guard_without_pause(pair):
    robot, env = pair
    robot.protect("barrier", [0, 0, .9], [.9, .8, .24])
    assert suggest_observer(robot, TARGETS) is None
    checks = [r for r in robot._ledger if r.tool == "preview_both"]
    assert 0 < len(checks) <= 3 and all(not r.summary["feasible"] for r in checks)
    assert env.step_count == 0 and robot.preview_history() == []
    assert robot._ledger.motion_pause is None


@pytest.mark.parametrize("targets", [[], [("a", [0., .1, .8], -.1)],
                                     [("a", [0, 0, float("nan")], .02)],
                                     [("a", [2, 2, 2], .03)]])
def test_no_fictitious_views_for_invalid_or_unframed_geometry(pair, targets):
    robot, env = pair
    assert suggest_observer(robot, targets) is None
    assert env.step_count == 0


def test_archived_rgb_without_scene_or_preflight_degrades_gracefully(pair, monkeypatch):
    robot, env = pair

    def no_scene():
        raise RuntimeError("No live session")

    monkeypatch.setattr(robot, "scene", no_scene)
    assert suggest_observer(robot, TARGETS) is None
    assert env.step_count == 0
