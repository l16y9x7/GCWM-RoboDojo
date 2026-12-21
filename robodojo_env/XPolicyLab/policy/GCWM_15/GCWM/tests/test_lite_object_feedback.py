"""Wire-level checks for object observations independent of actuator feedback."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from GCWM.arms import ArmResult, ArmToolkit
from GCWM.lite_feedback import endpoint_observations
from GCWM.openai_runtime import _tool_result_text

from .test_insertion_preview import _register
from .test_robodojo_colour import _witness_insert, world  # noqa: F401
from .test_transport_preview import station  # noqa: F401


def _kit(robot, tmp_path):
    robot._lite_mode = robot._ledger.memory.lite_mode = True
    return ArmToolkit(robot, workspace=tmp_path / "kit", images="none", feedback="pure")


def test_insert_lag_distinct_from_actuator_result(world, tmp_path):
    robot, _, _, entry = _register(world, tmp_path)
    kit = _kit(robot, tmp_path)
    _witness_insert(robot, {"edge": entry})
    before = kit._snapshot()
    events = []
    robot._ledger._live_hook = lambda phase, record, _: events.append(
        (phase, record.tool, deepcopy(record.summary)))

    def observe(robo, start, args):
        return dict(arm=args["arm"], camera="cam_head", from_step=start.step, step=robo._last_state.step,
                    status="possible_lag", observed_px=4.2, expected_px=13.9, tracks=10)

    with patch("GCWM.insert_flow.observe_insert", side_effect=observe):
        result = robot.insert(target=entry, depth=.012, direction=[0, 0, -1], tip_offset=[0, 0, -.01])
    original = deepcopy(result)
    end = next(row for phase, tool, row in events if phase == "end" and tool == "insert")
    assert end["insert_observation"] == original["insert_observation"]
    out = kit._feedback(before, {"stdout": "x" * 5200 + "\n" + repr(result)})
    wire = json.loads(_tool_result_text(out, lite=True))
    assert wire["insert_observation"] == result["insert_observation"]
    assert list(wire).index("insert_observation") < list(wire).index("stdout")
    assert wire["motion"]["reached"] and wire["decision"]["seating"] == "unverified"
    assert "motion_pause" not in wire and "right" in robot._release_supports
    assert "see insert_observation" in wire["stdout"] and "observed_px" not in wire["stdout"]
    assert original == result and repr(original) in out.result["stdout"]
    # If the caller prints a different estimate, never replace it with the new one.
    earlier = dict(result, insert_observation=dict(result["insert_observation"], observed_px=9.8))
    out.result["stdout"] = repr(earlier)
    assert "9.8" in json.loads(_tool_result_text(out, lite=True))["stdout"]


def test_release_cue_survives_quiet_call_without_changing_hold_policy(station, tmp_path):
    robot, _, _ = station
    kit = _kit(robot, tmp_path)
    before = kit._snapshot()
    robot.set_gripper("right", robot.OPEN)
    last = next(a for a in reversed(robot._ledger.records) if a.stateful)
    step = last.summary["step"]
    cue = dict(from_step=step-1, step=step, entity="object", camera="cam_head",
               expected_rc=[100, 150], observed_rc=[95, 170], residual_px=20.6)
    last.summary["release_change"] = {"right": cue}
    last.summary["release_observation"] = {"right": dict(status="uncertain")}
    wire = json.loads(_tool_result_text(kit._feedback(before, {}), lite=True))
    assert wire["release_change"] == {"right": cue}
    assert "settle_option" not in wire["motion"] and "motion_pause" not in wire
    robot._ledger.require_motion_allowed()
    assert "release_change" not in kit._feedback(kit._snapshot(), {}).result

    robot.wait(2)
    wire = json.loads(_tool_result_text(kit._feedback(before, {}), lite=True))
    assert wire["motion"]["action"] == "wait" and "release_change" not in wire
    assert wire["motion"]["previous_observation"]["release_change"]["right"] == cue
    assert wire["motion"]["frame_step"] > cue["step"]


@pytest.mark.parametrize("steps,frame", [(0, 9), (1, 8)])
def test_old_or_zero_motion_evidence_not_presented_as_current(steps, frame):
    obs = dict(status="possible_lag", step=frame)
    summary = dict(step=9, insert_observation=obs, release_change={"left": obs},
                   release_observation={"right": dict(status="contradicted", step=frame, shift_mm=5.)})
    for tool in ("insert", "grip"):
        assert not endpoint_observations(SimpleNamespace(env_steps=steps, tool=tool, summary=summary))


def test_visual_change_preserves_independent_motion_failure():
    summary = dict(step=9, release_observation={
        "left": dict(status="contradicted", from_step=8, camera="cam_head", shift_mm=10., yaw_deg=0.),
        "right": dict(status="uncertain", reason="unavailable"),
    })
    evidence = endpoint_observations(SimpleNamespace(env_steps=5, tool="move_both", summary=summary))
    pause = dict(action="move_both", step=9, reason="actual collision")
    wire = json.loads(_tool_result_text(ArmResult({"motion_pause": pause, **evidence}), lite=True))
    assert wire["motion_pause"] == pause and list(wire)[0] == "motion_pause"
    assert list(wire["release_change"]) == ["left"]
    assert wire["release_change"]["left"]["shift_mm"] == 10.


def test_release_advice_only_folds_matching_graph_frame():
    cue = dict(entity="O1", step=12, from_step=11, camera="cam_left_wrist", next="Compare contours.")
    fact = dict(arm="left", status="contradicted", effect="release_footprint_stable", cycle=2,
                reason=cue["next"], **{k: v for k, v in cue.items() if k != "next"})
    old = dict(fact, step=7, from_step=6)
    payload = dict(release_change={"left": cue}, scene_memory=dict(snapshot_id="v2", updates=[old, fact]))
    saved = deepcopy(payload)
    wire = json.loads(_tool_result_text(ArmResult(payload), lite=True))
    assert wire["scene_memory"] == dict(snapshot_id="v2", updates=[old])
    assert wire["release_change"]["left"]["cycle"] == 2
    assert wire["release_change"]["left"]["next"] == fact["reason"]
    assert payload == saved
