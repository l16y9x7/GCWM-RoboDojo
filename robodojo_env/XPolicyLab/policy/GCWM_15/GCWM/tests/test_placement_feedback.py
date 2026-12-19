"""Post-release gap advice uses only current, already outgoing RGB."""
from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest

from GCWM.arms import ArmToolkit
from GCWM.openai_runtime import _tool_result_text
from GCWM.placement_feedback import spacing_after_release

from .test_outline_vision import circles


def scene(arm="left", target="Left of reference, 20–40 mm edge gap"):
    robot, _, refs = circles()
    ledger = robot._ledger
    m = ledger.memory
    m.step = 2
    goal = dict(id=23, refs=refs, status="active", target=target)
    unrelated = dict(id=4, refs=["O1"], status="active", target="Move something else")
    m.sync_plan(dict(milestones=[goal, unrelated], next_id=4))
    obs = dict(entity=refs[0], cycle=5, status="uncertain", from_step=0)
    m._facts["operation/" + arm] = dict(entity=refs[0], cycle=5, status="fully_open", step=1)
    record = NS(tool="move_both", index=2, kwargs={}, ok=True, error=None, stateful=True, env_steps=3,
                summary=dict(step=2, reached=True, release_observation={arm: obs}))
    ledger.records, ledger.motion_pause = [record], None
    frame = dict(step=2, sim_step=3, endpoint=True, images=dict(cam_head=robot.frame))
    return robot, record, frame, refs


@pytest.mark.parametrize("arm", ["left", "right"])
def test_outgoing_rgb_gap_check_is_advisory_and_scope_follows_object(tmp_path, arm):
    robot, record, frame, refs = scene(arm)
    m = robot._ledger.memory
    before = deepcopy((m._goals, m._facts, m._holds))
    robot._backend = NS(_capture=NS(candidates=lambda *a, **kw: [frame], on_delivery=lambda f: None))
    kit = ArmToolkit(robot, workspace=tmp_path, feedback="pure", images="on-sim-step")
    kit._error_review = lambda *a, **kw: None
    reply = kit._feedback((0, 0), {})
    assert "placement_check" in _tool_result_text(reply)
    item, = reply.result["placement_check"]
    assert item["advisory"] and item["status"] == "uncertain"
    assert item["axis"] == "x" and item["refs"] == refs
    assert item["axis_gap_mm"] == pytest.approx(40, abs=5)
    assert item["axis_error_mm"] > 0 and item["step"] == 2
    assert before == (m._goals, m._facts, m._holds)
    assert reply.result["motion"]["reached"] and not robot._ledger.motion_pause
    assert len(reply.images) == len(robot._ledger.records) == 1


@pytest.mark.parametrize("reason", ["partial", "grasp", "new_cycle", "handoff", "older_image",
                                    "same_frame", "blocked", "goal", "staging", "ambiguous",
                                    "measured", "untrusted", "contradicted"])
def test_skip_stale_unrelated_or_ambiguous_gap_checks(reason):
    robot, record, frame, refs = scene()
    m = robot._ledger.memory
    op = m._facts["operation/left"]
    if reason == "partial":
        op["status"] = "partial_open"
    if reason == "grasp":
        m._holds["left"] = {"entity": refs[0]}
    if reason == "new_cycle":
        op["cycle"] += 1
    if reason == "handoff":
        m._holds["right"] = {"entity": refs[0]}
    if reason == "older_image":
        frame["step"] -= 1
    if reason == "same_frame":
        op["step"] = 2
    if reason == "blocked":
        record.ok = False
    if reason == "goal":
        m._goals[23]["target"] = "Lift by 5 mm"
    if reason == "staging":
        m.boxes[refs[0]]["center"][1] += .20
    if reason == "ambiguous":
        m._goals[24] = dict(m._goals[23], milestone_id=24)
    if reason == "measured":
        m._recent_spacing[(tuple(sorted(refs)), (20, 40))] = dict(step=2)
    if reason == "untrusted":
        m.guards[refs[0]] = {}
    if reason == "contradicted":
        record.summary["release_observation"]["left"]["status"] = "contradicted"
    assert spacing_after_release(robot, [record], frame, {}) == ([], {})


@pytest.mark.parametrize("next_view", ["clear", "still_hidden", "later", "regrasp"])
def test_retry_only_next_endpoint_after_occlusion(next_view):
    robot, record, frame, refs = scene()
    m = robot._ledger.memory
    blocked = dict(frame, images=dict(cam_head=np.zeros_like(robot.frame)))
    rows, pending = spacing_after_release(robot, [record], blocked, {})
    assert rows[0]["status"] == "occluded_or_ambiguous" and "axis_gap_mm" not in rows[0]
    m.step = 4 if next_view == "later" else 3
    if next_view == "regrasp":
        m._facts["operation/left"]["cycle"] += 1
    image = dict(blocked if next_view == "still_hidden" else frame, step=m.step)
    rows, pending = spacing_after_release(robot, [NS(summary={})], image, pending)
    assert not pending and bool(rows) == (next_view == "clear")
    if rows:
        assert rows[0]["step"] == 3 and rows[0]["nearest_mm"] == pytest.approx(40, abs=5)


def test_clear_interior_gap_silent_and_disjoint_estimate_never_a_verdict():
    robot, rec, frame, refs = scene(target="Edge gap 1–100 mm")
    assert spacing_after_release(robot, [rec], frame, {}) == ([], {})
    robot._ledger.memory._goals[23]["target"] = "Edge gap 100–120 mm"
    rows, _ = spacing_after_release(robot, [rec], frame, {})
    assert rows[0]["status"] == "outside_estimate" and rows[0]["advisory"]
    assert "accepted" not in rows[0] and not robot._ledger.motion_pause
