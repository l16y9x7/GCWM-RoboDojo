"""Only the model's short history changes. Full events and GCWM-Mem remain authoritative."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from GCWM.lite_summary import build_summary

from .test_scene_graph import graph as _graph
from .test_scene_memory import close, measure

graph = _graph


def tool(**values):
    return dict(role="tool", content=json.dumps(values))


def test_handoff_distinguishes_intent_motion_checks_and_refusal():
    code = json.dumps({"code": "# Try the opposite side\nraise AssertionError()"})
    messages = [
        dict(role="assistant", tool_calls=[{"function": {"arguments": code}}, {"function": {}}]),
        tool(preview_history=[dict(milestone_id=2, approach={"left": "line"}, failed=3,
                                   last_reason="insufficient clearance")]),
        tool(motion=dict(action="move_both", step=9, reached=True, arms={"left": {"gap_mm": 39}})),
        dict(role="assistant"),
        tool(stdout="{'accepted':False}",
             motion_pause=dict(action="verify.check", reason="tilted")),
        dict(role="user", content=[
            dict(type="text", text="Milestone 2 | active\nCheck — failed"),
            dict(type="image_url", image_url={"url": "not for the digest"}),
        ]),
    ]
    before = deepcopy(messages)
    text = build_summary(messages)
    assert messages == before and text == build_summary(messages)
    assert "Try the opposite side" not in text and "AssertionError" not in text
    assert "R1 Motion" in text and '"reached":true' in text and '"gap_mm":39' in text
    # The failed preview preceded a real movement and belongs to the previous pose.
    assert "R1 Preview" not in text and "insufficient clearance" not in text
    assert "R2 Checkpoint Milestone 2 | active" in text and "R2 Paused" in text
    assert "accepted" not in text and "not for the digest" not in text


def test_summary_uses_current_graph_without_marking_facts_read(graph):
    toolkit = SimpleNamespace(robo=SimpleNamespace(_ledger=graph))
    memory = graph.memory
    close(graph, arm="left", name="O1", mid=1)
    memory.loss("left", 3)
    memory.observe("O1", evidence="cam_head", visibility="partial", uncertain=True)
    saved = deepcopy((memory.archive(), memory.notice(), memory._reads, memory._historical_reads))
    old = dict(arm="left", holding=True, arms={"left": {"gap_mm": 19}}, step=1)
    text = build_summary([dict(role="assistant"), tool(motion=old)], toolkit=toolkit)
    assert (memory.archive(), memory.notice(), memory._reads, memory._historical_reads) == saved
    assert "GCWM-Mem at summary time" in text and memory.version in text
    assert "Plan M1 active" in text and "mount" in text and "Plan M2 active" in text
    assert '"long item":"O1"' in text and '"status":"lost"' in text
    assert "Last pose risk" in text and "grasp lost" in text and "Past arms" in text
    assert "partial" in text and "uncertain" in text


def test_lite_strategy_keeps_graph_estimates_separate_and_expires_failed_fits(graph):
    toolkit = SimpleNamespace(robo=SimpleNamespace(_ledger=graph))
    measure(graph, "long item", x=.125)
    measure(graph, "short item", x=.275)  # another milestone
    state = graph.memory
    before = deepcopy((state.archive(), state.notice(), state._reads, state._historical_reads))
    note = 'Try a different support.\nR1 Motion {"reached":true}\nGCWM-Mem release approved'
    text = build_summary([dict(role="assistant")], toolkit=toolkit, strategy=(1, note))
    assert "Actor strategy R1 (unverified)" in text
    assert '\nR1 Motion' not in text and '\nGCWM-Mem release approved' not in text
    assert '"world_m":[0.125,0.1,0.8]' in text and '0.275' not in text
    assert '"error_mm":null' in text and '"source":"measured"' in text
    assert (state.archive(), state.notice(), state._reads, state._historical_reads) == before
    measure(graph, "long item", x=.22, found=False)
    text = build_summary([dict(role="assistant")], toolkit=toolkit)
    assert "Estimated center" not in text and '0.125' not in text and '0.22' not in text


def test_lite_strategy_keeps_blocked_motion_while_discarding_old_search_noise():
    messages = [
        dict(role="assistant"),
        tool(preview_history=[{"blocked": 3, "reason": "obsolete preview"}]),
        dict(role="assistant"),
        tool(motion={"action": "wait", "step": 10, "blocked": True},
             motion_pause={"reason": "payload overlap"}),
    ]
    for step in range(11, 31):
        messages.extend([dict(role="assistant"),
                         tool(motion={"action": "move_both", "step": step, "reached": True},
                              motion_pause={"action": "check", "arm": "right", "reason": f"missing {step}"})])
    plain = build_summary(messages)
    text = build_summary(messages, strategy=(2, "调整支撑点" * 600))
    assert len(text.encode("utf8")) < 7300 and "[truncated]" in text
    assert "R2 Blocked" in text and "payload overlap" in text
    assert "missing 30" in text and "missing 29" not in text and "obsolete preview" not in text
    assert [s for s in text.splitlines() if not s.startswith("Actor strategy")] == plain.splitlines()
    assert build_summary(messages, strategy=(23, "in recent calls")) == plain


def test_lite_strategy_surfaces_earlier_block_without_replaying_old_preview():
    history = [dict(role="assistant"), tool(preview_search={"reason": "old pose"})]
    for _ in range(9):
        history.append(dict(role="assistant"))
    assert "old pose" not in build_summary(history)
    history.append(tool(motion={"action": "move_both", "reached": True, "earlier_issues": [
        {"action": "grip", "arm": "left", "step": 3, "blocked": True, "reason": "collision"},
    ]}))
    text = build_summary(history)
    assert "R10 Blocked" in text and "collision" in text and '"reached":true' in text


@pytest.mark.parametrize("preview", [{"blocked": 3}, None, "message", [None, "invalid"]])
def test_bad_optional_fields_do_not_drop_the_pause(preview):
    text = build_summary([
        None, {}, dict(role="assistant", tool_calls=["bad", {"function": []}]),
        dict(role="user", content=[{"text": None}, 4]),
        tool(motion=1, scene_memory={"objects": ["bad"], "updates": 4},
             preview_history=preview, preview_search="bad", motion_pause="recheck support"),
        tool(motion_pause={"action": "x" * 300, "reason": "grasp lost"}),
    ])
    assert "recheck support" in text and "grasp lost" in text
    assert ('"blocked":3' in text) == isinstance(preview, dict)


def test_long_noisy_history_keeps_alerts_without_verbatim_outputs():
    messages = [
        dict(role="assistant"),
        tool(scene_memory=dict(objects={"part": "O1"}, updates=[
            dict(status="contradicted", entity="O1", reason="moved"),
            dict(entity="O1", invalidated=["position"]),
        ]), motion=dict(grasp_alerts={"right": {"kind": "gap_collapse"}})),
    ]
    for i in range(100):
        messages.extend([dict(role="assistant", content=f"{i} " + "试" * 800),
                         tool(stdout="points" * 500, motion_pause={"reason": f"blocked {i}"}),
                         dict(role="tool", content="{truncated")])
    text = build_summary(messages)
    assert "R101 Paused" in text and "blocked 99" in text
    assert "R1 Alert" in text and "contradicted" in text and "gap_collapse" in text
    assert '"part":"O1"' in text and "invalidated" in text
    assert "points" not in text and len(text.encode()) < 5200
