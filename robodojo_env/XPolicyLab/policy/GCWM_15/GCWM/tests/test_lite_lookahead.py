"""Ordered plans are advice. Only the caller changes focus, actions or strategy."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from GCWM._backend import Ledger
from GCWM.lite_lookahead import change, chain, split_work, window
from GCWM.lite_summary import build_summary
from GCWM.openai_runtime import _Transcript, run_openai_agent
from GCWM.scene_memory import SceneMemory

from .test_auto_action_checks import episode as _episode
from .test_lite_cell_source import toolkit
from .test_lite_recall import turn

episode = _episode


def plan(*, focus=1, count=4):
    m = SceneMemory()
    m.lite_mode = True
    m.declare(["tray", "handle", "end", "frame"])
    rows = [dict(id=i, target=f"goal {i}", refs=[f"O{(i-1)%4+1}"], status="active")
            for i in range(1, count+1)]
    m.sync_plan(dict(next_id=focus, milestones=rows))
    m.begin_cell()
    return m, rows


def test_nested_prerequisites_follow_the_real_next_choice_and_allow_skip(episode):
    import harness.events
    m = episode.robot._ledger.memory
    m.lite_mode = episode.robot._lite_mode = True
    m.declare(["part", "fixture"])
    harness.events.bind(episode.recorder, scene=m)
    p = episode.plan
    for title, parent in [("other", None), ("mount", None), ("hold", 2),
                          ("raise", 2), ("free space", 4)]:
        p.add_milestone(target=title, refs=["O1"], before=parent, critical=False)
    p.set_next(3)
    assert chain(window(m)) == "M3 → M5 → M4"
    for mid, successor in [(3, 5), (5, 4), (4, 2)]:
        assert window(m)[1].mid == successor
        assert p.mark(mid, "completed")["next_id"] == successor
    # No command was sent. System 2 may select another goal instead.
    p.set_next(1)
    assert m.active_goal == 1 and episode.actions == []


def test_one_selected_goal_or_ambiguous_focus_needs_no_hint():
    one, _ = plan(count=1)
    assert change((), window(one), one) is None
    m, _ = plan(focus=None)
    assert not window(m)
    one.lite_mode = False
    assert window(one) == ()


def test_switch_for_a_preview_does_not_defer_second_hand():
    m, rows = plan()
    prior = window(m)
    for mid in [3, 1, 3, 1]:
        m.sync_plan(dict(next_id=mid, milestones=rows))
    assert change(prior, window(m), m) is None
    assert not m.notice()
    for mid in [3, 2]:
        m.sync_plan(dict(next_id=mid, milestones=rows))
    assert m.notice()["updates"][0]["deferred"] == 1
    assert change(prior, window(m), m).startswith("Focus M2.")


@pytest.mark.parametrize("patch", [dict(target="new support"), dict(refs=["O4"]),
                                   dict(evidence="recheck support")])
def test_same_id_with_new_meaning_dates_strategy_and_remains_read_only(patch):
    m, rows = plan()
    origin = window(m)
    rows[0].update(patch)
    m.sync_plan(dict(next_id=1, milestones=rows))
    before = deepcopy((m.archive(), m._reads, m._notices))
    hint = change(origin, window(m), m)
    assert "Revised M1" in hint and "M2" in hint
    ledger = Ledger()
    ledger.memory = m
    tools = SimpleNamespace(robo=SimpleNamespace(_ledger=ledger))
    note = "Keep the exit clear and pass to the other hand"
    summary = build_summary([turn("pass")], toolkit=tools, strategy=(1, note), strategy_basis=origin)
    assert "predates revision of M1" in summary and summary.count(note) == 1
    assert "Default order (adjustable) M1 → M2 → M3" in summary
    assert (m.archive(), m._reads, m._notices) == before
    assert not hasattr(m, "strategy_memory")


def test_ids_and_relations_detect_common_support_without_assigning_hands():
    m, rows = plan()
    rows[0]["refs"] = [("O1", "on", "O4")]
    rows[1]["refs"] = [("O2", "near", "O4")]
    m.sync_plan(dict(next_id=1, milestones=rows))
    hint = change((), window(m), m)
    assert "M1/M2 share O4" in hint and "requested left" not in hint
    m._decisions.append(dict(cell=3, assignments={"left": 2, "right": 3},
                             milestone_refs={k: deepcopy(m._goals[k]["refs"]) for k in (2, 3)}))
    assert "left M2, right M3" in split_work(m, cell=3)
    assert split_work(m, cell=4) is None
    rows[1]["refs"] = ["O3"]
    m.sync_plan(dict(next_id=1, milestones=rows))
    assert split_work(m) is None


def test_summary_keeps_adjacent_goals_and_latest_note_at_existing_boundary(tmp_path):
    tools = toolkit(tmp_path)
    m, rows = plan(count=14)
    tools.robo._ledger.memory = m
    rows[0]["status"] = rows[1]["status"] = "completed"
    rows.insert(1, rows.pop())
    rows[1].update(before_id=3, status="pending")
    m.sync_plan(dict(next_id=8, milestones=rows))
    tr = _Transcript(tmp_path, lite_mode=True)
    tr.add(dict(role="user", content="fixed"))
    tr.strategy_basis = window(m)
    tr.strategy_memory = (1, "leave clearance")
    for _ in range(33):
        tr.add(turn("pass"))
        tr.trim_lite_history(60000, toolkit=tools)
    assert tr.compactions == 1 and tr._archived_turns == 24
    snap = deepcopy(tr.request_messages())
    summary = snap[1]["content"]
    assert "M8 → M14 → M3" in summary and "Plan M14 pending" in summary
    assert summary.count("leave clearance") == 1
    tr.add(turn("pass", strategy_memory="another approach"))
    tr.trim_lite_history(60000, toolkit=tools)
    assert tr.request_messages()[:len(snap)] == snap


def test_wire_uses_one_message_per_cell_even_after_late_error(tmp_path):
    tools = toolkit(tmp_path)
    m = tools.robo._ledger.memory
    m.lite_mode = True
    m.declare(["part", "stand", "support"])
    rows = [dict(id=i, target=f"move {i}", status="active", refs=[f"O{i}"]) for i in range(1, 4)]
    def select(i):
        m.sync_plan(dict(next_id=i, milestones=rows))
    tools._globals["select"] = select
    commands = ["select(1)", "select(3); select(1)", "select(2); 1/0", "pass"]
    answers = []
    count = 0
    def transport(url, body, timeout):
        nonlocal count
        msgs = [x for x in body["messages"] if x["role"] == "tool"]
        if msgs:
            answers.append(json.loads(msgs[-1]["content"]))
        if count == len(commands):
            tools.robo._reported_success = lambda: True
            return 200, {"choices":[{"message":{"content":"done"},"finish_reason":"stop"}]}
        command = turn(commands[count], strategy_memory="tentative actor plan")
        count += 1
        command["tool_calls"][0]["id"] = str(count)
        return 200, {"choices":[{"message":command,"finish_reason":"tool_calls"}]}
    run_openai_agent("test", [], tools, model="test", base_url="http://localhost/v1", api_key=None,
                     max_turns=10, budget_s=10, out_dir=tmp_path, lite_mode=True, transport=transport,
                     nudges=0, retries=0)
    assert count == len(answers) == len(commands)
    assert "Focus M1" in answers[0]["plan_ahead"] and "plan_ahead" not in answers[1]
    assert not answers[1].get("scene_memory")
    assert "Focus M2" in answers[2]["plan_ahead"] and "exception" in answers[2]
    assert "plan_ahead" not in answers[3]
    assert "tentative actor plan" not in str(m.archive())
