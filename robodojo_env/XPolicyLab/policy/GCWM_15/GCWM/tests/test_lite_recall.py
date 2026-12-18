"""Lite recall is a frozen navigation aid, never a source of execution permissions."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from GCWM.lite_summary import build_summary
from GCWM.openai_runtime import _Transcript

from .test_lite_cell_source import run, toolkit
from .test_preview_history import add, blocked, waypoint
from .test_scene_graph import graph as _graph
from .test_scene_memory import call

graph = _graph


def turn(code, **extra):
    args = json.dumps(dict(code=code, **extra))
    fn = {"name": "python", "arguments": args}
    return {"role": "assistant", "tool_calls": [{"function": fn}]}


def reply(**values):
    return dict(role="tool", content=json.dumps(values))


def gap(log, *, goal=1, source=None, step=0, **changes):
    result = dict(step=step, status="measured", direction=[1., 0., 0.], gap_m=.038, error_m=.004,
                  cameras=["a", "b"], pixel_error_px=2, distinct=True)
    result.update(changes)
    marks = {"a": [[10, 30], [20, 25]], "b": [[40, 45], [23, 42]]}
    args = dict(goal_id=goal, source=source, marks_rc=marks)
    return call(log, "approach_gap", args, result)


def summary(graph, *events):
    return build_summary(events, toolkit=SimpleNamespace(robo=SimpleNamespace(_ledger=graph)))


def test_recall_reports_current_fits_once_without_consuming_history(graph):
    gap(graph)
    second = gap(graph)
    before = deepcopy((graph.records, graph.memory.archive(), graph.memory.notice()))
    text = summary(graph)
    assert text.count("Measured approach_gap M1") == 1
    assert f'"measurement_id":{second.index}' in text
    assert '"gap_m":0.038' in text and '"error_m":0.004' in text and '"step":0' in text
    assert before == (graph.records, graph.memory.archive(), graph.memory.notice())


@pytest.mark.parametrize("change", [
    dict(step=2), dict(goal=2), dict(source="projection"), dict(source="insert"),
    dict(status="unknown"), dict(error_m=None), dict(precision_ok=False), dict(cameras=["a"]),
])
def test_recall_never_upgrades_unrelated_or_uncertain_distances(graph, change):
    gap(graph, **change)
    assert "Measured approach_gap" not in summary(graph, turn("pass"), reply(stdout="0.038"))


@pytest.mark.parametrize("later", [dict(status="unknown"), dict(gap_m=.057), None])
def test_recall_drops_prior_fit_after_dispute_or_motion(graph, later):
    gap(graph)
    if later:
        gap(graph, **later)
    else:
        call(graph, "wait", {}, dict(step=1), n=1)
    assert "Measured approach_gap" not in summary(graph)


def test_recall_only_keeps_current_trials_and_preserves_the_archive_pointer(graph):
    search = {"reason": "obsolete route", "candidates_checked": 20}
    past = [turn("pass"), reply(preview_search=search)]
    add(graph.preview_history, blocked(), [waypoint(.1)], milestone_id=1)
    add(graph.preview_history, blocked(), [waypoint(.1)], milestone_id=1)
    add(graph.preview_history, blocked(), [waypoint(.2)], milestone_id=2)
    text = summary(graph, *past)
    assert 'Route trials M1 (preview only)' in text and '"failed":2' in text
    assert 'fixture blocks path' in text and 'obsolete route' not in text
    assert 'Route trials M2' not in text
    graph.preview_history.geometry_changed()
    text = summary(graph, *past)
    assert 'preview=R1' in text and 'Route trials' not in text
    assert 'fixture blocks path' not in text and 'obsolete route' not in text


def test_recall_code_refs_are_bounded_not_claims_or_replacement_strategy():
    messages = [
        turn("print('robo.locate(x)') # verify.check()", strategy_memory="obsolete plan"),
        turn("robo.approach_gap(x)\nplan.set_next(m)\nrobo.approach_gap(y)"),
        turn("malformed("),
        *[turn("robo.triangulate(x)") for _ in range(100)],
    ]
    text = build_summary(messages, strategy=(103, "new plan"))
    assert 'notes=R1' in text and 'triangulate=R100,R101,R102,R103' in text
    assert 'approach_gap=R2' in text and 'set_next=R2' in text and 'R2,R2' not in text
    assert "obsolete plan" not in text and "new plan" in text
    assert "locate" not in text and "check=" not in text and "Measured" not in text


def test_recall_latest_archive_matches_live_python_and_frozen_prefix(tmp_path):
    tools = toolkit(tmp_path)
    t = _Transcript(tmp_path)
    t.add({"role": "user", "content": "fixed"})
    code = "def saw(p): return robo.triangulate(p)\nprint(17)"
    for n in range(1, 58):
        src = code if n == 1 else f"print({n})"
        t.add(turn(src, strategy_memory="test note") if n == 1 else turn(src))
        t.add(reply(**run(tools, src)))
        t.trim_lite_history(60000, toolkit=tools)
        if n == 33:
            first = deepcopy(t.request_messages())
            assert "saw(p)@001→robo.triangulate" in first[1]["content"]
        if n == 56:
            assert t.request_messages()[:len(first)] == first
    stage = t.request_messages()[1]["content"]
    assert "history_R48.json" in stage and "history_R24.json" not in stage
    assert "R1–R48" in stage and "h['calls'][i]['arguments']" in stage
    assert "h['results'][i]" in stage
    lookup = """import json
hist = json.load(open('history_R48.json', encoding='utf-8'))
q = hist['R1']
print(json.loads(q['calls'][0]['arguments'])['strategy_memory'])
print(json.loads(q['results'][0])['stdout'].strip())
print(json.loads(hist['R48']['results'][0])['stdout'].strip())"""
    assert run(tools, lookup)["stdout"].splitlines() == ["test note", "17", "48"]
