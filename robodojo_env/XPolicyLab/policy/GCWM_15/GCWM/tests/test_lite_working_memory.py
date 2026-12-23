"""Working memory at existing cache boundaries, without extra calls or robot reads."""

import json
from copy import deepcopy

import pytest

from GCWM.lite_history import HistoryIndex
from GCWM.lite_summary import _past_attempts
from GCWM.lite_workspace import workspace_index
from GCWM.openai_runtime import _Transcript
from .test_lite_cell_source import toolkit, run
from .test_lite_recall import reply, turn


def _archive():
    data = {}
    for n in range(1, 5):
        key = "O10" if n == 3 else "O1"
        args = dict(code=f"drive('{key}', {n})", strategy_memory=f"try {n}")
        result = dict(stdout=f"result {n}", motion=dict(action="grip", opening=n * .1))
        data[f"R{n}"] = dict(calls=[dict(name="python", arguments=json.dumps(args))],
                            results=[json.dumps(result)])
    return HistoryIndex(data)


def test_recall_respects_order_and_pairs_public_attempts_only():
    arch = _archive()
    before = deepcopy(arch.rows)
    attempts = arch.recall(1, "R3", 1, 99)
    assert list(attempts) == ["R1", "R3"]
    assert attempts["R3"]["output"] == "result 3" and "O10" in attempts["R3"]["code"]
    assert attempts["R1"]["actor_note"] == "try 1"
    assert list(arch.recall(match="o1")) == ["R4", "R2", "R1"]
    assert list(arch.recall(match="drive", limit=2)) == ["R4", "R3"]
    assert arch.recall([]) == {}
    full = arch.recall([1], full=True)["R1"]
    full["result"]["motion"].clear()
    assert arch.rows == before
    assert arch.recall(1, full=True)["R1"]["result"]["motion"]["opening"] == .1


def test_no_output_inferred_from_a_later_cell_or_self_query():
    arch = _archive()
    arch.rows["R5"] = dict(calls=[dict(name="python", arguments='{"code":"recall(match=1) # O1"}')],
                           results=[])
    assert 'R5' not in arch.recall(match='O1')
    assert arch.recall(5)["R5"]["result"] == 'unrecorded'
    with pytest.raises(ValueError):
        arch.recall(limit=0)


def test_long_recall_keeps_each_id_and_motion_diagnostics_without_mutating_full_data():
    arch = _archive()
    for n in range(5, 17):
        result = dict(stdout="a" * 800, motion=dict(action="grip", arms={"right": dict(gap_mm=n)}))
        args = dict(code="pass #" + "b" * 800)
        arch.rows[f"R{n}"] = dict(calls=[dict(name="python", arguments=json.dumps(args))],
                                  results=[json.dumps(result)])
    pairs = arch.recall(range(5, 17))
    assert len(pairs) == 12 and len(str(pairs)) <= 7200
    assert pairs["R10"]["motion"]["right"]["gap_mm"] == 10
    assert "[excerpt]" in pairs["R10"]["output"]
    assert arch.recall(10, full=True)["R10"]["result"]["stdout"] == "a" * 800


def test_broad_printed_index_does_not_drop_middle_rounds_or_hide_python_results():
    arch = _archive()
    for n in range(5, 53):
        result = dict(stdout="unrelated " * 100, exception="bad input " * 20)
        if n == 35:
            result = dict(stdout="long " * 100, motion=dict(action="move_both", reached=True,
                          arms={"left": {"opening": 0.}, "right": {"opening": .432}}))
        args = dict(code="print('old') #" + "b" * 800)
        arch.rows[f"R{n}"] = dict(calls=[dict(name="python", arguments=json.dumps(args))],
                                  results=[json.dumps(result)])
    index = arch.recall(range(5, 53))
    text = str(index)
    assert len(text) <= 7200 and all(f"\nR{n} " in text for n in range(5, 53))
    assert "bad input" in text and index["R35"]["output"].startswith("long")
    assert "left.opening=0.0 right.opening=0.432" in text
    assert index["R35"]["code"].startswith("print('old')")
    assert "[excerpt]" not in arch.recall(35, full=True)["R35"]["args"]["code"]


def test_recall_is_live_across_cuts_and_prefix_unchanged_between(tmp_path):
    tools = toolkit(tmp_path)
    assert tools._globals["recall"]() == {}
    log = _Transcript(tmp_path, lite_mode=True)
    log.add(dict(role="user", content="fixed"))
    for n in range(1, 58):
        code = "def pose(z, pitch=73): return dict(z=z, pitch=pitch)" if n == 1 else f"print(pose({n}))"
        result = run(tools, code)
        log.add(turn(code))
        log.add(reply(stdout=result["stdout"]))
        log.trim_lite_history(60000, toolkit=tools)
        if n == 33:
            old = deepcopy(log.request_messages())
            assert "pose(z, pitch=73)" in old[1]["content"] and "recall(" in old[1]["content"]
            assert 'R25' not in tools._globals["recall"](25)
        elif n == 56:
            assert log.request_messages()[:len(old)] == old
    assert log.compactions == 2
    assert "R48" in run(tools, "print(recall(48))")["stdout"]
    assert "R49" not in run(tools, "print(recall(49))")["stdout"]


def test_never_overwrite_an_actor_binding_or_call_its_hooks(tmp_path):
    tools = toolkit(tmp_path)
    result = run(tools, """
class Trap:
    def __eq__(self, other): raise AssertionError()
recall = Trap()
""")
    assert 'exception' not in result
    tr = _Transcript(tmp_path, lite_mode=True)
    tr.add(dict(role="user", content="fixed"))
    for _ in range(33):
        tr.add(turn("pass"))
    tr.trim_lite_history(60000, toolkit=tools)
    assert "recall(" not in tr.request_messages()[1]["content"]
    assert type(tools._globals["recall"]).__name__ == "Trap"
    assert "recall" not in toolkit(tmp_path, lite=False)._globals


def test_recipe_uses_original_numeric_source_and_never_actor_repr(tmp_path):
    tools = toolkit(tmp_path)
    code = """
class Trap:
    def __repr__(self): raise AssertionError()
def geom(x, speed=.4): return dict(x=x, speed=speed)
def words(x=Trap()): return 'private-constant'
def unused(y): return 12345
"""
    run(tools, code)
    recent = [turn("geom(2); print(words())")]
    index = workspace_index(tools, [turn(code)], recent=recent)
    assert "def geom(x, speed=0.4)" in index and "private-constant" not in index
    assert "12345" not in index
    assert "Existing helper" not in workspace_index(tools, [turn(code)], recent=[turn(code), *recent])
    run(tools, "geom = 7")
    assert "def geom" not in workspace_index(tools, [turn(code)], recent=recent)


def test_summary_attempts_do_not_launder_unbound_subjects():
    class Memory:
        def recent_attempts(self, mid, *, limit):
            assert mid == 4 and limit == 3
            return [dict(cell=7, step=12, subject="unbound", prior_mid=1, prior_refs=["O8", "O2"],
                         stage="closure", arm="left", feedback="zero_opening", opening=0.)]
    text = "\n".join(_past_attempts(Memory(), 4))
    assert "Past grip only" in text and "unbound" in text and "zero_opening" in text
    assert not list(_past_attempts(Memory(), 4, 6))
    assert list(_past_attempts(Memory(), 4, 7)) == [text]
    assert not list(_past_attempts(Memory(), None))

