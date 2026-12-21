"""Real Lite inputs and projections across delivery, recall, and context cuts."""

import json
from copy import deepcopy

import pytest

from GCWM.openai_runtime import _Transcript, _tool_result_text
from .test_lite_cell_source import toolkit
from .test_lite_recall import turn


@pytest.mark.parametrize("bad,why", [
    ({}, "missing"), ({"source": "x=1"}, "missing"), ({"code": None}, "not a string"),
    ({"code": ["x=1"]}, "not a string"), ({"code": "  \n"}, "blank"), ({"code": ""}, "blank"),
])
def test_python_input_errors_do_not_count_as_cells_or_run_code(tmp_path, bad, why):
    t = toolkit(tmp_path)
    result = t.execute_tool("python", bad)
    assert not result.ok and why in result.result["python_input_error"]
    assert "cell" not in result.result and "x" not in t._globals
    assert not (tmp_path / "cell_001.py").exists()
    result = t.execute_tool("python", {"code": "x=123"})
    assert result.ok and result.result["cell"] == 1 and t._globals["x"] == 123
    assert "python_input_error" not in _tool_result_text(result, lite=True)


def _add(t, code, text, **extra):
    call = turn(code)
    key = str(len(t.messages))
    call["tool_calls"][0]["id"] = key
    t.add(call)
    content = json.dumps(dict(stdout=text, **extra), ensure_ascii=False, separators=(",", ":"))
    t.add(dict(role="tool", content=content, tool_call_id=key))
    return content


def test_duplicate_source_restores_after_cut_and_redefinition(tmp_path):
    log = _Transcript(tmp_path, lite_mode=True)
    log.add(dict(role="user", content="intro"))
    body = "def plan1(speed=.4):\n    # " + "a" * 170 + "\n    return speed"
    new = body.replace("return speed", "return -speed")
    for i in range(24):
        _add(log, body if not i else "x=1", "")
    lookup = "print(inspect.getsource(plan1))"
    original = _add(log, lookup, "µ\n" + body + "\nedge -1.2 mm", contact_verified=True)
    wire = log.request_messages()
    assert 'def plan1(speed=.4): [same source above in R1]' in wire[-1]["content"]
    assert 'edge -1.2 mm' in wire[-1]["content"] and json.loads(wire[-1]["content"])["contact_verified"]
    for i in range(8):
        _add(log, "x=2", "")
    log.trim_lite_history(60000)
    assert log.request_messages()[3]["content"] == original
    assert _add(log, lookup, new) == log.request_messages()[-1]["content"]
    _add(log, lookup, new)
    assert "same source above in R34" in log.request_messages()[-1]["content"]


def _archive(tmp_path):
    log = _Transcript(tmp_path, lite_mode=True)
    log.add(dict(role="user", content="intro"))
    rows = []
    for i in range(1, 34):
        code = f"def action{i}(gap={i}):\n    # " + "a" * 210 + "\n    return gap"
        rows.append(f"R{i} {code}")
        _add(log, code, f"result {i}")
    log.trim_lite_history(60000, toolkit=toolkit(tmp_path))
    rows[2] += "\nmeasured gap=0.022, uncertain"
    rows[3] = rows[3].replace("return gap", "return 0")
    text = "History excerpts. Full calls/results per R in history_R24.json.\n"
    text += str([f"R{i}" for i in range(1, 25)]) + "\n" + "\n".join(rows[:9])
    _add(log, "print(open('history_R24.json').read())", text, warning="recheck")
    return log


def test_only_delivered_tail_retires_exact_archived_sources(tmp_path):
    t = _archive(tmp_path)
    raw = deepcopy(t.messages)
    wire = t.request_messages()
    assert wire == t.request_messages()  # Retries still see the first delivery.
    assert "R1 through R24" in wire[-1]["content"] and "R1 code]" not in wire[-1]["content"]
    t.publish()
    _add(t, "x=2", "new result")
    after = t.request_messages()
    assert after[:len(wire)-1] == wire[:-1]
    body = json.loads(after[-3]["content"])
    assert body["warning"] == "recheck" and "measured gap=0.022, uncertain" in body["stdout"]
    for n in (1, 2, 5, 6, 7):
        assert f"history_R24.json R{n} code]" in body["stdout"]
    for n in (3, 4, 8, 9):
        assert f"history_R24.json R{n} code]" not in body["stdout"]
    assert "return 0" in body["stdout"]
    assert t.messages[:-2] == raw
    archive = json.loads((tmp_path / "history_R24.json").read_text("utf8"))
    assert "return gap" in json.loads(archive["R1"]["calls"][0]["arguments"])["code"]
    changes = t.request_manifest(35, 1)["messages"][-3]
    old = t.recorded[changes["index"]]["content"]
    for a, b, ref in reversed(changes["tool_edits"]):
        old = old[:a] + ref + old[b:]
    assert old == after[-3]["content"]
    t.publish()
    assert after == t.request_messages()


def test_never_retire_behind_other_content_or_guess_key_lists(tmp_path):
    t = _archive(tmp_path)
    t.add(dict(role="user", content="later frame"))
    sent = t.request_messages()
    t.publish()
    assert sent == t.request_messages()
    for ids in (list(range(1, 13)) + [14], list(range(2, 13)), [1]*20):
        text = str([f"R{i}" for i in ids])
        original = _add(t, "print(open('history_R24.json').read())", text)
        assert original == t.request_messages()[-1]["content"]


def test_non_lite_retrieval_remains_verbatim(tmp_path):
    t = _Transcript(tmp_path)
    t.add(dict(role="user", content="intro"))
    for _ in range(2):
        _add(t, "print(inspect.getsource(f))", "def f():\n    return " + "1" * 200)
    assert t.request_messages() == t.messages
