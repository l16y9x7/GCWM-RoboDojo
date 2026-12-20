"""Long public lookups keep each historical event discoverable without new motion rules."""

import json
from copy import deepcopy

import pytest

from GCWM.arms import _trim
from GCWM.lite_history import HistoryIndex, history_excerpt
from GCWM.openai_runtime import _Transcript

from .test_lite_cell_source import run, toolkit
from .test_lite_recall import reply, turn


def _entry(code, **result):
    call = dict(name="python", arguments=json.dumps({"code": code}))
    return {"calls": [call], "results": [json.dumps(result)]}


def _history():
    rows = {}
    for i in range(1, 10):
        code = f"x = {i}\nprint({i})  #" + "x" * 1900
        rows[f"R{i}"] = _entry(code, stdout=f"value {i} " + "Y" * 990)
    return rows


def _print(rows, mode="source"):
    calls = {k: json.loads(v["calls"][0]["arguments"])["code"] for k, v in rows.items()}
    if mode == "tuples":
        return repr([(k, [c]) for k, c in calls.items()])
    if mode == "calls":
        return "\n".join(str(v["calls"]) for v in rows.values())
    if mode == "result":
        return "\n".join(k + "\n" + json.loads(v["results"][0])["stdout"] for k, v in rows.items())
    if mode == "numbered":
        return "".join(k[1:] + " " + repr([c]) + "\n" for k, c in calls.items())
    return "".join(f"{k} {c}\n{rows[k]['results'][0]}\n" for k, c in calls.items())


@pytest.mark.parametrize("mode", ["source", "tuples", "calls", "result", "numbered"])
def test_public_history_matches_records_across_print_formats(mode):
    rows = _history()
    before = deepcopy(rows)
    raw = _print(rows, mode)
    index = HistoryIndex(rows)
    assert {key for _, key, _ in index._marks(raw)} == set(rows)
    excerpt = history_excerpt(raw, archive=index)
    assert len(excerpt) <= 8000 < len(raw)
    assert "history_R9.json" in excerpt and "[excerpt]" in excerpt
    for n in range(1, 10):
        assert (f"R{n}" if mode != "numbered" else f"{n} [") in excerpt
    assert rows == before


def _paused(rows):
    cause = dict(action="contact_check", arm="left", kind="contact_evidence_required")
    rows["R3"] = _entry("print(old_attempt())", motion_pause=cause)
    rows["R4"] = _entry("print(new_attempt())", motion_pause=cause)
    rows["R5"] = _entry(
        "robo.contact_check('left', 'release', camera='cam_left_wrist', step=43, edges=p)\n"
        "robo.transfer('left', 'release', evidence=seen)",
        motion=dict(reached=True, action="move_both",
                    arms=dict(left=dict(opening_before=.2, opening=.8))),
    )


def test_retry_pointers_preserve_method_without_asserting_support():
    rows = _history()
    _paused(rows)
    result = history_excerpt(_print(rows), archive=HistoryIndex(rows))
    preface = result.split("R1 x =")[0]
    assert "R3–R4 paused" in preface and "R5 motion reached" in preface
    assert "contact_check(cam_left_wrist), transfer" in preface
    assert "No old authorization" in preface and "step=43" not in preface
    assert "robo.transfer('left', 'release', evidence=seen)" in result


@pytest.mark.parametrize("change", [
    {"motion": {"reached": False}},
    {"motion": {"reached": True, "blocked": True}},
    {"motion": {"reached": True, "action": "move_both", "arms": {"right": {"reached": True}}}},
    {"exception": "bad arguments"},
    {"motion_pause": {"action": "transfer", "arm": "left"}},
])
def test_incomplete_or_unrelated_motion_not_labelled_as_retry(change):
    rows = _history()
    _paused(rows)
    entry = rows["R5"]["results"]
    entry[0] = json.dumps({**json.loads(entry[0]), **change})
    result = history_excerpt(_print(rows), archive=HistoryIndex(rows))
    assert "R5 motion reached" not in result


def test_retry_does_not_bridge_missing_turn_or_multi_result():
    rows = _history()
    _paused(rows)
    rows["R4"]["results"].append("{}")
    index = HistoryIndex(rows)
    assert "R5 motion reached" not in history_excerpt(_print(rows), archive=index)
    assert "R5 motion reached" not in history_excerpt(
        _print({k: v for k, v in rows.items() if k != "R4"}), archive=index)


def test_no_inference_for_ambiguous_unlabelled_entries_or_short_print():
    one = _entry("print(1)" + " " * 1500)
    rows = {"R1": one, "R2": one}
    index = HistoryIndex(rows)
    text = _print(rows, "calls") * 4
    assert history_excerpt(text, archive=index) == text
    short = _print(rows)
    assert history_excerpt(short, archive=index) == short
    plain = "".join(f"{k} unrelated log " + "b" * 5000 for k in rows)
    assert history_excerpt(plain, archive=index) == plain


def test_compacted_toolkit_reads_public_archive_only_at_lookup(tmp_path):
    tools = toolkit(tmp_path)
    transcript = _Transcript(tmp_path, lite_mode=True)
    transcript.add({"role": "user", "content": "fixed"})
    for i in range(1, 34):
        code = f"print({i}) #" + "p" * 2100
        transcript.add(turn(code))
        transcript.add(reply(stdout=str(i)))
    transcript.trim_lite_history(60000, toolkit=tools)
    path = tmp_path / "history_R24.json"
    saved = path.read_bytes()
    assert len(json.loads(saved)) == 24
    assert "History excerpts" not in transcript.request_messages()[1]["content"]
    assert run(tools, "print(123)")["stdout"] == "123\n"
    result = run(tools, """import json
h = json.load(open('history_R24.json'))
for k, row in h.items():
    print(k, json.loads(row['calls'][0]['arguments'])['code'])
""")
    assert "History excerpts" in result["stdout"]
    assert all(f"R{i} print({i})" in result["stdout"] for i in range(1, 25))
    assert path.read_bytes() == saved
    assert "motion" not in result and "motion_pause" not in result


def test_full_mode_retains_original_truncation(tmp_path):
    tools = toolkit(tmp_path, lite=False)
    rows = _history()
    tools._history_index = HistoryIndex(rows)
    original = _print(rows)
    output = run(tools, f"print({original!r}, end='')")
    assert output["stdout"] == _trim(original)
