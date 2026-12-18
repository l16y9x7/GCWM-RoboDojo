"""Compression hints use live code and public calls without evaluating actor state."""

import json

from GCWM.lite_workspace import workspace_index

from .test_lite_cell_source import run, toolkit


def _turn(code):
    fn = {"name": "python", "arguments": json.dumps({"code": code})}
    return {"role": "assistant", "tool_calls": [{"function": fn}]}


def test_live_hints_follow_source_and_aliases(tmp_path):
    tools = toolkit(tmp_path)
    first = """
def go(x, scale=1):
    if robo.preview_both(x):
        return robo.move_both(x)
old = go
pose = lambda p: dict(xyz=p, pitch=90)
unused = lambda: robo.state()
"""
    run(tools, first)
    second = """
del unused
def go(pixel):
    def nested(): return robo.state()
    return robo.intersect_plane(pixel)
1 / 0
def missing(): return robo.state()
"""
    assert "exception" in run(tools, second)
    (tmp_path / "cell_001.py").write_text("def go(): return robo.state()", encoding="utf-8")
    index = workspace_index(tools, [_turn(first), _turn(second)])
    assert "old(x,scale=...)@001→robo.preview_both,robo.move_both" in index
    assert "go(pixel)@002→robo.intersect_plane" in index
    assert "pose(p)@001→dict(xyz,pitch)" in index
    assert all(s not in index for s in ("unused", "missing", "robo.state", "pitch=90"))
    assert index.count("go(") == 1
    assert "→" not in workspace_index(tools)


def test_compaction_prefers_used_helpers_within_byte_budget(tmp_path):
    tools = toolkit(tmp_path)
    run(tools, "def 方向(x): return robo.project(x)")
    run(tools, "\n".join(f"def helper{i}(x): return robo.state()" for i in range(80)))
    run(tools, "\n".join(f"变量{i} = 0" for i in range(80)))
    messages = [
        _turn("方向(point)"),
        _turn("print('helper0()')  # helper1()"),
        {"role": "tool", "content": "helper2()"},
        _turn("helper3(unfinished"),
        {"role": "assistant", "tool_calls": [{"function": {"name": "python", "arguments": "{"}}]},
    ]
    index = workspace_index(tools, messages)
    assert len(index.encode()) + 1 <= 1050
    assert index.index("方向(x)@001") < index.index("helper79(x)@002")
    assert "变量79" in index and "变量0 " not in index
    assert all(f"helper{i}(" not in index for i in range(4))


def test_hint_index_never_calls_actor_hooks(tmp_path):
    tools = toolkit(tmp_path)
    source = """
events = []
class Trap:
    def __repr__(self): events.append('repr')
    def __call__(self): events.append('called')
    def __getattribute__(self, name): events.append(name)
item = Trap()
def check(x=item, *, option=item):
    '''private comment'''
    item()
    return verify.check('private literal')
check.__signature__ = item
"""
    assert "exception" not in run(tools, source)
    before = set(tools._globals)
    index = workspace_index(tools, [_turn(source)])
    assert "check(x=...,*,option=...)@001→verify.check" in index
    assert "private" not in index and "item()" not in index
    assert tools._globals["events"] == []
    assert set(tools._globals) == before


def test_same_line_lambdas_do_not_steal_each_others_calls(tmp_path):
    tools = toolkit(tmp_path)
    code = "a, b = lambda x: robo.project(x), lambda y: robo.image(y)"
    assert "exception" not in run(tools, code)
    index = workspace_index(tools, [_turn(code)])
    assert "a(x)@001" in index and "b(y)@001" in index and "→" not in index


def test_long_helper_keeps_final_operation(tmp_path):
    tools = toolkit(tmp_path)
    code = """
def adjust(target):
    current = robo.state()
    if robo.preview_both(target):
        return robo.move_both(target)
"""
    assert "exception" not in run(tools, code)
    index = workspace_index(tools, [_turn(code)])
    assert "adjust(target)@001→…,robo.preview_both,robo.move_both" in index
