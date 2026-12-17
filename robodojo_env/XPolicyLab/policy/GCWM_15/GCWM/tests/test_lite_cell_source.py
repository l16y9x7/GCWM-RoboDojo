"""Source lookup through the same persistent Python tool used by the Lite policy."""

import linecache
from types import SimpleNamespace

from GCWM._backend import Ledger
from GCWM.arms import ArmToolkit
from GCWM.lite_workspace import workspace_index


def toolkit(path, *, lite=True):
    robot = SimpleNamespace(
        _lite_mode=lite, _ledger=Ledger(), _backend=SimpleNamespace(env_steps=lambda: 0),
        _take_show_requests=lambda: [], _reported_success=lambda: False,
    )
    return ArmToolkit(robot, workspace=path, images=False, feedback="pure")


def run(tools, code):
    return tools.execute_tool("python", {"code": code}).result


def test_inspect_same_cell_and_saved_redefined_helper(tmp_path):
    tools = toolkit(tmp_path)
    source = "def pose(x, speed=.5):\n    return x * speed"
    first = run(tools, f"import inspect\n{source}\nold = pose\nprint(inspect.getsource(pose))")
    assert first["stdout"].strip() == source
    assert (tmp_path / "cell_001.py").read_text("utf-8").startswith("import inspect\n")
    second = run(tools, "def pose(x): return x + 1\nprint(inspect.getsource(old))")
    assert second["stdout"].strip() == source
    assert "old(x,speed=...)@001" in workspace_index(tools)
    assert "pose(x)@002" in workspace_index(tools)
    assert run(tools, "inspect.getsource(pose).strip()")["value"] == "'def pose(x): return x + 1'"


def test_sessions_do_not_replace_or_keep_each_others_sources(tmp_path):
    first, second = toolkit(tmp_path / "a"), toolkit(tmp_path / "b")
    for tools, value in ((first, 1), (second, 2)):
        run(tools, f"import inspect\ndef f(): return {value}")
    one = first._globals["f"].__code__.co_filename
    two = second._globals["f"].__code__.co_filename
    assert one != two

    def nested_call():
        assert one in linecache.cache and two not in linecache.cache
        assert run(second, "print(inspect.getsource(f))")["stdout"].strip() == "def f(): return 2"
        assert one in linecache.cache and two not in linecache.cache

    first._globals["nested_call"] = nested_call
    outer = run(first, "nested_call()\nprint(inspect.getsource(f))")
    assert outer["stdout"].strip() == "def f(): return 1"
    assert one not in linecache.cache and two not in linecache.cache


def test_failed_cell_retains_defined_functions_and_original_error_line(tmp_path):
    tools = toolkit(tmp_path)
    result = run(tools, "import inspect\ndef f():\n    return 1 / 0\nf()")
    assert 'File "<cell 1>", line 3, in f' in result["exception"]
    assert tools._globals["f"].__code__.co_filename not in linecache.cache
    saved = run(tools, "print(inspect.getsource(f))")
    assert saved["stdout"].strip() == "def f():\n    return 1 / 0"
    assert 'File "<cell 1>", line 3, in f' in run(tools, "f()")["exception"]


def test_source_lookup_preserves_guardrails_and_full_mode(tmp_path):
    lite = toolkit(tmp_path / "lite")
    bad = run(lite, "def f(): return robo._backend")
    assert "SandboxError" in bad["exception"] and "f" not in lite._globals
    assert "PermissionError" in run(lite, "open('../other.txt')")["exception"]
    full = toolkit(tmp_path / "full", lite=False)
    run(full, "def f(): return 3")
    assert full._globals["f"].__code__.co_filename == "<cell 1>"
    assert "f()@001" in workspace_index(full)


def test_tail_lambda_uses_executed_source_even_if_file_changes(tmp_path):
    tools = toolkit(tmp_path)
    run(tools, "from inspect import getsource\n(f := lambda x: x + 1)")
    (tmp_path / "cell_001.py").write_text("different source", encoding="utf-8")
    assert run(tools, "getsource(f).strip()")["value"] == "'(f := lambda x: x + 1)'"
    assert "f(x)@001" in workspace_index(tools)
