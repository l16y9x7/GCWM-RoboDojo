from types import SimpleNamespace

import pytest

from GCWM._backend import Ledger
from GCWM.arms import ArmToolkit
from GCWM.lite_workspace import workspace_index


@pytest.fixture
def toolkit(tmp_path):
    robo = SimpleNamespace(_backend=SimpleNamespace(env_steps=lambda: 0), _ledger=Ledger(),
                           _take_show_requests=lambda: [], _reported_success=lambda: False)
    return ArmToolkit(robo, workspace=tmp_path, images=False, feedback="pure")


def test_live_bindings_and_existing_source(toolkit):
    assert not workspace_index(None)
    assert not workspace_index(toolkit)
    code = "def locate(x, /, *views, depth=None, **kw): return x\nalias = locate\nold = 5"
    assert toolkit.execute_tool("python", {"code": code}).ok
    assert toolkit.execute_tool("python", {
        "code": "del old\ndef locate(pt, z=1, *, view, pad=0): return pt + z",
    }).ok
    failed = toolkit.execute_tool("python", {"code": "measured = 7\n1 / 0\nmissing = 3"})
    assert "exception" in failed.result
    index = workspace_index(toolkit)
    assert "alias(x,/,*views,depth=...,**kw)@001" in index
    assert "locate(pt,z=...,*,view,pad=...)@002" in index
    assert "measured" in index and "missing" not in index and "old" not in index
    assert (toolkit.workspace / "cell_001.py").read_text("utf-8") == code
    use = toolkit.execute_tool("python", {"code": "locate(alias(measured), view=None)"})
    assert use.result["value"] == "8"


def test_index_never_formats_values_or_runs_hooks(toolkit):
    code = """
class Trap:
    def __repr__(self): raise AssertionError()
    def __call__(self): raise AssertionError()
    def __getattribute__(self, key): raise AssertionError()
item = Trap()
def project(obj=item, *, opts=item): raise AssertionError()
project.__signature__ = item
_private = 'hidden'
"""
    assert toolkit.execute_tool("python", {"code": code}).ok
    index = workspace_index(toolkit)
    assert "project(obj=...,*,opts=...)@001" in index and "item" in index
    assert "_private" not in index and "hidden" not in index


def test_large_namespace_prefers_recent_and_reusable_bindings(toolkit):
    code = "plan = ids = target = None\n"
    code += "\n".join(f"sample{i} = {i}" for i in range(200))
    code += "\n" + "\n".join(f"def helper{i}(x): return target" for i in range(60))
    assert toolkit.execute_tool("python", {"code": code}).ok
    assert toolkit.execute_tool("python", {"code": "def helper0(z): return z"}).ok
    index = workspace_index(toolkit)
    assert len(index.encode()) < 850
    assert "helper0(z)@002" in index and "helper59(x)@001" in index
    assert {"plan", "target", "ids", "sample199"} <= set(index.split())
    assert "sample0" not in index
