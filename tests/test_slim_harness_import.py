"""SlimRoboHarness: seeded ``harness`` / ``primitives`` must import inside the sandbox.

Offline: no simulator, no LLM.  All episode state lives under ``tmp_path``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
PKG = REPO / "robodojo_env" / "XPolicyLab" / "policy" / "SlimRoboHarness"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from robodojo.sandbox import make_builtins  # noqa: E402


def _load_harness_module():
    spec = importlib.util.spec_from_file_location("_srh_harness_under_test", PKG / "harness.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HARNESS = _load_harness_module()


@pytest.fixture(autouse=True)
def _isolate_import_state():
    path = list(sys.path)
    modules = dict(sys.modules)
    yield
    sys.path[:] = path
    for key in set(sys.modules) - set(modules):
        del sys.modules[key]
    for key in ("harness", "primitives"):
        if key in modules:
            sys.modules[key] = modules[key]
        else:
            sys.modules.pop(key, None)


def _run(code: str, workspace: Path) -> dict:
    scope: dict = {"__builtins__": make_builtins(workspace)}
    exec(compile(code, "<cell>", "exec"), scope)  # noqa: S102 - exercising the sandbox itself
    return scope


def test_seeded_packages_import_after_expose(tmp_path: Path) -> None:
    HARNESS.seed_workspace(tmp_path)
    HARNESS.expose_seeded_packages(tmp_path)
    scope = _run("import harness, primitives\nplan = harness.Plan()\nbind = primitives.bind", tmp_path)
    assert scope["plan"] is not None
    assert callable(scope["bind"])


def test_workspace_is_appended_not_prepended(tmp_path: Path) -> None:
    HARNESS.seed_workspace(tmp_path)
    before = list(sys.path)
    HARNESS.expose_seeded_packages(tmp_path)
    added = [p for p in sys.path if p not in before]
    assert added == [str(tmp_path.resolve())]
    assert sys.path[-1] == str(tmp_path.resolve())


def test_installed_module_not_shadowed_by_workspace_file(tmp_path: Path) -> None:
    # A file named like a stdlib module must not override the real one.
    (tmp_path / "colorsys.py").write_text("SHADOWED = True\n", encoding="utf-8")
    sys.modules.pop("colorsys", None)
    HARNESS.expose_seeded_packages(tmp_path)
    scope = _run("import colorsys\nhas_shadow = hasattr(colorsys, 'SHADOWED')", tmp_path)
    assert scope["has_shadow"] is False


def test_release_removes_path_and_modules(tmp_path: Path) -> None:
    HARNESS.seed_workspace(tmp_path)
    HARNESS.expose_seeded_packages(tmp_path)
    _run("import harness, primitives", tmp_path)
    HARNESS.release_seeded_packages(tmp_path)
    assert str(tmp_path.resolve()) not in sys.path
    assert "harness" not in sys.modules
    assert "primitives" not in sys.modules


def test_each_episode_gets_its_own_copy(tmp_path: Path) -> None:
    first, second = tmp_path / "ep1", tmp_path / "ep2"
    for root, marker in ((first, "one"), (second, "two")):
        HARNESS.seed_workspace(root)
        (root / "harness" / "marker.py").write_text(f"MARK = {marker!r}\n", encoding="utf-8")

    HARNESS.expose_seeded_packages(first)
    assert _run("import harness.marker as m\nmark = m.MARK", first)["mark"] == "one"
    HARNESS.release_seeded_packages(first)

    HARNESS.expose_seeded_packages(second)
    assert _run("import harness.marker as m\nmark = m.MARK", second)["mark"] == "two"
    HARNESS.release_seeded_packages(second)
