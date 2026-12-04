"""SlimRoboHarness scene ledger: numeric records that stay in the model's context.

Offline: no simulator, no LLM.  The episode's relative paths are redirected to
``tmp_path`` with ``monkeypatch.chdir``.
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
    spec = importlib.util.spec_from_file_location("_srh_harness_ledger_test", PKG / "harness.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HARNESS = _load_harness_module()


class _Arm:
    def __init__(self, tcp, gripper):
        self.tcp_pos = tcp
        self.gripper = gripper


class _State:
    def __init__(self, step, arms):
        self.step = step
        self._arms = arms

    def arm(self, name):
        return self._arms[name]


def _state(step: int = 7) -> _State:
    return _State(
        step,
        {
            "left": _Arm((-0.2097, -0.2497, 0.9849), 1.0),
            "right": _Arm((0.2456, -0.1909, 0.7854), 0.253),
        },
    )


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    path = list(sys.path)
    modules = dict(sys.modules)
    monkeypatch.chdir(tmp_path)
    yield
    sys.path[:] = path
    for key in set(sys.modules) - set(modules):
        del sys.modules[key]
    for key in ("harness", "primitives"):
        if key in modules:
            sys.modules[key] = modules[key]
        else:
            sys.modules.pop(key, None)


def _seeded_ledger(tmp_path: Path):
    """Seed the workspace, expose it, and return a sandboxed namespace factory."""

    HARNESS.seed_workspace(tmp_path)
    HARNESS.expose_seeded_packages(tmp_path)

    def run(code: str, **names):
        scope = {"__builtins__": make_builtins(tmp_path), **names}
        exec(compile(code, "<cell>", "exec"), scope)  # noqa: S102 - exercising the sandbox itself
        return scope

    return run


def test_ledger_is_seeded_into_workspace(tmp_path: Path) -> None:
    written = HARNESS.seed_workspace(tmp_path)
    assert "harness/ledger.py" in written
    assert (tmp_path / "harness" / "ledger.py").is_file()


def test_ledger_imports_inside_sandbox(tmp_path: Path) -> None:
    run = _seeded_ledger(tmp_path)
    scope = run("import harness\nledger = harness.Ledger()\nexported = harness.__all__")
    assert "Ledger" in scope["exported"]
    assert scope["ledger"].path == Path("harness") / "ledger.json"


def test_set_object_and_aligned_within_tolerance(tmp_path: Path) -> None:
    run = _seeded_ledger(tmp_path)
    scope = run(
        "import harness\n"
        "ledger = harness.Ledger()\n"
        "ledger.set_object('orange', (0.2576, -0.1863, 0.778), source='head', step=3)\n"
        "ledger.set_object('white', (0.2600, -0.1800, 0.798), source='head', step=3)\n"
        "check = ledger.aligned('white', 'orange')\n"
    )
    check = scope["check"]
    assert check["ok"] is True
    assert check["dxy_m"] < 0.015
    assert check["dz_m"] == pytest.approx(0.02, abs=1e-6)


def test_aligned_fails_beyond_tolerance(tmp_path: Path) -> None:
    run = _seeded_ledger(tmp_path)
    scope = run(
        "import harness\n"
        "ledger = harness.Ledger()\n"
        "ledger.set_object('base', (0.0, -0.212, 0.778))\n"
        "ledger.set_object('top', (0.03, -0.212, 0.798))\n"
        "check = ledger.aligned('top', 'base')\n"
    )
    assert scope["check"]["ok"] is False
    assert scope["check"]["dxy_m"] == pytest.approx(0.03, abs=1e-4)


def test_aligned_requires_both_estimates(tmp_path: Path) -> None:
    run = _seeded_ledger(tmp_path)
    with pytest.raises(KeyError, match="no estimate recorded"):
        run("import harness\nledger = harness.Ledger()\nledger.aligned('a', 'b')")


def test_xyz_must_have_three_values(tmp_path: Path) -> None:
    run = _seeded_ledger(tmp_path)
    with pytest.raises(ValueError, match="three values"):
        run("import harness\nharness.Ledger().set_object('bad', (0.1, 0.2))")


def test_checkpoint_records_arms_and_objects(tmp_path: Path) -> None:
    run = _seeded_ledger(tmp_path)
    scope = run(
        "import harness\n"
        "ledger = harness.Ledger()\n"
        "ledger.set_object('orange', (0.2576, -0.1863, 0.778), source='head', step=3)\n"
        "record = ledger.checkpoint('base_setup', state, note='released')\n",
        state=_state(step=12),
    )
    record = scope["record"]
    assert record["name"] == "base_setup"
    assert record["step"] == 12
    assert record["arms"]["right"]["gripper"] == 0.253
    assert record["arms"]["left"]["tcp"] == [-0.2097, -0.2497, 0.9849]
    assert record["objects"]["orange"] == [0.2576, -0.1863, 0.778]
    assert record["note"] == "released"


def test_summary_lists_objects_and_last_checkpoint(tmp_path: Path) -> None:
    run = _seeded_ledger(tmp_path)
    scope = run(
        "import harness\n"
        "ledger = harness.Ledger()\n"
        "ledger.set_object('orange', (0.2576, -0.1863, 0.778), source='head', step=3)\n"
        "ledger.checkpoint('base_setup', state)\n"
        "text = ledger.summary()\n",
        state=_state(step=12),
    )
    text = scope["text"]
    assert "orange: x=0.258 y=-0.186 z=0.778 (head, step 3)" in text
    assert "LEDGER last checkpoint: base_setup at step 12" in text
    assert "right: tcp=[0.2456, -0.1909, 0.7854] gripper=0.253" in text


def test_ledger_labels_command_targets_in_records_and_summary(tmp_path: Path) -> None:
    run = _seeded_ledger(tmp_path)
    state = _state()
    for arm in ("left", "right"):
        state.arm(arm).gripper = 0.0
        state.arm(arm).gripper_feedback_source = "command_target"
    scope = run(
        "import harness\n"
        "ledger = harness.Ledger()\n"
        "record = ledger.checkpoint('pending_grasp', state)\n"
        "text = ledger.summary()\n",
        state=state,
    )
    assert scope["record"]["arms"]["right"]["gripper_feedback_source"] == "command_target"
    assert "gripper=0.0 (feedback_source=command_target)" in scope["text"]


def test_forget_object_removes_estimate(tmp_path: Path) -> None:
    run = _seeded_ledger(tmp_path)
    scope = run(
        "import harness\n"
        "ledger = harness.Ledger()\n"
        "ledger.set_object('pink', (0.37, -0.05, 0.778))\n"
        "ledger.forget_object('pink')\n"
        "objects = ledger.show()['objects']\n"
    )
    assert scope["objects"] == {}


def test_ledger_persists_across_instances(tmp_path: Path) -> None:
    run = _seeded_ledger(tmp_path)
    run("import harness\nharness.Ledger().set_object('white', (-0.345, -0.069, 0.778), source='head')")
    scope = run("import harness\nobjects = harness.Ledger().show()['objects']")
    assert sorted(scope["objects"]) == ["white"]
