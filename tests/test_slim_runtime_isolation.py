"""The submitted Slim package owns its runtime without shadowing other policies."""

from __future__ import annotations

import ast
import builtins
import importlib
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
XPL = REPO / "robodojo_env" / "XPolicyLab"
POLICY = XPL / "policy" / "SlimRoboHarness"
RUNTIME = POLICY / "runtime"
POLICY_MODULE = "XPolicyLab.policy.SlimRoboHarness"
RUNTIME_MODULE = f"{POLICY_MODULE}.runtime"


def _run_isolated(tmp_path: Path, code: str) -> None:
    env = dict(os.environ)
    env["EVAL_ENV_TYPE"] = "debug"
    # -I intentionally ignores PYTHONPATH and editable-source paths. Restore only
    # installed dependency directories, including user installs (e.g. NumPy).
    dependencies = [path for path in sys.path
                    if Path(path).name in {"site-packages", "dist-packages"}]
    program = "import sys\nsys.path.extend(" + repr(dependencies) + ")\n"
    program += textwrap.dedent(code)
    result = subprocess.run(
        [sys.executable, "-I", "-c", program],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _copy_policy(tmp_path: Path) -> Path:
    """Only the policy and the real framework base class, without repository sources."""

    xpl = tmp_path / "XPolicyLab"
    target = xpl / "policy" / "SlimRoboHarness"
    target.mkdir(parents=True)
    (xpl / "__init__.py").write_text("", encoding="utf-8")
    (xpl / "policy" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(XPL / "model_template.py", xpl / "model_template.py")
    # Do not copy developer credentials, local model checkpoints or generated results.
    for source in POLICY.rglob("*"):
        relative = source.relative_to(POLICY)
        if any(part in {"__pycache__", "checkpoints", "results"} for part in relative.parts):
            continue
        if source.is_file() and source.suffix in {".py", ".md", ".yml"}:
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    return target


@pytest.mark.parametrize("alias", [None, "_rdg_policy_slim_isolation"])
def test_policy_runs_without_shared_repository_runtime(tmp_path: Path, alias: str | None) -> None:
    package = _copy_policy(tmp_path)
    policy_module = alias or POLICY_MODULE
    runtime_module = policy_module + ".runtime"
    _run_isolated(tmp_path, f"""
        import importlib
        import importlib.abc
        import sys
        from pathlib import Path
        from types import ModuleType

        class NoSharedRuntime(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "robodojo" or fullname.startswith("robodojo."):
                    raise AssertionError("private policy imported shared runtime: " + fullname)
                return None

        assert not any(n == "robodojo" or n.startswith("robodojo.") for n in sys.modules)
        sys.meta_path.insert(0, NoSharedRuntime())
        sys.path.insert(0, {str(tmp_path)!r})
        if {alias!r}:
            # The console validator loads policies under a synthetic package name.
            policy_package = ModuleType({policy_module!r})
            policy_package.__path__ = [{str(package)!r}]
            sys.modules[{policy_module!r}] = policy_package
        prefix = {runtime_module!r}
        runtime = importlib.import_module(prefix)
        model = importlib.import_module({policy_module!r} + ".model")
        play = importlib.import_module({policy_module!r} + ".play")
        importlib.import_module({policy_module!r} + ".evidence")

        # The official framework does not have this console's result-path helper.
        # Both canonical and validator alias imports must allocate without it.
        result_root = Path({str(tmp_path / "isolated-results")!r})
        metadata = {{"simulation_run_id": "same-run"}}
        first = model.allocate_result_directory(
            result_root, metadata, task="../../outside", layout=2, seed=3,
        )
        second = model.allocate_result_directory(
            result_root, metadata, task="../../outside", layout=2, seed=3,
        )
        assert first != second
        assert first.is_dir() and second.is_dir()
        assert first.parent == second.parent == result_root.resolve()
        assert first.name.startswith("episode-") and second.name.startswith("episode-")
        assert metadata["simulation_run_id"] == "same-run"
        assert metadata["result_relative_dir"] == second.name
        assert (metadata["layout_id"], metadata["eval_seed"]) == (2, 3)

        root = Path({str(package / "runtime")!r})
        for path in root.rglob("*.py"):
            parts = list(path.relative_to(root).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            name = prefix + ("." + ".".join(parts) if parts else "")
            module = importlib.import_module(name)
            assert Path(module.__file__).resolve().is_relative_to(root.resolve())

        adapter = runtime.get_adapter("robodojo_xpl_rgb")
        host = adapter.host_module()
        assert host.__name__ == prefix + ".hosts.xpolicylab_robodojo"
        assert model.host is host
        bridge = importlib.import_module(prefix + ".hosts.xpolicylab_bridge")
        assert model.Bridge is bridge.Bridge
        assert play.ArmToolkit is importlib.import_module(prefix + ".arms").ArmToolkit

        knowledge = runtime.knowledge_text(adapter.knowledge)
        assert knowledge == (root / "knowledge" / (adapter.knowledge + ".md")).read_text(
            encoding="utf-8")
        card = runtime.TaskCard(suite="arx_x5", task="test", seed=0,
                                task_language="Move the object.", object_names=[])
        prompt = play.build_prompt(card, budget_s=60, adapter=adapter)
        assert knowledge.strip() not in prompt
        skills = importlib.import_module(prefix + ".skills")
        assert skills.skill_catalog().strip() in prompt
        loaded = skills.SkillLibrary(adapter.robot_cls).read(["perception"])
        assert loaded["skills"][0]["status"] == "loaded"
        assert "robo.locate" in loaded["skills"][0]["content"]
        assert "Move the object." in prompt
        assert "robo.move_to" in prompt

        policy = model.Model({{"result_dir": {str(tmp_path / "results")!r}}})
        policy.reset()
        observation = {{"state": {{
            "left_arm_joint_state": [0.0] * 6,
            "left_ee_joint_state": [0.0],
            "right_arm_joint_state": [0.0] * 6,
            "right_ee_joint_state": [0.0],
        }}}}
        policy.update_obs(observation)
        assert policy.get_action() == [observation["state"]]
        assert policy.on_trial_end({{"success": False}}) is True
        assert not any(n == "robodojo" or n.startswith("robodojo.") for n in sys.modules)
    """)


def test_result_directory_delegates_to_installed_framework(tmp_path: Path, monkeypatch) -> None:
    result_paths = importlib.import_module(POLICY_MODULE + ".result_paths")
    framework = importlib.import_module("XPolicyLab.utils.result_paths")
    expected = tmp_path / "host-layout"
    runtime = {"simulation_run_id": "sim-test"}
    arguments = {"task": "test", "layout": 1, "seed": 2, "opaque_workspace": True}
    seen = []

    def allocate(root, metadata, **kwargs):
        seen.append((root, metadata, kwargs))
        metadata["result_relative_dir"] = "host-layout"
        return expected

    monkeypatch.setattr(framework, "allocate_result_directory", allocate)
    assert result_paths.allocate_result_directory(tmp_path, runtime, **arguments) == expected
    assert seen == [(tmp_path, runtime, arguments)]
    assert seen[0][1] is runtime
    assert runtime["result_relative_dir"] == "host-layout"


def test_result_directory_does_not_hide_broken_framework_dependency(tmp_path: Path, monkeypatch) -> None:
    result_paths = importlib.import_module(POLICY_MODULE + ".result_paths")
    original_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "XPolicyLab.utils.result_paths":
            raise ModuleNotFoundError("missing dependency", name="result_helper_dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    root = tmp_path / "must-not-be-created"
    with pytest.raises(ModuleNotFoundError) as error:
        result_paths.allocate_result_directory(root, {}, task="test")
    assert error.value.name == "result_helper_dependency"
    assert not root.exists()


@pytest.mark.parametrize("private_first", [False, True])
def test_private_and_shared_runtimes_coexist_without_rebinding(
    tmp_path: Path, private_first: bool,
) -> None:
    _run_isolated(tmp_path, f"""
        import importlib
        import sys
        from pathlib import Path

        sys.path[:0] = [{str(REPO / "src")!r}, {str(REPO / "robodojo_env")!r}]
        private_prefix = {RUNTIME_MODULE!r}
        prefixes = [private_prefix, "robodojo"] if {private_first!r} else ["robodojo", private_prefix]
        loaded = {{}}
        for prefix in prefixes:
            before = {{name: module for name, module in sys.modules.items()
                       if name == "robodojo" or name.startswith("robodojo.")}}
            runtime = importlib.import_module(prefix)
            adapter = runtime.get_adapter("robodojo_xpl_rgb")
            host = adapter.host_module()
            bridge = importlib.import_module(prefix + ".hosts.xpolicylab_bridge")
            native = importlib.import_module(prefix + ".hosts.robodojo_native")
            sam3 = importlib.import_module(prefix + ".hosts.sam3_local")
            loaded[prefix] = (runtime, adapter, host, bridge, native, sam3)
            if prefix == private_prefix:
                model = importlib.import_module({POLICY_MODULE!r} + ".model")
                play = importlib.import_module({POLICY_MODULE!r} + ".play")
                assert model.Bridge is bridge.Bridge
                assert play.Ledger is runtime.Ledger
                after = {{name: module for name, module in sys.modules.items()
                          if name == "robodojo" or name.startswith("robodojo.")}}
                assert before == after

        shared, private = loaded["robodojo"], loaded[private_prefix]
        assert shared[0] is not private[0]
        assert shared[0].RobotBase is not private[0].RobotBase
        assert shared[0].ToolError is not private[0].ToolError
        assert shared[1].robot_cls is not private[1].robot_cls
        assert shared[2] is not private[2]
        assert shared[3].Bridge is not private[3].Bridge
        assert shared[4].NativeToolkit is not private[4].NativeToolkit
        assert shared[5]._SHARED is not private[5]._SHARED
        shared_ref = shared[0].api_reference()
        private_ref = private[0].api_reference()
        assert shared_ref == shared[0].api_reference(shared[1].robot_cls)
        assert private_ref == private[0].api_reference(private[1].robot_cls)
        # Slim's typed geometry metadata must remain private, regardless of import order.
        shared_sight = importlib.import_module("robodojo.robodojo_xpl_rgb").ObjectSight
        private_sight = importlib.import_module(private_prefix + ".robodojo_xpl_rgb").ObjectSight
        assert "geometry_quality" not in shared_sight.__dataclass_fields__
        assert "geometry_quality" in private_sight.__dataclass_fields__
        assert "geometry_quality" in private_ref
        assert "geometry_quality" not in shared_ref
        assert shared[0].knowledge_text() == private[0].knowledge_text()

        private[4].NativeToolkit._isolation_test_marker = True
        assert not hasattr(shared[4].NativeToolkit, "_isolation_test_marker")
        for prefix, root in (("robodojo", Path({str(REPO / "src" / "robodojo")!r})),
                             (private_prefix, Path({str(RUNTIME)!r}))):
            runtime = loaded[prefix][0]
            assert runtime.knowledge_text() == (root / "knowledge" / "robodojo_xpl_rgb.md").read_text(
                encoding="utf-8")
            for name, module in sys.modules.items():
                if name == prefix or name.startswith(prefix + "."):
                    assert Path(module.__file__).resolve().is_relative_to(root.resolve()), name
    """)


def _starts_shared_runtime(value: ast.AST) -> bool:
    if isinstance(value, ast.Constant):
        return isinstance(value.value, str) and (
            value.value == "robodojo" or value.value.startswith("robodojo.")
        )
    if isinstance(value, ast.JoinedStr) and value.values:
        return _starts_shared_runtime(value.values[0])
    return False


def test_private_runtime_has_no_absolute_shared_imports_or_resource_anchors() -> None:
    assert (RUNTIME / "__init__.py").is_file()
    errors: list[str] = []
    for path in POLICY.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            bad = False
            if isinstance(node, ast.Import):
                bad = any(alias.name == "robodojo" or alias.name.startswith("robodojo.")
                          for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                bad = node.module == "robodojo" or (node.module or "").startswith("robodojo.")
            elif isinstance(node, ast.Call) and node.args:
                function = node.func
                name = (function.attr if isinstance(function, ast.Attribute)
                        else function.id if isinstance(function, ast.Name) else "")
                bad = name in {"import_module", "__import__", "files"} and _starts_shared_runtime(
                    node.args[0])
            if bad:
                errors.append(f"{path.relative_to(POLICY)}:{node.lineno}")
    assert not errors, "Shared runtime dependency leaked into policy: " + ", ".join(errors)
