"""Offline tests for the slim policy package (no simulator / no LLM)."""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

XPL_ROOT = Path(__file__).resolve().parents[1] / "robodojo_env" / "XPolicyLab"
SLIM_DIR = XPL_ROOT / "policy" / "slim"


def _ensure_policy_path() -> None:
    root = str(XPL_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _stub_xpolicylab(monkeypatch: pytest.MonkeyPatch) -> None:
    package = types.ModuleType("XPolicyLab")
    template = types.ModuleType("XPolicyLab.model_template")

    class ModelTemplate:
        def __init__(self) -> None:
            self.model = None

        def update_obs(self, obs):  # noqa: ANN001
            raise NotImplementedError

        def get_action(self):
            raise NotImplementedError

        def reset(self):
            pass

    template.ModelTemplate = ModelTemplate
    package.model_template = template
    utils = types.ModuleType("XPolicyLab.utils")
    process_data = types.ModuleType("XPolicyLab.utils.process_data")
    robots = {
        "arx_x5": {"arm_dim": [6, 6], "ee_dim": [1, 1]},
        "franka": {"arm_dim": [7], "ee_dim": [1]},
    }
    process_data.get_robot_action_dim_info = robots.__getitem__
    utils.process_data = process_data
    package.utils = utils
    monkeypatch.setitem(sys.modules, "XPolicyLab", package)
    monkeypatch.setitem(sys.modules, "XPolicyLab.model_template", template)
    monkeypatch.setitem(sys.modules, "XPolicyLab.utils", utils)
    monkeypatch.setitem(sys.modules, "XPolicyLab.utils.process_data", process_data)


def _import_slim(monkeypatch: pytest.MonkeyPatch):
    _ensure_policy_path()
    _stub_xpolicylab(monkeypatch)
    for name in list(sys.modules):
        if name == "policy" or name.startswith("policy.slim"):
            del sys.modules[name]
    return importlib.import_module("policy.slim.model"), importlib.import_module("policy.slim.deploy")


def _fake_obs() -> dict[str, Any]:
    return {
        "state": {
            "left_arm_joint_state": [0.1] * 6,
            "left_ee_joint_state": [0.5],
            "right_arm_joint_state": [0.2] * 6,
            "right_ee_joint_state": [0.6],
        },
        "additional_info": {},
    }


# -- package contract -------------------------------------------------------


def test_slim_package_files_and_manifest():
    assert SLIM_DIR.is_dir()
    for name in (
        "model.py",
        "deploy.py",
        "deploy.yml",
        "manifest.json",
        "launch.json",
        "setup_eval_policy_server.sh",
        "setup_eval_env_client.sh",
        "README.md",
    ):
        assert (SLIM_DIR / name).is_file(), name

    manifest = json.loads((SLIM_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["policy_name"] == "slim"
    assert manifest["interface_name"] == "xpolicylab.robodojo"
    assert manifest["entrypoint"] == "model:Model"
    assert manifest["eval_batch"] is False

    cfg = yaml.safe_load((SLIM_DIR / "deploy.yml").read_text(encoding="utf-8"))
    assert cfg["policy_name"] == "slim"
    assert cfg["action_type"] == "joint"
    assert cfg["eval_batch"] is False
    assert cfg["robot"] == "robodojo_xpl_rgb"
    assert cfg["max_controls"] == 20


# -- Model / deploy ---------------------------------------------------------


def test_slim_debug_mode_holds_joints(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    model_mod, _ = _import_slim(monkeypatch)
    model = model_mod.Model(
        {
            "action_type": "joint",
            "env_cfg_type": "arx_x5",
            "max_controls": 20,
            "poll_s": 0.05,
        }
    )
    model.reset()
    model.update_obs(_fake_obs())
    actions = model.get_action()
    assert len(actions) == 1
    assert actions[0]["left_arm_joint_state"] == [0.1] * 6
    assert actions[0]["right_ee_joint_state"] == [0.6]
    assert model.on_trial_end({"success": True}) is True


def test_slim_rejects_non_joint_action_type(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("EVAL_ENV_TYPE", raising=False)
    model_mod, _ = _import_slim(monkeypatch)
    with pytest.raises(ValueError, match="joint"):
        model_mod.Model({"action_type": "ee", "env_cfg_type": "arx_x5"})


def test_slim_rejects_wrong_embodiment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("EVAL_ENV_TYPE", raising=False)
    model_mod, _ = _import_slim(monkeypatch)
    with pytest.raises(ValueError, match="arx_x5"):
        model_mod.Model({"action_type": "joint", "env_cfg_type": "franka"})


def test_slim_batch_apis_are_disabled(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    model_mod, _ = _import_slim(monkeypatch)
    model = model_mod.Model({"action_type": "joint"})
    with pytest.raises(NotImplementedError):
        model.update_obs_batch([])
    with pytest.raises(NotImplementedError):
        model.get_action_batch()


def test_slim_deploy_waiting_helpers(monkeypatch: pytest.MonkeyPatch):
    _, deploy = _import_slim(monkeypatch)
    assert deploy._waiting([{"robodojo": "wait"}])
    assert not deploy._waiting([])
    assert not deploy._waiting([{"a": 1}])

    class Env:
        take_action_cnt = [4]
        step_lim = 150
        task_name = "stack_bowls"
        eval_seed = 1
        env_seeds = [9]

    info = deploy._status(Env())
    assert info["step"] == 4
    assert info["step_limit"] == 150
    assert info["layout"] == 9


def test_slim_play_passes_max_controls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """slim's distinguishing feature: max_controls is forwarded into play_episode."""

    monkeypatch.delenv("EVAL_ENV_TYPE", raising=False)
    model_mod, _ = _import_slim(monkeypatch)
    captured: dict[str, Any] = {}

    def fake_play(cell, out_dir, **kwargs):  # noqa: ANN001
        captured["task"] = cell.task
        captured["max_controls"] = kwargs.get("max_controls")
        captured["robot"] = kwargs.get("robot")
        captured["out_dir"] = Path(out_dir)
        return {
            "status": "completed",
            "environment_success": False,
            "task": cell.task,
            "robot": kwargs.get("robot"),
        }

    monkeypatch.setattr("robodojo.play.play_episode", fake_play)
    model = model_mod.Model(
        {
            "action_type": "joint",
            "env_cfg_type": "arx_x5",
            "task_name": "stack_blocks",
            "result_dir": str(tmp_path),
            "model": "dummy-model",
            "poll_s": 0.05,
            "wrap_up_s": 1.0,
            "robot": "robodojo_xpl_rgb",
            "max_controls": 20,
        }
    )
    model._play(
        model.bridge,
        {"task_name": "stack_blocks", "layout": 1, "eval_seed": 0},
        "robodojo_xpl_rgb",
    )
    assert captured["task"] == "stack_blocks"
    assert captured["max_controls"] == 20
    assert captured["robot"] == "robodojo_xpl_rgb"
    assert captured["out_dir"].is_dir()


def test_slim_play_allows_disabled_max_controls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("EVAL_ENV_TYPE", raising=False)
    model_mod, _ = _import_slim(monkeypatch)
    captured: dict[str, Any] = {}

    def fake_play(cell, out_dir, **kwargs):  # noqa: ANN001,ARG001
        captured["max_controls"] = kwargs.get("max_controls")
        return {"status": "completed", "environment_success": False, "task": cell.task}

    monkeypatch.setattr("robodojo.play.play_episode", fake_play)
    model = model_mod.Model(
        {
            "action_type": "joint",
            "env_cfg_type": "arx_x5",
            "task_name": "stack_blocks",
            "result_dir": str(tmp_path),
            "model": "dummy-model",
            "max_controls": None,
        }
    )
    model._play(model.bridge, {"task_name": "stack_blocks", "layout": 0}, "robodojo_xpl_rgb")
    assert captured["max_controls"] is None


def test_slim_eval_batch_guard(monkeypatch: pytest.MonkeyPatch):
    _, deploy = _import_slim(monkeypatch)

    class MultiEnv:
        num_envs = 2

    with pytest.raises(RuntimeError, match="one conversation"):
        deploy.eval_one_episode_batch(MultiEnv(), model_client=None)
