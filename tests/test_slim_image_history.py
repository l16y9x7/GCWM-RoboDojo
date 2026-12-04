"""The real Slim wrapper forwards camera identities and its configured history policy."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

PACKAGE = Path(__file__).resolve().parents[1] / "robodojo_env/XPolicyLab/policy/SlimRoboHarness"


def _load_play(monkeypatch):
    # Load the actual package modules without starting the XPolicyLab model/server.
    name = "_slim_image_history_policy"
    package = ModuleType(name)
    package.__path__ = [str(PACKAGE)]
    monkeypatch.setitem(sys.modules, name, package)
    for child in ("harness", "play"):
        spec = importlib.util.spec_from_file_location(f"{name}.{child}", PACKAGE / f"{child}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("cameras", [
    ("cam_right_wrist", "cam_head", "cam_left_wrist"),
    ("cam_head", "cam_right_wrist"),
])
def test_slim_play_forwards_task_card_camera_order_and_history_option(
    monkeypatch, tmp_path, cameras,
):
    play = _load_play(monkeypatch)
    monkeypatch.chdir(tmp_path)
    for name in tuple(sys.modules):
        if name in {"harness", "primitives"} or name.startswith(("harness.", "primitives.")):
            # Restore any previously imported episode modules when this test finishes.
            monkeypatch.delitem(sys.modules, name)
    # Filenames deliberately carry no camera identity; the card mapping is authoritative.
    images = {camera: str(tmp_path / f"view_{index}.png")
              for index, camera in enumerate(cameras)}
    card = SimpleNamespace(task_language="stack the bowls", images=images)
    backend = SimpleNamespace(solved=lambda: True, env_steps=lambda: 0, episode_over=lambda: False)
    host_toolkit = SimpleNamespace(
        close=lambda: None, configure_gripper_feedback=lambda **_kwargs: None,
        configure_motion_safety=lambda **kwargs: kwargs,
    )
    host = SimpleNamespace(
        boot=lambda *_args, **_kwargs: (host_toolkit, []),
        make_backend=lambda _toolkit: backend,
        dump_card=lambda *_args: card,
    )
    adapter = SimpleNamespace(
        name="robodojo_xpl_rgb", host_module=lambda: host,
        robot_cls=lambda *_args, **_kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(play, "get_adapter", lambda _name: adapter)
    monkeypatch.setattr(play, "build_prompt", lambda *_args, **_kwargs: "test robot contract")
    captured = []

    def run_agent(_prompt, image_paths, _toolkit, **options):
        captured.append((list(image_paths), options))
        return {"status": "completed", "returncode": 0, "errors": [], "tool_calls": {}}

    monkeypatch.setattr(play, "run_openai_agent", run_agent)
    config = yaml.safe_load((PACKAGE / "deploy.yml").read_text(encoding="utf-8"))
    cell = SimpleNamespace(suite="test", task="stack_bowls", seed=0,
                           cuda_device=0, max_episode_steps=100)
    result = play.play_episode(
        cell, tmp_path / "run", model="test", base_url="http://provider.test/v1",
        openai_options=config["openai_options"],
    )

    assert result["error"] is None
    assert result["status"] == "completed"
    assert len(captured) == 1
    image_paths, options = captured[0]
    paired_images = list(zip(options["initial_image_cameras"], image_paths, strict=True))
    assert paired_images == list(images.items())
    assert options["history_image_cameras"] == ["cam_head"]
    assert options["max_context_images"] == 40
