"""Recorder publication and per-feedback timing. No GPU, policy server or network."""
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from custom_benchmark.simulation import episode
from custom_benchmark.simulation.protocols import PolicyResponse
from custom_benchmark.simulation.recording import EpisodeRecorder


def _obs():
    rgb = np.full((8, 12, 3), [244, 56, 12], dtype=np.uint8)
    return {"vision": {n: {"color": rgb} for n in ("cam_head", "cam_left_wrist", "cam_right_wrist")}}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_live_snapshots_are_complete_at_each_transition(tmp_path):
    recorder = EpisodeRecorder(tmp_path, video=False)
    recorder.capture(_obs(), 0)
    for step in range(1, 5):
        recorder.begin_action({"value": np.array([step])}, step, step * .04)
        started = _read(tmp_path / "actions.json")
        assert len(started) == step and started[-1]["status"] == "started"
        assert started[-1]["action"] == {"value": [step]}
        assert all(x["status"] == "executed" for x in started[:-1])
        recorder.finish_action({"score": np.float64(step), "item": "物品"}, step * .04 + .04)
        assert _read(tmp_path / "actions.json") == recorder.actions
        assert _read(tmp_path / "diagnostics.json") == recorder.diagnostics
        recorder.capture(_obs(), step)
        assert _read(tmp_path / "frames_manifest.json") == recorder.frames
    assert len(recorder.frames) == 15
    for frame in recorder.frames:
        content = (tmp_path / frame["file"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == frame["sha256"]
    original = tmp_path / "original.jpg"
    Image.fromarray(_obs()["vision"]["cam_head"]["color"]).save(original, quality=90)
    assert (tmp_path / recorder.frames[-1]["file"]).read_bytes() == original.read_bytes()
    ready = recorder.close()
    for key, rows in (("actions", recorder.actions), ("diagnostics", recorder.diagnostics),
                      ("frames_manifest", recorder.frames)):
        assert _read(tmp_path / ready[key]) == rows
    assert not list(tmp_path.glob("*.tmp"))


def test_invalid_value_cannot_corrupt_published_diagnostics(tmp_path):
    recorder = EpisodeRecorder(tmp_path, video=False)
    recorder.begin_action({}, 1, 0)
    recorder.finish_action({"score": 4}, .04)
    recorder.begin_action({}, 2, .04)
    with pytest.raises(ValueError):
        recorder.finish_action({"score": float("nan")}, .08)
    assert _read(tmp_path / "diagnostics.json") == [{"step": 1, "score": 4}]


def test_progress_timing_is_server_only_and_preserves_clock(tmp_path):
    layout = tmp_path / "Eval_Layout/CustomBenchmark/arx_x5/0/arrange_tableware_relations_0.json"
    layout.parent.mkdir(parents=True)
    layout.write_text("{}", encoding="utf-8")
    config = episode.EpisodeConfig(tmp_path, layout, tmp_path / "out", record_video=False)
    native = SimpleNamespace(actions_executed=0, observation=_obs, close=lambda: None)
    native.physics_time = lambda: native.actions_executed * 0.04
    native.diagnostics = lambda: {"success": native.actions_executed >= 2, "score": 10}

    def apply(_):
        native.actions_executed += 1
        return native.diagnostics()

    native.apply_action = apply
    shared = SimpleNamespace(proof=lambda _: {"assets_root": str(tmp_path)},
                             acquire=lambda *_: (native, 0.0))
    action = {f"{a}_{k}_joint_state": [0.] * n for a in ("left", "right")
              for k, n in (("arm", 6), ("ee", 1))}
    policy = Mock(probe_kind=None)
    policy.get_action.side_effect = [PolicyResponse("actions", [action, action])]
    result = episode.run_episode(config, policy, shared=shared)
    assert result["success"] and result["physics_time_seconds"] == .08
    events = (config.output_dir / "lifecycle.jsonl").read_text("utf-8").splitlines()
    progress = [e for e in map(json.loads, events) if e["event"] == "execution_progress"]
    assert [z["physics_time_seconds"] for z in progress] == [.04, .08]
    for z in progress:
        assert set(z["timing_ms"]) == {
            "begin_action", "apply_action", "physics_clock", "finish_action",
            "observation", "capture", "update_obs"
        }
        assert min(z["timing_ms"].values()) >= 0
    assert policy.update_obs.call_count == 3
    assert all(set(c.args[0]) == {"vision"} for c in policy.update_obs.call_args_list)
