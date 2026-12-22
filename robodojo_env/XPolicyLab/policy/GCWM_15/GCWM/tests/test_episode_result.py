"""The client verdict must outlive the diagnostic archive, even on terminal errors."""

import json
from pathlib import Path

import pytest

from GCWM import play
from GCWM.hosts.robodojo_cell import Cell

from .test_scene_play import _Loopback


def _read(directory):
    return json.loads((directory / "result.json").read_text(encoding="utf-8"))


def _run(directory, monkeypatch, *, verdict=None, status="completed", fault=False, detail=None, reads=None):
    bridge = _Loopback()

    def agent(prompt, images, tools, **kwargs):
        if reads:
            tools.execute_tool("python", {"code": f"for _ in range({reads}): robo.state()"})
        else:
            tools.robo.state()
        if verdict == "reset":
            bridge.abandon()
        elif verdict is not None:
            bridge.episode_end(verdict)
        if fault:
            raise RuntimeError("agent error")
        return dict(status=status, returncode=0, detail=detail)

    monkeypatch.setattr(play, "run_openai_agent", agent)
    return play.play_episode(
        Cell(suite="arx_x5", task="local", seed=0), directory, model="offline", base_url="offline",
        boot_options={"env_only": True, "bridge": bridge}, openai_options={"lite_mode": True},
    )


@pytest.mark.parametrize("success", [False, True])
def test_first_record_precedes_archive_and_archive_failure_is_not_a_verdict(tmp_path, monkeypatch, success):
    early = []

    def archive(self, path):
        early.append(_read(tmp_path))
        raise OSError("cannot archive calls")

    monkeypatch.setattr(play.Ledger, "write_jsonl", archive)
    result = _run(tmp_path, monkeypatch, verdict={"success": success, "executed_action_steps": 47})
    final = _read(tmp_path)
    assert len(early) == 1 and early[0]["archive_status"] == "pending"
    for record in [early[0], result, final]:
        assert record["status"] == "completed" and record["error"] is None
        assert record["environment_success"] is success and record["env_steps_total"] == 47
        assert record["calls"] == record["call_records"] == 1
    assert final["archive_errors"] == {"calls.jsonl": "OSError: cannot archive calls"}
    assert "generation" in final and "archive_status" not in final
    assert (tmp_path / "scene_memory.json").is_file() and (tmp_path / "preview_history.json").is_file()


@pytest.mark.parametrize(("verdict", "status", "expected", "success"), [
    ("reset", "completed", "cancelled", None),
    ("reset", "timeout", "timeout", None),
    ({"success": False, "cancelled": True}, "completed", "cancelled", None),
    ({"success": False}, "completed", "completed", False),
    ({"success": True}, "timeout", "timeout", True),
    ({}, "completed", "completed", None),
    (None, "completed", "completed", False),  # Loopback supplies trial_end on conclude
])
def test_reset_timeout_and_real_verdict_are_separate(tmp_path, monkeypatch, verdict, status, expected, success):
    result = _run(tmp_path, monkeypatch, verdict=verdict, status=status)
    for record in [result, _read(tmp_path)]:
        assert record["status"] == expected and record["environment_success"] is success
        assert record["error"] is None and "archive_errors" not in record
        if expected == "timeout":
            assert record["reason"] == "timeout"


@pytest.mark.parametrize("verdict", [None, {"success": True, "executed_action_steps": 12}])
def test_policy_failure_keeps_received_verdict_without_inventing_one(tmp_path, monkeypatch, verdict):
    _run(tmp_path, monkeypatch, fault=True, verdict=verdict)
    record = _read(tmp_path)
    assert record["status"] == "error"
    assert record["error"] == {"type": "RuntimeError", "message": "agent error"}
    assert record["environment_success"] is (None if verdict is None else True)
    if verdict:
        assert record["env_steps_total"] == 12


def test_unserializable_generation_preserves_terminal_json(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, verdict={"success": True}, detail=object())
    record = _read(tmp_path)
    assert record["environment_success"] is True and record["status"] == "completed"
    assert record["archive_status"] == "partial" and "result.json" in record["archive_errors"]
    assert not list(tmp_path.glob(".result.json.*.tmp"))


def test_result_counts_calls_separately_from_compacted_records(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, reads=6)
    rows = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text("utf-8").splitlines()]
    result = _read(tmp_path)
    assert result["calls"] == sum(row.get("count", 1) for row in rows) >= 6
    assert result["call_records"] == len(rows) < result["calls"]
    assert result["tool_turns"] == 1 and result["env_steps"] == 0


def test_failed_atomic_update_does_not_truncate_the_first_record(tmp_path, monkeypatch):
    original = Path.replace

    def replace(src, dst):
        if dst == tmp_path / "result.json" and dst.exists():
            raise PermissionError("reader holds the file")
        return original(src, dst)

    monkeypatch.setattr(Path, "replace", replace)
    result = _run(tmp_path, monkeypatch, verdict={"success": True})
    assert "result.json" in result["archive_errors"]
    record = _read(tmp_path)
    assert record["archive_status"] == "pending" and record["environment_success"] is True
    assert not list(tmp_path.glob(".result.json.*.tmp"))


def test_persistent_write_error_without_any_terminal_record_surfaces(tmp_path, monkeypatch):
    def full(*args):
        raise OSError("storage unavailable")

    monkeypatch.setattr(play, "_atomic_result", full)
    with pytest.raises(OSError, match="storage unavailable"):
        _run(tmp_path, monkeypatch, verdict={"success": True})
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("cancel", [True, False])
def test_bridge_verdict_visible_before_model_returns(tmp_path, monkeypatch, cancel):
    bridge = _Loopback()
    early = []

    def late(_url, body, timeout):
        if cancel:
            bridge.abandon()
        else:
            bridge.episode_end({"success": True, "executed_action_steps": 17})
        early.append(_read(tmp_path))
        fn = dict(name="finish", arguments=json.dumps({"status":"success"}))
        return 200, {"choices": [{"message": {"tool_calls": [{"id": "late", "function": fn}]}}],
                     "usage": {"prompt_tokens": 17, "completion_tokens": 4}}

    original = Path.write_text

    def fault(path, *args, **kwargs):
        if path == tmp_path / "messages.json":
            raise OSError("archive full")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fault)
    result = play.play_episode(
        Cell(suite="arx_x5", task="local", seed=0), tmp_path, model="offline", base_url="offline",
        boot_options={"env_only": True, "bridge": bridge},
        openai_options={"lite_mode": True, "transport": late, "retries": 0},
    )
    assert len(early) == 1 and early[0]["archive_status"] == "pending"
    assert result["tool_turns"] == 0 and not bridge.actions
    assert result["generation"]["input_tokens"] == 17
    assert result["archive_errors"] == {"messages.json": "OSError: archive full"}
    for record in (early[0], result, _read(tmp_path)):
        assert record["environment_success"] is (None if cancel else True)
        assert record["status"] == ("cancelled" if cancel else "completed")
        if not cancel:
            assert record["env_steps_total"] == 17
    bridge.abandon()
    assert "generation" in _read(tmp_path)
