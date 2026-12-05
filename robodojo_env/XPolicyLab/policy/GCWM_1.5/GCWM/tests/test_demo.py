"""Public reference lookup and frame selection without a simulator or model."""
import json
import subprocess

import pytest

from GCWM.demo_reader import OVERVIEW_FRAMES, evenly_spaced, gripper_events
from GCWM.demonstrations import Demonstrations, task_for_episode


def test_task_routing_ignores_placeholder_and_layout():
    assert task_for_episode({}, "single") == "single"
    assert task_for_episode({"batch_id": "b"}, "placeholder") is None
    assert task_for_episode(dict(item_id="i", log_task_name="actual", layout_id=7), "placeholder") == "actual"


def test_overview_spans_whole_clip_evenly_without_repeating_short_clips():
    selected = evenly_spaced(0, 549, OVERVIEW_FRAMES)
    assert len(selected) == 16 and selected[0] == 0 and selected[-1] == 549
    assert {b - a for a, b in zip(selected, selected[1:])} == {36, 37}
    assert evenly_spaced(0, 2, OVERVIEW_FRAMES) == [0, 1, 2]
    assert evenly_spaced(12, 12, 6) == [12]


def test_events_use_both_full_traces_including_changes_between_samples():
    gaps = [[1, 1]] * 15 + [[.48, 1]] * 25 + [[.48, 0]] * 15 + [[1, 0]] * 30
    assert gripper_events(gaps) == {"left": "close 15, open 55", "right": "close 40"}
    assert gripper_events([[1, 1], [.99, .98]])["left"] == "none detected"


def test_range_resolves_to_bounded_detail_frames(tmp_path, monkeypatch):
    requests = []

    def reader(args, **kwargs):
        requests.append(json.loads(kwargs["input"]))
        return subprocess.CompletedProcess(args, 0, stdout=b'{"available": false}')

    monkeypatch.setattr(subprocess, "run", reader)
    source = Demonstrations(tmp_path, "task")
    source.query(example=2, start=30, end=60)
    source.query(start=3, end=5, count=8)
    assert requests == [["task", 2, [30, 36, 42, 48, 54, 60]], ["task", 1, [3, 4, 5]]]
    for bad in (dict(start=2), dict(start=4, end=3), dict(start=-1, end=5), dict(count=4),
                dict(start=0, end=5, count=9), dict(start=0, end=5, count=True),
                dict(start=0, end=5, frames=[2])):
        with pytest.raises(ValueError):
            source.query(**bad)
    assert len(requests) == 2


def test_demo_limits_and_missing_data(tmp_path, monkeypatch):
    source = Demonstrations(None, "task")
    assert source.query(1, None)[0]["available"] is False
    for example, frames in [(0, None), (True, None), (1, []), (1, [True]), (1, [-1]),
                            (1, list(range(9))), (1, "file")]:
        with pytest.raises(ValueError):
            source.query(example, frames)

    def broken(*args, **kwargs):
        raise subprocess.TimeoutExpired("private path", 25)

    monkeypatch.setattr(subprocess, "run", broken)
    result, images = Demonstrations(tmp_path, "task").query(1, None)
    assert not result["available"] and not images and "private path" not in str(result)


def test_seek_stays_in_selected_episode(tmp_path, monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=b"frame")

    monkeypatch.setattr(subprocess, "run", run)
    source = Demonstrations(tmp_path, "task")
    clip = ["video.mp4", 10., 12.]
    assert source._frame(clip, 25) == b"frame"
    assert float(calls[0][calls[0].index("-ss") + 1]) == 11.
    with pytest.raises(ValueError):
        source._frame(clip, 50)
    assert len(calls) == 1
