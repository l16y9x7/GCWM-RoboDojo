"""Read a bounded selection from the pinned official LeRobot v3 release.

Runs in an optional separate Python environment with PyArrow. Only video
locations, frame numbers and observed openings leave this reader.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REVISION = "118aedd788d902d9a4e4de5f3053ebb98ce1aead"
CAMERAS = {"cam_head": "cam_high", "cam_left_wrist": "cam_left_wrist",
           "cam_right_wrist": "cam_right_wrist"}
MAX_FRAMES = 8
OVERVIEW_FRAMES = 16


def evenly_spaced(first, last, count):
    """Include both endpoints and never duplicate frames in short clips."""
    count = min(count, last - first + 1)
    if count == 1:
        return [first]
    return [first + round(i * (last - first) / (count - 1)) for i in range(count)]


def gripper_events(openings):
    """Approximate stroke times using measured changes, including partial closes."""
    events = {}
    for side, arm in enumerate(("left", "right")):
        changes = []
        previous = None
        for i in range(1, len(openings)):
            delta = openings[i][side] - openings[max(0, i - 6)][side]
            direction = "open" if delta >= .15 else "close" if delta <= -.15 else None
            if direction and direction != previous:
                changes.append(f"{direction} {i}")
            previous = direction
        events[arm] = ", ".join(changes) or "none detected"
    return events


def read(root, task, example, frames):
    import pyarrow.parquet as pq

    manifest = json.loads((root / "source-manifest.json").read_bytes())
    info = json.loads((root / "meta/info.json").read_bytes())
    if (manifest.get("repo"), manifest.get("subtree"), manifest.get("revision"), info.get("fps")) != (
        "RoboDojo-Benchmark/RoboDojo", "data/RoboDojo_ee_lerobot_v30_video", REVISION, 25
    ):
        raise ValueError("unexpected demonstration release")
    index = json.loads((root / "task_index.json").read_bytes())
    task_id = index.get(task, index.get(task.removesuffix("_random")))
    if type(task_id) is not int:
        return {"available": False, "reason": "No official demonstration mapped for this task."}

    def rows(path, columns):
        return pq.ParquetFile(path).read(columns=columns, use_threads=False).to_pylist()

    # Resolve the official episode list by its dataset label, independently of
    # evaluation layout, seed, score and all previous policy calls.
    tasks = rows(root / "meta/tasks.parquet", ["task_index", "__index_level_0__"])
    label, = [r["__index_level_0__"] for r in tasks if r["task_index"] == task_id]
    cols = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index"]
    cameras = {"cam_head": CAMERAS["cam_head"]} if frames is None else CAMERAS
    for cam in cameras.values():
        cols.extend(f"videos/observation.images.{cam}/{key}"
                    for key in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"))
    episodes = [r for path in sorted((root / "meta/episodes").glob("*/*.parquet"))
                for r in rows(path, cols) if label in r["tasks"]]
    episodes.sort(key=lambda r: r["episode_index"])
    if not 1 <= example <= len(episodes):
        return {"available": False, "examples": len(episodes), "reason": "Example outside this collection."}
    row = episodes[example - 1]
    episode, length = row["episode_index"], row["length"]
    if frames is not None and any(i < 0 or i >= length for i in frames):
        return {"available": False, "reason": f"Choose frames 0 through {length - 1}."}
    path = root / f"data/chunk-{row['data/chunk_index']:03}/file-{row['data/file_index']:03}.parquet"
    table = pq.read_table(path, columns=["task_index", "frame_index", "observation.state"],
                          filters=[("episode_index", "=", episode)], use_threads=False)
    if (not length or len(table) != length or set(table["task_index"].to_pylist()) != {task_id}
            or table["frame_index"].to_pylist() != list(range(length))):
        raise ValueError("inconsistent episode")
    openings = []
    for state in table["observation.state"].to_pylist():
        if len(state) != 16 or not all(math.isfinite(state[i]) for i in (7, 15)):
            raise ValueError("invalid gripper state")
        openings.append([round(min(1., max(0., state[i])), 4) for i in (7, 15)])
    selected = evenly_spaced(0, length - 1, OVERVIEW_FRAMES) if frames is None else sorted(set(frames))
    clips = {}
    for camera, cam in cameras.items():
        prefix = f"videos/observation.images.{cam}/"
        chunk, file = row[prefix + "chunk_index"], row[prefix + "file_index"]
        start, end = row[prefix + "from_timestamp"], row[prefix + "to_timestamp"]
        if start < 0 or round((end - start) * 25) != length:
            raise ValueError("inconsistent video bounds")
        clips[camera] = [f"{prefix}chunk-{chunk:03}/file-{file:03}.mp4", start, end]
    result = dict(available=True, revision=REVISION, episode=episode, example=example,
                  examples=len(episodes), length=length, frames=selected,
                  openings=[openings[i] for i in selected], clips=clips)
    if frames is None:
        result["gripper_events"] = gripper_events(openings)
    return result


if __name__ == "__main__":
    print(json.dumps(read(Path(sys.argv[1]), *json.load(sys.stdin))))
