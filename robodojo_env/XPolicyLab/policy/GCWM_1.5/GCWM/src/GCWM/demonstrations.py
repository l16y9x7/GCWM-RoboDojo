"""Episode-local reference images from official demonstrations."""
from __future__ import annotations

import json
from copy import deepcopy
import logging
import os
from pathlib import Path
import subprocess
import sys

from . import demo_reader, views


def opening_overview(source) -> tuple[str, bytes] | None:
    """Read example 1 once before planning, outside the live observation ledger."""
    if source is None:
        return None
    try:
        info, images = source.query()
        if info.get("available") and images:
            name, _, sheet = images[0]
            if sheet:
                return name, sheet
    except Exception as exc:
        # A damaged optional recording must not abort a live episode.
        logging.getLogger(__name__).warning("Skipping opening demo (%s)", type(exc).__name__)
    return None


def task_for_episode(runtime, configured_task):
    # A console worker can serve several tasks under one placeholder launch
    # name. Only the task label routes public data. Never pass metadata to the model.
    if runtime.get("batch_id") or runtime.get("item_id"):
        return runtime.get("log_task_name")
    return configured_task


class Demonstrations:
    def __init__(self, directory, task):
        self.root = Path(directory).expanduser().resolve() if directory else None
        self.task = task
        self._last_grid = None
        self.python = os.environ.get("GCWM_DEMO_PYTHON") or sys.executable

    def _frame(self, clip, number):
        relative, start, end = clip
        path = (self.root / relative).resolve()
        # Hugging Face snapshots can use symlinks into their blob store.
        seek = start + number / 25
        if not start <= seek < end:
            raise ValueError("frame outside episode")
        return subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-ss", f"{seek:.8f}",
             "-i", str(path), "-t", f"{end-seek:.8f}", "-frames:v", "1", "-filter_threads", "1",
             "-pix_fmt", "rgb24", "-threads", "1", "-f", "image2pipe", "-c:v", "png", "-"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=12,
        ).stdout

    def query(self, example=1, frames=None, *, start=None, end=None, count=None):
        if type(example) is not int or example < 1:
            raise ValueError("example starts at 1")
        if start is not None or end is not None or count is not None:
            if frames is not None:
                raise ValueError("choose frames or a start/end range")
            if type(start) is not int or type(end) is not int or not 0 <= start <= end:
                raise ValueError("provide integer demo frames with 0 <= start <= end")
            count = 6 if count is None else count
            if type(count) is not int or not 1 <= count <= demo_reader.MAX_FRAMES:
                raise ValueError("count must be an integer from 1 to 8")
            if count == 1 and start != end:
                raise ValueError("use count >= 2 to include both endpoints or frames=[n] for one frame")
            frames = demo_reader.evenly_spaced(start, end, count)
        if frames is not None and (
            not isinstance(frames, (tuple, list)) or not 1 <= len(frames) <= demo_reader.MAX_FRAMES
            or any(type(i) is not int or i < 0 for i in frames)
        ):
            raise ValueError("frames must contain 1 to 8 nonnegative integer frame numbers")
        if not self.root or not self.root.is_dir() or not self.task:
            return {"available": False, "reason": "No reference available. Use current observations."}, []
        if frames is None and self._last_grid and self._last_grid[0] == example:
            return deepcopy(self._last_grid[1])
        try:
            proc = subprocess.run(
                [self.python, "-I", "-B", str(Path(demo_reader.__file__).resolve()), str(self.root)],
                input=json.dumps([self.task, example, frames]).encode(), capture_output=True,
                check=True, timeout=25,
            )
            info = json.loads(proc.stdout)
            if not info["available"]:
                return info, []
            clips = info.pop("clips")
            if frames is None:
                heads = (self._frame(clips["cam_head"], i) for i in info["frames"])
                sheet = views.demo_overview(heads, example, info["frames"], info["openings"],
                                            info["gripper_events"])
                result = info, [(f"official_demo_{example:03}_overview.jpg", None, sheet)]
                self._last_grid = example, deepcopy(result)
                return result
            images = []
            for number, (left, right) in zip(info["frames"], info["openings"], strict=True):
                rgb = {cam: self._frame(clip, number) for cam, clip in clips.items()}
                data = views.demo_detail(rgb, example, number, left, right)
                images.append((f"official_demo_{example:03}_frame_{number:05}.jpg", None, data))
            return info, images
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
            # Keep local paths and interpreter errors out of model messages.
            detail = getattr(exc, "stderr", None) or str(exc)
            logging.getLogger(__name__).warning("Official demo unavailable: %s", str(detail)[-400:])
            return {"available": False, "reason": "Reference could not be read. Use current observations."}, []
