"""Three synchronized MP4 streams plus the platform's action/diagnostic arrays."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess

from custom_benchmark.simulation.recording import jsonable, save_json

VIEWS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class StreamRecorder:
    """Stream directly to H.264 and keep a small journal until the episode is closed.

    The result service publishes videos, not a second copy of every frame as JPEG.
    Record the frame index and pre-encoding RGB digest without writing thousands of
    small image files or rewriting growing trace arrays at each control tick.
    """

    def __init__(self, output, fps=25):
        self.output = Path(output)
        self.fps = fps
        self.actions, self.frames, self.diagnostics = [], [], []
        self.encoders, self.video_errors, self.videos = {}, {}, {}
        self.journal = self.output / "control.jsonl"

    def _append(self, event, **entry):
        with self.journal.open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(event=event, **entry), allow_nan=False) + "\n")

    def _encoder(self, camera):
        path = self.output / (camera + ".tmp.mp4")
        return subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-filter_threads",
                "1",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "640x480",
                "-framerate",
                str(self.fps),
                "-i",
                "pipe:0",
                "-an",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "2",
                "-crf",
                "21",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def capture(self, observation, step):
        import numpy as np

        for camera in VIEWS:
            rgb = np.asarray(observation["vision"][camera]["color"])
            if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
                raise ValueError("Invalid X5 frame: " + camera)
            data = rgb.tobytes()
            if camera in self.video_errors:
                continue
            try:
                if camera not in self.encoders:
                    self.encoders[camera] = self._encoder(camera)
                self.encoders[camera].stdin.write(data)
                self.frames.append(
                    dict(
                        camera=camera,
                        step=step,
                        video=camera + ".mp4",
                        frame_index=step,
                        rgb_sha256=sha256(data).hexdigest(),
                        shape=list(rgb.shape),
                    )
                )
            except OSError as exc:
                self.video_errors[camera] = str(exc)

    def begin_action(self, action, step, physics_time):
        entry = dict(
            step=step, action=jsonable(action), status="started", physics_start_seconds=physics_time
        )
        self._append("control", **entry)
        self.actions.append(entry)

    def finish_action(self, diagnostic, physics_time):
        current = self.actions[-1]
        current.update(status="executed", physics_end_seconds=physics_time)
        record = dict(step=current["step"], **jsonable(diagnostic))
        self._append("applied", diagnostic=record, physics_end_seconds=physics_time)
        self.diagnostics.append(record)

    def close(self):
        for camera, process in self.encoders.items():
            try:
                try:
                    process.stdin.close()
                finally:
                    if process.wait(timeout=60):
                        raise RuntimeError("Video encoder failed")
                if camera not in self.video_errors:
                    name = camera + ".mp4"
                    (self.output / (camera + ".tmp.mp4")).replace(self.output / name)
                    self.videos[camera] = name
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                self.video_errors[camera] = str(exc)
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)
        self.encoders.clear()
        save_json(self.output / "actions.json", self.actions)
        save_json(self.output / "diagnostics.json", self.diagnostics)
        save_json(
            self.output / "frames_manifest.json",
            [f for f in self.frames if f["camera"] in self.videos],
        )
        return dict(
            videos=self.videos,
            video_errors=self.video_errors,
            frames_manifest="frames_manifest.json",
            actions="actions.json",
            diagnostics="diagnostics.json",
        )
