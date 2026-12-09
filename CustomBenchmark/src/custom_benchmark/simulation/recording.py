"""Bounded-memory episode artifacts; raw frames remain if video encoding fails."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


class EpisodeRecorder:
    def __init__(self, output, video=True, fps=25):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.video, self.fps = video, fps
        self.actions, self.frames, self.diagnostics = [], [], []
        self.writers, self.video_errors, self.videos = {}, {}, {}

    def capture(self, observation, step, *, preview_seconds=0):
        import numpy as np
        from PIL import Image
        for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            rgb = np.asarray(observation["vision"][camera]["color"])
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f"Invalid RGB image for {camera}: {rgb.shape}/{rgb.dtype}")
            filename = "opening_preview.jpg" if preview_seconds else f"{step:06d}.jpg"
            frame_path = self.output / "frames" / camera / filename
            frame_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(frame_path, quality=90)
            self.frames.append({"step": step, "camera": camera, "file": frame_path.relative_to(self.output).as_posix(),
                                "sha256": hashlib.sha256(frame_path.read_bytes()).hexdigest(), "shape": list(rgb.shape)})
            if self.video and camera not in self.video_errors:
                try:
                    if camera not in self.writers:
                        from utils.save_file import VideoStreamWriter
                        path = self.output / f"{camera}.mp4"
                        self.writers[camera] = VideoStreamWriter(str(path), *rgb.shape, fps=self.fps)
                    for _ in range(max(1, round(preview_seconds * self.fps))):
                        self.writers[camera].append(rgb)
                except Exception as exc:
                    self.video_errors[camera] = str(exc)
                    writer = self.writers.pop(camera, None)
                    if writer is not None:
                        writer.abort()
        save_json(self.output / "frames_manifest.json", self.frames)

    def begin_action(self, action, step, physics_time):
        self.actions.append({"step": step, "action": jsonable(action), "status": "started",
                             "physics_start_seconds": physics_time})
        save_json(self.output / "actions.json", self.actions)

    def finish_action(self, diagnostic, physics_time):
        self.actions[-1].update(status="executed", physics_end_seconds=physics_time)
        self.diagnostics.append({"step": self.actions[-1]["step"], **jsonable(diagnostic)})
        save_json(self.output / "actions.json", self.actions)
        save_json(self.output / "diagnostics.json", self.diagnostics)

    def close(self):
        for camera, writer in self.writers.items():
            try:
                writer.close(announce=False)
                self.videos[camera] = Path(writer.out_path).name
            except Exception as exc:
                self.video_errors[camera] = str(exc)
        self.writers.clear()
        save_json(self.output / "actions.json", self.actions)
        save_json(self.output / "diagnostics.json", self.diagnostics)
        save_json(self.output / "frames_manifest.json", self.frames)
        return {"videos": self.videos, "video_errors": self.video_errors,
                "frames_manifest": "frames_manifest.json", "actions": "actions.json",
                "diagnostics": "diagnostics.json"}
