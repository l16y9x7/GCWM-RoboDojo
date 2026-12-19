"""Bounded-memory episode artifacts; raw frames remain if video encoding fails."""
from __future__ import annotations
import hashlib
import io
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
        self._encoded = {}

    def _publish(self, name, rows):
        """Atomically refresh the live JSON array without re-encoding its immutable prefix."""
        # Each table is append-only, except the last action changes from started
        # to executed. Keep complete snapshots available even on an abrupt exit.
        encoded = self._encoded.setdefault(name, [])
        if len(encoded) == len(rows) and rows:
            encoded.pop()
        for row in rows[len(encoded):]:
            encoded.append(json.dumps(jsonable(row), ensure_ascii=False, allow_nan=False,
                                      separators=(",", ":")).encode("utf-8"))
        path = self.output / name
        temp = path.with_name(name + ".tmp")
        with temp.open("wb") as stream:
            stream.write(b"[")
            stream.write(b",\n".join(encoded))
            stream.write(b"]\n")
        temp.replace(path)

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
            buffer = io.BytesIO()
            Image.fromarray(rgb).save(buffer, format="JPEG", quality=90)
            jpeg = buffer.getvalue()
            frame_path.write_bytes(jpeg)
            self.frames.append({"step": step, "camera": camera, "file": frame_path.relative_to(self.output).as_posix(),
                                "sha256": hashlib.sha256(jpeg).hexdigest(), "shape": list(rgb.shape)})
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
        self._publish("frames_manifest.json", self.frames)

    def begin_action(self, action, step, physics_time):
        self.actions.append({"step": step, "action": jsonable(action), "status": "started",
                             "physics_start_seconds": physics_time})
        self._publish("actions.json", self.actions)

    def finish_action(self, diagnostic, physics_time):
        self.actions[-1].update(status="executed", physics_end_seconds=physics_time)
        self.diagnostics.append({"step": self.actions[-1]["step"], **jsonable(diagnostic)})
        self._publish("actions.json", self.actions)
        self._publish("diagnostics.json", self.diagnostics)

    def close(self):
        for camera, writer in self.writers.items():
            try:
                writer.close(announce=False)
                self.videos[camera] = Path(writer.out_path).name
            except Exception as exc:
                self.video_errors[camera] = str(exc)
        self.writers.clear()
        self._encoded.clear()
        save_json(self.output / "actions.json", self.actions)
        save_json(self.output / "diagnostics.json", self.diagnostics)
        save_json(self.output / "frames_manifest.json", self.frames)
        return {"videos": self.videos, "video_errors": self.video_errors,
                "frames_manifest": "frames_manifest.json", "actions": "actions.json",
                "diagnostics": "diagnostics.json"}
