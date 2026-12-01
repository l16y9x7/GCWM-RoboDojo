"""Archive the original end-of-command state once per task run and command."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from uuid import NAMESPACE_URL, uuid5
from zipfile import ZipFile

from .command_history import boundaries
from .store import archive_path


class CommandArchive:
    @staticmethod
    def configured_root(store):
        videos = os.getenv("VIDEO_STORAGE_DIR")
        return os.getenv("COMMAND_SNAPSHOT_STORAGE_DIR") or (
            Path(videos).parent if videos else store.root.parent) / "command_snapshots"

    def __init__(self, root, store):
        self.root = archive_path(root)
        self.store = store
        self.lock = RLock()
        self.entries = {}
        self.aliases = {}
        for index in self.root.glob("*/*/*/index.json"):
            self._index(index.parent, json.loads(index.read_bytes()))

    def _index(self, directory, rows):
        for row in rows:
            file = directory / f"command_{row['cell']:04d}.json"
            if any(key not in row for key in ("seed", "layout", "modes")):
                snapshot = json.loads(file.read_bytes())
                row.update(seed=snapshot["state"].get("seed"), layout=snapshot["state"].get("layout"),
                           modes=snapshot["outcome"].get("modes", []))
            self.entries[row["job"]] = (file, row)
            for alias in row.get("aliases", []):
                self.aliases[alias] = row["job"]

    def entry(self, job):
        with self.lock:
            entry = self.entries.get(self.aliases.get(job, job))
            return entry if entry and entry[0].is_file() else None

    def history(self):
        with self.lock:
            return [row for path, row in self.entries.values() if path.is_file()]

    @staticmethod
    def _write(path, value):
        with NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with tmp.open("w", encoding="utf8") as stream:
                json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    def _save(self, batch, run, state, outcome, source, aliases=()):
        task = self.store._component(state["task"], "task")
        run = self.store._component(run, "run")
        command = state["command"]
        cell = command["cell"]
        if type(cell) != int or cell < 1 or command["end_step"] != state["action_step"]:
            raise ValueError("无效的指令结束步")
        job = uuid5(NAMESPACE_URL, f"robodojo/{batch}/{run}/{cell}").hex
        directory = self.root / self.store._task_group(task) / task / run
        with self.lock:
            existing = self.entry(job)
            if existing and (existing[1]["source"] == "capture" or source == "legacy"):
                return
            directory.mkdir(parents=True, exist_ok=True)
            index = directory / "index.json"
            rows = json.loads(index.read_bytes()) if index.exists() else []
            if any(row["batch"] != batch for row in rows):
                raise ValueError("运行编号与已归档批次冲突")
            row = dict(batch=batch, run=run, task=task, job=job, cell=cell, command=command,
                       source=source, seed=state.get("seed"), layout=state.get("layout"),
                       modes=outcome.get("modes", []), status="completed",
                       aliases=list(aliases or (existing[1]["aliases"] if existing else [])))
            self._write(directory / f"command_{cell:04d}.json", dict(state=state, outcome={**outcome,"job":job}))
            rows = [item for item in rows if item["cell"] != cell] + [row]
            self._write(index, sorted(rows, key=lambda r:r["cell"]))
            self._index(directory, [row])

    def import_frames(self, path):
        batch, run = path.parent.parent.parent.name, path.parent.name
        result = self.store.get(batch, run)
        def artifact(name):
            file, _ = self.store.artifact_path(batch, run, name)
            return json.loads(file.read_bytes())
        trace = artifact("actions.json")
        commands = boundaries(trace, artifact("tool_turns.json"), result)
        with ZipFile(path) as frames:
            identity = json.loads(frames.read("identity.json"))
            for name in ("task", "simulation_run_id", "seed", "layout", "layout_sha256", "config_name"):
                if identity[name] != trace[name]:
                    raise ValueError("物理状态和动作记录的运行标识不一致")
            for command in commands:
                end = command["end_step"]
                member = frames.getinfo(f"{end}.json")
                if member.file_size > 96 * 1024**2:
                    raise ValueError("指令快照超过恢复服务大小限制")
                frame = json.loads(frames.read(member))
                images = frame.pop("images")
                if not images or not frame["robots"] or frame.pop("action_step") != end:
                    raise ValueError("指令结束状态缺失")
                state = dict(**frame, **{k:v for k,v in identity.items() if k != "schema"},
                             schema="post-command-v2", command=command, action_step=end,
                             actions=trace["actions"][:end])
                physical = all(obj["kind"] in ("Rigid", "Geometry") or
                               (obj["kind"] == "Fluid" and obj.get("particle_velocities_local"))
                               for obj in frame["objects"].values())
                outcome = dict(status="completed", report=dict(method="capture", action_step=end,
                               physics_step=frame["physics_step"]), images=images,
                               modes=["physical","replay"] if physical else ["replay"])
                self._save(batch, run, state, outcome, "capture")
