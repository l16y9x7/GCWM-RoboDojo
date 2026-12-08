"""Load declarative task metadata without importing a simulator or task code."""
from __future__ import annotations

import json
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_manifest(path: str | Path | None = None) -> dict:
    source = Path(path) if path else project_root() / "manifest.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported benchmark manifest schema")
    for key in ("benchmark_id", "benchmark_version"):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            raise ValueError(f"Missing {key}")
    names = set()
    for task in manifest["tasks"]:
        name = task["task_id"]
        if name in names or not name.replace("_", "").isalnum():
            raise ValueError(f"Invalid/duplicate task: {name}")
        names.add(name)
        if task["status"] not in {"draft", "ready"}:
            raise ValueError(f"Invalid task status: {name}")
        if task["status"] == "ready":
            if type(task.get("step_limit")) is not int or task["step_limit"] < 1:
                raise ValueError(f"Invalid step limit: {name}")
            for seed in task["seeds"]:
                layouts = task["layouts"].get(str(seed), [])
                if not layouts or any(type(i) is not int or i < 0 for i in layouts):
                    raise ValueError(f"Missing/invalid layouts: {name}/{seed}")
    return manifest


def get_task(task_id: str, *, require_ready: bool = True) -> dict:
    task = next((item for item in load_manifest()["tasks"] if item["task_id"] == task_id), None)
    if task is None:
        raise ValueError(f"Unknown task: {task_id}")
    if require_ready and task["status"] != "ready":
        raise ValueError(f"Task has not been implemented and validated: {task_id}")
    return task


def capabilities() -> list[dict]:
    manifest = load_manifest()
    return [{"benchmark_id": manifest["benchmark_id"],
             "benchmark_version": manifest["benchmark_version"],
             "task_ids": [t["task_id"] for t in manifest["tasks"] if t["status"] == "ready"]}]

