"""Data-only benchmark registration and runtime compatibility contracts.

Manifests are JSON, never Python entry points. The legacy RoboDojo adapter keeps
its published plans; independent benchmarks supply their own task metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re

DEFAULT_BENCHMARK_ID = "robodojo"
DEFAULT_BENCHMARK_VERSION = "legacy"
BEYOND = ("custom_beyond", "1.0.0")
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
ROOT = Path(__file__).resolve().parents[2]


def benchmark_identity(value=None):
    """Normalize old records without requiring a historical manifest to exist."""
    value = value or {}
    benchmark_id = value.get("benchmark_id")
    version = value.get("benchmark_version")
    if benchmark_id is None and version is None:
        benchmark_id = DEFAULT_BENCHMARK_ID
    if version is None and benchmark_id == DEFAULT_BENCHMARK_ID:
        version = DEFAULT_BENCHMARK_VERSION
    if not isinstance(benchmark_id, str) or not _SAFE.fullmatch(benchmark_id):
        raise ValueError("benchmark_id must be a safe non-empty identifier")
    if not isinstance(version, str) or not _SAFE.fullmatch(version):
        raise ValueError("benchmark_version is required for an independent benchmark")
    return {"benchmark_id": benchmark_id, "benchmark_version": version}


def benchmark_key(value=None):
    identity = benchmark_identity(value)
    return identity["benchmark_id"], identity["benchmark_version"]


@lru_cache(maxsize=32)
def _read_json(path, modified_ns, size):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_json(path):
    stat = path.stat()
    return _read_json(str(path), stat.st_mtime_ns, stat.st_size)


@dataclass(frozen=True)
class Benchmark:
    benchmark_id: str
    benchmark_version: str
    name: str
    tasks: dict

    @property
    def identity(self):
        return {"benchmark_id": self.benchmark_id, "benchmark_version": self.benchmark_version}

    @property
    def legacy(self):
        return (self.benchmark_id, self.benchmark_version) == (DEFAULT_BENCHMARK_ID, DEFAULT_BENCHMARK_VERSION)

    def task(self, task_id):
        task = self.tasks.get(task_id)
        if not task or task.get("status") != "ready":
            raise ValueError(f"unsupported or draft task in {self.benchmark_id}/{self.benchmark_version}: {task_id!r}")
        return task

    def step_limit(self, task_id):
        task = self.task(task_id)
        if self.legacy:
            from .task_catalog import configured_step_limit
            return configured_step_limit(task_id)
        return task["step_limit"]

    def profile(self, task_id):
        task = self.task(task_id)
        if self.legacy:
            from .task_catalog import resident_profile
            return resident_profile(task_id)
        # Never share a resident world across benchmark versions.
        return self.benchmark_id, self.benchmark_version, *task["resident_profile"]

    def groups(self):
        groups = {}
        for task_id, task in self.tasks.items():
            if task.get("status") == "ready":
                groups.setdefault(task["group"], []).append(task_id)
        return groups

    def layouts(self):
        return {name: task["layouts"] for name, task in self.tasks.items() if task.get("status") == "ready"}

    def validate_case(self, task_id, seed, layout_id=None):
        task = self.task(task_id)
        if type(seed) is not int or seed not in task["seeds"]:
            raise ValueError(f"unsupported seed for {self.benchmark_id}/{task_id}: {seed!r}")
        if not self.legacy and layout_id is not None and (type(layout_id) is not int or layout_id not in task["layouts"].get(str(seed), [])):
            raise ValueError(f"unsupported layout for {self.benchmark_id}/{task_id}, seed {seed}: {layout_id!r}")


def _legacy_benchmark():
    from .task_catalog import TASK_GROUPS
    layouts = read_json(Path(__file__).resolve().parents[1] / "web/layout_catalog.json")
    tasks = {name: {"task_id": name, "group": group, "status": "ready", "seeds": [0, 1, 2],
                    "layouts": layouts.get(name, {})}
             for group, names in TASK_GROUPS.items() for name in names}
    return Benchmark(DEFAULT_BENCHMARK_ID, DEFAULT_BENCHMARK_VERSION, "RoboDojo", tasks)


def _load_manifest(path):
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"benchmark manifest must be an object: {path}")
    identity = benchmark_identity(data)
    if identity["benchmark_id"] == DEFAULT_BENCHMARK_ID:
        raise ValueError("external manifests cannot override the legacy RoboDojo benchmark")
    rows = data.get("tasks")
    if not isinstance(rows, list):
        raise ValueError("benchmark manifest tasks must be an array")
    tasks = {}
    for source in rows:
        if not isinstance(source, dict):
            raise ValueError("benchmark task must be an object")
        name = source.get("task_id")
        if not isinstance(name, str) or not _SAFE.fullmatch(name) or name in tasks:
            raise ValueError("benchmark task_id must be unique and safe")
        status = source.get("status", "draft")
        if status not in {"draft", "ready"}:
            raise ValueError(f"unsupported task status: {name}")
        task = {"task_id": name, "group": source.get("group", "open"), "status": status}
        if not isinstance(task["group"], str) or not _SAFE.fullmatch(task["group"]):
            raise ValueError(f"invalid task group: {name}")
        if status == "ready":
            seeds, layouts, limit = source.get("seeds"), source.get("layouts"), source.get("step_limit")
            if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
                raise ValueError(f"invalid seeds: {name}")
            if not isinstance(layouts, dict) or set(layouts) != {str(seed) for seed in seeds}:
                raise ValueError(f"layout seed keys must match task seeds: {name}")
            for ids in layouts.values():
                if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
                    raise ValueError(f"invalid layout IDs: {name}")
            if type(limit) is not int or limit < 1:
                raise ValueError(f"invalid step_limit: {name}")
            profile = source.get("resident_profile", name)
            if isinstance(profile, str):
                profile = [profile]
            if not isinstance(profile, list) or not profile or any(not isinstance(v, str) or not v for v in profile):
                raise ValueError(f"invalid resident_profile: {name}")
            task.update(seeds=seeds, layouts=layouts, step_limit=limit, resident_profile=tuple(profile))
            if "layout_sets" in source:
                sets = source["layout_sets"]
                if not isinstance(sets, dict) or set(sets) != {"development", "transfer"}:
                    raise ValueError(f"invalid layout sets: {name}")
                if any(not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids)
                       for ids in sets.values()):
                    raise ValueError(f"invalid layout set IDs: {name}")
                ids = sets["development"] + sets["transfer"]
                if len(set(ids)) != len(ids) or any(set(ids) != set(v) for v in layouts.values()):
                    raise ValueError(f"layout sets must partition every seed: {name}")
                paired = source.get("paired", False)
                if type(paired) is not bool or (paired and any(i ^ 1 not in group for group in sets.values() for i in group)):
                    raise ValueError(f"incomplete layout pair: {name}")
                task.update(layout_sets=sets, paired=paired, name=str(source.get("name") or name),
                            description=str(source.get("description") or ""))
        tasks[name] = task
    return Benchmark(**identity, name=str(data.get("name") or identity["benchmark_id"]), tasks=tasks)


def benchmarks():
    registered = [_legacy_benchmark()]
    configured = os.environ.get("CONSOLE_BENCHMARK_MANIFESTS")
    paths = [Path(item) for item in configured.split(os.pathsep) if item] if configured else [
        ROOT / "CustomBenchmark/manifest.json", ROOT / "CustomBeyond/manifest.json",
    ]
    keys = {(DEFAULT_BENCHMARK_ID, DEFAULT_BENCHMARK_VERSION)}
    for path in paths:
        if not path.is_file():
            if configured:
                raise ValueError(f"configured benchmark manifest does not exist: {path}")
            continue
        benchmark = _load_manifest(path)
        key = benchmark.benchmark_id, benchmark.benchmark_version
        if key in keys:
            raise ValueError(f"duplicate benchmark version: {key}")
        keys.add(key)
        registered.append(benchmark)
    return registered


def get_benchmark(benchmark_id=None, benchmark_version=None):
    benchmark_id = benchmark_id or DEFAULT_BENCHMARK_ID
    if benchmark_id == DEFAULT_BENCHMARK_ID and benchmark_version is None:
        benchmark_version = DEFAULT_BENCHMARK_VERSION
    if (benchmark_id, benchmark_version) == (DEFAULT_BENCHMARK_ID, DEFAULT_BENCHMARK_VERSION):
        return _legacy_benchmark()
    matches = [b for b in benchmarks() if b.benchmark_id == benchmark_id
               and (benchmark_version is None or b.benchmark_version == benchmark_version)]
    if len(matches) != 1:
        raise ValueError(f"unknown or ambiguous benchmark: {benchmark_id}/{benchmark_version}")
    return matches[0]


def supports_execution(runtime, workstation_id, identity, task_id):
    """Missing capabilities mean legacy only; explicit declarations fail closed."""
    runtime = runtime if isinstance(runtime, dict) else {}
    capabilities = runtime.get("benchmark_capabilities")
    declared = "benchmark_capabilities" in runtime
    for station in runtime.get("workstations", []):
        if isinstance(station, dict) and station.get("workstation_id") == workstation_id and "benchmark_capabilities" in station:
            capabilities = station["benchmark_capabilities"]
            declared = True
            break
    expected = benchmark_key(identity)
    if not declared:
        return expected == (DEFAULT_BENCHMARK_ID, DEFAULT_BENCHMARK_VERSION)
    if not isinstance(capabilities, list):
        return False
    for capability in capabilities:
        if not isinstance(capability, dict):
            continue
        if (capability.get("benchmark_id"), capability.get("benchmark_version")) == expected:
            # The router can expose the existing legacy backend without importing
            # its task catalog into the independent benchmark distribution.
            # Independent benchmark versions must always enumerate their tasks.
            if expected == (DEFAULT_BENCHMARK_ID, DEFAULT_BENCHMARK_VERSION) and capability.get("all_tasks") is True:
                return True
            tasks = capability.get("task_ids")
            if isinstance(tasks, list) and task_id in tasks:
                return True
    return False


def execution_runtime(runtime, identity):
    """Resolve a benchmark's worker model without replacing shared node facts."""
    runtime = runtime if isinstance(runtime, dict) else {}
    expected = benchmark_key(identity)
    profiles = runtime.get("benchmark_execution_profiles", [])
    if expected == BEYOND:
        # Each slot starts its own container. No resident layout can be reused.
        runtime = {**runtime, "resident_stations": False, "worker_per_execution": True}
    if expected[0] == "custom10" and (runtime.get("custom_memory") or {}).get("shared"):
        # A mixed node's top-level scene map describes the legacy backend.
        # Never refill a custom slot based on another simulator's layout.
        scenes = runtime.get("custom_scene_routing", {})
        runtime = {**runtime, "scene_routing": scenes, "warm_worker_pools": list(scenes)}
    if not isinstance(profiles, list):
        return runtime
    for profile in profiles:
        if not isinstance(profile, dict):
            continue
        if (profile.get("benchmark_id"), profile.get("benchmark_version")) != expected:
            continue
        overrides = {key: profile[key] for key in ("resident_stations", "worker_per_execution")
                     if type(profile.get(key)) is bool}
        return {**runtime, **overrides}
    return runtime
