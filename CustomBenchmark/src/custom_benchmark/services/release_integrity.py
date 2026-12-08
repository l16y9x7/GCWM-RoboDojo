"""Validate independent release manifests, caching hashes until file metadata changes."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from custom_benchmark.registry import load_manifest


_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*\Z")


def _component(value):
    if not isinstance(value, str) or not _COMPONENT.fullmatch(value):
        raise ValueError("Unsafe task asset path component: " + repr(value))
    return value


def _declared_file(path, declared):
    if path not in declared:
        raise ValueError("Manifest is missing a required asset or saved layout: " + str(path))


def _verify_task_assets(assets, declared, catalog):
    """Use the same category/index and USD preference as load_saved_layout.

    This is deliberately standard-library-only: readiness runs on the host,
    before the simulator container or any policy session is started.
    """
    for task in catalog["tasks"]:
        if task["status"] != "ready":
            continue
        task_id = _component(task["task_id"])
        environment = _component(task.get("environment_config", "arx_x5"))
        seeds, layouts = task.get("seeds"), task.get("layouts")
        if (not isinstance(seeds, list) or not seeds
                or any(type(seed) is not int or seed < 0 for seed in seeds)
                or len(set(seeds)) != len(seeds)
                or not isinstance(layouts, dict) or set(layouts) != {str(seed) for seed in seeds}):
            raise ValueError("Invalid ready task seeds/layouts: " + task_id)
        for seed in seeds:
            ids = layouts[str(seed)]
            if (not isinstance(ids, list) or not ids
                    or any(type(layout) is not int or layout < 0 for layout in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("Invalid ready task layout IDs: " + task_id)
            for layout_id in ids:
                path = assets / "Eval_Layout/CustomBenchmark" / environment / str(seed) / f"{task_id}_{layout_id}.json"
                _declared_file(path, declared)
                layout = json.loads(path.read_text(encoding="utf-8"))
                rigid = layout.get("Rigid") if isinstance(layout, dict) else None
                if not isinstance(rigid, dict) or not rigid:
                    raise ValueError("Saved task layout has no Rigid objects: " + str(path))
                for category, objects in rigid.items():
                    _component(category)
                    if not isinstance(objects, list) or not objects:
                        raise ValueError("Saved layout has invalid Rigid object entries: " + str(path))
                    for obj in objects:
                        index = obj.get("category_idx") if isinstance(obj, dict) else None
                        if type(index) is not int or index < 0:
                            raise ValueError("Saved layout has an invalid object index: " + str(path))
                        if "category" in obj and obj["category"] != category:
                            raise ValueError("Saved layout object category disagrees with its group: " + str(path))
                        kind = "Clutter" if obj.get("type") == "cluttered" else "Rigid"
                        directory = assets / "Object/CustomBenchmark" / kind / category / f"{index:05d}"
                        usd = directory / "object.usdz"
                        if not usd.exists():
                            usd = directory / "object.usd"
                        # An undeclared .usdz must not shadow a declared .usd.
                        for required in (usd, directory / "metadata.json"):
                            _declared_file(required, declared)
                        description = directory / "description.json"
                        # The frozen task9 baseline plate/cup never shipped a
                        # description file. load_desc_info returns None when
                        # absent, and task9 supplies its own fixed instruction.
                        # Keep only those two exact legacy exceptions; new
                        # tasks require full generated assets. An existing
                        # optional file still needs inventory + hash coverage.
                        legacy_optional = (task_id == "arrange_tableware_relations" and kind == "Rigid"
                                           and (category, index) in {("plate", 2), ("cup", 6)})
                        if not legacy_optional or description.exists() or description.is_symlink():
                            _declared_file(description, declared)


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_release(assets, dependencies, previous=None):
    assets, dependencies = Path(assets).resolve(strict=True), Path(dependencies).resolve(strict=True)
    data_root = assets.parents[3]
    if not dependencies.is_relative_to(data_root):
        raise ValueError("Asset and dependency releases must belong to the same independent data root")
    manifests = [(assets.parent / "asset_manifest.json", assets),
                 (dependencies / "dependency_manifest.json", dependencies)]
    entries, fingerprint = [], []
    for manifest_path, target_root in manifests:
        raw = manifest_path.read_bytes()
        fingerprint.append((str(manifest_path), hashlib.sha256(raw).hexdigest()))
        manifest = json.loads(raw)
        if (manifest.get("benchmark_id"), manifest.get("benchmark_version")) != ("custom10", "0.1.0"):
            raise ValueError("Release namespace is incompatible")
        selected = 0
        for entry in manifest["files"]:
            raw_path = entry["path"]
            if not isinstance(raw_path, str) or not raw_path or "\\" in raw_path or ":" in raw_path:
                raise ValueError("Unsafe release manifest path")
            relative = PurePosixPath(raw_path)
            if relative.is_absolute() or ".." in relative.parts or relative.as_posix() == ".":
                raise ValueError("Unsafe release manifest path")
            source = data_root / relative
            if not source.is_relative_to(target_root):
                continue  # The asset manifest also inventories archival source packages.
            resolved = source.resolve(strict=True)
            if source.is_symlink() or not resolved.is_relative_to(target_root):
                raise ValueError("Release entry escapes the independent release")
            stat = source.stat()
            if not source.is_file() or stat.st_size != entry["bytes"]:
                raise ValueError("Release file is absent or has a different size")
            fingerprint.append((str(source), stat.st_size, stat.st_mtime_ns, entry["sha256"]))
            entries.append((source, entry["sha256"]))
            selected += 1
        if not selected:
            raise ValueError("Release manifest contains no files for this configured root")
    required = ["Robots/x5/ARX.usd", "Robots/x5/robot_config.yml",
                "Object/CustomBenchmark/Rigid/plate/00002/object.usdz",
                "Object/CustomBenchmark/Rigid/cup/00006/object.usdz",
                "Object/CustomBenchmark/Rigid/tableware_fork/00000/object.usd",
                "Object/CustomBenchmark/Rigid/tableware_spoon/00000/object.usd",
                "Object/CustomBenchmark/Geometry/camera_stand/00000/object.usd", "Sensor/Camera/realsense.usd"]
    declared = {path for path, _ in entries}
    for path in required:
        _declared_file(assets / path, declared)
    catalog = load_manifest()
    if (catalog.get("benchmark_id"), catalog.get("benchmark_version")) != ("custom10", "0.1.0"):
        raise ValueError("Task catalog namespace is incompatible with the release")
    _verify_task_assets(assets, declared, catalog)
    fingerprint.append(("task_catalog", hashlib.sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest()))
    if not any(path.is_relative_to(dependencies / "extensions") for path, _ in entries):
        raise ValueError("Extension dependency snapshot is empty")
    if not any(path.is_relative_to(dependencies / "material_cache") for path, _ in entries):
        raise ValueError("Material cache snapshot is empty")
    signature = tuple(fingerprint)
    if previous != signature:
        for path, expected in entries:
            actual = _digest(path)
            if actual != expected:
                raise ValueError("Release SHA256 mismatch: " + str(path))
    return signature
