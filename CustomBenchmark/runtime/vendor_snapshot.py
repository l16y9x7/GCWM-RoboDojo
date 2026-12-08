"""Maintainer-only deterministic snapshot; never imported by the worker.

Usage: python runtime/vendor_snapshot.py --source /path/to/RoboDojo
       python runtime/vendor_snapshot.py --refresh-manifest
The resulting runtime is self-contained; source is needed only to re-vendor.
Run only on an inactive staging copy, never on files mounted by a live worker.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from custom_benchmark.simulation.runtime_snapshot import refreshed_manifest, runtime_source_files


def write_manifest(target, manifest):
    manifest = refreshed_manifest(target, manifest)
    temporary = target / 'vendor_manifest.json.tmp'
    temporary.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    temporary.replace(target / 'vendor_manifest.json')
    print(json.dumps({'vendored_files': len(manifest['files']),
                      'authored_files': len(manifest['authored_files']),
                      'manifest': str(target / 'vendor_manifest.json')}))
    return manifest


def refresh_manifest(target):
    """Record reviewed local edits without copying or reassigning source code."""
    target = Path(target)
    manifest = json.loads((target / 'vendor_manifest.json').read_text(encoding='utf-8'))
    return write_manifest(target, manifest)


def snapshot(source: Path, target: Path):
    records = []
    previous_path = target / 'vendor_manifest.json'
    previous = json.loads(previous_path.read_text(encoding='utf-8')) if previous_path.exists() else {}
    previous_vendored = {record['path'] for record in previous.get('files', [])}
    authored_paths = (runtime_source_files(target) - previous_vendored) if target.exists() else set()
    authored_paths.update(record['path'] for record in previous.get('authored_files', []))

    def copy(relative, destination=None, transform=None):
        if (destination or relative) in authored_paths:
            raise RuntimeError('Re-vendoring would overwrite a CustomBenchmark-authored file: ' + (destination or relative))
        original = (source / relative).read_bytes()
        data = transform(original.decode("utf-8").replace("\r\n", "\n")).encode("utf-8") if transform else original
        dest = target / (destination or relative)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        records.append({"source": relative, "path": dest.relative_to(target).as_posix(),
                        "source_sha256": hashlib.sha256(original).hexdigest(),
                        "sha256": hashlib.sha256(data).hexdigest(), "modified": data != original})

    excluded = {"env/global_configs.py", "env/planner_manager/curobo_planner.py",
                "env/seed_manager/seed_manager.py", "utils/run_selection.py", "utils/update_embodiment_config_path.py",
                "env/robot_manager/robot_class/franka.py", "env/robot_manager/robot_config/franka.py"}
    for folder in ("env", "utils"):
        for path in sorted((source / folder).rglob("*.py")):
            rel = path.relative_to(source).as_posix()
            if rel in excluded or "__pycache__" in path.parts:
                continue
            transform = None
            if rel == "env/robot_manager/robot_manager.py":
                def transform(text):
                    text = text.replace("from env.planner_manager.curobo_planner import CuroboPlanner\n", "")
                    start = text.index("    def _setup_planner(self, robot):\n")
                    end = text.index("    def _set_robot_obs_name(self):", start)
                    return text[:start] + "    def _setup_planner(self, robot):\n        raise RuntimeError('CustomBenchmark joint worker does not provide a simulator-side motion planner')\n\n" + text[end:]
            elif rel in {"env/environment/base_env.py", "env/environment/isaac/__init__.py"}:
                transform = lambda text: text.replace("IsaacRLEnv-V0", "CustomBenchmarkIsaac-v0")
            elif rel == "utils/path.py":
                transform = lambda text: text.replace('    path_mapping = {', '    path_mapping = {\n        "$CustomBenchmark_ASSETS": ASSETS_PATH,\n        "$CustomBenchmark_CONF": ENV_CONFIG_PATH,\n        "$CustomBenchmark_HOME": ROOT_DIR,')
            copy(rel, transform=transform)
    for rel in ["env_cfg/arx_x5.yml", "env_cfg/sim/sim_config.yml", "env_cfg/scene/default.yml",
                "env_cfg/robot/dual_x5.yml", "env_cfg/robot/_robot_info.json",
                "env_cfg/camera/camera_config.yml", "env_cfg/camera/template.py"]:
        copy(rel)
    copy("task/RoboDojo/tasks/arrange_tableware_relations.py",
         "task/CustomBenchmark/tasks/arrange_tableware_relations.py",
         lambda text: text.replace("from ._tableware_relations import", "from custom_benchmark.tasks.tableware_relations import"))
    copy("task/RoboDojo/config/arrange_tableware_relations.yml", "task/CustomBenchmark/config/arrange_tableware_relations.yml")
    copy("scripts/internal/smoke_tableware_task.py", "smoke_tableware.py", lambda text: (
        text.replace("ROOT = Path(__file__).resolve().parents[2]\nsys.path.insert(0, str(ROOT))\nos.chdir(ROOT)",
                     "ROOT = Path(__file__).resolve().parent")
            .replace("task/RoboDojo", "task/CustomBenchmark")
            .replace("task.RoboDojo.tasks._tableware_relations", "custom_benchmark.tasks.tableware_relations")
            .replace("task.RoboDojo", "task.CustomBenchmark")
            .replace('args.kit_args += " --/app/useFabricSceneDelegate=false', 'args.kit_args += " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/app/useFabricSceneDelegate=false')
            .replace("app = None\nenv = None", "from custom_benchmark.simulation.config import configure_extensions\nconfigure_extensions(args)\napp = None\nenv = None")
            .replace('"kind":"tableware_environment_smoke"', '"benchmark_id":"custom10", "benchmark_version":"0.1.0", "kind":"tableware_environment_smoke"')
            .replace("Run from RoboDojo's root with the Isaac Python launcher in an isolated container:", "Launch through tools/smoke_tableware.py with an explicit independent asset root:")
    ))
    copy("LICENSE", "LICENSE.RoboDojo")
    for top in ("env", "utils", "env_cfg", "task"):
        for directory in [target / top, *(target / top).rglob("*")]:
            if directory.is_dir() and "__pycache__" not in directory.parts:
                init = directory / "__init__.py"
                if not init.exists():
                    init.write_text('"""Private CustomBenchmark runtime package."""\n', encoding="utf-8")
    try:
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    manifest = {"schema_version": 1, "source_project": "RoboDojo", "license": "MIT",
                "source_revision": revision, "source_revision_note": "SHA256 per file is authoritative; source may contain local changes.",
                "runtime_dependency_on_source_project": False, "files": records,
                "authored_files": previous.get('authored_files', [])}
    # A source release omitting an older vendored file must not silently relabel
    # that installed file as original CustomBenchmark code.
    copied = {record['path'] for record in records}
    records.extend(record for record in previous.get('files', []) if record['path'] not in copied)
    write_manifest(target, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--refresh-manifest", action='store_true')
    args = parser.parse_args()
    target = Path(__file__).resolve().parent
    if args.refresh_manifest:
        refresh_manifest(target)
    else:
        snapshot(args.source.resolve(strict=True), target)
