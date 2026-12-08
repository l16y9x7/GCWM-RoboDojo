"""Select only this distribution's private engine modules before Isaac starts."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import sys
from .runtime_snapshot import verify_runtime_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_ROOT = PROJECT_ROOT / "runtime"


def _inside(path, parent):
    return Path(path).resolve().is_relative_to(parent.resolve())


def activate(assets_root):
    assets = Path(assets_root).expanduser().resolve(strict=True)
    if not assets.is_dir():
        raise ValueError("assets_root must be a directory")
    configured = os.environ.get("CUSTOM_BENCHMARK_ASSETS_ROOT")
    if "env.global_configs" in sys.modules and configured and Path(configured).resolve() != assets:
        raise RuntimeError("An engine process cannot switch asset roots; launch a fresh worker")
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] not in {"env", "utils", "env_cfg", "task"}:
            continue
        origin = getattr(module, "__file__", None)
        locations = list(getattr(module, "__path__", []))
        if (origin and not _inside(origin, RUNTIME_ROOT)) or any(not _inside(p, RUNTIME_ROOT) for p in locations):
            raise RuntimeError(f"Foreign engine module already loaded: {name}; use an isolated worker process")
    os.environ["CUSTOM_BENCHMARK_ASSETS_ROOT"] = str(assets)
    root = str(RUNTIME_ROOT)
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    for name in ("env", "utils", "env_cfg", "task"):
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.origin or not _inside(spec.origin, RUNTIME_ROOT):
            raise RuntimeError(f"Private module resolution failed: {name}")
    return assets


def verify_snapshot():
    manifest = json.loads((RUNTIME_ROOT / "vendor_manifest.json").read_text(encoding="utf-8"))
    return verify_runtime_manifest(RUNTIME_ROOT, manifest)


def asset_preflight(assets_root):
    assets = activate(assets_root)
    required = ["Robots/x5/ARX.usd", "Robots/x5/robot_config.yml",
                "Object/CustomBenchmark/Rigid/plate", "Object/CustomBenchmark/Rigid/cup",
                "Object/CustomBenchmark/Rigid/tableware_fork", "Object/CustomBenchmark/Rigid/tableware_spoon",
                "Eval_Layout/CustomBenchmark/arx_x5", "Room", "Material", "Background"]
    missing = [item for item in required if not (assets / item).exists()]
    if missing:
        raise FileNotFoundError("Incomplete independent asset release: " + ", ".join(missing))
    return {"assets_root": str(assets), "benchmark_id": "custom10", "benchmark_version": "0.1.0",
            "required_paths": required, "snapshot": verify_snapshot()}
