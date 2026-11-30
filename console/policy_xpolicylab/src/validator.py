"""Validation of developer Agent packages before policy startup."""

from __future__ import annotations

import importlib.util
import json
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any


REQUIRED_MODEL_METHODS = ("reset", "update_obs", "get_action")


@dataclass(frozen=True)
class ValidationReport:
    package: str
    entrypoint: str
    checks: tuple[str, ...]


def _load_manifest(package_dir: Path) -> dict[str, Any]:
    path = package_dir / "manifest.json"
    if not path.is_file():
        raise ValueError(f"missing manifest.json: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid manifest.json: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("manifest.json must contain an object")
    return value


def validate_policy_package(package_dir: str | Path) -> ValidationReport:
    root = Path(package_dir).resolve()
    manifest = _load_manifest(root)
    for name in ("policy_name", "interface_name", "interface_version", "entrypoint"):
        if not isinstance(manifest.get(name), str) or not manifest[name].strip():
            raise ValueError(f"manifest field {name!r} must be a non-empty string")
    if manifest["interface_name"] != "xpolicylab.robodojo":
        raise ValueError("unsupported interface_name")
    if manifest["interface_version"] != "v1":
        raise ValueError("unsupported interface_version")
    if manifest["entrypoint"] != "model:Model":
        raise ValueError("entrypoint must be model:Model for RoboDojo XPolicyLab")

    model_path = root / "model.py"
    if not model_path.is_file():
        raise ValueError(f"missing model.py: {model_path}")
    package_alias = f"_rdg_policy_{root.name}_{uuid.uuid4().hex}"
    package_module = ModuleType(package_alias)
    package_module.__path__ = [str(root)]
    package_module.__package__ = package_alias
    sys.modules[package_alias] = package_module
    module_name = f"{package_alias}.model"
    spec = importlib.util.spec_from_file_location(module_name, model_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load policy model: {model_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise ValueError(f"cannot import {root.name}.model: {exc}") from exc
    model_class = getattr(module, "Model", None)
    if model_class is None:
        raise ValueError("model.py must export Model")
    missing = [name for name in REQUIRED_MODEL_METHODS if not callable(getattr(model_class, name, None))]
    if missing:
        raise ValueError(f"Model is missing methods: {', '.join(missing)}")
    return ValidationReport(
        package=manifest["policy_name"],
        entrypoint=manifest["entrypoint"],
        checks=("manifest", "model.py", "Model.reset", "Model.update_obs", "Model.get_action"),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate a RoboDojo XPolicyLab policy package")
    parser.add_argument("package", nargs="?", default=Path(__file__).parents[1] / "package" / "thin_smoke")
    args = parser.parse_args()
    report = validate_policy_package(args.package)
    print(json.dumps(report.__dict__, ensure_ascii=False, indent=2))
