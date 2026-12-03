"""Discover RoboDojo XPolicyLab packages and validate them in their own Python runtime."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_ROOT = REPOSITORY_ROOT.parent / "robodojo_env" / "XPolicyLab" / "policy"
_DISCOVERY_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def policy_root() -> Path:
    return Path(os.getenv("POLICY_PACKAGE_ROOT", str(DEFAULT_POLICY_ROOT))).expanduser()


def discover_packages(
    root: str | Path | None = None, *, timeout_s: float = 20, force: bool = False,
) -> list[dict[str, Any]]:
    directory = Path(root) if root is not None else policy_root()
    if not directory.is_dir():
        return []
    cache_key = str(directory.absolute())
    cached = _DISCOVERY_CACHE.get(cache_key)
    if not force and cached and time.monotonic() - cached[0] < 20:
        return [dict(item) for item in cached[1]]
    results = []
    checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    for package_dir in sorted((path for path in directory.iterdir() if path.is_dir()), key=lambda path: path.name.lower()):
        if package_dir.name.startswith("_"):
            continue
        result = _inspect_package(package_dir, timeout_s=timeout_s)
        if result is not None:
            result["checked_at"] = checked_at
            results.append(result)
    _DISCOVERY_CACHE[cache_key] = (time.monotonic(), results)
    return [dict(item) for item in results]


def load_launch_profile(package_dir: str | Path) -> dict[str, Any]:
    path = Path(package_dir) / "launch.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("launch.json must contain an object")
    command = value.get("command")
    port = value.get("port")
    if not isinstance(command, list) or not command or not all(isinstance(part, str) and part for part in command):
        raise ValueError("launch.json command must be a non-empty string array")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("launch.json port must be between 1 and 65535")
    if not isinstance(value.get("host", "127.0.0.1"), str):
        raise ValueError("launch.json host must be a string")
    port_count = value.get("port_count", 1)
    if isinstance(port_count, bool) or not isinstance(port_count, int) or port_count < 1 or port + port_count > 65536:
        raise ValueError("launch.json port_count must describe a valid port range")
    if port_count > 1 and not any("{policy_port}" in part for part in command):
        raise ValueError("launch.json command must use {policy_port} for a port range")
    value["command"] = [part.replace("{package_dir}", str(Path(package_dir))) for part in command]
    if value.get("cwd") is not None:
        value["cwd"] = str(Path(str(value["cwd"]).replace("{package_dir}", str(Path(package_dir)))))
    if value.get("log_path"):
        log_path = Path(value["log_path"].replace("{package_dir}", str(Path(package_dir))))
        value["log_path"] = str(log_path if log_path.is_absolute() else REPOSITORY_ROOT / log_path)
    return value


def load_policy_manifest(package_dir: str | Path) -> dict[str, Any]:
    """Load the package manifest used as the registered policy contract."""

    path = Path(package_dir) / "manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("manifest.json must contain an object")
    protocol = value.get("control_protocol")
    if protocol is not None:
        if not isinstance(protocol, dict):
            raise ValueError("manifest control_protocol must be an object")
        wait = protocol.get("wait")
        if wait is not None and (
            not isinstance(wait, dict)
            or not isinstance(wait.get("key"), str)
            or not isinstance(wait.get("value"), str)
        ):
            raise ValueError("manifest control_protocol.wait must define string key and value")
    return value


def _inspect_package(package_dir: Path, *, timeout_s: float) -> dict[str, Any] | None:
    manifest_path = package_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    base: dict[str, Any] = {
        "policy_id": package_dir.name,
        "package_path": str(package_dir),
        "available": False,
        "checks": [],
        "error": None,
    }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest.json must contain an object")
        if manifest.get("smoke_only") is True:
            return None
        base.update({
            "policy_name": manifest.get("policy_name", package_dir.name),
            "entrypoint": manifest.get("entrypoint", ""),
            "interface_name": manifest.get("interface_name", ""),
            "interface_version": manifest.get("interface_version", ""),
        })
        profile = load_launch_profile(package_dir)
        python = Path(profile.get("python", sys.executable)).expanduser()
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f"policy Python is not executable: {python}")
        report = validate_package_in_runtime(package_dir, python, timeout_s=timeout_s)
        base.update({
            "available": True,
            "checks": list(report["checks"]),
            "launch_port": profile["port"],
            "launch_host": profile.get("host", "127.0.0.1"),
        })
    except (OSError, ValueError, json.JSONDecodeError, subprocess.TimeoutExpired) as exc:
        base["error"] = str(exc)
    return base


def validate_package_in_runtime(
    package_dir: str | Path, python: str | Path, *, timeout_s: float = 20,
) -> dict[str, Any]:
    validator = (
            "import sys;"
            "from policy_xpolicylab.src.validator import validate_policy_package;"
            "r=validate_policy_package(sys.argv[1]);"
            "import json; print(json.dumps({'package':r.package,'entrypoint':r.entrypoint,'checks':r.checks}))"
        )
    env = os.environ.copy()
    current_path = env.get("PYTHONPATH", "")
    workspace = REPOSITORY_ROOT.parent
    import_paths = [
        REPOSITORY_ROOT,
        workspace / "src",
        workspace / "robodojo_env",
        workspace / "robodojo_env" / "XPolicyLab",
    ]
    env["PYTHONPATH"] = os.pathsep.join(map(str, import_paths)) + (
        os.pathsep + current_path if current_path else ""
    )
    checked = subprocess.run(
        [str(python), "-c", validator, str(package_dir)],
        cwd=REPOSITORY_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if checked.returncode:
        raise ValueError((checked.stderr or checked.stdout).strip()[-1200:] or "package validation failed")
    try:
        report = json.loads(checked.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("policy validator returned invalid JSON") from exc
    if not isinstance(report, dict) or not isinstance(report.get("checks"), list):
        raise ValueError("policy validator returned an incomplete report")
    return report
