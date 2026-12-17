"""Persist the policy instance's code at binding, independent of node events."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import tempfile

POLICY_CODE_FILE = "policy_code.json"
_ID = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_REQUIRED = ("batch_id", "simulation_run_id", "execution_id")
_OPTIONAL = ("item_id", "policy_id", "policy_session_id", "policy_instance_id",
             "benchmark_id", "benchmark_version")


def _path(root: Path, identity: dict) -> Path:
    for key in _REQUIRED:
        value = identity.get(key)
        if not isinstance(value, str) or value in (".", "..") or not _ID.fullmatch(value):
            raise ValueError(f"invalid policy code identity: {key}")
    return root / identity["batch_id"] / "results" / identity["simulation_run_id"] / POLICY_CODE_FILE


def write_policy_code(root: Path, identity: dict, code: dict) -> None:
    """Publish one immutable record, even if reset or the subsequent RPC fails."""
    if not identity.get("batch_id"):
        return  # Standalone sessions have no scheduler record.
    path = _path(Path(root).expanduser().resolve(), identity)
    if path.resolve() != path:
        raise ValueError("policy code path must not contain links")
    path.parent.mkdir(parents=True, exist_ok=True)
    binding = {k: identity[k] for k in (*_REQUIRED, *_OPTIONAL) if identity.get(k) is not None}
    value = {"identity": binding, "policy_code": code}
    # Publish a complete file without replacing a concurrent writer's binding.
    # Only Windows guarantees rename fails on an existing destination.
    pending = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with pending:
            json.dump(value, pending, ensure_ascii=False)
        try:
            if os.name == "nt":
                os.rename(pending.name, path)
            else:
                os.link(pending.name, path)
        except FileExistsError:
            if json.loads(path.read_text(encoding="utf-8")) != value:
                raise ValueError("run already bound to a different policy instance or code") from None
    finally:
        Path(pending.name).unlink(missing_ok=True)


@lru_cache(maxsize=4096)
def _read_record(path: Path, stamp: tuple) -> dict:
    if path.resolve() != path:
        raise ValueError("policy code path must not contain links")
    return json.loads(path.read_text(encoding="utf-8"))


def _snapshot(path: Path) -> dict:
    try:
        stat = path.stat()
        return _read_record(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))
    except (OSError, ValueError, RuntimeError):
        return {}


def read_policy_code(root: Path, identity: dict, *, snapshots: dict | None = None) -> dict | None:
    """Join by attempt, tolerating IDs missing from pre-bind failure reports."""
    try:
        path = _path(root, identity)
    except ValueError:
        return None
    # The current item and its last attempt usually point to the same file.
    if snapshots is None:
        snapshots = {}
    if path not in snapshots:
        snapshots[path] = _snapshot(path)
    record = snapshots[path]
    if not isinstance(record, dict) or not isinstance(record.get("identity"), dict):
        return None
    saved = record["identity"]
    if any(saved.get(k) != identity[k] for k in _REQUIRED):
        return None
    for key in _OPTIONAL:
        if identity.get(key) is not None and key in saved and identity[key] != saved[key]:
            return None
    code = record.get("policy_code")
    if isinstance(code, dict) and code.get("revision"):
        return deepcopy(code)
    return None
