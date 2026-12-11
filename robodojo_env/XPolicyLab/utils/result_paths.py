"""Human-readable policy log directories, resolved entirely on the policy host.

Scheduler metadata is for storage only: never pass it to a policy's task card.
The optional SQLite lookup is read-only and failure falls back to stable IDs.
"""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import unicodedata
import uuid

from .prompt_capture import bind_result_directory

_CONSOLE_ROOT = Path(__file__).resolve().parents[3] / "console"
_DEFAULT_DATABASE = Path(os.environ.get("SCHEDULER_DATABASE") or "var/scheduler.sqlite3")
# Policy launchers change cwd; relative scheduler paths remain relative to console/.
if not _DEFAULT_DATABASE.is_absolute():
    _DEFAULT_DATABASE = _CONSOLE_ROOT / _DEFAULT_DATABASE
_DEFAULT_DATABASE = _DEFAULT_DATABASE.resolve()
_LOG = logging.getLogger(__name__)


def _component(value: object, fallback: str, limit: int = 96) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f\s]+', "_", text).strip(" ._")
    if not text:
        return fallback
    if len(text.encode("utf-8")) > limit:
        digest = hashlib.sha256(text.encode()).hexdigest()[:12]
        text = text.encode("utf-8")[: limit - 13].decode("utf-8", errors="ignore") + "-" + digest
    return text


def _identity_component(value: object) -> str:
    original = str(value)
    clean = _component(original, "unknown", 80)
    # Sanitizing two different IDs must not merge their directories.
    if clean != original:
        clean += "-" + hashlib.sha256(original.encode()).hexdigest()[:12]
    return clean


def _scheduler_metadata(batch_id: str, item_id: str, database: Path) -> dict:
    if not batch_id or not database.is_file():
        return {}
    try:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            batch = db.execute("SELECT config_json FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
            if not batch:
                return {}
            config = json.loads(batch[0])
            result = {"batch_name": config.get("name") or batch_id}
            item = db.execute(
                "SELECT ordinal,item_json FROM items WHERE batch_id=? AND item_id=?",
                (batch_id, item_id),
            ).fetchone()
            if item:
                details = json.loads(item[1])
                result.update(
                    item_ordinal=item[0],
                    log_task_name=details.get("task_name"),
                    layout_id=details.get("layout_id"),
                    eval_seed=details.get("seed"),
                    item_name=details.get("name") or details.get("instance_name"),
                )
            return result
    except (OSError, sqlite3.Error, ValueError, TypeError, AttributeError) as exc:
        _LOG.warning("Cannot resolve result directory labels for %s: %s", batch_id, exc)
        return {}


def result_directory(
    runtime: dict, *, task: str = "unknown", layout=None, seed=None, database: str | Path | None = None
) -> tuple[Path, dict]:
    """Return a relative batch/instance path and storage-only metadata; no writes."""
    metadata = dict(runtime)
    batch_id = str(metadata.get("batch_id") or "")
    item_id = str(metadata.get("item_id") or "")
    resolved = (
        {}
        if metadata.get("batch_name")
        else _scheduler_metadata(batch_id, item_id, Path(database).resolve() if database else _DEFAULT_DATABASE)
    )
    metadata.update({k: v for k, v in resolved.items() if v is not None})
    batch_name = str(metadata.get("batch_name") or batch_id or "unbatched")
    metadata["batch_name"] = batch_name
    parent = _component(batch_name, "batch") + "__" + _identity_component(batch_id) if batch_id else "_unbatched"
    ordinal = metadata.get("item_ordinal")
    if ordinal is None:
        match = re.search(r"_item_(\d+)$", item_id)
        ordinal = int(match[1]) if match else None
    metadata["item_ordinal"] = ordinal
    log_task = metadata.get("log_task_name") or metadata.get("task") or task
    layout = metadata.get("layout_id", layout)
    seed = metadata.get("eval_seed", seed)
    label = str(log_task)
    if layout is not None and str(layout) != "-1":
        label += f"_l{layout}"
        metadata["layout_id"] = layout
    if seed not in (None, ""):
        label += f"_s{seed}"
        metadata["eval_seed"] = seed
    label = str(metadata.get("item_name") or label)
    metadata["item_name"] = label
    prefix = f"{int(ordinal):04d}_" if str(ordinal).isdigit() else ""
    run_id = str(metadata.get("simulation_run_id") or metadata.get("run_id") or uuid.uuid4().hex)
    leaf = prefix + _component(label, "instance") + "__" + _identity_component(run_id)
    relative = Path(parent) / leaf
    metadata.update(result_layout_version=2, result_relative_dir=relative.as_posix())
    return relative, metadata


def allocate_result_directory(root: Path, runtime: dict, *, opaque_workspace=False, **kwargs) -> Path:
    """Create one exclusive run directory; update the caller's persisted metadata."""
    root = Path(root).resolve()
    relative, metadata = result_directory(runtime, **kwargs)
    parent = root / relative.parent
    try:
        parent.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        pass
    else:
        # Preserve a shared results root's access for writers running as other users.
        parent.chmod(root.stat().st_mode & 0o777)
    if parent.is_symlink() or not parent.resolve().is_relative_to(root):
        raise ValueError("result batch directory must stay inside the results root")
    candidate = root / relative
    physical = None
    if opaque_workspace:
        # Policies with private workspace names must not see batch/task names in cwd.
        workspaces = root / ".workspaces"
        workspaces.mkdir(exist_ok=True)
        if workspaces.is_symlink():
            raise ValueError("private workspaces directory must not be a symlink")
        physical = workspaces / uuid.uuid4().hex
        physical.mkdir(exist_ok=False)
    collision = 0
    while True:
        try:
            if physical is None:
                candidate.mkdir(exist_ok=False)
            else:
                candidate.symlink_to(Path("..") / ".workspaces" / physical.name, target_is_directory=True)
            break
        except FileExistsError:
            collision += 1
            candidate = root / relative.with_name(f"{relative.name}__{collision + 1}")
        except OSError as exc:
            if physical is None:
                raise
            physical.rmdir()  # This invocation exclusively created the empty UUID directory.
            if getattr(exc, "winerror", None) != 1314:
                raise
            # Windows can disable directory symlinks for regular users. The
            # catalog also discovers flat runs by their batch_runtime.json.
            candidate = Path(tempfile.mkdtemp(prefix="episode-", dir=root))
            physical = None
            break
    metadata["result_relative_dir"] = candidate.relative_to(root).as_posix()
    runtime.update(metadata)
    directory = physical if physical is not None else candidate
    bind_result_directory(directory, metadata)
    return directory
