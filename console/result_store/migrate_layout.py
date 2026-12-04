"""Move completed flat policy logs into batch/instance directories (dry-run by default)."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from XPolicyLab.utils.result_paths import result_directory


def _json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def active_runs(database):
    # Refuse to migrate if the source of active-run identities is unavailable.
    with closing(sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT item_json FROM items "
            "WHERE state IN ('assigned','preparing','scene_ready','running')"
        )
        return {
            str(item.get("simulation_run_id"))
            for row in rows
            if isinstance(item := json.loads(row[0]), dict) and item.get("simulation_run_id")
        }


def plan_moves(root, database, *, min_age_s=60):
    root = Path(root).resolve()
    active = active_runs(database)
    moves, skipped = [], []
    for source in sorted(root.iterdir()):
        if not source.is_dir() or source.is_symlink():
            continue
        metadata_path = source / "batch_runtime.json"
        if not metadata_path.is_file() or metadata_path.is_symlink():
            # New batch parents are not legacy runs.
            if not any(source.glob("*/batch_runtime.json")):
                skipped.append({"source": source.name, "reason": "missing_metadata"})
            continue
        metadata = _json(metadata_path)
        run = metadata.get("simulation_run_id")
        reason = None
        if not metadata.get("batch_id") or not run:
            reason = "missing_identity"
        elif str(run) in active:
            reason = "active"
        elif not metadata.get("episode_finished_at") and not _json(source / "result.json"):
            reason = "not_finished"
        elif time.time() - max(source.stat().st_mtime, metadata_path.stat().st_mtime) < min_age_s:
            reason = "recently_updated"
        if reason:
            skipped.append({"source": source.name, "reason": reason})
            continue
        relative, updated = result_directory(
            metadata, task=metadata.get("task", "unknown"), database=database
        )
        target = root / relative
        if target.exists() or target.is_symlink() or target.parent.is_symlink():
            skipped.append({"source": source.name, "reason": "destination_exists_or_linked"})
            continue
        updated["previous_result_dir"] = source.name
        moves.append(
            {
                "source": source.name,
                "target": relative.as_posix(),
                "metadata": updated,
                "previous_metadata": metadata_path.read_text(encoding="utf-8"),
            }
        )
    return moves, skipped


def apply_moves(root, database, *, journal, min_age_s=60):
    root = Path(root).resolve()
    lock = root / ".result-layout-migration.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
    moved = []
    try:
        moves, skipped = plan_moves(root, database, min_age_s=min_age_s)
        with Path(journal).open("x", encoding="utf-8") as audit:
            for entry in moves:
                source, target = root / entry["source"], root / entry["target"]
                for path in (source, target):
                    if not path.resolve().is_relative_to(root) or path.is_symlink():
                        raise ValueError("migration path escaped results root")
                # Re-check at the point of mutation; never move an active run.
                if entry["metadata"]["simulation_run_id"] in active_runs(database):
                    skipped.append({"source": entry["source"], "reason": "active"})
                    continue
                if (source / "batch_runtime.json").read_text(encoding="utf-8") != entry[
                    "previous_metadata"
                ]:
                    skipped.append({"source": entry["source"], "reason": "metadata_changed"})
                    continue
                target.parent.mkdir(exist_ok=True)
                if hasattr(os, "geteuid") and os.geteuid() == 0:
                    owner = root.stat()
                    os.chown(target.parent, owner.st_uid, owner.st_gid)
                if target.parent.is_symlink() or target.exists() or target.is_symlink():
                    raise FileExistsError(target)
                audit.write(json.dumps({"stage": "planned", **entry}, ensure_ascii=False) + "\n")
                audit.flush()
                os.fsync(audit.fileno())
                source.rename(target)
                metadata_path = target / "batch_runtime.json"
                temp = target / ".batch_runtime.layout.tmp"
                temp.write_text(
                    json.dumps(entry["metadata"], ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                original_stat = metadata_path.stat()
                temp.chmod(original_stat.st_mode)
                if hasattr(os, "geteuid") and os.geteuid() == 0:
                    os.chown(temp, original_stat.st_uid, original_stat.st_gid)
                temp.replace(metadata_path)
                audit.write(
                    json.dumps(
                        {"stage": "moved", "source": entry["source"], "target": entry["target"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                audit.flush()
                os.fsync(audit.fileno())
                moved.append(entry["target"])
        return moved, skipped
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--journal", help="new audit file; required with --apply")
    args = parser.parse_args()
    if args.apply and not args.journal:
        parser.error("--apply requires --journal")
    if args.apply:
        moves, skipped = apply_moves(args.root, args.database, journal=args.journal)
    else:
        planned, skipped = plan_moves(args.root, args.database)
        moves = [{"source": row["source"], "target": row["target"]} for row in planned]
    print(
        json.dumps(
            {"applied": args.apply, "count": len(moves), "moves": moves, "skipped": skipped},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
