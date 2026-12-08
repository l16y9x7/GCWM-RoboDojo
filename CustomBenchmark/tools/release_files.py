"""Check/apply/roll back a staged console release as the service administrator.

Does not elevate privileges, restart services, change ownership or create tasks.
All original and candidate hashes are checked before any production write.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def inside(root, relative):
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts or "\\" in relative:
        raise ValueError("Invalid release path")
    path = root.joinpath(*rel.parts)
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError("Release path escapes its root or is a symlink")
    return path


def plan(stage, action):
    manifest = json.loads((stage / "release_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("conflicts"):
        raise RuntimeError("Release has unresolved conflicts")
    root = Path(manifest["remote_root"])
    rows = []
    seen = set()
    for item in manifest["files"]:
        rel = item["path"]
        if rel in seen or not (rel.startswith("console/") or rel == "CustomBenchmark/manifest.json"):
            raise ValueError("Duplicate or out-of-scope release path")
        seen.add(rel)
        target = inside(root, rel)
        candidate = inside(stage / "candidate", rel)
        backup = inside(stage / "backup", rel)
        old, new = item["expected_sha256"], item["candidate_sha256"]
        if digest(candidate) != new or (old is not None and digest(backup) != old):
            raise RuntimeError("Staging content does not match the manifest: " + rel)
        if target.exists() and not target.is_file():
            raise RuntimeError("Production target is not a regular file: " + rel)
        current = digest(target)
        # Accept both states to make retries after an interrupted apply safe.
        if current not in {old, new}:
            raise RuntimeError("Production changed after staging; merge again: " + rel)
        wanted = old if action == "rollback" else new
        rows.append((target, backup if action == "rollback" else candidate, wanted, current))
    return rows


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
    fd, name = tempfile.mkstemp(prefix=".custombenchmark-release-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def apply(stage, action="check"):
    rows = plan(stage, action)
    if action == "check":
        return {"checked": len(rows), "changed": 0}
    for target, source, wanted, prior in rows:
        if wanted == prior:
            continue
        # Directory replacement must not bypass a read-only production file.
        if target.exists() and not os.access(target, os.W_OK):
            raise PermissionError("Use the service owner to update: " + str(target))
        parent = target.parent
        while not parent.exists():
            parent = parent.parent
        if not os.access(parent, os.W_OK):
            raise PermissionError("Use the service owner to create files in: " + str(parent))
    changed = 0
    for target, source, wanted, prior in rows:
        if digest(target) != prior:
            raise RuntimeError("Production changed during release; stopped: " + str(target))
        if wanted == prior:
            continue
        if wanted is None:
            target.unlink()  # Only a newly added, hash-matched release file.
        else:
            atomic_write(target, source.read_bytes())
        if digest(target) != wanted:
            raise RuntimeError("Post-write verification failed: " + str(target))
        changed += 1
    return {"checked": len(rows), "changed": changed, "action": action,
            "services_restarted": False, "batches_created": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--action", choices=("check", "apply", "rollback"), default="check")
    args = parser.parse_args()
    print(json.dumps(apply(args.stage.resolve(), args.action)))


if __name__ == "__main__":
    main()
