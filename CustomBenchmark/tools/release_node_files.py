"""Check/apply/rollback exactly two staged 63 agent files as an authorized owner.

No escalation, service control, environment edits, or runtime API calls occur.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile

ROOT = Path("/data3/RoboDojoGo")
ALLOWED = {"sim_node/agent.py", "core/benchmark_registry.py"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def inside(root, relative):
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts or "\\" in relative:
        raise ValueError("Unsafe release path")
    path = root.joinpath(*rel.parts)
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Release path leaves its root or is a symlink")
    return path


def plan(stage, action):
    manifest = json.loads((stage / "release_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("conflicts") or manifest.get("remote_root") != str(ROOT):
        raise ValueError("Unresolved merge or wrong target root")
    if str(ROOT.resolve()) != manifest.get("remote_root_resolved"):
        raise ValueError("Target root resolution has changed")
    files = manifest.get("files", [])
    if len(files) != 2 or {row["path"] for row in files} != ALLOWED:
        raise ValueError("Release must contain exactly the two approved agent files")
    if digest(stage / "release_node_files.py") != manifest.get("apply_script_sha256"):
        raise ValueError("Staged apply script does not match its reviewed manifest")
    rows = []
    for row in files:
        relative = row["path"]
        target = inside(ROOT, relative)
        candidate = inside(stage / "candidate", relative)
        backup = inside(stage / "backup", relative)
        old, new = row["expected_sha256"], row["candidate_sha256"]
        if digest(candidate) != new or (old is not None and digest(backup) != old):
            raise ValueError("Candidate or backup bytes differ from manifest: " + relative)
        if target.exists() and not target.is_file():
            raise ValueError("Target is not a regular file")
        current = digest(target)
        if current not in {old, new}:
            raise RuntimeError("Live file changed after staging; merge again: " + relative)
        wanted = old if action == "rollback" else new
        source = backup if action == "rollback" else candidate
        rows.append((target, source, wanted, current, row.get("original_metadata")))
    return rows


def atomic_write(target, data, metadata):
    # Existing parents already belong to the verified live import tree.
    if not target.parent.is_dir():
        raise RuntimeError("Target package directory is missing")
    reference = target.stat() if target.exists() else target.parent.stat()
    metadata = metadata or {"uid": reference.st_uid, "gid": reference.st_gid,
                            "mode": stat.S_IMODE(reference.st_mode) if target.exists() else 0o644}
    fd, name = tempfile.mkstemp(prefix=".custombenchmark-node-", dir=target.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if hasattr(os, "chown"):
            os.chown(temporary, metadata["uid"], metadata["gid"])
        temporary.chmod(metadata["mode"])
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def apply(stage, action="check"):
    rows = plan(stage, action)
    if action == "check":
        return {"checked": len(rows), "changed": 0, "action": "check"}
    for target, source, wanted, current, metadata in rows:
        if wanted != current and (not os.access(target.parent, os.W_OK)
                                  or (target.exists() and not os.access(target, os.W_OK))):
            raise PermissionError("Apply as the authorized service owner/administrator")
    changed = 0
    for target, source, wanted, current, metadata in rows:
        if digest(target) != current:
            raise RuntimeError("Live bytes changed during apply; stopped: " + str(target))
        if wanted == current:
            continue
        if wanted is None:
            target.unlink()  # Only this release's newly added, hash-matched registry.
        else:
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != wanted:
                raise RuntimeError("Staging source changed during apply")
            atomic_write(target, data, metadata)
        if digest(target) != wanted:
            raise RuntimeError("Post-write SHA256 mismatch")
        changed += 1
    return {"checked": len(rows), "changed": changed, "action": action,
            "env_changed": False, "services_restarted": False, "batches_created": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--action", choices=("check", "apply", "rollback"), default="check")
    args = parser.parse_args()
    print(json.dumps(apply(args.stage.resolve(), args.action)))


if __name__ == "__main__":
    main()
