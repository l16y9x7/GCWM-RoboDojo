"""Prepare a reviewable console release; never overwrites or restarts live services.

Fetch current target bytes and merge the local console patch onto that snapshot.
Store candidate, exact preconditions, backups and unified diff in a staging tree.
"""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import posixpath
import shutil
import subprocess
import tempfile

import paramiko

PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "outputs/custombenchmark_console_release_20261208"
REMOTE = "/data4/robodojo/GCWM-RoboDojo"
STAGE = REMOTE + "/console/.releases/custombenchmark-20261208"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(data):
    return data.decode("utf-8").replace("\r\n", "\n")


def mkdirs(sftp, directory):
    parent = posixpath.dirname(directory)
    if parent and parent != directory:
        try:
            sftp.stat(parent)
        except FileNotFoundError:
            mkdirs(sftp, parent)
    try:
        sftp.mkdir(directory)
    except OSError:
        if not sftp.stat(directory):
            raise


def main():
    changed = subprocess.check_output(["git", "diff", "--name-only", "--", "console"], cwd=PROJECT, text=True).splitlines()
    paths = [p for p in changed if "/tests/" not in p and p.endswith((".py", ".js", ".json"))]
    paths += ["console/core/benchmark_registry.py", "console/BENCHMARKS.md", "CustomBenchmark/manifest.json"]
    paths = sorted(set(paths))
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect("211.137.21.33", port=3222, username="slim", timeout=15)
    report, diffs, conflicts = [], [], []
    OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        sftp = client.open_sftp()
        for rel in paths:
            local = (PROJECT / rel).read_bytes()
            try:
                with sftp.open(REMOTE + "/" + rel, "rb") as stream:
                    remote = stream.read()
            except FileNotFoundError:
                remote = None
            base_proc = subprocess.run(["git", "show", "HEAD:" + rel], cwd=PROJECT, capture_output=True)
            base = base_proc.stdout if base_proc.returncode == 0 else None
            if remote is None or normalized(remote) == normalized(local):
                candidate = local
                if remote is None and base is not None:
                    conflicts.append(rel + ": tracked production file unexpectedly missing")
            elif base is None:
                conflicts.append(rel + ": untracked target already contains different content")
                candidate = local
            elif normalized(base) == normalized(remote):
                candidate = local
            else:
                with tempfile.TemporaryDirectory(dir=OUTPUT) as temporary:
                    names = [Path(temporary) / name for name in ("remote", "base", "local")]
                    for path, data in zip(names, (remote, base, local)):
                        path.write_text(normalized(data), encoding="utf-8", newline="\n")
                    merged = subprocess.run(["git", "merge-file", "-p", *map(str, names)], capture_output=True)
                    candidate = merged.stdout
                    if merged.returncode != 0:
                        conflicts.append(rel + ": three-way merge needs review")
            for directory, data in (("candidate", candidate), ("backup", remote)):
                if data is not None:
                    path = OUTPUT / directory / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
            report.append({"path": rel, "expected_sha256": sha(remote) if remote is not None else None,
                           "candidate_sha256": sha(candidate), "bytes": len(candidate)})
            diffs.extend(difflib.unified_diff(normalized(remote or b"").splitlines(True), normalized(candidate).splitlines(True),
                                            fromfile="remote/" + rel, tofile="candidate/" + rel))
        manifest = {"remote_root": REMOTE, "remote_stage": STAGE, "files": report, "conflicts": conflicts,
                    "live_files_changed": False, "services_restarted": False, "batches_created": False}
        (OUTPUT / "release_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (OUTPUT / "changes.diff").write_text("".join(diffs), encoding="utf-8")
        shutil.copyfile(Path(__file__).with_name("release_files.py"), OUTPUT / "release_files.py")
        (OUTPUT / "DEPLOY.txt").write_text(
            "Prepared release only. No production files or services have been changed.\n"
            "Run as the existing service owner/administrator; this tool never elevates privileges.\n"
            "1. Review release_manifest.json and changes.diff.\n"
            "2. python3 release_files.py --action check\n"
            "3. python3 release_files.py --action apply\n"
            "4. Reload web, scheduler and policy-access with their existing owner/supervisor.\n"
            "   Preserve environment files and database paths. Do not restart model/SAM3.\n"
            "5. Verify /api/benchmarks and coordinate the 63 single-node GPU handoff per BENCHMARKS.md.\n"
            "Rollback: python3 release_files.py --action rollback; reload those services.\n"
            "Interrupted apply can be retried. Unexpected production edits fail closed.\n"
            "No real batch or policy is created by these commands.\n", encoding="utf-8")
        if conflicts:
            print(json.dumps({"ready": False, "conflicts": conflicts, "output": str(OUTPUT)}))
            raise SystemExit(1)
        stage_files = [OUTPUT / folder / item["path"] for item in report
                       for folder in ("candidate", "backup")
                       if folder == "candidate" or item["expected_sha256"] is not None]
        stage_files += [OUTPUT / name for name in ("release_manifest.json", "changes.diff", "release_files.py", "DEPLOY.txt")]
        for path in stage_files:
            destination = STAGE + "/" + path.relative_to(OUTPUT).as_posix()
            mkdirs(sftp, posixpath.dirname(destination))
            sftp.put(str(path), destination)
            with sftp.open(destination, "rb") as stream:
                if sha(stream.read()) != sha(path.read_bytes()):
                    raise RuntimeError("Stage hash mismatch: " + destination)
        print(json.dumps({"ready": True, "files": len(report), "stage": STAGE,
                          "live_files_changed": False, "services_restarted": False}))
    finally:
        client.close()


if __name__ == "__main__":
    main()
