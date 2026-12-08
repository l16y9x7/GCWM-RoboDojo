"""Read/merge/stage two host-agent files; never apply, configure, or restart them."""
from __future__ import annotations

import ast
import difflib
import getpass
import hashlib
import json
from pathlib import Path
import posixpath
import shlex
import stat
import subprocess
import tempfile

import paramiko

PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "outputs/custombenchmark_node_release_20261208"
REMOTE = "/data3/RoboDojoGo"
STAGE = "/data2/skylar/custom-benchmark/deploy_staging/node-release-20261208"
PATHS = {"console/sim_node/agent.py": "sim_node/agent.py",
         "console/core/benchmark_registry.py": "core/benchmark_registry.py"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(data):
    return data.decode("utf-8").replace("\r\n", "\n")


def mkdirs(sftp, path):
    # Only this newly allocated data-root subtree is writable by this tool.
    root = "/data2/skylar/custom-benchmark"
    if path != root and not path.startswith(root + "/"):
        raise RuntimeError("Staging path leaves independent data root")
    try:
        info = sftp.lstat(path)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise RuntimeError("Staging directory must not be a symlink or file")
        if not sftp.normalize(path).startswith(root + "/") and sftp.normalize(path) != root:
            raise RuntimeError("Staging directory resolves outside data root")
    except FileNotFoundError:
        mkdirs(sftp, posixpath.dirname(path))
        sftp.mkdir(path)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    password = getpass.getpass("63 SSH password (not saved): ")
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect("192.168.100.63", username="slim", password=password,
                   look_for_keys=False, allow_agent=False, timeout=15)
    password = None
    rows, diffs, conflicts = [], [], []
    try:
        sftp = client.open_sftp()
        resolved_root = sftp.normalize(REMOTE)
        if resolved_root != REMOTE:
            raise RuntimeError("Unexpected resolved node checkout path")
        for source, relative in PATHS.items():
            local = (PROJECT / source).read_bytes()
            target = REMOTE + "/" + relative
            metadata = None
            try:
                info = sftp.lstat(target)
                if not stat.S_ISREG(info.st_mode):
                    raise RuntimeError("Node target must be a regular file")
                if sftp.normalize(target) != target:
                    raise RuntimeError("Node target has unexpected path resolution")
                with sftp.open(target, "rb") as stream:
                    remote = stream.read()
                metadata = {"uid": info.st_uid, "gid": info.st_gid, "mode": stat.S_IMODE(info.st_mode)}
            except FileNotFoundError:
                remote = None
            base_proc = subprocess.run(["git", "show", "HEAD:" + source], cwd=PROJECT, capture_output=True)
            base = base_proc.stdout if base_proc.returncode == 0 else None
            if remote is None or normalized(remote) == normalized(local):
                candidate = local
                strategy = "add" if remote is None else "already_matches"
                if remote is None and base is not None:
                    conflicts.append(relative + ": tracked remote file unexpectedly missing")
            elif base is None:
                candidate, strategy = local, "untracked_conflict"
                conflicts.append(relative + ": new file already exists with different content")
            elif normalized(remote) == normalized(base):
                candidate, strategy = local, "remote_matches_HEAD"
            else:
                strategy = "three_way_merge"
                with tempfile.TemporaryDirectory(dir=OUTPUT) as directory:
                    files = [Path(directory) / name for name in ("remote", "base", "local")]
                    for file, data in zip(files, (remote, base, local)):
                        file.write_text(normalized(data), encoding="utf-8", newline="\n")
                    merged = subprocess.run(["git", "merge-file", "-p", *map(str, files)], capture_output=True)
                    candidate = merged.stdout
                    if merged.returncode:
                        conflicts.append(relative + ": three-way merge requires review")
            if not conflicts:
                ast.parse(normalized(candidate), filename=relative)
            for folder, data in (("candidate", candidate), ("backup", remote), ("base", base)):
                if data is not None:
                    out = OUTPUT / folder / relative
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(data)
            rows.append({"path": relative, "local_source": source, "local_sha256": sha(local),
                         "base_sha256": sha(base) if base is not None else None,
                         "expected_sha256": sha(remote) if remote is not None else None,
                         "candidate_sha256": sha(candidate), "bytes": len(candidate),
                         "original_metadata": metadata, "merge": strategy})
            diffs.extend(difflib.unified_diff(normalized(remote or b"").splitlines(True), normalized(candidate).splitlines(True),
                                            fromfile="remote/" + relative, tofile="candidate/" + relative))
        manifest = {"remote_root": REMOTE, "remote_root_resolved": resolved_root, "remote_stage": STAGE,
                    "files": rows, "conflicts": conflicts, "live_files_changed": False,
                    "env_changed": False, "services_restarted": False, "batches_created": False}
        script = Path(__file__).with_name("release_node_files.py").read_bytes()
        manifest["apply_script_sha256"] = sha(script)
        (OUTPUT / "release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        (OUTPUT / "changes.diff").write_text("".join(diffs), encoding="utf-8", newline="\n")
        (OUTPUT / "release_node_files.py").write_bytes(script)
        (OUTPUT / "DEPLOY.txt").write_text(
            "PREPARED ONLY: live code, env, services and actual batches are untouched.\n"
            "Review changes.diff and release_manifest.json before applying.\n"
            "Run from this stage as the authorized 63 administrator:\n"
            "  sudo /usr/bin/python3.11 release_node_files.py --action check\n"
            "  sudo /usr/bin/python3.11 release_node_files.py --action apply\n"
            "The script validates all original/candidate hashes before writing exactly two code files.\n"
            "Existing file owner/group/mode are preserved. No service restart is performed.\n"
            "Wait for the 211 owner to publish/restart web+scheduler+policy-access, then follow the separate\n"
            "single-node router activation plan. Current agent runtime URL stays at port 25600.\n"
            "Agent unit: robodojo-sim63-node.service; cwd /data3/RoboDojoGo.\n"
            "Rollback only these two code files: sudo /usr/bin/python3.11 release_node_files.py --action rollback\n"
            "No .env, SQLite journal, policy file, Docker container, or GPU pool is changed by this tool.\n",
            encoding="utf-8", newline="\n")
        if conflicts:
            print(json.dumps({"ready": False, "conflicts": conflicts, "output": str(OUTPUT)}))
            raise SystemExit(1)
        stage_files = [OUTPUT / folder / row["path"] for row in rows for folder in ("candidate", "backup", "base")
                       if (OUTPUT / folder / row["path"]).is_file()]
        stage_files += [OUTPUT / name for name in ("release_manifest.json", "changes.diff", "release_node_files.py", "DEPLOY.txt")]
        mkdirs(sftp, STAGE)
        uploaded = []
        for file in stage_files:
            destination = STAGE + "/" + file.relative_to(OUTPUT).as_posix()
            mkdirs(sftp, posixpath.dirname(destination))
            try:
                if stat.S_ISLNK(sftp.lstat(destination).st_mode):
                    raise RuntimeError("Refusing to overwrite staging symlink")
            except FileNotFoundError:
                pass
            sftp.put(str(file), destination)
            with sftp.open(destination, "rb") as stream:
                if sha(stream.read()) != sha(file.read_bytes()):
                    raise RuntimeError("Uploaded staging hash mismatch")
            uploaded.append({"path": destination, "sha256": sha(file.read_bytes())})
        # This check reads exact live hashes and staged backups; it performs no write.
        stdin, stdout, stderr = client.exec_command(
            "/usr/bin/python3.11 " + shlex.quote(STAGE + "/release_node_files.py") + " --action check", timeout=20)
        checked, error = stdout.read().decode(), stderr.read().decode()
        if stdout.channel.recv_exit_status():
            raise RuntimeError("Remote read-only release check failed: " + error[-2000:])
        receipt = {"ready": True, "stage": STAGE, "files": rows, "uploaded": uploaded,
                   "read_only_check": json.loads(checked), "live_files_changed": False,
                   "env_changed": False, "services_restarted": False}
        (OUTPUT / "stage_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({"ready": True, "stage": STAGE, "conflicts": conflicts,
                          "read_only_check": receipt["read_only_check"], "files": rows}))
    finally:
        client.close()


if __name__ == "__main__":
    main()
