"""Prepare the policy adapter and pinned simulator build dependencies.

Use --policy-only for the control host; omit it before building the simulator.
--source-root reuses existing local dependency repositories without modifying them.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ENV_ROOT = ROOT / "robodojo_env"
POLICY_FILES = (
    "__init__.py", "model.py", "deploy.py", "deploy.yml", "manifest.json", "launch.json",
    "setup_eval_policy_server.sh", "setup_eval_env_client.sh", "eval.sh", "install.sh",
    "download_assets.sh", "README.md",
)
POLICY_PACKAGES = ("robodojo", "slim")

def _require_access(path, mode, requirement):
    if not os.access(path, mode):
        raise PermissionError(f"Policy adapter {requirement}: {path}. Use the file owner to correct its permissions.")


def _require_writable_parent(path):
    parent = path.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not parent.is_dir():
        raise NotADirectoryError(f"Policy adapter parent is not a directory: {parent}")
    _require_access(parent, os.W_OK | os.X_OK, "parent is not writable/searchable")


def prepare_policy(*, check_only=False):
    # Check every package before copying anything, and allow restart to perform
    # the same validation before stopping any running service.
    plans = []
    for package in POLICY_PACKAGES:
        source = ROOT / "console/policy_xpolicylab/package" / package
        target = ENV_ROOT / "XPolicyLab/policy" / package
        if not source.is_dir():
            raise RuntimeError(f"Missing policy package source: {source}")
        if target.exists() and not target.is_dir():
            raise NotADirectoryError(f"Policy adapter target is not a directory: {target}")
        files = []
        for name in POLICY_FILES:
            original, copy = source / name, target / name
            if not original.is_file():
                raise FileNotFoundError(f"Missing policy adapter source file: {original}")
            _require_access(original, os.R_OK, "source is not readable")
            if copy.is_symlink():
                raise RuntimeError(f"Refusing to overwrite symlink: {copy}")
            exists = copy.exists()
            if exists:
                if not copy.is_file():
                    raise ValueError(f"Policy adapter target is not a regular file: {copy}")
                _require_access(copy, os.R_OK, "file is not readable")
                if name.endswith(".sh"):
                    _require_access(copy, os.X_OK, "script is not executable")
                changed = copy.read_bytes() != original.read_bytes()
                if changed:
                    _require_access(copy, os.W_OK, "file needs updating but is not writable")
            else:
                _require_writable_parent(copy)
                changed = True
            files.append((original, copy, exists, changed))
        plans.append((target, files))

    for target, files in plans:
        if check_only:
            print(f"Policy adapter permissions checked: {target}")
            continue
        target.mkdir(parents=True, exist_ok=True)
        for original, copy, existed, changed in files:
            if not existed:
                # Exclusive creation avoids changing another user's file if it
                # appeared after preflight. Only files we create get chmod.
                with original.open("rb") as incoming, copy.open("xb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
                copy.chmod(0o755 if copy.name.endswith(".sh") else 0o644)
            elif changed:
                # In-place copying preserves the existing owner/group/mode.
                shutil.copyfile(original, copy)
        print(f"Policy adapter ready: {target}")

def prepare_dependencies(source_root=None):
    lock = json.loads((ENV_ROOT / "dependencies.lock.json").read_text())
    for name, spec in lock.items():
        target = ENV_ROOT / "third_party" / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            source = str(Path(source_root).resolve() / name) if source_root else spec["url"]
            subprocess.run(["git", "clone", "--no-hardlinks", "--no-checkout", source, str(target)], check=True)
            subprocess.run(["git", "-C", str(target), "checkout", "--detach", spec["commit"]], check=True)
            if source_root:
                subprocess.run(["git", "-C", str(target), "remote", "set-url", "origin", spec["url"]], check=True)
        revision = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
        if revision != spec["commit"]:
            raise RuntimeError(f"{target} is at {revision}; expected {spec['commit']}. Existing checkouts are not overwritten.")
        print(f"{name}: {revision}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-only", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="With --policy-only, check access without writing files")
    parser.add_argument("--source-root", help="existing directory containing IsaacLab/ and curobo/")
    args = parser.parse_args()
    if args.check_only and not args.policy_only:
        parser.error("--check-only requires --policy-only")
    prepare_policy(check_only=args.check_only)
    if not args.policy_only:
        prepare_dependencies(args.source_root)

if __name__ == "__main__":
    main()
