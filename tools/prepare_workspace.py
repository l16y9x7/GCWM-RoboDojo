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

def prepare_policy():
    for package in POLICY_PACKAGES:
        source = ROOT / "console/policy_xpolicylab/package" / package
        target = ENV_ROOT / "XPolicyLab/policy" / package
        if not source.is_dir():
            raise RuntimeError(f"Missing policy package source: {source}")
        target.mkdir(parents=True, exist_ok=True)
        for name in POLICY_FILES:
            original, copy = source / name, target / name
            if copy.is_symlink():
                raise RuntimeError(f"Refusing to overwrite symlink: {copy}")
            existed = copy.exists()
            is_script = name.endswith(".sh")
            mode = 0o755 if is_script else 0o644
            required_access = os.R_OK | (os.X_OK if is_script else 0)
            # Shared files may be usable even when this user cannot chmod them.
            if existed and not os.access(copy, required_access):
                copy.chmod(mode)
            if not existed or copy.read_bytes() != original.read_bytes():
                shutil.copyfile(original, copy)
            if not existed:
                copy.chmod(mode)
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
    parser.add_argument("--source-root", help="existing directory containing IsaacLab/ and curobo/")
    args = parser.parse_args()
    prepare_policy()
    if not args.policy_only:
        prepare_dependencies(args.source_root)

if __name__ == "__main__":
    main()
