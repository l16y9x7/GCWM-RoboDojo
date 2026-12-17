"""Identify a policy and the sibling packages it loads in the same process."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


_SUFFIXES = {".py", ".sh", ".json", ".yml", ".yaml", ".toml", ".lock", ".md"}
_IGNORED = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}


def read_manifest(package: Path) -> dict:
    path = package / "manifest.json"
    if not path.is_file():
        raise ValueError(f"missing manifest.json: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain an object")
    return value


def package_roots(package: Path, manifest: dict) -> tuple[Path, ...]:
    """Resolve transitive dependencies inside one policy catalog, once per name."""
    package = package.resolve()
    roots = {package}

    def visit(parent: Path, metadata: dict) -> None:
        names = metadata.get("code_dependencies", [])
        if not isinstance(names, list):
            raise ValueError("manifest code_dependencies must be an array of sibling names")
        for name in names:
            if not isinstance(name, str) or not re.fullmatch(r"[\w-][\w.-]*", name):
                raise ValueError(f"invalid code_dependencies package name: {name!r}")
            sibling = package.parent / name
            if sibling.resolve() != sibling or not sibling.is_dir() or sibling == parent:
                raise ValueError(f"code_dependencies requires a sibling directory: {name}")
            if sibling in roots:
                continue
            roots.add(sibling)
            if (sibling / "manifest.json").is_file():
                visit(sibling, read_manifest(sibling))

    visit(package, manifest)
    return (package, *sorted(roots - {package}))


@dataclass(frozen=True)
class PackageRevision:
    revision: str
    dependencies: tuple[str, ...]
    has_launch_profile: bool

    def launch_code(self, package: Path) -> dict:
        """Capture Git provenance only on process launch. Reuse is content-based."""
        paths = (package.name, *self.dependencies)
        code = dict(revision=self.revision, dependencies=list(self.dependencies),
                    git_commit=None, git_source_commit=None, git_dirty=None)

        def git(*args: str) -> str:
            return subprocess.check_output(
                ["git", "--no-optional-locks", "--literal-pathspecs", *args, "--", *paths],
                cwd=package.parent, stderr=subprocess.DEVNULL, timeout=5,
            ).decode("utf-8", errors="replace").strip()

        try:
            status = git("status", "--porcelain=v2", "--branch", "--no-ahead-behind")
            head = re.search(r"^# branch\.oid ([0-9a-f]+)$", status, re.MULTILINE)
            code["git_dirty"] = any(not line.startswith("# ") for line in status.splitlines())
            if head:
                code["git_commit"] = head[1]
                # A deployment merge may have a different HEAD from the source change.
                code["git_source_commit"] = git("log", "-1", "--format=%H", head[1]) or None
        except (OSError, subprocess.SubprocessError):
            pass  # Exported packages also have a verifiable content revision.
        return code


def package_revision(package: Path) -> PackageRevision:
    roots = package_roots(package, read_manifest(package))
    digest = hashlib.sha256()

    def fail(error: OSError) -> None:
        raise error  # Do not accept a partial snapshot of an unreadable package.

    for root in roots:
        for directory, dirs, files in os.walk(root, onerror=fail):
            dirs[:] = sorted(set(dirs) - _IGNORED)
            for name in sorted(files):
                path = Path(directory) / name
                if name != ".env" and path.suffix not in _SUFFIXES:
                    continue
                if not path.is_file():
                    raise ValueError(f"invalid policy file: {path}")
                relative = path.relative_to(root)
                # A NUL-terminated, namespaced path and a fixed-size hash are unambiguous.
                digest.update(f"{root.name}/{relative.as_posix()}\0".encode())
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return PackageRevision(digest.hexdigest(), tuple(p.name for p in roots[1:]),
                           (package / "launch.json").is_file())
