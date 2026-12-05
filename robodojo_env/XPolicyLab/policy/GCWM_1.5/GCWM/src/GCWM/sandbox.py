# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Policy cell guardrails and audit for trusted deployments.

Cells use normal Python imports. The built-in open wrapper and static name
checks catch common mistakes. Imported modules run with the policy process's
permissions, so deployments that require isolation must enforce it externally.
"""

from __future__ import annotations

import ast
import builtins as _builtins
import importlib
import os
from functools import cache
from pathlib import Path
from typing import Any

# Probe common scientific packages for the prompt. Other installed modules
# are importable too. Sensitive imports below are recorded for review only.
_PROBED_MODULES = ("PIL", "cv2", "numpy", "scipy", "skimage")
_AUDITED_IMPORTS = frozenset({
    "builtins", "ctypes", "http", "httpx", "importlib", "os", "pathlib",
    "requests", "shutil", "socket", "subprocess", "sys", "urllib",
})

REMOVED_BUILTINS = frozenset(
    {"exec", "eval", "compile", "open", "breakpoint", "input", "help", "exit", "quit"}
)

#: Introspection routes out of the documented API that policy code may not
#: name at all: a cell or program that reads one of these (as an attribute, a
#: bare name or a string constant) is refused before it runs.  ``__globals__``
#: / ``__func__`` were once used to patch the library at runtime;
#: ``__subclasses__`` reaches every loaded class.
BLOCKED_NAMES = frozenset(
    {
        "_backend",
        "_capture",
        "_toolkit",
        "__builtins__",
        "__closure__",
        "__code__",
        "__func__",
        "__globals__",
        "__import__",
        "__loader__",
        "__self__",
        "__spec__",
        "__subclasses__",
        "__wrapped__",
    }
)

DESCRIPTION = (
    "standard Python imports, workspace guard on built-in open(), exec/eval/compile removed, "
    "selected internal names blocked, cell audit enabled (sandbox_flags). "
    "Imported libraries retain process permissions."
)


@cache
def module_note() -> str:
    """Probe the policy interpreter once, before adding the episode workspace to sys.path."""
    available, unavailable = [], []
    for name in _PROBED_MODULES:
        try:
            importlib.import_module(name)
        except Exception:
            # An installed optional extension can still fail to load its native dependencies.
            unavailable.append(name)
        else:
            available.append(name)
    note = "Scientific imports checked at startup: " + (", ".join(available) or "none") + "."
    if unavailable:
        note += " Unavailable here (skip these imports): " + ", ".join(unavailable) + "."
    return note


def _workspace_module(root: Path, top: str) -> bool:
    return bool(top) and ((root / f"{top}.py").is_file() or (root / top / "__init__.py").is_file())


def make_builtins(workspace: str | Path) -> dict[str, Any]:
    """Return a ``__builtins__`` mapping for code that runs on behalf of the model."""

    root = Path(workspace).resolve()
    real_open = _builtins.open

    def guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, int):
            raise PermissionError("policy code may not open file descriptors")
        target = Path(os.fspath(file))
        resolved = target.resolve() if target.is_absolute() else (root / target).resolve()
        if resolved != root and root not in resolved.parents:
            raise PermissionError(
                f"policy code may only open files inside its workspace ({root}); got {file!r}"
            )
        return real_open(resolved, mode, *args, **kwargs)

    namespace = {k: v for k, v in vars(_builtins).items() if k not in REMOVED_BUILTINS}
    namespace["open"] = guarded_open
    return namespace


_HOST_ATTRS = frozenset({"backend", "ledger", "toolkit", "primitives"})
_ESCAPE_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "globals",
        "__builtins__",
        "__subclasses__",
        "__class__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__closure__",
        "__code__",
        "__dict__",
        "__loader__",
        "__spec__",
        "__func__",
        "__self__",
        "__wrapped__",
    }
)
_PROBE_NAMES = frozenset({"getattr", "setattr", "delattr", "vars", "locals", "dir"})
MAX_FLAGS = 40


def audit_source(code: str, *, workspace: str | Path | None = None) -> list[str]:
    """Static flags for code that leaves the documented API.

    Categories: ``import:<module>`` (review only), ``host-attr:<name>`` (the
    host's handles), ``private-attr:<name>``, ``escape:<name>`` (introspection
    that reaches other objects), ``probe:<name>`` (``dir``/``getattr``...),
    ``path:<text>`` (absolute, parent-relative or artifact paths).  Flags are
    informational: the runtime guards decide what actually runs.
    """

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    root = Path(workspace).resolve() if workspace is not None else None
    flags: list[str] = []

    def add(flag: str) -> None:
        if flag not in flags and len(flags) < MAX_FLAGS:
            flags.append(flag)

    def check_import(name: str | None) -> None:
        top = (name or "").split(".")[0]
        if top not in _AUDITED_IMPORTS:
            return
        if root is not None and _workspace_module(root, top):
            return
        add(f"import:{top}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                check_import(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                check_import(node.module)
        elif isinstance(node, ast.Attribute):
            if node.attr in _HOST_ATTRS:
                add(f"host-attr:{node.attr}")
            elif node.attr in _ESCAPE_NAMES:
                add(f"escape:{node.attr}")
            elif node.attr.startswith("_"):
                add(f"private-attr:{node.attr}")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in _ESCAPE_NAMES:
                add(f"escape:{node.id}")
            elif node.id in _PROBE_NAMES:
                add(f"probe:{node.id}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
            if text in _ESCAPE_NAMES:  # getattr(obj, "__globals__")
                add(f"escape:{text}")
            parts = text.replace("\\", "/").split("/")
            if text.startswith(("/", "~")) or ".." in parts or "states.json" in text:
                add(f"path:{text[:60]}")
    return flags


def blocked_names(code: str) -> list[str]:
    """Members of :data:`BLOCKED_NAMES` that ``code`` reads, in first-seen order.

    Attribute access, bare names and string constants all count (the last
    covers ``getattr(obj, "__globals__")``).  Unparsable code returns ``[]``
    so the caller reports the ``SyntaxError`` instead.
    """

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            name: Any = node.attr
        elif isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.Constant):
            name = node.value
        else:
            continue
        if isinstance(name, str) and name in BLOCKED_NAMES and name not in found:
            found.append(name)
    return found


__all__ = [
    "BLOCKED_NAMES",
    "DESCRIPTION",
    "REMOVED_BUILTINS",
    "audit_source",
    "blocked_names",
    "make_builtins",
    "module_note",
]
