"""Live Lite Python bindings and their cell sources."""

import ast
import linecache
import re
from contextlib import contextmanager
from inspect import CO_VARARGS, CO_VARKEYWORDS
from io import StringIO
from types import FunctionType
from uuid import uuid4

from .lite_summary import _json, _records

_PRELOADED = {"robo", "np", "numpy", "math", "time", "display", "log", "recall"}
_FUNCTION = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda


def _hint(node):
    """Summarize direct tool calls, never literals, defaults or nested definitions."""
    pending = [node.body] if isinstance(node, ast.Lambda) else node.body[::-1]
    calls = {}
    fields = ""
    while pending:
        part = pending.pop()
        if isinstance(part, _FUNCTION | ast.ClassDef):
            continue
        if isinstance(part, ast.Call):
            fn = part.func
            if (isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name)
                    and fn.value.id in {"robo", "plan", "verify"} and not fn.attr.startswith("_")):
                calls[f"{fn.value.id}.{fn.attr}"] = None
            elif isinstance(fn, ast.Name) and fn.id == "dict" and not fields:
                fields = ",".join(k.arg for k in part.keywords[:3] if k.arg)
        pending.extend(reversed(list(ast.iter_child_nodes(part))))
    if calls:
        # Long helpers often read state and run previews before the final operation.
        return ("…," if len(calls) > 2 else "") + ",".join(list(calls)[-2:])
    return f"dict({fields})" if fields else ""


def _recipe(node):
    """Definition-time source of short numeric helpers. Never stringify live defaults."""
    if not isinstance(node, ast.FunctionDef) or node.decorator_list:
        return ""
    # The source is already public to this actor. Exclude arbitrary strings,
    # comments, docstrings and code that might be confused with a new instruction.
    safe_literals = {"line", "auto", "joint", "left", "right", "pitch", "yaw", "roll",
                     "cam_head", "cam_left_wrist", "cam_right_wrist"}
    for part in ast.walk(node):
        if isinstance(part, ast.Constant) and not (
            isinstance(part.value, (int, float)) or part.value is None
            or isinstance(part.value, str) and part.value in safe_literals
        ):
            return ""
    try:
        text = ast.unparse(node)
    except (ValueError, RecursionError, OverflowError):
        return ""
    return text if len(text.encode("utf8", "replace")) <= 360 else ""


class CellSources:
    """Make inspect.getsource work for policy helpers without reading mutable files."""

    def __init__(self):
        # linecache is process-wide. Independent sessions all start at cell 1.
        self._suffix = f"@{uuid4().hex}>"
        self._sources = {}
        self._hints = {}
        self._recipes = {}

    def hint(self, code):
        return self._hints.get((code.co_filename, code.co_firstlineno, code.co_name), "")

    def recipe(self, code):
        return self._recipes.get((code.co_filename, code.co_firstlineno, code.co_name), "")

    def display(self, text):
        return text.replace(self._suffix, ">")

    @contextmanager
    def active(self, index, code, tree):
        filename = f"<cell {index}{self._suffix}"
        definitions = [n for n in ast.walk(tree) if isinstance(n, _FUNCTION)]
        if definitions:
            for node in definitions:
                first = (getattr(node, "decorator_list", None) or [node])[0]
                key = filename, first.lineno, getattr(node, "name", "<lambda>")
                # Multiple anonymous functions can share the same source line.
                self._hints[key] = "" if key in self._hints else _hint(node)
                if isinstance(node, ast.FunctionDef) and node.end_lineno - node.lineno < 12:
                    self._recipes[key] = _recipe(node)
            lines = StringIO(code, newline=None).readlines()
            if not lines[-1].endswith("\n"):
                lines[-1] += "\n"
            self._sources[filename] = (len(code), None, lines, filename)
        # A later cell may still use a previous definition via an alias or closure.
        try:
            linecache.cache.update(self._sources)
            yield filename
        finally:
            for name in self._sources:
                linecache.cache.pop(name, None)


def _parameters(fn: FunctionType) -> str:
    # Never inspect user annotations, unwrap decorators or render default values.
    code = fn.__code__
    names = code.co_varnames
    n = code.co_argcount
    end = n + code.co_kwonlyargcount
    defaults = fn.__defaults__
    required = n - (tuple.__len__(defaults) if defaults is not None else 0)
    kw = fn.__kwdefaults__
    optional = {k for k in dict.keys(kw) if type(k) is str} if kw is not None else set()
    parts = [name if i < required else name + "=..." for i, name in enumerate(names[:n])]
    if code.co_posonlyargcount:
        parts.insert(code.co_posonlyargcount, "/")
    if code.co_flags & CO_VARARGS:
        parts.append("*" + names[end])
        end += 1
    elif code.co_kwonlyargcount:
        parts.append("*")
    for name in names[n:n + code.co_kwonlyargcount]:
        parts.append(name + "=..." if name in optional else name)
    if code.co_flags & CO_VARKEYWORDS:
        parts.append("**" + names[end])
    return ",".join(parts)


def _fit(items, budget):
    kept = []
    for item in items:
        size = len(item.encode()) + 1
        if size <= budget:
            kept.append(item)
            budget -= size
    return " ".join(kept)


def _recent(messages, definitions=None):
    """Only prioritize references. A transcript alone never creates a binding."""
    seen = {}
    turns = [m for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
    for i, message in enumerate(turns[-9:], 1):
        for call in _records(message.get("tool_calls")):
            fn = _json(call.get("function"))
            if fn.get("name") != "python":
                continue
            code = _json(fn.get("arguments")).get("code")
            if not isinstance(code, str):
                continue
            try:
                tree = ast.parse(code)
            except (SyntaxError, ValueError, RecursionError):
                continue
            for part in ast.walk(tree):
                if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Load):
                    seen[part.id] = i
                if definitions is not None and isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    definitions.add(part.name)
    return seen


def _index(functions, variables, messages):
    used = _recent(messages) if messages else {}
    ordered = sorted(functions, key=lambda f: (used.get(f[1], 0), f[0]), reverse=True)
    # Keep signatures ahead of optional call hints under the same byte ceiling.
    remaining = 710 if messages else 510
    selected = []
    for number, name, params, hint in ordered:
        text = f"{name}({params})@{number:03d}"
        cost = len(text.encode()) + 1
        if cost <= remaining:
            selected.append((text, hint))
            remaining -= cost
    parts = []
    for text, hint in selected:
        suffix = f"→{hint}" if messages and hint else ""
        cost = len(suffix.encode())
        if cost <= min(remaining, 48):
            text += suffix
            remaining -= cost
        parts.append(text)
    helpers = " ".join(parts)
    names = _fit(variables, min(360, (955 if messages else 740) - len(helpers.encode())))
    lines = []
    if helpers:
        calls = ", → calls" if "→" in helpers else ""
        lines.append(f"Python helpers (@NNN in cell_NNN.py{calls})  {helpers}")
    if names:
        lines.append(f"Python names (values may be stale)  {names}")
    return "\n".join(lines)


def _restore(recipes, recent, budget=520):
    """Show complete archived definitions only for helpers active at the cut."""
    selected = []
    visible = set()
    used = _recent(recent, visible)
    for name in sorted(used, key=used.get, reverse=True):
        source = recipes.get(name)
        if not source or name in visible or len(source.encode()) + 1 > budget:
            continue
        selected.append(source)
        budget -= len(source.encode()) + 1
        if len(selected) == 3:
            break
    if not selected:
        return ""
    return "Existing helper source (globals may change)\n" + "\n".join(selected)


def workspace_index(toolkit, messages=None, *, recent=None) -> str:
    """Show live bindings with optional call hints at a Lite history cut."""
    namespace = getattr(toolkit, "_globals", None)
    if type(namespace) is not dict:
        return ""
    functions, variables, recipes = [], [], {}
    important = {"plan", "verify", "ids"}
    sources = getattr(toolkit, "_cell_sources", None)
    for name, value in reversed(namespace.items()):
        if type(name) is not str or not name.isidentifier() or name.startswith("_"):
            continue
        if name in _PRELOADED:
            continue
        if type(value) is FunctionType:
            filename = value.__code__.co_filename
            if sources:
                filename = sources.display(filename)
            cell = re.fullmatch(r"<cell ([0-9]+)>", filename)
            if cell:
                number = int(cell[1])
                important.update(value.__code__.co_names)
                params = _parameters(value)
                if len(params) > 120:
                    params = "..."
                hint = sources.hint(value.__code__) if sources and messages else ""
                functions.append((number, name, params, hint))
                if (recent and sources and name == value.__code__.co_name
                        and (body := sources.recipe(value.__code__))):
                    recipes[name] = body
                continue
        variables.append(name)
    variables.sort(key=lambda name: name not in important)
    index = _index(functions, variables, recent or messages)
    if recipes and (extra := _restore(recipes, recent)):
        return index + "\n" + extra
    return index
