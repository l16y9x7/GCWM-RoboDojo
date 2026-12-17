"""A bounded index of the policy's live Python bindings at a history rebuild."""

import re
from inspect import CO_VARARGS, CO_VARKEYWORDS
from types import FunctionType

_PRELOADED = {"robo", "np", "numpy", "math", "time", "display", "log"}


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


def workspace_index(toolkit) -> str:
    """Show selected names only. Cell files already contain the full source."""
    namespace = getattr(toolkit, "_globals", None)
    if type(namespace) is not dict:
        return ""
    functions, variables = [], []
    important = {"plan", "verify", "ids"}
    for name, value in reversed(namespace.items()):
        if type(name) is not str or not name.isidentifier() or name.startswith("_"):
            continue
        if name in _PRELOADED:
            continue
        if type(value) is FunctionType:
            cell = re.fullmatch(r"<cell ([0-9]+)>", value.__code__.co_filename)
            if cell:
                number = int(cell[1])
                important.update(value.__code__.co_names)
                params = _parameters(value)
                if len(params) > 120:
                    params = "..."
                functions.append((number, f"{name}({params})@{number:03d}"))
                continue
        variables.append(name)
    functions.sort(key=lambda f: f[0], reverse=True)
    variables.sort(key=lambda name: name not in important)
    helpers = _fit((signature for _, signature in functions), 510)
    names = _fit(variables, min(360, 740 - len(helpers.encode())))
    lines = []
    if helpers:
        lines.append(f"Python helpers (@NNN in cell_NNN.py)  {helpers}")
    if names:
        lines.append(f"Python names (values may be stale)  {names}")
    return "\n".join(lines)
