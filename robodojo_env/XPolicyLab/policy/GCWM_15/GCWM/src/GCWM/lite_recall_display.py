"""References to visible helper source, scoped to a single Lite request."""

import ast
import json
import re

from .feedback import compact_display
from .lite_history import _methods, _source
from .lite_summary import _json, _records


# Only recognize a standalone list of *all* consecutive public archive keys.
_KEYS = re.compile(r"(?m)^\['R1'(?:, ?'R[0-9]{1,8}'){9,}\]$")
_DEF = re.compile(r"(?m)^(?:async )?def \w+\([^\n]*(?:\n(?:[ \t][^\n]*|(?=\n)))*")


def _helpers(text):
    """A complete, verbatim top-level block. Skip ambiguous or truncated prints."""
    for m in _DEF.finditer(text):
        body = m[0].rstrip()
        if len(body) < 150 or "[excerpt]" in body or "[truncated]" in body:
            continue
        try:
            tree = ast.parse(body)
        except (ValueError, SyntaxError, RecursionError, OverflowError):
            continue
        if len(tree.body) == 1 and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield m.start(), body


def _stdout(content):
    text = _json(content).get("stdout")
    if not isinstance(text, str) or len(text) < 55:
        return "", None
    encoded = '"stdout":' + json.dumps(text, ensure_ascii=False)
    if content.count(encoded) != 1:
        return "", None
    base = content.index(encoded) + len('"stdout":"')

    def span(pos, raw, label):
        start = base + len(json.dumps(text[:pos], ensure_ascii=False)) - 2
        return start, start + len(json.dumps(raw, ensure_ascii=False)) - 2, raw, label

    return text, span


def _lookups(content):
    """Find source in stdout only. Offsets refer to unmodified serialized tool JSON."""
    text, span = _stdout(content)
    for m in _KEYS.finditer(text):
        n = m[0].count("'R")
        if m[0].replace(", ", ",") == "[" + ",".join(f"'R{i}'" for i in range(1, n + 1)) + "]":
            yield span(m.start(), m[0], f"[R1 through R{n}, consecutive keys]")
    for pos, body in _helpers(text):
        yield span(pos, body, None)


def archive_edits(content, archive):
    """Index only exact, recoverable code from a previously delivered bulk read."""
    text, span = _stdout(content)
    file = f"history_R{len(archive.rows)}.json"
    if not text.startswith("History excerpts.") or file not in text.split("\n", 1)[0]:
        return []
    marks = list(re.finditer(r"(?m)^(?:R|cell )?([1-9][0-9]{0,7})[ \t:]+", text))
    if len(marks) < 5:
        return []
    names = ["R" + m[1] for m in marks]
    selected = set(names).intersection(archive.rows)
    keep = set(names[-2:]) | {name for name, _ in archive._retries(selected)}
    edits = []
    for i, m in enumerate(marks[:-2]):
        name = names[i]
        if name not in selected or name in keep:
            continue
        row = archive.rows[name]
        codes = _source(row)
        if len(codes) != 1 or not isinstance(codes[0], str):
            continue
        body = text[m.end():marks[i + 1].start()].rstrip()
        if len(body) < 160 or body not in (codes[0].rstrip(), compact_display(codes[0].rstrip())):
            continue
        # Keep the signature or first operation. Never trim mixed results or partial matches.
        first = body.split("\n", 1)[0]
        hint = first if len(first) <= 96 else _methods(row)
        label = f"[{file} {name} code] {hint}"
        if len(label) + 60 < len(body):
            start, end, _, _ = span(m.end(), body, label)
            edits.append((start, end, json.dumps(label, ensure_ascii=False)[1:-1]))
    return edits if len(edits) >= 3 else []


class RecallWindow:
    """No expiration timer. Only an existing history cut can evict the source."""

    def __init__(self, cache, archived):
        self.cache = cache
        self.turn = archived
        self.visible = {}
        self.requests = set()

    def assistant(self, message):
        self.turn += 1
        self.requests.clear()
        for call in _records(message.get("tool_calls")):
            fn = _json(call.get("function"))
            if fn.get("name") != "python":
                continue
            args = fn.get("arguments")
            key = ("args", args) if isinstance(args, str) else None
            entry = self.cache.get(key)
            if entry is None:
                code = _json(args).get("code")
                if not isinstance(code, str):
                    continue
                # A print may have lost separator padding in compact_display.
                forms = {form for _, body in _helpers(code) for form in (body, compact_display(body))}
                entry = forms, ("getsource" in code or "history_R" in code or "cell_" in code)
                if key:
                    self.cache[key] = entry
            forms, lookup = entry
            for form in forms:
                self.visible[form] = self.turn
            if lookup:
                self.requests.add(call.get("id"))

    def edits(self, message, existing):
        if message.get("tool_call_id") not in self.requests:
            return []
        content = message["content"]
        key = ("lookup", content)
        if key not in self.cache:
            self.cache[key] = tuple(_lookups(content))
        edits = []
        for start, end, text, label in self.cache[key]:
            if any(a < end and start < b for a, b, _ in (*existing, *edits)):
                continue
            if label is None:
                prior = self.visible.get(text)
                if prior is None:
                    self.visible[text] = self.turn
                    continue
                # Keep the signature, including defaults. Do not equate names alone.
                header = text.split("\n", 1)[0]
                if not header.rstrip().endswith(":"):
                    continue
                label = header + f" [same source above in R{prior}]"
            if len(label) < len(text):
                edits.append((start, end, json.dumps(label, ensure_ascii=False)[1:-1]))
        return edits
