"""Render large history lookups from the public transcript. Never read private logs."""

from __future__ import annotations

import ast
import re

from .lite_summary import _json

# Multiple print() calls with a turn number or one printed list of (turn, calls).
_LABEL = re.compile(r"""(?m)^(?:R|cell )?([0-9]{1,8})[ \t:\n]+|\(['"]R([0-9]{1,8})['"], """)
_NUMBERED_CODES = re.compile(r"""(?m)^(?:R|cell )?\d+[ \t:]+(?=\[['"])""")
_CALL_LIST = re.compile(r"""(?m)^\[\{['"]name['"]:""")


def _source(row):
    return [_json(fn.get("arguments")).get("code", "") for fn in row["calls"]]


def _methods(row):
    """Name source references, not proof the calls ran. Omit old evidence and geometry."""
    methods = {}
    for code in _source(row):
        if not isinstance(code, str):
            continue
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            fn = node.func
            if not isinstance(fn.value, ast.Name) or fn.value.id != "robo":
                continue
            if fn.attr.startswith("_") or fn.attr in {"show", "state"}:
                continue
            name = fn.attr[:32]
            for kw in node.keywords:
                if kw.arg == "camera" and isinstance(kw.value, ast.Constant):
                    cam = kw.value.value
                    if isinstance(cam, str) and re.fullmatch("cam_[a-z_]{1,24}", cam):
                        name += f"({cam})"
            methods[name] = None
    return ", ".join(list(methods)[:3])


class HistoryIndex:
    """Reference only the public rows already archived by the current session."""

    def __init__(self, rows):
        self.rows = rows

    def _marks(self, text):
        for m in _LABEL.finditer(text):
            name = "R" + (m[1] or m[2])
            row = self.rows.get(name)
            if not row:
                continue
            # Match content, not just numbers (coordinates and candidate IDs can look similar).
            codes = _source(row)
            prefixes = [str(codes)[:60], *(s[:60] for s in codes if isinstance(s, str))]
            for result in row["results"]:
                output = _json(result).get("stdout")
                if isinstance(output, str):
                    prefixes.append(output[:60])
            if any(p and text.startswith(p, m.end()) for p in prefixes):
                yield m.start(), name, False
        if _CALL_LIST.search(text):
            # A raw list of calls may be printed without any explicit turn number.
            # Skip ambiguous prefixes rather than attributing them to the wrong turn.
            lookup = {}
            for name, row in self.rows.items():
                prefix = str(row["calls"])[:140]
                lookup[prefix] = name if prefix not in lookup else None
            for m in _CALL_LIST.finditer(text):
                if name := lookup.get(text[m.start():m.start() + 140].split("\n")[0]):
                    yield m.start(), name, True

    def _retries(self, selected):
        """Describe adjacent reported outcomes, not a conclusion about object stability."""
        paused = []
        cause = {}
        for name in sorted(selected, key=lambda n: int(n[1:])):
            row = self.rows[name]
            if len(row["results"]) != 1:
                paused.clear()
                continue
            if paused and int(paused[-1][1:]) + 1 != int(name[1:]):
                paused.clear()
            event = _json(row["results"][0])
            pause = event.get("motion_pause")
            if isinstance(pause, dict) and pause.get("action"):
                if (not paused or cause.get("arm") != pause.get("arm")
                        or cause.get("kind") != pause.get("kind")):
                    paused = []
                    cause = pause
                paused.append(name)
                continue
            if not paused:
                continue
            motion = _json(event.get("motion"))
            side = cause.get("arm")
            if (motion.get("reached") is True and not motion.get("blocked")
                    and not (event.get("error") or event.get("exception"))
                    and (cause["action"] == motion.get("action")
                         or side in _json(motion.get("arms")))):
                span = paused[0] if len(paused) == 1 else f"{paused[0]}–{paused[-1]}"
                why = cause.get("kind") or cause["action"]
                arm = f"{side} " if side in ("left", "right") else ""
                note = f"{span} paused ({arm}{why}), {name} motion reached"
                if methods := _methods(row):
                    note += f". {name} source: {methods}"
                yield name, note
            paused.clear()

    def parts(self, text):
        marks = sorted(self._marks(text))
        if not 2 <= len(marks) <= 80:
            return None
        retries = list(self._retries({name for _, name, _ in marks}))[-2:]
        header = (f"History excerpts. Full calls/results per R in history_R{len(self.rows)}.json. "
                  "Refresh poses, marks and support. No old authorization.\n")
        for _, note in retries:
            header += note + "\n"
        starts = [i for i, _, _ in marks] + [len(text)]
        parts = [text[:starts[0]]]
        for (start, name, unlabeled), end in zip(marks, starts[1:], strict=True):
            parts.append((f"{name} " if unlabeled else "") + text[start:end])
        return header, parts


def history_excerpt(text, limit=8000, *, archive=None):
    """Share the existing stdout budget across turns. Leave ordinary output alone."""
    if len(text) <= limit:
        return text
    matched = archive.parts(text) if archive is not None else None
    if matched:
        header, chunks = matched
    else:
        # Legacy output with explicit labels but without a public archive.
        rows = list(_NUMBERED_CODES.finditer(text))
        if not 3 <= len(rows) <= limit // 100:
            return text
        ends = [m.start() for m in rows]
        tail = text.find("\n", ends[-1])
        if tail != -1 and tail + 1 < len(text):
            ends.append(tail + 1)
        edges = sorted({0, *ends, len(text)})
        header = ""
        chunks = [text[a:b] for a, b in zip(edges[:-1], edges[1:], strict=True)]

    # Water filling: keep short calls intact and trim only the longest entries.
    budget = limit - len(header)
    sizes = list(map(len, chunks))
    while sum(sizes) > budget:
        i = sizes.index(max(sizes))
        if sizes[i] < 120:
            return text
        sizes[i] = max(sizes[i] // 2, sizes[i] - (sum(sizes) - budget))

    def excerpt(part, size):
        if len(part) <= size:
            return part
        marker = " ... [excerpt] ... "
        keep = size - len(marker)
        return part[: (keep + 1) // 2] + marker + part[-(keep // 2):]

    return header + "".join(excerpt(c, n) for c, n in zip(chunks, sizes, strict=True))
