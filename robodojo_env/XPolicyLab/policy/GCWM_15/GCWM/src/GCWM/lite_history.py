"""Render large history lookups from the public transcript. Never read private logs."""

from __future__ import annotations

import ast
import copy
import re

from .lite_summary import _fields, _json, _short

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


def _compact_pairs(rows):
    """Keep every requested round discoverable under the normal stdout limit."""
    if len(str(rows)) <= 7200:
        return
    pairs = [p for v in rows.values() for p in (v if isinstance(v, list) else [v])]
    # Shorten code and stdout before touching any diagnostic. Python can always
    # fetch an individual, unabridged pair with full=True.
    for p in pairs:
        if motion := _json(p.get("motion")):
            terse = _fields(motion, "action arm frame_step reached blocked reason holding opening grasp_alerts")
            for arm, hand in _json(motion.get("arms")).items():
                if info := _fields(_json(hand), "reached gap_mm opening"):
                    terse[arm] = info
            p["motion"] = terse or motion
    for size in (380, 240, 160, 96, 60):
        if len(str(rows)) <= 7200:
            break
        for p in pairs:
            for key in ("code", "actor_note", "output"):
                if p.get(key) and len(p[key]) > size:
                    p[key] = _clip(p[key], size)


def _motion_index(motion):
    """Put measured jaw values before any verbose, possibly clipped detail."""
    if not isinstance(motion, dict):
        return str(motion)
    words = [str(motion.get("action") or "motion")]
    for arm in ("left", "right"):
        state = _json(motion.get(arm))
        if not state and motion.get("arm") == arm:
            state = motion
        words.extend(f"{arm}.{key}={state[key]}" for key in ("opening", "gap_mm") if key in state)
    words.extend(f"{key}={motion[key]}" for key in ("reached", "blocked", "frame_step", "reason", "grasp_alerts")
                 if key in motion)
    return " ".join(words)


class _RecallIndex(dict):
    """Large printed searches keep a line per call. Indexing keeps the original pairs."""

    def __str__(self):
        calls = [(key, p) for key, row in self.items()
                 for p in (row if isinstance(row, list) else [row])]
        if not calls or not all(isinstance(p, dict) for _, p in calls):
            return dict.__repr__(self)
        header = "Archive index (excerpts). Use recall(round_number, full=True) for full code and feedback."
        # Keep the original error and hand feedback ahead of long user prints.
        width = max(52, (7200 - len(header)) // len(calls) - 1)
        lines = [header]
        for key, p in calls:
            feedback = []
            for field in ("exception", "error", "motion_pause"):
                if field in p:
                    feedback.append(f"{field}={_short(p[field], width)}")
            if "motion" in p:
                feedback.append(_motion_index(p["motion"]))
            if "preview_summary" in p:
                feedback.append("preview=" + _short(p["preview_summary"], width))
            feedback.append(str(p.get("output", p.get("result", ""))))
            code = _short(p.get("code") or p.get("tool") or "", min(width // 3, 60))
            prefix = f"{key} {code} → "
            lines.append(prefix + _short(" ".join(feedback), width - len(prefix)))
        return "\n".join(lines)


class HistoryIndex:
    """Reference only the public rows already archived by the current session."""

    def __init__(self, rows):
        self.rows = rows

    def recall(self, *rounds, match="", limit=None, full=False):
        """Pair caller-selected archived code with its own feedback, newest search hits first.

        An explicit list keeps the input order. Unqualified searches return three turns.
        Matching is literal and limited to the public Python args and structured feedback.
        """
        if len(rounds) == 1 and isinstance(rounds[0], (list, tuple, range)):
            rounds = tuple(rounds[0])
            if not rounds:
                return {}
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("limit must be a positive integer")
        if not isinstance(match, str):
            raise ValueError("match must be text")
        query = match.strip().casefold()
        token = re.compile(r"\b" + re.escape(query) + r"\b") if re.fullmatch(r"o\d+", query) else None
        keys = (dict.fromkeys("R" + str(n).lstrip("Rr") for n in rounds)
                if rounds else reversed(self.rows))
        selected = {}
        count = limit or (len(rounds) if rounds else 3)
        for key in keys:
            row = self.rows.get(key)
            if not row:
                continue
            pairs = []
            for i, fn in enumerate(row["calls"]):
                args = _json(fn.get("arguments"))
                result = _json(row["results"][i]) if i < len(row["results"]) else {}
                info = _fields(result, "motion motion_pause exception error preview_summary scene_memory")
                code = str(args.get("code") or "")
                note = args.get("strategy_memory")
                if query:
                    # A search for O1 must not be satisfied by O10, or a previous search.
                    source = "" if "recall(" in code or "history_R" in code else code
                    text = f"{source}\n{note or ''}\n{info}".casefold()
                    if not (token.search(text) if token else query in text):
                        continue
                if full:
                    # Decode fresh values; never expose a mutable archive object to a policy.
                    pairs.append(copy.deepcopy(dict(tool=fn.get("name"), args=args, result=result)))
                    continue
                item = {"code": _clip(code, 690)} if code else {"tool": fn.get("name")}
                if note:
                    item["actor_note"] = _short(note, 230)
                for field in ("motion_pause", "exception", "error", "motion", "preview_summary"):
                    if value := info.get(field):
                        item[field] = (copy.deepcopy(value) if field == "motion" and isinstance(value, dict)
                                       else _short(value, 300))
                if output := result.get("stdout") or result.get("value"):
                    item["output"] = _clip(str(output).strip(), 490)
                if not result:
                    item["result"] = "unrecorded"
                pairs.append(item)
            if pairs:
                selected[key] = pairs[0] if len(pairs) == 1 else pairs
                if len(selected) == count:
                    break
        if not full:
            _compact_pairs(selected)
            if len(str(selected)) > 7200:
                return _RecallIndex(selected)
        return selected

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


def _clip(text, size):
    if len(text) <= size:
        return text
    marker = " ... [excerpt] ... "
    keep = size - len(marker)
    return text[: (keep + 1) // 2] + marker + text[-(keep // 2):]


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

    return header + "".join(_clip(c, n) for c, n in zip(chunks, sizes, strict=True))
