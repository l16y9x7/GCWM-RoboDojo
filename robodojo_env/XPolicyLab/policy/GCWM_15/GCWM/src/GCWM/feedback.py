"""Compact tool feedback while keeping reported values intact."""

from __future__ import annotations

import ast
import io
import json
import tokenize
from typing import Any


def compact_display(text: str) -> str:
    """Drop Python's separator padding inside printed collections, never inside strings."""
    if ", " not in text and ": " not in text:
        return text
    starts = [0] + [i + 1 for i, c in enumerate(text) if c == "\n"]
    chars = list(text)
    brackets = []
    closing = {"(": ")", "[": "]", "{": "}"}
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.ERRORTOKEN:
                return text
            if token.type != tokenize.OP:
                continue
            if token.string in closing:
                brackets.append(closing[token.string])
            elif token.string in (")", "]", "}"):
                if not brackets or brackets.pop() != token.string:
                    return text
            elif brackets and token.string in (",", ":"):
                row, col = token.end
                if (col + 1 < len(token.line) and token.line[col] == " "
                        and not token.line[col + 1].isspace()):
                    chars[starts[row - 1] + col] = ""
    except (tokenize.TokenError, SyntaxError, RecursionError):
        return text
    return text if brackets else "".join(chars)


def _key(value: Any) -> str | None:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return None


def compact_feedback_output(reply: dict[str, Any]) -> dict[str, Any]:
    """Preserve diagnostics, removing only complete, identical structured echoes.

    Python's ``print(dict)`` and JSON prints are supported. A verification record
    can contain additional evidence/checkpoint fields; only its identical
    ``acceptance`` is replaced by a reference. Dataclass reprs, prefixed output,
    truncated values, stderr and error fields are intentionally left alone.
    """
    reports = reply.get("milestone_reviews") or []
    references = {
        key: f"see milestone_reviews[{index}]"
        for index, report in enumerate(reports)
        if isinstance(report, dict) and (key := _key(report)) is not None
    }
    repeated = set(references)
    if reports and (key := _key(reports)) is not None:
        repeated.add(key)
    notices = reply.get("milestone_notices") or []
    if notices:
        repeated.update(key for notice in [*notices, notices] if (key := _key(notice)) is not None)
    motion = reply.get("motion")
    if isinstance(motion, dict) and (key := _key(motion)) is not None:
        repeated.add(key)
    scene = reply.get("scene_memory") or {}
    for field in ("objects", "aliases"):
        if scene.get(field) and (key := _key(scene[field])) is not None:
            repeated.add(key)
    if not repeated:
        return reply
    inventory = repr(scene["objects"]) if scene.get("objects") else None

    def compact(text: str) -> tuple[str, bool]:
        literal = text.strip()
        if not literal.startswith(("{", "[")) or len(literal) > 65536:
            return text, False
        # print(ids, plan.show(...)) emits two adjacent literals on one line.
        if inventory and literal.startswith(inventory + " "):
            rest = literal[len(inventory):].lstrip()
            if rest.startswith(("[", "{")):
                try:
                    ast.literal_eval(rest)
                except (SyntaxError, ValueError, TypeError, RecursionError):
                    return text, False
                return rest + text[len(text.rstrip()):], True
        try:
            value = json.loads(literal)
        except (ValueError, RecursionError):
            try:
                if any(token.type == tokenize.COMMENT
                       for token in tokenize.generate_tokens(io.StringIO(literal).readline)):
                    return text, False
                value = ast.literal_eval(literal)
            except (ValueError, SyntaxError, TypeError, RecursionError, tokenize.TokenError):
                return text, False
        if not isinstance(value, (dict, list)):
            return text, False
        if _key(value) in repeated:
            return "", True
        if isinstance(value, dict) and isinstance(value.get("acceptance"), dict):
            reference = references.get(_key(value["acceptance"]))
            if reference is not None:
                value["acceptance"] = reference
                prefix = text[:len(text) - len(text.lstrip())]
                suffix = text[len(text.rstrip()):]
                return prefix + repr(value) + suffix, True
        return text, True

    result = dict(reply)
    stdout = reply.get("stdout")
    if isinstance(stdout, str):
        reduced, parsed = compact(stdout)
        if not parsed:
            # Mixed output is safe only where each line is a complete literal.
            lines = stdout.splitlines(keepends=True)
            pieces = [compact(line) for line in lines]
            if all(parsed or not line.lstrip().startswith(("{", "[", "#"))
                   for line, (_, parsed) in zip(lines, pieces)):
                reduced = "".join(piece for piece, _ in pieces)
            elif inventory:
                # Printed task text may include Markdown headings. In that case
                # only strip an exact, unindented inventory echo, never diagnostics.
                reduced = "".join(
                    piece if parsed and line.startswith(inventory) else line
                    for line, (piece, parsed) in zip(lines, pieces)
                )
        result["stdout"] = reduced
    value = reply.get("value")
    if isinstance(value, str):
        reduced, _ = compact(value)
        if reduced:
            result["value"] = reduced
        else:
            result.pop("value", None)
    return result
