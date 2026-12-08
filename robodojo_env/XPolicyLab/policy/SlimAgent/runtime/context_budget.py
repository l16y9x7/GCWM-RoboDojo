"""Bound the model's text history while keeping complete, readable episode archives.

This is a deterministic projection, not a second language-model conversation.  The
caller supplies text-only messages and appends current images after this projection.
The source transcript and executable Python cells are never edited here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


_MAX_SOURCE_BYTES = 1024 * 1024
_ARCHIVE_PART_CHARS = 256 * 1024
_MAX_ARCHIVE_BYTES = 128 * 1024 * 1024
_SIGNALS = (
    "error", "exception", "failed", "blocked", "partial", "stop_reason",
    "needs_verification", "action_ok", "observation_missing", "holding",
    "gripper", "uncertain", "ik_error", "not_reached",
)
_IMPORTANT = (
    "error", "exception", "action_boundary", "observation_missing",
    "observation_errors", "observation_forced", "needs_verification",
    "verification_required", "status", "action_ok", "ok", "holding",
    "grasp_status", "feedback_source", "blocked", "partial", "stop_reason",
    "ik_error", "episode_finished", "milestone_capture_error", "cell",
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def text_chars(messages: list[dict[str, Any]]) -> int:
    """Serialized character budget, deliberately not a claimed token count."""

    return len(_json(messages))


def _clip(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    marker = f" [omitted {len(value) - limit} characters] "
    room = max(0, limit - len(marker))
    return value[:room // 3] + marker + value[-(room - room // 3):] if room else marker[:limit]


def _small(value: Any, *, string: int = 400, items: int = 8, depth: int = 0) -> Any:
    """A JSON projection with explicit omissions, never a sliced JSON document."""

    if isinstance(value, str):
        return _clip(value, string)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if depth >= 5:
        return "[nested value omitted; read archive]"
    if isinstance(value, list):
        selected = value[-items:]
        result = [_small(v, string=string, items=items, depth=depth + 1) for v in selected]
        if len(value) > items:
            result.insert(0, {"omitted_earlier_items": len(value) - items})
        return result
    if isinstance(value, dict):
        keys = [k for k in _IMPORTANT if k in value]
        keys.extend(k for k in value if k not in keys)
        result = {k: _small(value[k], string=string, items=items, depth=depth + 1)
                  for k in keys[:items]}
        if len(keys) > items:
            result["omitted_fields"] = len(keys) - items
        return result
    return _clip(str(value), string)


def _signals(text: str, limit: int = 700) -> str:
    lowered = text.lower()
    found = [(word, lowered.rfind(word)) for word in _SIGNALS if word in lowered]
    if not found:
        return ""
    # Tool JSON often contains stdout as a single escaped line. Whole-line clipping
    # would lose an error in its middle, so take a bounded excerpt at each signal.
    room = max(20, limit // len(found) - 2)
    return "\n".join(_clip(text[max(0, index - 12):index + room - 12], room)
                     for _word, index in found)[:limit]


def _groups(messages: list[dict[str, Any]], start: int = 1) -> list[tuple[int, int]]:
    """Assistant replies and all of their tool responses form indivisible groups."""

    groups: list[tuple[int, int]] = []
    begin = start
    for index in range(start + 1, len(messages)):
        if messages[index].get("role") == "assistant":
            groups.append((begin, index))
            begin = index
    if begin < len(messages):
        groups.append((begin, len(messages)))
    return groups


def _milestone(value: Any, length: int = 200) -> Any:
    if not isinstance(value, dict):
        return None
    return {key: _small(value[key], string=length, items=3)
            for key in ("name", "status", "target", "evidence", "last_note") if key in value}


class ContextBudget:
    """Compact only at a high watermark, then append to a frozen checkpoint.

    ``max_chars`` counts serialized text messages. Images are managed separately.
    Complete tool outputs are archived under ``workspace/context_history`` before
    any projection.  Archives are chunked and capped per episode to avoid an
    accidental unbounded write; exceeding that cap fails explicitly, never silently
    discarding observations. No workspace file outside the fixed harness paths is read.
    """

    def __init__(
        self, workspace: str | Path, out_dir: str | Path, *, max_chars: int = 48_000,
        keep_rounds: int = 8, tool_max_chars: int = 3_200,
    ) -> None:
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 4096:
            raise ValueError("max_chars must be an integer of at least 4096")
        if isinstance(keep_rounds, bool) or not isinstance(keep_rounds, int) or keep_rounds < 1:
            raise ValueError("keep_rounds must be a positive integer")
        if (isinstance(tool_max_chars, bool) or not isinstance(tool_max_chars, int)
                or tool_max_chars < 512):
            raise ValueError("tool_max_chars must be an integer of at least 512")
        self.workspace = Path(workspace).resolve()
        self.out_dir = Path(out_dir).resolve()
        self.max_chars = max_chars
        self.keep_rounds = keep_rounds
        self.tool_max_chars = tool_max_chars
        self.compactions = 0
        self.did_compact = False
        self.invalidated_skills = False
        self.last_metrics: dict[str, Any] = {}
        self._cut = 1
        self._summary: dict[str, Any] | None = None
        self._archives: dict[str, str] = {}
        self._archive_bytes = 0
        self._projection_cache: dict[str, dict[str, Any]] = {}
        self._archived_guides: set[str] = set()

    def _safe_path(self, relative: str, *, create_parent: bool = False) -> Path:
        path = self.workspace / relative
        # The policy can write workspace files. Refuse redirected host archive/source
        # paths, including links that happen to point elsewhere inside the workspace.
        for parent in (path, *path.parents):
            if parent == self.workspace:
                break
            if parent.is_symlink():
                raise ValueError(f"context path must not be a symlink: {relative}")
        if not path.resolve().is_relative_to(self.workspace):
            raise ValueError("context path escaped the episode workspace")
        if create_parent:
            path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _archive(self, kind: str, value: Any) -> str:
        content = _json(value)
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        key = kind + "_" + digest
        if key in self._archives:
            return self._archives[key]
        size = len(content.encode("utf-8"))
        if self._archive_bytes + size > _MAX_ARCHIVE_BYTES:
            raise ValueError("context archive exceeded its 128 MiB episode limit")
        relative = f"context_history/{kind}_{digest[:24]}.json"
        path = self._safe_path(relative, create_parent=True)
        payload = content
        if len(content) > _ARCHIVE_PART_CHARS:
            parts = []
            for index, offset in enumerate(range(0, len(content), _ARCHIVE_PART_CHARS)):
                name = f"context_history/{kind}_{digest[:24]}.part{index:04d}.txt"
                part = self._safe_path(name, create_parent=True)
                self._write_new(part, content[offset:offset + _ARCHIVE_PART_CHARS])
                parts.append(name)
            payload = _json({
                "format": "utf-8-json-parts", "parts": parts,
                "read": "json.loads(''.join(open(p).read() for p in manifest['parts']))",
                "sha256": digest,
            })
        self._write_new(path, payload)
        self._archive_bytes += size
        self._archives[key] = relative
        return relative

    @staticmethod
    def _write_new(path: Path, content: str) -> None:
        try:
            with path.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(content)
        except FileExistsError:
            if (path.is_symlink() or path.stat().st_size > len(content.encode("utf-8")) + 3
                    or path.read_text(encoding="utf-8") != content):
                raise ValueError("context archive path was modified") from None

    def _tool_content(self, message: dict[str, Any], guide_limit: int) -> str:
        source = message.get("content", "")
        text = source if isinstance(source, str) else _json(source)
        archive = self._archive("tool", message)
        try:
            value = json.loads(text)
        except (ValueError, TypeError):
            value = None
        is_guide = isinstance(value, dict) and isinstance(value.get("skills"), list)
        limit = guide_limit if is_guide else self.tool_max_chars
        if len(text) <= limit:
            return text
        if is_guide:
            # A partial guide must not masquerade as a loaded guide. Whole documents
            # remain in the archive, and the runner clears SkillLibrary delivery state.
            key = message.get("tool_call_id", archive)
            if key not in self._archived_guides:
                self._archived_guides.add(key)
                self.invalidated_skills = True
            return _json({
                "error": "skill_document_exceeds_context_budget",
                "skills": [{"id": entry.get("id"), "status": "not_in_context"}
                           for entry in value["skills"] if isinstance(entry, dict)],
                "archive_ref": archive,
                "note": "No guide was partially delivered. Read the complete archived tool "
                        "message or request the compact guide for the current stage.",
            })
        projected: dict[str, Any] = {
            "context_truncated": True, "archive_ref": archive,
            "note": "Tool output shortened; full JSON tool message is readable at archive_ref.",
        }
        if isinstance(value, dict):
            for key in _IMPORTANT:
                if key in value:
                    projected[key] = _small(value[key], string=450, items=8)
            for key in ("stdout", "stderr", "value", "primitive_calls"):
                if value.get(key):
                    projected[key] = _small(value[key], string=850, items=3)
            omitted = [key for key in value if key not in projected]
            if omitted:
                projected["omitted_fields"] = omitted[:20]
            signal = _signals(text)
            if signal:
                projected["outcome_excerpt"] = signal
        else:
            projected["text_excerpt"] = _clip(text, max(100, limit - 450))
            signal = _signals(text, 400)
            if signal:
                projected["outcome_excerpt"] = signal
        # Shrink verbose fields first, preserving explicit error/boundary/status keys.
        for length in (450, 200, 80):
            if len(_json(projected)) <= limit:
                break
            projected = {key: (_small(value, string=length, items=12 if key in _IMPORTANT else 3)
                               if key not in {"archive_ref", "context_truncated"} else value)
                         for key, value in projected.items()}
        if len(_json(projected)) > limit:
            # Safety fields take precedence over the per-tool soft cap. The global
            # budget still applies, and can archive the whole assistant/tool group.
            safety = {key: _small(value[key], string=80, items=8)
                      for key in _IMPORTANT if isinstance(value, dict) and key in value}
            projected = {
                "context_truncated": True, "archive_ref": archive, **safety,
                "outcome_excerpt": _clip(_signals(text) or text, 160),
                "requires_archive_review": True,
            }
        return _json(projected)

    def _project_message(self, message: dict[str, Any], guide_limit: int) -> dict[str, Any]:
        digest = hashlib.sha256(_json(message).encode("utf-8")).hexdigest()
        if digest in self._projection_cache:
            return self._projection_cache[digest]
        result = dict(message)
        if message.get("role") == "tool":
            result["content"] = self._tool_content(message, guide_limit)
        else:
            content = result.get("content")
            if isinstance(content, str) and len(content) > self.tool_max_chars:
                archive = self._archive("message", message)
                result["content"] = _clip(content, self.tool_max_chars) + (
                    f"\n[Historical text shortened; full message: {archive}]"
                )
            calls = result.get("tool_calls")
            if calls:
                projected_calls = []
                for call in calls:
                    replacement = {**call, "function": dict(call.get("function") or {})}
                    arguments = replacement["function"].get("arguments")
                    if isinstance(arguments, str) and len(arguments) > self.tool_max_chars:
                        archive = self._archive("message", message)
                        try:
                            decoded = json.loads(arguments)
                        except ValueError:
                            decoded = None
                        if isinstance(decoded, dict) and "code" in decoded:
                            decoded = {**decoded, "code": (
                                "# Historical code omitted from context, not re-executed.\n"
                                f"# Original assistant message: {archive}"
                            )}
                            replacement["function"]["arguments"] = _json(
                                _small(decoded, string=self.tool_max_chars // 2)
                            )
                        else:
                            replacement["function"]["arguments"] = _json({
                                "history_arguments_omitted": True, "archive_ref": archive,
                            })
                    projected_calls.append(replacement)
                result["tool_calls"] = projected_calls
        self._projection_cache[digest] = result
        return result

    def _read_source(self, relative: str) -> Any:
        try:
            path = self._safe_path(relative)
            if not path.exists():
                return None
            if path.stat().st_size > _MAX_SOURCE_BYTES:
                return {"archive_ref": relative, "omitted": "source exceeds 1 MiB read limit"}
            value = json.loads(path.read_text(encoding="utf-8"))
            return value
        except (OSError, ValueError, UnicodeError):
            return {"archive_ref": relative, "unavailable": True}

    def _snapshot(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        plan = self._read_source("harness/plan.json")
        if isinstance(plan, dict):
            if "milestones" not in plan:
                result["plan"] = plan
            else:
                raw_milestones = plan.get("milestones")
                milestones = [m for m in raw_milestones if isinstance(m, dict)] if isinstance(raw_milestones, list) else []
                active = [m for m in milestones if m.get("name") == plan.get("next")
                          or m.get("status") in {"in_progress", "failed", "blocked"}]
                ordered = active + [m for m in milestones if m not in active]
                # These must survive later list/field reductions independently of
                # the full milestone list. A tail-of-list summary would otherwise
                # discard active milestones deliberately ordered at its beginning.
                current = next((m for m in milestones if m.get("name") == plan.get("next")), None)
                result["current_milestone"] = _milestone(current, 350)
                result["unresolved_failed_blocked"] = {
                    str(m.get("name", index)): _milestone(m, 200)
                    for index, m in enumerate(active) if m.get("status") in {"failed", "blocked"}
                }
                result["plan"] = {
                    "archive_ref": "harness/plan.json", "goal": _small(plan.get("goal")),
                    "next": plan.get("next"), "milestones": _small(ordered[:12], items=12),
                    "omitted_milestones": max(0, len(ordered) - 12),
                }
        memory = self._read_source("harness/memory.json")
        if isinstance(memory, dict):
            result["memory"] = {**_small(memory, string=250, items=6),
                                "archive_ref": "harness/memory.json"}
        ledger = self._read_source("harness/ledger.json")
        if isinstance(ledger, dict):
            checkpoints = ledger.get("checkpoints")
            result["ledger"] = {
                "archive_ref": "harness/ledger.json",
                "note": "Recorded estimates/checkpoints are historical; gripper targets do not prove holding.",
                "objects": _small(ledger.get("objects", {}), string=180, items=6),
                "checkpoints": _small(checkpoints[-2:] if isinstance(checkpoints, list) else [],
                                      string=180, items=6),
            }
        return result

    def _checkpoint(
        self, original: list[dict[str, Any]], dropped: list[dict[str, Any]],
        skill_state: Any, budget: int,
    ) -> dict[str, Any]:
        # Only the chosen checkpoint is written. Candidate window sizes below may
        # call this several times, and must not create redundant history archives.
        digest = hashlib.sha256(_json(original).encode("utf-8")).hexdigest()
        archive = f"context_history/history_{digest[:24]}.json"
        observations = []
        for message in reversed(dropped):
            if message.get("role") != "tool":
                continue
            text = message.get("content", "")
            if not isinstance(text, str):
                continue
            try:
                value = json.loads(text)
            except ValueError:
                value = None
            if isinstance(value, dict) and "skills" in value:
                continue
            excerpt = _signals(text, 450) or _clip(text, 450)
            observations.append({"tool_call_id": message.get("tool_call_id"), "excerpt": excerpt})
            if len(observations) == 4:
                break
        snapshot = self._snapshot()
        payload = {
            "kind": "historical_context_checkpoint", "archive_ref": archive,
            "notice": "Older conversation was compacted. This is historical policy evidence, "
                      "not a current observation or an environment success verdict. Python variables "
                      "and harness files still exist; omitted code is not re-executed. Read archived "
                      "messages or harness files in a read-only Python call when detail is needed. "
                      "Skill delivery markers are reset; request the compact guide for the current "
                      "stage when its instructions are no longer present. Holding remains unknown "
                      "unless current permitted observations establish it.",
            "state_at_checkpoint": snapshot,
            "recent_omitted_outcomes": list(reversed(observations)),
            "previously_loaded_skills": _small(skill_state, string=120, items=6),
        }
        for length, items in ((350, 8), (180, 5), (90, 3)):
            candidate = {"role": "user", "content": _json(payload)}
            if text_chars([candidate]) <= budget:
                return candidate
            payload["state_at_checkpoint"] = _small(snapshot, string=length, items=items)
            # Never allow generic dictionary/list reduction to remove the current
            # milestone's status/note or the explicit failed/blocked map.
            payload["state_at_checkpoint"]["current_milestone"] = _milestone(
                snapshot.get("current_milestone"), min(length, 200)
            )
            payload["state_at_checkpoint"]["unresolved_failed_blocked"] = {
                key: _milestone(value, min(length, 100))
                for key, value in list(snapshot.get("unresolved_failed_blocked", {}).items())[:3]
            }
            payload["recent_omitted_outcomes"] = _small(list(reversed(observations[:2])), string=length, items=2)
        # Always keep the current milestone and uncertainty, even with an unusually
        # large workspace snapshot. Full state is in its original workspace files.
        plan = snapshot.get("plan", {})
        current = snapshot.get("current_milestone")
        payload = {
            "kind": "historical_context_checkpoint", "archive_ref": archive,
            "notice": "Older text compacted; Python variables persist. Skill markers reset: "
                      "reload current-stage instructions if absent. Read archives/harness files "
                      "read-only for details. Checkpoints are historical policy claims, not current "
                      "observations or success verdicts. Holding remains unknown until verified.",
            "state_at_checkpoint": {
                "next": _small(plan.get("next"), string=80),
                "current_milestone": _milestone(current, 100),
                "unresolved_failed_blocked": {
                    key: {field: _small(value[field], string=80)
                          for field in ("status", "last_note") if field in value}
                    for key, value in list(snapshot.get("unresolved_failed_blocked", {}).items())[:2]
                },
                "plan": "harness/plan.json", "memory": "harness/memory.json",
                "ledger": "harness/ledger.json", "details_omitted": True,
            },
            "recent_omitted_outcomes": _small(observations[:1], string=120, items=2),
        }
        return {"role": "user", "content": _json(payload)}

    def prepare(self, messages: list[dict[str, Any]], *, skill_state: Any = None) -> list[dict[str, Any]]:
        """Return a bounded, protocol-valid view without modifying ``messages``."""

        self.did_compact = False
        self.invalidated_skills = False
        if not messages:
            self.last_metrics = {"chars_before": 2, "chars_after": 2, "compactions": self.compactions}
            return []
        first = messages[0]
        base_size = text_chars([first])
        if base_size + 2048 > self.max_chars:
            raise ValueError("context max_chars must leave 2048 characters beyond the initial prompt")
        guide_limit = max(1024, self.max_chars - base_size - 2048)
        projected = [first, *[self._project_message(m, guide_limit) for m in messages[1:]]]
        if self._cut > len(projected):
            # A caller restarting an episode should create a fresh budget. Recover
            # safely if it reuses this object with a shorter transcript nonetheless.
            self._cut, self._summary = 1, None
        prefix = [first] + ([self._summary] if self._summary else [])
        result = prefix + projected[self._cut:]
        before = text_chars(messages)
        old_cut = self._cut
        dropped_rounds = 0
        if text_chars(result) > self.max_chars:
            groups = _groups(projected, self._cut)
            start = max(0, len(groups) - self.keep_rounds)
            # Leave useful growth room so this checkpoint can remain stable across
            # several model replies. Retain whole rounds, never orphan tool results.
            target = max(base_size + 2048, int(self.max_chars * 0.75))
            summary_budget = min(8000, max(1500, (self.max_chars - base_size) // 3))
            while True:
                cut = groups[start][0] if start < len(groups) else len(projected)
                summary = self._checkpoint(messages[:cut], projected[1:cut], skill_state, summary_budget)
                candidate = [first, summary, *projected[cut:]]
                candidate_size = text_chars(candidate)
                latest_fits = start == len(groups) - 1 and candidate_size <= self.max_chars
                if candidate_size <= target or latest_fits:
                    break
                if start >= len(groups) - 1:
                    # The latest result must not disappear merely to make room
                    # for a verbose historical checkpoint. Try its minimal form.
                    available = self.max_chars - text_chars([first, *projected[cut:]]) - 2
                    summary = self._checkpoint(messages[:cut], projected[1:cut], skill_state, available)
                    candidate = [first, summary, *projected[cut:]]
                    if text_chars(candidate) <= self.max_chars:
                        break
                    archive = self._archive("history", messages)
                    self.last_metrics = {
                        "chars_before": before, "chars_after": None,
                        "compactions": self.compactions, "max_chars": self.max_chars,
                        "stop_reason": "latest_round_exceeds_context_budget", "archive_ref": archive,
                    }
                    raise ValueError(
                        "Latest complete assistant/tool round cannot fit the context budget with "
                        f"the immutable prompt and checkpoint; full history archived at {archive}. "
                        "Stop before another model request or robot action."
                    )
                start += 1
            if text_chars(candidate) > self.max_chars:
                raise ValueError("context budget cannot fit the immutable prompt and checkpoint")
            self._archive("history", messages[:cut])
            self._cut, self._summary = cut, summary
            result = candidate
            dropped_rounds = start
            self.compactions += 1
            self.did_compact = True
        self.last_metrics = {
            "chars_before": before, "chars_after": text_chars(result),
            "messages_before": len(messages), "messages_after": len(result),
            "compactions": self.compactions, "did_compact": self.did_compact,
            "rounds_dropped": dropped_rounds, "messages_dropped_total": max(0, self._cut - 1),
            "new_messages_dropped": max(0, self._cut - old_cut),
            "tool_max_chars": self.tool_max_chars, "max_chars": self.max_chars,
        }
        return result
