"""Compare archived requests with SlimAgent's current context projection, offline.

This replays text sizes, not a robot/model trajectory. It never executes archived
Python, reads an episode's final harness state, fetches images, or calls an API.
Run from any directory with ``python scripts/analyze_slimagent_context.py``.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "robodojo_env"))

from XPolicyLab.policy.SlimAgent.runtime.context_budget import ContextBudget  # noqa: E402
from XPolicyLab.policy.SlimAgent.runtime.openai_runtime import (  # noqa: E402
    _ContextImage,
    _Transcript,
)
from XPolicyLab.policy.SlimAgent.runtime.skills import SkillLibrary  # noqa: E402


def serialized(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def text_only(messages: list[dict]) -> list[dict]:
    """Remove image parts, retaining source labels, annotations and message shape."""
    result = []
    for message in messages:
        item = dict(message)
        if isinstance(item.get("content"), list):
            item["content"] = [
                part for part in item["content"] if part.get("type") != "image_url"
            ]
        result.append(item)
    return result


def image_count(messages: list[dict]) -> int:
    return sum(
        part.get("type") == "image_url"
        for message in messages if isinstance(message.get("content"), list)
        for part in message["content"]
    )


def common_prefix(left: str, right: str) -> int:
    # Binary search avoids iterating through every repeated character in Python.
    low, high = 0, min(len(left), len(right))
    while low < high:
        middle = (low + high + 1) // 2
        if left[:middle] == right[:middle]:
            low = middle
        else:
            high = middle - 1
    return low


def restore_transcript(record: dict, messages: list[dict], out_dir: Path) -> _Transcript:
    """Bind archive metadata to the original part objects used by projection."""
    transcript = _Transcript(out_dir)
    transcript.messages = messages
    transcript._image_batch = max((image["message"] for image in record["images"]), default=0)
    seen = set()
    for meta in record["images"]:
        index = (meta["message"], meta["part"])
        if index in seen:
            raise ValueError(f"duplicate image metadata: {index}")
        seen.add(index)
        parts = messages[index[0]]["content"]
        sent = parts[index[1]]
        if sent.get("type") != "image_url":
            raise ValueError(f"image metadata points to a non-image part: {index}")
        if sent["image_url"]["url"] != "archive://" + meta["ref"]:
            raise ValueError(f"image ref mismatch: {index}")
        entry = _ContextImage(
            sent=sent,
            recorded={"type": "image_ref", "image_ref": meta["ref"]},
            camera=meta.get("camera"),
            context=meta.get("context"),
            batch=index[0],
        )
        # Use existing model-visible annotation text. Never serialize the full
        # archived metadata, which can contain SAM3 details the model did not see.
        for part in reversed(parts[:index[1]]):
            if part.get("type") == "image_url":
                break
            text = part.get("text", "")
            if text.startswith("Image: tool_call="):
                entry.label = part
            elif text.startswith("Milestone image context: "):
                entry.annotation = part
        transcript._image_parts.append(entry)
    if len(seen) != image_count(messages):
        raise ValueError("every archived image must have source metadata")
    return transcript


class Measurements:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.previous = ""

    def add(self, request: int, messages: list[dict], tools: list[dict], **extra: Any) -> None:
        text = text_only(messages)
        # Same original tool schema in every scenario. Tools-first canonical JSON
        # lets prefix comparison include that shared fixed prefix consistently.
        body = serialized({"tools": tools, "messages": text})
        prefix = common_prefix(self.previous, body) if self.previous else None
        self.rows.append({
            "request": request,
            "serialized_text_chars": len(body),
            "message_text_chars": len(serialized(text)),
            "images": image_count(messages),
            "messages": len(messages),
            "common_text_prefix_with_previous_chars": prefix,
            "common_text_prefix_fraction_of_previous": (
                round(prefix / len(self.previous), 6) if self.previous else None
            ),
            **extra,
        })
        self.previous = body

    def summary(self) -> dict:
        def stats(values: list[int]) -> dict:
            return {
                "cumulative": sum(values), "first": values[0], "last": values[-1],
                "min": min(values), "max": max(values),
                "mean": round(statistics.mean(values), 2),
            }

        prefixes = [r["common_text_prefix_with_previous_chars"] for r in self.rows[1:]]
        return {
            "requests": len(self.rows),
            "serialized_text_chars": stats([r["serialized_text_chars"] for r in self.rows]),
            "message_text_chars": stats([r["message_text_chars"] for r in self.rows]),
            "images": stats([r["images"] for r in self.rows]),
            "common_text_prefix_with_previous_chars": stats(prefixes) if prefixes else None,
            "compactions": sum(bool(r.get("did_compact")) for r in self.rows),
        }


class Projection:
    def __init__(self, root: Path, *, compact_skills: bool, args: argparse.Namespace) -> None:
        # The workspace starts empty. In particular, do not copy final plan.json,
        # memory.json or ledger.json into earlier request checkpoints.
        self.workspace = root / "workspace"
        self.workspace.mkdir(parents=True)
        self.output = root / "output"
        self.output.mkdir()
        self.budget = ContextBudget(
            self.workspace, self.output, max_chars=args.max_chars,
            keep_rounds=args.keep_rounds, tool_max_chars=args.tool_max_chars,
        )
        self.compact_skills = compact_skills
        self.library = SkillLibrary()
        self.seen_skills: set[str] = set()
        self.replacements: dict[str, str] = {}
        self.loaded: list[dict] = []
        self.skill_documents: list[dict] = []
        self.skill_responses: list[dict] = []
        self.measurements = Measurements()

    def rewrite_skills(self, messages: list[dict], request: int) -> None:
        for message in messages:
            if message.get("role") != "tool":
                continue
            try:
                response = json.loads(message.get("content", ""))
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(response, dict) or not isinstance(response.get("skills"), list):
                continue
            call_id = message["tool_call_id"]
            if call_id not in self.seen_skills:
                self.seen_skills.add(call_id)
                compact_entries = []
                compact_note = ""
                # Older tool arguments could request several names but return one
                # actual guide. Replay actual returned IDs, never queued names.
                for entry in response["skills"]:
                    if not isinstance(entry, dict) or not entry.get("content"):
                        continue
                    name = entry["id"]
                    self.loaded.append({
                        "id": name, "detail": "original", "sha256": entry.get("sha256", ""),
                    })
                    current = self.library.read([name], detail="compact")
                    if "error" in current:
                        raise ValueError(f"compact guide generation failed: {current}")
                    compact_entries.extend(current["skills"])
                    compact_note = current["note"]
                    self.skill_documents.append({
                        "request_first_seen": request, "tool_call_id": call_id, "id": name,
                        "original_content_chars": len(entry["content"]),
                        "compact_content_chars": sum(len(e.get("content", ""))
                                                     for e in current["skills"]),
                    })
                if compact_entries:
                    self.replacements[call_id] = json.dumps(
                        {"skills": compact_entries, "note": compact_note},
                        ensure_ascii=False, indent=2,
                    )
                    self.skill_responses.append({
                        "request_first_seen": request, "tool_call_id": call_id,
                        "original_payload_chars": len(message["content"]),
                        "compact_payload_chars": len(self.replacements[call_id]),
                    })
            if self.compact_skills and call_id in self.replacements:
                message["content"] = self.replacements[call_id]

    def add(self, record: dict) -> None:
        messages = copy.deepcopy(record["messages"])
        self.rewrite_skills(messages, record["request"])
        transcript = restore_transcript(record, messages, self.output)
        dialogue, visual_tail = transcript.request_projection()
        state = self.library.context_state() if self.compact_skills else self.loaded
        prepared = self.budget.prepare(dialogue, skill_state=state)
        wire = [*prepared, *([visual_tail] if visual_tail else [])]
        if image_count(wire) != len(record["images"]):
            raise AssertionError("projection must preserve all retained images")
        self.measurements.add(
            record["request"], wire, record["tools"],
            dialogue_text_chars=len(serialized(prepared)),
            visual_label_text_chars=len(serialized(text_only([visual_tail]))) if visual_tail else 0,
            did_compact=self.budget.did_compact,
            compactions_so_far=self.budget.compactions,
            budget_metrics=self.budget.last_metrics,
        )
        if self.budget.did_compact or self.budget.invalidated_skills:
            self.library.reset()
            self.loaded.clear()


def analyze(args: argparse.Namespace) -> dict:
    baseline = Measurements()
    input_path = args.input.resolve()
    opener = gzip.open if input_path.suffix == ".gz" else open
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_prompt_tokens": 0}
    refs: set[str] = set()
    requests: set[int] = set()
    with tempfile.TemporaryDirectory(prefix="slimagent-context-offline-") as temporary:
        scenarios = {
            "original_guides_context_projection": Projection(
                Path(temporary) / "original", compact_skills=False, args=args,
            ),
            "compact_guides_context_projection": Projection(
                Path(temporary) / "compact", compact_skills=True, args=args,
            ),
        }
        with opener(input_path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if (record["request"] in requests
                        or (requests and record["request"] <= max(requests))):
                    raise ValueError("requests must be unique and chronologically ordered")
                requests.add(record["request"])
                baseline.add(record["request"], record["messages"], record["tools"])
                refs.update(image["ref"] for image in record["images"])
                measured = record.get("usage") or {}
                for key in ("prompt_tokens", "completion_tokens"):
                    usage[key] += measured.get(key, 0)
                usage["cached_prompt_tokens"] += (
                    measured.get("prompt_tokens_details") or {}
                ).get("cached_tokens", 0)
                for scenario in scenarios.values():
                    scenario.add(record)
        if not requests:
            raise ValueError("input contains no requests")
        baseline_summary = baseline.summary()
        original_chars = baseline_summary["serialized_text_chars"]["cumulative"]
        projected = {}
        for name, scenario in scenarios.items():
            summary = scenario.measurements.summary()
            chars = summary["serialized_text_chars"]["cumulative"]
            padded = chars + len(requests) * args.state_padding_chars
            projected[name] = {
                "summary": summary,
                "serialized_text_char_reduction_fraction": round(1 - chars / original_chars, 6),
                "state_padding_sensitivity": {
                    "extra_chars_per_request": args.state_padding_chars,
                    "cumulative_chars_including_padding": padded,
                    "reduction_fraction_including_padding": round(1 - padded / original_chars, 6),
                    "note": "Arithmetic padding only; no invented state was used in projection.",
                },
                "skill_documents": scenario.skill_documents,
                "skill_responses": scenario.skill_responses,
                "distinct_skill_payload_chars": {
                    key: sum(item[key] for item in scenario.skill_responses)
                    for key in ("original_payload_chars", "compact_payload_chars")
                },
                "requests": scenario.measurements.rows,
            }
    return {
        "input": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "settings": {"max_chars": args.max_chars, "keep_rounds": args.keep_rounds,
                     "tool_max_chars": args.tool_max_chars},
        "units": "Unicode characters in compact JSON with ensure_ascii=False, not tokens or bytes",
        "text_measurement": (
            "Canonical {tools: original_tools, messages: text_only_messages}; image_url parts "
            "removed, source labels/annotations retained. Image counts are separate."
        ),
        "common_prefix_measurement": (
            "Longest common character prefix of consecutive canonical text-only request JSON; "
            "not a provider cache-hit prediction."
        ),
        "limitations": [
            f"Static historical-request replay; same original {len(requests)}-request trajectory, "
            "Python/tool calls, original system/user prompt and tool schemas. No API calls.",
            "Compact-guide scenario changes returned documentation only. It does not simulate "
            "new one-guide validation, altered decisions, future guide rereads after compaction, "
            "or new reachability decisions and execution outcomes.",
            "Every scenario shares one budget across chronological requests, but uses its own "
            "empty temporary workspace. No final episode plan/memory/ledger is imported into "
            "the past. Missing live state can make projected checkpoints too small.",
            "Padding sensitivity adds a conservative fixed allowance to every projected request "
            "for missing state; it is not an observed summary size or a strict future bound.",
            "All already-retained image presentations are preserved. Pixel data and image token "
            "cost are unavailable; text prefix excludes image parts and cannot estimate caching.",
            "Projected tokens, costs and success rate are unmeasured. Observed usage belongs only "
            "to the original completed run.",
        ],
        "observed_usage_only": usage,
        "distinct_retained_image_refs": len(refs),
        "original_requests": {"summary": baseline_summary, "requests": baseline.rows},
        "scenarios": projected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=REPO / "var/analysis/slimagent-cost/inputs.jsonl.gz")
    parser.add_argument("--output", type=Path,
                        default=REPO / "var/analysis/slimagent-cost/context_projection_report.json")
    parser.add_argument("--max-chars", type=int, default=48_000)
    parser.add_argument("--keep-rounds", type=int, default=8)
    parser.add_argument("--tool-max-chars", type=int, default=3_200)
    parser.add_argument("--state-padding-chars", type=int, default=8_000)
    args = parser.parse_args()
    if args.state_padding_chars < 0:
        parser.error("--state-padding-chars must be nonnegative")
    report = analyze(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "report": str(args.output.resolve()),
        "original": report["original_requests"]["summary"],
        "scenarios": {name: {key: value[key] for key in (
            "summary", "serialized_text_char_reduction_fraction", "state_padding_sensitivity",
        )} for name, value in report["scenarios"].items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
