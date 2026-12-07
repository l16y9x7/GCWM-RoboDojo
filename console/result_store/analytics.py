"""Small batch usage summaries derived from recorded OpenAI-compatible events."""
from __future__ import annotations

import json
from collections import defaultdict
from threading import RLock

from .history import step_usage


_OFFICIAL_OPENAI_PRICES = {
    # USD per million tokens, from https://openai.com/api/pricing/.
    "gpt-6.2-sol": {"input": 2.0, "cached": 0.10, "output": 10.0},
    "gpt-6.2-astra": {"input": 8.0, "cached": 0.40, "output": 40.0},
}
_PRICE_LOCK = RLock()


def _read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _usage(event):
    if not isinstance(event, dict):
        return None
    value = event.get("usage")
    if isinstance(value, dict):
        return value
    for key in ("response", "result", "data", "generation"):
        nested = event.get(key)
        if isinstance(nested, dict) and isinstance(nested.get("usage"), dict):
            return nested["usage"]
    return None


def _count(value, *keys):
    for key in keys:
        try:
            if value.get(key) not in (None, ""):
                return max(0, int(value[key]))
        except (AttributeError, TypeError, ValueError):
            continue
    return 0


def _usage_fields(value):
    details = value.get("prompt_tokens_details")
    return (
        _count(value, "prompt", "prompt_tokens", "input_tokens"),
        _count(value, "completion", "completion_tokens", "output_tokens"),
        _count(value, "cached", "cached_tokens", "cached_input_tokens") or
        _count(details if isinstance(details, dict) else {}, "cached_tokens"),
    )


def _pricing(model):
    with _PRICE_LOCK:
        return dict(_OFFICIAL_OPENAI_PRICES.get(model, {}))


def _metric_sources(result_store, batch_id):
    history = result_store.history
    roots = [result_store.root]
    if history and history.root != result_store.root:
        roots.append(history.root)
    for root in roots:
        for directory in root.glob(f"{batch_id}/results/*"):
            if directory.is_dir() and not directory.is_symlink():
                yield directory
    if history:
        yield from history.agent_run_directories(batch_id)


def _usage_summary(rows):
    rows = [row for row in rows if row["input_tokens"] is not None]
    count = len(rows)
    priced = bool(rows) and all(row["cost_usd"] is not None for row in rows)
    total_cost = sum(row["cost_usd"] for row in rows) if priced else None
    return {
        "episode_count": count,
        "input_tokens": sum(row["input_tokens"] for row in rows) / count if count else None,
        "estimated_cost_usd": total_cost / count if priced else None,
        "total_estimated_cost_usd": total_cost,
        "cost_available": priced,
    }


def batch_metrics(result_store, batch_id, batch):
    """Summarize usage by scheduler item, using only that item's latest attempt."""
    items = batch.get("items") or []
    by_id = {str(item.get("item_id")): item for item in items if item.get("item_id")}
    latest_execution = {}
    for item_id, item in by_id.items():
        attempts = item.get("attempts") or []
        if attempts:
            latest_execution[item_id] = str(attempts[-1].get("execution_id") or "")

    directories = {}
    snapshots = {}
    for directory in _metric_sources(result_store, batch_id):
        if any((directory / name).is_symlink() for name in (
            "batch_runtime.json", "openai_events.jsonl", "result.json", "robodojo.json",
        )):
            continue
        runtime = _read_json(directory / "batch_runtime.json")
        item_id = str(runtime.get("item_id") or "")
        if runtime.get("batch_id") != batch_id or item_id not in by_id:
            continue
        item = by_id[item_id]
        expected_execution = item.get("execution_id") or latest_execution.get(item_id)
        actual_execution = str(runtime.get("execution_id") or "")
        if expected_execution and actual_execution and expected_execution != actual_execution:
            continue
        if item.get("simulation_run_id") and runtime.get("simulation_run_id") not in (None, item["simulation_run_id"]):
            continue
        manifest = directory / "manifest.json"
        if manifest.is_file() and not manifest.is_symlink():
            snapshots[item_id] = _read_json(manifest)
        previous = directories.get(item_id)
        event_path = directory / "openai_events.jsonl"
        previous_event_path = previous / "openai_events.jsonl" if previous else None
        has_events = event_path.is_file() and event_path.stat().st_size > 0
        previous_has_events = bool(
            previous_event_path and previous_event_path.is_file() and previous_event_path.stat().st_size > 0
        )
        if (previous is None or has_events > previous_has_events or
                (has_events == previous_has_events and directory.stat().st_mtime > previous.stat().st_mtime)):
            directories[item_id] = directory

    metrics = {}
    for item_id, directory in directories.items():
        event_path = directory / "openai_events.jsonl"
        usage_by_model = defaultdict(lambda: [0, 0, 0])
        input_tokens = output_tokens = 0
        inference_seconds = 0.0
        request_count = 0
        has_usage = False
        try:
            for line in event_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("type") == "request":
                    try:
                        status_code = event.get("status_code")
                        succeeded = event.get("ok") is True if "ok" in event else status_code in (None, 200)
                        if succeeded:
                            inference_seconds += max(0.0, float(event.get("latency_s") or 0))
                            request_count += 1
                    except (TypeError, ValueError):
                        pass
                usage = _usage(event)
                if usage is None:
                    continue
                prompt, completion, cached = _usage_fields(usage)
                input_tokens += prompt
                output_tokens += completion
                if prompt or completion:
                    totals = usage_by_model[str(event.get("model") or "")]
                    totals[0] += prompt
                    totals[1] += completion
                    totals[2] += cached
                has_usage = has_usage or bool(prompt or completion)
        except OSError:
            pass
        result = _read_json(directory / "result.json")
        generation = result.get("generation") if isinstance(result.get("generation"), dict) else {}
        runtime = _read_json(directory / "robodojo.json")
        runtime.update(_read_json(directory / "batch_runtime.json"))
        model = str(runtime.get("model") or result.get("model") or generation.get("model") or "")
        cost = 0.0 if has_usage else None
        for event_model, (prompt, completion, cached) in usage_by_model.items():
            rates = _pricing(event_model or model)
            if not rates:
                cost = None
                break
            cached = min(cached, prompt)
            cost += ((prompt - cached) * rates["input"] + cached * rates.get("cached", rates["input"]) +
                     completion * rates["output"]) / 1_000_000
        metrics[item_id] = {
            "simulation_run_id": runtime.get("simulation_run_id"),
            **step_usage(by_id[item_id].get("task_name"), saved=snapshots.get(item_id),
                         runtime_limit=by_id[item_id].get("step_limit"), result=result, directory=directory),
            "input_tokens": input_tokens if has_usage else None,
            "output_tokens": output_tokens if has_usage else None,
            "inference_seconds": inference_seconds if request_count else None,
            "request_count": request_count,
            "cost_usd": cost,
        }

    terminal = [item for item in items if item.get("state") in {"succeeded", "failed", "exception"}
                and item.get("duration_seconds") is not None]
    terminal_by_id = {str(item.get("item_id")): item for item in terminal}
    terminal_ids = set(terminal_by_id)
    terminal_metrics = {item_id: metrics[item_id] for item_id in terminal_ids if item_id in metrics}
    measured_ids = {item_id for item_id, row in terminal_metrics.items()
                    if row["inference_seconds"] is not None}
    durations = [float(terminal_by_id[item_id]["duration_seconds"]) for item_id in measured_ids]
    inference = [terminal_metrics[item_id]["inference_seconds"] for item_id in measured_ids]
    # A requeued item can still have a previous attempt's archive until it is assigned again.
    live_usage = _usage_summary(row for item_id, row in metrics.items()
                                if by_id[item_id].get("state") not in (None, "queued"))
    return {
        "batch_id": batch_id,
        "average_simulation_seconds": sum(durations) / len(durations) if durations else None,
        "average_inference_seconds": sum(inference) / len(inference) if inference else None,
        **_usage_summary(terminal_metrics.values()),
        "live_usage": live_usage,
        "cost_basis": "OpenAI official API prices; cached input uses the official cached-input rate",
        "items": metrics,
    }
