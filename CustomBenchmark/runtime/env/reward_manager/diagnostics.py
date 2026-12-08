"""Read-only observations of the evaluator for the worker log and per-run result archive."""

import json
import math
import re
import sys
from datetime import datetime, timezone
from functools import partial, wraps
from numbers import Integral, Real
from pathlib import Path
from types import FunctionType


def _log_value(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _log_value(v) for k, v in value.items() if k != "env_idx"}
    if isinstance(value, (list, tuple)):
        return [_log_value(v) for v in value]
    if type(value).__module__.split(".")[0] in {"numpy", "torch"} and getattr(value, "ndim", None) == 0:
        return _log_value(value.item())
    if type(value).__module__ == "numpy" and hasattr(value, "shape"):
        return _log_value(value.tolist())
    return getattr(value, "__qualname__", type(value).__name__)


def score_diagnostics_path(results_root, run_id):
    if (not results_root or not isinstance(run_id, str) or run_id in {".", ".."}
            or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", run_id)):
        return None
    return Path(results_root) / "_runtime" / "scores" / run_id / "score_diagnostics.jsonl"


def _worker_log(line):
    try:
        print(line, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def _log_only(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        if self.disabled:
            return
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            # Losing telemetry must not terminate a slot or change its grade.
            self.disabled = True
            _worker_log(f"[score_diagnostic] log unavailable: {type(exc).__name__}")
    return guarded


class ScoreDiagnostics:
    def __init__(self, env):
        self.env = env
        self.slot = getattr(env, "slot", None)
        self.world = env.world if self.slot is not None else env
        self.reset()

    def reset(self):
        self.disabled = False
        self.latest = [{} for _ in range(self.env.num_envs)]
        self.last_emitted = [{} for _ in range(self.env.num_envs)]
        self.last_progress = {}
        self.archive_warnings = set()

    def _slot(self, idx):
        return idx if self.slot is None else self.slot

    @staticmethod
    def _key(check):
        # Some tasks rebuild the same descriptor on each check, e.g. toast and
        # build_tower. Key them by meaning so these do not grow the episode cache.
        if callable(check):
            return check
        return check[0], json.dumps(_log_value(check[1]), sort_keys=True, separators=(",", ":"))

    def _emit(self, idx, kind, **fields):
        slot = self._slot(idx)
        items = getattr(self.world, "station_items", None) or getattr(self.world, "score_wave_items", None)
        item = (items[slot] or {}) if items else {}
        layouts = getattr(self.world, "env_seeds", ())
        event = {
            "event": "score_diagnostic", "kind": kind,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "simulation_run_id": item.get("simulation_run_id") or getattr(self.world, "run_id", None),
            "workstation_id": item.get("workstation_id"), "slot": slot,
            "task": getattr(self.env, "task_name", None), "seed": getattr(self.env, "eval_seed", None),
            "layout_id": (layouts[slot] if layouts is not None and slot < len(layouts) and layouts[slot] is not None
                          else item.get("layout_id")),
            "sim_step": self.world.take_action_cnt[slot], **fields,
        }
        line = json.dumps(_log_value(event), ensure_ascii=False, separators=(",", ":"))
        _worker_log(line)
        # Vacant slots in a resident or wave worker have no run of their own.
        run = item.get("simulation_run_id") if items else event["simulation_run_id"]
        path = score_diagnostics_path(getattr(self.world, "score_archive_root", None), run)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
            except OSError as exc:
                if path not in self.archive_warnings:
                    self.archive_warnings.add(path)
                    _worker_log(f"[score_diagnostic] cannot archive {run}: {exc}")

    def _describe(self, idx, check, group="any_of", budget=None):
        if isinstance(check, list):
            if budget is None:
                budget = [24]
            child_group = "all_of" if group == "any_of" else "any_of"
            children = []
            for child in check:
                if budget[0] == 0:
                    return {group: children, "omitted": len(check) - len(children)}
                children.append(self._describe(idx, child, child_group, budget))
            return {group: children}
        if budget is not None:
            budget[0] -= 1
        if isinstance(check, partial):
            info = {"check": getattr(check.func, "__qualname__", type(check.func).__name__),
                    "bound_args": check.args, "parameters": check.keywords}
        elif callable(check):
            info = {"check": getattr(check, "__qualname__", type(check).__name__)}
            if isinstance(check, FunctionType) and check.__closure__:
                info["parameters"] = {
                    name: cell.cell_contents for name, cell in zip(check.__code__.co_freevars, check.__closure__)
                    if isinstance(cell.cell_contents, (str, int, float, bool))
                }
        else:
            info = {"check": check[0], "parameters": check[1]}
        last = self.latest[idx].get(self._key(check))
        if last is not None:
            step, value, metrics = last
            info.update(observed_step=step, value=value)
            if metrics:
                info["measured"] = metrics
        return info

    @_log_only
    def observe(self, idx, check, value, metrics):
        step = int(self.world.take_action_cnt[self._slot(idx)])
        key = self._key(check)
        self.latest[idx][key] = (step, value, metrics)
        state = (value, metrics.get("reason"), metrics.get("opening_crossed"),
                 bool(metrics.get("outside_particles_raw")), bool(metrics.get("cup_particles")))
        previous = self.last_emitted[idx].get(key)
        if previous and previous[0] == state and (not metrics or step - previous[1] < 50):
            return
        self.last_emitted[idx][key] = (state, step)
        self._emit(idx, "check", **self._describe(idx, check))

    @_log_only
    def summary(self, manager, idx, success, score, *, final=False, reason=None):
        stages = manager.check_list[idx]
        final_stages = manager.final_check_list[idx]
        counts = [(q[-1], q[-2]) for q in manager.trigger_query_list[idx]]
        counts.extend((q[2], q[1]) for q in manager.query_list[idx])
        remaining = {
            "sequence": len(stages), "final": len(final_stages), "triggers": len(manager.trigger_check_list[idx]),
        }
        state = (success, score, *remaining.values(), tuple(counts),
                 len(manager.score_achieved[idx]), manager.score_completed_count[idx],
                 len(manager.final_score_achieved[idx]), manager.final_score_completed_count[idx])
        if not final and self.last_progress.get(idx) == state:
            return
        self.last_progress[idx] = state
        fields = {"success": success, "score": score, "remaining": remaining}
        if stages:
            fields["next_stage"] = self._describe(idx, stages[0], "all_of")
        if final_stages:
            fields["next_final_stage"] = self._describe(idx, final_stages[0], "all_of")
        if manager.trigger_check_list[idx]:
            when, then, mode, previous = manager.trigger_check_list[idx][0]
            fields["next_trigger"] = {"mode": mode, "last_condition": previous,
                                      "when": self._describe(idx, when, "all_of"),
                                      "then": self._describe(idx, then, "all_of")}
        for label, meta, entries, achieved, count in (
            ("process_scoring", manager.score_meta[idx], manager.score_list[idx],
             manager.score_achieved[idx], manager.score_completed_count[idx]),
            ("final_scoring", manager.final_score_meta[idx], manager.final_score_list[idx],
             manager.final_score_achieved[idx], manager.final_score_completed_count[idx]),
        ):
            mode = meta["mode"]
            if mode is None:
                continue
            info = {"mode": mode, "scale": meta["gradient"], "completed": len(achieved) if mode == "paired" else count}
            if "reported_count" in meta:
                info["reported_count"] = meta["reported_count"]
            if mode == "transition" and count < len(entries):
                info["next"] = self._describe(idx, entries[count], "all_of")
            elif mode != "transition":
                info["remaining"] = len(entries)
                if final and entries:
                    checks = entries[0][0] if mode == "paired" else entries[0]
                    info["first_pending"] = self._describe(idx, checks, "all_of")
            fields[label] = info
        if counts:
            fields["queries"] = [
                {"observed": observed, "required": required, "when": self._describe(idx, condition, "all_of"),
                 "checks": self._describe(idx, checks, "all_of")}
                for condition, checks, _, _, required, observed in manager.trigger_query_list[idx]
            ] + [
                {"observed": observed, "required": required, "checks": self._describe(idx, checks, "all_of")}
                for checks, required, observed in manager.query_list[idx]
            ]
        if reason:
            fields["reason"] = reason
        self._emit(idx, "final" if final else "progress", **fields)
