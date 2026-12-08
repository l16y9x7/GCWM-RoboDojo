"""Assemble one complete Agent Track seed from the original simulator reports."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from core.task_catalog import agent_evaluation_plan
from core.benchmark_registry import benchmark_key
from .store import ResultStore, ResultStoreError


def official_summary_zip(batch: dict, store: ResultStore) -> bytes:
    if benchmark_key(batch) != ("robodojo", "legacy"):
        raise ResultStoreError("wrong_benchmark", "官方成绩汇总仅适用于 RoboDojo legacy", 409)
    items = batch["items"]
    if any(benchmark_key(item) != ("robodojo", "legacy") for item in items):
        raise ResultStoreError("wrong_benchmark", "官方成绩汇总不可混入其他 Benchmark", 409)
    if not items or batch["state"] != "completed":
        raise ResultStoreError("batch_incomplete", "请在整批评测完成后导出", 409)
    seed = items[0]["seed"]
    expected = {(p["task_name"], p["layout_id"]) for p in agent_evaluation_plan(seed)}
    actual = {(i["task_name"], i.get("layout_id")) for i in items if i["seed"] == seed}
    if actual != expected or len(items) != len(expected):
        raise ResultStoreError("incomplete_agent_plan", "需要完整的单 Seed Agent 评测布局才能导出", 409)
    groups = defaultdict(dict)
    run_identity = None
    for item in items:
        task, layout = item["task_name"], item["layout_id"]
        label = f"{task} 布局 {layout}"
        if item["state"] not in {"succeeded", "failed"} or not item.get("result_id"):
            raise ResultStoreError("result_incomplete", f"{label} 缺少有效的仿真成绩", 409)
        try:
            path, _ = store.artifact_path(batch["batch_id"], item["result_id"], "_result.json")
            report = json.loads(path.read_text(encoding="utf-8"))
            manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
            if benchmark_key(manifest.get("identity")) != ("robodojo", "legacy"):
                raise ValueError("原始成绩来自其他 Benchmark")
            source = PurePosixPath(manifest["source_report_path"]).parts
            detail, = report["details"].values()
            score = detail["score"]
            if (len(source) < 6 or source[-6] != task or source[-1] != "_result.json"
                    or not source[-3].startswith(f"{seed}_")
                    or detail.get("layout_id") != layout or type(detail["success"]) is not bool
                    or type(score) not in (int, float) or not 0 <= score <= 1):
                raise ValueError("原始成绩与工位记录不一致")
            policy, embodiment = source[-5:-3]
            for part in (policy, embodiment):
                store._component(part, "official result directory")
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ResultStoreError("invalid_native_report", f"{label} 的原始报告缺失或不匹配", 409) from exc
        if run_identity is None:
            run_identity = (policy, embodiment)
        elif run_identity != (policy, embodiment):
            raise ResultStoreError("mixed_evaluation", "同一份汇总需要使用相同策略和机器人", 409)
        groups[task][layout] = detail

    script = Path(__file__).resolve().parents[2] / "robodojo_env/scripts/internal/summarize_result.py"
    if not script.is_file():
        raise ResultStoreError("summary_unavailable", "找不到官方汇总脚本 summarize_result.py", 503)
    policy, embodiment = run_identity
    batch_id = store._component(batch["batch_id"], "batch_id")
    run_time = datetime.fromisoformat(batch["updated_at"].replace("Z", "+00:00"))
    timestamp = run_time.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="robodojo-summary-") as tmp:
        root = Path(tmp) / "RoboDojo"
        for task, records in groups.items():
            details = dict(sorted(records.items()))
            count = len(details)
            report = {"eval_time": count, "success_rate": sum(r["success"] for r in details.values()) / count,
                      "score": 100 * sum(r["score"] for r in details.values()) / count, "details": details}
            directory = root / task / policy / embodiment / f"{seed}_batch={batch_id}" / timestamp
            directory.mkdir(parents=True)
            (directory / "_result.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        process = subprocess.run([sys.executable, str(script)], cwd=root,
                                 env={**os.environ, "ROBODOJO_EVAL_ROOT": str(root), "PYTHONUTF8": "1"},
                                 capture_output=True)
        if process.returncode or not (root / "_summary.md").is_file():
            raise ResultStoreError("summary_failed", "官方汇总脚本未生成 _summary.md", 500)
        archive = io.BytesIO()
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    bundle.write(file, file.relative_to(tmp))
        return archive.getvalue()
