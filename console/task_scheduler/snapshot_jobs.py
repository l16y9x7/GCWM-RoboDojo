"""Store offline simulation inputs and outputs alongside their scheduled batch."""
import json
import re
from uuid import uuid4

from result_store.command_archive import CommandArchive
from .service import SchedulerError


JOB_ID = re.compile(r"[0-9a-f]{32}")


def continuation_archive(store):
    # The web collector can add index entries while the scheduler is running.
    return CommandArchive(CommandArchive.configured_root(store), store)


def continuation_batch(service, store, body):
    jobs = body.get("jobs")
    if (not isinstance(jobs, list) or not jobs or
            any(not isinstance(job, str) or not JOB_ID.fullmatch(job) for job in jobs)):
        raise ValueError("请选择已归档的指令快照")
    archive = continuation_archive(store)
    plan, sources = [], []
    for job in jobs:
        entry = archive.entry(job)
        if not entry or "replay" not in entry[1]["modes"]:
            raise ValueError("续跑需要包含完整动作记录的归档快照")
        row = entry[1]
        plan.append(dict(task_name=row["task"], seed=row["seed"], layout_id=row["layout"]))
        sources.append(dict(job=row["job"], batch=row["batch"], run=row["run"], command=row["command"]))
    if len({source["job"] for source in sources}) != len(sources):
        raise ValueError("同一快照不能重复加入批次")
    if len({item["task_name"] for item in plan}) != 1:
        raise ValueError("同一批次只能选择同一任务的快照")
    return service.create_batch({"name": f"{plan[0]['task_name']} · 快照续跑", "task_plan": plan},
                                continuation_sources=sources)


def continuation_state(store, job):
    entry = continuation_archive(store).entry(job)
    if not entry:
        raise SchedulerError("snapshot_missing", "来源快照不存在", 404)
    return json.loads(entry[0].read_bytes())["state"]


def submit(service, store, body):
    mode = body.get("mode")
    snapshot = body.get("snapshot")
    if mode not in ("physical", "replay") or not isinstance(snapshot, dict):
        raise ValueError("请选择快照和恢复方式")
    command = snapshot.get("command")
    if not isinstance(command, dict) or type(command.get("cell")) is not int:
        raise ValueError("无效的指令编号")
    if type(snapshot.get("layout")) is not int or snapshot["layout"] < 0:
        raise ValueError("快照缺少布局编号")
    if mode == "physical" and (not snapshot.get("robots") or not isinstance(snapshot.get("objects"), dict)):
        raise ValueError("快照缺少物理状态")
    job = uuid4().hex
    batch_id = "batch_" + job
    directory = store.root / batch_id / "snapshot"
    directory.mkdir(parents=True)
    request = directory / "request.json"
    try:
        CommandArchive._write(request, {"mode": mode, "snapshot": snapshot})
        operation = "恢复物理状态" if mode == "physical" else "指令回放"
        service.create_batch({
            "name": f"{operation} · {snapshot.get('task')} · 指令 {command['cell']}",
            "task_plan": [dict(task_name=snapshot.get("task"), seed=snapshot.get("seed"),
                               layout_id=snapshot["layout"])],
        }, snapshot_job=job)
    except Exception:
        request.unlink(missing_ok=True)
        directory.rmdir()
        directory.parent.rmdir()
        raise
    return {"job": job, "batch_id": batch_id}


def access(service, store, job, field="", body=None):
    batch = service.get_batch("batch_" + job)
    if batch.get("snapshot_job") != job:
        raise SchedulerError("not_found", "未找到恢复任务", 404)
    directory = store.root / batch["batch_id"] / "snapshot"
    item = batch["items"][0]
    run = item.get("simulation_run_id")
    if field == "request":
        return json.loads((directory / "request.json").read_bytes())
    if field == "output" and body is not None:
        if not run or body.get("simulation_run_id") != run:
            raise SchedulerError("stale_attempt", "恢复任务的运行编号已变更", 409)
        if not all(isinstance(body.get(k), dict) for k in ("outcome", "state")):
            raise ValueError("缺少恢复结果")
        CommandArchive._write(directory / (run + ".json"), body)
        return {"saved": True}
    status = {"succeeded": "completed", "assigned": "running", "preparing": "running"}.get(
        item["state"], item["state"])
    if batch["state"] in {"paused", "stopped", "cancelled", "stopping", "failed"}:
        status = batch["state"]
    data = dict(job=job, batch_id=batch["batch_id"], status=status, gpu_id=item["gpu_id"],
                workstation_id=item["workstation_id"], blocked_reason=item["blocked_reason"])
    if status == "completed":
        output = json.loads((directory / (run + ".json")).read_bytes())
        if field == "state":
            return output["state"]
        data.update(output["outcome"])
    elif field == "state":
        raise SchedulerError("not_ready", "恢复任务尚未完成", 409)
    elif status == "failed":
        data["error"] = ((item.get("result") or {}).get("error") or {}).get("message") or "仿真恢复失败"
    return data
