"""Join an episode's executed actions to the policy's existing per-tool step counts."""
import json
import re

from .store import ResultStoreError


def _require_trace_object(trace):
    if isinstance(trace, list):
        # Independent benchmarks currently archive action arrays, without the
        # identity/layout proof required by the legacy command replay service.
        raise ValueError("该运行的动作记录暂不支持命令回放，仍可查看仿真视频")
    if not isinstance(trace, dict):
        raise ValueError("动作记录格式有误，无法按命令回放；仍可查看仿真视频")


def boundaries(trace, turns, result):
    _require_trace_object(trace)
    identity = (result["identity"]["simulation_run_id"], result["task_name"], result["seed"], result.get("layout_id"))
    if (trace.get("simulation_run_id"), trace.get("task"), trace.get("seed"), trace.get("layout")) != identity:
        raise ValueError("动作记录与本次运行的任务、seed、布局或运行编号不一致")
    if trace.get("schema") != "executed-actions-v1" or not re.fullmatch(r"[a-f0-9]{64}", str(trace.get("layout_sha256", ""))):
        raise ValueError("动作记录缺少布局文件校验值")
    actions = trace.get("actions")
    if not isinstance(turns, list) or not isinstance(actions, list):
        raise ValueError("命令或动作记录格式有误")
    commands = []
    cell = step = 0
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict) or turn.get("index") != index:
            raise ValueError("命令顺序不完整")
        delta = turn.get("env_steps")
        if type(delta) is not int or delta < 0:
            raise ValueError("存在未记录步数的命令，无法确定命令边界")
        if turn.get("tool") == "python":
            cell += 1
            if delta:
                commands.append(dict(cell=cell, start_step=step, end_step=step + delta))
        step += delta
    if step != len(actions):
        raise ValueError(f"策略共记录 {step} 步，仿真实际保存 {len(actions)} 步，无法对齐")
    return commands


def result_commands(store, batch, run, cell=None):
    result = store.get(batch, run)
    def artifact(name):
        try:
            path, _ = store.artifact_path(batch, run, name)
        except ResultStoreError as exc:
            raise ValueError(f"该运行缺少 {name}，无法按命令回放") from exc
        return json.loads(path.read_text(encoding="utf-8"))
    trace = artifact("actions.json")
    # Check before loading tool turns so an unsupported action format gets a
    # useful response even when the independent benchmark has no tool archive.
    _require_trace_object(trace)
    commands = boundaries(trace, artifact("tool_turns.json"), result)
    if cell is None:
        return dict(commands=commands, reason="" if commands else "该运行没有产生动作的 Python 命令")
    command = next((row for row in commands if row["cell"] == cell), None)
    if not command:
        raise ValueError("本次运行没有对应的命令边界")
    return {**trace, "schema": "action-prefix-v1", "command": command, "action_step": command["end_step"],
            "actions": trace["actions"][:command["end_step"]]}
