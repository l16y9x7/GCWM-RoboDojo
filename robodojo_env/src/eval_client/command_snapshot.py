"""Validate archived command inputs on the scheduler-assigned host and inside Isaac."""
import re


TASK = re.compile(r"[A-Za-z0-9_]+")


def snapshot_modes(data):
    if not isinstance(data, dict) or data.get("schema") not in {"post-command-v1", "post-command-v2", "action-prefix-v1"}:
        raise ValueError("不支持此快照格式")
    if not isinstance(data.get("task"), str) or not TASK.fullmatch(data["task"]):
        raise ValueError("任务名无效")
    if not isinstance(data.get("config_name", "arx_x5"), str) or not TASK.fullmatch(data.get("config_name", "arx_x5")):
        raise ValueError("无效的机器人配置名")
    for key in ("seed", "layout", "action_step"):
        if type(data.get(key)) is not int or data[key] < 0:
            raise ValueError("快照缺少有效的 " + key)
    cmd = data.get("command")
    if not isinstance(cmd, dict) or any(type(cmd.get(k)) is not int for k in ("cell","start_step","end_step")):
        raise ValueError("命令边界不完整")
    if not (cmd["cell"] > 0 and 0 <= cmd["start_step"] < cmd["end_step"] == data["action_step"]):
        raise ValueError("命令步数与记录不符")
    modes = []
    if data["schema"] != "action-prefix-v1":
        objects = data.get("objects")
        if not isinstance(objects, dict) or not data.get("robots") or type(data.get("physics_step")) is not int:
            raise ValueError("物理快照缺少机器人、物体或物理时钟")
        if all(v["kind"] in {"Rigid","Geometry","Fluid"} and
               (v["kind"] != "Fluid" or v.get("particle_velocities_local")) for v in objects.values()):
            modes.append("physical")
    if data["schema"] != "post-command-v1":
        if not isinstance(data.get("actions"),list) or len(data["actions"]) != data["action_step"]:
            raise ValueError("缺少到该命令结束为止的完整动作历史")
        if not re.fullmatch(r"[0-9a-f]{64}",str(data.get("layout_sha256",""))):
            raise ValueError("缺少布局文件校验值")
        modes.append("replay")
    return modes
