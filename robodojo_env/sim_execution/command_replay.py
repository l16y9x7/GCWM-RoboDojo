"""Isolated offline Isaac worker. One reconstruction at a time on its assigned GPU."""
import argparse
import hmac
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
TASK = re.compile(r"[A-Za-z0-9_]+")
JOB = re.compile(r"[0-9a-f]{32}")


def validate(data):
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


class Worker:
    def __init__(self, archive, jobs):
        self.archive = archive.resolve()
        self.jobs = jobs.resolve()
        self.jobs.mkdir(parents=True, exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=1)
        for path in self.jobs.glob("*/status.json"):
            previous = json.loads(path.read_text(encoding="utf8"))
            if previous.get("status") in {"queued", "running"}:
                self.status(path.parent, "failed", "回放服务曾重启，请重新提交此命令")

    def legacy(self, name):
        path = (self.archive / name).resolve(strict=True)
        if not path.is_relative_to(self.archive) or not re.fullmatch(r"command_\d+\.json",path.name):
            raise ValueError("无效的快照位置")
        data = json.loads(path.read_text(encoding="utf-8"))
        modes = validate(data)
        if int(path.stem.split("_")[-1]) != data["command"]["cell"]:
            raise ValueError("命令编号与文件不符")
        return data, modes

    def inventory(self):
        counts = {}
        for folder in self.archive.glob("*/*/*/*/*/episode_*_snapshots"):
            task, _, _, seed_dir, _, episode = folder.relative_to(self.archive).parts
            layout = re.fullmatch(r"episode_(\d+)_snapshots", episode)
            seed = seed_dir.split("_", 1)[0]
            if not layout or not seed.isdigit() or not TASK.fullmatch(task):
                continue
            count = sum(1 for path in folder.glob("command_*.json") if path.is_file())
            if count:
                key = (task, int(seed), int(layout[1]))
                counts[key] = counts.get(key, 0) + count
        return [dict(task=t, seed=s, layout=l, count=n) for (t,s,l),n in sorted(counts.items())]

    def catalog(self, task, seed, layout):
        if not TASK.fullmatch(task) or min(seed,layout)<0:
            raise ValueError("任务、seed 或布局无效")
        rows = []
        for path in (self.archive/task).glob(f"*/*/{seed}_*/*/episode_{layout:07d}_snapshots/command_*.json"):
            name = path.relative_to(self.archive).as_posix()
            data, modes = self.legacy(name)
            if (data["task"],data["seed"],data["layout"]) == (task,seed,layout):
                rows.append(dict(source=name, run=path.parent.parent.name, command=data["command"],
                                 schema=data["schema"], modes=modes))
        return sorted(rows,key=lambda r:(r["run"],r["command"]["cell"]),reverse=True)

    def history(self):
        rows = []
        for path in self.jobs.glob("*/origin.json"):
            origin = json.loads(path.read_text(encoding="utf8"))
            status = json.loads((path.parent / "status.json").read_text(encoding="utf8"))
            rows.append({**origin, "job": path.parent.name, "status": status["status"], "created": path.stat().st_mtime_ns})
        return sorted(rows, key=lambda row: row["created"], reverse=True)

    def submit(self, body):
        if "saved_job" in body:
            identifier = body["saved_job"]
            if not isinstance(identifier, str) or not JOB.fullmatch(identifier):
                raise ValueError("无效的已保存快照编号")
            source = self.jobs / identifier
            if json.loads((source / "status.json").read_text())["status"] != "completed":
                raise ValueError("快照尚未保存完成")
            saved = json.loads((source / "state.json").read_text(encoding="utf8"))
            modes = validate(saved)
            if (source / "origin.json").exists():
                body = {**body, "origin": json.loads((source / "origin.json").read_text())}
        elif "source" in body:
            saved,modes = self.legacy(body["source"])
        else:
            saved=body["snapshot"]
            modes=validate(saved)
        mode=body["mode"]
        if mode not in modes:
            raise ValueError("该记录未提供此恢复方式所需的数据")
        job=uuid4().hex
        directory=self.jobs/job
        directory.mkdir()
        (directory/"request.json").write_text(json.dumps(dict(mode=mode,snapshot=saved), allow_nan=False),encoding="utf8")
        self.status(directory,"queued")
        origin = body.get("origin")
        if (isinstance(origin, dict) and origin.get("run") == saved.get("simulation_run_id") and
                all(isinstance(origin.get(k), str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", origin[k]) for k in ("batch","run"))):
            entry = dict(batch=origin["batch"], run=origin["run"], cell=saved["command"]["cell"])
            pending = directory/"origin.tmp"
            pending.write_text(json.dumps(entry), encoding="utf8")
            pending.replace(directory/"origin.json")
        self.executor.submit(self.run,directory,saved,mode)
        return dict(job=job)

    def status(self,directory,status,error=None):
        value=dict(job=directory.name,status=status,error=error)
        temp=directory/"status.tmp"
        temp.write_text(json.dumps(value,ensure_ascii=False),encoding="utf8")
        temp.replace(directory/"status.json")

    def run(self,directory,saved,mode):
        self.status(directory,"running")
        try:
            env=dict(os.environ,ROBODOJO_NUM_ENVS="1",ROBODOJO_LAYOUT_ID=str(saved["layout"]),
                     ROBODOJO_OFFLINE_COMMAND=str(directory/"request.json"),ROBODOJO_RUN_ID=directory.name,EVAL_NUM="1")
            for name in ("ROBODOJO_WAVE_MANIFEST_PATH","ROBODOJO_POLICY_SESSION_ID","ROBODOJO_POLICY_ACCESS_URL"):
                env.pop(name,None)
            cmd=[sys.executable,"-m","src.eval_client.main","--task_name",saved["task"],
                 "--env_cfg_type",saved.get("config_name") or "arx_x5","--policy_name","robodojo",
                 "--device_id","0","--port","9090","--additional_info","offline-command","--seed",str(saved["seed"]),
                 "--headless","--enable_cameras"]
            with (directory/"run.log").open("wb") as log:
                result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode or not (directory/"outcome.json").is_file():
                with (directory/"run.log").open("rb") as log:
                    log.seek(max(0,log.seek(0,2)-24000)); lines=log.read().decode("utf8","replace").splitlines()
                detail=next((l for l in reversed(lines) if re.search(r"(Error|Exception):",l)),f"仿真退出码 {result.returncode}")
                raise ValueError(detail[-700:])
            self.status(directory,"completed")
        except Exception as exc:
            self.status(directory,"failed",str(exc))


def serve(archive,jobs,host,port,token):
    if not token: raise ValueError("COMMAND_REPLAY_TOKEN is required")
    worker=Worker(archive,jobs)
    class Handler(BaseHTTPRequestHandler):
        def respond(self,status,body):
            raw=json.dumps(body,ensure_ascii=False).encode()
            self.send_response(status); self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Content-Length",str(len(raw))); self.end_headers(); self.wfile.write(raw)
        def handle_api(self):
            if not hmac.compare_digest(self.headers.get("Authorization",""),"Bearer "+token):
                return self.respond(401,{"error":{"message":"unauthorized"}})
            url=urlsplit(self.path); parts=url.path.strip("/").split("/")
            try:
                if self.command=="GET" and parts==["history"]:
                    return self.respond(200, {"jobs": worker.history()})
                if self.command=="GET" and parts==["inventory"]:
                    return self.respond(200, {"records": worker.inventory()})
                if self.command=="GET" and parts==["source"]:
                    source = parse_qs(url.query)["source"][0]
                    saved, _ = worker.legacy(source)
                    return self.respond(200, saved)
                if self.command=="GET" and parts==["catalog"]:
                    q=parse_qs(url.query)
                    return self.respond(200,{"rows":worker.catalog(q["task"][0],int(q["seed"][0]),int(q["layout"][0]))})
                if self.command=="POST" and parts==["jobs"]:
                    n=int(self.headers.get("Content-Length","0"))
                    if not 0<n<=96*1024**2: raise ValueError("快照请求大小无效")
                    return self.respond(202,worker.submit(json.loads(self.rfile.read(n))))
                if self.command=="GET" and len(parts) in (2,3) and parts[0]=="jobs" and JOB.fullmatch(parts[1]):
                    directory=worker.jobs/parts[1]
                    if len(parts)==3 and parts[2]=="state":
                        return self.respond(200,json.loads((directory/"state.json").read_text()))
                    if len(parts)!=2: raise ValueError("unknown job field")
                    value=json.loads((directory/"status.json").read_text())
                    if value["status"]=="completed":
                        value.update(json.loads((directory/"outcome.json").read_text()))
                        if "modes" not in value:
                            value["modes"] = validate(json.loads((directory/"state.json").read_text(encoding="utf8")))
                    return self.respond(200,value)
                self.respond(404,{"error":{"message":"not found"}})
            except (ValueError,KeyError,TypeError,IndexError,OSError) as exc:
                self.respond(400,{"error":{"message":str(exc)}})
        do_GET=do_POST=handle_api
    ThreadingHTTPServer((host,port),Handler).serve_forever()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--jobs",type=Path,required=True)
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=29564)
    args=parser.parse_args()
    serve(args.archive,args.jobs,args.host,args.port,os.environ.get("COMMAND_REPLAY_TOKEN"))
