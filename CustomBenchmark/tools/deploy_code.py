"""Publish this standalone checkout and optionally build its image on 63.

Only /data3/CustomBenchmark and the new independent data root may be written.
No GPU, policy, existing container or existing service is started or stopped.
"""
from __future__ import annotations
import argparse
import datetime
import getpass
import hashlib
import json
from pathlib import Path
import posixpath
import shlex
import sys
import paramiko

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/data3/CustomBenchmark"
DATA = "/data2/skylar/custom-benchmark"
EXCLUDED = {"__pycache__",".pytest_cache",".git",".venv","venv","var","outputs","results",".test-deps"}


def collect():
    files = []
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if any(p in EXCLUDED for p in relative.parts) or not path.is_file():
            continue
        if path.name in {".env",".secrets"} or path.suffix in {".pyc",".pem",".key"}:
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Refusing a linked local deployment file: " + str(path))
        data = path.read_bytes()
        files.append({"path":relative.as_posix(),"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()})
    return files


def run(client,password,code,sudo=False):
    cmd = "python3 -c " + shlex.quote(code)
    if sudo:
        cmd = "sudo -S -p '' " + cmd
    stdin,stdout,stderr = client.exec_command(cmd,timeout=1200)
    if sudo:
        stdin.write(password+"\n");stdin.flush()
    stdin.channel.shutdown_write()
    output,error=stdout.read().decode(),stderr.read().decode()
    status=stdout.channel.recv_exit_status()
    if status:
        raise RuntimeError(f"Remote command failed ({status}): {error[-4000:]} {output[-2000:]}")
    return json.loads(output)


def mkdirs(sftp,path):
    current = ""
    for part in path.split("/"):
        if not part:
            continue
        current += "/"+part
        try:
            sftp.stat(current)
        except FileNotFoundError:
            sftp.mkdir(current)


PREFLIGHT = r'''
import json,pathlib,subprocess
docker=['docker','-H','unix:///run/robodojo-docker/docker.sock']
tag='robodojo-go-sim:score-f8a2372-v2-fbe5c8167236'
expected='sha256:938415e75af66c84f55aab816ed64dfce4d17713d69bbd3c1b2e22770d348bd8'
actual=subprocess.check_output(docker+['image','inspect',tag,'--format','{{.Id}}'],text=True).strip()
assert actual==expected,'Pinned base image changed'
probe="import importlib.metadata,json; names=['websockets','pydantic','msgpack-numpy','numpy','isaacsim','isaaclab']; print(json.dumps({n:importlib.metadata.version(n) for n in names}))"
result=subprocess.run(docker+['run','--rm','--network=none','--entrypoint','/root/miniconda3/envs/RoboDojo/bin/python',tag,'-c',probe],capture_output=True,text=True)
target=pathlib.Path('/data3/CustomBenchmark')
print(json.dumps({'base_image':actual,'package_probe_exit':result.returncode,'packages_stdout':result.stdout,'packages_stderr':result.stderr,'target_exists':target.exists(),'target_entries':[p.name for p in target.iterdir()] if target.is_dir() else [],'gpu_used':False}))
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host",default="192.168.100.63")
    p.add_argument("--user",default="slim")
    p.add_argument("--port",type=int,default=22)
    p.add_argument("--identity",type=Path)
    p.add_argument("--password-auth",action="store_true")
    p.add_argument("--preflight-only",action="store_true")
    p.add_argument("--build",action="store_true")
    p.add_argument("--report",type=Path,required=True)
    args=p.parse_args()
    password=getpass.getpass("63 SSH/sudo password: ") if args.password_auth else None
    client=paramiko.SSHClient();client.load_system_host_keys();client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(args.host,port=args.port,username=args.user,password=password,key_filename=str(args.identity) if args.identity else None,
                   allow_agent=not args.password_auth,look_for_keys=not args.password_auth,timeout=20)
    try:
        if password is None:
            password=getpass.getpass("63 sudo password: ")
        report={"preflight":run(client,password,PREFLIGHT,sudo=True)}
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2),encoding="utf-8")
        if args.preflight_only:
            print(json.dumps(report));return
        items=collect()
        stage=DATA+"/deploy_staging/"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        sftp=client.open_sftp()
        try:
            for item in items:
                path=stage+"/"+item["path"]
                mkdirs(sftp,posixpath.dirname(path));sftp.put(str(ROOT/item["path"]),path)
        finally:
            sftp.close()
        print(json.dumps({"phase":"uploaded_staging","files":len(items),"stage":stage}),flush=True)
        install = r'''
import hashlib,json,pathlib,shutil,os
dest=pathlib.Path('/data3/CustomBenchmark');stage=pathlib.Path(STAGE);items=ITEMS
assert stage.resolve().is_relative_to(pathlib.Path('/data2/skylar/custom-benchmark/deploy_staging'))
assert not dest.is_symlink() and dest.resolve()==dest
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
marker=dest/'.custombenchmark_deployment.json'
previous=json.loads(marker.read_text()) if marker.is_file() else None
expected={r['path']:r['sha256'] for r in items}
for row in items:
 source=stage/row['path'];target=dest/row['path']
 assert source.resolve().is_relative_to(stage) and not source.is_symlink()
 assert hashfile(source)==row['sha256'],'Staging hash mismatch'
 assert target.resolve().is_relative_to(dest) and not target.is_symlink()
 if target.exists():
  if previous is None: assert hashfile(target)==row['sha256'],'Preexisting non-task file differs: '+row['path']
  else:
   assert previous['benchmark_id']=='custom10'
   old={r['path']:r['sha256'] for r in previous['files']}
   assert hashfile(target) in {old.get(row['path']),row['sha256']},'Target modified independently: '+row['path']
if dest.exists() and previous is None:
 for current in dest.rglob('*'):
  if current.is_file():assert current.relative_to(dest).as_posix() in expected,'Unexpected preexisting target file'
dest.mkdir(parents=True,exist_ok=True)
for row in items:
 target=dest/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
 if not target.exists() or hashfile(target)!=row['sha256']:shutil.copy2(stage/row['path'],target)
 assert hashfile(target)==row['sha256']
manifest={'benchmark_id':'custom10','version':'0.1.0','source_stage':str(stage),'files':items}
marker.write_text(json.dumps(manifest,indent=2))
print(json.dumps({'target':str(dest),'file_count':len(items),'manifest_sha256':hashfile(marker)}))
'''.replace("STAGE",repr(stage)).replace("ITEMS",repr(items))
        report["deployment"]=run(client,password,install,sudo=True)
        report["files"]=items
        args.report.write_text(json.dumps(report,indent=2),encoding="utf-8")
        if args.build:
            print(json.dumps({"phase":"building_image","log":DATA+"/validation/build.log"}),flush=True)
            build = r'''
import json,pathlib,subprocess
root=pathlib.Path('/data3/CustomBenchmark');log=pathlib.Path('/data2/skylar/custom-benchmark/validation/build.log')
log.parent.mkdir(parents=True,exist_ok=True)
with log.open('w') as stream:
 result=subprocess.run(['python3',str(root/'tools/deploy_image.py')],cwd=root,stdout=stream,stderr=subprocess.STDOUT)
docker=['docker','-H','unix:///run/robodojo-docker/docker.sock'];image='custom-benchmark:0.1.0-migration'
image_id=subprocess.check_output(docker+['image','inspect',image,'--format','{{.Id}}'],text=True).strip() if result.returncode==0 else None
report={'exit_code':result.returncode,'image':image,'image_id':image_id,'log':str(log),'gpu_used':False}
print(json.dumps(report))
'''
            report["build"]=run(client,password,build,sudo=True)
            args.report.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps({"report":str(args.report),"deployment":report.get("deployment"),"build":report.get("build")}))
    finally:
        client.close()


if __name__ == "__main__":
    main()
