"""Isolated 63 validation: no-policy transport/USD checks and gated physics smoke.

All test containers and outputs belong to custom10. Previous services are read
only for resource availability and are never restarted, stopped or modified.
"""
from __future__ import annotations
import argparse
import getpass
import json
from pathlib import Path
import shlex
import paramiko

DATA = "/data2/skylar/custom-benchmark"
IMAGE = "custom-benchmark:0.1.0-migration"


def remote(client,password,code,python="python3"):
    stdin,out,err=client.exec_command("sudo -S -p '' "+shlex.quote(python)+" -c "+shlex.quote(code),timeout=600)
    stdin.write(password+"\n");stdin.flush();stdin.channel.shutdown_write()
    result=out.read().decode();error=err.read().decode();status=out.channel.recv_exit_status()
    if status:
        raise RuntimeError(f"Remote validation failed {status}: {error[-3500:]} {result[-1000:]}")
    return json.loads(result)


COMMON = r'''
import json,pathlib,subprocess,datetime,shutil,time,urllib.request
data=pathlib.Path('/data2/skylar/custom-benchmark');image='custom-benchmark:0.1.0-migration'
docker=['docker','-H','unix:///run/robodojo-docker/docker.sock']
assets=data/'assets/releases/custom10-v0.1.0/Assets'
deps=data/'runtime/dependencies/custom10-v0.1.0'
def run(command):
 result=subprocess.run(command,capture_output=True,text=True)
 return {'exit_code':result.returncode,'stdout':result.stdout,'stderr':result.stderr}
'''

CHECKS = COMMON + r'''
target=data/'validation/non_gpu';target.mkdir(parents=True,exist_ok=True)
base=docker+['run','--rm','--network=none','--env','PYTHONDONTWRITEBYTECODE=1']
transport=run(base+['--mount','type=bind,src=/data3/CustomBenchmark/tools/check_xpl_transport.py,dst=/opt/CustomBenchmark/tools/check_xpl_transport.py,readonly',image,'python','tools/check_xpl_transport.py'])
usd=run(base+['--mount','type=bind,src=/data3/CustomBenchmark/tools/assets_validate.py,dst=/opt/CustomBenchmark/tools/assets_validate.py,readonly','--mount',f'type=bind,src={assets},dst=/assets,readonly','--mount',f'type=bind,src={target},dst=/validation',image,'python','tools/assets_validate.py','--assets','/assets','--report','/validation/usd_closure.json','--mdl-root','/root/miniconda3/envs/RoboDojo/lib/python3.11/site-packages/isaacsim'])
report={'kind':'custom10_non_gpu_validation','gpu_used':False,'policy_executed':False,'llm_requests':0,'transport':transport,'usd':usd}
(target/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
'''

INSPECT_USD = COMMON + r'''
probe="import pathlib,sysconfig,json; r=pathlib.Path(sysconfig.get_paths()['purelib'])/'isaacsim'; print(json.dumps({'pxr':[str(p) for p in r.rglob('pxr') if p.is_dir()],'usd_libs':[str(p) for p in r.rglob('libusd_usd.so')]}))"
result=run(docker+['run','--rm','--network=none',image,'python','-c',probe]);print(json.dumps(result))
'''

INSPECT_ASSETS = COMMON + r'''
report=json.loads((data/'validation/non_gpu/usd_closure.json').read_text())
errors=[s for s in report['stages'] if s['path'] in report['errors']]
cache=[{'path':str(p.relative_to(deps/'material_cache')),'bytes':p.stat().st_size} for p in (deps/'material_cache').rglob('*') if p.is_file()]
source=pathlib.Path('/data2/skylar/robodojo-sim/Assets/Object/RoboDojo/Geometry/camera_stand/00000')
source_files=[str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()]
print(json.dumps({'errors':errors,'cache':cache,'source_camera_stand_files':source_files}))
'''

NORMALIZE = COMMON + r'''
release=assets.parent
command=docker+['run','--rm','--network=none','--env','PYTHONDONTWRITEBYTECODE=1',
 '--mount','type=bind,src=/data3/CustomBenchmark/tools/assets_validate.py,dst=/opt/CustomBenchmark/tools/assets_validate.py,readonly',
 '--mount','type=bind,src=/data3/CustomBenchmark/tools/assets_normalize_materials.py,dst=/opt/CustomBenchmark/tools/assets_normalize_materials.py,readonly',
 '--mount',f'type=bind,src={release},dst=/release',image,'python','tools/assets_normalize_materials.py','--release','/release']
result=run(command)
host_python=run(['python3','-c','import sys,json;print(json.dumps({"executable":sys.executable,"version":sys.version}))'])
print(json.dumps({'normalization':result,'host_python':host_python}))
'''

HOST_PYTHON = COMMON + r'''
candidates=set()
for parent in ('/usr/bin','/usr/local/bin','/opt','/home/slim','/home/skylar'):
 p=pathlib.Path(parent)
 if not p.is_dir():continue
 patterns=('python3*',) if parent.startswith('/usr/') else ('*/bin/python','*/*/bin/python','*/envs/*/bin/python')
 for pattern in patterns:
  candidates.update(q for q in p.glob(pattern) if q.is_file() and 'config' not in q.name)
rows=[]
for q in sorted(candidates):
 result=run([str(q),'-c','import sys,json;print(json.dumps({"executable":sys.executable,"version":sys.version}))'])
 if result['exit_code']==0:rows.append(result)
print(json.dumps({'python_candidates':rows}))
'''

NODE_INSPECT = COMMON + r'''
import os,shlex
name='robodojo-sim63-node.service'
info=run(['systemctl','show',name,'--property=ExecStart,WorkingDirectory,MainPID,FragmentPath'])
values={line.split('=',1)[0]:line.split('=',1)[1] for line in info['stdout'].splitlines() if '=' in line}
execraw=values.pop('ExecStart','')
# Only expose paths; unit arguments may carry credentials.
values['exec_paths']=[word.strip('{};') for word in execraw.split() if word.startswith('/') and ('python' in word or word.endswith('.py'))]
pid=values.get('MainPID','0')
if pid.isdigit() and int(pid)>0:
 values['process_cwd']=os.readlink('/proc/'+pid+'/cwd')
 env=pathlib.Path('/proc/'+pid+'/environ').read_bytes().split(b'\0')
 values['PYTHONPATH']=next((x.split(b'=',1)[1].decode(errors='replace') for x in env if x.startswith(b'PYTHONPATH=')),None)
cfgpath=pathlib.Path('/data3/RoboDojoGo/sim_node/.env')
allow={'SIM_NODE_ID','SIM_NODE_RUNTIME_URL','SIM_RUNTIME_URL','RUNTIME_URL','SIM_NODE_STATE_PATH','STATE_PATH','SIM_NODE_BENCHMARK_REGISTRY','SIM_NODE_BENCHMARK_REGISTRY_PATH','SIM_NODE_HOST','SIM_NODE_PORT'}
cfg={}
if cfgpath.is_file():
 for line in cfgpath.read_text().splitlines():
  key,sep,value=line.partition('=')
  if sep and key.strip() in allow:cfg[key.strip()]=value.strip().strip('"\'')
print(json.dumps({'service':values,'config_path':str(cfgpath),'nonsecret_config':cfg}))
'''

GENERATOR = COMMON + r'''
import hashlib
out=data/'generated/migration-generator-check-20261208/Assets'
command=['/usr/bin/python3.11','/data3/CustomBenchmark/tools/build_tableware_layouts.py','--reference-layout',str(assets/'Eval_Layout/CustomBenchmark/arx_x5/0/arrange_tableware_relations_0.json'),'--base-assets',str(assets),'--output-assets',str(out)]
result=run(command);comparison=[]
def differences(a,b,path=''):
 if isinstance(a,dict) and isinstance(b,dict):
  return [d for key in sorted(set(a)|set(b)) for d in differences(a.get(key),b.get(key),path+'/'+key)]
 if isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
  return [d for i,(x,y) in enumerate(zip(a,b)) for d in differences(x,y,path+'/'+str(i))]
 return [] if a==b else [{'path':path,'generated':a,'release':b}]
if result['exit_code']==0:
 for path in sorted(out.rglob('arrange_tableware_relations_*.json')):
  relative=path.relative_to(out);old=assets/relative
  changes=differences(json.loads(path.read_text()),json.loads(old.read_text()))
  comparison.append({'path':str(relative),'semantic_equal':not changes,'differences':changes,'generated_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'release_sha256':hashlib.sha256(old.read_bytes()).hexdigest()})
print(json.dumps({'generator':result,'comparisons':comparison}))
'''

READY = COMMON + r'''
import sys,os
sys.path.insert(0,'/data3/CustomBenchmark/src')
from custom_benchmark.services import runtime,router,recover
from custom_benchmark.services.release_integrity import verify_release
from custom_benchmark.services.docker_backend import DockerBackend
os.environ['CUSTOM_BENCHMARK_IMAGE']=image
os.environ['CUSTOM_BENCHMARK_ASSETS_ROOT']=str(assets)
os.environ['CUSTOM_BENCHMARK_DEPENDENCIES_ROOT']=str(deps)
os.environ['CUSTOM_BENCHMARK_POLICY_ACCESS_URL']='http://127.0.0.1:1/validation-unused'
os.environ['CUSTOM_BENCHMARK_RESULT_URL']='http://127.0.0.1:1/validation-unused'
image_id=subprocess.check_output(docker+['image','inspect',image,'--format','{{.Id}}'],text=True).strip()
os.environ['CUSTOM_BENCHMARK_IMAGE_ID']=image_id
signature=verify_release(assets,deps)
backend=DockerBackend(None)
backend._policy=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No policy call permitted'))
ready=backend.ready()
print(json.dumps({'ready':ready,'imports':['runtime','router','recover'],'manifest_fingerprint_entries':len(signature),'image_id':image_id,'python':sys.version,'gpu_used':False,'network_calls':0,'policy_executed':False}))
if not ready:raise SystemExit(2)
'''

START = COMMON + r'''
probe = PROBE_MODE
cfg={}
for line in pathlib.Path('/data3/RoboDojoGo/RoboDojo/sim_execution/.env').read_text().splitlines():
 key,sep,value=line.strip().partition('=')
 if sep and not key.startswith('#'):cfg[key]=value.strip().strip('"\'')
samples=[]
for index in range(3):
 req=urllib.request.Request('http://127.0.0.1:25600/v1/runtime/status',headers={'Authorization':'Bearer '+cfg.get('SIM_EXEC_TOKEN','')})
 runtime=json.loads(urllib.request.urlopen(req,timeout=10).read())
 assert runtime.get('ready'),'Existing runtime is not ready; do not compete for its resources'
 gpus=[]
 for row in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines():
  number,used,total,util=map(int,[p.strip() for p in row.split(',')]);gpus.append({'index':number,'used_mib':used,'free_mib':total-used,'utilization_percent':util})
 samples.append({'gpus':gpus,'workstations':runtime['workstations']})
 if index<2:time.sleep(2)
candidates=[]
for gpu in samples[-1]['gpus']:
 number=gpu['index'];states=[g for sample in samples for g in sample['gpus'] if g['index']==number]
 stations=[[s for s in sample['workstations'] if str(s['gpu_index'])==str(number)] for sample in samples]
 if all(rows and all(s['state']=='idle' for s in rows) for rows in stations) and all(g['free_mib']>=6144 for g in states) and sum(g['utilization_percent'] for g in states)/3<=25:
  candidates.append(gpu)
if not candidates:
 print(json.dumps({'started':False,'reason':'no_idle_gpu_with_required_headroom','resource_samples':samples}));raise SystemExit(0)
gpu=min(candidates,key=lambda g:g['used_mib'])['index']
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')
root=data/'validation'/(('hold_probe_' if probe else 'smoke_')+stamp);root.mkdir(exist_ok=False);(root/'output').mkdir()
shutil.copytree(deps/'material_cache',root/'cache/ov/client',symlinks=False)
name='custom10-smoke-'+('hold-' if probe else '')+stamp
if probe:
 request={'probe':True,'probe_hold':True,'identity':{'benchmark_id':'custom10','benchmark_version':'0.1.0','execution_id':name},
          'task_id':'arrange_tableware_relations','seed':0,'layout_id':0,'assets_root':'/assets','output_dir':'/validation/output','wall_timeout_s':600}
 (root/'output/request.json').write_text(json.dumps(request,indent=2))
command=docker+['run','-d','--name',name,'--label','custom-benchmark.id=custom10','--network=none','--shm-size=4g','--device','nvidia.com/gpu='+str(gpu),
 '--env','CUDA_VISIBLE_DEVICES=0','--env','PYTHONUNBUFFERED=1','--env','PYTHONDONTWRITEBYTECODE=1',
 '--env','CUSTOM_BENCHMARK_ASSETS_ROOT=/assets','--env','CUSTOM_BENCHMARK_EXTENSION_ROOT=/benchmark-dependencies/extensions',
 '--mount',f'type=bind,src={assets},dst=/assets,readonly','--mount',f'type=bind,src={deps}/extensions,dst=/benchmark-dependencies/extensions,readonly',
 '--mount',f'type=bind,src={root}/cache,dst=/root/.cache','--mount',f'type=bind,src={root}/output,dst=/validation/output',
 image]+(['python','-B','-u','-m','custom_benchmark.services.worker','/validation/output/request.json'] if probe else
 ['python','-u','tools/smoke_tableware.py','--assets-root','/assets','--headless','--enable_cameras','--device','cpu',
 '--layout','/assets/Eval_Layout/CustomBenchmark/arx_x5/0/arrange_tableware_relations_0.json','--output','/validation/output'])
container=subprocess.check_output(command,text=True).strip()
report={'started':True,'probe_hold':probe,'container':name,'container_id':container,'root':str(root),'gpu':gpu,'resource_samples':samples,'command':command,'policy_executed':False,'llm_requests':0}
(root/'launch.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("checks","start-smoke","start-probe","poll","inspect-usd","inspect-assets","normalize-materials","host-python","node-inspect","generator-check","ready"))
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("--password-auth",action="store_true")
    args=p.parse_args()
    password=getpass.getpass("63 SSH/sudo password: ")
    c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.RejectPolicy())
    c.connect("192.168.100.63",username="slim",password=password,look_for_keys=False,allow_agent=False,timeout=20)
    try:
        if args.action=="poll":
            state=json.loads(args.state.read_text())
            code=COMMON+r'''
name=NAME;root=pathlib.Path(ROOT)
assert name.startswith('custom10-smoke-') and root.resolve().is_relative_to(data/'validation')
inspection=json.loads(subprocess.check_output(docker+['inspect',name],text=True))[0]
assert inspection['Config']['Labels'].get('custom-benchmark.id')=='custom10'
logs=run(docker+['logs','--timestamps',name]);(root/'container.log').write_text(logs['stdout']+logs['stderr'])
report_path=root/'output/report.json'
if not report_path.is_file():report_path=root/'output/result.json'
report=json.loads(report_path.read_text()) if report_path.is_file() else None
print(json.dumps({'state':inspection['State'],'report':report,'log_tail':(logs['stdout']+logs['stderr'])[-3500:]}))
'''.replace('NAME',repr(state['container'])).replace('ROOT',repr(state['root']))
            result=remote(c,password,code);state['last_poll']=result
            args.state.write_text(json.dumps(state,indent=2))
            sftp=c.open_sftp();local=args.state.parent/args.state.stem;local.mkdir(exist_ok=True)
            try:
                for name in ['container.log','launch.json']:
                    sftp.get(state['root']+'/'+name,str(local/name))
                try:
                    import stat
                    def retrieve(remote_path,local_path):
                        local_path.mkdir(parents=True,exist_ok=True)
                        for entry in sftp.listdir_attr(remote_path):
                            if stat.S_ISDIR(entry.st_mode):
                                retrieve(remote_path+'/'+entry.filename,local_path/entry.filename)
                            elif entry.filename.endswith(('.json','.png','.jpg','.mp4','.jsonl')):
                                sftp.get(remote_path+'/'+entry.filename,str(local_path/entry.filename))
                    retrieve(state['root']+'/output',local)
                except FileNotFoundError:
                    pass
            finally:sftp.close()
            print(json.dumps({'state':result['state'],'checks':(result['report'] or {}).get('checks'),'result':{k:(result['report'] or {}).get(k) for k in ('status','reason','executed_action_steps')},'error':(result['report'] or {}).get('error'),'log_tail':result['log_tail']}))
        else:
            result=remote(c,password,{"checks":CHECKS,"start-smoke":START.replace('PROBE_MODE','False'),"start-probe":START.replace('PROBE_MODE','True'),"inspect-usd":INSPECT_USD,"inspect-assets":INSPECT_ASSETS,"normalize-materials":NORMALIZE,"host-python":HOST_PYTHON,"node-inspect":NODE_INSPECT,"generator-check":GENERATOR,"ready":READY}[args.action],python="/usr/bin/python3.11" if args.action=="ready" else "python3")
            args.state.parent.mkdir(parents=True,exist_ok=True);args.state.write_text(json.dumps(result,indent=2))
            if args.action=="checks":
                print(json.dumps({"transport":result['transport']['exit_code'],"usd":result['usd']['exit_code'],"usd_stdout":result['usd']['stdout'],"report":str(args.state)}))
            elif args.action=="inspect-assets":
                print(json.dumps({"errors":result['errors'],"source_camera_stand_files":result['source_camera_stand_files'],"cache_files":len(result['cache']),"report":str(args.state)}))
            elif args.action in ("start-smoke","start-probe"):
                print(json.dumps({k:result.get(k) for k in ('started','reason','probe_hold','container','root','gpu')}))
            else:
                print(json.dumps(result))
    finally:c.close()


if __name__ == '__main__':
    main()
