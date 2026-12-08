"""Run one isolated tableware physics smoke on 63. Never changes managed runtime.

All new host files are inside robodojo-custom-assets/generated/validation_*.
The original Assets are mounted read-only into this test container only.
Credentials are interactive and never written into files or container env.
"""
from __future__ import annotations
import argparse,datetime,getpass,hashlib,json,pathlib,posixpath,shlex,time
import paramiko

ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/robodojo_tableware_task_20261207'
CUSTOM='/data2/skylar/robodojo-custom-assets'
BASE='/data2/skylar/robodojo-sim/Assets'
BASE_IMAGE='sha256:938415e75af66c84f55aab816ed64dfce4d17713d69bbd3c1b2e22770d348bd8'
BASE_TAG='robodojo-go-sim:score-f8a2372-v2-fbe5c8167236'
DOCKER=['docker','-H','unix:///run/robodojo-docker/docker.sock']
FILES=['task/RoboDojo/tasks/arrange_tableware_relations.py','task/RoboDojo/tasks/_tableware_relations.py','task/RoboDojo/config/arrange_tableware_relations.yml','scripts/internal/smoke_tableware_task.py']

def emit(x):print(json.dumps(x,ensure_ascii=True),flush=True)
def cmd(c,pw,args,sudo=True,timeout=60,allow_failure=False):
 text=' '.join(shlex.quote(x) for x in args)
 if sudo:text='sudo -S -p "" '+text
 stdin,stdout,stderr=c.exec_command(text,timeout=timeout)
 if sudo:stdin.write(pw+'\n');stdin.flush();stdin.channel.shutdown_write()
 output=stdout.read().decode(errors='replace');error=stderr.read().decode(errors='replace');rc=stdout.channel.recv_exit_status()
 if rc and not allow_failure:raise RuntimeError(f'command exit {rc}: '+error[-4000:]+'\n'+output[-4000:])
 return {'exit_code':rc,'stdout':output,'stderr':error}
def py(c,pw,code,sudo=True,timeout=60):return cmd(c,pw,['python3','-c',code],sudo,timeout)['stdout']
def mkdirs(sftp,path):
 current=''
 for part in path.split('/'):
  if not part:continue
  current+='/'+part
  try:sftp.stat(current)
  except FileNotFoundError:sftp.mkdir(current)

PRECHECK=r'''
import json,pathlib,subprocess,urllib.request
cfg={}
for line in pathlib.Path('/data3/RoboDojoGo/RoboDojo/sim_execution/.env').read_text().splitlines():
 k,sep,v=line.strip().partition('=')
 if sep and not k.startswith('#'):cfg[k]=v.strip().strip('"\'')
req=urllib.request.Request('http://127.0.0.1:25600/v1/runtime/status',headers={'Authorization':'Bearer '+cfg.get('SIM_EXEC_TOKEN','')})
runtime=json.loads(urllib.request.urlopen(req,timeout=10).read())
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
gpus=[]
for line in gpu.splitlines():
 i,used,total,util=[int(x.strip()) for x in line.split(',')];gpus.append({'index':i,'used_mib':used,'total_mib':total,'free_mib':total-used,'utilization_percent':util})
image=subprocess.check_output(['docker','-H','unix:///run/robodojo-docker/docker.sock','image','inspect','robodojo-go-sim:local','--format','{{.Id}}'],text=True).strip()
containers=subprocess.check_output(['docker','-H','unix:///run/robodojo-docker/docker.sock','ps','-a','--format','{{.Names}} | {{.Status}}'],text=True)
print(json.dumps({'gpus':gpus,'ready':runtime.get('ready'),'workstations':runtime.get('workstations',[]),'base_image':image,'containers':containers}))
'''

def check_resources(snapshot,gpu,min_free,max_util=25):
 assert snapshot['ready'],'Runtime is not ready'
 assert snapshot['base_image']==BASE_IMAGE,'Base image changed; review required'
 stations=[s for s in snapshot['workstations'] if str(s['gpu_index'])==str(gpu)]
 assert stations and all(s['state']=='idle' for s in stations),'Selected GPU workstations are occupied'
 selected=next(x for x in snapshot['gpus'] if x['index']==gpu)
 assert selected['free_mib']>=min_free,f'GPU {gpu} insufficient headroom: {selected}'
 assert selected['utilization_percent']<=max_util,f'GPU {gpu} currently active: {selected}'
 return selected

def resource_samples(c,pw,args):
 samples=[]
 for index in range(3):
  snapshot=json.loads(py(c,pw,PRECHECK))
  check_resources(snapshot,args.gpu,args.min_free_mib,100)
  samples.append(snapshot)
  if index<2:time.sleep(2)
 last=samples[-1]
 selected=next(x for x in last['gpus'] if x['index']==args.gpu)
 values=[next(x for x in s['gpus'] if x['index']==args.gpu)['utilization_percent'] for s in samples]
 assert sum(values)/len(values)<=args.max_utilization,f'GPU {args.gpu} sustained activity: {values}'
 last['gpu_utilization_samples']=values
 return last,selected

def stage_asset_override(c,pw,state,source):
 """Stage a candidate spoon/layout bundle without replacing current assets."""
 source=source.resolve()
 files=[]
 for path in sorted(source.rglob('*')):
  if not path.is_file():continue
  assert not path.is_symlink(),str(path)
  rel=path.relative_to(source).as_posix()
  assert rel.startswith('Object/RoboDojo/Rigid/tableware_spoon/') or (rel.startswith('Eval_Layout/RoboDojo/arx_x5/') and pathlib.PurePosixPath(rel).name.startswith('arrange_tableware_relations_') and rel.endswith('.json')),rel
  files.append({'path':rel,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size})
 assert any(x['path'].endswith('/00000/object.usd') for x in files),'Missing spoon USD'
 layouts=sum(x['path'].startswith('Eval_Layout/') for x in files)
 assert layouts in (0,15),'Override must include either no layouts or all 15'
 remote=state['remote']+'/candidate_assets'
 sftp=c.open_sftp()
 try:
  for info in files:
   target=remote+'/'+info['path'];mkdirs(sftp,posixpath.dirname(target));sftp.put(str(source/info['path']),target)
  with sftp.open(state['remote']+'/candidate_manifest.json','w') as f:f.write(json.dumps(files))
  for name in ('asset_version_manifest.json','layout_manifest.json','bundle_version_manifest.json'):
   provenance=source.parent/name
   if provenance.is_file():sftp.put(str(provenance),state['remote']+'/'+name)
 finally:sftp.close()
 expected_previous={x['path']:x['sha256'] for x in json.loads((OUT/'spoon_fix_63_preflight.json').read_text(encoding='utf-8'))['assets']['files']}
 verify=r'''
import pathlib,json,hashlib,shutil
root=pathlib.Path(REMOTE);base=pathlib.Path('/data2/skylar/robodojo-custom-assets/Assets')
expected=EXPECTED
manifest=json.loads((root/'candidate_manifest.json').read_text());previous=[]
for item in manifest:
 p=root/'candidate_assets'/item['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']
 old=base/item['path']
 if old.is_file():
  old_hash=hashlib.sha256(old.read_bytes()).hexdigest();assert old_hash==expected[item['path']],'Current asset changed after audit: '+item['path'];dst=root/'previous_assets'/item['path'];dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.exists():assert hashlib.sha256(dst.read_bytes()).hexdigest()==old_hash
  else:shutil.copy2(old,dst)
  previous.append({'path':item['path'],'sha256':old_hash,'bytes':old.stat().st_size})
(root/'previous_manifest.json').write_text(json.dumps(previous,indent=2))
print(json.dumps({'remote':str(root/'candidate_assets'),'files':manifest,'previous_files':previous}))
'''.replace('REMOTE',repr(state['remote'])).replace('EXPECTED',repr(expected_previous))
 state['asset_override']=json.loads(py(c,pw,verify,sudo=False))
 (state['local']/'candidate_manifest.json').write_text(json.dumps(files,indent=2),encoding='utf-8')
 emit({'phase':'candidate_assets_verified','remote':remote,'files':len(files),'layouts':layouts})
 return layouts

def prepare(c,pw,state,args):
 first,selected=resource_samples(c,pw,args);state['preflight']=first
 emit({'phase':'resources_ready','gpu':selected,'workstations_idle':True})
 sftp=c.open_sftp()
 try:
  mkdirs(sftp,state['remote'])
  files=[]
  for rel in FILES:
   source=ROOT/'robodojo_env'/rel;data=source.read_bytes();sha=hashlib.sha256(data).hexdigest()
   target=state['remote']+'/build/code/'+rel;mkdirs(sftp,posixpath.dirname(target));sftp.put(str(source),target)
   files.append({'path':rel,'sha256':sha,'bytes':len(data)})
  if args.asset_override:
   reference=json.loads((OUT/'validation_63_20261208_100909/run.json').read_text(encoding='utf-8'))
   expected={x['path']:x['sha256'] for x in reference['files'] if x['path'].startswith('task/')}
   assert {x['path']:x['sha256'] for x in files if x['path'].startswith('task/')}==expected,'Task rules changed during asset-only validation'
  df='FROM '+BASE_TAG+'\n'+''.join('COPY code/'+rel+' /workspace/RoboDojo/'+rel+'\n' for rel in FILES)
  with sftp.open(state['remote']+'/build/Dockerfile','w') as f:f.write(df)
  with sftp.open(state['remote']+'/input_manifest.json','w') as f:f.write(json.dumps(files))
 finally:sftp.close()
 override_layouts=stage_asset_override(c,pw,state,args.asset_override) if args.asset_override else 0
 setup=r'''
import pathlib,json,hashlib,os
root=pathlib.Path(REMOTE);assert str(root).startswith('/data2/skylar/robodojo-custom-assets/generated/validation_') and not root.is_symlink()
files=json.loads((root/'input_manifest.json').read_text())
for f in files:assert hashlib.sha256((root/'build/code'/f['path']).read_bytes()).hexdigest()==f['sha256']
view=root/'asset_view';view.mkdir(exist_ok=True)
base=pathlib.Path('/data2/skylar/robodojo-sim/Assets')
custom=pathlib.Path('/data2/skylar/robodojo-custom-assets/Assets')
def link(dst,src):
 if dst.is_symlink():assert os.readlink(dst)==str(src),str(dst)
 else:dst.symlink_to(str(src),target_is_directory=src.is_dir())
for src in base.iterdir():
 if src.name not in ('Object','Eval_Layout'):link(view/src.name,pathlib.Path('/base_assets')/src.name)
link(view/'Eval_Layout',pathlib.Path('/override_assets/Eval_Layout' if OVERRIDE_LAYOUTS else '/custom_assets/Eval_Layout'))
(view/'Object').mkdir(exist_ok=True);(view/'Object/RoboDojo').mkdir(exist_ok=True)
for src in (base/'Object').iterdir():
 if src.name!='RoboDojo':link(view/'Object'/src.name,pathlib.Path('/base_assets/Object')/src.name)
for src in (base/'Object/RoboDojo').iterdir():
 if src.name!='Rigid':link(view/'Object/RoboDojo'/src.name,pathlib.Path('/base_assets/Object/RoboDojo')/src.name)
(view/'Object/RoboDojo/Rigid').mkdir(exist_ok=True)
for src in (base/'Object/RoboDojo/Rigid').iterdir():link(view/'Object/RoboDojo/Rigid'/src.name,pathlib.Path('/base_assets/Object/RoboDojo/Rigid')/src.name)
for name in ['tableware_fork','tableware_spoon']:
 assert (custom/'Object/RoboDojo/Rigid'/name/'00000/object.usd').is_file()
 assert not (view/'Object/RoboDojo/Rigid'/name).exists()
 prefix='/override_assets' if HAS_OVERRIDE and name=='tableware_spoon' else '/custom_assets'
 link(view/'Object/RoboDojo/Rigid'/name,pathlib.Path(prefix+'/Object/RoboDojo/Rigid')/name)
(root/'output').mkdir(exist_ok=True)
print(json.dumps({'verified_code_files':files,'asset_view':str(view),'output':str(root/'output')}))
'''.replace('REMOTE',repr(state['remote'])).replace('OVERRIDE_LAYOUTS',repr(bool(override_layouts))).replace('HAS_OVERRIDE',repr(bool(args.asset_override)))
 state['prepared']=json.loads(py(c,pw,setup,sudo=False));state['files']=files
 emit({'phase':'uploaded_verified','remote':state['remote'],'files':files})
 extensions=['isaacsim.asset.importer.urdf-2.4.31+107.3.3.lx64.r.cp311','omni.kit.pip_archive-d38fa9ecd1fb6df4']
 extension_root=args.extension_root or state['remote']+'/extensions'
 assert extension_root.startswith(CUSTOM+'/generated/validation_') and extension_root.endswith('/extensions')
 if not args.extension_root:
  py(c,pw,'from pathlib import Path;Path('+repr(extension_root)+').mkdir(exist_ok=True)',sudo=False)
  for extension in extensions:
   copied=py(c,pw,'from pathlib import Path;print(Path('+repr(extension_root+'/'+extension+'/config/extension.toml')+').is_file())',sudo=False).strip()=='True'
   if not copied:cmd(c,pw,DOCKER+['cp','robodojo-go-sim-gpu-0:/root/.local/share/ov/data/exts/v2/'+extension,extension_root+'/'],timeout=120)
 extension_info=r'''
import pathlib,hashlib,json
root=pathlib.Path(PATH)
files=[p for p in root.rglob('*') if p.is_file()]
manifest=[{'path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
print(json.dumps({'source_container':'robodojo-go-sim-gpu-0','extension':root.name,'file_count':len(files),'bytes':sum(x['bytes'] for x in manifest),'manifest':manifest}))
'''.replace('PATH',repr(extension_root))
 state['extension']=json.loads(py(c,pw,extension_info));(state['local']/'extension_manifest.json').write_text(json.dumps(state['extension'],indent=2),encoding='utf-8')
 if args.extension_root:
  expected=json.loads((OUT/'validation_63_20261208_100909/extension_manifest.json').read_text(encoding='utf-8'))
  assert {x['path']:x['sha256'] for x in state['extension']['manifest']}=={x['path']:x['sha256'] for x in expected['manifest']},'Shared private extension cache changed'
 state['extension_root']=extension_root
 emit({'phase':'extension_copied_readonly_source','extensions':extensions,'files':state['extension']['file_count'],'bytes':state['extension']['bytes']})
 if args.material_cache:
  material_root=state['remote']+'/material_cache'
  py(c,pw,'from pathlib import Path;Path('+repr(material_root)+').mkdir(exist_ok=True)',sudo=False)
  assert py(c,pw,'from pathlib import Path;print(Path('+repr(material_root+'/https')+').exists())',sudo=False).strip()=='False','Material cache already exists; inspect before retry'
  cmd(c,pw,DOCKER+['cp','robodojo-go-sim-gpu-0:/root/.cache/ov/client/https',material_root+'/'],timeout=60)
  material_info=r'''
import pathlib,json,hashlib
root=pathlib.Path(PATH);files=[p for p in root.rglob('*') if p.is_file()]
assert all(p.suffix in ('.png','.mdl') for p in files)
assert sum(p.stat().st_size for p in files)<50*1024*1024
print(json.dumps({'remote':str(root),'files':[{'path':str(p.relative_to(root)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in files]}))
'''.replace('PATH',repr(material_root))
  state['material_cache']=json.loads(py(c,pw,material_info))
  emit({'phase':'private_material_cache_copied','files':len(state['material_cache']['files']),'bytes':sum(x['bytes'] for x in state['material_cache']['files'])})
 assert cmd(c,pw,DOCKER+['image','inspect',BASE_TAG,'--format','{{.Id}}'])['stdout'].strip()==BASE_IMAGE
 build=cmd(c,pw,DOCKER+['build','--network=none','--pull=false','-t',state['image'],state['remote']+'/build'],timeout=300,allow_failure=True)
 state['local'].joinpath('build.log').write_text(build['stdout']+build['stderr'],encoding='utf-8')
 if build['exit_code']:raise RuntimeError('Build failed: '+(build['stdout']+build['stderr'])[-3000:])
 state['image_built']=True
 state['image_id']=cmd(c,pw,DOCKER+['image','inspect',state['image'],'--format','{{.Id}}'])['stdout'].strip()
 emit({'phase':'image_built','image':state['image']})
 now,selected=resource_samples(c,pw,args);state['launch_preflight']=now
 mounts=[(BASE,'/base_assets'),(CUSTOM+'/Assets','/custom_assets'),(state['remote']+'/asset_view','/workspace/RoboDojo/Assets'),(BASE,'/data3/robodojo/src/RoboDojo/Assets'),(BASE,'/data3/robodojo/src/RoboDojo/.cache/robodojo_assets_repo/Assets'),(extension_root,'/test_extensions')]
 if args.asset_override:mounts.append((state['remote']+'/candidate_assets','/override_assets'))
 state['network']=args.network
 run=DOCKER+['run','-d','--name',state['container'],'--network='+args.network,'--shm-size=4g','--device','nvidia.com/gpu='+str(args.gpu),'-e','CUDA_VISIBLE_DEVICES=0','-e','PYTHONUNBUFFERED=1','-e','OMNI_KIT_ACCEPT_EULA=YES','-e','ACCEPT_EULA=Y','-e','PRIVACY_CONSENT=Y']
 for source,target in mounts:run+=['--mount',f'type=bind,src={source},dst={target},readonly']
 if args.material_cache:run+=['--mount','type=bind,src='+state['remote']+'/material_cache,dst=/root/.cache/ov/client']
 run+=['--mount','type=bind,src='+state['remote']+'/output,dst=/workspace/RoboDojo/tableware_smoke_output',state['image'],'/root/miniconda3/envs/RoboDojo/bin/python','-u','scripts/internal/smoke_tableware_task.py','--headless','--enable_cameras','--device','cpu','--kit_args','--ext-folder /test_extensions --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera','--layout','Assets/Eval_Layout/RoboDojo/arx_x5/0/arrange_tableware_relations_0.json','--output','/workspace/RoboDojo/tableware_smoke_output']
 state['container_id']=cmd(c,pw,run,timeout=60)['stdout'].strip();state['started']=True
 emit({'phase':'started','container':state['container'],'container_id':state['container_id'],'gpu':selected,'network':args.network})

def download(c,pw,state):
 logs=cmd(c,pw,DOCKER+['logs','--timestamps',state['container']],timeout=60,allow_failure=True)
 text=logs['stdout']+logs['stderr'];(state['local']/'container.log').write_text(text,encoding='utf-8')
 sftp=c.open_sftp()
 with sftp.open(state['remote']+'/container.log','w') as f:f.write(text)
 metadata={key:state.get(key) for key in ['timestamp','remote','image','image_id','container','container_id','gpu','network','base_image','files','container_state','asset_override','extension_root','material_cache']}
 with sftp.open(state['remote']+'/execution_metadata.json','w') as f:f.write(json.dumps(metadata,indent=2))
 with sftp.open(state['remote']+'/extension_manifest.json','w') as f:f.write(json.dumps(state.get('extension',{}),indent=2))
 def walk(remote,local):
  local.mkdir(parents=True,exist_ok=True)
  for entry in sftp.listdir_attr(remote):
   src=remote+'/'+entry.filename;dst=local/entry.filename
   if entry.st_mode&0o170000==0o040000:walk(src,dst)
   else:sftp.get(src,str(dst))
 try:walk(state['remote']+'/output',state['local'])
 finally:sftp.close()
 report=state['local']/'report.json'
 if report.is_file():state['report']=json.loads(report.read_text(encoding='utf-8'))
 state['downloaded']=True
 emit({'phase':'downloaded','local':str(state['local']),'passed':state.get('report',{}).get('passed'),'error':state.get('report',{}).get('error'),'checks':state.get('report',{}).get('checks'),'log_tail':text[-5000:] if not state.get('report',{}).get('passed') else ''})

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--gpu',type=int,default=0);parser.add_argument('--min-free-mib',type=int,default=6144);parser.add_argument('--max-utilization',type=float,default=25);parser.add_argument('--network',choices=['bridge','none'],default='bridge');parser.add_argument('--timeout-seconds',type=int,default=1200);parser.add_argument('--resume',type=pathlib.Path);parser.add_argument('--asset-override',type=pathlib.Path);parser.add_argument('--extension-root');parser.add_argument('--material-cache',action='store_true');args=parser.parse_args()
 timestamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
 if args.resume:state=json.loads(args.resume.read_text(encoding='utf-8'));state['local']=pathlib.Path(state['local'])
 else:state={'timestamp':timestamp,'remote':CUSTOM+'/generated/validation_'+timestamp,'local':OUT/('validation_63_'+timestamp),'image':'robodojo-go-sim:tableware-smoke-'+timestamp,'container':'tableware-smoke-'+timestamp,'gpu':args.gpu,'base_image':BASE_IMAGE,'started':False}
 state['local'].mkdir(parents=True,exist_ok=True)
 def save():(state['local']/'run.json').write_text(json.dumps({**state,'local':str(state['local'])},indent=2),encoding='utf-8')
 save();pw=getpass.getpass('63 SSH/sudo password: ')
 c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.RejectPolicy());c.connect('192.168.100.63',username='slim',password=pw,look_for_keys=False,allow_agent=False,timeout=15)
 try:
  if not state['started']:prepare(c,pw,state,args);save()
  start=time.monotonic()
  while True:
   info=json.loads(cmd(c,pw,DOCKER+['inspect',state['container'],'--format','{{json .State}}'])['stdout']);state['container_state']=info;save()
   if not info['Running']:break
   if time.monotonic()-start>args.timeout_seconds:
    cmd(c,pw,DOCKER+['stop','-t','15',state['container']],timeout=40);state['timeout']=True;break
   logs=cmd(c,pw,DOCKER+['logs','--tail','8',state['container']],timeout=20,allow_failure=True)
   emit({'phase':'running','seconds':int(time.monotonic()-start),'container':state['container'],'latest_logs':(logs['stdout']+logs['stderr'])[-1600:]})
   time.sleep(15)
  download(c,pw,state);save()
 except BaseException as exc:
  state['controller_error']=repr(exc);save();emit({'phase':'controller_error','error':repr(exc),'state':str(state['local']/'run.json')})
  raise
 finally:c.close()

if __name__=='__main__':main()
