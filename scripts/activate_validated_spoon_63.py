"""Publish a passed candidate only into the custom library, with rollback copies."""
import argparse,getpass,json,pathlib,paramiko
from smoke_tableware_63 import py,PRECHECK,OUT,CUSTOM

parser=argparse.ArgumentParser();parser.add_argument('run',type=pathlib.Path);args=parser.parse_args()
state=json.loads(args.run.read_text(encoding='utf-8'));remote=state['remote'];local=pathlib.Path(state['local'])
assert remote.startswith(CUSTOM+'/generated/validation_')
report=json.loads((local/'report.json').read_text(encoding='utf-8'))
assert report.get('passed') and len(report['checks'])==14 and all(report['checks'].values()),'Real three-phase validation has not passed'
assert state.get('asset_override') and not state['container_state']['Running']
code=r'''
import hashlib,json,pathlib,shutil,os
root=pathlib.Path(REMOTE);custom=pathlib.Path('/data2/skylar/robodojo-custom-assets');base=custom/'Assets'
assert custom.resolve()==custom and base.resolve()==base and root.resolve()==root,'Symlink in a root path'
assert root.is_relative_to(custom/'generated') and not root.is_symlink() and not base.is_symlink()
candidate_root=root/'candidate_assets'
assert candidate_root.resolve()==candidate_root
def safe_path(parent,relative):
 rel=pathlib.PurePosixPath(relative)
 assert not rel.is_absolute() and '..' not in rel.parts and relative not in ('','.'),'Unsafe relative path'
 path=parent.joinpath(*rel.parts)
 assert path.resolve().is_relative_to(parent.resolve()),'Path escapes its asset root'
 current=path
 while current!=parent:
  assert not current.is_symlink(),'Symlink in an asset path'
  current=current.parent
 return path
report=json.loads((root/'output/report.json').read_text())
assert report.get('passed') and len(report['checks'])==14 and all(report['checks'].values())
candidate=json.loads((root/'candidate_manifest.json').read_text());previous=json.loads((root/'previous_manifest.json').read_text())
assert len([x for x in candidate if x['path'].startswith('Eval_Layout/')])==15
spoon='Object/RoboDojo/Rigid/tableware_spoon'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for item in candidate:
 rel=item['path'];assert rel.startswith(spoon+'/') or (rel.startswith('Eval_Layout/RoboDojo/arx_x5/') and pathlib.PurePosixPath(rel).name.startswith('arrange_tableware_relations_') and rel.endswith('.json'))
 assert sha(safe_path(candidate_root,rel))==item['sha256']
 safe_path(base,rel)
for item in previous:assert sha(safe_path(base,item['path']))==item['sha256'],'Current library changed: '+item['path']
layout='Eval_Layout/RoboDojo/arx_x5/0/arrange_tableware_relations_0.json'
assert report['layout_sha256']==sha(safe_path(candidate_root,layout)),'Test used a different layout'
backup=root/'activation_backup';assert not backup.exists(),'Activation has already been attempted'
backup.mkdir()
current=safe_path(base,spoon);assert current.is_dir() and not current.is_symlink()
shutil.copytree(current,backup/'tableware_spoon')
for item in previous:
 if item['path'].startswith('Eval_Layout/'):
  dst=backup/item['path'];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(base/item['path'],dst)
staged=current.parent/('.tableware_spoon_candidate_'+root.name);assert not staged.exists()
shutil.copytree(root/'candidate_assets'/spoon,staged)
old=root/'replaced_tableware_spoon';assert not old.exists()
replaced=[]
try:
 os.rename(current,old);os.rename(staged,current)
 for item in candidate:
  if item['path'].startswith('Eval_Layout/'):
   dst=base/item['path'];temporary=dst.with_name('.'+dst.name+'.'+root.name)
   assert not temporary.exists();shutil.copy2(root/'candidate_assets'/item['path'],temporary);os.replace(temporary,dst);replaced.append(item['path'])
 for item in candidate:assert sha(base/item['path'])==item['sha256']
except BaseException:
 for rel in replaced:shutil.copy2(backup/rel,base/rel)
 if old.exists():
  if current.exists():os.rename(current,root/'failed_candidate_tableware_spoon')
  os.rename(old,current)
 raise
result={'status':'activated','custom_assets_root':str(base),'candidate_root':str(root/'candidate_assets'),'backup':str(backup),'previous_model_directory':str(old),'previous_files':previous,'installed_files':candidate,'layout_count':15,'model_directory':str(current),'report_sha256':sha(root/'output/report.json')}
(root/'activation_report.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
'''.replace('REMOTE',repr(remote))
pw=getpass.getpass('63 SSH/sudo password: ');c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.RejectPolicy());c.connect('192.168.100.63',username='slim',password=pw,look_for_keys=False,allow_agent=False,timeout=15)
try:
 runtime=json.loads(py(c,pw,PRECHECK));assert all(x['state']=='idle' for x in runtime['workstations']),'A workstation became active'
 result=json.loads(py(c,pw,code,sudo=False,timeout=120));(local/'activation_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps({'status':result['status'],'model_directory':result['model_directory'],'layout_count':result['layout_count'],'installed_files':len(result['installed_files']),'backup':result['backup']},indent=2),flush=True)
finally:c.close()
