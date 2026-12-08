"""Read-only preflight for the isolated spoon asset correction."""
import getpass,hashlib,json,pathlib,paramiko
from smoke_tableware_63 import PRECHECK,py,OUT,CUSTOM

code=r'''
import pathlib,hashlib,json
root=pathlib.Path('/data2/skylar/robodojo-custom-assets/Assets')
files=list((root/'Object/RoboDojo/Rigid/tableware_spoon').rglob('*'))
files += list((root/'Eval_Layout/RoboDojo/arx_x5').rglob('arrange_tableware_relations_*.json'))
result=[{'path':str(p.relative_to(root)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in files if p.is_file()]
print(json.dumps({'files':result,'spoon_files':sum(x['path'].startswith('Object/') for x in result),'layouts':sum(x['path'].startswith('Eval_Layout/') for x in result)}))
'''
pw=getpass.getpass('63 SSH/sudo password: ');c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.RejectPolicy());c.connect('192.168.100.63',username='slim',password=pw,look_for_keys=False,allow_agent=False,timeout=15)
try:
 runtime=json.loads(py(c,pw,PRECHECK));assets=json.loads(py(c,pw,code,sudo=False))
 expected={str(p.relative_to(OUT/'Assets')).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/'Assets/Object/RoboDojo/Rigid/tableware_spoon').rglob('*') if p.is_file()}
 mismatches=[v['path'] for v in assets['files'] if v['path'].startswith('Object/') and expected.get(v['path'])!=v['sha256']]
 result={'runtime':runtime,'assets':assets,'spoon_matches_local_original':not mismatches,'mismatches':mismatches}
 (OUT/'spoon_fix_63_preflight.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps({'gpus':runtime['gpus'],'workstation_states':[v['state'] for v in runtime['workstations']],'base_image':runtime['base_image'],'containers':runtime['containers'],'spoon_files':assets['spoon_files'],'layouts':assets['layouts'],'spoon_matches_local_original':not mismatches,'mismatches':mismatches},indent=2),flush=True)
finally:c.close()
