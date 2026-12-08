"""Read only known Isaac material-cache paths; no account files."""
import getpass,json,paramiko
from smoke_tableware_63 import py,DOCKER,OUT
code=r'''
import subprocess,json
base=['docker','-H','unix:///run/robodojo-docker/docker.sock']
inside=r"""import pathlib,json
for root in [pathlib.Path('/root/.cache/ov'),pathlib.Path('/root/.nvidia-omniverse'),pathlib.Path('/root/.local/share/ov')]:
 if not root.exists():continue
 found=[]
 for p in root.rglob('*.mdl'):
  if p.is_file():found.append({'path':str(p),'bytes':p.stat().st_size})
 print(json.dumps({'root':str(root),'mdl_files':found[:40],'total_mdl_files':len(found),'total_mdl_bytes':sum(x['bytes'] for x in found)}))
client=pathlib.Path('/root/.cache/ov/client/https')
files=[p for p in client.rglob('*') if p.is_file()]
print(json.dumps({'client_cache_files':len(files),'client_cache_bytes':sum(p.stat().st_size for p in files),'entries':[{'name':str(p.relative_to(client)),'bytes':p.stat().st_size} for p in files][:80]}))
"""
p=subprocess.run(base+['exec','robodojo-go-sim-gpu-0','/root/miniconda3/envs/RoboDojo/bin/python','-B','-c',inside],capture_output=True,text=True,timeout=40)
print(p.stdout+p.stderr)
'''
pw=getpass.getpass('63 SSH/sudo password: ');c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.RejectPolicy());c.connect('192.168.100.63',username='slim',password=pw,look_for_keys=False,allow_agent=False,timeout=15)
try:
 text=py(c,pw,code,timeout=60);(OUT/'material_cache_63_inspection.jsonl').write_text(text,encoding='utf-8');print(text,flush=True)
finally:c.close()
