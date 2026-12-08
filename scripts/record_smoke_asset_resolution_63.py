"""Record actual read-only container asset resolution, without a new simulation."""
import argparse,getpass,json,pathlib,paramiko
from smoke_tableware_63 import py,OUT
parser=argparse.ArgumentParser();parser.add_argument('run',type=pathlib.Path);args=parser.parse_args()
state=json.loads(args.run.read_text(encoding='utf-8'));container=state['container'];assert container.startswith('tableware-smoke-')
code=r'''
import subprocess,json
inside=r"""import pathlib,json,hashlib
root=pathlib.Path('/workspace/RoboDojo/Assets')
result=[]
for rel in ['Object/RoboDojo/Rigid/tableware_spoon/00000/object.usd','Eval_Layout/RoboDojo/arx_x5/0/arrange_tableware_relations_0.json']:
 p=root/rel;result.append({'path':str(p),'resolved_path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
print(json.dumps(result))
"""
output=subprocess.check_output(['docker','-H','unix:///run/robodojo-docker/docker.sock','exec',CONTAINER,'/root/miniconda3/envs/RoboDojo/bin/python','-B','-c',inside],text=True,timeout=15)
print(output)
'''.replace('CONTAINER',repr(container))
pw=getpass.getpass('63 SSH/sudo password: ');c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.RejectPolicy());c.connect('192.168.100.63',username='slim',password=pw,look_for_keys=False,allow_agent=False,timeout=15)
try:
 result=json.loads(py(c,pw,code,timeout=30));text=json.dumps({'container':container,'assets':result},indent=2)
 (pathlib.Path(state['local'])/'asset_resolution.json').write_text(text,encoding='utf-8')
 sftp=c.open_sftp()
 with sftp.open(state['remote']+'/asset_resolution.json','w') as f:f.write(text)
 sftp.close();print(text,flush=True)
finally:c.close()
