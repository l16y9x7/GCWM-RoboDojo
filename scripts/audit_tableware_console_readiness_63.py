"""Read-only managed runtime and custom tableware readiness audit."""
import getpass,json,paramiko
from smoke_tableware_63 import py,PRECHECK,OUT

code=r'''
import json,pathlib,subprocess,hashlib,datetime
docker=['docker','-H','unix:///run/robodojo-docker/docker.sock']
names=['robodojo-go-sim-gpu-'+str(i) for i in range(4)]
inspected=json.loads(subprocess.check_output(docker+['inspect']+names,text=True))
containers=[{'name':x['Name'],'image_id':x['Image'],'image_tag':x['Config']['Image'],'running':x['State']['Running'],'asset_mounts':[{'source':m['Source'],'destination':m['Destination'],'read_write':m['RW']} for m in x['Mounts'] if 'Assets' in m['Destination'] or 'custom-assets' in m['Source']]} for x in inspected]
files=['task/RoboDojo/tasks/arrange_tableware_relations.py','task/RoboDojo/tasks/_tableware_relations.py','task/RoboDojo/config/arrange_tableware_relations.yml']
inside="import pathlib,json,hashlib;root=pathlib.Path('/workspace/RoboDojo');files="+repr(files)+";print(json.dumps([{'path':f,'exists':(root/f).is_file(),'sha256':hashlib.sha256((root/f).read_bytes()).hexdigest() if (root/f).is_file() else None} for f in files]))"
runtime_files=json.loads(subprocess.check_output(docker+['exec',names[0],'/root/miniconda3/envs/RoboDojo/bin/python','-B','-c',inside],text=True,timeout=20))
root=pathlib.Path('/data2/skylar/robodojo-custom-assets')
activation=root/'generated/validation_20261208_102431/activation_report.json'
manifest=json.loads(activation.read_text())['installed_files']
official=pathlib.Path('/data2/skylar/robodojo-sim/Assets')
official_new={'spoon_exists':(official/'Object/RoboDojo/Rigid/tableware_spoon/00000/object.usd').exists(),'layout0_exists':(official/'Eval_Layout/RoboDojo/arx_x5/0/arrange_tableware_relations_0.json').exists()}
host=pathlib.Path('/data3/RoboDojoGo/RoboDojo')
host_files=[{'path':f,'exists':(host/f).is_file()} for f in files]
print(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'containers':containers,'managed_task_files':runtime_files,'host_task_files':host_files,'previous_verified_custom_installed_file_count':len(manifest),'previous_verified_custom_layout_count':sum(x['path'].startswith('Eval_Layout/') for x in manifest),'official_new_assets':official_new}))
'''
pw=getpass.getpass('63 SSH/sudo password: ');c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.RejectPolicy());c.connect('192.168.100.63',username='slim',password=pw,look_for_keys=False,allow_agent=False,timeout=15)
try:
 runtime=json.loads(py(c,pw,PRECHECK));detail=json.loads(py(c,pw,code,timeout=60))
 report={'runtime':runtime,'readiness':detail};(OUT/'console_readiness_63.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps({'workstations':runtime['workstations'],'gpus':runtime['gpus'],'readiness':detail},indent=2),flush=True)
finally:c.close()
