"""Read-only status/log snapshots and early report download for isolated smoke."""
import argparse,getpass,json,pathlib,shlex,paramiko
parser=argparse.ArgumentParser();parser.add_argument('run',type=pathlib.Path);args=parser.parse_args()
state=json.loads(args.run.read_text(encoding='utf-8'));local=pathlib.Path(state['local']);container=state['container']
assert container.startswith('tableware-smoke-')
pw=getpass.getpass('63 SSH/sudo password: ')
c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.RejectPolicy());c.connect('192.168.100.63',username='slim',password=pw,look_for_keys=False,allow_agent=False,timeout=15)
code=r'''
import subprocess,json
base=['docker','-H','unix:///run/robodojo-docker/docker.sock']
out={}
for key,args in [('state',base+['inspect',CONTAINER,'--format','{{json .State}}']),('log_tail',base+['logs','--tail','70',CONTAINER]),('gpus',['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'])]:
 p=subprocess.run(args,text=True,capture_output=True,timeout=20);out[key]=p.stdout+p.stderr
print(json.dumps(out))
'''.replace('CONTAINER',repr(container))
try:
 stdin,stdout,stderr=c.exec_command('sudo -S -p "" python3 -c '+shlex.quote(code),timeout=75);stdin.write(pw+'\n');stdin.flush();stdin.channel.shutdown_write()
 output=stdout.read().decode();error=stderr.read().decode();(local/'live_status.json').write_text(output,encoding='utf-8');print(output+error,flush=True)
 sftp=c.open_sftp()
 try:
  for entry in sftp.listdir_attr(state['remote']+'/output'):
   if entry.filename=='report.json' or entry.filename.endswith('.png'):
    sftp.get(state['remote']+'/output/'+entry.filename,str(local/entry.filename))
    print(json.dumps({'downloaded':entry.filename,'bytes':entry.st_size}),flush=True)
 finally:sftp.close()
finally:c.close()
