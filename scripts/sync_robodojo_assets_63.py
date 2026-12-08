"""Copy approved source assets and converted bundle to a separate 63 asset root.

No simulator, Docker, scheduler or policy process is started by this script.
Existing different files are refused. Passwords are prompted, never stored.
Requires Paramiko in the invoking Python environment.
"""
from __future__ import annotations
import argparse, getpass, hashlib, json, os, pathlib, posixpath, shlex, time
import paramiko

ROOT = pathlib.Path(__file__).resolve().parents[1]
NEW_ROOT = '/data2/skylar/robodojo-custom-assets'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def collect(args):
    items=[]
    source=pathlib.Path(args.sources).resolve()
    for name in ('robodojo','storage','tableware','assembly'):
        for p in sorted((source/name).rglob('*')):
            if p.is_file() and p.suffix not in ('.py','.pyc') and '__pycache__' not in p.parts:
                rel=p.relative_to(source).as_posix()
                items.append((p,'sources/robodojo_assets_20261207/'+rel,'source'))
    for p in sorted(source.iterdir()):
        if p.is_file() and (p.name in ('manifest.json','task_asset_requirements.json') or p.suffix.lower() in ('.csv','.txt')):
            items.append((p,'sources/robodojo_assets_20261207/'+p.name,'source'))
    for p in sorted((source/'robodojo/Assets/Object/RoboDojo').rglob('*')):
        if p.is_file():items.append((p,'Assets/Object/RoboDojo/'+p.relative_to(source/'robodojo/Assets/Object/RoboDojo').as_posix(),'reused_runtime'))
    bundle=pathlib.Path(args.assets).resolve()
    for p in sorted(bundle.rglob('*')):
        if p.is_file():items.append((p,'Assets/'+p.relative_to(bundle).as_posix(),'converted'))
    for name in ('asset_storage_63.json','ASSET_STORAGE_63.txt'):
        p=ROOT/'scripts'/name
        if p.is_file():items.append((p,'sources/'+name,'storage_contract'))
    files=[{'source':str(p),'relative':rel,'kind':kind,'bytes':p.stat().st_size,'sha256':digest(p)} for p,rel,kind in items]
    staged={}
    for item in files:
        item['stage_relative']=staged.setdefault(item['sha256'],item['relative'])
    return files

def command(client,password,code,sudo=False):
    cmd='python3 -c '+shlex.quote(code)
    if sudo:cmd='sudo -S -p "" '+cmd
    stdin,stdout,stderr=client.exec_command(cmd,timeout=300)
    if sudo:
        stdin.write(password+'\n');stdin.flush();stdin.channel.shutdown_write()
    out=stdout.read().decode('utf-8',errors='replace');err=stderr.read().decode('utf-8',errors='replace')
    rc=stdout.channel.recv_exit_status()
    if rc:raise RuntimeError('Remote command failed '+str(rc)+': '+err[-3000:]+'\n'+out[-3000:])
    return out

def mkdirs(sftp,path):
    cur=''
    for part in path.split('/'):
        if not part:continue
        cur+='/'+part
        try:sftp.stat(cur)
        except FileNotFoundError:sftp.mkdir(cur)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='192.168.100.63');p.add_argument('--port',type=int,default=22)
    p.add_argument('--user',default='slim');p.add_argument('--identity',type=pathlib.Path)
    p.add_argument('--password-auth',action='store_true')
    p.add_argument('--remote-root',default=NEW_ROOT)
    p.add_argument('--sources',default=str(ROOT/'outputs/robodojo_assets_20261207'))
    p.add_argument('--assets',default=str(ROOT/'outputs/robodojo_tableware_task_20261207/Assets'))
    p.add_argument('--report',default=str(ROOT/'outputs/robodojo_tableware_task_20261207/asset_sync_63.json'))
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    if posixpath.normpath(args.remote_root)!=NEW_ROOT:
        p.error('This task is authorized only for the isolated root '+NEW_ROOT)
    storage=json.loads((ROOT/'scripts/asset_storage_63.json').read_text(encoding='utf-8'))
    assert storage['remote']['custom_root']==NEW_ROOT
    assert storage['remote']['runtime_assets_root']==NEW_ROOT+'/Assets'
    files=collect(args)
    print(json.dumps({'phase':'local_manifest','files':len(files),'bytes':sum(x['bytes'] for x in files),'remote_root':args.remote_root}),flush=True)
    password=getpass.getpass('63 SSH/sudo password: ') if args.password_auth else None
    client=paramiko.SSHClient();client.load_system_host_keys();client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(args.host,port=args.port,username=args.user,password=password,
                   key_filename=str(args.identity) if args.identity else None,
                   look_for_keys=not args.password_auth,allow_agent=not args.password_auth,timeout=20)
    if password is None and not args.verify_only:password=getpass.getpass('63 sudo password: ')
    stage='/home/'+args.user+'/robodojo_custom_asset_sync_'+time.strftime('%Y%m%d_%H%M%S')
    payload={'root':args.remote_root,'stage':stage,'user':args.user,
             'files':[{k:v for k,v in x.items() if k!='source'} for x in files]}
    result={'host':args.host,'port':args.port,'user':args.user,'remote_root':args.remote_root,'stage':None,'files':payload['files'],'completed':False}
    report=pathlib.Path(args.report);report.parent.mkdir(parents=True,exist_ok=True)
    def save():report.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    save()
    try:
        pre=r'''
import pathlib,json,hashlib
p=PAYLOAD
root=pathlib.Path(p['root']);assert not root.is_symlink(),'Custom root cannot be a symlink';conflicts=[];same=[];missing=[]
for f in p['files']:
 target=root/f['relative']
 if target.exists():
  if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest()!=f['sha256']:conflicts.append(str(target))
  else:same.append(str(target))
 else:missing.append(str(target))
old=pathlib.Path('/data2/skylar/robodojo-sim')
print(json.dumps({'root_exists':root.exists(),'same':same,'missing_count':len(missing),'conflicts':conflicts,'old_new_category_presence':{str(x):x.exists() for x in [old/'Assets/Object/RoboDojo/Rigid/tableware_fork',old/'Assets/Object/RoboDojo/Rigid/tableware_spoon',old/'asset_sources/robodojo_assets_20261207']},'existing_sync_staging':[str(x) for x in pathlib.Path('/home/'+p['user']).glob('robodojo_custom_asset_sync_*')]}))
'''.replace('PAYLOAD',repr(payload))
        before=json.loads(command(client,password,pre));result['preflight']=before;save()
        print(json.dumps({'phase':'remote_preflight','root_exists':before['root_exists'],'same':len(before['same']),'missing':before['missing_count'],'conflicts':before['conflicts'],'old_new_category_presence':before['old_new_category_presence']}),flush=True)
        if before['conflicts']:raise RuntimeError('Refusing different existing remote files; see report')
        if args.verify_only:
            result['completed']=before['missing_count']==0;result['verification_only']=True;save();return
        sftp=client.open_sftp()
        try:
            mkdirs(sftp,stage)
            transferred=set()
            for index,f in enumerate(files,1):
                if f['stage_relative'] not in transferred:
                    dst=stage+'/'+f['stage_relative'];mkdirs(sftp,posixpath.dirname(dst));sftp.put(f['source'],dst);transferred.add(f['stage_relative'])
                if index%20==0 or index==len(files):print(json.dumps({'phase':'uploading','done':index,'total':len(files)}),flush=True)
            with sftp.open(stage+'/sync_manifest.json','w') as out:out.write(json.dumps(payload))
        finally:sftp.close()
        result['stage']=stage;save()
        install=r'''
import pathlib,json,hashlib,os,pwd,shutil
stage=pathlib.Path(STAGE);p=json.loads((stage/'sync_manifest.json').read_text());root=pathlib.Path(p['root'])
assert str(root)=='/data2/skylar/robodojo-custom-assets'
assert not root.is_symlink(),'Custom root cannot be a symlink'
assert root.parent.is_dir()
account=pwd.getpwnam(p['user']);created_dirs=[];added=[];same=[]
def ensure_dir(path):
 if path.exists():
  assert path.is_dir() and path.resolve().is_relative_to(root.resolve()),str(path)
  return
 if path!=root:ensure_dir(path.parent)
 path.mkdir(mode=0o755);os.chown(path,account.pw_uid,account.pw_gid);created_dirs.append(str(path))
pending=[]
for f in p['files']:
 src=stage/f['stage_relative'];dst=root/f['relative']
 assert not src.is_symlink() and hashlib.sha256(src.read_bytes()).hexdigest()==f['sha256'],str(src)
 assert '..' not in pathlib.PurePosixPath(f['relative']).parts and not pathlib.PurePosixPath(f['relative']).is_absolute()
 if dst.exists():
  assert dst.resolve().is_relative_to(root.resolve()) and dst.is_file() and hashlib.sha256(dst.read_bytes()).hexdigest()==f['sha256'],'REFUSE DIFFERENT '+str(dst)
  same.append(str(dst))
 else:pending.append((src,dst,f))
ensure_dir(root)
for src,dst,f in pending:
 ensure_dir(dst.parent)
 with src.open('rb') as source,dst.open('xb') as target:shutil.copyfileobj(source,target)
 os.chown(dst,account.pw_uid,account.pw_gid);os.chmod(dst,0o644);added.append(str(dst))
ensure_dir(root/'generated')
verified=[]
for f in p['files']:
 dst=root/f['relative'];sha=hashlib.sha256(dst.read_bytes()).hexdigest();assert sha==f['sha256'],str(dst)
 verified.append({'path':str(dst),'sha256':sha,'bytes':dst.stat().st_size})
roots={}
for sub in [root,root/'sources',root/'Assets',root/'generated']:
 st=sub.stat();roots[str(sub)]={'uid':st.st_uid,'gid':st.st_gid,'mode':oct(st.st_mode&0o777),'owner':pwd.getpwuid(st.st_uid).pw_name}
model_dirs=sorted({str(x.parent) for pattern in ['**/object.usd','**/object.usdz'] for x in (root/'Assets/Object/RoboDojo').glob(pattern)})
print(json.dumps({'verified':verified,'added':added,'identical_existing':same,'created_dirs':created_dirs,'ownership':roots,'total_files':len(verified),'total_bytes':sum(f['bytes'] for f in verified),'raw_archive_files':sum(f['kind']=='source' for f in p['files']),'raw_archive_bytes':sum(f['bytes'] for f in p['files'] if f['kind']=='source'),'runtime_files':sum(f['kind'] in ['converted','reused_runtime'] for f in p['files']),'runtime_bytes':sum(f['bytes'] for f in p['files'] if f['kind'] in ['converted','reused_runtime']),'runtime_model_dirs':model_dirs,'runtime_model_count':len(model_dirs),'converted_usd_objects':len(list((root/'Assets/Object/RoboDojo/Rigid').glob('tableware_*/00000/object.usd'))),'layouts':len(list((root/'Assets/Eval_Layout/RoboDojo/arx_x5').glob('*/arrange_tableware_relations_*.json')))}))
'''.replace('STAGE',repr(stage))
        completed=json.loads(command(client,password,install,sudo=True));result.update(completed);result['completed']=True;result['source_root']=args.remote_root+'/sources/robodojo_assets_20261207';result['converted_root']=args.remote_root+'/Assets';result['generated_root']=args.remote_root+'/generated';save()
        print(json.dumps({'phase':'complete','files':completed['total_files'],'bytes':completed['total_bytes'],'added':len(completed['added']),'same':len(completed['identical_existing']),'raw_archive_files':completed['raw_archive_files'],'runtime_models':completed['runtime_model_count'],'usd_objects':completed['converted_usd_objects'],'layouts':completed['layouts'],'ownership':completed['ownership'],'report':str(report)}),flush=True)
    except Exception as exc:
        result['error']=str(exc);save();raise
    finally:client.close()

if __name__=='__main__':main()
