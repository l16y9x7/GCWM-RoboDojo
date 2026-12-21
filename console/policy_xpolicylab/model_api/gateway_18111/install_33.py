"""Install once on the experiment host. No credential is copied from this computer."""

import base64
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ("robodojo-gateway-18111.service", "gateway.py", "client.py", "test_gateway.py")
INSTALL = """
import base64
import hashlib
import json
import os
import pwd
import secrets
import socket
import subprocess
from pathlib import Path

files = json.loads(base64.b64decode('__PAYLOAD__'))
assert set(files) == {"robodojo-gateway-18111.service","gateway.py","client.py","test_gateway.py"}
user = pwd.getpwnam("skylar")
app = Path("/opt/robodojo-gateway-18111")
config = Path("/etc/robodojo-gateway-18111")
unit = Path("/etc/systemd/system/robodojo-gateway-18111.service")
for path in (app, config, unit):
    if os.path.lexists(path):
        raise SystemExit(f"Already present, will not overwrite {path}")
old="novita-18111.service"
old_running=subprocess.run(["systemctl","is-active","--quiet",old]).returncode==0
if old_running:
    main=subprocess.check_output(["systemctl","show",old,"-p","MainPID","--value"],text=True).strip()
    assert main.isdigit() and int(main)>1
    cmd=Path("/proc",main,"cmdline").read_bytes().split(b'\\0')
    if b"/opt/robodojo-novita-18111/novita_proxy.py" not in cmd:
        raise SystemExit("18111 service identity mismatch")
else:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1",18111))
os.umask(0o077)
app.mkdir()
app.chmod(0o755)
for name, text in files.items():
    if name.endswith(".py"):
        compile(text,name,"exec")
        dest = app / name
        with dest.open("x",encoding="utf8") as f:
            f.write(text)
        dest.chmod(0o644)
        print(name,hashlib.sha256(dest.read_bytes()).hexdigest()[:12])
subprocess.run(["runuser","-u","skylar","--","/usr/bin/python3","-I","-B",
                str(app / "test_gateway.py")], cwd=app,check=True)
config.mkdir(mode=0o700)
for name, text in (("local.token", secrets.token_hex(32)), ("highway.env", "HIGHWAY_API_KEY=")):
    dest = config / name
    with dest.open("x",encoding="ascii") as f:
        print(text,file=f)
    dest.chmod(0o600)
    os.chown(dest, user.pw_uid, user.pw_gid)
os.chown(config,user.pw_uid,user.pw_gid)
with unit.open("x",encoding="utf8") as f:
    f.write(files[unit.name])
unit.chmod(0o644)
subprocess.run(["systemctl","daemon-reload"],check=True)
if old_running:
    subprocess.run(["systemctl","disable","--now",old],check=True)
try:
    subprocess.run(["systemctl","enable","--now",unit.name],check=True)
    import time,urllib.request
    for _ in range(20):
        time.sleep(0.25)
        try:
            with urllib.request.urlopen('http://127.0.0.1:18111/healthz',timeout=2) as r:
                if json.load(r)['service']=='highway':
                    break
        except (OSError,ValueError):pass
    else: raise RuntimeError('Health check failed')
    subprocess.run(["systemctl","is-active",unit.name],check=True)
except Exception:
    subprocess.run(["systemctl","disable","--now",unit.name])
    if old_running:
        subprocess.run(["systemctl","enable","--now",old],check=True)
    raise
"""


def main():
    if sys.argv[1:] != ["--install"]:
        raise SystemExit("Pass --install to create the new 18111 service on 33")
    bundle = {name: (ROOT / name).read_text("utf8") for name in FILES}
    script = INSTALL.replace("__PAYLOAD__", base64.b64encode(json.dumps(bundle).encode()).decode())
    subprocess.run(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=12",
            "-p",
            "3222",
            "root@211.137.21.33",
            "/usr/bin/python3 -I -B -",
        ],
        input=script.encode(),
        check=True,
        timeout=90,
    )


if __name__ == "__main__":
    main()
