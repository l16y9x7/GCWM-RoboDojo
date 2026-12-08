"""Copy/inspect independent benchmark assets over SSH; never controls services.

Credentials come from an SSH key/agent or an interactive password prompt.
Only assets_release.py may write remotely, inside its fixed new data root.
"""
from __future__ import annotations

import argparse
import getpass
import json
from pathlib import Path
import shlex

import paramiko


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("discover", "prepare", "verify", "prepare-runtime"))
    parser.add_argument("--host", default="192.168.100.63")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--user", default="slim")
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--password-auth", action="store_true")
    parser.add_argument("--sudo", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    password = getpass.getpass("63 SSH password: ") if args.password_auth else None
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(args.host, port=args.port, username=args.user, password=password,
                   key_filename=str(args.identity) if args.identity else None,
                   look_for_keys=not args.password_auth, allow_agent=not args.password_auth, timeout=20)
    try:
        if args.sudo and password is None:
            password = getpass.getpass("63 sudo password: ")
        source = Path(__file__).with_name("assets_release.py").read_text(encoding="utf-8")
        command = "python3 -c " + shlex.quote(source) + " " + shlex.quote(args.action)
        if args.sudo:
            command = "sudo -S -p '' " + command
        stdin, stdout, stderr = client.exec_command(command, timeout=900)
        if args.sudo:
            stdin.write(password + "\n")
            stdin.flush()
        stdin.channel.shutdown_write()
        output = stdout.read().decode("utf-8", errors="replace")
        error = stderr.read().decode("utf-8", errors="replace")
        status = stdout.channel.recv_exit_status()
        if status:
            raise RuntimeError(f"Remote asset operation exited {status}: {error[-4000:]} {output[-1000:]}")
        report = json.loads(output)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"action":args.action,"report":str(args.report),
                          "file_count":report.get("file_count"),"total_bytes":report.get("total_bytes")}))
    finally:
        client.close()


if __name__ == "__main__":
    main()
