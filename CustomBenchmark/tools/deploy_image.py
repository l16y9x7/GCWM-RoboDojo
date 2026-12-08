"""Build the migration image only after verifying the pinned dependency image.

Run on 63 from /data3/CustomBenchmark; does not run a container or change services.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess

EXPECTED = "sha256:938415e75af66c84f55aab816ed64dfce4d17713d69bbd3c1b2e22770d348bd8"
BASE = "robodojo-go-sim:score-f8a2372-v2-fbe5c8167236"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docker-host",default="unix:///run/robodojo-docker/docker.sock")
    p.add_argument("--tag",default="custom-benchmark:0.1.0-migration")
    args = p.parse_args()
    docker = ["docker","-H",args.docker_host]
    actual = subprocess.check_output(docker+["image","inspect",BASE,"--format","{{.Id}}"],text=True).strip()
    if actual != EXPECTED:
        raise RuntimeError("Dependency image changed: review its SDK versions before building")
    root = Path(__file__).resolve().parents[1]
    subprocess.run(docker+["build","--network=none","-f",str(root/"deploy/Dockerfile"),"-t",args.tag,str(root)],check=True)
    result = subprocess.check_output(docker+["image","inspect",args.tag,"--format","{{.Id}}"],text=True).strip()
    print(json.dumps({"image":args.tag,"id":result,"dependency_image":actual,"gpu_used":False,"container_started":False}))


if __name__ == "__main__":
    main()
