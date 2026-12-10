"""Build a separate local custom10 image and run the two-slot GPU probe. No service edits."""
import argparse
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid


def settings(path):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key in {"CUSTOM_BENCHMARK_" + k for k in (
                "IMAGE", "IMAGE_ID", "ASSETS_ROOT", "DEPENDENCIES_ROOT", "DOCKER_HOST", "GPU_MODE")}:
            fields = shlex.split(value, comments=True)
            if fields:
                values[key.removeprefix("CUSTOM_BENCHMARK_")] = fields[0]
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True, help="An idle physical GPU index")
    parser.add_argument("--env", type=Path, default=Path("/data2/skylar/custom-benchmark/config/runtime.env"))
    args = parser.parse_args()
    cfg = settings(args.env)
    docker = ["docker", "-H", cfg.get("DOCKER_HOST", "unix:///run/robodojo-docker/docker.sock")]
    def inspect(image):
        return json.loads(subprocess.check_output(docker + ["image", "inspect", image]))[0]
    base = inspect(cfg["IMAGE"])
    if not re.fullmatch(r"[A-Za-z0-9_.:/-]+", cfg["IMAGE"]):
        raise SystemExit("Expected a local custom image tag")
    labels = base["Config"].get("Labels") or {}
    if labels.get("org.custombenchmark.id") != "custom10" or labels.get("org.custombenchmark.version") != "0.1.0":
        raise SystemExit("Expected the deployed custom10 0.1.0 image")
    if cfg.get("IMAGE_ID") and cfg["IMAGE_ID"] != base["Id"]:
        raise SystemExit("Deployed image ID does not match runtime.env")
    assets = Path(cfg["ASSETS_ROOT"]).resolve(strict=True)
    deps = Path(cfg["DEPENDENCIES_ROOT"]).resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    tag = "custom-benchmark:shared-" + uuid.uuid4().hex[:12]
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        for name in ("src", "runtime"):
            shutil.copytree(root/name, stage/name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copy2(root/"manifest.json", stage)
        shutil.copy2(root/"tools/smoke_shared_gpu.py", stage)
        (stage/"Dockerfile").write_text(
            "FROM " + cfg["IMAGE"] + "\nWORKDIR /opt/CustomBenchmark\n"
            "COPY src/ src/\nCOPY runtime/ runtime/\nCOPY manifest.json ./\n"
            "COPY smoke_shared_gpu.py tools/smoke_shared_gpu.py\n", encoding="utf-8")
        subprocess.run(docker + ["build", "--network=none", "--pull=false", "-t", tag, temp], check=True)
    candidate = inspect(tag)
    layers = base["RootFS"]["Layers"]
    if candidate["RootFS"]["Layers"][:len(layers)] != layers:
        raise SystemExit("Candidate was not built on the inspected local image")
    image = candidate["Id"]
    gpu = (["--device", f"nvidia.com/gpu={args.gpu}"] if cfg.get("GPU_MODE", "cdi") == "cdi"
           else ["--gpus", f"device={args.gpu}"])
    cmd = docker + ["run", "--rm", "--network=none", "--ipc=private", "--shm-size=4g", *gpu,
                    "-e", "CUSTOM_BENCHMARK_ASSETS_ROOT=/assets",
                    "-e", "CUSTOM_BENCHMARK_EXTENSION_ROOT=/deps/extensions",
                    "--mount", f"type=bind,src={assets},dst=/assets,readonly",
                    "--mount", f"type=bind,src={deps},dst=/deps,readonly",
                    image, "bash", "-ec", "mkdir -p /root/.cache/ov && "
                    "cp -r /deps/material_cache /root/.cache/ov/client && "
                    "exec python -u -B tools/smoke_shared_gpu.py"]
    passed = False
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if re.match(r'^\{"shared_gpu_probe": "passed",', line):
                passed = True
        rc = proc.wait()
    if rc or not passed:
        raise SystemExit(f"GPU probe did not pass (exit {rc}). Existing runtime settings unchanged.")
    print("Probe passed. No services changed. Candidate runtime.env settings:")
    print(f"CUSTOM_BENCHMARK_IMAGE={tag}\nCUSTOM_BENCHMARK_IMAGE_ID={image}\nCUSTOM_BENCHMARK_WORKER_MODE=shared")


if __name__ == "__main__":
    main()
