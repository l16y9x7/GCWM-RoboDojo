"""Opt-in, one-container-per-episode X5 suite on the existing custom runtime."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import http.client
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import re
import socketserver
import threading
from urllib.parse import urlsplit

from custom_benchmark.registry import load_manifest


BEYOND = ("custom_beyond", "1.0.0")
ARX_SHA256 = "5723a835bf5627a935a8dabb3a44447725bd1465243ce791e221b3e990121d63"
IMAGE_ID = "sha256:d5eaf0e03a042475c30e28a2133f040a6a058e527c5e69a3bea6c23d9e7863aa"


def is_beyond(value):
    return (value.get("benchmark_id"), value.get("benchmark_version")) == BEYOND


def end_verdict(result):
    """Only the outcome and consumed control budget belong on the model side."""
    return {
        "status": result.get("status", "exception"),
        "success": result.get("success") is True,
        "step": int(result.get("executed_action_steps", 0)),
        "step_limit": int(result.get("step_limit", 0)),
    }


class BeyondRelease:
    """Validate the exact opt-in release, without importing any task or Isaac code."""

    def __init__(self, root, assets):
        self.root = Path(root).resolve(strict=True)
        self.source = self.root / "src"
        self.robot = Path(assets).resolve() / "Robots/x5"
        self.lock = json.loads((self.root / "runtime.lock.json").read_text(encoding="utf8"))
        self._stamp = None
        if self.lock["image_id"] != IMAGE_ID or self.lock["robot"].get("ARX.usd") != ARX_SHA256:
            raise ValueError("Incompatible X5 release")
        if len(self.lock["robot"]) != 22 or "src/platform_worker.py" not in self.lock["files"]:
            raise ValueError("Incomplete X5 package")
        self.verify()
        doc = load_manifest(self.root / "manifest.json")
        self.tasks = {t["task_id"]: t for t in doc["tasks"] if t["status"] == "ready"}
        if not is_beyond(doc) or len(self.tasks) != 10:
            raise ValueError("Wrong CustomBeyond manifest")
        self.capability = dict(
            benchmark_id=BEYOND[0], benchmark_version=BEYOND[1], task_ids=list(self.tasks)
        )

    def verify(self):
        spec = self.lock["files"]
        if set(spec) != {"manifest.json"} | {
            "src/" + p.name for p in self.source.iterdir() if p.is_file()
        }:
            raise ValueError("Unexpected CustomBeyond source files")
        tracked = []
        for root, entries in ((self.root, spec), (self.robot, self.lock["robot"])):
            for relative, digest in entries.items():
                path = root / relative
                if (
                    path.resolve(strict=True) != path
                    or root not in path.parents
                    or not path.is_file()
                ):
                    raise ValueError("Invalid source or asset path")
                st = path.stat()
                tracked.append(
                    (path, (st.st_size, st.st_mtime_ns, st.st_ino), digest, root == self.root)
                )
        stamp = tuple((p, metadata) for p, metadata, _, _ in tracked)
        if self._stamp != stamp:
            for path, _, expected, text in tracked:
                raw = path.read_bytes()
                if sha256(raw.replace(b"\r\n", b"\n") if text else raw).hexdigest() != expected:
                    raise ValueError("CustomBeyond file mismatch: " + path.name)
            self._stamp = stamp

    def task(self, name):
        if not isinstance(name, str) or name not in self.tasks:
            raise ValueError("Task outside CustomBeyond")
        return self.tasks[name]

    def command(self, backend, payload, run_dir):
        """The simulator receives no service token, shared assets tree or network."""
        self.verify()
        gpu, _ = backend.config.station_identity(payload)
        # The host service owns a private results root. Share only its group with
        # the worker so both can write this episode without DAC override.
        if run_dir.stat().st_gid != os.getegid() or run_dir.stat().st_uid != os.geteuid():
            raise ValueError("Expected a private service-owned result directory")
        run_dir.chmod(0o770)
        return backend.docker + [
            "run",
            "--rm",
            "--name",
            backend.container_name(payload),
            "--label",
            "custom-benchmark.execution=" + payload["execution_id"],
            "--label",
            "custom-benchmark.id=" + BEYOND[0],
            "--gpus",
            "device=" + gpu,
            "--network",
            "none",
            "--ipc",
            "private",
            "--shm-size=4g",
            "--cap-drop=ALL",
            "--group-add",
            str(os.getegid()),
            "--security-opt=no-new-privileges",
            "-e",
            "NVIDIA_DRIVER_CAPABILITIES=all",
            "-e",
            "OMP_NUM_THREADS=2",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "CUSTOM_BENCHMARK_EXTENSION_ROOT=/x5-extensions",
            "--mount",
            f"type=bind,src={self.robot},dst=/benchmark-assets/Robots/x5,readonly",
            "--mount",
            f"type=bind,src={backend.extensions.resolve()},dst=/x5-extensions,readonly",
            "--mount",
            f"type=bind,src={self.source},dst=/beyond,readonly",
            "--mount",
            f"type=bind,src={run_dir.resolve()},dst=/output",
            IMAGE_ID,
            "python",
            "-u",
            "-B",
            "/beyond/platform_worker.py",
        ]


@contextmanager
def policy_link(run_dir, base_url, token, session_id):
    """One private Unix socket and a fixed set of operations for this session only.

    XPolicyLab performs the usual image encoding and chunk validation in the
    worker. The host owns authentication, session creation, ending and recovery.
    """
    endpoint = urlsplit(base_url)
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.username:
        raise ValueError("Expected a configured policy service")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", session_id):
        raise ValueError("Invalid policy session")
    prefix = "/v1/policy-sessions/" + session_id
    allowed = {
        ("GET", prefix),
        ("POST", prefix + "/observations"),
        ("GET", prefix + "/actions?timeout_s=10"),
    }
    address = Path(run_dir) / "policy.sock"
    if len(bytes(address)) > 107:
        raise ValueError("Result directory is too long for the policy socket")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def serve_call(self):
            if (self.command, self.path) not in allowed:
                self.send_error(403)
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = -1
            if n < 0 or n > 12 * 1024 * 1024 or (self.command == "POST") != bool(n):
                self.send_error(400)
                return
            raw = self.rfile.read(n) if n else None
            headers = {"Content-Type": "application/json"}
            if token:
                headers["Authorization"] = "Bearer " + token
            cls = (
                http.client.HTTPSConnection
                if endpoint.scheme == "https"
                else http.client.HTTPConnection
            )
            conn = cls(endpoint.hostname, endpoint.port, timeout=35)
            try:
                conn.request(self.command, endpoint.path.rstrip("/") + self.path, raw, headers)
                response = conn.getresponse()
                code = response.status
                data = response.read(4 * 1024 * 1024 + 1)
                if len(data) > 4 * 1024 * 1024 or code not in (200, 201, 202, 204):
                    # Never relay a raw upstream error, redirect or its headers.
                    code, data = (code if 400 <= code < 600 else 502), b""
            except (OSError, http.client.HTTPException):
                code, data = 502, b""
            finally:
                conn.close()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if data:
                self.wfile.write(data)

        do_GET = do_POST = serve_call

    class Relay(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    with Relay(str(address), Handler) as server:
        address.chmod(0o660)
        thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join(timeout=3)
            address.unlink(missing_ok=True)
