"""One supervised SSH connection with centrally configured local forwards."""
from __future__ import annotations

import logging
import os
import socket
import subprocess
import time
from .config import SimNodeConfig
from .logging import log_event


class TunnelSupervisor:
    def __init__(self, config: SimNodeConfig, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.process: subprocess.Popen | None = None
        self._backoff_s = 1.0
        self._retry_at = 0.0

    @property
    def enabled(self) -> bool:
        return self.config.tunnel_enabled

    def ensure_running(self) -> bool:
        if not self.enabled:
            return True
        if self.process is not None and self.process.poll() is None:
            missing = self._missing_forward_ports()
            if not missing:
                return True
            self._stop_process()
            self._schedule_retry(f"ssh is alive but local forward listeners are missing: {missing}")
            return False
        if self.process is not None:
            return_code = self.process.returncode
            self.process = None
            self._schedule_retry(f"ssh exited with status {return_code}")
            return False
        if time.monotonic() < self._retry_at:
            return False
        command = [
            "ssh", "-NT", "-p", str(self.config.tunnel_port),
            "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
            "-o", "ConnectTimeout=10",
        ]
        if self.config.tunnel_key:
            command.extend(["-i", os.path.expanduser(self.config.tunnel_key)])
        for local_port, remote_host, remote_port in self.config.tunnel_forwards:
            command.extend(["-L", f"127.0.0.1:{local_port}:{remote_host}:{remote_port}"])
        command.append(self.config.tunnel_target or "")
        try:
            self.process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True,
            )
        except OSError as exc:
            self._schedule_retry(str(exc))
            return False
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self._schedule_retry(f"ssh exited with status {self.process.returncode}")
                return False
            if not self._missing_forward_ports():
                break
            time.sleep(0.1)
        else:
            self._stop_process()
            self._schedule_retry("ssh started but not all local forward listeners became ready")
            return False
        self._backoff_s = 1.0
        log_event(self.logger, logging.INFO, "tunnel_started", pid=self.process.pid,
                  target=self.config.tunnel_target, forward_count=len(self.config.tunnel_forwards))
        return True

    def stop(self) -> None:
        process = self.process
        self.process = None
        if process is None or process.poll() is not None:
            return
        self._terminate(process)
        log_event(self.logger, logging.INFO, "tunnel_stopped", pid=process.pid)

    def _stop_process(self) -> None:
        process = self.process
        self.process = None
        if process is None or process.poll() is not None:
            return
        self._terminate(process)

    @staticmethod
    def _terminate(process: subprocess.Popen) -> None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)

    def _missing_forward_ports(self) -> list[int]:
        """Check local SSH listeners only; remote application failures must not restart SSH."""
        missing = []
        for local_port, _remote_host, _remote_port in self.config.tunnel_forwards:
            try:
                with socket.create_connection(("127.0.0.1", local_port), timeout=0.5):
                    continue
            except OSError:
                missing.append(local_port)
        return missing

    def _schedule_retry(self, reason: str) -> None:
        delay = self._backoff_s
        self._retry_at = time.monotonic() + delay
        self._backoff_s = min(self._backoff_s * 2, 30.0)
        log_event(self.logger, logging.WARNING, "tunnel_retry_scheduled", delay_s=delay, reason=reason)
