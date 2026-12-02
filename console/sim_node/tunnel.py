"""One supervised SSH connection with centrally configured local forwards."""
from __future__ import annotations

import logging
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from .config import SimNodeConfig
from .logging import log_event


class TunnelSupervisor:
    _ssh_connect_timeout_s = 10
    _forward_listener_grace_s = 5

    def __init__(self, config: SimNodeConfig, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.process: subprocess.Popen | None = None
        self._backoff_s = 1.0
        self._retry_at = 0.0
        self._last_probe_at = 0.0
        self._probe_failures = 0
        self._probe_interval_s = 5.0
        self._probe_failure_threshold = 3

    @property
    def enabled(self) -> bool:
        return self.config.tunnel_enabled

    def ensure_running(self) -> bool:
        if not self.enabled:
            return True
        if self.process is not None and self.process.poll() is None:
            missing = self._missing_forward_ports()
            if missing:
                self._stop_process()
                self._schedule_retry(f"ssh is alive but local forward listeners are missing: {missing}")
                return False
            now = time.monotonic()
            if now - self._last_probe_at >= self._probe_interval_s:
                self._last_probe_at = now
                if self._scheduler_reachable():
                    self._probe_failures = 0
                else:
                    self._probe_failures += 1
                    if self._probe_failures >= self._probe_failure_threshold:
                        failures = self._probe_failures
                        log_event(
                            self.logger, logging.ERROR, "scheduler_forward_unreachable_tunnel_kept_alive",
                            failures=failures,
                            scheduler_url=self.config.scheduler_url,
                        )
                        self._probe_failures = 0
                    else:
                        log_event(
                            self.logger, logging.WARNING, "tunnel_forward_probe_failed",
                            failures=self._probe_failures,
                            threshold=self._probe_failure_threshold,
                            scheduler_url=self.config.scheduler_url,
                        )
            return True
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
            "-o", f"ConnectTimeout={self._ssh_connect_timeout_s}",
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
        deadline = time.monotonic() + self._ssh_connect_timeout_s + self._forward_listener_grace_s
        missing = self._missing_forward_ports()
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self._schedule_retry(f"ssh exited with status {self.process.returncode}")
                return False
            if not missing:
                break
            time.sleep(0.1)
            missing = self._missing_forward_ports()
        else:
            self._stop_process()
            self._schedule_retry(
                f"ssh started but local forward listeners did not become ready: {missing}"
            )
            return False
        self._backoff_s = 1.0
        self._probe_failures = 0
        self._last_probe_at = time.monotonic()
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

    def _scheduler_reachable(self) -> bool:
        url = f"{self.config.scheduler_url.rstrip('/')}/health"
        headers = {}
        if self.config.scheduler_token:
            headers["Authorization"] = f"Bearer {self.config.scheduler_token}"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=2.0):
                return True
        except urllib.error.HTTPError:
            # An HTTP response proves that the SSH forward reached the service.
            return True
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def _schedule_retry(self, reason: str) -> None:
        delay = self._backoff_s
        self._retry_at = time.monotonic() + delay
        self._backoff_s = min(self._backoff_s * 2, 30.0)
        log_event(self.logger, logging.WARNING, "tunnel_retry_scheduled", delay_s=delay, reason=reason)
