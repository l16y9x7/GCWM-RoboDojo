"""Host and NVIDIA GPU telemetry probes; no simulator control is performed here."""
from __future__ import annotations

from dataclasses import dataclass
import platform
import subprocess
from typing import Iterable

from core.models import utc_now


@dataclass(frozen=True)
class GPUReading:
    gpu_id: str
    gpu_index: str
    memory_total_mib: float
    memory_used_mib: float
    memory_free_mib: float
    utilization_percent: float | None
    observed_at: str

    def resource_pool_id(self, node_id: str) -> str:
        return f"{node_id}-gpu-{self.gpu_index}"


@dataclass(frozen=True)
class GPUProcessReading:
    gpu_id: str
    pid: str
    process_name: str
    used_memory_mib: float | None


class NvidiaSmiProbe:
    QUERY = "uuid,index,memory.total,memory.used,memory.free,utilization.gpu"
    PROCESS_QUERY = "gpu_uuid,pid,process_name,used_memory"

    def __init__(self, executable: str = "nvidia-smi", timeout_s: float = 5):
        self.executable = executable
        self.timeout_s = timeout_s

    def sample(self, indices: Iterable[str]) -> tuple[GPUReading, ...]:
        try:
            result = subprocess.run(
                [self.executable, f"--query-gpu={self.QUERY}", "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True, timeout=self.timeout_s,
            )
        except (OSError, subprocess.SubprocessError):
            return ()
        wanted = set(indices)
        observed_at = utc_now()
        readings = []
        for line in result.stdout.splitlines():
            fields = [part.strip() for part in line.split(",")]
            if len(fields) != 6 or fields[1] not in wanted:
                continue
            try:
                total, used, free = (self._number(value) for value in fields[2:5])
                utilization = self._number(fields[5])
            except ValueError:
                continue
            if total is None or used is None or free is None:
                continue
            readings.append(GPUReading(fields[0], fields[1], total, used, free, utilization, observed_at))
        return tuple(readings)

    def sample_processes(self, gpu_ids: Iterable[str]) -> tuple[GPUProcessReading, ...]:
        try:
            result = subprocess.run(
                [self.executable, f"--query-compute-apps={self.PROCESS_QUERY}",
                 "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True, timeout=self.timeout_s,
            )
        except (OSError, subprocess.SubprocessError):
            return ()
        wanted = set(gpu_ids)
        processes = []
        for line in result.stdout.splitlines():
            fields = [part.strip() for part in line.split(",", 3)]
            if len(fields) != 4 or fields[0] not in wanted:
                continue
            try:
                used_memory = self._number(fields[3])
            except ValueError:
                used_memory = None
            processes.append(GPUProcessReading(fields[0], fields[1], fields[2], used_memory))
        return tuple(processes)

    @staticmethod
    def _number(value: str) -> float | None:
        if value.lower() in {"n/a", "[n/a]", "not supported"}:
            return None
        return float(value)


def host_snapshot() -> dict[str, object]:
    load = None
    try:
        load = list(__import__("os").getloadavg())
    except (AttributeError, OSError):
        pass
    mem_total = mem_available = None
    try:
        values = {}
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                key, value = line.split(":", 1)
                if key in {"MemTotal", "MemAvailable"}:
                    values[key] = float(value.split()[0]) / 1024
        mem_total, mem_available = values.get("MemTotal"), values.get("MemAvailable")
    except (OSError, ValueError):
        pass
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "cpu_load_1m_5m_15m": load,
        "memory_total_mib": mem_total,
        "memory_available_mib": mem_available,
    }
