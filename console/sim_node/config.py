"""Environment-backed configuration for the 63 node agent."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


def _csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _forwards(value: str) -> tuple[tuple[int, str, int], ...]:
    result = []
    for item in _csv(value):
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError("tunnel forwards use local_port:remote_host:remote_port")
        local_port, remote_host, remote_port = parts
        result.append((int(local_port), remote_host, int(remote_port)))
    return tuple(result)


@dataclass(frozen=True)
class SimNodeConfig:
    node_id: str
    scheduler_url: str
    scheduler_token: str | None
    runtime_url: str
    runtime_token: str | None
    gpu_indices: tuple[str, ...]
    heartbeat_interval_s: float
    command_poll_timeout_s: float
    runtime_poll_interval_s: float
    request_timeout_s: float
    memory_stable_samples: int
    memory_stable_delta_mib: float
    state_path: Path
    log_level: str
    tunnel_target: str | None
    tunnel_port: int
    tunnel_key: str | None
    tunnel_forwards: tuple[tuple[int, str, int], ...]
    tunnel_enabled: bool

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "SimNodeConfig":
        env = os.environ if env is None else env
        node_id = env.get("SIM_NODE_ID", "").strip()
        if not node_id:
            raise ValueError("SIM_NODE_ID is required")

        def number(name: str, default: str, minimum: float) -> float:
            value = float(env.get(name, default))
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}")
            return value

        indices = _csv(env.get("SIM_NODE_GPU_INDICES", "3"))
        if not indices:
            raise ValueError("SIM_NODE_GPU_INDICES must list at least one GPU index")
        tunnel_enabled = env.get("SIM_NODE_TUNNEL_ENABLED", "false").lower() in {"1", "true", "yes"}
        forwards = _forwards(env.get("SIM_NODE_TUNNEL_FORWARDS", ""))
        target = env.get("SIM_NODE_TUNNEL_TARGET") or None
        if tunnel_enabled and (not target or not forwards):
            raise ValueError("enabled tunnel requires SIM_NODE_TUNNEL_TARGET and SIM_NODE_TUNNEL_FORWARDS")
        state_path = Path(env.get("SIM_NODE_STATE_PATH", "var/sim_node.sqlite3"))
        stable_samples = int(env.get("SIM_NODE_MEMORY_STABLE_SAMPLES", "3"))
        if stable_samples < 2:
            raise ValueError("SIM_NODE_MEMORY_STABLE_SAMPLES must be >= 2")
        return cls(
            node_id=node_id,
            scheduler_url=env.get("SIM_NODE_SCHEDULER_URL", "http://127.0.0.1:25542").rstrip("/"),
            scheduler_token=env.get("SIM_NODE_SCHEDULER_TOKEN") or env.get("SCHEDULER_TOKEN"),
            runtime_url=env.get("SIM_NODE_RUNTIME_URL", "http://127.0.0.1:25600").rstrip("/"),
            runtime_token=env.get("SIM_NODE_RUNTIME_TOKEN") or None,
            gpu_indices=indices,
            heartbeat_interval_s=number("SIM_NODE_HEARTBEAT_INTERVAL_S", "3", 0.2),
            command_poll_timeout_s=number("SIM_NODE_COMMAND_POLL_TIMEOUT_S", "5", 0),
            runtime_poll_interval_s=number("SIM_NODE_RUNTIME_POLL_INTERVAL_S", "3", 0.2),
            request_timeout_s=number("SIM_NODE_REQUEST_TIMEOUT_S", "8", 0.1),
            memory_stable_samples=stable_samples,
            memory_stable_delta_mib=number("SIM_NODE_MEMORY_STABLE_DELTA_MIB", "256", 0),
            state_path=state_path,
            log_level=env.get("SIM_NODE_LOG_LEVEL", "INFO").upper(),
            tunnel_target=target,
            tunnel_port=int(env.get("SIM_NODE_TUNNEL_PORT", "22")),
            tunnel_key=env.get("SIM_NODE_TUNNEL_KEY") or None,
            tunnel_forwards=forwards,
            tunnel_enabled=tunnel_enabled,
        )
