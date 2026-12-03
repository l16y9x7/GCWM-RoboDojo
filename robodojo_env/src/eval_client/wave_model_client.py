"""Route vector-environment policy calls to isolated episode sessions."""
from __future__ import annotations

from typing import Any

from src.eval_client.policy_access_client import CONTROL_KEY, PolicyAccessModelClient


class WaveModelClient:
    def __init__(self, base_url: str, items: list[dict[str, Any]], token: str = ""):
        if not items:
            raise ValueError("a policy wave must contain at least one item")
        session_ids = [item.get("policy_session_id") for item in items]
        if any(not isinstance(session_id, str) or not session_id for session_id in session_ids):
            raise ValueError("every wave item must have a policy session")
        if len(set(session_ids)) != len(session_ids):
            raise ValueError("policy sessions in a wave must be unique")

        self.clients: list[PolicyAccessModelClient] = []
        try:
            for item, session_id in zip(items, session_ids):
                client = PolicyAccessModelClient(base_url, session_id, token)
                self.clients.append(client)
                for field in (
                    "policy_session_id", "execution_id", "simulation_run_id", "workstation_id",
                ):
                    expected = session_id if field == "policy_session_id" else item.get(field)
                    if expected is not None and client.identity.get(field) != expected:
                        raise RuntimeError(
                            f"wave session identity mismatch for {field} at env index {len(self.clients) - 1}"
                        )
        except Exception:
            self.close()
            raise

    def call(self, func_name: str, *args: Any, **kwargs: Any) -> Any:
        if func_name == "reset":
            return [client.call(func_name) for client in self.clients]
        env_idx = kwargs.pop("env_idx", None)
        if not isinstance(env_idx, int) or not 0 <= env_idx < len(self.clients):
            raise ValueError(f"wave model call requires a valid env_idx, got {env_idx!r}")
        result = self.clients[env_idx].call(func_name, *args, **kwargs)
        if func_name == "get_action" and result == [self.clients[env_idx].wait_marker]:
            return [{CONTROL_KEY: "wait"}]
        if func_name == "get_action" and result == []:
            return [{CONTROL_KEY: "policy_done"}]
        return result

    def close(self) -> None:
        for client in self.clients:
            client.close()


class ResidentModelClient(WaveModelClient):
    """Each assignment binds a fresh session. A reused physical slot has no previous client."""

    def __init__(self, base_url, items, token=""):
        self.base_url = base_url
        self.token = token
        self.clients = [None] * len(items)
        try:
            for index, item in enumerate(items):
                if item is not None:
                    self.bind(index, item)
        except Exception:
            self.close()
            raise

    def bind(self, slot, item):
        if self.clients[slot] is not None:
            raise RuntimeError(f"station {slot} already has a policy session")
        client = PolicyAccessModelClient(self.base_url, item["policy_session_id"], self.token)
        for field in ("policy_session_id", "execution_id", "simulation_run_id", "workstation_id"):
            if client.identity.get(field) != item[field]:
                client.close()
                raise RuntimeError(f"station session identity mismatch: {field}")
        self.clients[slot] = client

    def call(self, func_name, *args, **kwargs):
        if func_name == "reset":
            return [client.call("reset") for client in self.clients if client is not None]
        return super().call(func_name, *args, **kwargs)

    def detach(self, slot):
        client, self.clients[slot] = self.clients[slot], None
        return client

    def unbind(self, slot):
        client = self.detach(slot)
        if client is not None:
            client.close()

    def close(self):
        for slot in range(len(self.clients)):
            self.unbind(slot)
