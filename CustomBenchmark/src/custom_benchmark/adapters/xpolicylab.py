"""Explicit action/control demultiplexing for XPolicyLab and console sessions."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from custom_benchmark.registry import project_root


def slimagent_wire_observation(observation: dict) -> dict:
    """Add only the legacy bridge's transport status; retain custom10 identity.

    The ``robodojo`` key is a policy wire-compatibility alias, not a benchmark
    identifier. No scoring state, contacts, object poses or action limits are
    copied into it. Images and measured robot state remain untouched.
    """
    additional = observation.get("additional_info")
    custom = additional.get("custom_benchmark") if isinstance(additional, dict) else None
    if not isinstance(custom, dict):
        return observation
    if (custom.get("benchmark_id"), custom.get("benchmark_version")) != ("custom10", "0.1.0"):
        raise ValueError("Unsupported benchmark for the SlimAgent compatibility profile")
    step, layout = custom.get("executed_action_steps"), custom.get("layout_id")
    if type(step) is not int or step < 0 or type(layout) is not int or layout < 0:
        raise ValueError("SlimAgent compatibility requires explicit executed_action_steps and layout_id")
    task_name = custom.get("task_id")
    if not isinstance(task_name, str) or not task_name:
        raise ValueError("SlimAgent compatibility requires task_id")
    status = {"step": step, "task_name": task_name, "layout": layout,
              "pictures_behind": custom.get("pictures_behind", 0)}
    return {**observation, "additional_info": {**additional, "robodojo": status}}


def enable_xpolicylab(*, websocket: bool = True) -> None:
    root = project_root()
    checkout = root / "XPolicyLab"
    if not (checkout / "client_server/ws/model_client.py").is_file():
        raise RuntimeError("The pinned XPolicyLab communication dependency is missing")
    for name in ("XPolicyLab", "client_server"):
        module = sys.modules.get(name)
        locations = list(getattr(module, "__path__", [])) if module else []
        file = getattr(module, "__file__", None) if module else None
        if file:
            locations.append(file)
        if any(not Path(p).resolve().is_relative_to(checkout.resolve()) for p in locations):
            raise RuntimeError(f"An external {name} is already imported; start a clean benchmark process")
    # Only the websocket client imports top-level client_server. Exposing
    # checkout first would shadow the active engine's utils with XPolicyLab/utils.
    runtime = str(root / "runtime")
    for path in ((root, checkout) if websocket else (root,)):
        value = str(path)
        if value not in sys.path:
            index = sys.path.index(runtime) + 1 if runtime in sys.path else 0
            sys.path.insert(index, value)


class XPolicyLabAdapter:
    def __init__(self, client: Any, *, wait_marker: dict | None = None, prepare_supported: bool = True,
                 observation_profile: str | None = None):
        self.client = client
        self.wait_marker = wait_marker
        self.prepare_supported = prepare_supported
        # This exact negotiated wait marker identifies the Bridge wire contract.
        self.observation_profile = observation_profile or ("slimagent_arx" if wait_marker == {"robodojo": "wait"} else "native")
        if self.observation_profile not in {"native", "slimagent_arx"}:
            raise ValueError("Unknown observation compatibility profile")

    @classmethod
    def websocket(cls, url: str, *, run_id: str, task_id: str, wait_marker: dict | None = None,
                  request_timeout_s: float = 180, observation_profile: str | None = None):
        enable_xpolicylab()
        from client_server.ws.model_client import WsModelClient
        client = WsModelClient(url=url, evaluation_id=run_id, trial_id=run_id,
                               action_case_id=task_id, request_timeout_s=request_timeout_s)
        return cls(client, wait_marker=wait_marker, observation_profile=observation_profile)

    @classmethod
    def console(cls, base_url: str, session_id: str, *, token: str = "", timeout_s: float = 30,
                observation_profile: str | None = None):
        enable_xpolicylab(websocket=False)
        from .policy_access_transport import CONTROL_KEY, PolicyAccessModelClient
        client = PolicyAccessModelClient(base_url, session_id, token=token, timeout_s=timeout_s)
        return cls(client, wait_marker=client.wait_marker or {CONTROL_KEY: "wait"}, prepare_supported=False,
                   observation_profile=observation_profile)

    def prepare_case(self, metadata: dict):
        if self.prepare_supported:
            return self.client.call("prepare_case", obs=metadata)
        # Console created/reset this isolated policy session before dispatch.
        return None

    def reset(self):
        return self.client.call("reset")

    def update_obs(self, observation: dict):
        if self.observation_profile == "slimagent_arx":
            observation = slimagent_wire_observation(observation)
        return self.client.call("update_obs", obs=observation)

    def get_action(self):
        from custom_benchmark.simulation.protocols import PolicyResponse
        actions = self.client.call("get_action")
        if actions is None:
            raise ValueError("Policy returned None; completion must be an explicit empty action list")
        if not isinstance(actions, list):
            raise ValueError("Policy must return an action list")
        if not actions:
            return PolicyResponse(kind="done", actions=[])
        if self.wait_marker is not None and actions == [self.wait_marker]:
            return PolicyResponse(kind="wait", actions=[])
        if any(not isinstance(action, dict) or not action for action in actions):
            raise ValueError("Every action must be a nonempty state dictionary")
        if self.wait_marker is not None and any(action == self.wait_marker for action in actions):
            raise ValueError("A wait marker cannot be mixed with joint actions")
        return PolicyResponse(kind="actions", actions=actions)

    def on_trial_end(self, result: dict):
        return self.client.call("trial_end", obs=result)

    def close(self):
        return self.client.close()


class NoActionPolicy:
    """Non-billable lifecycle probe. Never claims the task was solved."""
    probe_kind = "no_action_probe"

    def prepare_case(self, metadata):
        self.metadata = metadata

    def reset(self):
        self.observation_count = 0

    def update_obs(self, observation):
        self.observation_count += 1

    def get_action(self):
        from custom_benchmark.simulation.protocols import PolicyResponse
        return PolicyResponse(kind="done", actions=[])

    def on_trial_end(self, result):
        self.result = result

    def close(self):
        pass
