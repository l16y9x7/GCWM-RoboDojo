"""Exercise packaged wait contracts without starting a simulator or language model."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
XPL_POLICIES = ROOT / "robodojo_env" / "XPolicyLab" / "policy"
CONSOLE_POLICIES = ROOT / "console" / "policy_xpolicylab" / "package"
SHARED_BRIDGE = ROOT / "src" / "robodojo" / "hosts" / "xpolicylab_bridge.py"
CONSOLE_GCWM_BRIDGE = CONSOLE_POLICIES / "GCWM/GCWM/src/GCWM/hosts/xpolicylab_bridge.py"


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"_wait_contract_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(
    params=[
        pytest.param((XPL_POLICIES / name, SHARED_BRIDGE, True), id=f"xpl-{name}")
        for name in ("robodojo", "slim", "SlimRoboHarness")
    ]
    + [
        pytest.param(
            (
                XPL_POLICIES / "mingyu_review_motion",
                XPL_POLICIES / "mingyu_review_motion/src/robodojo/hosts/xpolicylab_bridge.py",
                True,
            ),
            id="xpl-mingyu_review_motion",
        ),
        pytest.param(
            (
                XPL_POLICIES / "GCWM",
                XPL_POLICIES / "GCWM/GCWM/src/GCWM/hosts/xpolicylab_bridge.py",
                True,
            ),
            id="xpl-GCWM",
        ),
    ]
    + [
        pytest.param((CONSOLE_POLICIES / name, SHARED_BRIDGE, True), id=f"console-{name}")
        for name in ("robodojo", "slim")
    ]
    + [
        pytest.param(
            (
                CONSOLE_POLICIES / "GCWM",
                CONSOLE_GCWM_BRIDGE,
                False,
            ),
            id="console-GCWM-legacy",
        ),
    ],
)
def policy_contract(request):
    package_dir, bridge_path, has_manifest = request.param
    bridge = _load_module(bridge_path).Bridge(poll_s=0)
    deploy = _load_module(package_dir / "deploy.py")
    return package_dir, bridge_path, has_manifest, bridge, deploy


def test_idle_bridge_matches_manifest_and_deploy_wait_contract(policy_contract):
    package_dir, _, has_manifest, bridge, deploy = policy_contract
    actions = bridge.get_action()
    assert deploy._waiting(actions)

    if has_manifest:
        manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
        wait = manifest["control_protocol"]["wait"]
        assert actions == [{wait["key"]: wait["value"]}]

    bridge.finish()
    assert bridge.get_action() == []
    assert not deploy._waiting([])


def test_bridge_reads_standard_episode_status(policy_contract):
    _, bridge_path, _, bridge, _ = policy_contract
    bridge.update_obs({"additional_info": {"robodojo": {"step": 3, "step_limit": 10}}})

    status = bridge.status()
    assert status["step"] == 3
    if bridge_path in {SHARED_BRIDGE, CONSOLE_GCWM_BRIDGE}:
        # These bridges intentionally hide evaluator action budgets from policies.
        assert "step_limit" not in status
    else:
        assert status["step_limit"] == 10


def test_deploy_polls_wait_and_delivers_status_without_executing_control_messages(policy_contract):
    _, _, _, bridge, deploy = policy_contract
    calls = []
    received_status = []

    class Environment:
        take_action_cnt = [3]
        step_lim = 10
        success = [False]

        def is_episode_end(self):
            return False

        def get_obs(self):
            return {"state": {}, "vision": {}}

        def take_action(self, action):
            raise AssertionError(f"A control message reached the simulator: {action!r}")

    class Client:
        polls = 0

        def call(self, *, func_name, obs=None):
            calls.append(func_name)
            if func_name == "reset":
                bridge.reset()
            elif func_name == "update_obs":
                bridge.update_obs(obs)
                received_status.append(bridge.status())
            elif func_name == "get_action":
                self.polls += 1
                assert self.polls <= 2, "The deploy loop kept polling after the policy finished"
                if self.polls == 2:
                    bridge.finish()
                return bridge.get_action()
            elif func_name == "trial_end":
                bridge.episode_end(obs)
            else:
                raise AssertionError(f"Unexpected client call: {func_name}")

    deploy.eval_one_episode(Environment(), Client())

    assert calls == ["reset", "update_obs", "get_action", "get_action", "trial_end"]
    assert len(received_status) == 1
    assert received_status[0]["step"] == 3
