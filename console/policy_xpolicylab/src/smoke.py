"""Run the local model-free observation-to-action-queue contract check."""

from __future__ import annotations

import json
from pathlib import Path

from core.models import ExecutionIdentity, ObservationMessage, PolicySession, PolicySessionState, utc_now

from .session_runtime import PolicySessionRuntime
from .validator import validate_policy_package


def run() -> dict[str, object]:
    package_dir = Path(__file__).parents[1] / "package" / "thin_smoke"
    report = validate_policy_package(package_dir)
    from policy_xpolicylab.package.thin_smoke.model import Model

    identity = ExecutionIdentity(
        simulation_run_id="sim_smoke_001",
        workstation_id="workstation_smoke_001",
        policy_id="thin-smoke",
        policy_instance_id="policy_instance_smoke_001",
        policy_session_id="policy_session_smoke_001",
    )
    session = PolicySession(
        identity.policy_session_id,
        "policy_instance_smoke_001",
        PolicySessionState.CREATED,
        identity,
        utc_now(),
    )
    runtime = PolicySessionRuntime(session, Model({"action_type": "joint"}))
    runtime.reset()
    observation = ObservationMessage(
        identity,
        1,
        utc_now(),
        {"state": {
            "left_arm_joint_state": [0.0] * 6,
            "left_ee_joint_state": [0.0],
            "right_arm_joint_state": [0.0] * 6,
            "right_ee_joint_state": [0.0],
        }, "vision": {}},
    )
    runtime.handle_observation(observation)
    result = runtime.get_action()
    action = result.action
    if result.kind != "action":
        raise AssertionError(f"thin Agent returned {result.kind}, expected action")
    if action is None:
        raise AssertionError("thin Agent did not produce an action")
    runtime.end({"status": "smoke_finished"})
    return {"validation": report.__dict__, "action": action.to_dict()}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
