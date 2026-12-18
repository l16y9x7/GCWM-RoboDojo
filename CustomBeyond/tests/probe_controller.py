"""GPU probe only. Record the committed X5 targets outside the observation channel."""

import json
from pathlib import Path
import sys


def controller_targets(env):
    manager = env.robot_manager
    result = {}
    for robot in manager.robot_list:
        if robot.type != "target":
            continue
        key = manager.process_name(robot.gripper_name)
        value = manager.control_manager.get_last_commanded_gripper(0, key)
        lo, hi = map(float, robot.gripper_scale)
        position = (float(value) - lo) / (hi - lo)
        if robot.gripper_move["sign"] != 1:
            position = 1.0 - position
        result[key] = min(max(position, 0.0), 1.0)
    return result


def main():
    output = Path("/output")
    identity = json.loads((output / "request.json").read_text())["identity"]
    assert identity["node_id"] == "cb-replay"
    sys.path.insert(0, "/beyond")
    import platform_worker as worker

    observe = worker.policy_observation
    with (output / "probe_targets.jsonl").open("x", encoding="utf8") as log:
        def traced(env):
            if env.steps:
                record = dict(step=env.steps, targets=controller_targets(env))
                print(json.dumps(record, allow_nan=False), file=log, flush=True)
            return observe(env)

        worker.policy_observation = traced
        worker.run(identity)


if __name__ == "__main__":
    main()
