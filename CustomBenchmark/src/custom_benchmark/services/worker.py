"""Container entry point. Credentials are read only from process environment."""
import json
import os
from pathlib import Path
import sys

from custom_benchmark.adapters.xpolicylab import NoActionPolicy, XPolicyLabAdapter
from custom_benchmark.registry import get_task
from custom_benchmark.simulation.episode import EpisodeConfig, run_episode
from custom_benchmark import BENCHMARK_ID, BENCHMARK_VERSION


class HoldThenDoneProbe(NoActionPolicy):
    """One deterministic measured-position hold. No model or external policy call."""
    probe_kind = "deterministic_hold_probe"

    def reset(self):
        super().reset()
        self.pending = True
        self.observation = None

    def update_obs(self, observation):
        super().update_obs(observation)
        self.observation = observation

    def get_action(self):
        from custom_benchmark.simulation.control import ACTION_DIMENSIONS, validate_action
        from custom_benchmark.simulation.protocols import PolicyResponse
        if not self.pending:
            return PolicyResponse("done")
        if self.observation is None:
            raise RuntimeError("Hold probe requires a real initial observation")
        state = self.observation["state"]
        action = validate_action({key: state[key] for key in ACTION_DIMENSIONS})
        self.pending = False
        return PolicyResponse("actions", [action])


def make_case(job):
    if job.get("probe_hold") and job.get("probe") is not True:
        raise ValueError("probe_hold is only available in explicit no-policy probe mode")
    identity = job.get("identity", {})
    benchmark_id = job.get("benchmark_id", identity.get("benchmark_id", BENCHMARK_ID))
    benchmark_version = job.get("benchmark_version", identity.get("benchmark_version", BENCHMARK_VERSION))
    if (benchmark_id, benchmark_version) != (BENCHMARK_ID, BENCHMARK_VERSION):
        raise ValueError("Unsupported benchmark version")
    task = get_task(job["task_id"])
    seed, layout = job.get("seed", 0), job.get("layout_id", 0)
    if identity.get("layout_id", layout) != layout:
        raise ValueError("Conflicting job and identity layout")
    identity = {**identity, "layout_id": layout}
    if type(seed) is not int or type(layout) is not int or layout not in task["layouts"].get(str(seed), []):
        raise ValueError("Unknown seed/layout")
    assets = Path(job["assets_root"]).resolve()
    output = Path(job["output_dir"]).resolve()
    config = EpisodeConfig(assets_root=assets, layout_path=assets / "Eval_Layout/CustomBenchmark/arx_x5" / str(seed) / f"{job['task_id']}_{layout}.json",
                           output_dir=output, task_id=job["task_id"], seed=seed, step_limit=task["step_limit"],
                           wall_timeout_s=float(job.get("wall_timeout_s", 3600)), cancel_path=output / "cancel",
                           identity=identity, benchmark_id=benchmark_id, benchmark_version=benchmark_version)
    if job.get("probe") is True:
        policy = HoldThenDoneProbe() if job.get("probe_hold") is True else NoActionPolicy()
    elif job.get("policy_access_url"):
        policy = XPolicyLabAdapter.console(job["policy_access_url"], job["policy_session_id"],
                   token=os.environ.get("CUSTOM_BENCHMARK_POLICY_ACCESS_TOKEN", ""))
    else:
        policy = XPolicyLabAdapter.websocket(job["policy_url"], run_id=job["run_id"], task_id=job["task_id"],
                                            wait_marker=job.get("wait_marker"))
    return config, policy


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    config, policy = make_case(job)
    output = Path(config.output_dir)
    result = run_episode(config, policy)
    print(json.dumps({"success": result.get("success"), "status": result.get("status"), "result": str(output / "result.json")}))


if __name__ == "__main__":
    main()
