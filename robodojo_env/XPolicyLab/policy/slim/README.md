# slim

**Contributor:** GCWM | **Based on:** robodojo (PyRUA-Lean / code-as-policy)

`slim` is the robodojo Agent Track adapter with one JustRUA-inspired change: each
`robo.move_to` executes at most `max_controls` native joint controls (default **20**).
Any remaining planned waypoints are discarded, `Move.partial` is set, and the prompt
requires the model to re-observe before continuing the same goal.

Everything else matches robodojo: OpenAI-compatible `python` / `finish` tools, local IK,
SAM3 `locate`, XPolicyLab Bridge, `bench_name=RoboDojo`, `env_cfg_type=arx_x5`,
`action_type=joint`. Observation status / wait tokens still use the `robodojo` wire key.

## Installation

```bash
cd XPolicyLab/policy/slim
bash install.sh
bash download_assets.sh
```

## Evaluation

```bash
export OPENAI_BASE_URL=https://YOUR_API_HOST/v1
export OPENAI_API_KEY=...
export ROBODOJO_MODEL=<model name>

cd XPolicyLab/policy/slim
bash eval.sh RoboDojo stack_blocks no-checkpoint arx_x5 joint 0 \
  0 0 <policy_conda_env> <eval_env_conda_env>
```

## Configuration

| Key | Role |
| --- | --- |
| `max_controls` | Cap on native actions inside one `robo.move_to` (default 20). Set `null` to disable. |
| other keys | Same as `policy/robodojo` (`images`, `feedback`, `poll_s`, …) |

Sync this package into the workspace tree with:

```bash
python tools/prepare_workspace.py --policy-only
```

## Tests

Offline (no simulator / no LLM):

```bash
# from the repo root
python -m pytest tests/test_slim_policy.py -q
```
