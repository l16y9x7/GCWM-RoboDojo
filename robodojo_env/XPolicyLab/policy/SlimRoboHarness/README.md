# SlimRoboHarness

**Idea:** [Code as Agent Harness](https://arxiv.org/abs/2605.18747) — code is the executable, inspectable, stateful medium for agent reasoning, acting, and environment modeling.

SlimRoboHarness is an evaluation-only RoboDojo Agent Track policy. It reuses the same robot API / Bridge / SAM3 stack as `policy/robodojo`, and differs by materializing a **Plan–Execute–Verify harness as episode-local workspace code** before the first model turn.

## What is different from `robodojo`

| | `robodojo` | `SlimRoboHarness` |
| --- | --- | --- |
| Planning | Mostly natural-language plan text in replies | Executable `harness.Plan` → `harness/plan.json` |
| Memory | Implicit in the chat transcript | Episode-local `harness.Memory` → `harness/memory.json` |
| Verification | Ad-hoc visual checks in text | Append-only `harness.Verify` → `harness/verify.jsonl` |
| Acting | Raw `robo.move_to` / `set_gripper` | Embodied `primitives` skills on top of `robo` |
| Prompt | Robot contract + knowledge + task card | Same, **plus** harness + primitives contracts |

Harness / primitives artifacts are seeded into each episode workspace and discarded after the episode. They are task-agnostic scaffolding, not precomputed task recipes (Agent Track §2 / §4).

## Layout

```text
SlimRoboHarness/
├── model.py                     # XPolicyLab Model → Bridge → play_episode
├── play.py                      # Episode driver (seeds harness, then LLM loop)
├── harness.py                   # Harness/primitives contracts + workspace seeding
├── workspace_seed/primitives/   # Embodied skill package copied into each episode
├── deploy.py                    # Client eval loop (wait / empty finish)
├── deploy.yml / manifest.json / launch.json
└── *.sh                         # install / eval / server / client
```

## Embodied primitives

Preferred staged grammar (each irreversible step in its own cell):

```python
import harness, primitives
plan, memory, verify = harness.Plan(), harness.Memory(), harness.Verify()
sk = primitives.bind(robo)

obj = sk.find("the red cube")      # Result; pass directly to later skills
sk.approach_top("right", obj)      # inspect
sk.descend_grasp("right", obj)     # inspect
grip = sk.close("right")           # confirm holding
sk.lift("right", dz=0.08)
support = sk.find("the blue cube")
sk.place_on("right", support)      # do not open yet
sk.open("right")
sk.home()
```

Each call returns `Result(ok, evidence, data, error)` for `verify.check(...)`.
`approach_top` / `descend_grasp` / `place_on` accept a `find` Result, a locate object, or `[x,y,z]`.
Low-level `robo.*` remains available for unusual motions.

## Installation

Inside the policy environment (CUDA `torch` + matching `torchvision` already present):

```bash
cd XPolicyLab/policy/SlimRoboHarness
bash install.sh              # XPolicyLab server + robodojo package + sam3
bash download_assets.sh      # optional local SAM3 weights
```

Eval also requires the shared SAM3 service (`ROBODOJO_SAM3_API_URL`), same as `robodojo`.

## Evaluation

```bash
export OPENAI_BASE_URL=https://YOUR_API_HOST/v1
export OPENAI_API_KEY=...
export ROBODOJO_MODEL=gpt-6-astra

cd XPolicyLab/policy/SlimRoboHarness
bash eval.sh RoboDojo stack_blocks no-checkpoint arx_x5 joint 0 0 0 <policy_env> <sim_env>

# Offline wiring check (no simulator, no model call)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls no-checkpoint arx_x5 joint 0 0 0 <policy_env> <sim_env>
```

`action_type` must be `joint`; `env_cfg_type` is `arx_x5`; `ckpt_name` is ignored (`no-checkpoint`). Batch eval is not supported.

## Harness loop (what the model is told)

1. **Plan** — first `python` cell: `import harness`; set goal and milestones with observable evidence.
2. **Execute** — bounded action phase for the current milestone only.
3. **Verify** — after motion: `verify.check(...)`, `plan.mark(...)`, update `memory` on failures/skills.
4. **Finish** — when the final milestone is evidence-confirmed, or when stuck after recovery.

Episode outputs under `result_dir` include `harness_final/` and `harness_snapshot.json` for inspection.

## Configuration

Same keys as `policy/robodojo/deploy.yml` (`robot`, `model`, `max_turns`, `budget_s`, `images`, `feedback`, `openai_options`, `poll_s`, `wrap_up_s`, `result_dir`). Environment variables: `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `ROBODOJO_MODEL` (or `ROBODOJO_*` aliases used by the server script).

## Tests

Offline (no simulator / no LLM):

```bash
# from the repo root
python -m pytest tests/test_slimroboharness_policy.py -q
```
