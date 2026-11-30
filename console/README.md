# RoboDojoGo

Workstation-oriented platform for RoboDojo policy evaluation. The legacy
`demo_web_batch` checkout is a reference only; it is not imported or started
from this project.

## Current Modules

- `core/`: shared identities, state models, codecs, and scheduling models.
- `task_scheduler/`: 211 batch scheduler, persistence, node command API, and
  recovery coordination.
- `policy_xpolicylab/`: policy validation, process/session management, and
  XPolicyLab adapter. Policy package smoke checks are under `src/smoke.py`.
- `sim_node/`: 63 node agent for registration, GPU/host sampling, SSH tunnel
  supervision, scheduler command forwarding, runtime status aggregation, and
  reconnect-safe event delivery. Docker/Isaac lifecycle stays in the RoboDojo
  simulation execution layer.
- `tests/fixtures/`: test-only fake nodes and policy endpoints. These fixtures
  are not deployment entry points.

## Validation

Run the local suite without RoboDojo, Isaac Sim, CUDA, containers, or GPU use:

```bash
python3 -m unittest discover -s tests -v
```

The tests exercise scheduler state transitions, HTTP command/event exchange,
policy session queues, resource gating, explicit item retry, node-agent
forwarding/recovery behavior, and node-loss reconciliation. The local runtime
HTTP adapter is defined in `sim_node/README.md`; RoboDojo container execution
is not implemented yet.
