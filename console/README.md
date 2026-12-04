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

Policy logs are stored under `results/<batch-name>__<batch-id>/<ordinal>_<task>__<run-id>/`.
Layout and seed are included in the instance name when available. The policy host resolves
these storage labels from the scheduler database using the existing batch/item IDs; no
simulation-node protocol change is needed. `SCHEDULER_DATABASE` may override the database
path (relative paths are resolved from `console/`). Metadata stays outside the model prompt.
Missing batch names fall back to the batch ID, and repeated allocations never overwrite logs.

Policies that require opaque workspace paths store data under `results/.workspaces/` and
expose a batch/instance directory link. The result catalog accepts these internal links,
supports both flat and nested logs, and prefers the nested path when legacy imports duplicate
a run. Newly created batch directories preserve the shared results root's access permissions.

Preview historical migration from `console/` with:

```bash
PYTHONPATH=.:../robodojo_env python3 -m result_store.migrate_layout \
  --root results --database var/scheduler.sqlite3
```

Add `--apply --journal <new-audit-file.jsonl>` to migrate completed runs. Active, recently
updated, or unidentified logs are skipped. The audit records original paths and metadata.

Run the local suite without RoboDojo, Isaac Sim, CUDA, containers, or GPU use:

```bash
python3 -m unittest discover -s tests -v
```

The tests exercise scheduler state transitions, HTTP command/event exchange,
policy session queues, resource gating, explicit item retry, node-agent
forwarding/recovery behavior, and node-loss reconciliation. The local runtime
HTTP adapter is defined in `sim_node/README.md`; RoboDojo container execution
is not implemented yet.
