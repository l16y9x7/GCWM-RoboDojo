# Benchmark registration and execution routing

The default registry remains `robodojo / legacy`: 54 task names, the unchanged
6,300-episode standard plan, and 1,700 layouts per Agent Track seed. Independent
tasks never extend that catalog or its official result export.

`core/benchmark_registry.py` reads data-only JSON manifests. The default additional
manifest is `../CustomBenchmark/manifest.json`; `CONSOLE_BENCHMARK_MANIFESTS` can
set an explicit list of manifest paths, separated by the host path separator.
Both the web service and scheduler need access to the same manifests. No code or
Python entry points are imported from a manifest. Only `status: ready` tasks can
be selected or submitted. Custom task seed/layout IDs and step limits come from
the selected manifest version.

`GET /api/benchmarks` lists registrations. `GET /api/tasks` stays legacy by default;
`?benchmark_id=custom10&benchmark_version=0.1.0` selects the independent catalog.
`POST /api/batches` accepts the same two fields and fixes one namespace for the
whole batch. They remain attached to items, commands, execution attempts,
lifecycle events, reconciliation reports, and result identities.

A runtime must advertise exact task capabilities in its status document:

```json
{"benchmark_capabilities":[{"benchmark_id":"custom10","benchmark_version":"0.1.0","task_ids":["arrange_tableware_relations"]}]}
```

The same field on a `workstations` entry overrides the runtime-wide capabilities.
Absent capabilities allow only legacy RoboDojo. An explicit empty or malformed
declaration permits no task. The scheduler and sim_node both enforce the match;
different benchmark versions cannot share a resident pool simultaneously.
Custom lifecycle/reconciliation/result identities must echo the namespace. Old
records with absent or null namespace fields normalize to `robodojo / legacy`.

Use the existing node and physical GPU pool ownership. The scheduler rejects a
second pool advertising the same NVIDIA GPU UUID. Registering a second node for
the same GPU is not a supported way to add a benchmark runtime.

All new result records include `execution.json`. Legacy results additionally keep
`robodojo.json`; old records remain readable. Independent videos are stored below
`benchmarks/<id>/<version>/<group>/<task>/<run>/` and are matched by namespace as
well as execution identity. Official score export rejects independent benchmarks.

This integration does not activate a runtime, register a new physical pool, or
submit a batch. Runtime rollout and idle-GPU handoff are separate operations.

Deployment must reload **web, scheduler, and policy-access** together after their
source is updated. Policy-access also decodes `ExecutionIdentity`; an old process
silently discards the new benchmark fields. Model workers and SAM3 do not need
restarts for this registration change. Existing process ownership still applies.
