# Private Isaac runtime

This directory is an independently vendored engine snapshot, not a link to the
RoboDojo checkout. `vendor_manifest.json` keeps imported files in `files`, with
their original source paths/hashes and installed hashes; `LICENSE.RoboDojo`
retains the source MIT notice. CustomBenchmark-owned runtime files are recorded
separately in `authored_files`. There is no official task catalog: registration
covers the ten CustomBenchmark task adapters. Their pure scoring implementations
live in `custom_benchmark.tasks`; readiness still requires physical validation
and a complete independent asset release.

Run in a dedicated Python process with Isaac Sim 5.1.0 and the matching IsaacLab
installation. The environment needs NumPy, PyYAML, OmegaConf, torch, scipy,
shapely, rtree, transforms3d, gymnasium, tqdm, Pillow and optional ffmpeg. Isaac's
own Kit extensions (including camera, replicator behavior, and URDF extension
dependencies required by its experience) must be installed or cached separately.
No source-tree path or extension cache is read from a RoboDojo installation.

`CUSTOM_BENCHMARK_ASSETS_ROOT` must identify the complete independent Assets
release. Its Object and Eval_Layout namespace is `CustomBenchmark`; Robots,
Room, Material, Background and Sensor are contained in the same release. Legacy
asset placeholders are interpreted only against this configured root. There is
no fallback to old assets. Joint control disables simulator-side planners;
cuRobo and policy-side IK are not runtime dependencies of this worker.

Use `tools/smoke_tableware.py --assets-root ... --layout ... --output ...` for the
tableware probe, and `tools/smoke_remaining_tasks.py --assets-root ... --task ...
--seed ... --layout ... --output ...` for the other task fixtures, under the Isaac
Python environment. Tableware `--preflight-only` checks the manifest and asset
directories without loading Isaac. Synthetic success placements belong to
these probes and are not evidence that a policy solved a task.

`simulation.episode.run_episode` executes policy joint commands. Memory tasks
also have one deliberate server-side transition: the first action acknowledges
the preview without driving the robot; the environment shuffles the remembered
objects or hides the order card, clears evaluator history, then sends fresh
execution images. Remaining actions from the preview action chunk are discarded.
Private targets and scoring state are never added to policy observations. The
caller owns GPU allocation and process watchdogs; this module does not inspect
or alter other workers or Docker hosts.

The baseline source is vendored as reviewed; successful syntax/import isolation
checks are not a substitute for running the standalone physical probe on the
target Isaac environment.

Runtime delivery recovery uses the same service environment (tokens remain in
process environment): `python -m custom_benchmark.services.recover --run-dir
/data2/skylar/custom-benchmark/results/0.1.0/<simulation_run_id>`. It accepts only
a finalized execution in the existing runtime database and independently checks
that its container is no longer running. It retries the persisted session end
and/or result publication journal, and queues resulting events in the existing
outbox. It never launches a policy, starts a container, or stops a live trial.
The original result SHA256 must still match the queued publication.

Readiness verifies both independent release manifests, all declared runtime
file hashes, required robot/camera/task/layout entries, and the image benchmark
labels (plus `CUSTOM_BENCHMARK_IMAGE_ID` when configured). Hashes are reused while
the manifest and every file's size/mtime remain unchanged. After a material or
asset repair, update the release manifest before enabling the worker.

Runtime preflight hashes both `files` and `authored_files` and requires every
runtime `.py`, `.yml`, `.yaml` and `.json` file to be listed exactly once. It
rejects changed/missing files, unlisted additions, duplicate ownership and unsafe
paths. `vendor_manifest.json` itself, `__pycache__`, `.git`, `.pytest_cache`,
`.mypy_cache` and `.ruff_cache` are excluded from this source inventory. The
manifest is a release integrity record, not a digital signature.

After reviewing runtime edits, run `python runtime/vendor_snapshot.py
--refresh-manifest` from the distribution root. This refreshes installed hashes
and the authored inventory while preserving source hashes and ownership. Missing
previously declared files are rejected; an intentional removal requires an
explicit manifest-entry edit. `--source /path/to/RoboDojo` rebuilds the imported
snapshot and refreshes the authored inventory too, refusing to overwrite an
existing authored path. Re-vendoring is a maintenance operation that requires
reviewing and reapplying private engine changes before deployment.

Prepare all file content, manifests and ownership/permissions on an inactive
candidate release before starting Isaac. Keep mounted runtime and asset releases
unchanged for the lifetime of their workers, including metadata-only changes
such as recursive `chown`; a read-only container mount does not prevent the host
from changing its backing files and triggering USD asset-change notifications.
