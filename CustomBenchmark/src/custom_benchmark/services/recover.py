"""Retry completed-run cleanup/publication without starting a policy or container.

Use the same CUSTOM_BENCHMARK_* environment as the runtime service. The existing
outbox is opened directly; constructing a RuntimeService would incorrectly mark
another live process's executions unresolved, so this command never does that.
"""
from __future__ import annotations
from contextlib import closing
import argparse
import json
from pathlib import Path
import sqlite3

from .docker_backend import DockerBackend
from .runtime import config_from_environment, event_envelope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    config = config_from_environment(enabled=False)
    if not config.state_path.is_file():
        raise FileNotFoundError("Recovery requires the existing runtime outbox database")
    run_dir = args.run_dir.resolve(strict=True)
    if not run_dir.is_relative_to(config.results_root.resolve()):
        raise ValueError("Recovery directory is outside this runtime")
    payload = json.loads((run_dir / "identity.json").read_text(encoding="utf-8"))
    config.station_identity(payload)
    with closing(sqlite3.connect(config.state_path, timeout=30)) as db:
        row = db.execute("SELECT state,payload FROM executions WHERE id=?", (payload["execution_id"],)).fetchone()
        if row is None or row[0] not in {"succeeded", "failed", "exception", "stopped"}:
            raise RuntimeError("Execution is not finalized; reconcile/stop it before recovering artifacts")
        stored = json.loads(row[1])
        for key in ("execution_id", "simulation_run_id", "node_id", "resource_pool_id", "workstation_id",
                    "benchmark_id", "benchmark_version", "policy_session_id"):
            if payload.get(key) != stored.get(key):
                raise ValueError(f"Recovery identity conflicts with runtime database: {key}")
        def emit(name, fields):
            event = event_envelope(name, payload, owner_node_id=config.node_id, **fields)
            with db:
                db.execute("INSERT INTO events(id,body) VALUES(?,?)", (event["event_id"], json.dumps(event)))
        result = DockerBackend(config).recover(run_dir, emit)
    print(json.dumps(result))
    return 0 if result.get("recovered") else 1


if __name__ == "__main__":
    raise SystemExit(main())
