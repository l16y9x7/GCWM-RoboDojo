"""Run the 211 scheduler HTTP service."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from .http_api import create_http_server
from .service import SchedulerService
from result_store import ResultStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.getenv("SCHEDULER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("SCHEDULER_PORT", "25560")))
    parser.add_argument("--database", default=os.getenv("SCHEDULER_DATABASE", "var/scheduler.sqlite3"))
    parser.add_argument("--token", default=os.getenv("SCHEDULER_TOKEN"))
    parser.add_argument("--gpu-safety-reserve-mib", type=float, default=float(os.getenv("GPU_SAFETY_RESERVE_MIB", "8192")))
    parser.add_argument("--results-root", default=os.getenv("BATCH_RESULTS_ROOT", "var/results"))
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not args.token:
        parser.error("--token or SCHEDULER_TOKEN is required when binding a non-loopback address")
    service = SchedulerService(args.database, default_safety_reserve_mib=args.gpu_safety_reserve_mib)
    result_store = ResultStore(args.results_root, max_artifact_bytes=int(
        os.getenv("RESULT_ARTIFACT_MAX_BYTES", str(16 * 1024**3))),
        history_root=os.getenv("RESULT_HISTORY_ROOT") or args.results_root,
        video_root=os.getenv("VIDEO_STORAGE_DIR") or None,
        agent_results_root=os.getenv("AGENT_RESULTS_ROOT") or Path(__file__).resolve().parents[1] / "results")
    server = create_http_server(args.host, args.port, service, token=args.token, result_store=result_store)
    print(f"scheduler listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()


if __name__ == "__main__":
    main()
