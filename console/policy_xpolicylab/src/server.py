"""Run the 211-side policy access HTTP service."""
from __future__ import annotations

import argparse
import os
import signal
import threading

from .access_service import PolicyAccessService
from .http_api import create_http_server


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.getenv("POLICY_ACCESS_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("POLICY_ACCESS_PORT", "25542")))
    parser.add_argument("--token", default=os.getenv("POLICY_ACCESS_TOKEN"))
    parser.add_argument("--results-root", default=os.getenv("BATCH_RESULTS_ROOT", "var/results"))
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not args.token:
        parser.error("--token or POLICY_ACCESS_TOKEN is required when binding a non-loopback address")

    service = PolicyAccessService(results_root=args.results_root)
    server = create_http_server(args.host, args.port, service, token=args.token)
    print(f"policy access listening on http://{args.host}:{args.port}", flush=True)

    def request_shutdown(signum, _frame):
        print(f"policy access received signal {signum}; shutting down", flush=True)
        # BaseServer.shutdown must run outside the serve_forever thread.
        threading.Thread(target=server.shutdown, name="policy-access-shutdown", daemon=True).start()

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        service.close()


if __name__ == "__main__":
    main()
