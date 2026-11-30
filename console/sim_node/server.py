"""Run the 63-side RoboDojoGo node agent."""
from __future__ import annotations

import argparse
import logging
import signal
import sys

from .agent import SimNodeAgent
from .config import SimNodeConfig
from .logging import configure, log_event


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    try:
        config = SimNodeConfig.from_env()
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    configure(config.log_level)
    logger = logging.getLogger("sim_node")
    if args.check_config:
        log_event(logger, logging.INFO, "sim_node_config_valid", node_id=config.node_id,
                  scheduler_url=config.scheduler_url, runtime_url=config.runtime_url,
                  gpu_indices=list(config.gpu_indices), tunnel_enabled=config.tunnel_enabled)
        return
    agent = SimNodeAgent(config, logger=logger)
    signal.signal(signal.SIGTERM, agent.request_stop)
    signal.signal(signal.SIGINT, agent.request_stop)
    try:
        agent.run()
    except Exception:
        log_event(logger, logging.CRITICAL, "sim_node_fatal", node_id=config.node_id)
        logging.exception("sim_node failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
