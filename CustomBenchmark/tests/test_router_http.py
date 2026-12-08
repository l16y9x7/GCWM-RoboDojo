"""Local loopback-only integration of two fake runtimes and the router API."""
from pathlib import Path
import tempfile
import threading
import unittest

from custom_benchmark.services.router import HttpBackend, RouterConfig, RouterService, create_http_server
from custom_benchmark.services.runtime import create_http_server as backend_server
from test_router import FakeBackend, NS, POOL, STATION


class RouterHTTPTests(unittest.TestCase):
    def test_http_status_configure_command_events_and_ack(self):
        legacy, custom = FakeBackend(), FakeBackend(custom=True)
        servers, threads = [], []
        with tempfile.TemporaryDirectory() as temp:
            router = None
            try:
                backends = []
                for service in (legacy, custom):
                    server = backend_server(service, port=0, token="test-secret")
                    servers.append(server)
                    thread = threading.Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    threads.append(thread)
                    backends.append(HttpBackend(f"http://127.0.0.1:{server.server_port}", "test-secret"))
                router = RouterService(RouterConfig("existing-node", Path(temp) / "state.sqlite3", enabled=True), *backends)
                server = create_http_server(router, port=0, token="router-test-secret")
                servers.append(server)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                threads.append(thread)
                client = HttpBackend(f"http://127.0.0.1:{server.server_port}", "router-test-secret")
                configured = client.command({"node_id": "existing-node", "command_id": "config-http", "command_type": "configure_workstations",
                    "payload": {"workstations_per_gpu": 4, "pool_sizes": {POOL: 1}, "revision": "test"}})
                self.assertTrue(configured["accepted"])
                status = client.status()
                self.assertTrue(status["handoff_ready"])
                self.assertEqual(sum(row["gpu_index"] == "3" for row in status["workstations"]), 1)
                command = {"node_id": "existing-node", "command_id": "start-http", "command_type": "start_execution", "payload": {
                    **NS, "execution_id": "unchanged-execution", "workstation_id": STATION, "resource_pool_id": POOL}}
                self.assertTrue(client.command(command)["accepted"])
                self.assertEqual(custom.calls[-1], command)
                legacy.outbox = [{"event_id": "same-id", "execution_id": "legacy-id"}]
                custom.outbox = [{"event_id": "same-id", "execution_id": "custom-id", **NS}]
                events = client.events()
                self.assertEqual({row["execution_id"] for row in events}, {"legacy-id", "custom-id"})
                self.assertEqual(len({row["event_id"] for row in events}), 2)
                client.acknowledge([row["event_id"] for row in events])
                self.assertEqual(legacy.acks, ["same-id"])
                self.assertEqual(custom.acks, ["same-id"])
            finally:
                for server in reversed(servers):
                    server.shutdown()
                    server.server_close()
                for thread in threads:
                    thread.join(timeout=2)
                if router:
                    router.close()


if __name__ == "__main__":
    unittest.main()
