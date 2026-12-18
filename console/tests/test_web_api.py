import gzip
import json
import os
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from core.models import PolicyDefinition
from policy_xpolicylab.src.access_service import PolicyAccessService
from policy_xpolicylab.src.http_api import create_http_server as create_policy_server
from policy_xpolicylab.src.instance_manager import PolicyInstanceManager
from result_store import ResultStore
from task_scheduler.http_api import create_http_server as create_scheduler_server
from task_scheduler.service import SchedulerService
from web.server import create_http_server as create_web_server


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class WebAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.scheduler_service = SchedulerService(f"{self.temp.name}/scheduler.sqlite3")
        self.result_store = ResultStore(
            f"{self.temp.name}/results", video_root=f"{self.temp.name}/videos",
        )
        self.policy_service = PolicyAccessService(instance_manager=PolicyInstanceManager(ready_probe=lambda _instance: True))
        self.scheduler = create_scheduler_server(
            "127.0.0.1", 0, self.scheduler_service, token="scheduler-secret", result_store=self.result_store,
        )
        self.policy = create_policy_server("127.0.0.1", 0, self.policy_service, token="policy-secret")
        self.threads = []
        for server in (self.scheduler, self.policy):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.threads.append(thread)
        self.web = create_web_server(
            "127.0.0.1", 0,
            scheduler_url=f"http://127.0.0.1:{self.scheduler.server_port}",
            scheduler_token="scheduler-secret",
            policy_url=f"http://127.0.0.1:{self.policy.server_port}",
            policy_token="policy-secret",
        )
        web_thread = threading.Thread(target=self.web.serve_forever, daemon=True)
        web_thread.start()
        self.threads.append(web_thread)
        self.base = f"http://127.0.0.1:{self.web.server_port}"

    def tearDown(self):
        for server in (self.web, self.policy, self.scheduler):
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=2)
        self.policy_service.close()
        self.scheduler_service.close()
        self.temp.cleanup()

    def request(self, method, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request_headers = {"Content-Type": "application/json"} if body is not None else {}
        request_headers.update(headers or {})
        request = urllib.request.Request(
            self.base + path,
            data=data,
            method=method,
            headers=request_headers,
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else {}

    def test_dashboard_projection_works_with_legacy_scheduler_and_optional_gzip(self):
        data = {"batches": [{"batch_id": f"batch_{i}", "name": "test", "state": "running",
                             "item_counts": {"running": 1}, "items": [{"attempts": ["large"]}]}
                            for i in range(35)]}
        with patch("web.server._Handler._upstream", return_value=(200, data, None)):
            _, legacy = self.request("GET", "/api/batches?limit=50")
            self.assertEqual(legacy, data)
            url = "/api/batches?limit=500&summary=1"
            _, plain = self.request("GET", url, headers={"Accept-Encoding": "gzip;q=0, identity"})
            self.assertEqual(plain["batches"][0]["item_counts"], {"running": 1})
            self.assertNotIn("items", plain["batches"][0])
            request = urllib.request.Request(self.base + url, headers={"Accept-Encoding": "br, gzip"})
            with urllib.request.urlopen(request, timeout=3) as response:
                self.assertEqual(response.headers["Content-Encoding"], "gzip")
                self.assertEqual(response.headers["Vary"], "Accept-Encoding")
                raw = response.read()
                self.assertEqual(int(response.headers["Content-Length"]), len(raw))
                self.assertEqual(json.loads(gzip.decompress(raw)), plain)

    def test_browser_api_keeps_tokens_server_side_and_connects_policy_batch_flows(self):
        status, health = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        status, registered = self.request("POST", "/api/policies", {
            "policy_id": "thin-smoke",
            "policy_name": "Thin Smoke",
            "interface_name": "xpolicylab.robodojo",
            "interface_version": "v1",
            "entrypoint": "model:Model",
            "config_ref": "thin_smoke/deploy.yml",
        })
        self.assertEqual(status, 201)
        self.assertEqual(registered["scheduler"]["state"], "ready")
        status, repeated_registration = self.request("POST", "/api/policies", {
            "policy_id": "thin-smoke",
            "policy_name": "Thin Smoke",
            "interface_name": "xpolicylab.robodojo",
            "interface_version": "v1",
            "entrypoint": "model:Model",
            "config_ref": "thin_smoke/deploy.yml",
        })
        self.assertEqual(status, 201)
        self.assertTrue(repeated_registration["policy"]["already_registered"])

        status, policies = self.request("GET", "/api/policies")
        self.assertEqual(status, 200)
        self.assertEqual(policies["policies"][0]["policy_id"], "thin-smoke")
        self.assertTrue(policies["policies"][0]["access_registered"])

        status, batch = self.request("POST", "/api/batches", {
            "name": "web-api-smoke",
            "allocation_mode": "auto",
            "min_concurrency": 1,
            "max_concurrency": 2,
            "gpu_safety_reserve_mib": 8192,
            "task_plan": [{"task_name": "stack_blocks", "seed": 2, "repeat_count": 2}],
        })
        self.assertEqual(status, 201)
        batch_id = batch["batch_id"]
        self.assertEqual(len(batch["items"]), 2)
        self.assertIsNone(batch["policy_id"])
        self.assertTrue(all(item["policy_id"] is None for item in batch["items"]))
        with self.assertRaises(urllib.error.HTTPError) as missing_policy:
            self.request("POST", f"/api/batches/{batch_id}/start", {})
        self.assertEqual(missing_policy.exception.code, 409)

        status, started = self.request("POST", f"/api/batches/{batch_id}/start", {"policy_id": "thin-smoke"})
        self.assertEqual(status, 200)
        self.assertIn(started["state"], {"queued", "running"})
        self.assertEqual(started["policy_id"], "thin-smoke")
        self.assertTrue(all(item["policy_id"] == "thin-smoke" for item in started["items"]))
        with self.assertRaises(urllib.error.HTTPError) as changed_policy:
            self.request("POST", f"/api/batches/{batch_id}/start", {"policy_id": "another-policy"})
        self.assertEqual(changed_policy.exception.code, 409)
        status, run_status = self.request("GET", f"/api/batches/{batch_id}/status")
        self.assertEqual(status, 200)
        self.assertTrue(run_status["is_running"])
        status, listed = self.request("GET", "/api/batches?limit=10")
        self.assertEqual(status, 200)
        self.assertEqual(listed["batches"][0]["batch_id"], batch_id)
        status, detail = self.request("GET", f"/api/batches/{batch_id}")
        self.assertEqual(status, 200)
        self.assertEqual(detail["items"][0]["item_id"], batch["items"][0]["item_id"])

        status, stopped = self.request("POST", f"/api/batches/{batch_id}/stop", {})
        self.assertEqual(status, 200)
        self.assertIn(stopped["state"], {"stopping", "stopped"})

        with urllib.request.urlopen(self.base + "/", timeout=3) as response:
            self.assertEqual(response.status, 200)
            static_page = response.read()
        self.assertIn(b"/app.js", static_page)
        with urllib.request.urlopen(self.base + "/app.js", timeout=3) as response:
            javascript = response.read().decode("utf-8")
        self.assertNotIn("scheduler-secret", javascript)
        self.assertNotIn("policy-secret", javascript)

    def test_task_catalog_exposes_all_canonical_tasks(self):
        status, catalog = self.request("GET", "/api/tasks")
        self.assertEqual(status, 200)
        self.assertEqual(catalog["canonical_count"], 54)
        self.assertEqual(catalog["available_count"], 54)
        self.assertEqual(sum(map(len, catalog["groups"].values())), 54)
        self.assertNotIn("arrange_tableware_relations", catalog["layouts"])
        self.assertIn("stack_bowls", catalog["groups"]["generalization"])
        self.assertIn("stack_blocks_random", catalog["groups"]["generalization"])
        official = catalog["official_standard"]
        self.assertEqual(official["episode_count"], 6300)
        self.assertEqual(sum(item["repeat_count"] for item in official["task_plan"]), 6300)
        self.assertNotIn("arrange_tableware_relations", {item["task_name"] for item in official["task_plan"]})
        self.assertEqual(
            next(item["repeat_count"] for item in official["task_plan"]
                 if item["task_name"] == "stack_blocks" and item["seed"] == 0),
            25,
        )
        self.assertEqual(
            next(item["repeat_count"] for item in official["task_plan"]
                 if item["task_name"] == "cover_blocks" and item["seed"] == 0),
            50,
        )

    def test_independent_benchmark_task_catalog_is_versioned_and_ready_only(self):
        # Explicit mixed-ready fixture keeps draft filtering tested after all
        # production tasks have been released. Order also differs from task9.
        fixture = {"benchmark_id": "custom10", "benchmark_version": "0.1.0", "tasks": [
            {"task_id": "insert_slider_into_rail", "status": "ready", "group": "precision",
             "step_limit": 1200, "seeds": [0, 1, 2], "layouts": {str(seed): [0, 1, 2] for seed in range(3)}},
            {"task_id": "arrange_tableware_relations", "status": "ready", "group": "open",
             "step_limit": 800, "seeds": [0, 1, 2], "layouts": {str(seed): list(range(5)) for seed in range(3)}},
            {"task_id": "not_released", "status": "draft", "group": "open"}]}
        manifest = Path(self.temp.name) / "benchmark_fixture.json"
        manifest.write_text(json.dumps(fixture), encoding="utf-8")
        configured = patch.dict(os.environ, {"CONSOLE_BENCHMARK_MANIFESTS": str(manifest)})
        configured.start()
        self.addCleanup(configured.stop)
        status, registry = self.request("GET", "/api/benchmarks")
        self.assertEqual(status, 200)
        custom = next(row for row in registry["benchmarks"] if row["benchmark_id"] == "custom10")
        self.assertEqual((custom["benchmark_version"], custom["ready_task_count"], custom["draft_task_count"]),
                         ("0.1.0", 2, 1))
        status, catalog = self.request("GET", "/api/tasks?benchmark_id=custom10&benchmark_version=0.1.0")
        self.assertEqual(status, 200)
        self.assertEqual(catalog["groups"], {"open": ["arrange_tableware_relations"],
                                              "precision": ["insert_slider_into_rail"]})
        self.assertNotIn("official_standard", catalog)
        specs = {task["task_id"]: task for task in catalog["task_specs"]}
        self.assertEqual(set(specs), {"arrange_tableware_relations", "insert_slider_into_rail"})
        self.assertEqual(specs["arrange_tableware_relations"]["step_limit"], 800)
        self.assertEqual(specs["insert_slider_into_rail"]["step_limit"], 1200)
        self.assertEqual(catalog["layouts"]["arrange_tableware_relations"],
                         {str(seed): list(range(5)) for seed in range(3)})
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request("GET", "/api/tasks?benchmark_id=custom10&benchmark_version=unknown")
        self.assertEqual(error.exception.code, 400)

    def test_node_gateway_requires_scheduler_token_and_proxies_node_api(self):
        with self.assertRaises(urllib.error.HTTPError) as unauthorized:
            self.request("GET", "/_node/health")
        self.assertEqual(unauthorized.exception.code, 401)

        auth = {"Authorization": "Bearer scheduler-secret"}
        status, health = self.request("GET", "/_node/health", headers=auth)
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        status, registered = self.request("POST", "/_node/v1/nodes", {
            "node_id": "node-via-public-web",
            "state": "degraded",
            "resource_pools": [],
            "workstations": [],
            "metadata": {},
        }, headers=auth)
        self.assertEqual(status, 200)
        self.assertEqual(registered["node_id"], "node-via-public-web")
        status, node = self.request("GET", "/_node/v1/nodes/node-via-public-web", headers=auth)
        self.assertEqual(status, 200)
        self.assertEqual(node["node_id"], "node-via-public-web")

        with (
            patch.object(self.scheduler_service, "poll_commands", return_value=[]) as poll,
            patch("web.server.urlopen", wraps=urllib.request.urlopen) as upstream,
        ):
            status, response = self.request(
                "GET", "/_node/v1/nodes/node-via-public-web/commands?timeout_s=30", headers=auth,
            )
        self.assertEqual((status, response["commands"]), (200, []))
        poll.assert_called_once_with("node-via-public-web", 30)
        self.assertGreater(upstream.call_args.kwargs["timeout"], 30)

        self.result_store.create({
            "result_id": "run-via-web",
            "identity": {
                "batch_id": "batch-via-web", "item_id": "item-1",
                "execution_id": "exec-1", "simulation_run_id": "run-via-web",
            },
            "task_name": "stack_blocks", "policy_id": "robodojo", "seed": 0,
            "result": {"success": True},
        })
        upload = urllib.request.Request(
            self.base + "/_node/v1/results/batch-via-web/run-via-web/artifacts/report.json",
            data=b'{"ok": true}', method="PUT",
            headers={**auth, "Content-Type": "application/json", "X-Artifact-Kind": "result"},
        )
        with urllib.request.urlopen(upload, timeout=3) as response:
            artifact = json.loads(response.read())
        self.assertEqual(artifact["source_filename"], "report.json")

    def test_policy_catalog_api_returns_discovery_results(self):
        packages = [{"policy_id": "candidate", "available": True, "max_instances": 1}]
        with patch("web.server.discover_packages", return_value=packages) as discover:
            status, catalog = self.request("GET", "/api/policy-catalog?refresh=1")
        self.assertEqual(status, 200)
        self.assertEqual(catalog["packages"], [{"policy_id": "candidate", "available": True}])
        discover.assert_called_once_with(force=True)

    def test_workstation_pool_config_is_scheduler_backed_and_allows_live_resize(self):
        status, initial = self.request("GET", "/api/workstation-pool")
        self.assertEqual(status, 200)
        self.assertEqual(initial["configured"], 1)
        self.assertEqual(initial["occupied"], 0)

        status, updated = self.request("POST", "/api/workstation-pool", {"size": 4})
        self.assertEqual(status, 200)
        self.assertEqual(updated["configured"], 4)

        self.scheduler_service.register_node({
            "node_id": "node-pool", "resource_pools": [{
                "resource_pool_id": "node-pool-gpu-3", "gpu_id": "3",
                "memory_total_mib": 24576, "memory_free_mib": 20000,
            }],
            "workstations": [{
                "workstation_id": "node-pool-gpu-3-ws-01", "resource_pool_id": "node-pool-gpu-3",
                "state": "idle",
            }],
        })
        status, persisted = self.request("GET", "/api/workstation-pool")
        self.assertEqual(persisted["configured"], 4)
        self.assertEqual(persisted["registered"], 1)
        self.assertEqual([slot["status"] for slot in persisted["slots"]], ["idle"] * 4)
        self.assertTrue(persisted["slots"][0]["registered"])
        self.assertFalse(persisted["slots"][1]["registered"])
        self.scheduler_service.heartbeat("node-pool", {
            "resource_pools": [{"resource_pool_id": "node-pool-gpu-3", "memory_free_mib": 20000}],
            "workstations": [{"workstation_id": "node-pool-gpu-3-ws-01", "state": "running"}],
        })
        _status, occupied = self.request("GET", "/api/workstation-pool")
        self.assertEqual(occupied["occupied"], 1)
        self.assertEqual(occupied["slots"][0]["status"], "busy")
        self.assertEqual(occupied["slots"][1]["status"], "idle")
        self.scheduler_service.heartbeat("node-pool", {
            "resource_pools": [{"resource_pool_id": "node-pool-gpu-3", "memory_free_mib": 20000}],
            "workstations": [{"workstation_id": "node-pool-gpu-3-ws-01", "state": "error"}],
        })
        _status, failed = self.request("GET", "/api/workstation-pool")
        self.assertEqual(failed["slots"][0]["status"], "error")

        self.scheduler_service.register_policy("pool-policy", ready=True)
        batch = self.scheduler_service.create_batch({
            "policy_id": "pool-policy", "task_plan": [{"task_name": "stack_blocks", "seed": 1}],
        })
        self.scheduler_service.start_batch(batch["batch_id"])
        status, resized = self.request("POST", "/api/workstation-pool", {"size": 2})
        self.assertEqual(status, 200)
        self.assertEqual(resized["configured"], 2)
        self.assertEqual(self.scheduler_service.get_batch(batch["batch_id"])["batch_id"], batch["batch_id"])

    def test_workstation_pool_slots_include_their_scheduler_assignment_identity(self):
        self.scheduler_service.register_node({
            "node_id": "node-slot", "resource_pools": [{
                "resource_pool_id": "node-slot-gpu-3", "gpu_id": "3",
                "memory_total_mib": 24576, "memory_free_mib": 20000,
            }],
            "workstations": [{
                "workstation_id": "node-slot-gpu-3-ws-01", "resource_pool_id": "node-slot-gpu-3",
                "state": "idle",
            }],
        })
        self.scheduler_service.register_policy("slot-policy", ready=True)
        batch = self.scheduler_service.create_batch({
            "policy_id": "slot-policy", "max_concurrency": 1,
            "task_plan": [{"task_name": "stack_blocks", "seed": 2}],
        })
        self.scheduler_service.start_batch(batch["batch_id"])

        status, snapshot = self.request("GET", "/api/workstation-pool")
        self.assertEqual(status, 200)
        slot = snapshot["slots"][0]
        self.assertEqual(slot["workstation_id"], "node-slot-gpu-3-ws-01")
        self.assertEqual(slot["status"], "busy")
        self.assertEqual(slot["assignment"]["batch_id"], batch["batch_id"])
        self.assertEqual(slot["assignment"]["policy_id"], "slot-policy")

    def test_per_gpu_limits_reach_dispatch_and_keep_same_numbered_slots_separate(self):
        pool_ids = [f"sim-test-gpu-{gpu}" for gpu in range(4)]
        self.scheduler_service.register_node({
            "node_id": "sim-test",
            "resource_pools": [{"resource_pool_id": pool, "gpu_id": str(gpu),
                                "memory_total_mib": 24576, "memory_free_mib": 20000}
                               for gpu, pool in enumerate(pool_ids)],
            "workstations": [{"resource_pool_id": pool, "workstation_id": f"{pool}-ws-{index:02d}"}
                             for pool in pool_ids for index in range(1, 6)],
        })
        self.request("POST", "/api/workstation-pool", {"size": 3})
        for pool, size in zip(pool_ids, [1, 2, 5]):
            self.request("POST", "/api/workstation-pool", {"resource_pool_id": pool, "size": size})
        _, view = self.request("GET", "/api/workstation-pool")
        expected = dict(zip(pool_ids, [1, 2, 5, 3]))
        self.assertEqual(view["pool_sizes"], expected)
        self.assertEqual(view["total_configured"], 11)
        self.assertEqual(sum(slot["index"] == 1 for slot in view["slots"]), 4)
        self.assertEqual(len(view["slots"]), 11)
        self.scheduler_service.register_policy("test-policy")
        batch = self.scheduler_service.create_batch({
            "policy_id": "test-policy", "task_plan": [{"task_name": "stack_blocks", "repeat_count": 12}],
        })
        self.scheduler_service.start_batch(batch["batch_id"])
        starts = self.scheduler_service.poll_commands("sim-test", 0)
        self.assertEqual(len(starts), 11)
        for pool, size in expected.items():
            assigned = [c["payload"] for c in starts if c["payload"]["resource_pool_id"] == pool]
            self.assertEqual({p["workstation_id"] for p in assigned},
                             {f"{pool}-ws-{i:02d}" for i in range(1, size + 1)})
            self.assertEqual({p["target_wave_size"] for p in assigned}, {size})

        # New work obeys the lower target immediately. Commands in transit can finish
        # collecting their original wave before the node shrinks its physical slots.
        _, shrunk = self.request("POST", "/api/workstation-pool", {"resource_pool_id": pool_ids[2], "size": 2})
        self.assertEqual(shrunk["pool_sizes"][pool_ids[2]], 2)
        self.assertEqual(shrunk["occupied"], 11)
        config = self.scheduler_service.workstation_pool_config("sim-test")
        self.assertEqual(config["pool_sizes"][pool_ids[2]], 5)
        for command in starts:
            self.scheduler_service.node_event("sim-test", {
                "event_type": "command_accepted", "event_id": f"ack-{command['command_id']}",
                "command_id": command["command_id"], "execution_id": command["payload"]["execution_id"],
            })
        config = self.scheduler_service.workstation_pool_config("sim-test")
        self.assertEqual(config["pool_sizes"], dict(zip(pool_ids, [1, 2, 2])))
        _, restored = self.request("POST", "/api/workstation-pool", {"resource_pool_id": pool_ids[1], "size": None})
        self.assertEqual(restored["pool_sizes"], dict(zip(pool_ids, [1, 3, 2, 3])))
        self.assertNotIn(pool_ids[1], restored["overridden_pools"])

    def test_saved_gpu_profile_switches_globally_on_start_and_keeps_inflight_work(self):
        pools = ["sim-test-gpu-0", "sim-test-gpu-1"]
        self.scheduler_service.register_node({
            "node_id": "sim-test",
            "resource_pools": [{"resource_pool_id": pool, "gpu_id": pool, "memory_total_mib": 24576,
                                "memory_free_mib": 20000} for pool in pools],
            "workstations": [{"resource_pool_id": pool, "workstation_id": f"{pool}-ws-01"} for pool in pools],
        })
        self.scheduler_service.register_policy("test-policy")
        drafts = []
        for disabled, name in enumerate(("用卡1", "用卡0")):
            if disabled:
                self.request("POST", "/api/workstation-pool", {"resource_pool_id": pools[0], "size": None})
            self.request("POST", "/api/workstation-pool", {"resource_pool_id": pools[disabled], "size": 0})
            _, saved = self.request("POST", "/api/workstation-pool/profiles", {"name": name})
            self.assertIn(name, saved["profiles"])
            _, draft = self.request("POST", "/api/batches", {
                "task_plan": [{"task_name": "stack_blocks"}], "workstation_profile_name": name,
            })
            self.assertEqual(draft["workstation_profile"]["overrides"], {pools[disabled]: 0})
            drafts.append(draft["batch_id"])
        # Overwriting a name later must not change a draft's saved selection.
        self.request("POST", "/api/workstation-pool/profiles", {"name": "用卡1"})
        _, before = self.request("GET", "/api/workstation-pool")
        self.assertEqual(before["pool_sizes"], {pools[0]: 1, pools[1]: 0})
        self.scheduler_service.start_batch(drafts[0], "test-policy")
        self.assertEqual(self.scheduler_service.workstation_pool()["pool_sizes"], {pools[0]: 0, pools[1]: 1})
        self.scheduler_service.start_batch(drafts[1], "test-policy")
        self.scheduler_service.start_batch(drafts[0])  # Replayed request after another batch changed the profile.
        _, after = self.request("GET", "/api/workstation-pool")
        self.assertEqual(after["active_profile"], "用卡0")
        self.assertEqual(after["pool_sizes"], before["pool_sizes"])
        self.assertEqual(after["occupied"], 2)
        commands = self.scheduler_service.poll_commands("sim-test", 0)
        self.assertEqual({cmd["payload"]["batch_id"]: cmd["payload"]["resource_pool_id"] for cmd in commands},
                         {drafts[0]: pools[1], drafts[1]: pools[0]})

    def test_clear_records_requires_confirmation_and_removes_batch_and_result_records(self):
        self.scheduler_service.register_policy("cleanup-policy")
        batch = self.scheduler_service.create_batch({
            "policy_id": "cleanup-policy", "task_plan": [{"task_name": "stack_blocks", "seed": 1}],
        })
        result_dir = self.result_store.root / batch["batch_id"] / "results" / "sim-old"
        result_dir.mkdir(parents=True)
        (result_dir / "manifest.json").write_text("{}", encoding="utf-8")

        status, cleared = self.request("POST", "/api/records/clear", {"confirm": True})

        self.assertEqual(status, 200)
        self.assertEqual(cleared["cleared"]["batches"], 1)
        self.assertEqual(cleared["cleared"]["result_directories"], 1)
        self.assertEqual(self.scheduler_service.list_batches(), [])
        self.assertFalse(result_dir.exists())
        self.assertEqual(self.scheduler_service.list_policies()[0]["policy_id"], "cleanup-policy")

    def test_clear_records_rejects_active_batches(self):
        self.scheduler_service.register_policy("active-policy")
        batch = self.scheduler_service.create_batch({
            "policy_id": "active-policy", "task_plan": [{"task_name": "stack_blocks", "seed": 1}],
        })
        self.scheduler_service.start_batch(batch["batch_id"])

        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request("POST", "/api/records/clear", {"confirm": True})
        self.assertEqual(error.exception.code, 409)

    def test_live_episode_before_result_registration(self):
        root = Path(self.temp.name)
        directory = root / "agents" / "episode"
        camera = directory / "steps" / "0000" / "cam_head.png"
        camera.parent.mkdir(parents=True)
        camera.write_bytes(b"first frame")
        item = {"batch_id": "batch-live", "item_id": "item-live", "execution_id": "exec-live",
                "simulation_run_id": "sim-live", "task_name": "stack_bowls", "layout_id": 2, "seed": 0, "state": "running"}
        (directory / "batch_runtime.json").write_text(json.dumps(item))
        (directory / "prompt.txt").write_text("stack bowls")
        (directory / "openai_events.jsonl").write_text(json.dumps({"type": "assistant", "tool_calls": ["python"]}) + "\n")
        steps = directory / "calls.live.jsonl"
        call = {"index": 0, "cell": 1, "stateful": True, "tool": "move_pose"}
        steps.write_text(json.dumps(dict(call, phase="start")) + "\n")
        self.web.result_store = ResultStore(root / "published", agent_results_root=root / "agents")
        url = "/api/batches/batch-live/live-progress/sim-live"
        with patch.object(self.scheduler_service, "get_batch", return_value={"batch_id": "batch-live", "items": [item]}):
            _, live = self.request("GET", url)
            self.assertFalse(live["registered"])
            self.assertEqual([e["type"] for e in live["replay"]["events"]], ["user", "function_call"])
            self.assertEqual(live["frames"][0]["observation_step"], 0)
            with urllib.request.urlopen(self.base + live["frames"][0]["images"]["cam_head"]) as frame:
                self.assertEqual(frame.read(), b"first frame")
            _, same = self.request("GET", url + "?since=" + live["revision"])
            self.assertNotIn("replay", same)
            final = directory / "steps/0001/final/cam_head.png"
            final.parent.mkdir(parents=True)
            final.write_bytes(b"next frame")
            with steps.open("a") as stream:
                stream.write(json.dumps(dict(call, phase="end", ok=True)) + "\n")
            _, latest = self.request("GET", url + "?since=" + live["revision"])
            self.assertEqual(len(latest["frames"]), 2)
            primitive, = latest["replay"]["events"][1]["steps"]
            self.assertEqual(primitive["phase"], "end")
            self.assertEqual(primitive["observation_images"][0]["src"], latest["frames"][1]["images"]["cam_head"])
            with self.assertRaises(urllib.error.HTTPError):
                self.request("GET", url + "/images/steps/%2e%2e/batch_runtime.json")

    def test_episode_api_proxies_real_result_replay_and_video_ranges(self):
        status, directories = self.request("GET", "/api/agent-result-directories")
        self.assertEqual(status, 200)
        self.assertEqual(directories["directories"], [])
        identity = {
            "batch_id": "batch-episode", "item_id": "item-episode",
            "execution_id": "exec-episode", "simulation_run_id": "sim-episode",
            "workstation_id": "node-gpu-2-ws-01", "gpu_id": "2",
        }
        registered = self.result_store.create({
            "identity": identity, "result_id": "sim-episode", "task_name": "stack_blocks",
            "policy_id": "roboskylar", "seed": 3,
            "result": {"success": True, "status": "complete", "environment_success": True},
        })
        messages = json.dumps([
            {"role": "user", "content": [{"type": "text", "text": "stack blocks"}]},
            {"role": "assistant", "reasoning_content": "pick then place", "tool_calls": [
                {"id": "call-episode", "function": {"name": "python", "arguments": "{\"code\": \"robo.pick()\"}"}},
            ]},
            {"role": "tool", "content": "{\"stdout\": \"grasped\", \"cell\": 1}"},
        ]).encode()
        self.result_store.put_artifact("batch-episode", "sim-episode", "messages.json", BytesIO(messages), len(messages),
                                       kind="other", content_type="application/json")
        video = b"0123456789"
        self.result_store.put_artifact("batch-episode", "sim-episode", "front.mp4", BytesIO(video), len(video),
                                       kind="video", content_type="video/mp4", camera="head")

        status, catalog = self.request("GET", "/api/results?limit=10")
        self.assertEqual(status, 200)
        self.assertEqual(catalog["count"], 1)
        status, detail = self.request("GET", "/api/results/batch-episode/sim-episode")
        self.assertEqual(status, 200)
        self.assertEqual(detail["result_id"], registered["result_id"])
        status, replay = self.request("GET", "/api/results/batch-episode/sim-episode/replay")
        self.assertEqual(status, 200)
        self.assertTrue(replay["available"])
        self.assertEqual(replay["events"][1]["code"], "robo.pick()")
        status, frames = self.request("GET", "/api/results/batch-episode/sim-episode/frames/1")
        self.assertEqual(status, 200)
        self.assertEqual(frames["frames"], [])
        request = urllib.request.Request(self.base + "/api/results/batch-episode/sim-episode/artifacts/front.mp4",
                                         headers={"Range": "bytes=2-5"})
        with urllib.request.urlopen(request, timeout=3) as response:
            self.assertEqual(response.status, 206)
            self.assertEqual(response.headers["Content-Range"], "bytes 2-5/10")
            self.assertEqual(response.read(), b"2345")

    def test_history_records_and_separate_video_storage_work_through_browser_api(self):
        from pathlib import Path
        from result_store.history import HistoryCatalog

        root = Path(self.temp.name) / 'history'
        videos = Path(self.temp.name) / 'videos'
        record_id = 'stack_blocks_l0_s3-1795433605'
        directory = root / 'batch-history' / 'results' / record_id
        directory.mkdir(parents=True)
        (directory / 'result.json').write_text(json.dumps({'task': 'stack_blocks', 'environment_success': True}))
        (directory / 'batch_runtime.json').write_text(json.dumps({'simulation_run_id': 'sim-history'}))
        video_dir = videos / 'generalization' / 'stack_blocks' / 'sim-history'
        video_dir.mkdir(parents=True)
        (video_dir / 'head.mp4').write_bytes(b'0123456789')
        (video_dir / 'manifest.json').write_text(json.dumps({
            'simulation_run_id': 'sim-history', 'batch_id': 'batch-history',
            'videos': [{'filename': 'head.mp4'}],
        }))
        self.result_store.history = HistoryCatalog(root, videos)
        _, catalog = self.request('GET', '/api/results')
        self.assertEqual(catalog['count'], 1)
        _, row = self.request('GET', f'/api/results/batch-history/{record_id}')
        self.assertEqual(row['seed'], 3)
        self.assertTrue(row['result']['success'])
        video = next(a for a in row['artifacts'] if a['kind'] == 'video')
        request = urllib.request.Request(
            self.base + f'/api/results/batch-history/{record_id}/artifacts/' + video['filename'],
            headers={'Range': 'bytes=2-5'},
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            self.assertEqual(response.status, 206)
            self.assertEqual(response.read(), b'2345')
        _, replay = self.request('GET', f'/api/results/batch-history/{record_id}/replay')
        self.assertFalse(replay['available'])
        self.assertFalse((directory / 'manifest.json').exists())

    def test_delete_result_removes_artifacts_but_keeps_batch_item(self):
        self.scheduler_service.register_policy("delete-policy")
        batch = self.scheduler_service.create_batch({
            "policy_id": "delete-policy", "task_plan": [{"task_name": "stack_blocks", "seed": 2}],
        })
        item_id = batch["items"][0]["item_id"]
        result = self.result_store.create({
            "identity": {"batch_id": batch["batch_id"], "item_id": item_id,
                         "execution_id": "exec-delete", "simulation_run_id": "sim-delete"},
            "result_id": "sim-delete", "task_name": "stack_blocks", "policy_id": "delete-policy",
            "seed": 4, "result": {"success": True},
        })
        result_dir = self.result_store.root / batch["batch_id"] / "results" / result["result_id"]

        status, deleted = self.request("DELETE", f"/api/results/{batch['batch_id']}/sim-delete")

        self.assertEqual(status, 200)
        self.assertEqual(deleted["status"], "deleted")
        self.assertFalse(result_dir.exists())
        self.assertEqual(self.scheduler_service.get_batch(batch["batch_id"])["items"][0]["item_id"], item_id)

    def test_delete_legacy_result_removes_its_record_and_run_video(self):
        from pathlib import Path
        from result_store.history import HistoryCatalog

        root = Path(self.temp.name) / "legacy-history"
        videos = Path(self.temp.name) / "legacy-videos"
        batch_id = "batch-legacy"
        result_id = "stack_blocks_l0_s8-1795433605"
        result_dir = root / batch_id / "results" / result_id
        result_dir.mkdir(parents=True)
        (result_dir / "result.json").write_text(json.dumps({"task": "stack_blocks", "success": True}))
        (result_dir / "batch_runtime.json").write_text(json.dumps({"simulation_run_id": "sim-legacy"}))
        video_dir = videos / "generalization" / "stack_blocks" / "sim-legacy"
        video_dir.mkdir(parents=True)
        (video_dir / "head.mp4").write_bytes(b"video")
        (video_dir / "manifest.json").write_text(json.dumps({
            "simulation_run_id": "sim-legacy", "batch_id": batch_id,
            "videos": [{"filename": "head.mp4"}],
        }))
        self.result_store.history = HistoryCatalog(root, videos)

        status, deleted = self.request("DELETE", f"/api/results/{batch_id}/{result_id}")

        self.assertEqual(status, 200)
        self.assertEqual(deleted["status"], "deleted")
        self.assertFalse(result_dir.exists())
        self.assertFalse(video_dir.exists())
        self.assertEqual(self.result_store.list_all()["count"], 0)

    def test_delete_batch_removes_files_and_rejects_active_batch_without_deleting(self):
        self.scheduler_service.register_policy("delete-policy")
        batch = self.scheduler_service.create_batch({
            "policy_id": "delete-policy", "task_plan": [{"task_name": "stack_blocks", "seed": 2}],
        })
        result_dir = self.result_store.root / batch["batch_id"] / "results" / "sim-delete-batch"
        result_dir.mkdir(parents=True)
        (result_dir / "manifest.json").write_text("{}", encoding="utf-8")

        status, deleted = self.request("DELETE", f"/api/batches/{batch['batch_id']}")
        self.assertEqual(status, 200)
        self.assertEqual(deleted["status"], "deleted")
        self.assertFalse(result_dir.exists())
        self.assertNotIn(batch["batch_id"], {row["batch_id"] for row in self.scheduler_service.list_batches()})

        active = self.scheduler_service.create_batch({
            "policy_id": "delete-policy", "task_plan": [{"task_name": "stack_blocks", "seed": 2}],
        })
        active_dir = self.result_store.root / active["batch_id"] / "results" / "sim-keep"
        active_dir.mkdir(parents=True)
        (active_dir / "manifest.json").write_text("{}", encoding="utf-8")
        self.scheduler_service.start_batch(active["batch_id"])
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request("DELETE", f"/api/batches/{active['batch_id']}")
        self.assertEqual(error.exception.code, 409)
        self.assertTrue(active_dir.exists())

    def test_restart_batch_can_overwrite_or_preserve_existing_results(self):
        self.scheduler_service.register_policy("restart-policy", ready=True)

        def create_finished_batch(batch_name, result_id):
            batch = self.scheduler_service.create_batch({
                "name": batch_name,
                "policy_id": "restart-policy",
                "task_plan": [{"task_name": "stack_blocks", "seed": 1}],
            })
            with self.scheduler_service._db:
                self.scheduler_service._db.execute(
                    "UPDATE batches SET state='completed' WHERE batch_id=?", (batch["batch_id"],),
                )
            self.result_store.create({
                "identity": {"batch_id": batch["batch_id"], "item_id": batch["items"][0]["item_id"],
                             "execution_id": f"exec-{result_id}", "simulation_run_id": result_id},
                "result_id": result_id,
                "task_name": "stack_blocks",
                "policy_id": "restart-policy",
                "seed": 1,
                "result": {"success": True},
            })
            return batch, self.result_store.root / batch["batch_id"] / "results" / result_id

        overwritten, overwritten_dir = create_finished_batch("overwrite", "sim-overwrite")
        with patch("web.server._Handler._prepare_batch_policy", return_value=True):
            status, restarted = self.request(
                "POST", f"/api/batches/{overwritten['batch_id']}/restart", {"overwrite_existing": True},
            )
        self.assertEqual(status, 200)
        self.assertEqual(restarted["state"], "queued")
        self.assertFalse(overwritten_dir.exists())
        self.assertEqual(self.result_store.list_batch(overwritten["batch_id"])["count"], 0)

        preserved, preserved_dir = create_finished_batch("preserve", "sim-preserve")
        with patch("web.server._Handler._prepare_batch_policy", return_value=True):
            status, restarted = self.request(
                "POST", f"/api/batches/{preserved['batch_id']}/restart", {"overwrite_existing": False},
            )
        self.assertEqual(status, 200)
        self.assertEqual(restarted["state"], "queued")
        self.assertTrue(preserved_dir.exists())
        self.assertEqual(self.result_store.list_batch(preserved["batch_id"])["count"], 1)

    def test_restart_batch_overwrite_rejects_active_batch_without_deleting_results(self):
        self.scheduler_service.register_policy("restart-policy", ready=True)
        batch = self.scheduler_service.create_batch({
            "policy_id": "restart-policy", "task_plan": [{"task_name": "stack_blocks", "seed": 0}],
        })
        self.scheduler_service.start_batch(batch["batch_id"])
        result_dir = self.result_store.root / batch["batch_id"] / "results" / "sim-active"
        result_dir.mkdir(parents=True)
        (result_dir / "manifest.json").write_text("{}", encoding="utf-8")

        with patch("web.server._Handler._prepare_batch_policy", return_value=True):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request("POST", f"/api/batches/{batch['batch_id']}/restart", {"overwrite_existing": True})

        self.assertEqual(error.exception.code, 409)
        self.assertTrue(result_dir.exists())

    def test_restart_batch_rejects_non_boolean_overwrite_option(self):
        self.scheduler_service.register_policy("restart-policy", ready=True)
        batch = self.scheduler_service.create_batch({
            "policy_id": "restart-policy", "task_plan": [{"task_name": "stack_blocks", "seed": 0}],
        })
        with patch("web.server._Handler._prepare_batch_policy", return_value=True):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request("POST", f"/api/batches/{batch['batch_id']}/restart", {"overwrite_existing": "yes"})

        self.assertEqual(error.exception.code, 400)

    def test_policy_listing_recovers_access_registration_lost_after_restart(self):
        self.scheduler_service.register_policy("roboskylar", ready=True)
        package = {
            "policy_id": "roboskylar",
            "policy_name": "roboskylar",
            "entrypoint": "model:Model",
            "interface_name": "xpolicylab.robodojo",
            "interface_version": "v1",
            "available": True,
        }
        with patch("web.server.discover_packages", return_value=[package]):
            status, policies = self.request("GET", "/api/policies")

        self.assertEqual(status, 200)
        self.assertEqual(len(policies["policies"]), 1)
        self.assertEqual(policies["policies"][0]["scheduler_state"], "ready")
        self.assertTrue(policies["policies"][0]["access_registered"])

        status, batch = self.request("POST", "/api/batches", {
            "name": "recovered-policy",
            "policy_id": "roboskylar",
            "allocation_mode": "auto",
            "min_concurrency": 1,
            "max_concurrency": 1,
            "gpu_safety_reserve_mib": 8192,
            "task_plan": [{"task_name": "stack_blocks", "seed": 1, "repeat_count": 1}],
        })
        self.assertEqual(status, 201)
        self.assertEqual(batch["policy_id"], "roboskylar")

    def test_policy_listing_ignores_reported_instance_capacity(self):
        self.policy_service.register_policy(PolicyDefinition(
            policy_id="thin-smoke", policy_name="Thin Smoke", entrypoint="model:Model",
        ))
        with patch.object(self.policy_service, "max_instances_per_gpu", return_value=1):
            status, _ = self.request("GET", "/api/policies")

        self.assertEqual(status, 200)
        row = self.scheduler_service._db.execute(
            "SELECT max_instances_per_gpu FROM policies WHERE policy_id='thin-smoke'",
        ).fetchone()
        self.assertEqual(row[0], 30)

    def test_batch_does_not_store_legacy_concurrency_fields(self):
        self.scheduler_service.register_policy("roboskylar", ready=True)
        with patch("web.server._Handler._recover_policy_access", return_value=(True, None)), patch(
            "web.server._Handler._sync_policy_ready", return_value=(True, None),
        ), patch(
            "web.server.discover_packages", return_value=[],
        ):
            status, batch = self.request("POST", "/api/batches", {
                "policy_id": "roboskylar", "min_concurrency": 1, "max_concurrency": 8,
                "task_plan": [{"task_name": "stack_blocks", "seed": 1, "repeat_count": 8}],
            })
        self.assertEqual(status, 201)
        self.assertNotIn("max_concurrency", batch)
        self.assertNotIn("min_concurrency", batch)
        self.assertEqual(len(batch["items"]), 8)
        stored = self.scheduler_service._db.execute(
            "SELECT config_json FROM batches WHERE batch_id=?", (batch["batch_id"],),
        ).fetchone()
        self.assertNotIn("max_concurrency", json.loads(stored[0]))
        self.assertNotIn("min_concurrency", json.loads(stored[0]))


class PolicyListingFailureTests(unittest.TestCase):
    """Do not amplify a scheduler outage through a read-only status refresh."""

    def handler(self, responses):
        from web.server import _Handler
        handler = object.__new__(_Handler)
        handler._upstream = Mock(side_effect=responses)
        handler._json = Mock()
        return handler

    def test_unavailable_scheduler_does_not_trigger_policy_sync_writes(self):
        handler = self.handler([
            (0, None, "timed out"),
            (200, {"policies": [{"policy": {"policy_id": name}}
                                for name in ("SlimAgent", "GCWM_1.5")]}, None),
        ])
        handler._list_policies()
        self.assertEqual(handler._upstream.call_count, 2)
        self.assertTrue(all(call.args[1] == "GET" for call in handler._upstream.call_args_list))
        status, payload = handler._json.call_args.args
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["policies"]), 2)
        self.assertEqual(payload["upstream_status"]["scheduler"], 0)

    def test_ready_policies_are_not_rewritten_during_refresh(self):
        access = (200, {"policies": [{"policy": {"policy_id": "SlimAgent"}}]}, None)
        handler = self.handler([
            (200, {"policies": [{"policy_id": "SlimAgent", "state": "ready"}]}, None),
            access, access,
        ])
        handler._list_policies()
        self.assertEqual(handler._upstream.call_count, 3)
        self.assertTrue(all(call.args[1] == "GET" for call in handler._upstream.call_args_list))
        self.assertEqual(handler._json.call_args.args[1]["policies"][0]["scheduler_state"], "ready")

    def test_policy_sync_stops_at_first_failure(self):
        access = (200, {"policies": [{"policy": {"policy_id": name}}
                                     for name in ("SlimAgent", "GCWM_1.5", "robodojo")]}, None)
        handler = self.handler([
            (200, {"policies": []}, None), access, access,
            (0, None, "timed out"),
        ])
        handler._list_policies()
        writes = [call for call in handler._upstream.call_args_list if call.args[1] == "POST"]
        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0].args[3]["policy_id"], "SlimAgent")
        self.assertEqual(len(handler._json.call_args.args[1]["policies"]), 3)


if __name__ == "__main__":
    unittest.main()
