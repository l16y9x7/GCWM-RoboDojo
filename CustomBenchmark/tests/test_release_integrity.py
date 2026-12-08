"""Host-only release checks: every advertised variant needs declared assets."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from custom_benchmark.services.release_integrity import verify_release


class ReleaseIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.assets = self.root / "assets/releases/custom10-v0.1.0/Assets"
        self.dependencies = self.root / "runtime/dependencies/custom10-v0.1.0"
        self.catalog = {"benchmark_id": "custom10", "benchmark_version": "0.1.0", "tasks": [{
            "task_id": "probe_task", "status": "ready", "seeds": [0, 1, 2],
            "layouts": {str(seed): [0, 1, 2] for seed in range(3)},
            "environment_config": "arx_x5", "step_limit": 100,
        }]}
        catalog_patch = patch("custom_benchmark.services.release_integrity.load_manifest", return_value=self.catalog)
        catalog_patch.start()
        self.addCleanup(catalog_patch.stop)
        for relative in (
            "Robots/x5/ARX.usd", "Robots/x5/robot_config.yml",
            "Object/CustomBenchmark/Rigid/plate/00002/object.usdz",
            "Object/CustomBenchmark/Rigid/cup/00006/object.usdz",
            "Object/CustomBenchmark/Rigid/tableware_fork/00000/object.usd",
            "Object/CustomBenchmark/Rigid/tableware_spoon/00000/object.usd",
            "Object/CustomBenchmark/Geometry/camera_stand/00000/object.usd", "Sensor/Camera/realsense.usd",
        ):
            self.write(self.assets / relative, b"base")
        for seed in range(3):
            for layout in range(3):
                self.write(self.layout_path(seed, layout), json.dumps({"Rigid": {
                    "probe_object": [{"category_idx": seed * 3 + layout}]
                }}).encode())
                for name in ("object.usd", "metadata.json", "description.json"):
                    self.write(self.object_dir(seed, layout) / name, b"data")
        self.write(self.dependencies / "extensions/urdf/config/extension.toml", b"extension")
        self.write(self.dependencies / "material_cache/cache.bin", b"material")
        self.write_manifest(self.dependencies, self.dependencies / "dependency_manifest.json")
        self.refresh_manifest()

    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def layout_path(self, seed, layout):
        return self.assets / "Eval_Layout/CustomBenchmark/arx_x5" / str(seed) / f"probe_task_{layout}.json"

    def object_dir(self, seed, layout):
        return self.assets / "Object/CustomBenchmark/Rigid/probe_object" / f"{seed * 3 + layout:05d}"

    def write_manifest(self, root, path, excluded=()):
        files = []
        for source in sorted(root.rglob("*")):
            if not source.is_file() or source == path or source in excluded:
                continue
            data = source.read_bytes()
            files.append({"path": source.relative_to(self.root).as_posix(), "bytes": len(data),
                          "sha256": hashlib.sha256(data).hexdigest()})
        path.write_text(json.dumps({"benchmark_id": "custom10", "benchmark_version": "0.1.0", "files": files}), encoding="utf-8")

    def refresh_manifest(self, excluded=()):
        self.write_manifest(self.assets, self.assets.parent / "asset_manifest.json", excluded)

    def verify(self, previous=None):
        return verify_release(self.assets, self.dependencies, previous)

    def test_all_nine_advertised_variants_and_cache_pass(self):
        signature = self.verify()
        self.assertEqual(signature, self.verify(signature))

    def test_missing_layout_in_any_advertised_variant_is_rejected(self):
        for seed in range(3):
            for layout in range(3):
                with self.subTest(seed=seed, layout=layout):
                    self.refresh_manifest(excluded={self.layout_path(seed, layout)})
                    with self.assertRaisesRegex(ValueError, "required asset or saved layout"):
                        self.verify()

    def test_undeclared_object_file_in_any_variant_is_rejected(self):
        for seed in range(3):
            for layout in range(3):
                for name in ("object.usd", "metadata.json", "description.json"):
                    with self.subTest(seed=seed, layout=layout, name=name):
                        self.refresh_manifest(excluded={self.object_dir(seed, layout) / name})
                        with self.assertRaisesRegex(ValueError, "required asset or saved layout"):
                            self.verify()

    def test_missing_declared_object_is_rejected_before_hash_cache(self):
        signature = self.verify()
        (self.object_dir(2, 2) / "metadata.json").unlink()
        with self.assertRaises((OSError, ValueError)):
            self.verify(signature)

    def test_cached_release_detects_changed_task_assets(self):
        signature = self.verify()
        (self.object_dir(2, 2) / "object.usd").write_bytes(b"tampered geometry")
        with self.assertRaisesRegex(ValueError, "different size"):
            self.verify(signature)

    def test_sha256_is_checked_for_new_object_and_layout_files(self):
        for path in (self.object_dir(1, 2) / "description.json", self.layout_path(1, 2)):
            with self.subTest(path=path):
                manifest = self.assets.parent / "asset_manifest.json"
                document = json.loads(manifest.read_text())
                entry = next(row for row in document["files"] if row["path"] == path.relative_to(self.root).as_posix())
                entry["sha256"] = "0" * 64
                manifest.write_text(json.dumps(document))
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    self.verify()
                self.refresh_manifest()

    def test_usdz_preference_cannot_bypass_manifest(self):
        path = self.object_dir(0, 0) / "object.usdz"
        self.write(path, b"preferred compressed asset")
        with self.assertRaisesRegex(ValueError, "object.usdz"):
            self.verify()
        self.refresh_manifest()
        self.verify()
        (self.object_dir(0, 0) / "object.usd").unlink()
        self.refresh_manifest()
        self.verify()

    def test_new_ready_variant_is_rechecked_with_previous_signature(self):
        signature = self.verify()
        self.catalog["tasks"][0]["layouts"]["2"].append(3)
        with self.assertRaisesRegex(ValueError, "probe_task_3.json"):
            self.verify(signature)

    def test_draft_tasks_do_not_require_assets(self):
        self.catalog["tasks"].append({"task_id": "not_released", "status": "draft"})
        self.verify()

    def add_legacy_tableware(self):
        self.catalog["tasks"].append({"task_id": "arrange_tableware_relations", "status": "ready",
            "seeds": [0], "layouts": {"0": [0]}, "step_limit": 800})
        rows={"plate": [{"category_idx": 2}], "cup": [{"category_idx": 6}],
              "tableware_fork": [{"category_idx": 0}], "tableware_spoon": [{"category_idx": 0}]}
        layout=self.assets / "Eval_Layout/CustomBenchmark/arx_x5/0/arrange_tableware_relations_0.json"
        self.write(layout,json.dumps({"Rigid":rows}).encode())
        for category,objects in rows.items():
            directory=self.assets / "Object/CustomBenchmark/Rigid" / category / f"{objects[0]['category_idx']:05d}"
            self.write(directory / "metadata.json",b"meta")
            if category.startswith("tableware_"):
                self.write(directory / "description.json",b"desc")
        self.refresh_manifest()

    def test_only_legacy_plate_and_cup_descriptions_can_be_absent(self):
        self.add_legacy_tableware()
        self.verify()
        description=self.assets / "Object/CustomBenchmark/Rigid/tableware_fork/00000/description.json"
        description.unlink()
        self.refresh_manifest()
        with self.assertRaisesRegex(ValueError,"description.json"):
            self.verify()

    def test_present_legacy_descriptions_still_require_inventory_and_hash(self):
        self.add_legacy_tableware()
        for category,index in (("plate",2),("cup",6)):
            with self.subTest(category=category):
                description=self.assets / "Object/CustomBenchmark/Rigid" / category / f"{index:05d}" / "description.json"
                self.write(description,b"desc")
                self.refresh_manifest(excluded={description})
                with self.assertRaisesRegex(ValueError,"description.json"):
                    self.verify()
                self.refresh_manifest()
                self.verify()
                description.write_bytes(b"evil")
                with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
                    self.verify()
                description.unlink()
                self.refresh_manifest()

    def test_legacy_objects_in_a_new_task_do_not_get_description_exception(self):
        self.add_legacy_tableware()
        self.layout_path(0,0).write_text(json.dumps({"Rigid":{"plate":[{"category_idx":2}]}}))
        self.refresh_manifest()
        with self.assertRaisesRegex(ValueError,"plate.*description.json"):
            self.verify()

    def test_category_paths_and_object_indices_are_validated(self):
        path = self.layout_path(0, 0)
        bad_rows = [(category, 0) for category in ("../escape", "/absolute", "a/b", "a\\b", "C:escape", "..")]
        bad_rows += [("probe_object", index) for index in (-1, True, "0", None)]
        for category, index in bad_rows:
            with self.subTest(category=category, index=index):
                path.write_text(json.dumps({"Rigid": {category: [{"category_idx": index}]}}))
                self.refresh_manifest()
                with self.assertRaises(ValueError):
                    self.verify()

    def test_empty_rigid_layout_is_not_ready(self):
        self.layout_path(0, 0).write_text('{"Rigid": {}}')
        self.refresh_manifest()
        with self.assertRaisesRegex(ValueError, "no Rigid objects"):
            self.verify()

    def test_catalog_path_components_and_indices_are_validated(self):
        original = copy.deepcopy(self.catalog["tasks"][0])
        for field, value in (("task_id", "../outside"), ("environment_config", "../outside"),
                             ("seeds", [True]), ("layouts", {"0": [-1], "1": [0], "2": [0]})):
            with self.subTest(field=field):
                self.catalog["tasks"][0] = {**original, field: value}
                with self.assertRaises(ValueError):
                    self.verify()

    def test_release_manifest_paths_reject_cross_platform_escape(self):
        path = self.assets.parent / "asset_manifest.json"
        original = json.loads(path.read_text())
        for bad in ("../escape", "/outside", "C:/outside", "C:outside", "assets\\..\\outside"):
            with self.subTest(path=bad):
                document = copy.deepcopy(original)
                document["files"][0]["path"] = bad
                path.write_text(json.dumps(document))
                with self.assertRaisesRegex(ValueError, "Unsafe release manifest path"):
                    self.verify()


if __name__ == "__main__":
    unittest.main()
