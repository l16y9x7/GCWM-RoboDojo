"""Check reproducibility and collision-free starting poses without Isaac."""
import importlib.util
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tableware_layouts", ROOT/"scripts/prepare_tableware_layouts.py")
layout_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout_module)


def metadata(extents):
    import itertools
    return {"geometry": {"aligned_bbox": {"vertices": [list(v) for v in itertools.product(*[(-e/2, e/2) for e in extents])]}}, "physics": {"mass": 0.05}}


class TablewareLayoutTests(unittest.TestCase):
    def setUp(self):
        self.reference = {
            "Table": {"default": "material_0122", "default_pos": [0, -0.05, 0.74], "scale": [1.4, 1.1, 0.05]},
            "Room": {"default": "Simple_Room_nolight"},
            "Geometry": {"camera_stand": [{"category_idx": 0, "label": "camera_stand", "usd_path": "/old/absolute.usd"}], "unrelated": [{}]},
            "Rigid": {"old_task_object": [{}]},
        }
        self.metadata = dict(plate=metadata([.13, .13, .036]), cup=metadata([.072, .072, .072]),
                             fork=metadata([.028, .22, .021]), spoon=metadata([.057, .172, .030]))

    def test_determinism_and_source_fixture_isolation(self):
        original = json.dumps(self.reference, sort_keys=True)
        a = layout_module.build_layout(self.reference, self.metadata, 0, 0)
        self.assertEqual(a, layout_module.build_layout(self.reference, self.metadata, 0, 0))
        self.assertNotEqual(a["Rigid"], layout_module.build_layout(self.reference, self.metadata, 1, 0)["Rigid"])
        self.assertEqual(original, json.dumps(self.reference, sort_keys=True))
        self.assertEqual(set(a["Geometry"]), {"camera_stand"})
        self.assertNotIn("usd_path", a["Geometry"]["camera_stand"][0])
        self.assertNotIn("old_task_object", a["Rigid"])

    def test_all_seeds_start_separated_supported_and_unsolved(self):
        for seed in (0, 1, 2):
            for index in range(5):
                layout = layout_module.build_layout(self.reference, self.metadata, seed, index)
                rows = {row["label"]: row for group in layout["Rigid"].values() for row in group}
                bounds = []
                for label, row in rows.items():
                    quat = row["default_ori"]
                    self.assertAlmostEqual(sum(x*x for x in quat), 1)
                    yaw = 2*math.atan2(quat[3], quat[0])
                    box = layout_module.world_bounds(self.metadata[label]["geometry"]["aligned_bbox"]["vertices"], row["default_pos"], yaw)
                    self.assertAlmostEqual(box[0][2], .767)
                    self.assertTrue(all(layout_module.xy_separated(box, prev) for prev in bounds))
                    self.assertTrue(row["physics"]["contact_report"])
                    bounds.append(box)
                self.assertGreater(rows["fork"]["default_pos"][0], rows["plate"]["default_pos"][0])
                self.assertLess(rows["spoon"]["default_pos"][0], rows["plate"]["default_pos"][0])
                self.assertLess(rows["cup"]["default_pos"][1], rows["plate"]["default_pos"][1])

    def test_rejects_impossible_layout_instead_of_writing_overlaps(self):
        self.metadata["fork"] = metadata([2, 2, .02])
        with self.assertRaises(ValueError):
            layout_module.build_layout(self.reference, self.metadata, 0, 0)


if __name__ == "__main__":
    unittest.main()
