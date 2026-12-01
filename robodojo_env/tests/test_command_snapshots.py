import unittest

from src.eval_client.command_snapshot import snapshot_modes
from src.eval_client.command_restore import translated_instances


class CommandSnapshotsTests(unittest.TestCase):
    def setUp(self):
        self.prefix = dict(schema="action-prefix-v1", task="stack_blocks", seed=0, layout=1,
                           layout_sha256="a" * 64, actions=[{}], action_step=1,
                           command=dict(cell=1, start_step=0, end_step=1))
        self.state = {**self.prefix, "schema": "post-command-v1", "robots": [{}],
                      "physics_step": 10, "objects": {"block_2_7": {"kind": "Rigid"}}}
        self.state.pop("actions")

    def test_replay_requires_full_prefix_and_safe_configuration(self):
        self.assertEqual(snapshot_modes(self.prefix), ["replay"])
        for update in ({"actions": []}, {"action_step": 0}, {"config_name": "../outside"}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                snapshot_modes({**self.prefix, **update})

    def test_modes_distinguish_legacy_snapshot_capabilities(self):
        self.assertEqual(snapshot_modes(self.state), ["physical"])
        for obj in ({"kind": "Garment"}, {"kind": "Fluid"}):
            self.assertEqual(snapshot_modes({**self.state, "objects": {"asset": obj}}), [])

    def test_duplicates_require_consistent_translation_across_whole_layout(self):
        live = {name: ("Rigid", None) for name in ("toy_2_0", "toy_2_1", "pen_0_2")}
        saved = {name: {"kind": "Rigid"} for name in ("toy_2_12", "toy_2_13", "pen_0_14")}
        self.assertEqual(translated_instances(live, saved)["toy_2_1"], "toy_2_13")
        saved["pen_0_17"] = saved.pop("pen_0_14")
        self.assertEqual(translated_instances(live, saved), {})
