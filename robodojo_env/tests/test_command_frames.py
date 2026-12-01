import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

from src.eval_client.command_run import record_step_frames, write_history


class StepFrameTests(TestCase):
    def test_slots_keep_their_own_observations_and_run_ids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            layout = root / "stack_blocks_1.json"
            layout.write_text("{}")
            manifest = root / "wave.json"
            manifest.write_text(json.dumps({"items":[{"simulation_run_id":"a"},{"simulation_run_id":"b"}]}))
            obs = Mock()
            obs.get_obs.side_effect = lambda env_idx_list: {i:{"camera":str(i)} for i in env_idx_list}
            seeds = SimpleNamespace(explicit_files={(0,1):layout,(1,1):layout}, eval_seed_for_slot=lambda slot:slot)
            env = SimpleNamespace(save_dir=tmp, obs_manager=obs, seed_manager=seeds, run_id="wave",
                task_name="stack_blocks", config_name="arx_x5", env_seeds=[1,1],
                take_action_cnt=[1,1], command_histories=[[10],[20]])
            def capture(env, slot, command):
                return dict(command=command, physics_step=10+slot, objects={}, robots=[slot])
            with patch("src.eval_client.command_state.capture", capture), \
                    patch("src.eval_client.command_run.camera_images", lambda obs:obs), \
                    patch.dict("os.environ", ROBODOJO_WAVE_MANIFEST_PATH=str(manifest)):
                for slot in (1,0):
                    record_step_frames(env, [slot])
                for slot in (1,0):
                    write_history(env, slot, slot)
                    with ZipFile(root/f"episode_{slot:07d}_frames.zip") as frames:
                        frame=json.loads(frames.read("1.json"))
                        self.assertEqual((frame["slot"],frame["physics_step"],frame["images"]["camera"]),
                                         (slot,10+slot,str(slot)))
                        self.assertEqual(json.loads(frames.read("identity.json"))["simulation_run_id"],("a","b")[slot])
            self.assertFalse(list(root.glob("*.part")))
