from collections.abc import Iterable, Mapping
from copy import deepcopy
import os
from pathlib import Path
import re
from typing import Any, Dict, List

from env.global_configs import ASSETS_PATH, BENCHMARK
from utils.load_file import *


class SeedManager:
    def __init__(self, config: Mapping[str, Any]):
        self.config: Mapping[str, Any] = config
        self.num_envs: int = int(self.config["num_envs"])

        # config fields used for directory layout
        self.task_name: str = str(self.config["task_name"])
        self.config_name: str = str(self.config["config_name"])

        self.st_idx: int
        self.ed_idx: int
        self.type: str

        self._current_batch_seeds: List[int] | None = None

    def init_eval(
        self,
        completed_layout_ids: Iterable[int] | None = None,
        abandoned_layout_ids: Iterable[int] | None = None,
    ):
        self.eval_seed = self.config.get("seed", 0)
        self.station_eval_seeds: list[int] | None = None
        self.explicit_files: dict[tuple[int, int], Path] = {}
        matching_files = self._layout_files(self.eval_seed)
        self.seed_info = {}
        for idx, file_path in enumerate(matching_files):
            self.seed_info[idx] = {"scene_layout": str(file_path)}

        all_layout_ids = list(range(len(matching_files)))
        excluded = set(int(s) for s in (completed_layout_ids or [])) | set(int(s) for s in (abandoned_layout_ids or []))
        if excluded:
            self.seed_list: List[int] = [s for s in all_layout_ids if s not in excluded]
            print(
                f"[SeedManager] init_eval resume filter: excluded={len(excluded)} "
                f"remaining={len(self.seed_list)}/{len(all_layout_ids)}"
            )
        else:
            self.seed_list = all_layout_ids
        self.st_idx = 0
        self.ed_idx = len(self.seed_list)

        self.type = "eval"
        self.idx = 0
        self._current_batch_seeds = None

    def _layout_files(self, eval_seed: int) -> list[Path]:
        directory = Path(ASSETS_PATH, "Eval_Layout", BENCHMARK, self.config_name, str(eval_seed))
        pattern = re.compile(rf"{re.escape(self.task_name)}_\d+\.json")
        return sorted((p for p in directory.iterdir() if pattern.fullmatch(p.name) and p.is_file()),
                      key=lambda p: int(p.stem.rsplit("_", 1)[1]))

    def select_layouts(self, layout_ids: list[int], eval_seeds: list[int] | None = None) -> None:
        """Bind each slot to its asset directory, keeping native per-layout reset seeds."""
        seeds = [self.eval_seed] * len(layout_ids) if eval_seeds is None else eval_seeds
        if len(seeds) != len(layout_ids) or len(seeds) != self.num_envs:
            raise ValueError("Expected one evaluation seed and layout per workstation")
        files = {}
        indexed_seeds = set()
        for seed, layout in zip(seeds, layout_ids):
            if type(seed) is not int or seed < 0 or type(layout) is not int or layout < 0:
                raise ValueError(f"Invalid evaluation seed or layout: {(seed, layout)}")
            if seed not in indexed_seeds:
                for path in self._layout_files(seed):
                    key = (seed, int(path.stem.rsplit("_", 1)[1]))
                    if key in files:
                        raise ValueError(f"Ambiguous layout for {self.task_name}: {key}")
                    files[key] = path
                indexed_seeds.add(seed)
            if (seed, layout) not in files:
                raise ValueError(f"Unknown layout {layout} for {self.task_name}, eval seed {seed}")
        self.station_eval_seeds = list(seeds)
        self.explicit_files = files
        self.seed_list = list(layout_ids)
        self.idx = self.st_idx = 0
        self.ed_idx = len(layout_ids)

    def get_seeds(self, max_count: int | None = None) -> List[int] | None:
        """Return a list of seeds for the next `reset()` call.

        Returns None when enough episodes have been successfully collected.
        """

        if self.idx >= self.ed_idx:
            return None
        if max_count is not None:
            batch_size = min(self.num_envs, max(0, int(max_count)))
            if batch_size == 0:
                return None
            batch = self.seed_list[self.idx : min(self.idx + batch_size, self.ed_idx)]
            self.idx += len(batch)
            self._current_batch_seeds = batch
            return batch
        if self.idx + self.num_envs > self.ed_idx:
            batch = self.seed_list[self.idx : self.ed_idx]
            result = deepcopy(batch)
            for _ in range(self.num_envs - len(result)):
                batch.append(self.seed_list[self.ed_idx - 1])  # pad with last seed if not enough remaining
        else:
            batch = self.seed_list[self.idx : self.idx + self.num_envs]
        self.idx += self.num_envs
        self._current_batch_seeds = batch
        return batch

    def eval_seed_for_slot(self, env_idx: int) -> int:
        return self.eval_seed if self.station_eval_seeds is None else self.station_eval_seeds[env_idx]

    def get_seed_scene_info(self, seed: int, env_idx: int = 0) -> Dict[str, Any]:
        if self.station_eval_seeds is not None:
            return load_json(self.explicit_files[self.eval_seed_for_slot(env_idx), seed])
        seed_info = self.seed_info.get(seed)
        if seed_info is None:
            raise ValueError(f"Seed {seed} not found in seed list.")
        file_path = seed_info.get("scene_layout")
        if file_path is None or not os.path.exists(file_path):
            raise ValueError(f"Scene layout file not found for seed {seed} at expected path {file_path}.")
        data = load_json(file_path)
        return data

    def eval_step(self):
        self._current_batch_seeds = None
