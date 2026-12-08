"""Canonical RoboDojo task groups exposed by the control plane."""

from __future__ import annotations

import ast
import json
import logging
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _resident_config():
    path = Path(__file__).resolve().parents[2] / "robodojo_env/task/RoboDojo/config/_task.yml"
    try:
        import yaml

        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (ImportError, OSError) as exc:
        # A standalone console may lack the simulator checkout. Avoid mixing
        # unknown profiles, but still allow parallel layouts of the same task.
        logging.getLogger(__name__).warning(
            "Cannot load resident task profiles (%s). Grouping by task name.", exc
        )
        return None


def resident_profile(task_name: str) -> tuple:
    """Match WorkerInbox.profile for the initial group sharing an Isaac world."""
    config = _resident_config()
    if config is None:
        return (task_name,)
    settings = {**config["common"], **config["tasks"].get(task_name, {})}
    # Per-station collision and stabilization settings can differ at creation.
    # The worker's scene routing still decides whether an existing slot is reusable.
    return tuple(settings.get(key) for key in (
        "robot_config", "camera_config", "scene_config", "render_interval",
    ))


TASK_GROUPS: dict[str, tuple[str, ...]] = {
    "generalization": (
        "stack_bowls", "push_T", "pack_objects_into_box", "fold_clothes", "hang_mugs",
        "sweep_blocks", "pour_liquid_into_cup", "make_toast", "arrange_largest_number",
        "sort_nesting_dolls_by_size", "store_laptop_and_headphones", "stack_blocks",
        "arrange_largest_number_random", "pour_liquid_into_cup_random", "hang_mugs_random",
        "push_T_random", "fold_clothes_random", "make_toast_random", "stack_blocks_random",
        "store_laptop_and_headphones_random", "pack_objects_into_box_random", "sweep_blocks_random",
        "stack_bowls_random", "sort_nesting_dolls_by_size_random",
    ),
    "memory": (
        "cover_blocks", "match_and_pick_from_conveyor", "swap_blocks", "swap_T",
        "press_by_number", "imitate_sorting_sequence",
    ),
    "precision": (
        "fasten_screws", "plug_in_charger", "insert_tubes", "pour_balls_into_vase",
        "play_Xylophone", "deposit_coin", "insert_key", "build_tower",
    ),
    "long-horizon": (
        "fill_pen_holder", "classify_objects", "put_bottles_into_dustbin",
        "play_tic_tac_toe", "fill_egg_holder", "organize_table", "make_kong",
        "play_stacking_toy",
    ),
    "open": (
        "align_blocks", "general_pickup", "solve_equation", "stack_blocks_by_language",
        "classify_objects_by_language", "pick_from_conveyor_by_image",
        "store_tools_in_toolbox", "pour_by_language",
    ),
}

# Independent tasks are registered through benchmark_registry JSON manifests.
# These aliases remain the legacy RoboDojo catalog for existing callers.
ALL_TASK_GROUPS = TASK_GROUPS
OFFICIAL_TASK_NAMES = frozenset(task for group in TASK_GROUPS.values() for task in group)
TASK_NAMES = OFFICIAL_TASK_NAMES


@lru_cache(maxsize=256)
def configured_step_limit(task_name: str) -> int | None:
    """Fallback for older nodes. Read the task without importing Isaac on the scheduler."""
    if task_name not in TASK_NAMES:
        return None
    path = Path(__file__).resolve().parents[2] / "robodojo_env/task/RoboDojo/tasks" / f"{task_name}.py"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, SyntaxError):
        return None
    limits = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Attribute) and t.attr == "step_lim"
                      and isinstance(t.value, ast.Name) and t.value.id == "self" for t in node.targets)]
    if len(limits) == 1 and isinstance(limits[0], ast.Constant):
        limit = limits[0].value
        if type(limit) is int and limit > 0:
            return limit
    return None


def official_standard_plan() -> list[dict[str, int | str]]:
    """Expand the official benchmark into explicit task, seed, and repeat rows."""
    plan: list[dict[str, int | str]] = []
    for group, tasks in TASK_GROUPS.items():
        if group == "generalization":
            continue
        for task in tasks:
            plan.extend({"task_name": task, "seed": seed, "repeat_count": 50} for seed in range(3))
    for task in TASK_GROUPS["generalization"]:
        for seed in range(3):
            plan.append({"task_name": task, "seed": seed, "repeat_count": 25})
    return plan


def official_standard_episode_count() -> int:
    return sum(int(item["repeat_count"]) for item in official_standard_plan())


def agent_evaluation_plan(seed: int = 0) -> list[dict]:
    """Select the first available layouts for a single Agent Track seed."""
    if type(seed) is not int or seed not in (0, 1, 2):
        raise ValueError("评测 Seed 必须为 0、1 或 2")
    path = Path(__file__).resolve().parents[1] / "web/layout_catalog.json"
    catalog = json.loads(path.read_text(encoding="utf-8"))
    plan = []
    for group, tasks in TASK_GROUPS.items():
        if group == "open":
            continue
        count = 25 if group == "generalization" else 50
        for task in tasks:
            layouts = sorted(set(catalog.get(task, {}).get(str(seed), [])))
            if len(layouts) < count:
                raise ValueError(f"{task} 的 Seed {seed} 只有 {len(layouts)} 个布局，需要 {count} 个")
            plan.extend({"task_name": task, "seed": seed, "layout_id": layout, "repeat_count": 1}
                        for layout in layouts[:count])
    return plan


def task_catalog() -> dict[str, list[str]]:
    return {group: list(tasks) for group, tasks in ALL_TASK_GROUPS.items()}
