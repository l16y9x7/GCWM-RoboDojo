"""Canonical RoboDojo task groups exposed by the control plane."""

from __future__ import annotations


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

TASK_NAMES = frozenset(task for group in TASK_GROUPS.values() for task in group)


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


def task_catalog() -> dict[str, list[str]]:
    return {group: list(tasks) for group, tasks in TASK_GROUPS.items()}
