"""Explicit registry; unimplemented custom tasks cannot silently fall back."""
import importlib
from pathlib import Path

from custom_benchmark.tasks.catalog import TASK_IDS
TASKS = {"arrange_tableware_relations", *TASK_IDS}


def load_task_class(task_name):
    if task_name not in TASKS:
        raise ValueError(f"Task is not implemented in custom10 0.1.0: {task_name}")
    if task_name in TASK_IDS:
        from .tasks.procedural import ProceduralTask
        return task_name, ProceduralTask
    module = importlib.import_module(f"task.CustomBenchmark.tasks.{task_name}")
    return task_name, getattr(module, task_name)


def task_config_path(config_dir, task_name):
    if task_name not in TASKS:
        raise ValueError(f"Unknown custom task: {task_name}")
    return Path(config_dir) / f"{task_name}.yml"
