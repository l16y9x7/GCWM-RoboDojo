"""Use the console's result layout when available, without requiring its extension."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any


def allocate_result_directory(root: Path, runtime: dict[str, Any], **kwargs: Any) -> Path:
    """Delegate storage labels to the host, or allocate an opaque episode directory.

    Official XPolicyLab installations need not contain our console's result-path
    helper. Only that missing module is optional; failures within an installed
    helper must propagate rather than silently changing the storage layout.
    """
    try:
        from XPolicyLab.utils.result_paths import allocate_result_directory as allocate
    except ModuleNotFoundError as exc:
        if exc.name not in {"XPolicyLab.utils", "XPolicyLab.utils.result_paths"}:
            raise
    else:
        return allocate(root, runtime, **kwargs)

    result_root = Path(root).resolve()
    result_root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="episode-", dir=result_root))
    runtime.update(result_layout_version=1, result_relative_dir=directory.name)
    if kwargs.get("layout") is not None:
        runtime.setdefault("layout_id", kwargs["layout"])
    if kwargs.get("seed") is not None:
        runtime.setdefault("eval_seed", kwargs["seed"])
    return directory
