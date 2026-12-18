"""The console encodes a hidden branch as a distinct integer layout for the same seed."""

from __future__ import annotations

import json
from pathlib import Path

from suite import HIDDEN, SUITE, TASKS, VERSION, build_task

ROOT = Path(__file__).resolve().parents[1]

# A label is for operators. Only SceneSpec.instruction is sent to a policy.
DETAILS = {
    "gate_puck": ("beyond-contact", "沿桌面绕开障碍，让推盘经过蓝色通道并完全进入绿区。"),
    "hook_rescue": ("beyond-contact", "使用 L 形钩把货物从低棚中拉出来，再停入绿区。"),
    "tandem_ferry": ("beyond-contact", "两臂同时提起带载托盘越过门槛，保持载荷不掉落。"),
    "split_batch": ("beyond-contact", "按指定数量倒出两份颗粒，避免洒落。"),
    "bridge_load": ("beyond-sequence", "在双桥墩上搭桥，并把重物稳定放在板的中心。"),
    "orbit_pick": ("beyond-sequence", "从转盘上抓走指定物件，让其余物体继续随盘转动。"),
    "drawer_return": ("beyond-sequence", "拉开抽屉、取出货物交付并关好空屉。"),
    "flip_dispatch": ("beyond-information", "翻转白片，观察背面颜色后按色分拣。"),
    "balance_probe": ("beyond-information", "用天平辨别两件包裹的轻重，只交付重件。"),
    "late_signal": ("beyond-information", "让包裹停稳完成扫码，再根据亮起的信号灯投递。"),
}


def case(task, seed, public_layout):
    """Decode a console layout without adding a task, seed or branch to the observation."""
    width = 2 if task in HIDDEN else 1
    if type(public_layout) is not int or public_layout not in range(3 * width):
        raise ValueError("Unsupported CustomBeyond layout")
    layout, variant = divmod(public_layout, width)
    return build_task(task, seed, layout, variant)


def manifest():
    tasks = []
    for name, (number, label, limit) in TASKS.items():
        group, description = DETAILS[name]
        width = 2 if name in HIDDEN else 1
        ids = list(range(3 * width))
        tasks.append(
            dict(
                task_id=name,
                number=number,
                name=label,
                group=group,
                description=description,
                status="ready",
                step_limit=limit,
                seeds=[0, 1, 2],
                layouts={str(s): ids for s in range(3)},
                layout_sets=dict(development=ids[: 2 * width], transfer=ids[2 * width :]),
                paired=width == 2,
                resident_profile=["isolated-x5", name],
            )
        )
    return dict(
        schema_version=1,
        benchmark_id=SUITE,
        benchmark_version=VERSION,
        name="CustomBeyond · 双 X5 进阶",
        tasks=tasks,
    )


if __name__ == "__main__":
    (ROOT / "manifest.json").write_text(
        json.dumps(manifest(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
