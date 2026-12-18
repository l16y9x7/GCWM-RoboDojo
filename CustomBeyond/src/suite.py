"""Independent tabletop experiments. All objects are parametric solids."""

import json
from dataclasses import dataclass
from math import cos, radians, sin


@dataclass
class SceneSpec:
    task_id: str
    objects: dict
    instruction: str
    metadata: dict
    step_limit: int


def validate_spec(spec):
    json.dumps(spec.objects, allow_nan=False)
    for label, obj in spec.objects.items():
        if not label.isidentifier() or not obj["parts"] or obj["mass"] <= 0:
            raise ValueError(label)
        for part in obj["parts"]:
            if min(part["size"]) <= 0:
                raise ValueError(label)
    return spec


SUITE = "custom_beyond"
VERSION = "1.0.0"
# All distances are in metres, relative to the centre of the tabletop.
TASKS = {
    "gate_puck": (11, "绕障推盘", 800),
    "hook_rescue": (12, "低棚钩取", 1100),
    "tandem_ferry": (13, "双臂运载", 1200),
    "split_batch": (14, "定量分装颗粒", 1600),
    "bridge_load": (15, "架桥承重", 1100),
    "flip_dispatch": (16, "翻面识别归档", 1400),
    "orbit_pick": (17, "旋转工作台取件", 950),
    "drawer_return": (18, "开屉取物复位", 1200),
    "balance_probe": (21, "天平辨重", 1600),
    "late_signal": (22, "中途改签", 1100),
}
TASK_IDS = tuple(TASKS)
I = [1.0, 0.0, 0.0, 0.0]
B = (0.045, 0.29, 0.75)
C = (0.055, 0.62, 0.62)
R = (0.9, 0.105, 0.06)
O = (1.0, 0.38, 0.045)
Y = (0.98, 0.71, 0.07)
G = (0.065, 0.62, 0.26)
N = (0.10, 0.135, 0.20)
W = (0.84, 0.85, 0.82)
V = (0.49, 0.19, 0.73)


def yaw(deg):
    a = radians(deg) / 2
    return [cos(a), 0.0, 0.0, sin(a)]


def box(w, d, h, x=0.0, y=0.0, z=0.0, color=W, solid=True):
    return dict(type="box", size=[w / 2, d / 2, h / 2], pos=[x, y, z], color=color, solid=solid)


def disc(r, h, x=0.0, y=0.0, z=0.0, color=W, solid=True):
    return dict(type="cylinder", size=[r, h / 2], pos=[x, y, z], color=color, solid=solid)


def body(at, parts, mass=0.08, fixed=False, q=None, **options):
    return dict(
        position=list(at), parts=parts, quaternion=q or I, mass=mass, dynamic=not fixed, **options
    )


def tray(w, d, h, color, wall=0.008, floor=0.008):
    return (
        [box(w, d, floor, z=floor / 2, color=color)]
        + [box(w, wall, h, 0, s * (d - wall) / 2, floor + h / 2, color) for s in (-1, 1)]
        + [box(wall, d - 2 * wall, h, s * (w - wall) / 2, 0, floor + h / 2, color) for s in (-1, 1)]
    )


def pad(x, y, w, d, color=G):
    return body((x, y, 0.0006), [box(w, d, 0.0008, color=color, solid=False)], fixed=True)


HIDDEN = {"flip_dispatch": "red_index", "balance_probe": "heavy", "late_signal": "side"}


def build_task(task_id, seed=0, layout_id=0, variant=0):
    if task_id not in TASKS or any(
        type(i) is not int or i not in (0, 1, 2) for i in (seed, layout_id)
    ):
        raise ValueError((task_id, seed, layout_id))
    # Change handedness, goal and range; layout 2 is reserved for transfer.
    k = layout_id
    s = 1 if (seed + k) % 2 == 0 else -1
    dx, dy = (seed - 1) * 0.023, (k - 1) * 0.018
    if type(variant) is not int or variant not in ((0, 1) if task_id in HIDDEN else (0,)):
        raise ValueError("No such hidden variant")
    m = dict(seed=seed, layout=k, sign=s, variant=variant)
    obj = {}
    if task_id == "gate_puck":
        gate = s * (0.108 + 0.016 * k)
        target = [0.245 * s, -0.075 + dy]
        m.update(gate=gate, target=target, radius=0.031)
        obj["puck"] = body(
            (-0.238 * s, -0.072 + dy, 0.015),
            [disc(0.031, 0.026, color=O), disc(0.015, 0.001, z=0.0132, color=Y, solid=False)],
        )
        obj["island"] = body((0, 0, 0.024), [box(0.086, 0.096, 0.048, color=N)], fixed=True)
        obj["post"] = body((0, gate + s * 0.068, 0.035), [disc(0.022, 0.07, color=B)], fixed=True)
        obj["goal"] = pad(*target, 0.142, 0.136)
        obj["stripe"] = pad(0, gate, 0.022, 0.082, B)
        text = (
            "Push the orange puck flat on the table through the blue stripe between the black "
            "island and blue post, then fully onto the green rectangle. Do not pick it up."
        )
    elif task_id == "hook_rescue":
        y = 0.145 + dy
        m.update(tunnel_y=y, exit_y=y - 0.105, target=[dx, -0.192])
        # Low tunnel with an open front; the side lane fits the flat hook head.
        obj["hood"] = body(
            (dx, y, 0),
            [
                box(0.296, 0.21, 0.012, z=0.056, color=B),
                box(0.296, 0.01, 0.05, y=0.10, z=0.025, color=N),
                *[box(0.012, 0.20, 0.05, i * 0.142, 0, 0.025, N) for i in (-1, 1)],
                box(0.10, 0.006, 0.014, x=s * 0.026, y=-0.106, z=0.056, color=Y, solid=False),
            ],
            fixed=True,
        )
        obj["cargo"] = body((dx + s * 0.026, y + 0.012, 0.016), [box(0.044, 0.046, 0.03, color=O)])
        obj["hook"] = body(
            (-0.284 * s, -0.088, 0.010),
            [
                box(0.016, 0.30, 0.016, color=C),
                box(0.082, 0.016, 0.016, s * 0.049, 0.142, 0, Y),
                box(0.028, 0.093, 0.033, 0, -0.099, 0.0245, N),
            ],
            mass=0.09,
        )
        obj["goal"] = pad(dx, -0.192, 0.19, 0.135)
        text = (
            "Use the teal L-hook to pull the orange block out from under the blue canopy. "
            "The yellow stripe marks its lane. Keep the block on the table until clear, "
            "then park it on green. Put the hook down."
        )
    elif task_id == "tandem_ferry":
        start, end = -0.177 + dy, 0.171 + dy
        w, d = 0.31, 0.146
        m.update(target=[dx, end], start=start, tray_size=[w, d])
        obj["litter"] = body(
            (dx, start, 0.002),
            tray(w, d, 0.027, B)
            + [box(0.024, 0.086, 0.05, i * 0.167, 0, 0.032, Y) for i in (-1, 1)],
            mass=0.19,
        )
        for i in range(2 + k):
            obj["load_" + str(i)] = body(
                (dx + (i - (1 + k) / 2) * 0.053, start, 0.030),
                [disc(0.017, 0.035, color=[O, C, V, G][i])],
                mass=0.05,
            )
        obj["sill"] = body((0, 0, 0.014), [box(0.52, 0.024, 0.028, color=N)], fixed=True)
        obj["goal"] = pad(dx, end, 0.446, 0.212)
        text = (
            "Use both arms to lift the blue tray by the yellow handles. Carry all cylinders "
            "over the black threshold without dropping them. Land the tray inside green and release."
        )
    elif task_id == "split_batch":
        n = (8, 10, 12)[k]
        count = (3, 4, 5)[seed]
        origin = [dx, -0.157]
        m.update(n=n, quota=count, origin=origin)
        obj["jug"] = body(
            (*origin, 0.002),
            tray(0.122, 0.104, 0.084, W)
            + [
                box(0.05, 0.027, 0.02, s * 0.086, 0, 0.079, N),
                box(0.022, 0.027, 0.077, s * 0.120, 0, 0.050, N),
                box(0.05, 0.027, 0.02, s * 0.086, 0, 0.022, N),
            ],
            mass=0.15,
        )
        for i in range(n):
            obj["grain_%02d" % i] = body(
                (dx + (i % 4 - 1.5) * 0.023, origin[1] + (i // 4 - 1) * 0.024, 0.022),
                [disc(0.0095, 0.019, color=Y if i % 2 else O)],
                mass=0.008,
            )
        for i, (name, col) in enumerate([("blue", B), ("green", G)]):
            obj[name] = body(
                ((-1 if i == 0 else 1) * 0.159, 0.132 + dy, 0),
                tray(0.208, 0.196, 0.050, col),
                fixed=True,
            )
        text = (
            f"Pour {count} of the {n} pellets from the white jug into blue and the other "
            f"{n - count} into green. Do not pick pellets individually or spill. Set the empty jug upright."
        )
    elif task_id == "bridge_load":
        gap = 0.184 + 0.024 * k
        m.update(gap=gap, center=[dx, 0.12 + dy])
        for sign, name in [(-1, "left"), (1, "right")]:
            obj[name] = body(
                (dx + sign * gap / 2, 0.12 + dy, 0.045),
                [box(0.06, 0.084, 0.09, color=B)],
                fixed=True,
            )
        obj["bridge"] = body(
            (dx, -0.14, 0.015),
            [
                box(0.328, 0.074, 0.026, color=W),
                box(0.065, 0.067, 0.001, z=0.0134, color=G, solid=False),
            ],
            mass=0.17,
            q=yaw(s * (8 + 10 * k)),
        )
        obj["weight"] = body(
            (0.271 * s, -0.068, 0.029), [box(0.044, 0.044, 0.054, color=O)], mass=0.12
        )
        text = (
            "Span both blue piers with the white beam. Place the orange weight upright on "
            "its green center mark. The beam must rest on both piers simultaneously. Release everything."
        )
    elif task_id == "flip_dispatch":
        m.update(red_index=int(s < 0) ^ variant)
        for i in range(2):
            x = (2 * i - 1) * 0.13 + dx
            col = R if i == m["red_index"] else B
            obj[f"tile_{i}"] = body(
                (x, -0.119 + dy, 0.018),
                [
                    box(0.073, 0.055, 0.032, color=W),
                    disc(0.022, 0.001, z=-0.0163, color=col, solid=False),
                    box(0.048, 0.008, 0.001, z=0.0163, color=N, solid=False),
                ],
                q=yaw((i * 2 - 1) * (13 * k + seed * 3)),
            )
        for name, col, sign in [("red", R, -1), ("blue", B, 1)]:
            obj[name] = body(
                (sign * (0.17 + dx), 0.166, 0), tray(0.172, 0.157, 0.023, col), fixed=True
            )
        text = (
            "Inspect the underside of each white tile. Deliver each tile with its colored dot "
            "facing UP in the matching red or blue tray. Both black stripes must end face down."
        )
    else:
        from advanced import build_extra

        text = build_extra(task_id, seed, k, s, dx, dy, obj, m)
    return validate_spec(
        SceneSpec(
            task_id,
            obj,
            text + " Finish with both grippers open and objects still.",
            m,
            step_limit=TASKS[task_id][2],
        )
    )
