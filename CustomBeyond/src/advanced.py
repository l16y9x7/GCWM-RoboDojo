"""Mechanisms and interventions that require the episode's physical history."""

from math import cos, pi, sin

from suite import B, C, G, N, O, R, V, W, Y, body, box, disc, tray


def build_extra(task_id, seed, k, s, dx, dy, obj, m):
    if task_id == "orbit_pick":
        speed = s * (14 + 6 * k)
        m.update(speed=speed, axis=[dx, 0.105])
        obj["rotor"] = body(
            (dx, 0.105, 0.023),
            [
                disc(0.167, 0.024, color=N),
                disc(0.028, 0.005, z=0.0145, color=W),
                box(0.08, 0.009, 0.001, x=0.087, z=0.0122, color=C, solid=False),
            ],
            mass=0.45,
            joint=dict(kind="spin", speed=speed),
            driven=True,
        )
        for i, color in enumerate([O, B, V, G][: 3 + (k == 2)]):
            a = 2 * pi * i / (3 + (k == 2)) + 0.6 * seed + 0.25 * k
            obj["piece_" + str(i)] = body(
                (dx + 0.109 * cos(a), 0.105 + 0.109 * sin(a), 0.066),
                [disc(0.021, 0.058, color=color)],
            )
        obj["bin"] = body((dx, -0.182, 0), tray(0.185, 0.130, 0.028, C), fixed=True)
        return (
            "Pick the orange cylinder from the turning platform and place it in the teal tray. "
            "Leave all other cylinders on the moving platform. Track motion in simulation time."
        )
    if task_id == "drawer_return":
        y = 0.154 + dy
        m.update(center=[dx, y], travel=0.202, target=[s * 0.261, -0.145])
        obj["shell"] = body(
            (dx, y, 0),
            [
                box(0.274, 0.211, 0.012, z=0.134, color=N),
                box(0.274, 0.012, 0.128, y=0.104, z=0.064, color=N),
                *[box(0.012, 0.206, 0.128, i * 0.131, 0, 0.064, B) for i in (-1, 1)],
            ],
            fixed=True,
        )
        obj["drawer"] = body(
            (dx, y, 0.01),
            tray(0.237, 0.177, 0.047, W)
            + [
                box(0.236, 0.012, 0.10, 0, -0.09, 0.05, C),
                box(0.10, 0.021, 0.022, 0, -0.141, 0.05, Y),
                *[box(0.013, 0.04, 0.022, i * 0.043, -0.114, 0.05, Y) for i in (-1, 1)],
            ],
            mass=0.29,
            joint=dict(kind="slide", travel=m["travel"]),
        )
        obj["cargo"] = body((dx + s * 0.034, y - 0.017, 0.044), [box(0.041, 0.041, 0.048, color=O)])
        obj["goal"] = body((*m["target"], 0), tray(0.15, 0.149, 0.027, G), fixed=True)
        return (
            "Pull the yellow handle toward you to expose the orange cargo. Move it into "
            "the green tray and slide the empty drawer fully back into the cabinet."
        )
    if task_id == "balance_probe":
        # Color marks identify the parcels, but the heavy side is assigned independently.
        heavy = ((seed + k) % 2) ^ m["variant"]
        m.update(heavy=heavy, axis=[dx, 0.127 + dy])
        obj["stand"] = body(
            (dx, 0.127 + dy, 0), [box(0.08, 0.095, 0.059, z=0.0295, color=N)], fixed=True
        )
        parts = [
            box(0.345, 0.098, 0.015, color=C),
            box(0.012, 0.094, 0.001, z=0.008, color=Y, solid=False),
        ]
        for side in (-1, 1):
            parts.extend(
                [
                    box(0.009, 0.10, 0.023, side * 0.168, 0, 0.019, color=N),
                    box(0.009, 0.10, 0.023, side * 0.064, 0, 0.019, color=N),
                ]
            )
            for j in (-1, 1):
                parts.append(box(0.096, 0.007, 0.021, side * 0.116, j * 0.046, 0.018, color=N))
        obj["scale"] = body(
            (dx, 0.127 + dy, 0.084), parts, mass=0.27, joint=dict(kind="weigh", degrees=12)
        )
        for i, col in enumerate([V, O]):
            obj["parcel_" + str(i)] = body(
                ((i * 2 - 1) * 0.216, -0.112, 0.027),
                [box(0.052, 0.048, 0.05, color=col)],
                mass=0.18 if i == heavy else 0.055,
            )
        obj["bay"] = body((dx, -0.164, 0), tray(0.156, 0.135, 0.026, G), fixed=True)
        return (
            "The purple and orange parcels have identical dimensions but different masses. "
            "Put one in each pan of the teal balance, release both at once and observe which "
            "side dips. Move only the heavier parcel to green. Leave the lighter one on the balance."
        )
    if task_id == "late_signal":
        side = ((seed + int(k == 1)) % 2) ^ m["variant"]
        m.update(side=side)
        obj["scan"] = body(
            (dx, 0.022, 0),
            [
                disc(0.084, 0.011, z=0.0055, color=C),
                disc(0.057, 0.001, z=0.0112, color=W, solid=False),
            ],
            fixed=True,
        )
        obj["parcel"] = body(
            (dx + s * 0.066, -0.191 + dy, 0.032), [box(0.054, 0.054, 0.06, color=Y)]
        )
        for i, col in enumerate((R, B)):
            obj[f"dock_{i}"] = body(
                ((i * 2 - 1) * 0.243, 0.08 + dy, 0), tray(0.161, 0.143, 0.031, col), fixed=True
            )
        obj["beacon"] = body(
            (dx, 0.225, 0), [box(0.17, 0.056, 0.032, z=0.016, color=N)], fixed=True
        )
        obj["signal"] = body(
            (dx, 0.225, 0.033),
            [box(0.145, 0.045, 0.005, color=(R, B)[side], solid=False)],
            fixed=True,
        )
        return (
            "First set the yellow parcel on the center scanner and let go. Wait until the "
            "rear light comes on. Deliver it to the tray matching that live signal. "
            "Sending it directly to a tray before scanning invalidates the delivery."
        )
    raise KeyError(task_id)
