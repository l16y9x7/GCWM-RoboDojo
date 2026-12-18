"""Contact- and history-based referee, kept entirely on the simulator side."""

from collections import defaultdict
from math import hypot, radians

import numpy as np

HOLD = 0.30


class Judge:
    def __init__(self, spec):
        self.task = spec.task_id
        self.meta = spec.metadata
        self.objects = spec.objects
        self.free = [n for n, o in self.objects.items() if o["dynamic"] and "joint" not in o]
        self.still_items = [n for n in self.free if self.task != "orbit_pick" or n == "piece_0"]
        self.events = {}
        self.clocks = defaultdict(float)
        self.failure = None
        self.success = False
        self.checks = {}
        self.stable = 0.0
        self.elapsed = 0.0
        self.evaluate = getattr(self, self.task)

    def contact(self, a, b):
        return (a, b) in self.touch or (b, a) in self.touch

    def marked(self, name, condition, sec=0.0):
        if name not in self.events:
            self.clocks[name] = self.clocks[name] + self.dt if condition else 0.0
            if condition and self.clocks[name] + 1e-9 >= sec:
                self.events[name] = round(self.elapsed, 5)
        return name in self.events

    def reject(self, reason):
        if self.failure is None:
            self.failure = reason

    def local(self, item, reference):
        return self.rot[reference].T @ (self.pos[item] - self.pos[reference])

    def quiet(self, n):
        v = self.vel[n]
        return max(map(abs, v[:3])) < 0.012 and max(map(abs, v[3:])) < 0.22

    def up(self, n):
        return self.rot[n][2, 2] > 0.945

    def on_pad(self, item, w, d):
        x, y, z = self.local(item, "goal")
        return abs(x) <= w and abs(y) <= d and z > 0 and self.contact(item, "table")

    def inside(self, item, bin_name, radius, height, require_contact=True):
        x, y, z = self.local(item, bin_name)
        sx, sy, sz = self.objects[bin_name]["parts"][0]["size"]
        return (
            abs(x) + radius <= sx - 0.006
            and abs(y) + radius <= sy - 0.006
            and 2 * sz - 0.002 < z < height
            and (not require_contact or self.contact(item, bin_name))
        )

    def grasp(self, side, item):
        return all(self.contact(side + "_finger" + str(k), item) for k in (0, 1))

    def on_handle(self, side):
        handle = "handle_" + side
        return all(
            (side + "_finger" + str(k), handle) in self.geom_contacts
            or (handle, side + "_finger" + str(k)) in self.geom_contacts
            for k in (0, 1)
        )

    def finish_tick(self):
        for name in self.free:
            x, y, z = self.pos[name]
            if z < -0.04 or abs(x) > 0.62 or abs(y) > 0.5:
                self.reject(name + " left workspace")
        self.checks = {k: bool(v) for k, v in self.evaluate().items()}
        released = min(self.left_opening, self.right_opening) >= 0.9 and not self.hand.intersection(
            self.objects
        )
        quiet = all(self.quiet(n) for n in self.still_items) and self.arm_speed < 0.11
        self.checks.update(released=bool(released), still=bool(quiet))
        if self.failure or not all(self.checks.values()):
            self.stable = 0.0
        else:
            self.stable += self.dt
        self.success = self.stable + 1e-8 >= HOLD and not self.failure

    def report(self):
        state = {k: v for k, v in self.checks.items() if k not in ("still", "released")}
        partial = sum(state.values()) / max(1, len(state))
        return dict(
            success=bool(self.success),
            score=100 if self.success else 0 if self.failure else round(90 * partial, 2),
            checks=self.checks.copy(),
            events=self.events.copy(),
            failure=self.failure,
            stable_s=round(self.stable, 5),
        )

    def gate_puck(self):
        x, y, z = self.pos["puck"]
        if z > 0.020 or not self.up("puck"):
            self.reject("puck lifted or tipped")
        s = self.meta["sign"]
        passed = self.marked(
            "passed_gate",
            abs(x) < 0.011
            and abs(y - self.meta["gate"]) < 0.041
            and self.contact("puck", "table")
            and s * self.vel["puck"][0] > 0.003,
        )
        if s * x > 0.035 and not passed:
            self.reject("missed the gate")
        return dict(traversed=passed, parked=self.on_pad("puck", 0.040, 0.037))

    def hook_rescue(self):
        y = self.pos["cargo"][1]
        before = y > self.meta["exit_y"] - 0.023
        if before and self.pos["cargo"][2] > 0.023:
            self.reject("lifted before extraction")
        if before and "cargo" in self.hand:
            self.reject("touched cargo under canopy")
        held = any(self.grasp(s, "hook") for s in ("left", "right"))
        used = self.marked(
            "tool_pull",
            before and self.contact("cargo", "hook") and held and self.vel["cargo"][1] < -0.01,
            0.015,
        )
        clear = self.marked("cleared", used and not before)
        if not before and not used:
            self.reject("bypassed hook")
        return dict(
            hook_engaged=used,
            extracted=clear,
            parked=self.on_pad("cargo", 0.064, 0.037),
            tool_down=used and self.contact("hook", "table"),
        )

    def tandem_ferry(self):
        p = self.pos["litter"]
        held = all(self.on_handle(s) for s in ("left", "right"))
        loads = [n for n in self.free if n.startswith("load_")]
        safe = all(
            self.inside(n, "litter", 0.015, 0.077, False)
            and not self.contact(n, "table")
            and n not in self.hand
            for n in loads
        )
        if not safe:
            self.reject("load left tray or was handled")
        if abs(p[1]) < 0.019 and (p[2] < 0.027 or not held or not self.up("litter")):
            self.reject("crossed without both grips and clearance")
        crossed = self.marked(
            "carried", abs(p[1]) < 0.019 and held and p[2] >= 0.027 and safe, 0.02
        )
        x, y, z = self.local("litter", "goal")
        ex, ey = abs(self.rot["litter"][:2, :2]) @ np.array([0.179, 0.073])
        landing = (
            abs(x) + ex <= 0.223
            and abs(y) + ey <= 0.106
            and self.contact("litter", "table")
            and self.up("litter")
            and all(self.contact(n, "litter") for n in loads)
        )
        return dict(bimanual_crossing=crossed, loaded_landing=crossed and landing)

    def split_batch(self):
        grains = [n for n in self.free if n.startswith("grain_")]
        held = any(self.grasp(s, "jug") for s in ("left", "right"))
        poured = self.marked(
            "jug_tilt", held and self.rot["jug"][2, 2] < 0.58 and self.pos["jug"][2] > 0.07, 0.04
        )
        blue = green = 0
        for n in grains:
            if n in self.hand:
                self.reject("pellet touched by robot")
            if self.contact(n, "table"):
                self.reject("pellet spilled on table")
            if self.inside(n, "blue", 0.009, 0.061, False):
                blue += 1
            elif self.inside(n, "green", 0.009, 0.061, False):
                green += 1
        quota = self.meta["quota"]
        return dict(
            poured=poured,
            blue_quota=blue == quota,
            green_quota=green == len(grains) - quota,
            empty_jug_down=blue + green == len(grains)
            and self.contact("jug", "table")
            and self.up("jug"),
        )

    def bridge_load(self):
        span = (
            self.contact("bridge", "left")
            and self.contact("bridge", "right")
            and self.up("bridge")
            and 0.095 < self.pos["bridge"][2] < 0.111
        )
        x, y, z = self.local("weight", "bridge")
        load = (
            self.contact("bridge", "weight")
            and abs(x) < 0.024
            and abs(y) < 0.015
            and z > 0.036
            and self.up("weight")
        )
        return dict(both_supports=span, on_mark=load)

    def flip_dispatch(self):
        result = {}
        for i in (0, 1):
            n = f"tile_{i}"
            dest = "red" if self.meta["red_index"] == i else "blue"
            flipped = self.rot[n][2, 2] < -0.94
            result[n + "_flipped"] = flipped
            result[dest + "_matched"] = flipped and self.inside(n, dest, 0.039, 0.03)
        return result

    def orbit_pick(self):
        def aboard(n):
            x, y, z = self.local(n, "rotor")
            return hypot(x, y) < 0.149 and 0.031 < z < 0.066 and self.up(n)

        other = [n for n in self.free if n != "piece_0"]
        if not all(aboard(n) for n in other):
            self.reject("disturbed bystander")
        spinning = abs(self.spin) > 0.8 * abs(radians(self.meta["speed"]))
        picked = self.marked(
            "moving_pick",
            spinning
            and self.pos["piece_0"][2] > 0.089
            and any(self.grasp(s, "piece_0") for s in ("left", "right")),
            0.015,
        )
        return dict(
            picked_in_motion=picked,
            delivered=self.inside("piece_0", "bin", 0.021, 0.048),
            retained_others=picked and spinning and all(self.contact(n, "rotor") for n in other),
        )

    def drawer_return(self):
        ext = -self.slide
        opened = self.marked("opened", ext > 0.146 and self.contact("cargo", "drawer"))
        if self.pos["cargo"][2] > 0.085 and not opened:
            self.reject("cargo lifted before opening")
        lifted = self.marked("extracted", opened and ext > 0.123 and self.pos["cargo"][2] > 0.101)
        placed = self.inside("cargo", "goal", 0.026, 0.044)
        shut = lifted and ext < 0.008 and abs(self.slide_vel) < 0.01
        return dict(opened=opened, extracted=lifted, delivered=placed, closed=shut)

    def balance_probe(self):
        heavy = self.meta["heavy"]
        a, b = (f"parcel_{heavy}", f"parcel_{1 - heavy}")

        def pan(n):
            x, y, z = self.local(n, "scale")
            if (
                0.09 <= abs(x) <= 0.142
                and abs(y) < 0.023
                and 0.025 < z < 0.042
                and self.contact(n, "scale")
                and self.up(n)
            ):
                return 1 if x > 0 else -1
            return 0

        side = pan(a)
        tilt = self.tilt
        physical = (
            side != 0
            and side == -pan(b)
            and side * tilt > 0.075
            and not self.hand.intersection({"scale", a, b})
            and self.quiet(a)
            and self.quiet(b)
        )
        weighed = self.marked("weighed", physical, 0.18)
        if not weighed and (self.contact(a, "bay") or self.contact(b, "bay")):
            self.reject("attempted delivery before weighing")
        return dict(
            weighed=weighed,
            heavy_delivered=weighed and self.inside(a, "bay", 0.03, 0.043),
            light_remains=weighed and pan(b) != 0 and self.quiet(b),
        )

    def late_signal(self):
        x, y, z = self.local("parcel", "scan")
        rest = (
            hypot(x, y) < 0.043
            and 0.037 < z < 0.046
            and self.up("parcel")
            and self.quiet("parcel")
            and self.contact("parcel", "scan")
            and "parcel" not in self.hand
        )
        scanned = self.marked("scanned", rest, 0.24)
        if scanned:
            self.reveal()
        side = self.meta["side"]
        for i in range(2):
            if self.contact("parcel", f"dock_{i}"):
                if not scanned:
                    self.reject("sent before scanning")
                elif i != side:
                    self.reject("wrong live destination")
        return dict(
            scanned=scanned, routed=scanned and self.inside("parcel", f"dock_{side}", 0.032, 0.047)
        )
