"""Selectable image features through the public RGB adapter and the real Lite tool loop."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from GCWM.hosts.robodojo_cell import Cell
from GCWM.play import play_episode
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from GCWM.scene_memory import SceneMemory
from GCWM.vision_candidates import VisionCandidates

from .test_scene_play import _Loopback

# The synthetic bars are frontoparallel to the head camera.
PLANE = dict(point=[0, 0, 0.8], normal=[0, -0.5, 0.8660254])
BOX = (120, 150, 510, 320)


def _image():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[170:300, 140:240] = 160
    image[170:300, 400:490] = 230
    return image


class _Robot(RobodojoOfficialColourRobot):
    def __init__(self):
        self.now = 0
        self._show_requests = []
        self._features = VisionCandidates()
        self._ledger = SimpleNamespace(memory=SceneMemory())
        self._ledger.memory.declare(["part"])

    def _latest_state(self):
        return SimpleNamespace(step=self.now)

    def image(self, camera, *, step):
        if step > self.now or camera == "cam_left_wrist":
            raise ValueError("not delivered")
        return _image()


def _columns(robot):
    batch = robot.edges(BOX, direction="vertical", overlay=False)
    return [x["id"] for x in sorted(batch["candidates"], key=lambda x: x["rc"][0][1])]


def test_edge_selection_keeps_original_pixels_and_alternatives_independent():
    r = _Robot()
    data = r.edges(BOX, direction="vertical")
    assert data["step"] == 0 and len(data["candidates"]) == 4
    assert r._show_requests[0][1] is None
    a, b, c, d = sorted(data["candidates"], key=lambda x: x["rc"][0][1])
    assert abs(a["rc"][0][1] - 140) < 1
    a["rc"][0][1] = 1500
    choices = {"wide": (a["id"], d["id"]), "narrow": (b["id"], c["id"]), "bad": ("E1", "E1")}
    result = r.measure(choices, plane=PLANE, overlay=True)
    values = result["alternatives"]
    assert values["wide"]["distance_mm"] > 2 * values["narrow"]["distance_mm"]
    assert values["bad"]["status"] == "unknown"
    assert len(result["overlays"]) == 1 and len(r._show_requests) == 2
    assert not r._ledger.memory.boxes and r._ledger.memory.version == "v1"
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="one chosen"):
        r.measure(choices, plane=PLANE, record=("O1", "span"))


@pytest.mark.parametrize("method", ["edges", "contours"])
def test_lite_large_limit_returns_the_same_bounded_candidates(method):
    robot = _Robot()
    robot._lite_mode = True
    query = getattr(robot, method)
    capped = getattr(_Robot(), method)(BOX, limit=12, overlay=False)
    assert query(BOX, limit=24, overlay=False) == capped
    for invalid in [0, -1, True, 1.5]:
        with pytest.raises(ValueError):
            query(BOX, limit=invalid)
    with pytest.raises(ValueError, match="not delivered"):
        query(BOX, camera="cam_left_wrist", limit=20)


def test_contour_selection_uses_conditional_centers_only():
    r = _Robot()
    found = r.contours(BOX, shape="rectangle", overlay=False)
    ids = [c["id"] for c in found["candidates"]]
    assert len(ids) == 2 and not r._show_requests
    assert r.measure(ids)["status"] == "unknown"
    result = r.measure(ids, plane=PLANE)
    assert result["metric"] == "center_distance" and result["status"] == "conditional"
    assert r.measure([ids[0], _columns(r)[0]], plane=PLANE)["status"] == "unknown"
    assert _Robot().measure(ids, plane=PLANE)["status"] == "unknown"
    assert r.edges((0, 0, 40, 40))["candidates"] == []


def test_candidate_scope_rejects_stale_mixed_evicted_and_undelivered_sources():
    r = _Robot()
    pair = _columns(r)[:2]
    wrist = r.edges(BOX, "cam_right_wrist", direction="vertical", overlay=False)
    other = wrist["candidates"][0]["id"]
    assert r.measure((pair[0], other), plane=PLANE)["status"] == "unknown"
    assert r.measure([pair, pair])["status"] == "unknown"
    with pytest.raises(ValueError, match="not delivered"):
        r.contours(BOX, "cam_left_wrist")
    for _ in range(16):
        fresh = _columns(r)[:2]
    assert r.measure(pair, plane=PLANE)["status"] == "unknown"
    assert r.measure(fresh, plane=PLANE)["status"] == "conditional"
    r.now += 1
    past = r.measure(fresh, plane=PLANE, record=("O1", "span"))
    assert "Stale" in past["reason"] and "record" not in past
    assert r.edges(BOX, step=0)["step"] == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(roi=(-1, 2, 15, 20)),
        dict(roi=(0, 0, 650, 480)),
        dict(roi=(0, 0, 1, 2)),
        dict(limit=True),
        dict(limit=13),
        dict(direction="bad"),
        dict(step=-2),
    ],
)
def test_edge_inputs_are_validated(kwargs):
    with pytest.raises(ValueError):
        _Robot().edges(**kwargs)


def test_feature_memory_retains_conflict_without_granting_geometry():
    r = _Robot()
    mem = r._ledger.memory
    a, b, c, d = _columns(r)
    options = dict(plane=PLANE, record=("O1", "opening"))
    first = r.measure((a, d), **options)["record"]
    last = r.measure((b, c), **options)["record"]
    assert first["status"] == "selected" and last["status"] == "conflict"
    assert r.measure((b, c), **options)["record"] == last
    key = last["key"]
    fact = mem.read("part")["facts"][key]
    assert fact["advisory"] and fact["prior"]["pairs"] == [[a, d]]
    assert fact["evidence"]["pairs"] == [[b, c]]
    assert not mem.boxes and not mem.guards
    mem._motion(
        SimpleNamespace(index=1, env_steps=1, summary={"step": 1}, kwargs={}, tool="wait", ok=True)
    )
    assert key not in mem.read("O1")["facts"]
    assert mem.read("O1", first["snapshot_id"])["facts"][key]["status"] == "selected"


def test_lite_actor_selects_features_across_python_calls(tmp_path):
    bridge = _Loopback()
    obs = bridge.get_obs()
    obs["vision"]["cam_head"]["color"] = _image()
    bridge.update_obs(obs)
    calls = []

    def post(url, body, timeout):
        messages = body["messages"]
        calls.append(len(messages))
        name = "python"
        if len(calls) == 1:
            guide = messages[0]["content"][0]["text"]
            assert "robo.measure(" in guide and "robo.contours(" in guide
            args = {
                "code": (
                    "obj = robo.objects(['part'])['part']\n"
                    "import harness\np = harness.Plan()\n"
                    "p.add_milestone(target='Measure', refs=[obj])\n"
                    "edges = robo.edges((120,150,510,320), direction='vertical')\n"
                    "print(edges['overlay'])"
                )
            }
        elif len(calls) == 2:
            assert "features_0_cam_head" in messages[-1]["content"][0]["text"]
            assert any(
                p["type"] == "image_url"
                for m in messages[1:]
                if isinstance(m["content"], list)
                for p in m["content"]
            )
            args = {
                "code": (
                    "lines = sorted(edges['candidates'],key=lambda x:x['rc'][0][1])\n"
                    "a,b,c,d = [x['id'] for x in lines]\n"
                    "plane = dict(point=[0,0,.80],normal=[0,-.5,.8660254])\n"
                    "pairs = {'outer':(a,d),'inner':(b,c)}\n"
                    "choices = robo.measure(pairs,plane=plane)['alternatives']\n"
                    "assert choices['inner']['distance_mm'] < choices['outer']['distance_mm']\n"
                    "s = robo.measure((b,c),plane=plane,record=(obj,'span'))\n"
                    "print(robo.memory(obj)['facts'][s['record']['key']]['status'],s['status'])"
                )
            }
        else:
            assert "selected conditional" in str(messages[-1]["content"]), str(messages[-1])[:900]
            name, args = "give_up", {"reason": "Offline check complete"}
        msg = {
            "content": "",
            "tool_calls": [
                {
                    "id": str(len(calls)),
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        }
        return 200, {"choices": [{"message": msg}]}

    run = play_episode(
        Cell(suite="arx_x5", task="sample", seed=0, max_episode_steps=40),
        tmp_path,
        model="offline",
        base_url="offline",
        api_key_env="GCWM_TEST_UNUSED",
        max_turns=3,
        max_attempts=1,
        budget_s=20,
        images="on-sim-step",
        feedback="pure",
        boot_options={"env_only": True, "bridge": bridge},
        openai_options={"lite_mode": True, "transport": post, "retries": 0},
    )
    assert run["error"] is None, run["error"]
    assert run["reason"] == "Offline check complete"
    assert len(calls) == 3 and not bridge.actions
    assert "feature/O1/span" in (tmp_path / "scene_memory.json").read_text("utf8")
