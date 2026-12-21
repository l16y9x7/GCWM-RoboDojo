"""Check the real first message, graph setup and isolation from other policies."""

import json
import re

import pytest

from GCWM.arms import ArmToolkit
from GCWM.hosts.robodojo_cell import Cell
from GCWM.lite_prompt import API_COMMENTS, SKILLS
from GCWM.play import build_prompt_parts, play_episode
from GCWM.prompt import TaskCard, _signatures
from GCWM.robots import get_adapter

from .test_preview_search import PreviewBackend
from .test_scene_play import _Loopback


def test_lite_only_changes_guide_and_keeps_live_signatures():
    prefixes = set()
    for i, demo in enumerate(("attached", "unavailable", "on_demand")):
        card = TaskCard("rgb", "private_label", i, f"Arrange {i + 1} objects.", [],
                        max_env_steps=9987, facts={"left gripper opening": 0.5 * i})
        opts = dict(demo_status=demo, images="on-sim-step", feedback="pure")
        full, task = build_prompt_parts(card, **opts)
        guide, lite_task = build_prompt_parts(card, lite_mode=True, **opts)
        assert task == lite_task and card.task_language in task
        assert "private_label" not in task and "9987" not in task
        assert len(guide) < len(full) / 3
        for name in ("objects", "memory", "preview_transport", "insert", "payload_world"):
            assert guide.count(f"\nrobo.{name}(") == 1
        assert all(term not in guide.lower() for term in (
            "reviewer", "approval", "astra", "gpt-", "remaining steps", "failed_approaches.json",
        ))
        assert build_prompt_parts(card, **opts) == (full, task)
        prefixes.add(guide)
    assert len(prefixes) == 1


def test_sam3_appearance_guidance_matches_discoverable_docs():
    guide, _ = build_prompt_parts(TaskCard("rgb", "sample", 0, "", []), lite_mode=True)
    advice = next(line for line in guide.splitlines() if "SAM3" in line)
    assert "`segment`" in advice and "`locate`" in advice
    assert "registered name" in advice
    cls = get_adapter("robodojo_xpl_rgb").robot_cls
    for text in (advice, cls.segment.__doc__, cls.locate.__doc__):
        assert "visible color and shape" in text and "Omit position words" in text
        assert "on the left" not in text


def test_slide_trial_is_optional_in_the_delivered_guide():
    guide, _ = build_prompt_parts(TaskCard("rgb", "sample", 0, "", []), lite_mode=True)
    slide = guide.split("- Slide on support.", 1)[1].split("- Grasp", 1)[0]
    assert "consider a ~20 mm trial" in slide and "Longer strokes are allowed" in slide
    assert "up to 20 mm" not in slide
    assert "When present, check motion.slide" in slide
    assert "passing_shift_indices" in slide and "preview_both" in slide


def test_lite_comments_match_every_live_method_and_property():
    cls = get_adapter("robodojo_xpl_rgb").robot_cls
    signatures = _signatures(cls, "robo", compact=True, include_on_demand=True)
    guide, _ = build_prompt_parts(TaskCard("rgb", "sample", 0, "", []), lite_mode=True)
    api = guide.split("```text\n", 1)[1].splitlines()
    assert signatures.keys() == API_COMMENTS.keys()
    for name, sig in signatures.items():
        comment = API_COMMENTS[name]
        assert comment.strip() and "\n" not in comment
        assert api.count(f"{sig}  # {comment}") == 1
    assert sum("  # " in line for line in api) == len(signatures)


def test_lite_outline_examples_measure_spacing_and_whole_region_fit():
    """Exercise the examples in the delivered guide on the public measurement API."""
    from .test_outline_vision import BLOCK, REGION, circles, face

    guide, _ = build_prompt_parts(TaskCard("rgb", "sample", 0, "", []), lite_mode=True)
    source = re.search(r"`(dict\(roi=.*?\))`", guide).group(1)
    query = re.search(r"`r=(robo\.measure_candidates\(.*?)`", guide).group(1)
    region = re.search(r"B=(dict\(xy=.*?\))", guide).group(1)
    camera, specs, _ = circles()
    scope = dict(__builtins__={}, dict=dict, robo=camera, cam="cam_head", s=0,
                 dx=1, dy=0, lo_mm=20, hi_mm=60, inner_polygon_m=REGION, e=1)
    for name, spec in zip(("A", "B"), specs):
        x0, y0, x1, y1 = spec["roi"]
        scope[name] = eval(source, scope, dict(x0=x0, y0=y0, x1=x1, y1=y1, z=spec["z"]))
    gap = eval(query, scope)
    assert gap["spacing"] == "within" and gap["axis_gap_mm"] == pytest.approx(40, abs=5)
    assert "height_sensitivity" in guide and "height_sensitivity" in gap

    scope.update(A=face(camera, BLOCK + [0.04, 0]), B=eval(region, scope))
    fit = eval(query.replace(",axis=[dx,dy],limits_mm=[lo_mm,hi_mm]", ""), scope)
    assert fit["center_margin_mm"] > 0
    assert fit["containment"] == "outside" and fit["containment_margin_mm"] < 0
    assert fit["advisory"] and fit["evidence_id"] is None


def test_transport_compatibility_preserves_compact_call_form():
    cls = get_adapter("robodojo_xpl_rgb").robot_cls
    compact = _signatures(cls, "robo", compact=True, include_on_demand=True)
    full = _signatures(cls, "robo", compact=False)
    assert "approach, carry, retreat, next_approach=None" in compact["preview_transport"]
    assert "retreat=None" in full["preview_transport"].split(" -> ")[0]


def test_lite_short_guide_keeps_camera_values_and_query_scope():
    guide, _ = build_prompt_parts(TaskCard("rgb", "sample", 0, "", []), lite_mode=True)
    assert "step=0 initial" in guide and "help is disabled" in guide
    for name, terms in {
        "observe": ("camera name only", '"visible"', '"partial"', '"hidden"'),
        "objects": ("aliases={label:existing_id}",),
        "segment": (".centroid", ".area_px", "no mask"),
        "edges": ("vertical", "horizontal"),
        "contours": ("ellipse", "rectangle"),
        "inspect_views": ("step=s",),
        "preview_history": ("current focus", "spans milestones"),
        "preview_layouts": ("'left'", "'right'", "'both'"),
        "home": ("avoid=[(min_xyz,max_xyz)]",),
    }.items():
        assert all(term in API_COMMENTS[name] for term in terms), name


def test_lite_skills_distinguish_compositions_from_callable_methods():
    cls = get_adapter("robodojo_xpl_rgb").robot_cls
    guide, _ = build_prompt_parts(TaskCard("rgb", "sample", 0, "", []), lite_mode=True)
    assert guide.count(SKILLS) == 1
    assert "same milestone" in SKILLS
    for skill in ("Slide", "Grasp", "Pick", "Carry", "Place"):
        assert f"- {skill} " in SKILLS
        assert f"robo.{skill.lower()}(" not in guide
    for skill in ("Hold", "Transfer", "Insert", "Home"):
        assert f"- {skill} " in SKILLS and f"`robo.{skill.lower()}`" in SKILLS
    for method in re.findall(r"\brobo\.(\w+)", SKILLS):
        assert hasattr(cls, method), method


def test_lite_strategy_pairs_safe_moves_and_allows_local_recovery():
    card = TaskCard("rgb", "sample", 0, "Position the objects.", [])
    guide, _ = build_prompt_parts(card, lite_mode=True)
    strategy = " ".join(guide.split("# Strategy\n")[1].split("\n# ")[0].split())
    assert "move_both" in strategy and "either hand can finish first safely" in strategy
    assert "take turns" in strategy and "stable support" in strategy
    assert "evidence rules out options" in strategy and "Correct small errors locally" in strategy
    assert "stall or undo progress" in strategy
    assert "strategy_memory" in strategy and "alongside `code`" in strategy
    assert "Never call just to write a note" in strategy
    assert "strategy_memory" not in build_prompt_parts(card)[0]
    assert "before=mid, critical=False" in guide
    assert "with the other hand clear" not in guide


def test_lite_distinguishes_geometry_from_grasp_and_stationary_commands():
    guide, _ = build_prompt_parts(TaskCard("rgb", "sample", 0, "", []), lite_mode=True)
    assert "widest span" in guide and "per side" in guide
    assert "Fit warnings are advice" in guide and "Optional" in API_COMMENTS["grasp_check"]
    assert "Geometry only" in API_COMMENTS["preview_transport"]
    assert "post_close is read-only" in API_COMMENTS["grasp_check"]
    assert "test lift" in API_COMMENTS["grasp_check"]
    assert "dict(hold=True)" in API_COMMENTS["move_both"]
    assert "gripper=robo.OPEN" in API_COMMENTS["set_gripper"]
    assert "1–4 routes of 1–4 segments" in API_COMMENTS["preview_routes"]
    assert "contact=dict(arm=arm, body=body, obstacle=name, start=fraction)" in guide


@pytest.mark.parametrize("outcome,expected", [
    ("reached", 2), ("short", 1), ("blocked", 1), ("truncated", 1),
])
def test_lite_conditional_moves_use_actual_feedback(tmp_path, outcome, expected):
    """Run the continuation expression from the delivered guide on real DualMove values."""
    guide, _ = build_prompt_parts(TaskCard("rgb", "sample", 0, "", []), lite_mode=True)
    condition = re.search(r"Chain only while `([^`]+)`", guide).group(1)

    class Backend(PreviewBackend):
        def execute_tool(self, name, args):
            reply = super().execute_tool(name, args)
            if name == "preview_both":
                reply["predicted_reached"] = self.candidates > 1
            if name == "move_both" and len(self.moves) == 1:
                reply["log"]["result"].update(
                    reached=outcome != "short", blocked=outcome == "blocked"
                )
                reply["truncated"] = outcome == "truncated"
            return reply

    backend = Backend()
    robot = get_adapter("robodojo_xpl_rgb").robot_cls(backend)
    robot._lite_mode = True
    tools = ArmToolkit(robot, workspace=tmp_path, images="none", feedback="pure")
    result = tools.execute_tool("python", {"code": f"""
hold = dict(hold=True)
for x in [-.1, -.2, -.3]:
    target = dict(xyz=[x, 0, .9])
    p = robo.preview_both(hold, target)
    if p["feasible"] and p["predicted_reached"]:
        r = robo.move_both(hold, target)
        print("continue", {condition})
        if {condition}:
            robo.move_both(hold, dict(xyz=[x, 0, .95]))
        break
"""}).result
    assert not result.get("exception"), result
    assert backend.candidates == 2 and backend.moves[0]["right"]["xyz"][0] == -.2
    assert f"continue {expected == 2}" in result["stdout"]
    assert len(backend.moves) == expected


def test_lite_chains_only_interchangeable_free_space_moves():
    guide, _ = build_prompt_parts(TaskCard("rgb", "sample", 0, "", []), lite_mode=True)
    motion = " ".join(guide.split("# Move\n")[1].split("\n# ")[0].split())
    assert "equivalent free-space moves with unchanged grip" in motion
    assert "feasible and predicted_reached in the same cell" in motion
    assert "Stop before contact" in motion and "slip" in motion
    assert "End the cell when you need new images" in motion
    assert "preview_both loops" in motion and "robo.solve_moves(options,execute=True)" in motion
    assert "selected_index (0-based)" in API_COMMENTS["solve_moves"]
    assert "selected_index" in API_COMMENTS["preview_routes"]
    assert "next_move" in API_COMMENTS["preview_routes"]
    assert "fresh RGB" in SKILLS and "stability before retreat" in SKILLS


def test_lite_first_request_example_and_audit_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("GCWM_AUDIT_DIR", str(tmp_path / "inherited"))
    prompts = []

    def post(url, body, timeout):
        parts = body["messages"][0]["content"]
        first = next(p["text"] for p in parts if p["type"] == "text")
        prompts.append(first)
        if len(prompts) == 1:
            example = re.search(r"```python\n(.*?)\n```", first, re.S).group(1)
            prerequisite = re.search(r"`(before=.*?)` to plan.add_milestone", first).group(1)
            report = re.search(r'robo\.observe\(.*?e\.g\. (evidence=.*?)\.$', first, re.M).group(1)
            views = re.search(r"robo\.triangulate\(.*?(\[\(.*?\)\])", first).group(1)
            name, args = "python", {"code": (
                f"{example}\nrobo.observe(obj, {report})\nprint(robo.memory(dest)['facts'])\n"
                "cam1, cam2, step = 'cam_head', 'cam_left_wrist', robo.state().step\n"
                "point = [-.18, 0., .80]\n"
                "rc1, rc2 = robo.project(point, cam1), robo.project(point, cam2)\n"
                f"assert np.allclose(robo.triangulate({views})['xyz'], point)\n"
                "print('geometry matched')\n"
                "prep = plan.add_milestone(target='Support stable', refs=[obj], "
                f"{prerequisite})['id']\n"
                "assert plan.show()['next_id'] == prep\n"
                "verify.check(prep, ok=True, evidence='Object resting on the surface')\n"
                "assert plan.show()['next_id'] == mid\n"
                "sub, goal = plan.show()['milestones']\n"
                "assert not sub['critical'] and sub['status'] == 'completed'\n"
                "assert goal['critical'] and goal['status'] == 'active'\n"
                "print('original goal resumed')"
            )}
        else:
            result = json.loads(body["messages"][-1]["content"])
            assert not result.get("error"), result
            assert "visual/O1/relation" in result["stdout"] and "cam_head" in result["stdout"]
            assert "geometry matched" in result["stdout"], result
            assert "original goal resumed" in result["stdout"], result
            name, args = "give_up", {"reason": "Offline sample complete"}
        message = {"content": "", "tool_calls": [{
            "id": str(len(prompts)), "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }]}
        return 200, {"choices": [{"message": message}]}

    run = play_episode(
        Cell(suite="arx_x5", task="sample", seed=0, max_episode_steps=40), tmp_path,
        model="offline", base_url="offline", api_key_env="GCWM_TEST_UNUSED",
        max_turns=2, max_attempts=1, budget_s=20, images="on-sim-step", feedback="pure",
        boot_options={"env_only": True, "bridge": _Loopback()},
        openai_options={"lite_mode": True, "transport": post, "retries": 0},
    )
    assert run["error"] is None, run["error"]
    assert run["policy_mode"] == "lite"
    assert len(prompts) == 2 and prompts[0] == (tmp_path / "prompt.txt").read_text("utf8")
    assert not (tmp_path / "iteration.live.jsonl").exists()
    assert not (tmp_path / "inherited").exists()
    assert (tmp_path / "scene_memory.json").exists()
