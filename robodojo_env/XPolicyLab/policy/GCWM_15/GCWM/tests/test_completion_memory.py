"""Completion provenance survives goal switches without becoming a permission check."""

import json
from types import SimpleNamespace

import pytest

from GCWM.hosts.robodojo_cell import Cell
from GCWM.lite_summary import build_summary
from GCWM.placement import check_outcome
from GCWM.play import play_episode

from .test_lite_placement import _ledger, _measure
from .test_lite_review import _actor, _only_actor
from .test_outline_vision import circles
from .test_scene_play import _Loopback


ITEM = dict(id=2, target="Tube beside base with a 20–60 mm edge gap", refs=["O1", "O2"])


def finish(memory, **changes):
    decision = dict(step=memory.step, verdict="approved", source="policy_self_check")
    decision.update(changes)
    goal = dict(ITEM, status="completed", acceptance=decision)
    other = dict(id=3, target="Rest the third object", status="active", refs=["O3"])
    memory.sync_plan(dict(milestones=[goal, other], next_id=3))
    return memory.read("O1")["facts"]["goal/M2"]


def outline(status="outside", b="O2", bounds=(20, 60), step=0):
    return dict(step=step, status="conditional", sources=[dict(object_id="O1"), dict(object_id=b)],
                spacing_review=dict(required_mm=list(bounds), status=status))


@pytest.mark.parametrize("value,status", [(.034, "measured"), (.059, "uncertain")])
def test_measured_and_borderline_claims_are_not_equally_supported(value, status):
    ledger = _ledger()
    _measure(ledger, gap_m=value, error_m=.003)
    receipt = check_outcome(ledger, ITEM, "", 7, [dict(measurement_id=0, min_m=.02, max_m=.06)])
    goal = finish(ledger.memory, **receipt)
    assert goal["approved"] and goal["completion"]["geometry"] == status


def test_later_outline_warning_survives_plan_sync_and_compression_without_mutating_old_claim():
    ledger = _ledger()
    memory = ledger.memory
    initial = finish(memory, distances=[dict(gap_m=.033, error_m=.002)])
    version = memory.version
    memory.begin_cell()
    memory.review_spacing([outline()])
    note, = memory.notice()["updates"]
    assert note["milestone_id"] == 2 and note["advisory"]
    assert memory.active_goal == 3
    current = finish(memory, distances=[dict(gap_m=.033, error_m=.002)])
    assert current["approved"] and current["status"] == "completed"
    assert current["completion"]["outline"]["status"] == "outside"
    assert memory.read("O1", version)["facts"]["goal/M2"] == initial
    summary = build_summary([], toolkit=SimpleNamespace(robo=SimpleNamespace(_ledger=ledger)))
    assert "numeric check within limits" in summary and "outline estimate outside" in summary
    memory.begin_cell()
    memory.review_spacing([outline()])
    assert memory.notice() is None
    memory.review_spacing([outline("within")])
    assert memory.notice() is None
    assert memory._goals[2]["completion"]["outline"]["status"] == "within"
    memory.sync_plan(dict(milestones=[dict(ITEM, status="active")], next_id=2))
    assert "completion" not in memory._goals[2]


@pytest.mark.parametrize("row", [outline(b="O3"), outline(b=None), outline(step=-1),
                                 outline(bounds=(10, 60)), outline(b="O1")])
def test_no_association_by_proximity_or_repeated_limits(row):
    mem = _ledger().memory
    current = finish(mem)
    mem.begin_cell()
    mem.review_spacing([row])
    assert mem.notice() is None
    assert mem.read("O1")["facts"]["goal/M2"] == current


def test_conflicting_candidates_remain_hypotheses():
    mem = _ledger().memory
    finish(mem)
    mem.begin_cell()
    mem.review_spacing([outline(), outline("within")])
    note, = mem.notice()["updates"]
    assert note["outline_estimate"]["status"] == "uncertain"
    assert mem._goals[2]["approved"]


@pytest.mark.parametrize("order", ["measure_first", "claim_first"])
def test_actual_outline_batch_reaches_matched_goal_only(order):
    c, specs, refs = circles()
    mem = c._ledger.memory
    item = dict(id=1, target="One beside two with 80–100 mm edge gap", refs=refs, status="active")
    mem.sync_plan(dict(milestones=[item], next_id=1))
    claim = dict(item, status="completed", acceptance=dict(verdict="approved", step=0))
    if order == "claim_first":
        mem.sync_plan(dict(milestones=[claim]))
    mem.begin_cell()
    row, = c.measure_candidates([dict(outlines=specs, limits_mm=[80, 100])], step=0)
    assert row["spacing_review"]["status"] == "outside"
    if order == "measure_first":
        mem.sync_plan(dict(milestones=[claim]))
    else:
        assert mem.notice()["updates"][0]["milestone_id"] == 1
    assert mem._goals[1]["approved"]
    assert mem._goals[1]["completion"]["outline"]["status"] == "outside"


def test_lite_next_request_marks_unmeasured_actor_claim_without_rejecting_it(tmp_path):
    turns = [
        ("python", {"code": (
            "import harness\np = harness.Plan()\no = robo.objects(['rod','support'])\n"
            "p.add_milestone(target='Rod beside support with a 2–6 cm edge gap', refs=list(o.values()))\n"
            "p.set_next(1)\nharness.Verify().check(1,ok=True,evidence='Looks good')"
        )}),
        ("finish", {"status": "success", "summary": "Done"}),
    ]
    options = _actor(turns, [])
    post, captions = options["transport"], []

    def collect(url, body, timeout):
        for message in body["messages"]:
            if message["role"] == "user" and isinstance(message["content"], list):
                captions.extend(p["text"] for p in message["content"] if p["type"] == "text")
        return post(url, body, timeout)

    result = play_episode(
        Cell(suite="arx_x5", task="local", seed=0, max_episode_steps=40), tmp_path,
        model="actor", base_url="offline", api_key_env="GCWM_TEST_UNUSED",
        budget_s=30, max_turns=3, max_attempts=1, feedback="pure",
        boot_options={"env_only": True, "bridge": _Loopback(), "audit_dir": ""},
        openai_options=dict(options, transport=collect),
    )
    _only_actor(result["generation"], 2)
    assert result["finish"]["status"] == "success"
    assert any("completed [self-report, no verified measurement]" in caption
               and "Claim — Looks good" in caption for caption in captions)
    graph = json.loads((tmp_path / "scene_memory.json").read_text("utf8"))
    assert graph["goals"]["1"]["approved"]
