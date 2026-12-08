"""SlimAgent reveals only current-stage instructions and shares API documentation."""

from __future__ import annotations

import hashlib
import json

import pytest

from XPolicyLab.policy.SlimAgent.runtime.skills import (
    MAX_COMPACT_RESPONSE_CHARS,
    MAX_RESPONSE_CHARS,
    SkillLibrary,
    skill_catalog,
)


SKILLS = ("perception", "grasp", "transport", "insertion", "handoff", "recovery")


def _entry(response):
    assert "error" not in response, response
    assert len(response["skills"]) == 1
    return response["skills"][0]


@pytest.mark.parametrize("name", SKILLS)
def test_compact_guide_has_live_signatures_safety_context_and_valid_hash(name):
    library = SkillLibrary()
    response = library.read([name])
    entry = _entry(response)
    assert entry["status"] == "loaded"
    assert entry["detail"] == "compact"
    assert entry["sha256"] == hashlib.sha256(entry["content"].encode()).hexdigest()
    assert "robo." in entry["content"] and "sk." in entry["content"]
    assert "command_target" in entry["content"]
    assert "Command completion is not physical success" in entry["content"]
    assert len(json.dumps(response, ensure_ascii=False, indent=2)) <= MAX_COMPACT_RESPONSE_CHARS
    assert "deferred" not in response
    repeated = _entry(library.read([name]))
    assert repeated["status"] == "already_loaded"
    assert repeated["sha256"] == entry["sha256"]
    assert "content" not in repeated


@pytest.mark.parametrize("names", [None, "grasp", [], [1], ["missing"], ["grasp", "transport"]])
def test_invalid_or_batch_reads_do_not_queue_or_mark_future_guides_loaded(names):
    library = SkillLibrary()
    rejected = library.read(names)
    assert rejected["error"]
    assert rejected["skills"] == []
    assert "deferred" not in rejected
    assert library.context_state() == []
    assert _entry(library.read(["grasp"]))["status"] == "loaded"


@pytest.mark.parametrize("detail", [None, "all", "", 1, ["full"]])
def test_invalid_detail_does_not_change_delivery_state(detail):
    library = SkillLibrary()
    assert library.read(["grasp"], detail=detail).get("error")
    assert library.context_state() == []


def test_shared_api_and_result_structures_are_delivered_once_across_skills():
    library = SkillLibrary()
    transport = _entry(library.read(["transport"]))["content"]
    insertion = _entry(library.read(["insertion"]))["content"]
    assert "robo.move_to(" in transport
    assert "Move fields:" in transport
    assert "robo.move_to(" not in insertion
    assert "Move fields:" not in insertion
    assert "Already present in this context:" in insertion
    assert "robo.back_project(" in insertion
    # Context metadata must not accidentally duplicate the guide body.
    state = library.context_state()
    assert [e["id"] for e in state] == ["transport", "insertion"]
    assert all(set(e) == {"id", "detail", "sha256"} for e in state)


@pytest.mark.parametrize("name", SKILLS)
def test_full_api_prose_is_explicit_and_never_silently_truncated(name):
    compact = _entry(SkillLibrary().read([name]))
    response = SkillLibrary().read([name], detail="full")
    full = _entry(response)
    assert full["detail"] == "full"
    assert len(full["content"]) > len(compact["content"])
    assert "[truncated]" not in full["content"]
    assert full["sha256"] == hashlib.sha256(full["content"].encode()).hexdigest()
    assert len(json.dumps(response, ensure_ascii=False, indent=2)) <= MAX_RESPONSE_CHARS


def test_compact_to_full_upgrade_delivers_missing_details_then_deduplicates():
    library = SkillLibrary()
    compact = _entry(library.read(["transport"]))
    full = _entry(library.read(["transport"], detail="full"))
    assert "Methods and attributes of `robo`" not in compact["content"]
    assert "Methods and attributes of `robo`" in full["content"]
    assert full["status"] == "loaded"
    assert _entry(library.read(["transport"], detail="full"))["status"] == "already_loaded"
    insertion = _entry(library.read(["insertion"], detail="full"))["content"]
    assert "robo.move_to(" not in insertion
    assert "class Move(" not in insertion
    assert "robo.back_project(" in insertion


def test_compaction_reset_restores_guides_and_previously_shared_symbols():
    library = SkillLibrary()
    initial = _entry(library.read(["transport"]))
    _entry(library.read(["insertion"]))
    library.reset()
    assert library.context_state() == []
    restored = _entry(library.read(["transport"]))
    assert restored == initial
    assert "robo.move_to(" in restored["content"] and "Move fields:" in restored["content"]


def test_oversized_document_is_not_recorded_as_loaded(monkeypatch):
    library = SkillLibrary()
    original = library._document

    def oversized(name, detail):
        document, symbols = original(name, detail)
        document["content"] += "x" * MAX_RESPONSE_CHARS
        return document, symbols

    monkeypatch.setattr(library, "_document", oversized)
    assert library.read(["grasp"]).get("error")
    assert library.context_state() == []
    monkeypatch.setattr(library, "_document", original)
    restored = _entry(library.read(["grasp"]))
    assert "robo.set_gripper(" in restored["content"]


def test_catalog_requires_current_stage_selection_instead_of_a_preload_queue():
    catalog = skill_catalog()
    assert "exactly one guide" in catalog
    assert "Do not preload" in catalog
    assert "detail='full'" in catalog
    assert "retry any deferred" not in catalog


def test_toolkit_forwards_detail_and_document_reads_do_not_consume_actions(tmp_path):
    from XPolicyLab.policy.SlimAgent.runtime.arms import ArmToolkit

    class NoRobotAccess:
        def __getattr__(self, name):
            raise AssertionError(f"document read touched robot: {name}")

    toolkit = ArmToolkit(NoRobotAccess(), workspace=tmp_path, images="on-sim-step", max_turns=1)
    schema = next(t for t in toolkit.get_tools_spec() if t["name"] == "read_skill")
    assert schema["input_schema"]["properties"]["names"]["maxItems"] == 1
    assert schema["input_schema"]["properties"]["detail"]["enum"] == ["compact", "full"]
    result = toolkit.execute_tool("read_skill", {"names": ["grasp"], "detail": "full"})
    assert _entry(result.result)["detail"] == "full"
    assert result.images == []
    assert toolkit._cell_index == 0
    assert toolkit.turn_budget_exhausted is False
    assert toolkit.turns[-1]["moved"] is False
    assert "[truncated]" not in result.content_blocks[0]["text"]


def test_compact_guides_reduce_real_document_payload_without_omitting_safety():
    compact_library = SkillLibrary()
    full_library = SkillLibrary()
    compact_chars = full_chars = 0
    for name in ("perception", "grasp", "transport", "recovery", "insertion"):
        compact = compact_library.read([name])
        full = full_library.read([name], detail="full")
        _entry(compact)
        _entry(full)
        compact_chars += len(json.dumps(compact, indent=2))
        full_chars += len(json.dumps(full, indent=2))
    assert compact_chars < full_chars * 0.8
    perception = _entry(SkillLibrary().read(["perception"]))["content"]
    assert "height_usable" in perception
    assert "never a collision-free-path certificate" in perception
    recovery = _entry(SkillLibrary().read(["recovery"]))["content"]
    assert "read-only" in recovery and "check_reachability" in recovery
    assert "not that movement" in recovery
