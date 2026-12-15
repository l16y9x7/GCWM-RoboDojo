"""Checks for stable object identity, independent of motion and perception."""

import pytest

from GCWM.scene_catalog import SceneCatalog


def test_declared_names_are_stable_and_distinct():
    entities = {}
    catalog = SceneCatalog(entities)
    names = ["  Item A ", "item_a", "ITEM-a", "itemA", "Item B", "Item A2", "Item"]
    expected = {"Item A": "O1", "Item B": "O2", "Item A2": "O3", "Item": "O4"}
    copy = catalog.declare(names)
    assert copy == expected == entities
    copy.clear()
    assert catalog.declare(["item", "O3", "o1", "item    a"]) == expected
    assert catalog.declare("last") == {**expected, "last": "O5"}
    assert catalog.lookup("Item C") is None


def test_catalog_observes_registrations_by_owner():
    entities = {"first": "O2"}
    catalog = SceneCatalog(entities)
    entities["second"] = "O8"
    assert catalog.lookup("SECOND") == "O8"
    assert catalog.declare("third")["third"] == "O9"
    assert catalog.entities is entities


def test_aliases_by_name_or_id_do_not_consume_ids():
    catalog = SceneCatalog({})
    catalog.declare("part A")
    catalog.declare("part B", aliases={"first": "O1", " Other part ": "PART_B"})
    assert catalog.aliases == {"first": "O1", "Other part": "O2"}
    assert catalog.declare(aliases={"other-Part": "O2"}) == {"part A": "O1", "part B": "O2"}
    assert catalog.declare(["first", "Other_part", "part C"])["part C"] == "O3"
    assert catalog.lookup(" First ") == "O1"
    assert catalog.lookup("Other-PART") == "O2"


@pytest.mark.parametrize(
    "aliases",
    [
        {"other": "unknown"},
        {"other": "O8"},
        {"other": None},
        {"": "a"},
        {"O1": "b"},
        {"@left": "a"},
        {"a/rim": "a"},
        {" A ": "b"},
        {"alias-1": "b"},
        {"two words": "a", "two_words": "b"},
        {"b": "a"},
        {"one": "two", "two": "one"},
        ["alias"],
    ],
)
def test_invalid_alias_rolls_back_entire_batch(aliases):
    catalog = SceneCatalog({})
    catalog.declare("a", aliases={"Alias 1": "a"})
    with pytest.raises(ValueError):
        catalog.declare(["b", "c"], aliases=aliases)
    assert catalog.entities == {"a": "O1"}
    assert catalog.aliases == {"Alias 1": "O1"}
    assert catalog.declare("d")["d"] == "O2"


@pytest.mark.parametrize(
    "bad", ["", "   ", "-_", "O0", "o99", "O-3", "@right", "x@y", "a/b", "a\\b", None, 3, []]
)
def test_invalid_name_does_not_register_prior_items(bad):
    catalog = SceneCatalog({})
    with pytest.raises(ValueError):
        catalog.declare(["first", bad])
    assert not catalog.entities


def test_optional_part_lookup_resolves_parent_only():
    catalog = SceneCatalog({})
    catalog.declare("container", aliases={"box": "container"})
    for name in ["container/rim", "O1/corner 2", " Box /top"]:
        assert catalog.lookup(name) is None
        assert catalog.lookup(name, part=True) == "O1"
    for name in [None, "unknown/top", "box/", "/top", "box/a/b", "box/@left", "@right"]:
        assert catalog.lookup(name, part=True) is None
    assert catalog.entities == {"container": "O1"}


def test_refs_keep_order_and_free_text_deduplicating_resolved_values():
    catalog = SceneCatalog({})
    catalog.declare(["A", "B", "C"], aliases={"second": "B"})
    refs = [
        "A",
        ["B", "on", "C"],
        "o1",
        ["second", " on ", "O3"],
        ["@left", "holding at the edge", "a"],
        ["C", "on", "B"],
        "second",
        "@right",
        " @RIGHT ",
    ]
    assert catalog.resolve_refs(refs) == [
        "O1",
        ["O2", "on", "O3"],
        ["@left", "holding at the edge", "O1"],
        ["O3", "on", "O2"],
        "O2",
        "@right",
    ]
    assert refs[3] == ["second", " on ", "O3"]


@pytest.mark.parametrize(
    "refs",
    [
        "a",
        None,
        [],
        [""],
        [None],
        ["a", "b"],
        ["O2"],
        ["@head"],
        [["a", "on"]],
        [["a", "on", "b"]],
        [["a", " ", "@left"]],
        [["a", 3, "@left"]],
        [[[], "near", "a"]],
        ["a/rim"],
    ],
)
def test_resolving_unknown_or_invalid_references_never_declares(refs):
    catalog = SceneCatalog({})
    with pytest.raises(ValueError):
        catalog.resolve_refs(["@left"])
    catalog.declare("a")
    with pytest.raises(ValueError):
        catalog.resolve_refs(refs)
    assert catalog.entities == {"a": "O1"}
    assert not catalog.aliases
