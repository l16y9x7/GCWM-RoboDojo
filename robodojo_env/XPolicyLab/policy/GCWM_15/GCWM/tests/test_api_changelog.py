"""Keep the developer-facing API history in sync without changing the actor prompt."""

import ast
import inspect
import re
from pathlib import Path

import pytest

from GCWM.arms import ArmToolkit
from GCWM.harness import HARNESS_FILES
from GCWM.prompt import _annotation, _format_parameters, _public_members
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

HERE = Path(__file__).resolve().parent
LOG = HERE.parents[1] / "API_CHANGELOG.md"
# These internal contracts are absent from the public interface inventory.
INTERNAL_MECHANISMS = frozenset({
    "MilestoneRecorder.bind_action",
    "reviewed_plan",
    "FailedApproaches.remember",
    "run_openai_agent",
})


def _interfaces(workspace):
    # Include compatibility aliases that are intentionally hidden in the short prompt.
    for name, member in _public_members(RobodojoOfficialColourRobot).items():
        prop = isinstance(member, property)
        sig = inspect.signature(member.fget if prop else member)
        params = "" if prop else f"({', '.join(_format_parameters(sig))})"
        result = _annotation(sig.return_annotation)
        yield f"robo.{name}", params + (f" -> {result}" if result else "")
    for owner in ("plan", "verify"):
        source = ast.parse(HARNESS_FILES[f"harness/{owner}.py"])
        cls = next(
            c for c in source.body if isinstance(c, ast.ClassDef) and c.name == owner.title()
        )
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef) and not fn.name.startswith("_"):
                yield f"{owner}.{fn.name}", f"({ast.unparse(fn.args).removeprefix('self, ')})"
    for tool in ArmToolkit(None, workspace=workspace).get_tools_spec():
        schema = tool["input_schema"]
        fields = []
        for key, field in schema["properties"].items():
            kind = "|".join(field["enum"]) if "enum" in field else field["type"]
            optional = "" if key in schema["required"] else "?"
            fields.append(f"{key}{optional}: {kind}")
        yield tool["name"], f"({', '.join(fields)})"


def test_api_log_covers_live_interfaces_and_signatures(tmp_path):
    text = LOG.read_text(encoding="utf-8")
    expected = {name: name + signature for name, signature in _interfaces(tmp_path)}
    entries = re.findall(r"^### `([\w.]+)`\n\n`([^`\n]+)`$", text, re.M)
    assert len(entries) == len(dict(entries)), "Duplicate interface heading in API_CHANGELOG.md"
    assert dict(entries) == expected, "Review API_CHANGELOG.md and record the contract change"


def _check_regression_links(text, definitions, *, expected_internal=INTERNAL_MECHANISMS):
    # Public interfaces and internal mechanisms each need their own regression evidence.
    headings = list(re.finditer(r"^(#{3,4}) `([\w.]+)`$", text, re.M))
    assert {h[1] for h in headings} == {"###", "####"}, "Missing public or internal entries"
    internal = [h[2] for h in headings if h[1] == "####"]
    assert len(internal) == len(set(internal)), "Duplicate internal mechanism heading"
    assert set(internal) == expected_internal, "Review internal mechanism headings"
    for i, heading in enumerate(headings):
        name = heading[2]
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        block = text[heading.end() : end]
        assert "**回归约束**" in block, f"Missing regression constraint in {name}"
        refs = re.findall(r"\[`(test_\w+)`\](?:\(([^)\n]*)\))?", block)
        assert refs, f"Missing regression reference in {name}"
        for test, path in refs:
            assert test in definitions.get(path, set()), f"{name} links to missing {path}::{test}"


def test_api_log_links_to_existing_regressions():
    definitions = {
        f"GCWM/tests/{p.name}": set(re.findall(r"^def (test_\w+)\(", p.read_text("utf-8"), re.M))
        for p in HERE.glob("test_*.py")
    }
    _check_regression_links(LOG.read_text(encoding="utf-8"), definitions)


@pytest.mark.parametrize(
    "broken",
    [
        "[`test_missing`](GCWM/tests/test_example.py)",
        "[`test_ok`](GCWM/tests/wrong.py)",
    ],
)
def test_api_log_rejects_broken_internal_link_before_public_entries(broken):
    valid = "[`test_ok`](GCWM/tests/test_example.py)"
    text = (
        f"#### `internal`\n\n- **回归约束** {valid}、{broken}\n\n"
        f"### `public`\n\n- **回归约束** {valid}\n"
    )
    with pytest.raises(AssertionError, match="internal links to missing"):
        _check_regression_links(
            text, {"GCWM/tests/test_example.py": {"test_ok"}}, expected_internal={"internal"}
        )


@pytest.mark.parametrize("change", ["remove", "rename", "duplicate"])
def test_api_log_rejects_changes_to_internal_sections(change):
    valid = "- **回归约束** [`test_ok`](GCWM/tests/test_example.py)\n\n"
    for name in sorted(INTERNAL_MECHANISMS):
        names = sorted(INTERNAL_MECHANISMS - {name})
        if change == "rename":
            names.append("renamed")
        elif change == "duplicate":
            names.extend([name, name])
        text = "".join(f"#### `{entry}`\n\n{valid}" for entry in names) + f"### `public`\n\n{valid}"
        with pytest.raises(AssertionError, match="internal mechanism heading"):
            _check_regression_links(text, {"GCWM/tests/test_example.py": {"test_ok"}})
