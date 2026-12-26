"""Typed records: the published schemas are generated from them, and each refusal names its field."""
import json
import re
from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from importlib.resources import files
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from praxis.records import (
    BLANKS,
    ISSUE,
    REVIEW_VERDICT_SCHEMA,
    SCHEMAS,
    WORK_POLICY,
    GateVerdict,
    Issue,
    Shipped,
    json_schema,
    schema,
    strict_violations,
    validated,
)
from praxis.verdict import VERDICT_TOOL

HEAD = "a" * 40


def item(**changes: Any) -> Issue:
    return replace(Issue("example/project", 1, ["src/example.py"], ["pytest"], ["Works"], "public", "low"),
                   **changes)


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_published_schema_is_generated_from_its_record(name: str) -> None:
    """The alarm for a hand-edited or stale schema: regenerate with `python -m praxis.records`."""
    assert files("praxis").joinpath(name).read_text() == schema(SCHEMAS[name])


def test_the_package_ships_exactly_the_registered_schemas() -> None:
    """One home for the shipped list: every `*.schema.json` in the package is a registered record
    (the wheel ships the package directory as it is), so none escapes the checks below."""
    shipped = {entry.name for entry in files("praxis").iterdir() if entry.name.endswith(".schema.json")}
    assert shipped == set(SCHEMAS)


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_every_shipped_answer_schema_is_in_the_strict_structured_output_subset(name: str) -> None:
    """The alarm for the class "a schema a model's structured-output facility refuses" (Codex CLI
    rejected the shipped review verdict schema for a defaulted key, then for a lookaround `pattern`).
    Each shipped file is walked; an answer schema may carry no keyword outside the explicit allowed
    list (`STRICT`), so the next unsupported keyword of any kind fails here, not in a live probe; and
    the verdict tool is handed the same schema the CLI is."""
    published = json.loads(files("praxis").joinpath(name).read_text())
    if SCHEMAS[name].answer:
        assert strict_violations(published) == []
    assert any(shipped.answer for shipped in SCHEMAS.values())
    assert {"reason", "findings"} <= set(REVIEW_VERDICT_SCHEMA["required"])
    assert VERDICT_TOOL["input_schema"] == REVIEW_VERDICT_SCHEMA == json.loads(
        files("praxis").joinpath("review_verdict.schema.json").read_text())


def test_the_strict_walk_names_each_violation_class() -> None:
    """Each rule of the subset is caught where it occurs, nested ones included, and the one
    generator refuses an answer schema that breaks any (a record with defaults and an open bag)."""
    loose = {"type": "object", "properties": {
        "head": {"type": "string", "default": None},
        "path": {"type": "string", "not": {"pattern": "^/"}},
        "findings": {"type": "array", "uniqueItems": True, "items": {
            "type": "object", "properties": {"m": {"type": "string", "minLength": 1}}}},
        "sha": {"type": "string", "pattern": "^(?=a)"}},
        "required": ["path"], "additionalProperties": False}
    assert strict_violations(loose) == [
        "#: required does not list every property",
        "#/properties/head: default is outside the strict subset",
        "#/properties/path: not is outside the strict subset",
        "#/properties/findings: uniqueItems is outside the strict subset",
        "#/properties/findings/items: additionalProperties is not false",
        "#/properties/findings/items: required does not list every property",
        "#/properties/findings/items/properties/m: minLength is outside the strict subset",
        "#/properties/sha: pattern is outside the strict subset"]
    assert strict_violations({"anyOf": [{"type": "object"}]}) == [
        "#: the root is not an object", "#/anyOf/0: additionalProperties is not false"]
    with pytest.raises(ValueError, match=r"answer schema outside the strict subset: .*default"):
        json_schema(Shipped(TypeAdapter(GateVerdict), answer=True))


def test_the_wire_schema_is_the_shape_and_the_record_keeps_every_value_constraint() -> None:
    """An answer schema drops its value constraints at every depth, and only those (a property
    named like a keyword stays); the record still refuses each dropped constraint on parse."""
    from praxis.records import ReviewVerdict, Sha, WireSchema
    shape = TypeAdapter(dict[str, ReviewVerdict]).json_schema(schema_generator=WireSchema)
    assert "pattern" not in json.dumps(shape) and "minimum" not in json.dumps(shape)
    assert json_schema(SCHEMAS["review_verdict.schema.json"])["properties"]["findings"]["items"] == {
        "$ref": "#/$defs/Finding"}
    named = TypedDict("named", {"pattern": Sha})  # noqa: UP013 (a field named like a keyword)
    assert TypeAdapter(named).json_schema(schema_generator=WireSchema)["properties"] == {
        "pattern": {"title": "Pattern", "type": "string"}}
    location: dict[str, Any] = {"path": "a.py", "startLine": 1, "endLine": 1}
    good: dict[str, Any] = {"head": HEAD, "verdict": "findings", "reason": "r",
                            "findings": [{"message": "m", "trigger": "t", "wrong_result": "w",
                                          "locations": [location]}]}
    ReviewVerdict.model_validate_json(json.dumps(good), context={"head": HEAD})
    refused: list[dict[str, Any]] = [
        {**good, "head": "A" * 40}, {**good, "head": HEAD + "\n"}, {**good, "reason": " \u3000"},
        {**good, "findings": [{**good["findings"][0], "message": "\t"}]},
        {**good, "findings": [{**good["findings"][0], "locations": [{**location, "path": "/a.py"}]}]},
        {**good, "findings": [{**good["findings"][0], "locations": [{**location, "path": "a/../../b"}]}]},
        {**good, "findings": [{**good["findings"][0], "locations": [{**location, "startLine": -1}]}]}]
    for bad in refused:
        with pytest.raises(ValidationError):
            ReviewVerdict.model_validate_json(json.dumps(bad), context={"head": HEAD})


def test_a_review_whose_context_counts_no_acceptance_line_checks_no_answer() -> None:
    """Review of strategy#62: a release review validates with no acceptance count, and a pass that
    volunteered an unmet answer was refused unmet_acceptance instead of checking none."""
    from praxis.records import ReviewVerdict
    volunteered: dict[str, Any] = {"head": HEAD, "verdict": "pass", "reason": "r", "findings": [],
                                   "acceptance": [{"line": 1, "met": False, "evidence": "e"}]}
    for context in ({"head": HEAD}, {"head": HEAD, "acceptance": 0}):
        ReviewVerdict.model_validate(volunteered, context=context)
    with pytest.raises(ValidationError, match="unmet"):
        ReviewVerdict.model_validate(volunteered, context={"head": HEAD, "acceptance": 1})


def test_a_valid_item_and_policy_pass() -> None:
    item(adopt={"pull": 1, "branch": "work/x", "head": HEAD, "author_family": "one"}).validate()
    policy = {"lanes": [{"lane": "a", "draft": ["low"], "visibility": ["public"]}],
              "draft": ["a"], "review": ["a"]}
    assert validated(WORK_POLICY, policy) == policy


@pytest.mark.parametrize(("changes", "reason"), [
    ({"checks": []}, "checks: List should have at least 1 item"),
    ({"acceptance": [" "]}, "acceptance[0]: String should match pattern"),
    ({"files": ["../x.py"]}, "files[0]: files must be repository-relative"),
    ({"files": ["/x.py"]}, "files[0]: files must be repository-relative"),
    ({"issue": 0}, "issue: Input should be greater than or equal to 1"),
    ({"priority": True}, "priority: Input should be a valid integer"),
    ({"visibility": "secret"}, "visibility: Input should be 'public' or 'private'"),
    ({"repo": "a/b/c"}, "repo: String should match pattern"),
    ({"repo": "tracker"}, "short tracker keys require target_repo"),
    ({"repo": "tracker", "target_repo": "owner"}, "target_repo: String should match pattern"),
    ({"marks": ("Red Line",)}, "marks[0]: String should match pattern"),
    ({"marks": ("red_line", "red_line")}, "marks: items must be distinct"),
    ({"adopt": {"pull": 2, "branch": "b", "head": HEAD, "author_family": "one"}},
     "adoption requires the item's pull number, branch, exact head and author family"),
    ({"adopt": {"pull": 1, "branch": "b", "head": "short", "author_family": "one"}},
     "adopt.head: String should match pattern"),
    ({"adopt": {"pull": 1, "branch": "b", "head": HEAD, "author_family": "one", "note": "x"}},
     "adopt.note: Extra inputs are not permitted"),
])
def test_invalid_item_names_its_field(changes: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValueError, match="^" + re.escape(reason)):
        item(**changes).validate()


def test_refusal_never_echoes_the_input_value() -> None:
    with pytest.raises(ValueError) as refused:
        item(checks=[], acceptance=[" private detail "], priority="private detail").validate()  # pyright: ignore[reportArgumentType]
    assert "private detail" not in str(refused.value)


def test_construction_never_refuses_so_one_bad_item_never_stops_a_batch() -> None:
    bad = item(checks=[])
    with pytest.raises(ValueError, match="checks"):
        bad.specification()


@pytest.mark.parametrize(("changes", "reason"), [
    ({"files": {"src/example.py"}}, "files: Input should be a valid list"),
    ({"checks": (b"true",)}, "checks: Input should be a valid list"),
    ({"checks": [b"true"]}, "checks[0]: Input should be a valid string"),
    ({"defaults": {"x"}}, "defaults: Input should be an instance of Sequence"),
    ({"priority": "1"}, "priority: Input should be a valid integer"),
    ({"adopt": {"pull": "1", "branch": "b", "head": HEAD, "author_family": "one"}},
     "adopt.pull: Input should be a valid integer"),
])
def test_strict_validation_refuses_a_value_it_would_coerce(changes: dict[str, Any], reason: str) -> None:
    """Coercion validated a converted copy while the original was written; strict mode refuses."""
    with pytest.raises(ValueError, match="^" + re.escape(reason)):
        item(**changes).validate()


def test_the_record_validated_is_the_record_written() -> None:
    original = item(defaults=["a"], marks=("red_line",))
    assert original.validate() == original
    assert json.loads(json.dumps(original.specification())) == {
        "repo": "example/project", "issue": 1, "files": ["src/example.py"], "checks": ["pytest"],
        "acceptance": ["Works"], "visibility": "public", "complexity": "low", "priority": 99,
        "target_repo": "", "defaults": ["a"], "marks": ["red_line"]}


#: One valid record per published schema, with every optional field present, so each field is mutated.
VALID: dict[str, dict[str, Any]] = {
    "ledger_item.schema.json": {
        "repo": "example/project", "issue": 1, "files": ["src/example.py", "docs/a b.md"],
        "checks": ["pytest"], "acceptance": ["Works"], "visibility": "public", "complexity": "low",
        "priority": 1, "target_repo": "owner/name", "defaults": ["complexity defaulted to mid"],
        "marks": ["red_line"], "adopt": {"pull": 1, "branch": "b", "head": HEAD, "author_family": "one"},
        "replacement": "a" * 64},
    "work_policy.schema.json": {
        "lanes": [{"lane": "a", "draft": ["low"], "visibility": ["public"], "decline": ["red_line"]}],
        "metadata": [{"model": "a", "complexity": "low", "visibility": "public", "ruling": "r",
                      "ruled_at": "2026-01-02T00:00:00+00:00", "validator_flag": "v"}],
        "draft": ["a"], "review": ["a"]},
    "review_verdict.schema.json": {
        "head": HEAD, "verdict": "findings", "reason": "r",
        "findings": [{"ruleId": "one_home", "message": "m", "trigger": "t", "wrong_result": "w",
                      "reproduce": "tests/test_a.py::test_b[x y]", "test": "test_b_is_one_home",
                      "locations": [{"path": "docs/a b.md", "startLine": 2, "endLine": 3}]}],
        "acceptance": [{"line": 1, "met": True, "evidence": "docs/a b.md:2"}]},
    "run_report.schema.json": {
        "kind": "canary", "canary": "landed", "ok": True,
        "probe": {"kind": "probe", "model": "m", "family": "f", "route": "resolved", "stop": "allowed",
                  "sent": True, "ok": True}},
    "gate_document.schema.json": {
        "outcome": "red", "failed_step": "lint", "failing": ["t"], "detail": "d",
        "locations": [{"path": "src/a.py", "startLine": 1, "endLine": 1}], "properties": {"k": "v"},
        "phases": {"install_s": 1.5, "ruff_s": 0.2, "basedpyright_s": 3.0, "pytest_s": 4.25}},
}
#: The other members of a tagged union whose VALID record is one member: each is mutated too.
MEMBERS: dict[str, list[dict[str, Any]]] = {
    "gate_document.schema.json": [
        {"outcome": "green", "steps": ["lint", "suite"], "checks": ["ruff check"], "properties": {"k": "v"}},
        {"outcome": "could_not_run", "could_not_run": "suite", "reason": "image build failed"}],
}
#: Values every field is set to in turn: blanks under each regex dialect's idea of whitespace,
#: escaping and near-escaping paths, mark, SHA and repository shapes, final line feeds (where
#: Python's `re`, which `jsonschema` uses, reads `$` differently from ECMA-262), integral and
#: fractional floats (Draft 2020-12 counts `1.0` as an integer), wrong types and the boundaries.
POOL: list[object] = [
    "", " ", "\t", "\x1c", "\x85", "\u00a0", "\u2028", "\u3000", "x", "\u00e9", "a" * 300,
    "../example.py", "/example.py", "a/../b", "a/..", "..", ".", "..example", "a..b/c", "a//b",
    "red_line", "Red Line", "r" * 33, "owner/name", "owner", "a/b/c", "a" * 40, "A" * 40, "a" * 39,
    "low", "huge", "public", "secret", "2026-01-02", "2026-01-02T00:00:00+00:00",
    "\n", "x\n", "red_line\n", "a" * 40 + "\n", "owner/name\n", "a/..\n", "a/../\n", "src/example.py\n",
    0, -1, 1, 2, 2**53, 0.0, 1.0, 2.0, -1.0, 1.5, True, None, [], {}, ["x"],
]
Path_ = tuple[str | int, ...]


def _mutations(value: object, path: Path_ = ()) -> list[tuple[Path_, object]]:
    """Every (path, replacement) the matrix tries: each pool value at each field and item, an
    unknown key on each object, each key removed, and each list emptied and given a duplicate."""
    found: list[tuple[Path_, object]] = [(path, candidate) for candidate in POOL] if path else []
    if isinstance(value, dict):
        record: dict[str, Any] = value  # pyright: ignore[reportUnknownVariableType]
        found.append(((*path, "unexpected"), "x"))
        for key, child in record.items():
            found.append(((*path, key), _DELETE))
            found.extend(_mutations(child, (*path, key)))
    elif isinstance(value, list) and value:
        items: list[Any] = value  # pyright: ignore[reportUnknownVariableType]
        found.append((path, [*items, items[0]]))
        found.extend(_mutations(items[0], (*path, 0)))
    return found


def _set(record: dict[str, Any], path: Path_, value: object) -> dict[str, Any]:
    changed = json.loads(json.dumps(record))
    target = changed
    for part in path[:-1]:
        target = target[part]
    if value is _DELETE:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return changed


_DELETE = object()


def _runtime_errors(name: str, record: dict[str, Any]) -> set[str]:
    """The runtime's refusal types; empty when it accepts."""
    try:
        SCHEMAS[name].adapter.validate_json(json.dumps(record), context={"head": HEAD})
    except ValidationError as error:
        return {e["type"] for e in error.errors()}
    return set()


@cache
def _published(name: str) -> Draft202012Validator:
    """The shipped schema file (not the record's export), checked once as a Draft 2020-12 schema."""
    published = json.loads(files("praxis").joinpath(name).read_text())
    Draft202012Validator.check_schema(published)
    return Draft202012Validator(published)


def _schema_refuses(name: str, record: dict[str, Any]) -> bool:
    return not _published(name).is_valid(record)  # pyright: ignore[reportUnknownMemberType]


def _disagreements(name: str, valid: dict[str, Any] | None = None) -> list[str]:
    """Each mutation on which the runtime and the published schema disagree. The runtime may refuse
    alone only by a named cross-field rule (`value_error`: a short key without target_repo, an
    adoption of another pull, an unknown lane, a naive time), which no schema can express. An answer
    schema is the shape alone (`records.WireSchema`), so there the runtime refuses each value
    constraint alone; the schema must still never refuse what the runtime accepts."""
    found: list[str] = []
    valid = VALID[name] if valid is None else valid
    for path, value in _mutations(valid):
        record = _set(valid, path, value)
        runtime, refused = _runtime_errors(name, record), _schema_refuses(name, record)
        if (SCHEMAS[name].answer and path in (
                ("findings", 0, "ruleId"), ("findings", 0, "reproduce"), ("findings", 0, "test"),
                ("acceptance",))
                and value is _DELETE):
            # The wire uses nullable required fields; the runtime also accepts them omitted.
            assert refused and not runtime
            continue
        if (refused and not runtime) or (runtime - {"value_error"} and not refused
                                         and not SCHEMAS[name].answer):
            found.append(f"{path}={value!r}: runtime {sorted(runtime) or 'accepts'}, "
                         f"schema {'refuses' if refused else 'accepts'}")
    return found


@pytest.mark.parametrize("name", sorted(VALID))
def test_the_runtime_and_the_published_schema_accept_the_same_valid_record(name: str) -> None:
    assert not _runtime_errors(name, VALID[name])
    assert not _schema_refuses(name, VALID[name])


@pytest.mark.parametrize("name", sorted(VALID))
def test_the_runtime_and_the_published_schema_refuse_the_same_records(name: str) -> None:
    """The alarm for schema drift, generated from each record's fields rather than listed: duplicate
    marks once passed the schema alone, and `../x` or a U+001C blank passed one side only."""
    assert _disagreements(name) == []


@pytest.mark.parametrize(("name", "valid"), [(n, m) for n, ms in MEMBERS.items() for m in ms])
def test_every_member_of_a_tagged_union_is_refused_alike_by_both(name: str, valid: dict[str, Any]) -> None:
    """A gate's green and could_not_run documents are held to the same drift alarm as its red one."""
    assert not _runtime_errors(name, valid) and not _schema_refuses(name, valid)
    assert _disagreements(name, valid) == []


@pytest.mark.parametrize(("path", "value"), [
    (("marks",), ["red_line", "red_line"]),
    (("files", 0), "../example.py"),
    (("files", 0), "/example.py"),
    (("files", 0), "\x1c"),
    (("checks", 0), "\x1c"),
    (("acceptance", 0), "\x1c"),
])
def test_the_reviewed_drift_cases_are_in_the_matrix_and_refused_by_both(path: Path_, value: object) -> None:
    name = "ledger_item.schema.json"
    assert (path, value) in _mutations(VALID[name])
    record = _set(VALID[name], path, value)
    assert _runtime_errors(name, record) and _schema_refuses(name, record)


def test_blanks_are_exactly_what_str_isspace_calls_blank() -> None:
    """Main refused a value `str.strip()` emptied; the spelled-out class keeps that meaning."""
    blank = re.compile(f"[{BLANKS}]")
    assert [c for c in map(chr, range(0x110000)) if c.isspace()] == [
        c for c in map(chr, range(0x110000)) if blank.fullmatch(c)]


@pytest.mark.parametrize(("value", "stored"), [(1.0, 1), (2.0, 2)])
def test_an_integral_json_float_is_the_integer_the_schema_allows(value: float, stored: int) -> None:
    record = {**VALID["ledger_item.schema.json"], "issue": value, "adopt": None}
    assert not _schema_refuses("ledger_item.schema.json", record)
    assert ISSUE.dump_python(ISSUE.validate_json(json.dumps(record)), mode="json")["issue"] == stored


@pytest.mark.parametrize("value", [1.5, True])
def test_a_fractional_or_boolean_issue_is_refused_by_both(value: object) -> None:
    record = _set(VALID["ledger_item.schema.json"], ("issue",), value)
    assert _runtime_errors("ledger_item.schema.json", record)
    assert _schema_refuses("ledger_item.schema.json", record)


@pytest.mark.parametrize(("path", "value", "refused"), [
    (("files", 0), "src/example.py\n", False),
    (("files", 0), "a/..\n", False),
    (("files", 0), "a/..", True),
    (("files", 0), "../example.py", True),
    (("marks", 0), "red_line\n", True),
    (("repo",), "owner/name\n", True),
    (("adopt", "head"), "a" * 40 + "\n", True),
])
def test_a_final_line_feed_ends_a_value_alike_in_both_contracts(
    path: Path_, value: str, refused: bool,
) -> None:
    """A filename may end in a line feed, as main allowed; a mark, key or SHA may not; a `..`
    segment is refused wherever it ends. The runtime and the shipped schema agree on each."""
    name = "ledger_item.schema.json"
    assert (path, value) in _mutations(VALID[name])
    record = _set(VALID[name], path, value)
    assert bool(_runtime_errors(name, record)) is refused
    assert _schema_refuses(name, record) is refused


@pytest.mark.parametrize("name", sorted(VALID))
def test_no_published_pattern_ends_a_value_with_dollar(name: str) -> None:
    """The alarm for the dialect gap: Python's `$` also matches before a final line feed and
    ECMA-262's does not, so a published pattern ends a value at `records.END` instead."""
    text = files("praxis").joinpath(name).read_text()
    assert all("$" not in pattern for pattern in re.findall(r'"pattern": "((?:[^"\\]|\\.)*)"', text))


def test_every_host_config_key_is_classified() -> None:
    """A key a running worker would read differently after a reload than at its start must say so:
    every key of the host configuration, and of each section `APPLY` classifies key by key, is
    either reloadable or restart-only, so a new key fails here until it chooses."""
    from typing import get_type_hints

    from praxis.records import ANY_KEY, APPLY, MODEL_ROW, HostConfigSpec

    hints = get_type_hints(HostConfigSpec)
    assert set(APPLY) == set(hints)
    for key, how in APPLY.items():
        if isinstance(how, str):
            assert how in {"reload", "restart"}, key
        else:
            assert set(how) == set(get_type_hints(hints[key])), key
            for name, inner in how.items():
                assert (key, name) == ("runner", "models") or inner in {"reload", "restart"}, name
    assert cast(Mapping[str, object], APPLY["runner"])["models"] == {ANY_KEY: MODEL_ROW}
    assert set(MODEL_ROW.values()) <= {"reload", "restart"}


def test_a_model_row_field_no_class_names_is_refused() -> None:
    """`models.check` takes no field `MODEL_ROW` does not classify, so every field a row may carry is
    reloadable or restart-only: a new row field fails here until it chooses."""
    from praxis.models import check
    from praxis.records import MODEL_ROW

    row = {"family": "f", "transport": "cli", "meter": "pace", "visibility": ["public"],
           "review_argv": ["m"]}
    assert set(check("m", row)) <= MODEL_ROW.keys()
    with pytest.raises(ValueError, match="invalid or incomplete row"):
        check("m", {**row, "unclassified": 1})


ROWS = {"chat": {"family": "f", "transport": "chat", "meter": "spend", "visibility": ["public"],
                 "target": "t", "provider": "p", "max_tokens": 4096},
        "cli": {"family": "g", "transport": "cli", "meter": "pace", "visibility": ["public"],
                "draft_argv": ["a"], "review_argv": ["a"]}}


def test_a_thinking_change_on_one_model_row_reloads_in_place() -> None:
    """2026-12-26: adding `thinking: low` to one chat row restarted the service, stopping drafting
    for minutes, because every `runner.models` change was restart-only. A row's thinking level is
    read when its call is made, so the change is reloadable and named down to the field."""
    from praxis.records import config_changes

    old = {"runner": {"models": ROWS}}
    new = {"runner": {"models": {**ROWS, "chat": {**ROWS["chat"], "thinking": "low"}}}}
    assert config_changes(old, new) == (["runner.models.chat.thinking"], [])


@pytest.mark.parametrize(("row", "field", "value"), [
    ("cli", "draft_argv", ["b"]), ("cli", "transport", "credit"), ("chat", "target", "u"),
    ("chat", "provider", "q"), ("cli", "router_key_env", {"K": "k"}), ("cli", "prompt", "arg"),
    ("cli", "unclassified", 1)])
def test_a_command_route_or_credential_change_on_a_model_row_restarts(
        row: str, field: str, value: object) -> None:
    """What chooses a row's command, route or credential, or a field no class names, stays
    restart-only beside a reloadable change in the same row."""
    from praxis.records import config_changes

    old = {"runner": {"models": ROWS}}
    new = {"runner": {"models": {**ROWS, row: {**ROWS[row], field: value, "decline": ["x"]}}}}
    assert config_changes(old, new) == ([f"runner.models.{row}.decline"], [f"runner.models.{row}.{field}"])


def test_a_model_row_added_or_removed_restarts() -> None:
    """A new or removed row brings or takes its transport, so it is restart-only."""
    from praxis.records import config_changes

    fewer = {"runner": {"models": {"chat": ROWS["chat"]}}}
    _, restart = config_changes(fewer, {"runner": {"models": ROWS}})
    assert "runner.models.cli.transport" in restart
    _, restart = config_changes({"runner": {"models": ROWS}}, fewer)
    assert "runner.models.cli.transport" in restart


def test_a_change_to_a_key_no_class_names_is_restart_only() -> None:
    """Unknown is never reloadable: a key outside `APPLY` is a restart."""
    from praxis.records import config_changes

    assert config_changes({"runner": {"slots": {"m": 1}}, "x": 1},
                          {"runner": {"slots": {"m": 2}}, "x": 2}) == (["runner.slots"], ["x"])
