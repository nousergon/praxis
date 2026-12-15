"""Typed records: the published schemas are generated from them, and each refusal names its field."""
import json
import re
from dataclasses import replace
from importlib.resources import files
from typing import Any

import jsonschema
import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from praxis.records import SCHEMAS, WORK_POLICY, Issue, schema, validated

HEAD = "a" * 40


def item(**changes: Any) -> Issue:
    return replace(Issue("example/project", 1, ["src/example.py"], ["pytest"], ["Works"], "public", "low"),
                   **changes)


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_published_schema_is_generated_from_its_record(name: str) -> None:
    """The alarm for a hand-edited or stale schema: regenerate with `python -m praxis.records`."""
    assert files("praxis").joinpath(name).read_text() == schema(SCHEMAS[name])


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


VALID_ITEM: dict[str, Any] = {"repo": "example/project", "issue": 1, "files": ["src/example.py"],
                              "checks": ["pytest"], "acceptance": ["Works"], "visibility": "public",
                              "complexity": "low", "marks": ["red_line"],
                              "adopt": {"pull": 1, "branch": "b", "head": HEAD, "author_family": "one"}}
VALID_POLICY: dict[str, Any] = {
    "lanes": [{"lane": "a", "draft": ["low"], "visibility": ["public"], "decline": ["red_line"]}],
    "metadata": [{"model": "a", "complexity": "low", "visibility": "public",
                  "ruled_at": "2026-01-02T00:00:00+00:00"}],
    "draft": ["a"], "review": ["a"]}
LANE = ("lanes", 0)


def _set(record: dict[str, Any], path: tuple[str | int, ...], value: object) -> dict[str, Any]:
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

#: Each constraint the published schema expresses, broken once; both validators must refuse it.
PARITY: list[tuple[str, tuple[str | int, ...], object]] = [
    ("ledger_item.schema.json", ("marks",), ["red_line", "red_line"]),
    ("ledger_item.schema.json", ("marks", 0), "Red Line"),
    ("ledger_item.schema.json", ("checks",), []),
    ("ledger_item.schema.json", ("acceptance", 0), " "),
    ("ledger_item.schema.json", ("issue",), 0),
    ("ledger_item.schema.json", ("issue",), True),
    ("ledger_item.schema.json", ("priority",), "1"),
    ("ledger_item.schema.json", ("visibility",), "secret"),
    ("ledger_item.schema.json", ("complexity",), "huge"),
    ("ledger_item.schema.json", ("repo",), "a/b/c"),
    ("ledger_item.schema.json", ("target_repo",), "owner"),
    ("ledger_item.schema.json", ("defaults", ), [3]),
    ("ledger_item.schema.json", ("files",), _DELETE),
    ("ledger_item.schema.json", ("note",), "x"),
    ("ledger_item.schema.json", ("adopt", "head"), "short"),
    ("ledger_item.schema.json", ("adopt", "pull"), 0),
    ("ledger_item.schema.json", ("adopt", "note"), "x"),
    ("work_policy.schema.json", (*LANE, "draft"), ["low", "low"]),
    ("work_policy.schema.json", (*LANE, "draft", 0), "huge"),
    ("work_policy.schema.json", (*LANE, "visibility"), []),
    ("work_policy.schema.json", (*LANE, "visibility"), ["public", "public"]),
    ("work_policy.schema.json", (*LANE, "decline"), ["red_line", "red_line"]),
    ("work_policy.schema.json", (*LANE, "decline", 0), "Red Line"),
    ("work_policy.schema.json", (*LANE, "lane"), ""),
    ("work_policy.schema.json", (*LANE, "transport"), "cli"),
    ("work_policy.schema.json", ("lanes",), []),
    ("work_policy.schema.json", ("draft",), ["a", "a"]),
    ("work_policy.schema.json", ("review",), []),
    ("work_policy.schema.json", ("metadata", 0, "visibility"), "secret"),
    ("work_policy.schema.json", ("metadata", 0, "note"), "x"),
    ("work_policy.schema.json", ("unexpected",), True),
]
VALID = {"ledger_item.schema.json": VALID_ITEM, "work_policy.schema.json": VALID_POLICY}


def _runtime_refuses(name: str, record: dict[str, Any]) -> bool:
    try:
        SCHEMAS[name].validate_json(json.dumps(record))
    except ValidationError:
        return True
    return False


def _schema_refuses(name: str, record: dict[str, Any]) -> bool:
    published = json.loads(files("praxis").joinpath(name).read_text())
    try:
        jsonschema.validate(record, published, cls=Draft202012Validator)
    except jsonschema.ValidationError:
        return True
    return False


@pytest.mark.parametrize("name", sorted(VALID))
def test_the_runtime_and_the_published_schema_accept_the_same_valid_record(name: str) -> None:
    assert not _runtime_refuses(name, VALID[name])
    assert not _schema_refuses(name, VALID[name])


@pytest.mark.parametrize(("name", "path", "value"), PARITY)
def test_the_runtime_and_the_published_schema_refuse_the_same_record(
    name: str, path: tuple[str | int, ...], value: object,
) -> None:
    """The alarm for schema drift: a constraint enforced only at runtime (duplicate marks passed the
    published schema) leaves an outside reader validating against a schema that admits it."""
    record = _set(VALID[name], path, value)
    assert _runtime_refuses(name, record)
    assert _schema_refuses(name, record)
