"""Typed records read from outside the process, their validation and their published JSON Schema.

Each record is declared once, as a typed class, and Pydantic validates it and exports its JSON
Schema from that one declaration (docs/decisions/2026-12-15-input-validation.md). A rule the schema
cannot express is a named validator here, never a check at a call site.
"""
from __future__ import annotations

import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, NotRequired, TypeVar

from pydantic import AfterValidator, ConfigDict, Field, TypeAdapter, ValidationError, with_config
from typing_extensions import TypedDict

from praxis.models import MARK, Complexity, Visibility, aware

T = TypeVar("T")

#: An exact commit: the one declaration of a head SHA's form.
SHA = re.compile(r"[0-9a-f]{40}")
#: Fail closed: a field the record does not declare refuses the record, and a value of the wrong
#: type is refused, never coerced, so the value validated is the value the ledger writes. A
#: dataclass instance is validated, not trusted.
CLOSED = ConfigDict(extra="forbid", strict=True, revalidate_instances="always")


def _whole(pattern: re.Pattern[str]) -> str:
    """A `fullmatch` pattern as the anchored form a schema `pattern` needs."""
    return f"^{pattern.pattern}$"


Name = Annotated[str, Field(min_length=1)]
Text = Annotated[str, Field(pattern=r"\S")]
Mark = Annotated[str, Field(pattern=_whole(MARK))]


def _distinct(values: list[T]) -> list[T]:
    if len(values) != len(set(values)):
        raise ValueError("items must be distinct")
    return values


def _aware(value: str | None) -> str | None:
    if value is not None and not aware(value):
        raise ValueError("needs an aware ISO time")
    return value


def _relative(path: str) -> str:
    if path.startswith("/") or ".." in path.split("/"):
        raise ValueError("files must be repository-relative")
    return path


Unique = Field(json_schema_extra={"uniqueItems": True})


@with_config(CLOSED)
class LaneRule(TypedDict):
    """One lane's scope: the complexities it drafts, the visibilities it may read, marks it declines."""
    lane: Name
    draft: Annotated[list[Complexity], Unique, AfterValidator(_distinct)]
    visibility: Annotated[list[Visibility], Unique, Field(min_length=1), AfterValidator(_distinct)]
    decline: NotRequired[Annotated[list[Mark], Unique, AfterValidator(_distinct)]]


@with_config(CLOSED)
class PolicyCell(TypedDict):
    """An annotation on one (model, complexity, visibility) cell; it never changes pairing."""
    model: Name
    complexity: Complexity
    visibility: Visibility
    ruling: NotRequired[str | None]
    ruled_at: NotRequired[Annotated[str | None, AfterValidator(_aware)]]
    validator_flag: NotRequired[str | None]


Order = Annotated[list[Name], Unique, Field(min_length=1), AfterValidator(_distinct)]


@with_config(CLOSED)
class WorkPolicySpec(TypedDict):
    """The operator's work policy: lane scopes and the draft and review orders over them."""
    lanes: Annotated[list[LaneRule], Field(min_length=1)]
    metadata: NotRequired[list[PolicyCell]]
    draft: Order
    review: Order


def _policy(policy: WorkPolicySpec) -> WorkPolicySpec:
    names = [rule["lane"] for rule in policy["lanes"]]
    if len(names) != len(set(names)):
        raise ValueError("duplicate work policy lane")
    if not set(policy["draft"]) | set(policy["review"]) <= set(names):
        raise ValueError("work policy order names an unknown lane")
    cells = [(c["model"], c["complexity"], c["visibility"]) for c in policy.get("metadata", [])]
    if not {cell[0] for cell in cells} <= set(names):
        raise ValueError("policy metadata names an unknown lane")
    if len(cells) != len(set(cells)):
        raise ValueError("duplicate policy metadata cell")
    return policy


WorkPolicy = Annotated[WorkPolicySpec, AfterValidator(_policy)]


@with_config(CLOSED)
class Adoption(TypedDict):
    """An existing pull request an item adopts instead of drafting."""
    pull: Annotated[int, Field(ge=1)]
    branch: Text
    head: Annotated[str, Field(pattern=_whole(SHA))]
    author_family: Text


def _distinct_marks(values: Sequence[str]) -> Sequence[str]:
    if len(values) != len(set(values)):
        raise ValueError("marks must be distinct lowercase names")
    return values


@with_config(CLOSED)
@dataclass(frozen=True)
class Issue:
    """A ledger item: one tracker issue's specification as intake admits it."""
    repo: Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?$")]
    issue: Annotated[int, Field(ge=1)]
    #: An empty `files` declares no edit surface: the route's gate is the bound.
    files: list[Annotated[Text, AfterValidator(_relative)]]
    checks: Annotated[list[Text], Field(min_length=1)]
    acceptance: Annotated[list[Text], Field(min_length=1)]
    visibility: Visibility
    complexity: Complexity
    priority: int = 99
    target_repo: Annotated[str, Field(pattern=r"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?$")] = ""
    #: The intake defaults the operator applied, recorded for measurement.
    defaults: Sequence[str] = ()
    #: The operator's classes for this item (e.g. `red_line`); a model row's `decline` never claims them.
    marks: Annotated[Sequence[Mark], AfterValidator(_distinct_marks)] = ()
    adopt: Adoption | None = None

    def specification(self) -> dict[str, Any]:
        """The validated record as the ledger writes it: the value checked is the value stored."""
        values = ISSUE.dump_python(self.validate(), mode="json")
        if self.adopt is None:
            del values["adopt"]
        return values

    def validate(self) -> Issue:
        """This item as the record, or a ValueError naming each failed field. Construction never
        refuses, so an intake batch refuses one malformed item, not all."""
        return validated(ISSUE, self)


def _issue(item: Issue) -> Issue:
    if item.adopt is not None and item.adopt["pull"] != item.issue:
        raise ValueError("adoption requires the item's pull number, branch, exact head and author family")
    if "/" not in item.repo and not item.target_repo:
        raise ValueError("short tracker keys require target_repo")
    return item


ISSUE: TypeAdapter[Issue] = TypeAdapter(Annotated[Issue, AfterValidator(_issue)])
WORK_POLICY: TypeAdapter[WorkPolicySpec] = TypeAdapter(WorkPolicy)
#: The published schemas, by file name; `tests/test_records.py` fails when a file drifts from its record.
SCHEMAS: dict[str, TypeAdapter[Any]] = {"work_policy.schema.json": WORK_POLICY,
                                        "ledger_item.schema.json": ISSUE}


def _location(loc: tuple[int | str, ...]) -> str:
    return "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in loc).lstrip(".")


def refusal(error: ValidationError) -> str:
    """Each failed field's path and rule, without the input value (it may be private text)."""
    return "; ".join(": ".join(filter(None, (_location(e["loc"]), e["msg"].removeprefix("Value error, "))))
                     for e in error.errors(include_url=False, include_input=False))


def validated(adapter: TypeAdapter[T], value: object) -> T:
    """`value` as the record, or a ValueError naming each failed field."""
    try:
        return adapter.validate_python(value)
    except ValidationError as error:
        raise ValueError(refusal(error)) from None


def schema(adapter: TypeAdapter[Any]) -> str:
    """The published JSON Schema text of one record."""
    body = {"$schema": "https://json-schema.org/draft/2020-12/schema", **adapter.json_schema()}
    return json.dumps(body, indent=2, sort_keys=True) + "\n"


def export(directory: Path) -> None:
    """Write every published schema; `python -m praxis.records DIR` (the package ships them)."""
    for name, adapter in SCHEMAS.items():
        (directory / name).write_text(schema(adapter))


if __name__ == "__main__":
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
