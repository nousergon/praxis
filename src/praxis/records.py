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
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, NotRequired, TypeVar, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    TypeAdapter,
    ValidationError,
    model_validator,
    with_config,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, PydanticCustomError, core_schema
from typing_extensions import TypedDict

T = TypeVar("T")

Complexity = Literal["low", "mid", "high"]
Visibility = Literal["public", "private"]
COMPLEXITIES: tuple[Complexity, ...] = get_args(Complexity)
VISIBILITIES: tuple[Visibility, ...] = get_args(Visibility)
#: A mark the operator's intake puts on an item (e.g. `red_line`), which a row's `decline` names.
MARK = re.compile(r"[a-z][a-z0-9_-]{0,31}")
#: An exact commit: the one declaration of a head SHA's form.
SHA = re.compile(r"[0-9a-f]{40}")
#: A commit as a person names it: 7 to 40 lowercase hex digits.
COMMIT = re.compile(r"[0-9a-f]{7,40}")
#: Every character `str.isspace` calls blank, spelled out: the shorthand `\s` means a different set
#: in Python, ECMA-262 and the validator's own engine, so the published schema and the runtime would
#: disagree about a value such as U+001C (`tests/test_records.py` checks this list against `isspace`).
BLANKS = (r"\u0009\u000a\u000b\u000c\u000d\u001c\u001d\u001e\u001f\u0020\u0085\u00a0"
          r"\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000")
#: A path that leaves the repository: absolute, or with a `..` segment.
#: The end of the value, read alike by Python's `re` and ECMA-262. `$` is not: in Python it also
#: matches before a final line feed, so `red_line\n` would pass as a mark there and nowhere else.
END = r"(?![\s\S])"
#: A path that leaves the repository: absolute, or with a `..` segment. `a/..\n` ends in the
#: segment `..\n`, which stays inside, as main read it.
ESCAPING_PATH = rf"^/|(^|/)\.\.(/|{END})"
REPO = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?")
TARGET_REPO = re.compile(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?")
#: Fail closed: a field the record does not declare refuses the record, and a value of the wrong
#: type is refused, never coerced, so the value validated is the value the ledger writes. A
#: dataclass instance is validated, not trusted.
CLOSED = ConfigDict(extra="forbid", strict=True, revalidate_instances="always")


def aware(value: object) -> bool:
    """An ISO time with a zone: the only form a dated window may take."""
    try:
        return isinstance(value, str) and datetime.fromisoformat(value).tzinfo is not None
    except ValueError:
        return False


def _whole(pattern: re.Pattern[str]) -> str:
    """A `fullmatch` pattern as the anchored form a schema `pattern` needs."""
    return f"^(?:{pattern.pattern}){END}"


def _distinct(values: Sequence[T]) -> Sequence[T]:
    if len(values) != len(set(values)):
        raise PydanticCustomError("unique_items", "items must be distinct")
    return values


@dataclass(frozen=True)
class _Unique:
    """Distinct items, declared once: `uniqueItems` in the published schema and the same refusal at
    runtime, so no field can carry one without the other."""

    def __get_pydantic_core_schema__(self, source: object, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.no_info_after_validator_function(self.check, handler(source))

    @staticmethod
    def check(values: Sequence[T]) -> Sequence[T]:
        return _distinct(values)

    def __get_pydantic_json_schema__(
            self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return {**handler(schema), "uniqueItems": True}


@dataclass(frozen=True)
class _Pattern:
    """A regex constraint declared once: its schema keyword and the same pattern at runtime. `whole`
    patterns must match the entire value (`pattern`); otherwise `reason` names a value the pattern
    must not match anywhere (`not: {pattern}`). The runtime searches with Python's `re`, as
    `jsonschema` does; the patterns use only syntax ECMA-262 reads the same way, and end a value at
    `END`, never `$`."""
    pattern: str
    reason: str = ""

    def _refusal(self, value: str) -> PydanticCustomError | None:
        found = re.search(self.pattern, value) is not None
        if not self.reason and not found:
            return PydanticCustomError("string_pattern_mismatch", "String should match pattern '{pattern}'",
                                       {"pattern": self.pattern})
        if self.reason and found:
            return PydanticCustomError("pattern_refused", "{reason}", {"reason": self.reason})
        return None

    def __get_pydantic_core_schema__(self, source: object, handler: GetCoreSchemaHandler) -> CoreSchema:
        def check(value: str) -> str:
            refusal = self._refusal(value)
            if refusal is not None:
                raise refusal
            return value
        return core_schema.no_info_after_validator_function(check, handler(source))

    def __get_pydantic_json_schema__(
            self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        constraint = {"not": {"pattern": self.pattern}} if self.reason else {"pattern": self.pattern}
        return {**handler(schema), **constraint}


def _integral(value: object) -> object:
    """A JSON number with no fraction is an integer, as Draft 2020-12's `integer` reads it (`1.0`)."""
    return int(value) if type(value) is float and value.is_integer() else value


UNIQUE = _Unique()
Name = Annotated[str, Field(min_length=1)]
#: Text with at least one character that is not blank.
Text = Annotated[str, Field(pattern=f"[^{BLANKS}]")]
Mark = Annotated[str, _Pattern(_whole(MARK))]
Sha = Annotated[str, _Pattern(_whole(SHA))]
RelativePath = Annotated[Text, _Pattern(ESCAPING_PATH, "files must be repository-relative")]
#: An integer; an integral JSON float (`1.0`) is that integer, as the published schema allows.
Whole = Annotated[int, BeforeValidator(_integral)]
Positive = Annotated[int, Field(ge=1), BeforeValidator(_integral)]


def _aware(value: str | None) -> str | None:
    if value is not None and not aware(value):
        raise ValueError("needs an aware ISO time")
    return value


@with_config(CLOSED)
class LaneScope(TypedDict):
    """A lane's scope: the complexities it drafts, the visibilities it may read, marks it declines.
    Both config entry points validate it: a model table row and a work policy lane."""
    draft: Annotated[list[Complexity], UNIQUE]
    visibility: Annotated[list[Visibility], UNIQUE, Field(min_length=1)]
    #: Any sequence, as the model table's Python entry point has always accepted a tuple here.
    decline: NotRequired[Annotated[Sequence[Mark], UNIQUE]]


@with_config(CLOSED)
class LaneRule(LaneScope):
    """One work policy lane: its name and scope."""
    lane: Name


@with_config(CLOSED)
class PolicyCell(TypedDict):
    """An annotation on one (model, complexity, visibility) cell; it never changes pairing."""
    model: Name
    complexity: Complexity
    visibility: Visibility
    ruling: NotRequired[str | None]
    ruled_at: NotRequired[Annotated[str | None, AfterValidator(_aware)]]
    validator_flag: NotRequired[str | None]


Order = Annotated[list[Name], UNIQUE, Field(min_length=1)]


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
    pull: Positive
    branch: Text
    head: Sha
    author_family: Text


@with_config(CLOSED)
@dataclass(frozen=True)
class Issue:
    """A ledger item: one tracker issue's specification as intake admits it."""
    repo: Annotated[str, _Pattern(_whole(REPO))]
    issue: Positive
    #: An empty `files` declares no edit surface: the route's gate is the bound.
    files: list[RelativePath]
    checks: Annotated[list[Text], Field(min_length=1)]
    acceptance: Annotated[list[Text], Field(min_length=1)]
    visibility: Visibility
    complexity: Complexity
    priority: Whole = 99
    target_repo: Annotated[str, _Pattern(_whole(TARGET_REPO))] = ""
    #: The intake defaults the operator applied, recorded for measurement.
    defaults: Sequence[str] = ()
    #: The operator's classes for this item (e.g. `red_line`); a model row's `decline` never claims them.
    marks: Annotated[Sequence[Mark], UNIQUE] = ()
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


#: The largest line number a location records (a signed 32-bit bound, as SARIF readers hold one).
LINE_MAX = 2**31 - 1
#: A line of a location; 0 stands for the whole file.
Line = Annotated[int, Field(ge=0, le=LINE_MAX), BeforeValidator(_integral)]
#: Why a structured location a gate or reviewer gave was not recorded (`adapters.locate`):
#: `not_changed` names a path the draft did not change, `over_cap` is past the cap of locations one
#: refusal records, `invalid_verdict` is a gate verdict that failed `GateVerdict` (its locations are
#: all lost, and the refusal records why).
DropReason = Literal["not_changed", "over_cap", "invalid_verdict"]
#: A reviewer's verdicts: `unclear` says the issue does not say what to change, so no draft can meet
#: it, and stops the item for an agent (`ledger.REASONS`).
VerdictKind = Literal["pass", "findings", "unclear"]
#: The findings contract: a model, never a loose dict. A field it does not declare refuses the whole
#: verdict, a value of the wrong type is refused, never coerced, and a parsed verdict cannot change.
CONTRACT = ConfigDict(extra="forbid", frozen=True, strict=True)


class Location(BaseModel):
    """One structured location in a refused draft, in the shape of a SARIF 2.1.0 physical location
    flattened to its file and region (`artifactLocation.uri`, `region.startLine`, `region.endLine`):
    a repository-relative path, exactly as Git names it, and its first and last line; lines 0-0
    stand for the whole file. A gate or reviewer gives it as data, read from its tools' own JSON
    (ruff `--output-format json`, basedpyright `--outputjson`, pytest junit); it is never read out
    of prose."""
    model_config = CONTRACT
    path: RelativePath
    startLine: Line
    endLine: Line

    @model_validator(mode="after")
    def _region(self) -> Location:
        if self.endLine < self.startLine or (self.startLine == 0) != (self.endLine == 0):
            raise ValueError("a location's lines run from startLine to endLine, or are both 0 for the file")
        return self


class Finding(BaseModel):
    """One review finding, in the shape of a SARIF result: its message, for people, and the
    locations it concerns, for the next brief (`adapters.locate`). Only `locations` locates."""
    model_config = CONTRACT
    message: Text
    locations: list[Location] = []


class ReviewVerdict(BaseModel):
    """A reviewer's answer, parsed only by `model_validate_json` (`verdict.review_verdict`); its JSON
    Schema is the credit transport's forced tool input and is shipped for a CLI's output schema."""
    model_config = CONTRACT
    #: The exact head reviewed; a CLI or chat reviewer must name it (`adapters.review`).
    head: Sha | None = None
    verdict: VerdictKind
    reason: Text
    findings: list[Finding] = []


class GateVerdict(BaseModel):
    """A red landing gate's verdict, the last line of its stdout, parsed only by
    `model_validate_json` (`adapters.gate_verdict`). `properties` is the SARIF property bag: a
    gate's own extras ride there and Praxis reads none of them."""
    model_config = CONTRACT
    failed_step: Text
    #: A precheck's own pass flag, carried on its red verdict; the gate's exit status decides red.
    ok: bool = False
    failing: list[str] = []
    detail: str = ""
    locations: list[Location] = []
    properties: dict[str, object] = {}


class DoneClaim(BaseModel):
    """A drafter's claim that the base already meets the issue's acceptance: its whole final answer,
    parsed only through `DRAFTER_ANSWER` (`adapters.drafter_answer`). `evidence` is for people;
    `locations` (a test is the lines of its function), `commits` and `pulls` are what the runner
    checks at the base (`adapters.done_evidence`)."""
    model_config = CONTRACT
    action: Literal["done"]
    evidence: Text
    locations: list[Location] = []
    commits: list[Annotated[str, _Pattern(_whole(COMMIT))]] = []
    pulls: list[Positive] = []


class Acceptance(BaseModel):
    """A proposed issue's one observable acceptance: a file, a named test (`path::test`), a
    command or an S3 object, and its expected result."""
    model_config = CONTRACT
    kind: Literal["file", "test", "command", "s3"]
    target: str
    expected: str


class ProposedIssue(BaseModel):
    """One replacement issue an agent job proposes: its title, each file to change with its
    instruction, the base files it reads, and its acceptance (`adapters.proposal_issue`)."""
    model_config = CONTRACT
    title: str
    changes: dict[str, str]
    inputs: list[str]
    acceptance: Acceptance


class Proposal(BaseModel):
    """An agent job's split (2 or more issues) or rewrite (one issue): its whole final answer,
    parsed only through `DRAFTER_ANSWER`."""
    model_config = CONTRACT
    action: Literal["split", "rewrite"]
    issues: list[ProposedIssue]
    reason: str = ""


#: A drafter's structured final answer when it changes nothing: a done claim or a proposal, told
#: apart by `action`. Anything else is not one (a `NO-CHANGE:` line says why it changed nothing).
DrafterAnswer = Annotated[DoneClaim | Proposal, Field(discriminator="action")]


@with_config(CLOSED)
class RejectedDraft(TypedDict):
    """A pushed draft that review or checks refused, as the runner records it in that refusal's
    history evidence: the one home of its identity and the locations its evidence gave, which the
    next draft or agent job of the item reads back (`ledger.Claim.rejected`), and the count of given
    locations not recorded, by reason. Never parsed from reason text, which carries the reviewer's or
    gate's own words."""
    head: Sha
    branch: Text
    locations: list[Location]
    dropped: dict[DropReason, Annotated[int, Field(ge=1)]]


ISSUE: TypeAdapter[Issue] = TypeAdapter(Annotated[Issue, AfterValidator(_issue)])
DRAFTER_ANSWER: TypeAdapter[DoneClaim | Proposal] = TypeAdapter(DrafterAnswer)
REJECTED_DRAFT: TypeAdapter[RejectedDraft] = TypeAdapter(RejectedDraft)
REJECTED_DRAFTS: TypeAdapter[list[RejectedDraft]] = TypeAdapter(list[RejectedDraft])
WORK_POLICY: TypeAdapter[WorkPolicySpec] = TypeAdapter(WorkPolicy)
LANE_SCOPE: TypeAdapter[LaneScope] = TypeAdapter(LaneScope)
#: The published schemas, by file name; `tests/test_records.py` fails when a file drifts from its record.
SCHEMAS: dict[str, TypeAdapter[Any]] = {"work_policy.schema.json": WORK_POLICY,
                                        "ledger_item.schema.json": ISSUE,
                                        "review_verdict.schema.json": TypeAdapter(ReviewVerdict),
                                        "gate_verdict.schema.json": TypeAdapter(GateVerdict),
                                        "drafter_answer.schema.json": DRAFTER_ANSWER}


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
