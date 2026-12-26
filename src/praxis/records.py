"""Typed records read from outside the process, their validation and their published JSON Schema.

Each record is declared once, as a typed class, and Pydantic validates it and exports its JSON
Schema from that one declaration (docs/decisions/2026-12-15-input-validation.md). A rule the schema
cannot express is a named validator here, never a check at a call site.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from graphlib import CycleError, TopologicalSorter
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Final, Literal, NotRequired, TypeVar, cast, get_args

import yaml
from nousergon_lib.github_app import CredentialConfig
from nousergon_lib.pr_rubric import IDS as RUBRIC_IDS
from nousergon_lib.pr_rubric import PASSES as RUBRIC_STATUSES
from nousergon_lib.pr_rubric import check_rubric
from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    JsonValue,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    model_validator,
    with_config,
)
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaMode, JsonSchemaValue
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
#: A replacement record's key (`Replacement.key`): the SHA-256 of its canonical JSON, in hex.
KEY = re.compile(r"[0-9a-f]{64}")
#: A commit as a person names it: 7 to 40 lowercase hex digits.
COMMIT = re.compile(r"[0-9a-f]{7,40}")
#: Every character `str.isspace` calls blank, spelled out: the shorthand `\s` means a different set
#: in Python, ECMA-262 and the validator's own engine, so the published schema and the runtime would
#: disagree about a value such as U+001C (`tests/test_records.py` checks this list against `isspace`).
BLANKS = (r"\u0009\u000a\u000b\u000c\u000d\u001c\u001d\u001e\u001f\u0020\u0085\u00a0"
          r"\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000")
#: The end of the value, read alike by Python's `re` and ECMA-262. `$` is not: in Python it also
#: matches before a final line feed, so `red_line\n` would pass as a mark there and nowhere else.
END = r"(?![\s\S])"
#: One path segment that is not `..`: empty, `.`, or any other run of non-slash characters. `..\n`
#: is such a segment, as main read it.
_SEGMENT = r"(?:[^/.][^/]*|\.(?:[^/.][^/]*)?|\.\.[^/]+)"
#: A path that stays in the repository, stated positively (the structured-output subset has no
#: `not`): at least one non-blank character, a first segment that is not empty (not absolute), and
#: no `..` segment anywhere.
RELATIVE_PATH = rf"^(?=[\s\S]*[^{BLANKS}]){_SEGMENT}(?:/{_SEGMENT}?)*{END}"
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
    """A regex constraint declared once: its schema `pattern` and the same pattern at runtime, which
    must match the entire value. `reason`, when given, is the refusal's message in place of the
    generic one. The runtime searches with Python's `re`, as `jsonschema` does; the patterns use
    only syntax ECMA-262 reads the same way, and end a value at `END`, never `$`."""
    pattern: str
    reason: str = ""

    def _refusal(self, value: str) -> PydanticCustomError | None:
        if re.search(self.pattern, value) is not None:
            return None
        if self.reason:
            return PydanticCustomError("pattern_refused", "{reason}", {"reason": self.reason})
        return PydanticCustomError("string_pattern_mismatch", "String should match pattern '{pattern}'",
                                   {"pattern": self.pattern})

    def __get_pydantic_core_schema__(self, source: object, handler: GetCoreSchemaHandler) -> CoreSchema:
        def check(value: str) -> str:
            refusal = self._refusal(value)
            if refusal is not None:
                raise refusal
            return value
        return core_schema.no_info_after_validator_function(check, handler(source))

    def __get_pydantic_json_schema__(
            self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return {**handler(schema), "pattern": self.pattern}


def _integral(value: object) -> object:
    """A JSON number with no fraction is an integer, as Draft 2020-12's `integer` reads it (`1.0`)."""
    return int(value) if type(value) is float and value.is_integer() else value


UNIQUE = _Unique()
Name = Annotated[str, Field(min_length=1)]
#: Text with at least one character that is not blank.
Text = Annotated[str, Field(pattern=f"[^{BLANKS}]")]
Mark = Annotated[str, _Pattern(_whole(MARK))]
Sha = Annotated[str, _Pattern(_whole(SHA))]
RelativePath = Annotated[str, _Pattern(RELATIVE_PATH, "files must be repository-relative")]
#: A test as pytest names it (its node id): a file, `::`, then the test, its class and parameters
#: included (`tests/test_x.py::TestY::test_z[a]`). One line, as pytest's report-log writes it.
NodeId = Annotated[str, _Pattern(rf"^[^:{BLANKS}][^:\n]*::[^:{BLANKS}][^\n]*{END}",
                                 "a test is cited by its pytest node id, path::name")]
#: A test function's name, as a draft defines it (`def test_...`) and the landing gate looks it up.
TEST_NAME = re.compile(r"test_[A-Za-z0-9_]+")
TestName = Annotated[str, _Pattern(_whole(TEST_NAME), "a test is named test_ then letters, digits or _")]
#: An integer; an integral JSON float (`1.0`) is that integer, as the published schema allows.
Whole = Annotated[int, BeforeValidator(_integral)]
Positive = Annotated[int, Field(ge=1), BeforeValidator(_integral)]
Key = Annotated[str, _Pattern(_whole(KEY))]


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
    #: Marks whose items this lane is the first reviewer of (e.g. `red_line`), ahead of the reversed
    #: drafting order (`run.review_chain`). `decline` binds a reviewer too: it never reviews such an item.
    review_first: NotRequired[Annotated[list[Mark], UNIQUE]]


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
    #: The tracker marker travels through intake and is stored only in the ledger key column.
    replacement: str | None = None
    #: Base files a drafter reads but never changes: the issue's `Required base files`
    #: (`issue_spec.required_base_files`). A writer otherwise reads only `files` and the
    #: repository's instructions (`credit_tools.execute`).
    inputs: Sequence[RelativePath] = ()

    @classmethod
    def from_refile(cls, repo: str, issue: int, key: str) -> Issue:
        """An intake reference. Admission resolves its specification before validation."""
        return cls(repo=repo, issue=issue, files=[], checks=[], acceptance=[],
                   visibility="private", complexity="low", replacement=key)

    def specification(self) -> dict[str, Any]:
        """The validated record as the ledger writes it: the value checked is the value stored."""
        values = ISSUE.dump_python(self.validate(), mode="json")
        del values["replacement"]
        if self.adopt is None:
            del values["adopt"]
        if not self.inputs:
            # An item with no base inputs keeps the specification it was stored with.
            del values["inputs"]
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
#: refusal records, `invalid_verdict` is a red gate whose document did not prove red (`GateDocument`; its
#: locations are all lost, and the refusal records why).
DropReason = Literal["not_changed", "over_cap", "invalid_verdict"]
#: A reviewer's verdicts: `unclear` says the issue does not say what to change, so no draft can meet
#: it, and stops the item for an agent (`reasons.REASONS`).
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


#: The most tests one verdict may name to reproduce its findings (`Finding.reproduce`), each run
#: under the landing gate's per-check time limit (`adapters.GitAdapters.refuted`).
MAX_REPRODUCE = 5


def is_test_code(path: str) -> bool:
    """Pure. Whether a repository path is test code, as pytest lays it out: under a top-level
    `tests/`, or a `test_*.py`, `*_test.py` or `conftest.py` module anywhere."""
    name = path.rsplit("/", 1)[-1]
    return (path.startswith("tests/") or name == "conftest.py"
            or (name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))))


def is_test_module(path: str) -> bool:
    """Pure. Whether a repository path is a test module pytest collects by default (`python_files`):
    a `test_*.py` or `*_test.py` file anywhere; never a `conftest.py`, fixture, data or package file,
    which is shared test setup rather than a test."""
    name = path.rsplit("/", 1)[-1]
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


class Finding(BaseModel):
    """One concrete defect a review found, in SARIF form: where it is, what triggers it and the
    wrong result it gives, with an optional reporting identifier. A point checked and found correct
    is not a finding."""
    ruleId: str | None = None
    message: Text
    locations: list[Location] = Field(description=(
        "Where the defect is: each a path changed in the diff or present at the head, and its "
        "lines; a finding is concrete only with a location whose startLine is 1 or more."))
    trigger: Text = Field(description="The input or state that triggers the defect.")
    wrong_result: Text = Field(description="What goes wrong when it is triggered.")
    #: 2026-12-23: a finding that a test fails, false at a head where the gate had run that test
    #: green, spent an item's last review round. A failing test is checked, never taken on trust:
    #: Praxis runs this node at the head, and a node that passes or does not exist refutes it.
    reproduce: NodeId | None = Field(default=None, description=(
        "When the wrong result is a failing test or check, the pytest node id that fails at this "
        "head; required when a location is test code."))
    #: 2026-12-25: a redraft failed review on the defect the round before had named, until the item's
    #: review rounds ran out. The next draft must define this test (`review_findings.finding_tests`), and the
    #: landing gate refuses one that does not, before review (`adapters.GitAdapters.draft_checks`).
    test: TestName | None = Field(default=None, description=(
        "The name of the regression test the next draft must add: one that fails on this defect, "
        "named for the failure it prevents (test_...). When the defect repeats one an earlier "
        "round named, give that name again."))

    @property
    def lines(self) -> list[Location]:
        """Every location naming a line (startLine 1 or more): where the finding is concrete. A
        finding may cite several, such as a generated copy where the failure shows and the source
        line that causes it; any one of them makes it concrete."""
        return [location for location in self.locations if location.startLine >= 1]

    @staticmethod
    def wire_fields(schema: dict[str, Any]) -> None:
        # Strict structured outputs represent an optional value as required and nullable.
        for optional in ("ruleId", "reproduce", "test"):
            schema["properties"][optional].pop("default", None)
            schema["required"].append(optional)

    model_config: ClassVar[ConfigDict] = {**CONTRACT, "json_schema_extra": wire_fields}


class AcceptanceAnswer(BaseModel):
    """A reviewer's answer to one numbered acceptance line (`issue_spec.acceptance_lines`): whether
    the change meets it, and the evidence from the diff."""
    model_config = CONTRACT
    line: Positive
    met: bool
    evidence: Text = Field(description=(
        "Where the diff shows the line met (a file and line), or what it lacks."))


class ReviewVerdict(BaseModel):
    """A reviewer's answer for the head supplied in validation context. Its JSON Schema is
    the credit tool input and the CLI output schema, with every field required (`STRICT`)."""
    #: The exact head reviewed; a CLI or chat reviewer must name it (`adapters.review`), null when the
    #: transport binds the head itself (the credit tool call).
    head: Sha | None
    verdict: VerdictKind
    reason: Text
    findings: list[Finding]
    #: 2026-12-25: an item closed as landed while the files its issue asked to change were still
    #: there. Each acceptance line the context counts (`acceptance`) is answered by its number, and
    #: only a verdict that meets every one may pass. A context that counts none (a release, proposal
    #: or requested review) checks no answer.
    acceptance: list[AcceptanceAnswer] = Field(default=[], description=(
        "Each numbered acceptance line, answered once by its number."))

    @staticmethod
    def wire_fields(schema: dict[str, Any]) -> None:
        # Strict structured outputs list every property as required.
        schema["properties"]["acceptance"].pop("default", None)
        schema["required"].append("acceptance")

    model_config: ClassVar[ConfigDict] = {**CONTRACT, "json_schema_extra": wire_fields}

    @model_validator(mode="after")
    def _check_verdict(self, info: ValidationInfo) -> ReviewVerdict:
        if self.verdict == "pass" and self.findings:
            raise ValueError("a pass verdict cannot have blocking findings")
        if self.verdict == "findings" and not self.findings:
            raise ValueError("a findings verdict gives at least one finding")
        context: dict[str, object] = info.context or {}
        # 2026-12-23: a findings verdict that argued each suspected point was correct and named no
        # defect spent a review round on a sound draft. A failing review of code names at least one
        # concrete defect, at a file and line; a proposal is text, so its findings have no line.
        if (self.verdict == "findings" and context.get("proposal") is not True
                and not any(finding.lines for finding in self.findings)):
            raise PydanticCustomError("unlocated_findings",
                                      "a findings verdict locates at least one finding at a file and line")
        if any(finding.reproduce is None and any(is_test_code(place.path) for place in finding.locations)
               for finding in self.findings):
            raise PydanticCustomError("unreproducible_findings",
                                      "a finding located in test code names the test that fails (reproduce)")
        if len({finding.reproduce for finding in self.findings} - {None}) > MAX_REPRODUCE:
            raise PydanticCustomError("unreproducible_findings",
                                      "a verdict names at most {most} tests to reproduce",
                                      {"most": MAX_REPRODUCE})
        expected = context.get("head")
        if expected is None or (self.head != expected and
                                not (self.head is None and context.get("head_bound") is True)):
            raise PydanticCustomError("wrong_head", "review did not name the exact head")
        lines = context.get("acceptance")
        if isinstance(lines, int) and lines and sorted(answer.line for answer in self.acceptance) != list(
                range(1, lines + 1)):
            raise PydanticCustomError("unanswered_acceptance",
                                      "a verdict answers each of the {lines} acceptance lines once, by its "
                                      "number", {"lines": lines})
        unmet = [answer.line for answer in self.acceptance if not answer.met]
        if self.verdict == "pass" and unmet and isinstance(lines, int) and lines:
            raise PydanticCustomError("unmet_acceptance",
                                      "a pass verdict cannot leave acceptance line {line} unmet",
                                      {"line": unmet[0]})
        return self


#: Why a reviewer call yielded no verdict (`adapters.GitAdapters.ask`, the one place each is decided):
#: the agent command failed (a CLI that rejects its output schema exits here), the transport's
#: envelope was malformed (no completed answer, a reply of the wrong shape), the answer broke the
#: findings contract, or it named another head; or the reviewer's model route could not be resolved
#: or reached (`process.RouteUnavailable`, the runner's: when no reviewer was reachable the item is
#: held uncounted, `run.Runner.review`). A verdict whose named test (`Finding.reproduce`) passes or
#: does not exist at the head is `refuted`: a refuted finding never turns a verdict into a pass, so
#: the whole verdict is none and another reviewer decides. A reproduction the landing gate's sandbox
#: could not run is the runner's (`reproduction_could_not_run`: the item is held uncounted).
#: The runner counts each (`invalid_verdicts`), except a reviewer refused for payment
#: (`credit_closed`, `credit.PaymentRefused`): that is its lane's budget stop, never a fault
#: (`run.Runner.review`).
VerdictRefusal = Literal["command_failed", "malformed_envelope", "contract_refused", "wrong_head",
                         "route_unavailable", "refuted", "reproduction_could_not_run", "credit_closed",
                         "unanswered_acceptance", "unmet_acceptance"]
#: The verdict checks recorded under their own code (`verdict.verdict_refusal`); every other broken
#: contract is `contract_refused`.
OWN_CODE_REFUSALS: tuple[VerdictRefusal, ...] = ("wrong_head", "unanswered_acceptance", "unmet_acceptance")


class Refused(BaseModel):
    """A reviewer call that yielded no verdict: its reason code and masked detail, for a
    `refuted` verdict the findings its tests disproved, whole, and for a reproduction that could not
    run the landing gate's own reason code (`gate_reason_code`), which says whose fault it was
    (`HOST_FAULT_GATE_CODES`)."""
    model_config = CONTRACT
    code: VerdictRefusal
    detail: str
    refuted: list[Finding] = []
    gate_reason_code: GateReasonCode | None = None




Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class GatePhases(BaseModel):
    """Where a landing gate run's seconds went once it held its host permit (the wait is the run
    record's `queue_seconds`): the draft's environment (`install_s`, `gate.GateRunner.install`) and
    each check by name. A phase that did not run is null. The phases are parts of the run, so their
    sum never exceeds it (2026-12-24: runs doubled under load and no record said which part)."""
    model_config = CONTRACT
    install_s: Seconds | None = None
    ruff_s: Seconds | None = None
    basedpyright_s: Seconds | None = None
    pytest_s: Seconds | None = None


#: A gate run's phases, in run order: each is `GatePhases.<name>_s`.
GATE_PHASES = ("install", "ruff", "basedpyright", "pytest")


class GateVerdict(BaseModel):
    """A red landing gate's document (exit 1): the step that failed and what it found.
    `properties` is the SARIF property bag: a gate's own extras ride there and Praxis reads none."""
    model_config = CONTRACT
    outcome: Literal["red"]
    failed_step: Text
    failing: list[str] = []
    detail: str = ""
    locations: list[Location] = []
    properties: dict[str, object] = {}
    phases: GatePhases = GatePhases()


class GatePassed(BaseModel):
    """A green landing gate's document (exit 0): the steps it ran, at least one. Only this document
    with exit 0 is green (`adapters.gate_document`); `properties` is the SARIF property bag."""
    model_config = CONTRACT
    outcome: Literal["green"]
    steps: Annotated[list[Text], Field(min_length=1)]
    #: The test modules the `tests` step ran green at this head: every test in them passed there.
    tests: list[RelativePath] = []
    #: Each static check that step ran green, in words: the repository's own, then the issue's commands.
    checks: list[Text] = []
    properties: dict[str, object] = {}
    phases: GatePhases = GatePhases()


#: Why a gate's stdout proved no outcome (`adapters.gate_document`): it wrote no document, a document
#: that failed `GateDocument`, or one whose `outcome` disagrees with its exit status. The needs_fix
#: entry it causes carries it as `evidence.gate_refusal`, and the daily record counts it from there.
GateRefusal = Literal["verdict_missing", "verdict_invalid", "verdict_exit_mismatch"]


GateReasonCode = Literal[
    GateRefusal,
    "gate_execution_failed",
    "gate_index_unreachable",
    "gate_out_of_memory",
    "gate_permit_wait_expired",
    "gate_runtime_download",
    "gate_step_failed",
    "spot_worker_unavailable",
]
GATE_REASON_CODES: tuple[GateReasonCode, ...] = get_args(GateReasonCode)
#: The gate reason codes that are the host's or the network's, never the draft's, wherever the gate
#: ran (`process.runner_fault`): `gate_index_unreachable`, the operator's package index (or the host
#: of a pinned source archive the base declares, never one the draft added: `gate.fetch_plan`) timed
#: out, refused or dropped the connection, or answered 5xx or 429 (`gate.install_failure`,
#: `gate.unreachable`). Such a failure never stops or counts against an item: it goes back to ready
#: uncounted and its lane rests (`setup_hold`); only `run.HOST_FAULT_LIMIT` in a row at one head
#: park it for a person, uncounted.
HOST_FAULT_GATE_CODES: tuple[GateReasonCode, ...] = ("gate_index_unreachable",)


class GateNoVerdict(BaseModel):
    """A landing gate's document when it could not judge the draft (any exit other than 0 or 1): the step
    that could not run, and why."""
    model_config = CONTRACT
    outcome: Literal["could_not_run"]
    could_not_run: Text
    reason: str
    reason_code: GateReasonCode | None = None
    phases: GatePhases = GatePhases()


#: A landing gate's whole stdout, told apart by its explicit `outcome` tag (a discriminated union,
#: JSON Schema `oneOf` with `const`), never by which keys it happens to carry.
GateDocument = Annotated[GateVerdict | GatePassed | GateNoVerdict, Field(discriminator="outcome")]
#: The gate document's `outcome` each exit status must carry; any other status is `could_not_run`.
GATE_OUTCOMES: dict[int, str] = {0: "green", 1: "red"}


class CredentialFailure(BaseModel):
    """The GitHub App credential helper's refusal or failed mint (`nousergon_lib.github_app`, whose
    one sanitized event per request names them): its outcome and stable reason code, never a token."""
    model_config = CONTRACT
    outcome: Literal["refused", "mint_failed"]
    reason: Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")]

    @property
    def code(self) -> str:
        """The needs_fix reason code (`reasons.REASONS`) and the fact key's lead."""
        return f"credential_{self.outcome}"


class GitHubOutage(BaseModel):
    """GitHub's own failure to answer a call (`github.GitHubError.outage`): a rate limit (429, or 403
    with GitHub's rate-limit headers) or a server error (5xx), with when GitHub says to call again
    (`retry-after`, else `x-ratelimit-reset`) as epoch seconds, when it said. Never the item's."""
    model_config = CONTRACT
    status: Annotated[int, Field(ge=400, le=599)]
    throttled: bool
    retry_at: float | None = None


class StepFailure(BaseModel):
    """A child adapter step that failed, as its whole stdout (`process.run_step`): the failure's
    summary from the exception object (`process.failure_summary`), never read from stderr, and the
    landing gate's refusal code when its document proved no outcome (`process.CommandFailed`), the
    credential helper's refusal when a Git command's token was refused or not minted, and GitHub's
    own failure when a GitHub call was refused for its rate limit or failed on GitHub's side."""
    model_config = CONTRACT
    failure: str
    gate_refusal: GateRefusal | None = None
    reason_code: GateReasonCode | None = None
    credential: CredentialFailure | None = None
    github: GitHubOutage | None = None


class DoneClaim(BaseModel):
    """A drafter's claim that the base already meets the issue's acceptance: its whole final answer,
    parsed only through `DRAFTER_ANSWER` (`adapters.drafter_answer`). `evidence` is for people;
    `locations` (a test is the lines of its function), `commits` and `pulls` are what the runner
    checks at the base (`adapters.done_evidence`), and `tests` the tests that prove it, each of which
    the landing gate must run and pass before the item closes (`run.unproven`)."""
    model_config = CONTRACT
    action: Literal["done"]
    evidence: Text
    locations: list[Location] = []
    commits: list[Annotated[str, _Pattern(_whole(COMMIT))]] = []
    pulls: list[Positive] = []
    tests: list[NodeId] = []


#: The runner records each refusal from `run.unproven` and the daily report counts it.
DoneRefusal = Literal["no_cited_test", "range_mismatch", "no_diff", "no_test_report", "no_tests_selected",
                      "cited_test_not_passed", "check_unreadable"]
#: A test's outcome in one gate run: `passed` only when its call passed and no phase failed (an
#: unexpected pass of an expected failure is `xpassed`); `skipped` when it never ran its call.
TestOutcome = Literal["passed", "failed", "skipped", "xpassed"]


class DoneCheck(BaseModel):
    """A green done gate's checked range, Git tree diff result and cited test outcomes."""
    model_config = CONTRACT
    since: Sha
    head: Sha
    changed: bool
    passed: Literal[True]
    measures: dict[str, object] = {}
    report: str | None = None
    selected: int | None = None
    tests: dict[str, TestOutcome | Literal["not_selected"]] | None = None


#: What pytest's report-log (`pytest-reportlog`, JSON Lines) calls each line; the gate's record of
#: the tests it ran. A line of another kind refuses the report: an unknown is never read as a pass.
ReportType = Literal["SessionStart", "SessionFinish", "CollectReport", "WarningMessage"]
#: pytest's own lines: Praxis declares only what it reads, and ignores the rest of each.
REPORT_LOG = ConfigDict(extra="ignore", frozen=True, strict=True)


class PhaseReport(BaseModel):
    """One test phase's line in the gate's report-log (`$report_type` `TestReport`)."""
    model_config = REPORT_LOG
    report_type: Literal["TestReport"] = Field(alias="$report_type")
    nodeid: str
    when: Literal["setup", "call", "teardown"]
    outcome: Literal["passed", "failed", "skipped"]
    #: Set on the report of a test marked as an expected failure.
    wasxfail: str | None = None


class OtherReport(BaseModel):
    """A report-log line that is not a test phase; Praxis reads nothing from it."""
    model_config = REPORT_LOG
    report_type: ReportType = Field(alias="$report_type")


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


class ReplacementPolicy(BaseModel):
    """The original item's policy inherited by its reviewed children."""
    model_config = CONTRACT
    visibility: Visibility = "private"
    complexity: Complexity = "low"
    priority: Whole = 99
    marks: Annotated[list[Mark], UNIQUE] = Field(default_factory=list)


class ReplacementSpecification(TypedDict):
    files: list[str]
    checks: list[str]
    acceptance: list[str]


class Replacement(BaseModel):
    """The reviewed issue and its target. The tracker renders it for people and carries its key."""
    model_config = CONTRACT
    repo: Annotated[str, _Pattern(_whole(REPO))]
    issue: ProposedIssue
    policy: ReplacementPolicy | None = None
    created_files: list[RelativePath] | None = None

    def key(self) -> str:
        """The SHA-256 of canonical JSON. Records written before policy keep their original key."""
        canonical = json.dumps(self.model_dump(mode="json", exclude_none=True),
                               sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def acceptance(self) -> str:
        """The acceptance, each change's instruction and each base file read, as Markdown."""
        item = self.issue
        kind, target = item.acceptance.kind, item.acceptance.target.strip()
        expected = item.acceptance.expected
        text = (f"Done when the {kind} `{target}` has this result: {expected.strip()}\n\n"
                "### Implementation\n" + "\n".join(
                    f"- `{path}`: {instruction.strip()}" for path, instruction in item.changes.items()))
        if item.inputs:
            text += "\n\n### Required base files\n" + "\n".join(f"- `{path}`" for path in item.inputs)
        return text

    def body(self) -> str:
        """The issue body people read, rendered from this record alone."""
        created = set(self.created_files or ())
        files = "\n".join(
            f"- `{path}`" + (" (create)" if path in created else "") for path in self.issue.changes
        )
        target = self.issue.acceptance.target.strip()
        return (f"Repo: {self.repo}\n\n## Files\n{files}\n\n## Checks\n- `{target}`"
                f"\n\n## Acceptance\n{self.acceptance()}")

    def specification(self) -> ReplacementSpecification:
        """The ledger item's files, checks and acceptance (`Issue`), from this record alone."""
        return {"files": list(self.issue.changes), "checks": [self.issue.acceptance.target.strip()],
                "acceptance": [self.acceptance()]}

    def ledger_item(self, repo: str, issue: int) -> Issue:
        """Resolve an intake reference entirely from the stored record."""
        policy = self.policy or ReplacementPolicy()
        return Issue(repo=repo, issue=issue, target_repo="" if self.repo == repo else self.repo,
                     visibility=policy.visibility, complexity=policy.complexity,
                     priority=policy.priority, marks=policy.marks, inputs=list(self.issue.inputs),
                     **self.specification())


class FiledIssue(BaseModel):
    """One tracker issue and the key of the typed record it was filed from."""
    model_config = CONTRACT
    issue: Positive
    key: Key


class FileReceipt(BaseModel):
    """A confirmed close and the one-to-one mapping from replacement keys to tracker issues."""
    model_config = CONTRACT
    filed: Literal[True]
    issues: Annotated[list[FiledIssue], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_issues(self) -> FileReceipt:
        if (len({item.issue for item in self.issues}) != len(self.issues)
                or len({item.key for item in self.issues}) != len(self.issues)):
            raise ValueError("a receipt needs a distinct issue and key for each replacement")
        return self


#: Why the runner did not admit a filed proposal's issues (`run.Runner.admit_filed`): the receipt is
#: not a `FileReceipt`, its keys are not the keys sent, or a key's stored record is absent, is not a
#: `Replacement`, or is not the record the key names (`Ledger.replacements`). Counted daily as
#: `refused_drafts.replacement_refusals`.
ReplacementRefusal = Literal["receipt_invalid", "key_dropped", "record_missing", "record_invalid",
                             "record_mismatch"]


class ReplacementRefused(ValueError):
    """A filed issue could not be admitted by its key."""

    def __init__(self, reason: ReplacementRefusal) -> None:
        super().__init__(reason)
        self.reason: ReplacementRefusal = reason


#: Leads the refusal of a draft or landing whose review rubric answers are missing or do not pass
#: the fleet check (`nousergon_lib.pr_rubric`), so the ledger counts it as `rubric_incomplete`.
RUBRIC_INCOMPLETE: Literal["rubric_incomplete"] = "rubric_incomplete"


class RubricAnswer(BaseModel):
    """One review rubric line's answer. Its ids, statuses and rules live in `nousergon_lib.pr_rubric`,
    which checks them; the schema names them for the drafter."""
    model_config = CONTRACT
    status: Annotated[str, Field(json_schema_extra={
        "enum": [name for name, passes in RUBRIC_STATUSES.items() if passes]})]
    evidence: Text


def rubric_block(rubric: Mapping[str, RubricAnswer]) -> str:
    """Pure. The answers as the pull request body's fenced `yaml` rubric block."""
    answers = {name: answer.model_dump() for name, answer in rubric.items()}
    dumped = yaml.safe_dump({"rubric": answers}, sort_keys=False, allow_unicode=True, width=1_000_000)
    return f"```yaml\n{dumped}```"


def _rubric_answered(rubric: dict[str, RubricAnswer]) -> dict[str, RubricAnswer]:
    if problems := check_rubric(rubric_block(rubric)):
        raise ValueError("; ".join(problems))
    return rubric


#: Every rubric line answered with a passing status and evidence (`nousergon_lib.pr_rubric`).
Rubric = Annotated[dict[str, RubricAnswer], AfterValidator(_rubric_answered),
                   Field(json_schema_extra={"propertyNames": {"enum": list(RUBRIC_IDS)}})]
RUBRIC: TypeAdapter[dict[str, RubricAnswer]] = TypeAdapter(Rubric)


class ChangeAnswer(BaseModel):
    """A drafter's final answer when it changed files: the review rubric answered for its change, and
    each listed file it left unchanged with its reason, parsed only through `DRAFTER_ANSWER`. The pull
    request body carries the rubric (`pull_body`)."""
    model_config = CONTRACT
    action: Literal["change"]
    rubric: Rubric
    #: Each listed file the change leaves unchanged, with why; the reviewer judges each reason
    #: (`adapters.untouched`). A listed file left unchanged and not named here fails the draft.
    untouched: dict[RelativePath, Text] = Field(default_factory=dict[str, str])


#: The fields of a pushed draft that review and landing read, beyond its head and drafter family. The
#: runner copies them from the draft step into the item's payload, a review step with no valid verdict
#: persists exactly these (`run.ReviewUnavailable.retry`), and a resumed draft restores them
#: (`adapters.GitAdapters.resume`): one list, so no field landing reads is lost on a resume.
PUSHED_DRAFT: Final = ("branch", "base", "target", "gated_tests", "gated_checks", "rubric", "untouched")


#: The `PUSHED_DRAFT` fields a draft states only when it has some.
OPTIONAL_PUSHED: Final = ("untouched",)


def pushed_draft(record: Mapping[str, Any]) -> dict[str, Any]:
    """Pure. The `PUSHED_DRAFT` fields `record` holds."""
    return {key: record[key] for key in PUSHED_DRAFT if key in record}


def landable(record: Mapping[str, Any]) -> bool:
    """Pure. Whether a persisted pushed draft holds every `PUSHED_DRAFT` field landing reads, its
    rubric valid. A record written before a field existed is not one: resuming it would push a draft
    whose landing must refuse (`pull_body`), so it is drafted anew."""
    if any(key not in record for key in PUSHED_DRAFT if key not in OPTIONAL_PUSHED):
        return False
    try:
        RUBRIC.validate_python(record["rubric"])
    except ValidationError:
        return False
    return True


def pull_body(message: str, rubric: object) -> str:
    """The pull request body: the draft's commit message, a blank line, then its rubric block, checked
    whole by `nousergon_lib.pr_rubric` before anything is opened. A missing or failing rubric raises
    a `ValueError` led by `RUBRIC_INCOMPLETE`; no pull request is opened without one."""
    try:
        answers = RUBRIC.validate_python(rubric)
    except ValidationError as error:
        raise ValueError(f"{RUBRIC_INCOMPLETE}: {refusal(error)}") from None
    body = f"{message.rstrip()}\n\n{rubric_block(answers)}"
    if problems := check_rubric(body):
        raise ValueError(f"{RUBRIC_INCOMPLETE}: {'; '.join(problems)}")
    return body


#: A drafter's structured final answer: a change's rubric, or, when it changes nothing, a done claim
#: or a proposal, told apart by `action`. Anything else is not one (a `NO-CHANGE:` line says why it
#: changed nothing).
DrafterAnswer = Annotated[ChangeAnswer | DoneClaim | Proposal, Field(discriminator="action")]


class ProbeReport(BaseModel):
    """`praxis-run --probe MODEL`: one model's turn-on evidence (`models.probe`): its route as
    resolved or refused, its family, its stop as the runner reads it, whether a round trip was
    sent, and whether all of that is what was asked."""
    model_config = CONTRACT
    kind: Literal["probe"]
    model: str
    family: str | None
    route: str
    stop: str
    sent: bool
    ok: bool


class CanaryReport(BaseModel):
    """`praxis-run --canary MODEL`: the probe with a round trip, then one item end to end
    (`models.canary`); ok only when it landed."""
    model_config = CONTRACT
    kind: Literal["canary"]
    probe: ProbeReport
    canary: str
    ok: bool


class CycleReport(BaseModel):
    """`praxis-run`'s worker pass: its lane, outcome and the reason it recorded (the day's metrics
    are in the `sweep_day` table, their one home)."""
    model_config = CONTRACT
    kind: Literal["cycle"]
    lane: str
    result: str
    reason: str
    #: Adapter children whose failure could not be classified during this pass.
    unclassified_child_failures: int = Field(default=0, ge=0)
    #: The landing gate run spool after the pass's last drain: its files and the oldest one's age.
    spool_files: int | None = None
    oldest_spool_age_seconds: float | None = None
    #: When GitHub said to call again, as epoch seconds, after a pass it rate-limited: the slot rests
    #: until then (`process.work`).
    retry_at: float | None = None


#: What `praxis-run --result-file PATH` writes: one document, told apart by `kind`.
RunReport = Annotated[ProbeReport | CanaryReport | CycleReport, Field(discriminator="kind")]


@with_config(CLOSED)
class RejectedDraft(TypedDict):
    """The identity and structured locations of a pushed draft that review or checks refused."""
    head: Sha
    branch: Text
    locations: list[Location]
    dropped: dict[DropReason, Annotated[int, Field(ge=1)]]


class ReviewStepResult(ReviewVerdict):
    """A review verdict returned alongside metadata from the adapter step."""
    family: str | None = None
    usage: dict[str, object] | None = None
    model: str | None = None
    proposal_checked: bool = False
    locations: list[Location] = []
    dropped: dict[DropReason, Annotated[int, Field(ge=1)]] = {}
    rejected: RejectedDraft | None = None


def _legacy_rejected_draft(value: object) -> object:
    """Older history carried an aggregate reporting field."""
    if not isinstance(value, dict):
        return value
    record: dict[str, Any] = value  # pyright: ignore[reportUnknownVariableType]
    return {key: item for key, item in record.items() if key != "rules"}


RejectedDraftRecord = Annotated[RejectedDraft, BeforeValidator(_legacy_rejected_draft)]


#: A full repository name, `owner/name`: the key of a route and of the tracker.
FULL_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
FullRepo = Annotated[str, _Pattern(_whole(FULL_REPO))]
#: An absolute path on the operator's host (no `..` segment), never a default this package ships.
HostPath = Annotated[str, _Pattern(rf"^(?:/{_SEGMENT})+{END}", "paths must be absolute")]
#: A program and its arguments.
Argv = Annotated[list[Text], Field(min_length=1)]
#: The route keys that are settings. Every other key of `Route` configures a route step kind,
#: and each such kind is registered with its implementation in `host.STEPS`, which renders its
#: hook, dispatches it and qualifies it (`tests/test_host.py` holds the two sets equal). A route
#: step is added to `Route` and to `host.STEPS` in one change, so a host can never configure a step
#: this package cannot run: until then the closed record refuses it.
ROUTE_SETTINGS = frozenset({"base", "target", "public", "trailer", "policy_file", "authority_inventory",
                            "review_only"})


#: The steps a route's landing gate runs on this host (`gate.GateRunner`), each one that no CI run can
#: stand in for: `publication` and `credentials` scan the draft before it is pushed, since a pushed
#: fact or secret is already public or exposed when CI sees it, and `tests` runs the repository's own
#: fast checks on the draft before a push, so a draft its CI would refuse goes back to its writer
#: (the drafter's own loop) instead of becoming a red pull request, and on a done claim, which opens
#: no pull request for CI to run on: ruff where the repository configures it, over the changed Python
#: files, and pytest over the tests they touch, in a virtualenv installed from the draft's own
#: `pyproject.toml`, every draft-written line under bubblewrap (`gate.GateRunner`). What CI runs is
#: graded by the target branch's own required checks (`github.required_checks`), never a list here.
GateStep = Literal["publication", "credentials", "tests"]
#: A directory prefix in the repository: it ends in `/`, since `tests` would also select `tests_old/`.
RootPath = Annotated[str, _Pattern(rf"^(?=[\s\S]*/{END})" + RELATIVE_PATH[1:],
                                   "test roots must be repository-relative directories ending in /")]


#: A package extra's name, as PEP 685 normalises it.
Extra = Annotated[str, _Pattern(r"^[a-z0-9]+(?:[-_.][a-z0-9]+)*" + END, "extras are normalised names")]


@with_config(CLOSED)
class RouteGate(TypedDict):
    """A route's landing gate (`gate.host`), run on this host: its steps in gate order, the test
    roots CI collects, and the extras the draft is installed with (default `dev`): the ones the
    repository's own CI installs, so its checks see the same environment."""
    steps: Annotated[list[GateStep], UNIQUE, Field(min_length=1)]
    test_roots: NotRequired[list[RootPath]]
    extras: NotRequired[Annotated[list[Extra], UNIQUE, Field(min_length=1)]]


@with_config(CLOSED)
class Route(TypedDict):
    """One target repository's route. Only what differs from the default is written: the base and
    target branch default to `main`."""
    base: NotRequired[Text]
    target: NotRequired[Text]
    #: A public repository: a public-only model may draft for it when the issue text passes.
    public: NotRequired[bool]
    trailer: NotRequired[Text]
    #: The landing gate step (`host.STEPS["gate"]`).
    gate: NotRequired[RouteGate]
    #: Lands under `policy`: opened with its red-line trailer and auto-merge on (`host.STEPS["queue"]`).
    queue: NotRequired[bool]
    #: Set when the target expects a policy file. A missing declared file is a refusal.
    policy_file: NotRequired[RelativePath]
    #: Optional authority export kept alongside the target's own code and read at its base.
    authority_inventory: NotRequired[RelativePath]
    #: The repository is checked out and its pull requests may be reviewed through the review list,
    #: but no item targeting it is admitted or drafted (`drafted`).
    review_only: NotRequired[bool]


def drafted(routes: Mapping[str, Route]) -> list[str]:
    """The routed repositories an item may target: every route but a `review_only` one."""
    return [repo for repo, route in routes.items() if not route.get("review_only")]


@with_config(CLOSED)
class AppIdentity(TypedDict):
    """Which GitHub App the host acts as and where its credentials are kept (an SSM parameter name
    prefix, never a value); `nousergon_lib.github_app.CredentialConfig` validates them."""
    owner: Text
    ssm_prefix: Text
    region: NotRequired[Text]


@with_config(CLOSED)
class Interfaces(TypedDict):
    """What another installer puts on the host and Praxis only calls: named here, checked by
    qualification, never installed or imported by Praxis."""
    #: The model registry file the router itself runs from, passed to its resolver, so Praxis
    #: resolves exactly the router's rows. Its one home: no path under `state_root` stands in for it.
    router_registry: HostPath
    #: systemd units another installer runs that the worker needs active (e.g. the egress proxy).
    services: NotRequired[list[Text]]


#: An S3 object, or a prefix when it ends in `/`, written `s3://bucket/key`.
S3Url = Annotated[str, _Pattern(rf"^s3://[a-z0-9.-]+/[^{BLANKS}]*{END}")]
#: A dollar amount: finite and never negative.
Usd = Annotated[float, Field(ge=0, allow_inf_nan=False)]


@with_config(CLOSED)
class Pacing(TypedDict):
    """The pace a plan window or credit line is spent at (`budget.evaluate`)."""
    pace_cap_percent: Annotated[float, Field(ge=0, le=100)]
    pace_hours: Annotated[float, Field(gt=0)]
    daily_allowance_points: Annotated[float, Field(ge=0, le=100)]


@with_config(CLOSED)
class CreditLine(TypedDict):
    """A recurring prepaid line: the ledger snapshot its proxy publishes, and the line itself. A
    snapshot counts only when it names one of the line's monthly periods with this ceiling."""
    snapshot: S3Url
    ceiling_microusd: Annotated[int, Field(gt=0)]
    #: Each period starts at 00:00Z on this day of a month (1-28, present in every month).
    period_start_day: Annotated[int, Field(ge=1, le=28)]


@with_config(CLOSED)
class SpendLine(TypedDict):
    """One model row's monthly dollar line (UTC calendar month) and where its reading is published.
    `provider_billing` reads one object of the provider's billed cents for the month;
    `expense_rollup` reads `<reading>YYYY-MM.json`, a cost rollup whose `provider` row is the line;
    `own_receipts` reads nothing outside Praxis: valid only where Praxis's own receipts are the whole
    spend on the line, one routed chat row on Praxis's exclusive router credential (`_own_receipts`),
    so no other consumer spends on it and the row's receipts are the whole reading."""
    source: Literal["provider_billing", "expense_rollup", "own_receipts"]
    reading: NotRequired[S3Url]
    provider: NotRequired[Name]
    monthly_line_usd: Usd
    reserve_usd: Usd
    #: A reading older than this is unknown spend, never headroom.
    max_age_hours: Annotated[float, Field(gt=0, le=48)]


def _spend_line(line: SpendLine) -> SpendLine:
    if (line["source"] == "expense_rollup") != ("provider" in line):
        raise ValueError("an expense rollup line names its provider row, and only it does")
    if (line["source"] == "own_receipts") == ("reading" in line):
        raise ValueError("an own_receipts line reads no published object, and every other line does")
    if line["source"] == "expense_rollup" and not line.get("reading", "").endswith("/"):
        raise ValueError("an expense rollup reading is a prefix ending in /")
    return line


@with_config(CLOSED)
class BudgetInputs(TypedDict):
    """Where the budget step reads each meter's evidence (`budget.host_meters`)."""
    pacing: Pacing
    #: The plan's weekly usage window reading (the `draft` pace meter).
    plan_usage: S3Url
    #: The review line's credit ledger (the `review` pace meter), where a model has the `credit` meter.
    credit: NotRequired[CreditLine]
    #: Dollar lines by the model row whose meter they are.
    lines: dict[Name, Annotated[SpendLine, AfterValidator(_spend_line)]]


@with_config(CLOSED)
class AlertKey(TypedDict):
    """One (component, condition) the alert intake does not act on: the operator's exception."""
    component: Name
    condition: Name


@with_config(CLOSED)
class AlertIntakeSpec(TypedDict):
    """The alert intake pass (`alerts.run_alert_intake`): the alert log, the published observability
    registry it resolves senders against, and how condition issues are labelled on the tracker."""
    #: The durable alert log prefix (`dt=YYYY-MM-DD/` partitions of `nousergon.alert.v1` records).
    log: S3Url
    #: The published registry prefix: one YAML row per component.
    registry: S3Url
    #: The label the intake lists its issues by; the author it owns them as.
    label: Name
    author: Name
    #: Labels of a condition whose owning repository Praxis serves, and of one a person routes.
    ready_labels: Annotated[list[Name], UNIQUE, Field(min_length=1)]
    person_label: Name
    priority_label: Name
    exceptions: Annotated[list[AlertKey], Field(default_factory=list[AlertKey])]
    #: False reports what the pass would file, reopen and close, and writes nothing.
    apply: bool
    #: The repository the condition issues live on, when not the host's `tracker`. Their keys are
    #: read from the issues there, so moving the work tracker without this files every firing
    #: condition again on the new one; naming the old one keeps them.
    tracker: NotRequired[FullRepo]


def _prefixes(spec: AlertIntakeSpec) -> AlertIntakeSpec:
    if not (spec["log"].endswith("/") and spec["registry"].endswith("/")):
        raise ValueError("the alert log and the registry are prefixes ending in /")
    return spec


@with_config(CLOSED)
class MetricsSpec(TypedDict):
    """The tick's measurement pass (`metrics.tick`): its declared conditions, page record and alert
    source."""
    #: The component the page record is the check of (`<component>-metrics`).
    component: Name
    #: Conditions added to, or replacing by name, praxis's packaged defaults (`DEFAULT_CONDITIONS`):
    #: the place for a condition whose action names a private fact. The set in force is
    #: `declared_conditions`, validated with the host configuration, so a condition that could never
    #: fire refuses the file before it is deployed.
    alert_conditions: NotRequired[AlertConditions]
    #: The console page record the pass rewrites, and the page a message links to.
    page: S3Url
    link: Annotated[str, _Pattern(rf"^https://[^{BLANKS}]+{END}")]
    #: The alert source every condition publishes under.
    source: Name
    #: Where the ledger's whole history is published once a day (`history.publish`); absent, nowhere.
    history: NotRequired[S3Url]


@with_config(CLOSED)
class AlertCondition(TypedDict):
    """One declared alert condition over the measurement pass's facts (`metrics.evaluate`): the
    registered fact at `metric` (`METRICS`) compared with exactly one of `above`, `at_least`,
    `below` or `equals`, as its shape allows. A map fact sums its entries whose name matches `match` (default
    every entry), or pages each one (`each`); `rest` takes the matching entries no other condition
    on the same map names. An unmeasured fact pages `<name>-unmeasured` with `unmeasured_action`,
    else a generic restore action: missing data is never quiet."""
    metric: Name
    above: NotRequired[float]
    at_least: NotRequired[float]
    below: NotRequired[float]
    equals: NotRequired[str | bool | int]
    match: NotRequired[Text]
    each: NotRequired[bool]
    rest: NotRequired[bool]
    #: Conditions this one silences for the same subject while it fires (a higher level).
    supersedes: NotRequired[list[Name]]
    unmeasured_action: NotRequired[Text]
    dedup_minutes: Positive
    action: Text


MetricShape = Literal["number", "numbers", "text", "flag"]


@dataclass(frozen=True)
class Metric:
    """One fact the measurement pass emits (`metrics.facts`) that a condition may name: its value's
    shape (a number, a map of subject to number, a text or a flag) and, when another step's report
    carries it, the `Signals` part that configures that step."""
    shape: MetricShape
    step: Literal["alerts"] | None = None


#: The measurement pass's metric registry, the one list of names a condition may compare: each is
#: emitted by `metrics.facts` (None when unmeasured). A condition naming any other metric, or
#: comparing one against another shape, refuses the host file as it loads.
METRICS: dict[str, Metric] = {
    "setup_holds_1h": Metric("numbers"), "budget_used_pct": Metric("numbers"),
    "chain_24h": Metric("numbers"), "needs_fix_24h": Metric("numbers"),
    "credential_tick": Metric("numbers"), "lane_unlanded_usd": Metric("numbers"),
    "lane_spend_stops_24h": Metric("numbers"), "base_checks_red_24h": Metric("numbers"),
    "claims_past_lease": Metric("number"), "claims_without_worker": Metric("number"),
    "run_ends_unpublished": Metric("number"), "runs_unended": Metric("number"),
    "stall_minutes": Metric("number"), "completed_prev_day": Metric("number"),
    "budget_least_used_pct": Metric("number"),
    "pending_merge_oldest_minutes": Metric("number"), "specification_failure_pct": Metric("number"),
    "pending_merge_armed_oldest_minutes": Metric("number"), "pending_unread_seconds": Metric("number"),
    "merge_hold_unconfirmed": Metric("number"), "unapproved_merges": Metric("number"),
    "ledger_unbalanced": Metric("number"), "ledger_items_lost": Metric("number"),
    "waiting_for_person": Metric("number"), "waiting_for_person_oldest_hours": Metric("number"),
    "files_busy": Metric("number"), "files_busy_oldest_minutes": Metric("number"),
    "review_request_oldest_minutes": Metric("number"),
    "gate_runs_age_minutes": Metric("number"), "gate_runs.quarantined": Metric("number"),
    "runner.unclaimable_agent_jobs": Metric("number"),
    "retention.state_bytes": Metric("number"), "retention.gate_cache.over_bytes": Metric("number"),
    "intake.outcome": Metric("text"), "intake.stale needs_fix": Metric("number"),
    "intake.undraftable": Metric("numbers"), "same_reason_stop_run": Metric("numbers"),
    "unannounced_stops": Metric("numbers"),
    "alert_intake.status": Metric("text", "alerts"), "alert_intake.window.current": Metric("flag", "alerts"),
    "alert_intake.refused": Metric("numbers", "alerts"),
    "alert_intake.open_per_key_max": Metric("number", "alerts"),
    "alert_intake.legacy_open": Metric("number", "alerts"),
}
#: The comparisons a condition makes, exactly one each.
COMPARISONS = ("above", "at_least", "below", "equals")
#: The comparisons and map selectors each shape admits.
_SHAPE_KEYS: dict[MetricShape, frozenset[str]] = {
    "number": frozenset({"above", "at_least", "below"}),
    "numbers": frozenset({"above", "at_least", "below", "match", "each", "rest"}),
    "text": frozenset({"equals"}), "flag": frozenset({"equals"})}
_EQUALS: dict[MetricShape, type] = {"text": str, "flag": bool}


def _condition(spec: AlertCondition) -> AlertCondition:
    if sum(key in spec for key in COMPARISONS) != 1:
        raise ValueError("a condition compares with exactly one of above, at_least, below or equals")
    metric = METRICS.get(spec["metric"])
    if metric is None:
        raise ValueError(f"a condition names {spec['metric']}, which the measurement pass never emits")
    extra = {*COMPARISONS, "match", "each", "rest"} & set(spec) - _SHAPE_KEYS[metric.shape]
    if extra or ("equals" in spec and type(spec["equals"]) is not _EQUALS[metric.shape]):
        raise ValueError(f"a condition compares {spec['metric']}, a {metric.shape}, in a way it cannot hold")
    try:
        re.compile(spec.get("match", ""))
    except re.error:
        raise ValueError("a condition's match does not compile") from None
    return spec


AlertConditions = Annotated[dict[Name, Annotated[AlertCondition, AfterValidator(_condition)]], Field()]
ALERT_CONDITIONS: TypeAdapter[dict[str, AlertCondition]] = TypeAdapter(AlertConditions)


@cache
def default_conditions() -> dict[str, AlertCondition]:
    """praxis's packaged alert conditions (`alert_conditions.yaml`): every condition whose name,
    window, bound and action carry no private fact."""
    text = files("praxis").joinpath("alert_conditions.yaml").read_text(encoding="utf-8")
    return validated(ALERT_CONDITIONS, yaml.safe_load(text))


def declared_conditions(signals: Signals) -> dict[str, AlertCondition]:
    """The alert conditions in force: the packaged defaults whose metrics a configured step
    measures, then the host's own by name. Refused unless every condition's metric is measured
    here and every `supersedes` names a condition in force, with no cycle (a self-reference
    included): over a DAG, the conditions no other firing one supersedes always fire."""
    spec = signals.get("metrics")
    if spec is None:
        return {}
    measured = {name for name, metric in METRICS.items() if metric.step is None or metric.step in signals}
    own = spec.get("alert_conditions", {})
    conditions = {**{n: c for n, c in default_conditions().items() if c["metric"] in measured}, **own}
    for name, condition in sorted(conditions.items()):
        if condition["metric"] not in measured:
            raise ValueError(f"alert_conditions: {name} reads {condition['metric']}, whose step is off")
        if missing := set(condition.get("supersedes", [])) - set(conditions):
            raise ValueError(f"alert_conditions: {name} supersedes {sorted(missing)}, not in force")
    if not conditions:
        raise ValueError("alert_conditions: the measurement pass declares no condition")
    try:  # a DAG keeps each firing set's maximal conditions, so suppression never silences them all
        TopologicalSorter({n: c.get("supersedes", []) for n, c in conditions.items()}).prepare()
    except CycleError as error:
        raise ValueError(f"alert_conditions: supersedes forms a cycle {error.args[1]}") from None
    return conditions


def _signals(signals: Signals) -> Signals:
    declared_conditions(signals)
    return signals


@with_config(CLOSED)
class Signals(TypedDict):
    """The inputs of the host's budget step, alert intake and measurement pass; each step whose
    input is absent is not configured (no meter known, no intake, no measurement)."""
    budget: NotRequired[BudgetInputs]
    alerts: NotRequired[Annotated[AlertIntakeSpec, AfterValidator(_prefixes)]]
    metrics: NotRequired[MetricsSpec]


#: A systemd directive name (`Slice`, `MemoryMax`) the operator adds to the worker unit.
SystemdKey = Annotated[str, _Pattern(r"^[A-Z][A-Za-z]+$")]
#: A memory cap as Praxis renders it into `MemoryHigh=`/`MemoryMax=`: a positive whole number of
#: bytes, or of KiB, MiB, GiB or TiB with a K, M, G or T suffix (base 1024, as systemd reads it).
#: systemd also reads a percentage of RAM, `infinity`, a fraction and the P and E suffixes; a cap in
#: any of those forms is refused, so every cap is a byte count that can be compared and reserved.
#: The size suffixes a cap may carry, each 1024 times the one before it.
SUFFIXES: Final = "KMGT"
#: The largest cap any unit takes. The kernel counts a cap in pages and reads one at its page-counter
#: maximum as no limit at all; this stays far below that, so every cap rendered is a finite bound.
CAP_CEILING: Final = "1T"


def _scaled(number: str, suffix: str) -> int:
    """`number` units of `suffix` (none, or one of `SUFFIXES`) in bytes."""
    return int(number) * (1024 ** (SUFFIXES.index(suffix) + 1) if suffix else 1)


#: At most this many digits before the suffix: as many as the ceiling has in bytes, so the parser
#: never converts an unbounded digit string.
SIZE_DIGITS: Final = len(str(_scaled(CAP_CEILING[:-1], CAP_CEILING[-1])))
SIZE: Final = re.compile(rf"([1-9][0-9]{{0,{SIZE_DIGITS - 1}}})([{SUFFIXES}]?)")
SIZE_REFUSAL: Final = (f"a memory cap is a whole number of at most {SIZE_DIGITS} digits with an "
                       f"optional {', '.join(SUFFIXES[:-1])} or {SUFFIXES[-1]} suffix; "
                       "no percentage, fraction or infinity")
#: The smallest `high` and `max` the deploy and beat units' caps take, so a configuration cannot cap
#: them below what they need to start; a cap under one page rounds to nothing, which throttles (as
#: `high`) or kills (as `max`) on every charge. The worker's floor follows its slots instead
#: (`SERVE_ALLOWANCE`). The deploy unit settles an open
#: activation and builds the next release under the cap its candidate set, so its floors sit above
#: the whole measured peak of a cold build and render (870.6 MiB, reclaimable cache included): even
#: all of it unreclaimable is never throttled. The beat floor is an unmeasured backstop above an
#: idle interpreter.
CAP_FLOORS: Final[Mapping[str, Mapping[Literal["high", "max"], str]]] = MappingProxyType({
    "deploy": MappingProxyType({"high": "1G", "max": "1536M"}),
    "beat": MappingProxyType({"high": "64M", "max": "64M"})})
#: The serve process's allowance beside one slot: a worker cap's `high` and `max` each hold at least
#: `runner.slot_memory_mib` plus this, so its first slot starts unthrottled.
SERVE_ALLOWANCE: Final = "128M"
#: Each `caps` key and the directive it renders; the worker's `service` map may not also set them.
CAP_DIRECTIVES: Final[Mapping[Literal["high", "max"], str]] = MappingProxyType(
    {"high": "MemoryHigh", "max": "MemoryMax"})


def size_bytes(value: str) -> int:
    """The bytes a `MemorySize` names; the one parser of the cap syntax."""
    match = SIZE.fullmatch(value)
    if match is None:
        raise ValueError(SIZE_REFUSAL)
    number, suffix = match.groups()
    return _scaled(number, suffix)


MemorySize = Annotated[str, _Pattern(_whole(SIZE), SIZE_REFUSAL)]


def _unknown(value: object, keys: Sequence[str], where: str) -> None:
    """Refuse a mapping with a key outside `keys`, naming `where` and never the key."""
    if isinstance(value, dict) and not set(cast(dict[object, object], value)) <= set(keys):
        raise ValueError(f"unknown key in {where}")


def _capped(unit: str) -> WrapValidator:
    """A unit's cap validator: no key but `high` and `max`, then `high <= max`, the unit's floor and
    the ceiling, all compared as bytes."""
    def check(value: object, handler: ValidatorFunctionWrapHandler) -> UnitCap:
        _unknown(value, tuple(CAP_DIRECTIVES), f"systemd.caps.{unit}")
        cap = cast(UnitCap, handler(value))
        high, top = size_bytes(cap["high"]), size_bytes(cap["max"])
        if high > top:
            raise ValueError("a unit's memory cap has high above max")
        for key, floor in CAP_FLOORS.get(unit, {}).items():
            if size_bytes(cap[key]) < size_bytes(floor):
                raise ValueError(f"the {unit} unit's memory cap has {key} below its {floor} floor")
        if top > size_bytes(CAP_CEILING):
            raise ValueError(f"a unit's memory cap is above the {CAP_CEILING} ceiling")
        return cap
    return WrapValidator(check)


@with_config(CLOSED)
class UnitCap(TypedDict):
    """One unit's memory bounds: `high` throttles and reclaims (`MemoryHigh=`), `max` is the hard
    limit past which the kernel kills it (`MemoryMax=`)."""
    high: MemorySize
    max: MemorySize


@with_config(CLOSED)
class UnitCaps(TypedDict):
    """The memory caps rendered into each unit `praxis deploy --render` writes; a unit without one
    renders none."""
    worker: NotRequired[Annotated[UnitCap, _capped("worker")]]
    deploy: NotRequired[Annotated[UnitCap, _capped("deploy")]]
    beat: NotRequired[Annotated[UnitCap, _capped("beat")]]


def _units(value: object) -> object:
    _unknown(value, tuple(UnitCaps.__annotations__), "systemd.caps")
    return value


Caps = Annotated[UnitCaps, BeforeValidator(_units)]


@with_config(CLOSED)
class Systemd(TypedDict):
    """What Praxis adds to the units it renders (`praxis deploy --render`), beside the `deploy`
    section that `nousergon_lib.host_deploy` owns and validates: directives for the worker unit's
    [Unit] and [Service] sections (dependencies, slice, CPU and stop bounds) and each unit's memory
    cap. A directive Praxis sets itself is refused (`deploy.SET`), and the memory directives a
    `caps.worker` entry renders are refused beside it (`CAP_DIRECTIVES`). `deploy_paths` are
    further paths the deploy unit may write, each skipped where absent: while a host's cutover from
    Praxis's own deployer is open, either deployer may run under the other's loaded unit, and that
    deployer fetched into a checkout outside the release root."""
    unit: NotRequired[dict[SystemdKey, Text]]
    service: NotRequired[dict[SystemdKey, Text]]
    caps: NotRequired[Caps]
    deploy_paths: NotRequired[list[HostPath]]


def _systemd(spec: Systemd) -> Systemd:
    clash = sorted(set(CAP_DIRECTIVES.values()) & spec.get("service", {}).keys())
    if clash and "worker" in spec.get("caps", {}):
        raise ValueError("caps.worker and service both set " + ", ".join(clash))
    return spec


@with_config(CLOSED)
class IntakeSettings(TypedDict):
    """Tracker admission policy (`intake.Config`): labels from highest to lowest priority."""
    ready_label: Text
    priority_labels: list[Text]
    urgent_labels: NotRequired[list[Text]]
    stale_after_hours: Positive
    unpushable: NotRequired[list[Text]]
    frozen_list: NotRequired[RelativePath]
    frozen_adoption_note: NotRequired[Text]
    max_issue_size: NotRequired[Positive]
    #: Repositories besides an issue's target whose code every writer can read, so an issue may name
    #: them (`issue_spec.foreign_repository`); every other repository an issue names refuses it.
    readable_repos: NotRequired[list[FullRepo]]


@with_config(CLOSED)
class ReviewRequestSettings(TypedDict):
    """The review list (`review_request`): the issue at `repo`#`issue` whose comments each ask
    Praxis to review one pull request it did not write, and how a writer's model family is read
    from that pull request: `trailers` maps a text found (any case) in a commit's `Co-Authored-By`
    value to a family, and `branches` maps a head-branch prefix to one. A pull request whose
    writer maps to no family, or to more than one, is refused unreviewed."""
    repo: FullRepo
    issue: Positive
    trailers: dict[Text, Name]
    branches: dict[Text, Name]


@with_config(CLOSED)
class ReviewAppSettings(TypedDict):
    """The reviewer App's GitHub review (`app_review`): with `enabled: true`, after each verdict
    Praxis decides at a pull request head it also asks the reviewer's GitHub App to write that
    verdict as a GitHub review, through the agent pull-request `function` in `region` (the host's
    own when unset), invoked as `role` (the host's own identity when unset). Off by default."""
    enabled: NotRequired[bool]
    function: Text
    region: NotRequired[Text]
    role: NotRequired[Text]


@with_config(CLOSED)
class Cadence(TypedDict):
    """How soon serve looks again while work is in flight (`host.pass_seconds`, whose constants are
    the defaults). While an item is claimed, drafted, reviewed or waiting at `pending_merge`, or one
    was just requeued, serve passes every `in_flight_seconds`, stretched so those passes' GitHub
    calls stay under `github_calls_per_hour`, and backing off while only pull requests wait. The
    floor is twice the claim pass's read dedup (`run.READ_AGAIN_SECONDS`), so each pass still reads
    each pull request; the ceiling is the idle tick, which every pass falls back to. While the
    ledger rests (`host.Watch`), serve asks GitHub alone every `quiet_check_seconds` whether a ready
    issue arrived, so new work is taken within that and the ledger database is never woken idle."""
    in_flight_seconds: NotRequired[Annotated[int, Field(ge=60, le=1800), BeforeValidator(_integral)]]
    github_calls_per_hour: NotRequired[Positive]
    quiet_check_seconds: NotRequired[Annotated[int, Field(ge=30, le=1800), BeforeValidator(_integral)]]


@with_config(CLOSED)
class HeartbeatMetric(TypedDict):
    """The service's liveness metric (CloudWatch `PutMetricData`), which an off-host alarm reads."""
    namespace: Text
    name: Text


@with_config(CLOSED)
class SweepDaySettings(TypedDict):
    """The sweep calendar day (`sweep_day.SweepCalendar`)."""
    timezone_name: Text
    start_hour: Whole


Settings = dict[Name, JsonValue]


@with_config(CLOSED)
class IssueSpecSettings(TypedDict):
    """How issue bodies are read. `generated_files` maps repository-relative path patterns of
    generated files (`PurePosixPath.match`) to the note a drafter reads instead of editing one, for
    files the target repository does not mark linguist-generated; intake leaves them out of an
    item before its marks are computed. `preparer_heading` is the heading of a prepared body."""
    preparer_heading: NotRequired[Text]
    generated_files: NotRequired[dict[Text, Text]]


@with_config(CLOSED)
class RunnerSettings(TypedDict):
    """The runner's settings. The key set is closed here; each value's rules stay with its owner
    (`run.runner`, `models.table`, `work_policy.load`, `budget`), which `praxis config check` runs."""
    command_timeout_seconds: Positive
    lease_seconds: Positive
    sweep_day: SweepDaySettings
    models: dict[Name, Settings]
    draft: list[Name]
    review: list[Name]
    slots: dict[Name, Whole]
    slot_memory_mib: Positive
    drain_grace_seconds: NotRequired[Positive]
    draft_until: NotRequired[Settings]
    agent_lanes: NotRequired[list[Name]]
    canary: NotRequired[list[Settings]]
    review_waiver: NotRequired[Settings]
    review_round_limit: NotRequired[Positive]
    issue_spec: NotRequired[IssueSpecSettings]
    work_policy: NotRequired[WorkPolicy]


#: A router's OpenAI-compatible base address: HTTPS, or plain HTTP only to this host's loopback, so
#: the router key never crosses a network in the clear.
RouterUrl = Annotated[str, _Pattern(
    rf"^(?:https://[^{BLANKS}/?#@]+|http://(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?)"
    rf"(?:/[^{BLANKS}?#]*)?{END}", "a router address is https, or http to this host's loopback")]


@with_config(CLOSED)
class RouterSettings(TypedDict):
    """The router a routed `chat` target is called through (`chat.Router`): its OpenAI-compatible
    base address, which the resolver is given and its resolved route must name, and the name of
    Praxis's own router credential, which the resolver admits the route with and the call sends.
    The router owns where that name is kept; its value never enters configuration."""
    base_url: RouterUrl
    credential_secret: Annotated[str, _Pattern(r"^[A-Za-z0-9_]{1,128}" + END,
                                               "a router credential is named by an identifier")]


@with_config(CLOSED)
class AdapterSettings(TypedDict):
    """The native adapters' settings (`adapters.GitAdapters`), closed like the runner's."""
    timeout_seconds: Positive
    step_seconds: NotRequired[Positive]
    found_done_gate: NotRequired[bool]
    gate_concurrency: NotRequired[Positive]
    gate_permit_wait_seconds: NotRequired[Positive]
    #: The most model calls a tool-loop draft step makes (`credit_tools.CALL_BACKSTOP` when absent).
    draft_call_backstop: NotRequired[Positive]
    router_context: NotRequired[Text]
    router: NotRequired[RouterSettings]
    credit: NotRequired[Settings]


@with_config(CLOSED)
class Retention(TypedDict):
    """How long Praxis keeps what it leaves on its host (`retention.sweep`, each idle tick): a claim's
    worktree only while its claim is leased and for the runner's lease after, and the landing gate's
    fetched Pythons and leftover per-run directories, and each agent CLI home's session and log
    files (`retention.CLI_LOGS`), for `max_age_days` (default `retention.MAX_AGE_DAYS`), and the
    gate's whole cache under `gate_cache_max_bytes`. A CLI home
    is the directory the CLI keeps its state in under the worker's home; only its session and log
    directories are ever read, so its credentials and configuration are never touched. No CLI home
    configured, none is pruned. Each pass also sizes the state root and each `measured_roots`
    directory (the worker's home, say) with its largest top-level entries; a measured root is only
    measured, never pruned."""
    max_age_days: NotRequired[Positive]
    #: The bound on the gate's whole cache (default `retention.GATE_CACHE_MAX_BYTES`): over it, the
    #: pass removes leftover run directories, resets uv's cache, then removes fetched Pythons until
    #: it is under (`retention.gate_cache`); still over after the pass pages.
    gate_cache_max_bytes: NotRequired[Positive]
    cli_homes: NotRequired[Annotated[list[HostPath], UNIQUE]]
    #: Directories whose size and largest top-level entries each pass reports beside the state
    #: root's (`retention.measure`); only measured, never pruned.
    measured_roots: NotRequired[Annotated[list[HostPath], UNIQUE]]


@with_config(CLOSED)
class CommitIdentity(TypedDict):
    """The display name and GitHub noreply email Git uses for commits on this host."""
    name: Text
    email: Annotated[str, _Pattern(
        r"^(?:[0-9]+\+[A-Za-z0-9-]+(?:\[bot\])?|[A-Za-z0-9-]+)@users\.noreply\.github\.com" + END,
        "must be a GitHub noreply address",
    )]


def github_login(identity: CommitIdentity) -> str:
    """Praxis's own GitHub login, read from its commit identity's noreply address: `<id>+<login>@`
    (an App's `<slug>[bot]`), or the older `<login>@`. GitHub attributes what this host's App does
    (auto-merge, a merge-queue entry, a merge) to that login, so a hold compares actors with it."""
    return identity["email"].partition("@")[0].rpartition("+")[2]


@with_config(CLOSED)
class HostConfigSpec(TypedDict):
    """One operator host's configuration (`praxis config check`). It names where every deployment
    fact is kept (an SSM parameter name, an S3 destination, a host path) and never holds a secret.
    Every path under `state_root` is derived, so each repository's checkout is
    `<state_root>/repos/<name>`. `runner` and `adapters` carry the runner's and the native
    adapters' own settings; `praxis config check` builds both exactly as they start."""
    state_root: HostPath
    region: Text
    tracker: FullRepo
    github_api: NotRequired[Annotated[str, _Pattern(rf"^https://[^{BLANKS}]+{END}")]]
    #: The label on the person's list of asks, which Praxis puts once on a pull request it holds
    #: for a person because its change is on a red line (`github.ask_person`), and never removes.
    #: Unset, no label is put on.
    ask_label: NotRequired[Text]
    #: The SSM parameter that holds the ledger DSN: its name, never its value.
    dsn_parameter: Annotated[str, _Pattern(r"^(?:/[A-Za-z0-9_.-]+)+" + END)]
    #: The GitHub App identity. Its grants are derived (`app_grants`), never written.
    github_app: AppIdentity
    commit_identity: CommitIdentity
    heartbeat_destination: Annotated[str, _Pattern(rf"^s3://[a-z0-9.-]+/[^{BLANKS}]*{END}")]
    heartbeat_metric: HeartbeatMetric
    intake: IntakeSettings
    cadence: NotRequired[Cadence]
    interfaces: Interfaces
    routes: Annotated[dict[FullRepo, Route], Field(min_length=1)]
    #: Repositories intake never targets, each with the reason.
    excluded: NotRequired[dict[FullRepo, Text]]
    #: The operator's private publication patterns, added to the generic ones (`publication.PATTERNS`).
    publication_patterns: NotRequired[dict[Text, Text]]
    runner: RunnerSettings
    adapters: AdapterSettings
    #: The review list Praxis answers with verdict comments (`review_request`); unset, none is read.
    review_requests: NotRequired[ReviewRequestSettings]
    #: The reviewer App's GitHub review of each verdict (`app_review`); unset or not enabled, none.
    review_app: NotRequired[ReviewAppSettings]
    retention: NotRequired[Retention]
    #: Inputs of the budget step, alert intake and measurement pass.
    signals: NotRequired[Annotated[Signals, AfterValidator(_signals)]]
    #: The shared deployer's section (`nousergon_lib.host_deploy.Deploy`), validated by it, never here.
    deploy: NotRequired[dict[str, Any]]
    systemd: NotRequired[Annotated[Systemd, AfterValidator(_systemd)]]


def _worker_room(config: HostConfigSpec) -> None:
    """A worker cap leaves room for the serve process and one slot of `runner.slot_memory_mib`:
    below it the first slot is throttled (`high`) or killed (`max`). `high` is held to the room, and
    `max`, never below `high`, holds it too."""
    cap = config.get("systemd", {}).get("caps", {}).get("worker")
    room = config["runner"]["slot_memory_mib"] * 1024**2 + size_bytes(SERVE_ALLOWANCE)
    if cap is not None and size_bytes(cap["high"]) < room:
        raise ValueError(f"systemd.caps.worker: high is below runner.slot_memory_mib plus the "
                         f"{SERVE_ALLOWANCE} serve allowance")


def _own_receipts(config: HostConfigSpec) -> None:
    """An `own_receipts` line counts only Praxis's own receipts, so it is valid only where those are
    the whole spend: exactly one model row reads it, and that row is a `chat` row on the configured
    router credential, which is Praxis's alone. A line two rows share would let either spend the
    other's credit unseen, and a row off the router has no credential Praxis owns."""
    lines = config.get("signals", {}).get("budget", {}).get("lines", {})
    for line, spec in lines.items():
        if spec["source"] != "own_receipts":
            continue
        rows = [row for name, row in config["runner"]["models"].items()
                if row.get("meter") == "spend" and row.get("meter_key", name) == line]
        if len(rows) != 1 or rows[0].get("transport") != "chat" or "router" not in config["adapters"]:
            raise ValueError(f"own_receipts line {line} must be the spend line of exactly one chat row "
                             "on the router's credential")


def _router_keys(config: HostConfigSpec) -> None:
    """A row's `router_key_env` holds the key that the configured router takes, so it needs one."""
    for name, row in config["runner"]["models"].items():
        if "router_key_env" in row and "router" not in config["adapters"]:
            raise ValueError(f"router_key_env of model {name} needs adapters.router")


def _host(config: HostConfigSpec) -> HostConfigSpec:
    _worker_room(config)
    _own_receipts(config)
    _router_keys(config)
    names = [repo.split("/")[1] for repo in config["routes"]]
    if len(names) != len(set(names)):
        raise ValueError("two routed repositories share a checkout name")
    owners = {repo.split("/")[0] for repo in [*config["routes"], config["tracker"], *review_list(config)]}
    if owners != {config["github_app"]["owner"]}:
        raise ValueError("every routed repository and the tracker must belong to the GitHub App owner")
    app_grants(config)
    if config["routes"].keys() & config.get("excluded", {}).keys():
        raise ValueError("an excluded repository has a route")
    if (requests := config.get("review_requests")) is not None:
        families = {str(row.get("family")) for row in config["runner"]["models"].values()}
        if unknown := sorted({*requests["trailers"].values(), *requests["branches"].values()} - families):
            raise ValueError("review_requests maps a writer to a family no model row has: "
                             + ", ".join(unknown))
    for name, pattern in config.get("publication_patterns", {}).items():
        try:
            re.compile(pattern)
        except re.error:
            raise ValueError(f"publication pattern {name} does not compile") from None
    return config


HostConfig = Annotated[HostConfigSpec, AfterValidator(_host)]
#: How a running worker takes a change to each field of a model row (`runner.models.<name>`), and
#: the row's whole key set: `models.check` refuses a row naming any other field, so each one a row
#: may carry is classified here. Every field is read again per claim pass (`host.cycle` loads the
#: file, writes the pass's own runtime document, `run.runner` and each adapter child rebuild the
#: table from it), so a reload reaches them all at the next claim boundary. `restart`, by choice
#: rather than because a process holds them: the fields that choose what runs and with which
#: credential (the transport, an agent command's argv and how its prompt and output pass, the
#: router target and provider, the router key environment), so such a change starts a new worker
#: generation instead of altering a running one. `reload`: the fields read only when a claim is
#: matched or a call is made (family, scope, stop and its dated window, thinking level, token
#: bound). A row added or removed changes its `transport`, so it is a restart.
MODEL_ROW: Final[Mapping[str, str]] = MappingProxyType({
    "transport": "restart", "draft_argv": "restart", "review_argv": "restart", "prompt": "restart",
    "output": "restart", "target": "restart", "provider": "restart", "router_key_env": "restart",
    "family": "reload", "draft": "reload", "visibility": "reload", "decline": "reload",
    "review_first": "reload", "meter": "reload", "meter_key": "reload", "daily_usd": "reload",
    "uncapped_until": "reload", "thinking": "reload", "max_tokens": "reload"})
#: Classifies every key of a mapping section whose keys are names (a section's model rows).
ANY_KEY = "*"
#: How a classification reads: a word, or a section classified key by key.
Apply = str | Mapping[str, "Apply"]
#: How a running worker takes a change to each host configuration key, the one classification
#: (`config_changes`), as nginx and PostgreSQL split reloadable settings from restart-only ones.
#: `reload`: read again between claims, so a reload (SIGHUP, `systemctl reload`) applies it at the
#: next claim boundary: slots and the drafting and review orders, limits and backstops, pacing,
#: intake policy, the signals' thresholds and alert conditions, and a model row's call and claim
#: fields (`MODEL_ROW`). `restart`: fixed for a process's life (where state, credentials, routes,
#: units and paths live, the release), or what chooses a model's command, route or credential, so a
#: change to one restarts the worker. A nested mapping classifies a section's own keys, and its
#: `ANY_KEY` entry every key it does not name. `test_every_host_config_key_is_classified` holds
#: every key of `HostConfigSpec` and every `MODEL_ROW` field here, so a new key must choose.
APPLY: Final[Mapping[str, Apply]] = MappingProxyType({
    "state_root": "restart", "region": "restart", "tracker": "restart", "github_api": "restart",
    "ask_label": "reload", "dsn_parameter": "restart",
    "github_app": "restart", "commit_identity": "restart", "heartbeat_destination": "restart",
    "heartbeat_metric": "restart", "intake": "reload", "cadence": "reload", "interfaces": "restart",
    "routes": "restart", "excluded": "reload", "publication_patterns": "reload",
    "runner": MappingProxyType({
        "command_timeout_seconds": "reload", "lease_seconds": "reload", "sweep_day": "reload",
        "models": MappingProxyType({ANY_KEY: MODEL_ROW}), "draft": "reload", "review": "reload",
        "slots": "reload", "slot_memory_mib": "reload", "drain_grace_seconds": "reload",
        "draft_until": "reload", "agent_lanes": "reload", "canary": "reload", "review_waiver": "reload",
        "review_round_limit": "reload", "issue_spec": "reload", "work_policy": "reload"}),
    "adapters": MappingProxyType({
        "timeout_seconds": "reload", "step_seconds": "reload", "found_done_gate": "reload",
        "gate_concurrency": "reload", "gate_permit_wait_seconds": "reload", "draft_call_backstop": "reload",
        "router_context": "restart", "router": "restart", "credit": "restart"}),
    "review_requests": "reload", "review_app": "reload", "retention": "reload", "signals": "reload",
    "deploy": "restart", "systemd": "restart"})


def config_changes(old: Mapping[str, Any], new: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Pure. The keys whose value differs between two validated host configurations, as dotted
    names split by `APPLY`: (reloadable, restart-only). A key `APPLY` does not name is restart-only:
    unknown is never reloadable. A key under a section classified key by key is named with its
    section (`runner.models.<name>.thinking`); one added or removed differs in each of its keys."""
    reloadable: list[str] = []
    restart: list[str] = []

    def compare(left: Mapping[str, Any], right: Mapping[str, Any], table: Mapping[str, Apply],
                prefix: str) -> None:
        for key in sorted(left.keys() | right.keys()):
            if left.get(key) == right.get(key):
                continue
            how = table.get(key, table.get(ANY_KEY, "restart"))
            if isinstance(how, Mapping):
                compare(left.get(key) or {}, right.get(key) or {}, how, f"{prefix}{key}.")
            else:
                (reloadable if how == "reload" else restart).append(prefix + key)
    compare(old, new, APPLY, "")
    return reloadable, restart
#: The GitHub App modes a host uses, and the exact permissions each grants.
PUSH_MODE, TRACKER_MODE = "push", "tracker"
PUSH_PERMISSIONS = {
    "contents": "write", "workflows": "write", "pull_requests": "write", "checks": "read", "statuses": "read",
}
TRACKER_PERMISSIONS = {"issues": "write"}


def alert_tracker(config: HostConfigSpec) -> str:
    """Where the alert intake files its condition issues: its own `tracker`, else the host's."""
    return config.get("signals", {}).get("alerts", {}).get("tracker") or config["tracker"]


def review_list(config: HostConfigSpec) -> list[str]:
    """The review list's repository (`review_requests.repo`), or none when no list is configured."""
    requests = config.get("review_requests")
    return [requests["repo"]] if requests is not None else []


def app_grants(config: HostConfigSpec) -> CredentialConfig:
    """The App credential configuration, derived once from the validated host: the push mode may
    mint only for the routed repositories and the tracker mode only for the tracker."""
    app = config["github_app"]
    modes = {PUSH_MODE: {"permissions": PUSH_PERMISSIONS,
                         "repositories": [repo.split("/")[1] for repo in config["routes"]]},
             TRACKER_MODE: {"permissions": TRACKER_PERMISSIONS,
                            "repositories": list(dict.fromkeys(
                                repo.split("/")[1] for repo in (config["tracker"], alert_tracker(config),
                                                                *review_list(config))))}}
    return CredentialConfig.model_validate({"region": config["region"], **app, "modes": modes})


class GateHost(BaseModel):
    """What one routed repository's landing gate reads on its host (`gate.host`), derived from the
    host configuration (`host.gate_host`): the route's gate, the `tests` step's cache (uv's package
    cache, any Python it fetches, and each draft's virtualenv), the host-wide permits, the run
    spool and the operator's publication patterns. The permit count and wait are backstops: two
    concurrent gates and seven minutes held every normal run on the shared host (2026-12-11, 60 run
    records); past them a gate refuses as never started."""
    model_config = CLOSED
    repo: FullRepo
    gate: RouteGate
    cache: HostPath
    permits: HostPath
    spool: HostPath
    patterns: dict[Text, Text] = Field(default_factory=dict[str, str])
    concurrency: int = Field(default=2, ge=1)
    permit_wait_seconds: float = Field(default=420, ge=0)


ISSUE: TypeAdapter[Issue] = TypeAdapter(Annotated[Issue, AfterValidator(_issue)])
DRAFTER_ANSWER: TypeAdapter[ChangeAnswer | DoneClaim | Proposal] = TypeAdapter(DrafterAnswer)
REJECTED_DRAFT: TypeAdapter[RejectedDraft] = TypeAdapter(RejectedDraftRecord)
REJECTED_DRAFTS: TypeAdapter[list[RejectedDraft]] = TypeAdapter(list[RejectedDraftRecord])
#: A history entry's count of reviewer calls that yielded no verdict, by reason code.
INVALID_VERDICTS: TypeAdapter[dict[VerdictRefusal, int]] = TypeAdapter(
    dict[VerdictRefusal, Annotated[int, Field(ge=1)]])
REPORT_LINE: TypeAdapter[PhaseReport | OtherReport] = TypeAdapter(
    Annotated[PhaseReport | OtherReport, Field(discriminator="report_type")])
DONE_REFUSAL: TypeAdapter[DoneRefusal] = TypeAdapter(DoneRefusal)
REPLACEMENT_REFUSAL: TypeAdapter[ReplacementRefusal] = TypeAdapter(ReplacementRefusal)
FILE_RECEIPT: TypeAdapter[FileReceipt] = TypeAdapter(FileReceipt)
GATE_REASON_CODE: TypeAdapter[GateReasonCode] = TypeAdapter(GateReasonCode)
GATE_REFUSAL: TypeAdapter[GateRefusal] = TypeAdapter(GateRefusal)
WORK_POLICY: TypeAdapter[WorkPolicySpec] = TypeAdapter(WorkPolicy)
LANE_SCOPE: TypeAdapter[LaneScope] = TypeAdapter(LaneScope)
REVIEW_VERDICT: TypeAdapter[ReviewVerdict] = TypeAdapter(ReviewVerdict)
GATE_DOCUMENT: TypeAdapter[GateVerdict | GatePassed | GateNoVerdict] = TypeAdapter(GateDocument)
RUN_REPORT: TypeAdapter[ProbeReport | CanaryReport | CycleReport] = TypeAdapter(RunReport)
HOST_CONFIG: TypeAdapter[HostConfigSpec] = TypeAdapter(HostConfig)
SIGNALS: TypeAdapter[Signals] = TypeAdapter(Signals)


@dataclass(frozen=True)
class Shipped:
    """One published schema: its record, and whether a model answers in it. An answer schema is
    handed to a model's structured-output facility (a CLI's `--output-schema`, a forced tool), so it
    must lie in the strict structured-output subset (`STRICT`); a record schema describes a file or
    process output an operator writes, whose optional keys may be omitted, as plain Draft 2020-12."""
    adapter: TypeAdapter[Any]
    answer: bool


#: The published schemas, by file name: the package ships exactly these (`tests/test_records.py`
#: fails when a file drifts from its record, or an answer schema leaves the strict subset).
SCHEMAS: dict[str, Shipped] = {"work_policy.schema.json": Shipped(WORK_POLICY, answer=False),
                               "ledger_item.schema.json": Shipped(ISSUE, answer=False),
                               "review_verdict.schema.json": Shipped(REVIEW_VERDICT, answer=True),
                               "gate_document.schema.json": Shipped(GATE_DOCUMENT, answer=False),
                               "run_report.schema.json": Shipped(RUN_REPORT, answer=False),
                               "host_config.schema.json": Shipped(HOST_CONFIG, answer=False)}
#: The keywords an answer schema may carry: its shape only (types, required keys, enums, closed
#: objects, nullable unions), the part every strict structured-output facility reads alike. Codex
#: CLI's `--output-schema` refused keywords outside a documented list (`default`, `not`) and then
#: `pattern` regexes its engine does not read (lookaround), so a value constraint is never put on
#: the wire: the record enforces it on parse (`model_validate_json`), where a failure is a recorded
#: contract refusal. Any keyword outside this list fails `tests/test_records.py`.
STRICT = frozenset({"$defs", "$ref", "title", "description", "type", "properties", "required",
                    "additionalProperties", "items", "anyOf", "enum", "const"})
#: The value constraints the wire schema drops (`WireSchema`): each is enforced by the record itself.
VALUE_KEYWORDS = frozenset({"pattern", "format", "minLength", "maxLength", "minimum", "maximum",
                            "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minItems",
                            "maxItems", "uniqueItems"})


def _shape(node: object) -> object:
    """`node` without its value constraints (`VALUE_KEYWORDS`), at every depth of its structure."""
    if not isinstance(node, dict):
        return node
    schema: dict[str, Any] = {k: v for k, v in node.items() if k not in VALUE_KEYWORDS}  # pyright: ignore[reportUnknownVariableType]
    for section in ("properties", "$defs"):
        if section in schema:
            schema[section] = {name: _shape(child) for name, child in schema[section].items()}
    if "anyOf" in schema:
        schema["anyOf"] = [_shape(child) for child in schema["anyOf"]]
    if "items" in schema:
        schema["items"] = _shape(schema["items"])
    return schema


class WireSchema(GenerateJsonSchema):
    """The one generator of an answer schema: the record's JSON Schema with its value constraints
    dropped, so the model is handed only the shape and the record refuses a bad value on parse."""

    def generate(self, schema: CoreSchema, mode: JsonSchemaMode = "validation") -> JsonSchemaValue:
        shape: JsonSchemaValue = _shape(super().generate(schema, mode))  # pyright: ignore[reportAssignmentType]
        return shape


def strict_violations(node: object, at: str = "#") -> list[str]:
    """Pure. Each place `node`, a JSON Schema, leaves the strict structured-output subset: a keyword
    outside `STRICT`; an object that is not closed (`additionalProperties: false`) or does not list
    every property in `required` (an optional field is a nullable type, never an omitted key); a
    root that is not an object."""
    if not isinstance(node, dict):
        return [f"{at}: not a schema"]
    schema: dict[str, Any] = node  # pyright: ignore[reportUnknownVariableType]
    found = [f"{at}: {key} is outside the strict subset" for key in sorted(schema.keys() - STRICT)]
    if at == "#" and schema.get("type") != "object":
        found.append("#: the root is not an object")
    if schema.get("type") == "object":
        properties: dict[str, Any] = schema.get("properties", {})
        if schema.get("additionalProperties") is not False:
            found.append(f"{at}: additionalProperties is not false")
        if sorted(schema.get("required", [])) != sorted(properties):
            found.append(f"{at}: required does not list every property")
    children: list[tuple[str, object]] = [(f"{at}/properties/{k}", v)
                                          for k, v in schema.get("properties", {}).items()]
    children += [(f"{at}/$defs/{k}", v) for k, v in schema.get("$defs", {}).items()]
    children += [(f"{at}/anyOf/{i}", v) for i, v in enumerate(schema.get("anyOf", []))]
    children += [(f"{at}/items", schema["items"])] if "items" in schema else []
    return found + [problem for where, child in children for problem in strict_violations(child, where)]


def json_schema(shipped: Shipped) -> dict[str, Any]:
    """The one generator of a published schema: its record's JSON Schema. An answer schema outside
    the strict subset is refused here, so no model is handed one (a ValueError naming each place).
    An answer schema is the shape alone (`WireSchema`); a record schema keeps its value constraints."""
    if shipped.answer:
        body = shipped.adapter.json_schema(schema_generator=WireSchema)
        if found := strict_violations(body):
            raise ValueError("answer schema outside the strict subset: " + "; ".join(found))
        return body
    body = shipped.adapter.json_schema()
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", **body}


#: The reviewer's answer schema: the forced verdict tool's input and the CLI's output schema.
REVIEW_VERDICT_SCHEMA = json_schema(SCHEMAS["review_verdict.schema.json"])

def _location(loc: tuple[int | str, ...]) -> str:
    return "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in loc).lstrip(".")


def json_lines(adapter: TypeAdapter[T], text: str) -> list[T]:
    """The one JSON Lines reader (an agent CLI's `events` stream, a gate's pytest report-log): every
    line is a whole document of `adapter`'s record, read only by `validate_json`. Nothing is searched
    for: a line that is not one, a blank line included, is a ValidationError for the whole text."""
    return [adapter.validate_json(line) for line in text.splitlines()]


Record = TypeVar("Record")


def json_sequence(text: str, record: TypeAdapter[Record]) -> tuple[list[Record], int]:
    """The one reader of a durable JSON object log written back to back (a Firehose delivery to object
    storage: whole objects concatenated, not always newline-separated): each object that `record`
    accepts, in order, and how many were rejected. It is a stored record stream, never a process's
    output. A span that does not decode is skipped to the next line, so one damaged record never
    hides the rest; nothing inside it is guessed at. A span that decodes but that `record` refuses
    counts the same, so a caller treats the stream as incomplete either way."""
    decoder = json.JSONDecoder()
    out: list[Record] = []
    rejected = i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        try:
            value, i = decoder.raw_decode(text, i)
        except ValueError:
            rejected += 1
            nxt = text.find("\n", i)
            if nxt < 0:
                break
            i = nxt + 1
            continue
        try:
            out.append(record.validate_python(value))
        except ValidationError:
            rejected += 1
    return out, rejected


class AlertDetail(BaseModel):
    """An alert record's detail: open, but its own time, when present, is a zoned instant."""
    model_config = ConfigDict(extra="allow", frozen=True)
    occurred_at: AwareDatetime | None = None


class AlertRecord(BaseModel):
    """One stored alert record (`alerts.read_window`): a detail object and a zoned time, its own
    `detail.occurred_at` or else the record's `time`. A record without both is refused, never kept
    as evidence without a time or dropped silently."""
    model_config = ConfigDict(extra="allow", frozen=True)
    id: str = ""
    time: AwareDatetime | None = None
    detail: AlertDetail

    @model_validator(mode="after")
    def _timed(self) -> AlertRecord:
        if self.detail.occurred_at is None and self.time is None:
            raise ValueError("alert record has no zoned time")
        return self

    @property
    def when(self) -> datetime:
        return cast(datetime, self.detail.occurred_at or self.time).astimezone(UTC)


ALERT_RECORD = TypeAdapter(AlertRecord)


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


def schema(shipped: Shipped) -> str:
    """The published JSON Schema text of one record (`json_schema`)."""
    return json.dumps(json_schema(shipped), indent=2, sort_keys=True) + "\n"


def export(directory: Path) -> None:
    """Write every published schema; `python -m praxis.records DIR` (the package ships them)."""
    for name, shipped in SCHEMAS.items():
        (directory / name).write_text(schema(shipped))


if __name__ == "__main__":
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
