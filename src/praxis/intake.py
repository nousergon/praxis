"""Admit tracker work and reconcile failed drafts through the ledger."""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import Any, Protocol, cast

from nousergon_lib.agent_heartbeat import log
from nousergon_lib.review_policy import COMPLEXITY_LABEL_PREFIX
from pydantic import ValidationError

from praxis import github, issue_spec
from praxis.credit_tools import over_cap
from praxis.ledger import Ledger
from praxis.models import takes
from praxis.process import Refusal, locked, masked, quoted_reason
from praxis.reasons import ANNOUNCED, ISSUE_STOPS, RELABEL_STOPS, AdmissionReason, ReasonCode
from praxis.reasons import retry_spent as retry_spent
from praxis.records import (
    COMPLEXITIES,
    KEY,
    REPO,
    VISIBILITIES,
    Complexity,
    Issue,
    Mark,
    Replacement,
    ReplacementRefusal,
    ReplacementRefused,
)
from praxis.review_findings import reviews_text

REQUEUE_REASON = "requeued at once after a failed attempt, with its failure note; issue still ready"
STALE_NEEDS_FIX = "stale needs_fix"
ADOPTED = "adopted from old sweep"
TRACKER_UNREADABLE = "tracker unreadable"
#: An issue's red-line marks before it is drafted, from (target repository, declared files, title,
#: body, labels). It raises when it cannot classify: the tick fails, progress goes stale and the
#: heartbeat stops.
Classifier = Callable[[str, list[str], str, str, list[str]], list[Mark]]
DEFAULT_MAX_ISSUE_SIZE = 10
#: Counts each item no configured drafter may ever claim, by `<item> <reason> <complexity>
#: marks=<marks>`, so the `undraftable` condition pages each with what keeps every lane from it.
UNDRAFTABLE = "undraftable"
#: Each stop announced this pass on its tracker issue, or still to announce, by `<item> <code>`, for
#: the intake log line (`notify_stops`). One stop pages no one: its issue carries the notice, and a
#: run of stops with one code pages as a class (`praxis-same-reason-stops`).
STOPPED = "stopped"
#: Each park announced this pass on its tracker issue, label taken off, by `<item> <code>`, for the
#: intake log line; it pages no one either.
PARKED = "parked"
#: Each issue this pass did not admit, by `<tracker key>#<number> <code>`, so the intake log line names it.
REFUSED = "refused"
#: Ready items waiting behind an item in flight over their files, each with its hold (`Ledger.hold_busy`).
FILES_BUSY_COUNT = "files busy"
#: Stop comments and label removals that failed this pass; retried on the next.
STOP_NOTICE_FAILED = "stop notice failed"
#: What a person does next depends on whether the stop exhausted its attempts or refused its text.
STOP_ACTION = {
    "needs_fix": "Praxis stopped on this item and took off the `{ready_label}` label. Rewrite or split "
                 "the issue, then add the label again: that starts a new attempt with a fresh review budget.",
    "withdrawn": "Praxis stopped on this item. Edit the issue so it meets the issue contract; "
                 "Praxis takes it again on its next pass.",
}
#: What follows a counted needs_fix that is neither an issue stop nor a park (`Ledger.stops`'s `next`).
DRAFT_NEXT = {
    "retry": "Praxis drafts it again, with another drafter where one may take it.",
    "agent": "An agent job takes it next: `{action}`.",
    "person": "No configured drafter or agent lane may take it next, so it now waits for a person: "
              "fix what the reason names, or the drafter configuration.",
}
#: A park waits on a person, not on the issue text, so its notice never asks for a rewrite: it names
#: the one thing to check or fix first, then the relabel that re-arms the item (`PARK_RELABEL`). One
#: entry for each code in `reasons.PERSON_PARKS` that is not an issue stop; a test holds them equal.
PARK_ACTION: dict[ReasonCode, str] = {
    "credential_refused": "The GitHub App credential helper refused the token: fix the App's grants or "
                          "the route configuration.",
    "adopt_stopped": "Fix the adopted pull request yourself, or close it.",
    "adopt_conflicted": "Resolve the adopted pull request's conflict with its base.",
    "reconcile": "Its run ended without a recorded outcome (for a lease expiry: the worker stopped "
                 "mid-run). Check whether a pull request or branch from the run exists, and whether "
                 "the run closed or filed an issue; finish or close what it left, so a new attempt "
                 "does not repeat it.",
    "claimed_done_gate_red": "A drafter claimed the work is already done, but the landing gate is red "
                             "at the unchanged base: fix the base, or close the issue if it is done.",
    "no_cross_family_reviewer": "No reviewer of another model family may review this item: configure "
                                "one for its visibility.",
    "review_unavailable": "No reviewer gave a valid verdict; nothing judged the draft and nothing was "
                          "counted against it. Fix the reviewers named below.",
    "merge_closed": "Its pull request was closed unmerged: read why, and close the issue if the work "
                    "is not wanted.",
    "refile_stopped": "An agent already refiled this item once and it stopped again, so no agent "
                      "refiles it a second time. Read each round's reason below and fix their common "
                      "cause, or close the issue and file a new one by hand.",
}
#: What every park notice ends with: the label is off, and adding it back re-arms the item.
PARK_RELABEL = ("Praxis took off the `{ready_label}` label. Once that is done, add the label again: that "
                "starts a new attempt with a fresh review budget.")
#: Every base ref names an `origin` remote-tracking branch, so intake can fetch it.
ORIGIN_REFS = "refs/remotes/origin/"
BASE_FETCH_SECONDS = 120
#: Source files by suffix: a new one calls code its writer must read first (`validate_contract`).
CODE_SUFFIXES = frozenset({".py", ".pyi", ".ts", ".tsx", ".js", ".mjs", ".sh", ".go", ".rs", ".java", ".rb"})
#: The longest offending line a refusal names.
DETAIL_CHARS = 300


@dataclass(frozen=True)
class Recovery:
    marker: Path
    reason: str


@dataclass(frozen=True)
class InfraRecovery(Recovery):
    """Operator-approved failure classes in match order."""
    classes: Mapping[str, re.Pattern[str]]


@dataclass(frozen=True)
class StaleRecovery(Recovery):
    """The original recovery reason and a refusal pattern capturing the obsolete file as path."""
    prior_reason: str
    file_refusal: re.Pattern[str]


@dataclass(frozen=True)
class Config:
    """Tracker policy. List priority labels from highest to lowest."""

    tracker: str
    tracker_key: str
    checkouts: Mapping[str, Path]
    stale_after: timedelta
    ready_label: str
    urgent_labels: tuple[str, ...]
    priority_labels: tuple[str, ...]
    unpushable: tuple[str, ...] = ()
    excluded_targets: frozenset[str] = frozenset()
    #: Routed repositories whose pull requests are only reviewed (`records.Route.review_only`): an
    #: issue targeting one is refused, never admitted.
    review_only_targets: frozenset[str] = frozenset()
    first_issues: frozenset[int] = frozenset()
    frozen_list: Path | None = None
    frozen_adoption_note: str = ""
    infra_recovery: InfraRecovery | None = None
    stale_recovery: StaleRecovery | None = None
    max_issue_size: int = DEFAULT_MAX_ISSUE_SIZE
    base_refs: Mapping[str, str] = field(default_factory=dict[str, str])
    #: The red-line reading of an issue before it is drafted (`policy.issue_classifier`).
    classify: Classifier = field(kw_only=True)
    #: Every configured drafter's claim rows with the configured reviewers (`run.drafting_rows`): an
    #: item none may ever claim is refused, `no_drafter` when no drafter's own row (`drafters`) takes
    #: it either, else `no_reviewer`. No default: with none configured, every item is refused.
    claimable: tuple[Mapping[str, Sequence[str]], ...] = field(kw_only=True)
    drafters: tuple[Mapping[str, Sequence[str]], ...] = field(kw_only=True)
    #: Every agent-job filter a configured agent lane may claim with (`run.agent_lanes`): a stopped
    #: draft whose agent job none may take waits for a person, and its notice says so (`notify_stops`).
    #: No default: with none configured, every agent job waits for a person.
    agent_lanes: tuple[Mapping[str, Sequence[str]], ...] = field(kw_only=True)
    #: Repository-relative path patterns of generated files, each with the note a drafter reads
    #: instead of editing one (`issue_spec.generated`), beside the files Git marks linguist-generated.
    generated_files: Mapping[str, str] = field(default_factory=dict[str, str], kw_only=True)
    #: Repositories besides an item's target whose code every writer can read
    #: (`issue_spec.foreign_repository`).
    readable_repos: frozenset[str] = field(default=frozenset(), kw_only=True)

    def __post_init__(self) -> None:
        if type(self.max_issue_size) is not int or self.max_issue_size < 1:
            raise ValueError("max_issue_size must be a positive integer")
        if self.base_refs.keys() - self.checkouts.keys():
            raise ValueError("base_refs may only name configured checkouts")
        if any(not ref.startswith(ORIGIN_REFS) or ref == ORIGIN_REFS for ref in self.base_refs.values()):
            raise ValueError("base_refs must name origin remote-tracking branches")
        targets = set(self.checkouts) | self.excluded_targets | self.review_only_targets
        if (not REPO.fullmatch(self.tracker) or "/" not in self.tracker
                or not REPO.fullmatch(self.tracker_key)):
            raise ValueError("intake requires a valid tracker repository and ledger key")
        if (any(not REPO.fullmatch(name) or "/" not in name for name in targets)
                or len(targets) != len({name.rsplit("/", 1)[-1] for name in targets})
                or len(targets) != len(self.checkouts) + len(self.excluded_targets)
                + len(self.review_only_targets)):
            raise ValueError("intake requires unique repository names")
        paths = cast(tuple[object, ...], self.unpushable)
        if any(not isinstance(path, str) or not path.strip() for path in paths):
            raise ValueError("unpushable entries must be nonempty path prefixes")
        if self.stale_after <= timedelta(0):
            raise ValueError("stale_after must be positive")
        if self.frozen_list is not None and (
                self.frozen_list.is_absolute() or ".." in self.frozen_list.parts):
            raise ValueError("frozen_list must be relative to a checkout")
        note = cast(object, self.frozen_adoption_note)
        if not isinstance(note, str):
            raise TypeError("frozen_adoption_note must be text")
        if self.stale_recovery is not None and "path" not in self.stale_recovery.file_refusal.groupindex:
            raise ValueError("stale recovery requires a refusal pattern capturing path")

    @property
    def repo_org(self) -> str:
        return self.tracker.split("/", 1)[0]


def _labels(issue: Mapping[str, Any]) -> list[str]:
    labels: object = issue.get("labels")
    if not isinstance(labels, list):
        raise github.GitHubError("invalid tracker labels")
    names: list[str] = []
    for label in cast(list[object], labels):
        if not isinstance(label, dict):
            raise github.GitHubError("invalid tracker label")
        name: object = cast(dict[str, object], label).get("name")
        if not isinstance(name, str):
            raise github.GitHubError("invalid tracker label name")
        names.append(name)
    return names


def ready_issues(transport: github.Transport, tracker: str, ready_label: str) -> list[dict[str, Any]]:
    """Read the entire ready listing before any ledger change."""
    issues = github.issues_with_label(transport, tracker, ready_label)
    for issue in issues:
        if (issue.get("state") not in ("open", "closed")
                or (issue.get("body") is not None and not isinstance(issue["body"], str))):
            raise github.GitHubError("invalid tracker issue")
        _labels(issue)
    return issues


def issue_open(transport: github.Transport, tracker: str, number: int) -> bool:
    """Treat an unreadable prerequisite as still open."""
    try:
        issue = github.read_issue(transport, tracker, number)
        return issue.get("number") != number or issue.get("state") != "closed" or "pull_request" in issue
    except Exception:  # noqa: BLE001 - A transport failure cannot discharge a prerequisite.
        return True


def landed(ledger: Ledger, tracker_key: str, number: int) -> bool:
    """A landed or independently verified done item can discharge a prerequisite."""
    try:
        return ledger.get(tracker_key, number)["stage"] in ("landed", "found_done")
    except KeyError:
        return False


def frozen_paths(root: Path, relative_list: Path) -> frozenset[str]:
    """Read one frozen path per line with optional hash comments. A missing list is unreadable."""
    lines = (root / relative_list).read_text(encoding="utf-8").splitlines()
    return frozenset(path for line in lines if (path := line.split("#", 1)[0].strip()))


def repo_generated(root: Path, paths: list[str]) -> list[str]:
    """Return declared files Git marks linguist-generated."""
    if not paths:
        return []
    result = subprocess.run(["git", "-C", str(root), "check-attr", "-z", "linguist-generated", "--", *paths],
                            check=True, capture_output=True, text=True, timeout=30)
    fields = result.stdout.split("\0")
    marked = {path for path, _, value in zip(fields[::3], fields[1::3], fields[2::3], strict=False)
              if value in ("set", "true")}
    return [path for path in paths if path in marked]



class ContractRefused(ValueError):
    """An issue could not enter ready under the admission contract: its code, and the issue's
    offending line or file when one is the reason."""

    code: AdmissionReason
    detail: str

    def __init__(self, code: AdmissionReason, detail: str = "") -> None:
        super().__init__(code)
        self.code, self.detail = code, " ".join(detail.split())[:DETAIL_CHARS]

    @property
    def reason(self) -> str:
        """The withdrawn row's reason (`Ledger.withdraw`): the code, then what refused it."""
        return f"{self.code}: {self.detail}" if self.detail else self.code


def validate_contract(
    form: dict[str, object], config: Config, base_paths: Callable[[str], frozenset[str]], *,
    cited: Sequence[str] = (),
) -> tuple[issue_spec.IssueContract, list[str]]:
    """The admitted contract and its edit surface, or the refusal. Beside the form's own fields: each
    declared file and each required base file exists at the base unless created, and an item whose
    every declared file is created may not cite (`cited`, `issue_spec.cited_paths`) a base code file
    (`CODE_SUFFIXES`) it does not list under Required base files (`issue_base_inputs_missing`). A
    writer reads only its declared files, its required base files and the repository's instructions
    (`credit_tools.execute`), so with no existing file to read it cannot learn the code it is told to
    call (2026-12-23: two items whose files all were new ended spec_blocked from both writers asking
    to read the modules they call). A new self-contained module that cites no base code is admitted:
    one such item landed."""
    try:
        contract = issue_spec.IssueContract.model_validate(form)
    except ValidationError as error:
        fields = {entry["loc"][0] for entry in error.errors(include_input=False) if entry["loc"]}
        code: AdmissionReason = "issue_checks_missing" if fields == {"checks"} else "issue_required_field"
        raise ContractRefused(code, ", ".join(sorted(map(str, fields)))) from None
    if contract.size.effective > config.max_issue_size:
        raise ContractRefused("issue_size_exceeded")
    paths = base_paths(contract.repo)
    surface: dict[str, None] = {}
    reads_base = False
    for file in contract.files:
        matches: set[str]
        if "*" in file.path:
            matches = {path for path in paths if fnmatchcase(path, file.path)}
        elif file.create and PurePosixPath(file.path).as_posix() == file.path and file.path != ".":
            matches = {file.path} if "\0" not in file.path else set()
        else:
            matches = {file.path} if file.path in paths else set()
        if not matches:
            raise ContractRefused("issue_file_missing_at_base", file.path)
        reads_base = reads_base or bool(matches & paths)
        surface.update(dict.fromkeys(sorted(matches)))
    if len(surface) > config.max_issue_size:
        raise ContractRefused("issue_size_exceeded")
    if missing := next((path for path in contract.inputs if path not in paths), None):
        raise ContractRefused("issue_file_missing_at_base", missing)
    readable = {*surface, *contract.inputs}
    if not reads_base and (unread := next((path for path in cited if path in paths and path not in readable
                                           and PurePosixPath(path).suffix in CODE_SUFFIXES), None)):
        raise ContractRefused("issue_base_inputs_missing",
                              f"{unread}: every declared file is new; list it under Required base files")
    return contract, list(surface)


def reachable(body: str, repo: str, config: Config, own: Callable[[], Collection[str]]) -> None:
    """Refuse an issue whose work its writer cannot reach from the pull request: one that names a
    repository the writer cannot read (`issue_spec.foreign_repository`: neither the target nor a
    configured readable repository), whose acceptance needs a result outside the pull request
    (`issue_spec.acceptance_outside_pull_request`), or whose Acceptance section has text but no line
    a reviewer could answer (`issue_spec.acceptance_without_lines`): review would check none, and a
    review-free item would land unchecked. `own` reads the target's
    files at its base. Both are read from the issue text by fixed rules, before any writer starts
    (2026-12-23: two items ended spec_blocked from both writers within minutes: one was told to port a
    module from another repository, one needed a reader that lives in another)."""
    known = {*config.checkouts, *config.excluded_targets, *config.review_only_targets, config.tracker}
    if named := issue_spec.foreign_repository(body, target=repo, readable=config.readable_repos,
                                              repo_org=config.repo_org, known=known, own=own):
        raise ContractRefused("issue_foreign_repository", f"{named[0]}: {named[1]}")
    if line := issue_spec.acceptance_outside_pull_request(body):
        raise ContractRefused("issue_acceptance_outside_pull_request", line)
    if issue_spec.acceptance_without_lines(body):
        raise ContractRefused("issue_acceptance_without_lines",
                              "write each acceptance line as a list item or paragraph under Acceptance")


def base_ref(config: Config, repo: str) -> str:
    return config.base_refs.get(repo, ORIGIN_REFS + "main")


def fetch_base(config: Config, repo: str) -> None:
    """Bring the configured base ref up to the remote branch it tracks, under the parent-repository
    lock the adapters' Git commands take, with the credential helper the checkout's own config names
    (`checkout.checkout`). A checkout is otherwise fetched only when a draft runs on it, so a repo with
    no recent draft read files added since its last fetch as missing (2026-12-22)."""
    ref = base_ref(config, repo)
    root = config.checkouts[repo]
    with locked(root / ".git" / "praxis.lock"):
        subprocess.run(
            ["git", "-C", str(root), "fetch", "--quiet", "--no-tags", "origin",
             f"+refs/heads/{ref.removeprefix(ORIGIN_REFS)}:{ref}"],
            check=True, capture_output=True, timeout=BASE_FETCH_SECONDS,
        )


def git_base_paths(config: Config, repo: str) -> frozenset[str]:
    """Read tracked paths from the configured draft base without trusting the index or checkout."""
    ref = base_ref(config, repo)
    result = subprocess.run(
        ["git", "-C", str(config.checkouts[repo]), "ls-tree", "-rz", "--name-only", "--full-tree",
         "--", ref],
        check=True, capture_output=True, timeout=30,
    )
    return frozenset(path.decode(errors="surrogateescape") for path in result.stdout.split(b"\0") if path)


def intake_row(
    issue: Mapping[str, Any], config: Config, targets: dict[str, Path], open_blockers: Collection[int],
    released: Collection[int], frozen: Mapping[str, frozenset[str]],
    base_paths: Callable[[str], frozenset[str]] | None = None,
) -> Issue | str:
    """Build a candidate specification or return the reason the issue cannot enter ready."""
    labels = _labels(issue)
    state = issue_spec.readiness(issue, config.ready_label)
    if state == "gated":
        return "gated"
    if state != "ready":
        return "not an open ready issue"
    number: int = issue["number"]
    body = str(issue.get("body") or "")
    blockers = issue_spec.blockers(body, tracker_key=config.tracker_key)
    if blockers.intersection(open_blockers):
        return "blocked by an open issue"
    complexities = {label.removeprefix(COMPLEXITY_LABEL_PREFIX) for label in labels
                    if label.startswith(COMPLEXITY_LABEL_PREFIX)}
    if complexities.difference(COMPLEXITIES):
        return "complexity not drafted"
    complexity: Complexity = "mid"
    for level in reversed(COMPLEXITIES):
        if level in complexities:
            complexity = level
            break

    # Replacement references resolve to their immutable specification through Ledger.admit.
    if issue_spec.REFILE_PREFIX in body:
        return issue_spec.specification(body, number, tracker_key=config.tracker_key, target=config.tracker)

    names = issue_spec.repo_lines(body, repo_org=config.repo_org)
    if len(names) != 1:
        raise ContractRefused("issue_required_field")
    name = next(iter(names))
    by_name = {repo.rsplit("/", 1)[-1]: repo for repo in targets}
    repo = by_name.get(name)
    if repo is None:
        if name in {excluded.rsplit("/", 1)[-1] for excluded in config.excluded_targets}:
            return f"Repo excluded: {name}"
        if name in {reviewed.rsplit("/", 1)[-1] for reviewed in config.review_only_targets}:
            return f"Repo review only: {name}"
        if name in {configured.rsplit("/", 1)[-1] for configured in config.checkouts}:
            return f"Repo checkout missing: {name}"
        return f"Repo not targetable: {name}"
    def read(target: str) -> frozenset[str]:
        return base_paths(target) if base_paths else git_base_paths(config, target)

    form = issue_spec.issue_form(body, repo)
    reachable(body, repo, config, lambda: read(repo))
    contract, files = validate_contract(form, config, read, cited=issue_spec.cited_paths(body))
    candidate = contract.ledger_item(config.tracker_key, number, complexity, files)
    if config.unpushable and any(path.startswith(config.unpushable) for path in candidate.files):
        return "workflow files: the runner cannot push them"
    if any(path.strip("/") in frozen.get(repo, ()) for path in candidate.files):
        return "target file is frozen"
    # Generated files leave the item before its marks are computed, so a generated file's size
    # never marks it over the tool cap (2026-12-22: a 281 KB type-checker baseline did).
    marked = repo_generated(targets[repo], candidate.files)
    notes = issue_spec.generated(candidate.files, config.generated_files)
    if marked or any(notes.values()):
        if all(path in marked or notes[path] for path in candidate.files):
            raise ContractRefused("issue_required_field")
        acceptance = [*candidate.acceptance]
        if marked:
            acceptance.append(", ".join(f"`{path}`" for path in marked) + " is generated. Change its source.")
        acceptance += dict.fromkeys(note for path in candidate.files if path not in marked
                                    for note in notes[path])
        candidate = replace(candidate, files=[path for path in candidate.files
                                              if path not in marked and not notes[path]],
                            acceptance=acceptance)
    defaults: list[str] = []
    if not complexities:
        defaults.append("complexity defaulted to mid")
    if blockers.intersection(released):
        defaults.append("blocker released because landed")
    if number in config.first_issues or any(label in labels for label in config.urgent_labels):
        priority = 0
    else:
        priority = next((rank for rank, label in enumerate(config.priority_labels, 1) if label in labels),
                        len(config.priority_labels) + 1)
    return replace(candidate, defaults=defaults, priority=priority)


class Stored(Protocol):
    """What admission asks of stored state: `Ledger` for a pass, `Unstored` for an issue not filed yet."""

    def replacements(self, keys: list[str], /) -> Mapping[str, Replacement | ReplacementRefusal]: ...

    def undraftable(self, issue: Issue, drafters: Sequence[Mapping[str, Any]], /,
                    ) -> dict[str, Any] | None: ...


class Unstored:
    """No ledger: no replacement record exists, and no publication verdict, so an item is undraftable
    only when no row takes it at either visibility (`Ledger.undraftable` reads a missing verdict the
    same way, by the same rule: `models.takes`)."""

    def replacements(self, keys: list[str], /) -> dict[str, Replacement | ReplacementRefusal]:
        return dict.fromkeys(keys, "record_missing")

    def undraftable(self, issue: Issue, drafters: Sequence[Mapping[str, Any]], /) -> dict[str, Any] | None:
        taken = any(takes(row, issue.complexity, visibility, issue.marks)
                    for row in drafters for visibility in VISIBILITIES)
        return None if taken else issue.specification()


def _classify(
    candidate: Issue, issue: Mapping[str, Any], config: Config, ledger: Stored,
    targets: Mapping[str, Path], frozen: Mapping[str, frozenset[str]],
    base_paths: Callable[[str], frozenset[str]],
) -> Issue | str:
    key = candidate.replacement
    specification = candidate
    if key is not None:
        if not KEY.fullmatch(key):
            return "invalid replacement specification"
        record = ledger.replacements([key])[key]
        if isinstance(record, str):
            return "invalid replacement specification"
        specification = record.ledger_item(candidate.repo, candidate.issue)
        issue = {**issue, "title": record.issue.title, "body": record.body()}
        if record.repo not in targets:
            return "replacement target not available"
        _, files = validate_contract(issue_spec.replacement_form(record), config, base_paths)
        if files != specification.files:
            return "invalid replacement specification"
        if (any(path.startswith(config.unpushable) or path.strip("/") in frozen.get(record.repo, ())
                for path in specification.files)
                or repo_generated(targets[record.repo], specification.files)
                or any(issue_spec.generated(specification.files, config.generated_files).values())):
            return "replacement specification declares a protected file"

    target = specification.target_repo or specification.repo
    marks = config.classify(target, specification.files, str(issue.get("title") or ""),
                            str(issue.get("body") or ""), _labels(issue))
    if over_cap(targets[target], specification.files):
        marks.append(issue_spec.OVER_TOOL_CAP_MARK)
    if key is not None:
        # A reviewed replacement keeps its stored policy; a newly needed mark requires review.
        return candidate if set(marks) <= set(specification.marks) else "replacement marks changed"
    return replace(candidate, marks=marks)


def claimable(candidate: Issue, config: Config, ledger: Stored, undraftable: dict[str, int]) -> None:
    """Refuse an item no configured lane may ever claim (`Ledger.undraftable`), recording it in
    `undraftable` by `<item> <reason> <complexity> marks=<marks>`: `no_drafter` when no drafter's own
    row takes it, else `no_reviewer` (a drafter may, but no reviewer of another family may see it at
    a complexity that needs review). Such an item would sit ready with nothing to say so
    (2026-12-22: a red-line item and an over-the-cap one, for 100 minutes)."""
    stranded = ledger.undraftable(candidate, config.claimable)
    if stranded is None:
        return
    why: AdmissionReason = ("no_drafter" if ledger.undraftable(candidate, config.drafters) is not None
                            else "no_reviewer")
    marks = ",".join(stranded.get("marks") or []) or "none"
    undraftable[f"{candidate.repo}#{candidate.issue} {why} {stranded.get('complexity')} marks={marks}"] = 1
    raise ContractRefused(why)


def judge(
    issue: Mapping[str, Any], config: Config, ledger: Stored, targets: dict[str, Path],
    open_blockers: Collection[int], released: Collection[int], frozen: Mapping[str, frozenset[str]],
    base_paths: Callable[[str], frozenset[str]], undraftable: dict[str, int],
) -> Issue | str:
    """THE admission answer for one issue, for a pass (`intake`) and for an issue not filed yet
    (`check`): the item to admit, or why not, as a reason or a raised error (`refused_as`)."""
    candidate = intake_row(issue, config, targets, open_blockers, released, frozen, base_paths)
    if isinstance(candidate, Issue):
        candidate = _classify(candidate, issue, config, ledger, targets, frozen, base_paths)
    if isinstance(candidate, Issue):
        claimable(candidate, config, ledger, undraftable)
    return candidate


UNREADABLE_CHECKOUT = "target checkout unreadable"
#: The refusals that say nothing about the issue: its repository could not be read.
NOT_THE_ISSUE = frozenset({UNREADABLE_CHECKOUT, "base_fetch_failed"})


def refused_as(error: OSError | subprocess.SubprocessError | ValueError) -> str:
    """The refusal an error raised while judging or admitting one issue counts as."""
    if isinstance(error, ContractRefused):
        return error.code
    if isinstance(error, (OSError, subprocess.SubprocessError)):
        return UNREADABLE_CHECKOUT
    if isinstance(error, ReplacementRefused):
        return "invalid replacement specification"
    return "invalid specification"


def _frozen(config: Config, targets: Mapping[str, Path]) -> dict[str, frozenset[str]]:
    listed = config.frozen_list
    return {} if listed is None else {repo: frozen_paths(root, listed) for repo, root in targets.items()}


def _base_reader(config: Config) -> Callable[[str], frozenset[str]]:
    """Each repository's base paths, fetched once per pass; a failed fetch refuses that repository's
    issues this pass rather than reading a stale base."""
    trees: dict[str, frozenset[str] | None] = {}

    def base_paths(repo: str) -> frozenset[str]:
        if repo not in trees:
            try:
                fetch_base(config, repo)
            except (OSError, subprocess.SubprocessError):
                trees[repo] = None
            else:
                trees[repo] = git_base_paths(config, repo)
        tree = trees[repo]
        if tree is None:
            raise ContractRefused("base_fetch_failed")
        return tree

    return base_paths


def check(config: Config, body: str, *, title: str = "", labels: Sequence[str] = ()) -> dict[str, Any]:
    """What a pass would answer for an issue with this text and these labels once it is labelled
    ready (`judge`), before anyone files it. An open blocker only delays an issue, so the answer names
    the blockers and judges the rest. Raises `Refusal` when the repository could not be read."""
    issue = {"number": 1, "state": "open", "title": title, "body": body,
             "labels": [{"name": name} for name in (config.ready_label, *labels)]}
    targets = {repo: root for repo, root in config.checkouts.items() if (root / ".git").exists()}
    detail = ""
    try:
        found = judge(issue, config, Unstored(), targets, (), (), _frozen(config, targets),
                      _base_reader(config), {})
        if isinstance(found, Issue):
            found = found.validate()
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        found = refused_as(error)
        detail = error.detail if isinstance(error, ContractRefused) else ""
    if isinstance(found, str):
        if found in NOT_THE_ISSUE:
            raise Refusal(f"the issue could not be checked: {found}")
        return {"accepted": False, "code": found, "detail": detail}
    return {"accepted": True, "repo": found.target_repo, "complexity": found.complexity,
            "marks": list(found.marks), "files": list(found.files),
            "blocked_by": sorted(issue_spec.blockers(body, tracker_key=config.tracker_key))}


def unready_rows(
    config: Config, ledger: Ledger, transport: github.Transport, listed: Collection[int], *,
    before: datetime, environment: str, now: datetime,
) -> dict[tuple[str, int], str]:
    """Each stale needs_fix row of this tracker (`Ledger.stale_rows`) the pass did not list, whose
    issue now reads not ready (`issue_spec.readiness`: closed, unlabelled, gated), with the reason
    `withdraw` records. A person who takes the ready label off holds the item: intake lists only
    ready issues, so without this read the row is never requeued nor withdrawn and the stale alert
    stays open. One GET per stale candidate; an unreadable issue stays counted, since its readiness
    is unknown, and a row whose issue still reads ready keeps counting as stale."""
    found: dict[tuple[str, int], str] = {}
    for row in ledger.stale_rows(before=before, environment=environment, now=now,
                                 tracker_key=config.tracker_key):
        number = int(row["issue"])
        if row["repo"] != config.tracker_key or row["adopted"] or number in listed:
            continue
        try:
            issue = github.read_issue(transport, config.tracker, number)
        except Exception:  # noqa: BLE001 - An unreadable issue's readiness is unknown: it stays counted.
            continue
        state = issue_spec.readiness(issue, config.ready_label) if issue.get("number") == number else "ready"
        if state != "ready":
            found[(config.tracker_key, number)] = f"issue {state}"
    return found


def refresh_held(ledger: Ledger, fresh: Mapping[tuple[str, int], dict[str, Any]]) -> int:
    """Refresh held specifications through the ledger before any recovery can release them."""
    refreshed, _ = ledger.refresh_specifications(
        fresh, retry_reasons=(), context_prefix=issue_spec.ISSUE_CONTEXT,
    )
    return refreshed


def intake(
    config: Config, ledger: Ledger, transport: github.Transport, *,
    environment: str, now: datetime | None = None,
) -> dict[str, int | dict[str, int]]:
    """Read, admit, refresh and requeue one complete tracker snapshot."""
    if not environment.strip():
        raise ValueError("intake requires the current gate environment digest")
    try:
        issues = ready_issues(transport, config.tracker, config.ready_label)
    except Exception:  # noqa: BLE001 - Refuse the whole listing and record no transport details.
        return {TRACKER_UNREADABLE: 1}

    targets = {repo: root for repo, root in config.checkouts.items() if (root / ".git").exists()}
    try:
        frozen = _frozen(config, targets)
    except (OSError, UnicodeError):
        return {"frozen path list unreadable": 1}

    now = now or datetime.now(UTC)
    ready = {issue["number"] for issue in issues
             if issue["state"] == "open" and config.ready_label in _labels(issue)}
    named = {n for issue in issues for n in issue_spec.blockers(
        str(issue.get("body") or ""), tracker_key=config.tracker_key)}
    released = {n for n in sorted(named) if landed(ledger, config.tracker_key, n)}
    open_blockers = {n for n in sorted(named - released)
                     if n in ready or issue_open(transport, config.tracker, n)}
    counts: Counter[str] = Counter()
    contract_refusals: Counter[AdmissionReason] = Counter()
    base_paths = _base_reader(config)
    keys: list[tuple[str, int]] = []
    fresh: dict[tuple[str, int], dict[str, Any]] = {}
    refused: dict[tuple[str, int], str] = {}
    refusals: dict[str, int] = {}
    undraftable: dict[str, int] = {}
    for issue in issues:
        key = (config.tracker_key, issue["number"])
        written = ""
        try:
            candidate = judge(issue, config, ledger, targets, open_blockers, released, frozen, base_paths,
                              undraftable)
            if isinstance(candidate, Issue):
                written = ledger.admit(candidate, adopt_ready=True)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            candidate = refused_as(error)
            if isinstance(error, ContractRefused):
                contract_refusals[error.code] += 1
                refused[key] = error.reason
        if isinstance(candidate, str):
            counts[candidate] += 1
            refused.setdefault(key, candidate)
            refusals[f"{config.tracker_key}#{issue['number']} {candidate}"] = 1
            continue
        keys.append(key)
        if candidate.replacement is None:
            fresh[key] = candidate.specification()
        if written:
            relabelled = written == "readmitted" and ledger.get(*key)["reason"] == "readmitted after relabel"
            counts["readmitted after relabel" if relabelled else
                   "refreshed" if written == "refreshed" else "admitted"] += 1
        elif candidate.replacement is None and config.frozen_adoption_note.strip() and (
            left := ledger.adopt_frozen(candidate, note=config.frozen_adoption_note)
        ):
            counts[ADOPTED] += 1
            counts[f"{ADOPTED} {left}"] += 1
        else:
            counts["already in ledger"] += 1

    counts["specification refreshed while held"] = refresh_held(ledger, fresh)
    if config.infra_recovery is not None:
        counts.update(infra_retry(ledger, keys, config.infra_recovery, now=now))
    if config.stale_recovery is not None:
        counts.update(infra_retry_stale(ledger, keys, config.stale_recovery, now=now))
    queued = ledger.requeue_outcomes(
        keys, reason=REQUEUE_REASON, before=now, environment=environment, now=now,
    )
    counts["requeued"] = queued.ready
    counts["agent jobs queued"] = queued.agent_jobs
    refused.update(unready_rows(config, ledger, transport, {issue["number"] for issue in issues},
                                before=now - config.stale_after, environment=environment, now=now))
    if refused and (withdrawn := ledger.withdraw(refused, environment=environment, before=now, now=now)):
        counts["withdrawn"] = withdrawn
    ledger.count_contract_refusals(contract_refusals, now=now)
    counts[STALE_NEEDS_FIX] = ledger.stale_needs_fix(
        before=now - config.stale_after, environment=environment, now=now, tracker_key=config.tracker_key,
    )
    counts[FILES_BUSY_COUNT] = ledger.hold_busy()
    stopped, parked, failed = notify_stops(config, ledger, transport)
    if failed:
        counts[STOP_NOTICE_FAILED] = failed
    return {**counts, UNDRAFTABLE: undraftable, STOPPED: stopped, PARKED: parked, REFUSED: refusals}


def _last_evidence(history: object) -> dict[str, object]:
    """Pure. The evidence of a row's last history entry, or {}."""
    entries = cast(list[object], history) if isinstance(history, list) else []
    last = cast(dict[str, object], entries[-1]) if entries and isinstance(entries[-1], dict) else {}
    return cast(dict[str, object], last["evidence"]) if isinstance(last.get("evidence"), dict) else {}


def failed_reviewers(history: object) -> str:
    """Pure. Each reviewer's reason a `review_unavailable` park recorded (`run.chain_error`), masked,
    as a list; "" for none."""
    failures = _last_evidence(history).get("failed_reviewers")
    reasons = cast(list[object], failures) if isinstance(failures, list) else []
    return "\n".join("- " + quoted_reason(str(reason)).replace("\n", " ") for reason in reasons)


def refile_rounds(history: object) -> str:
    """Pure. Each earlier round a `refile_stopped` park recorded (`RequeueLedger.refile_chain`): its
    item, code and reason, masked, as a list, oldest first; "" for none."""
    chain = _last_evidence(history).get("refile_chain")
    rounds = cast(list[object], chain) if isinstance(chain, list) else []
    return "\n".join(
        f"- #{entry.get('issue')} `{entry.get('code')}`: "
        + quoted_reason(str(entry.get("reason") or "")).replace("\n", " ")
        for entry in (cast(dict[str, object], item) for item in rounds if isinstance(item, dict)))


def park_comment(row: Mapping[str, Any], ready_label: str) -> str:
    """The one comment a park posts on its tracker issue (`notify_stops`): its code, its reason, for a
    `review_unavailable` park each reviewer's reason and for a `refile_stopped` park each earlier
    round's, then the one action (`PARK_ACTION`) and the relabel that re-arms it, and the marker
    naming the park so a retry finds it posted."""
    reviewers = failed_reviewers(row["history"]) if row["code"] == "review_unavailable" else ""
    rounds = refile_rounds(row["history"]) if row["code"] == "refile_stopped" else ""
    return (f"Praxis parked this item for a person: `{row['code']}`.\n\n> "
            + quoted_reason(str(row["reason"])).replace("\n", "\n> ")
            + "\n\n" + PARK_ACTION[row["code"]]
            + (f"\n\nThe reviewers' reasons:\n\n{reviewers}" if reviewers else "")
            + (f"\n\nThe earlier rounds' reasons:\n\n{rounds}" if rounds else "")
            + "\n\n" + PARK_RELABEL.format(ready_label=masked(ready_label))
            + f"\n\n<!-- praxis-stop:{row['marker']} -->")


def draft_stop_comment(row: Mapping[str, Any]) -> str:
    """The one comment a counted needs_fix that is neither an issue stop nor a park posts on its
    tracker issue (`notify_stops`): the drafter lane whose run stopped, its code, its reason
    (`quoted_reason`) and, for a review, each failed round's whole findings, masked, then its next
    step (`DRAFT_NEXT`: another draft, an agent job, or a person when no configured drafter or agent
    lane may take it), and the marker naming the stop so a retry finds it posted."""
    lane = masked(str(row["lane"])) if row.get("lane") else "unknown"
    review = reviews_text(row["history"]) if row["code"] == "review_findings" else ""
    reason = quoted_reason(str(row["stop_reason"] or row["reason"]))
    action = str(row["reason"]).partition(" (")[0]
    return (f"Praxis stopped a draft on this item: `{row['code']}`, drafter lane `{lane}`.\n\n> "
            + reason.replace("\n", "\n> ")
            + (f"\n\nThe review rounds' findings:\n\n{review}" if review else "")
            + "\n\n" + DRAFT_NEXT[row["next"]].format(action=masked(action))
            + f"\n\n<!-- praxis-stop:{row['marker']} -->")


def stop_comment(row: Mapping[str, Any], ready_label: str) -> str:
    """The one comment a stop posts on its tracker issue (`notify_stops`): its code, its reason and,
    for a review, each failed round's whole findings (`review_findings.reviews_text`), masked, then what a
    person does next, and a marker naming the stop so a retry finds it posted. A park that is not an
    issue stop says what to fix instead (`park_comment`): the fault is not the issue's. Any other
    counted needs_fix says what happens next (`draft_stop_comment`)."""
    if row["code"] not in ANNOUNCED:
        return draft_stop_comment(row)
    if row["code"] not in ISSUE_STOPS:
        return park_comment(row, ready_label)
    reason = quoted_reason(str(row["reason"]).removeprefix("withdrawn: "))
    review = reviews_text(row["history"]) if row["code"] != "issue_foreign_repository" else ""
    return (f"Praxis stopped on this item: `{row['code']}`.\n\n> " + reason.replace("\n", "\n> ")
            + (f"\n\nThe review rounds' findings:\n\n{review}" if review else "")
            + "\n\n" + STOP_ACTION[row["stage"]].format(ready_label=masked(ready_label))
            + withdrawn_create_hint(row, reason)
            + f"\n\n<!-- praxis-stop:{row['marker']} -->")


def withdrawn_create_hint(row: Mapping[str, Any], masked_reason: str) -> str:
    """For a withdrawn stop refused `issue_file_missing_at_base`, one sentence naming the missing path
    and the `(create)` mark that admits a new file; any other withdrawn stop keeps today's text."""
    if row["stage"] != "withdrawn" or row["code"] != "issue_file_missing_at_base":
        return ""
    _, _, path = masked_reason.partition("issue_file_missing_at_base: ")
    path = path.strip()
    return (f" If `{path}` is a new file, add `(create)` after it in `## Files`." if path else "")


def notify_stops(config: Config, ledger: Ledger,
                 transport: github.Transport) -> tuple[dict[str, int], dict[str, int], int]:
    """Say once on each tracker issue why Praxis stopped on it (`Ledger.stops`: an intake refusal of
    its text, a needs_fix with no retry left, a park that waits on a person, or any other counted
    needs_fix once requeue decided its next step), through the tracker transport, and take the ready
    label off a needs_fix stop (`RELABEL_STOPS`) so a relabel re-arms it, recording each
    (`Ledger.noticed`), so each is said once per stop and a failure is retried on the next pass. No
    stop pages: the measurement pass pages a run of them (`praxis-same-reason-stops`).
    Returns each issue stop or stopped draft whose comment was due and each park announced this
    pass, by `<item> <code>`, and how many sends failed."""
    stopped: dict[str, int] = {}
    parked: dict[str, int] = {}
    failed = 0
    for row in ledger.stops(config.tracker_key, claimable=config.claimable, agent_lanes=config.agent_lanes):
        item = f"{row['repo']}#{row['issue']} {row['code']}"
        if row["code"] in ISSUE_STOPS or row["code"] not in ANNOUNCED:
            stopped[item] = 1
        try:
            github.comment_once(transport, config.tracker, int(row["issue"]),
                                stop_comment(row, config.ready_label))
        except Exception as exc:  # noqa: BLE001 - the next pass retries.
            failed += 1
            log(f"{row['repo']}#{row['issue']}", "stop_notice", f"retry:{type(exc).__name__}",
                "praxis-intake")
            continue
        unlabelled = row["code"] in RELABEL_STOPS
        if unlabelled:
            try:
                github.unlabel(transport, config.tracker, int(row["issue"]), config.ready_label)
            except Exception as exc:  # noqa: BLE001 - retry removal without posting the comment twice.
                failed += 1
                log(f"{row['repo']}#{row['issue']}", "stop_unlabel", f"retry:{type(exc).__name__}",
                    "praxis-intake")
                continue
        ledger.noticed(row["repo"], int(row["issue"]), str(row["marker"]), unlabelled=unlabelled)
        if row["code"] in ANNOUNCED and row["code"] not in ISSUE_STOPS:
            parked[item] = 1
    return stopped, parked, failed


def infra_retry_class(reason: str, classes: Mapping[str, re.Pattern[str]]) -> str | None:
    """Match the entire failure reason against the operator's approved infrastructure classes."""
    return next((label for label, pattern in classes.items() if pattern.fullmatch(reason)), None)


def _recover(
    recovery: Recovery, now: datetime, release: Callable[[], dict[str, int]],
) -> dict[str, int]:
    """Serialize one run per marker, writing its receipt only after ledger recovery commits."""
    marker = recovery.marker
    marker.parent.mkdir(parents=True, exist_ok=True)
    with locked(marker.with_name(marker.name + ".lock")):
        if marker.exists():
            return {}
        counts = release()
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=marker.parent, delete=False) as handle:
                temporary = Path(handle.name)
                json.dump({"ran_at": now.isoformat(), "counts": counts, "reason": recovery.reason},
                          handle, sort_keys=True)
                handle.write("\n")
            temporary.replace(marker)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return counts


def infra_retry(
    ledger: Ledger, keys: Collection[tuple[str, int]], recovery: InfraRecovery, *, now: datetime,
) -> dict[str, int]:
    """Give one additional attempt to rows whose last failure matches an approved class."""
    labels: dict[tuple[str, int], str] = {}
    spent: Counter[str] = Counter()

    def eligible(row: dict[str, Any]) -> bool:
        label = infra_retry_class(row["reason"], recovery.classes)
        if label is None:
            return False
        labels[row["repo"], row["issue"]] = label
        if retry_spent(row["history"]):
            spent[label] += 1
        return True

    def release() -> dict[str, int]:
        released = ledger.recover_needs_fix(keys, reason=recovery.reason, eligible=eligible)
        counts = {f"infra retry: {label}": 0 for label in labels.values()}
        for key in released:
            counts[f"infra retry: {labels[key]}"] += 1
        for label, count in spent.items():
            counts[f"infra retry: {label} (candidates that had spent their retry)"] = count
        return counts

    return _recover(recovery, now, release)


def infra_retry_stale(
    ledger: Ledger, keys: Collection[tuple[str, int]], recovery: StaleRecovery, *, now: datetime,
) -> dict[str, int]:
    """Retry a prior recovery whose failed file is absent from the refreshed specification."""
    def eligible(row: dict[str, Any]) -> bool:
        match = recovery.file_refusal.fullmatch(row["reason"])
        files: object = row["specification"].get("files")
        history = cast(list[dict[str, Any]], row["history"])
        return (match is not None and match["path"] is not None and isinstance(files, list)
                and match["path"] not in files
                and any(step.get("reason") == recovery.prior_reason for step in history))

    def release() -> dict[str, int]:
        released = ledger.recover_needs_fix(keys, reason=recovery.reason, eligible=eligible)
        return {"infra retry: released again after a stale specification": len(released)}

    return _recover(recovery, now, release)
