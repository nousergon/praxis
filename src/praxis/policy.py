"""What may land: the shared red-line classifier, declared holds and authority-bearing paths.

Classification is `nousergon_lib.redline` (the classifier the fleet's merge queues run, over the
operator's red-line policy file). Holds and authority-bearing paths are another repository's
*data*, read at its branch head with `git show` from the checkout Praxis already keeps for it; no
code of that repository is imported. Every unknown fails closed: an unreadable policy, holds
document, restriction list or diff is a refusal with its reason, never headroom.

A queue route (`Route.queue`) lands through these steps instead of natively: `land` opens the
pull request and hands it to GitHub only when it is not a red line and no hold covers it; `state`
reconciles GitHub's answer and hands a red line over once the configured approver's review
approves its exact head.
"""
from __future__ import annotations

import fnmatch
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from nousergon_lib.redline import Finding, RedLinePolicy, classify_git, classify_issue, load_policy
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from praxis.adapters import SHA
from praxis.adapters import policy as authorize
from praxis.github import (
    GitHubError,
    Transport,
    approved_at,
    find_pull,
    merge_when_ready,
    open_pull_request,
    pull_state,
    withdraw,
)
from praxis.issue_spec import RED_LINE_MARK, UNCLASSIFIED_MARK
from praxis.records import Mark


class Unavailable(RuntimeError):
    """What landing must know could not be read; the caller holds."""


_DATA = ConfigDict(strict=True, frozen=True, extra="ignore", populate_by_name=True)


class Hold(BaseModel):
    """One declared merge hold: live in [`from`, `until`), naming repositories, pull requests
    (`owner/name#N`) or branches (`owner/name:<glob>`)."""
    model_config = _DATA
    id: str = Field(min_length=1)
    start: AwareDatetime | None = Field(default=None, alias="from")
    until: AwareDatetime
    repos: list[str] = Field(default_factory=lambda: list[str]())
    prs: list[str] = Field(default_factory=lambda: list[str]())
    branches: list[str] = Field(default_factory=lambda: list[str]())

    def covers(self, repo: str, branch: str, pull: int | None, now: datetime) -> bool:
        if now >= self.until or (self.start is not None and now < self.start):
            return False
        globs = [glob for owner, _, glob in map(lambda entry: entry.partition(":"), self.branches)
                 if owner == repo]
        return (repo in self.repos or (pull is not None and f"{repo}#{pull}" in self.prs)
                or any(fnmatch.fnmatchcase(branch, glob) for glob in globs))


class Holds(BaseModel):
    model_config = _DATA
    holds: list[Hold]


class Restrictions(BaseModel):
    """The authority-bearing paths (`never-merge-sets/1`): exact paths of the authority repository,
    and per repository exact paths or directory prefixes (ending in `/`)."""
    model_config = _DATA
    schema_: Literal["never-merge-sets/1"] = Field(alias="schema")
    authority_bearing_repo: str
    authority_bearing_paths: list[str]
    repo_authority_bearing_paths: dict[str, list[str]]

    def bearing(self, repo: str) -> Callable[[list[str]], str | None]:
        """The classifier's authority callback for `repo` (`owner/name`): the first changed path
        that is authority-bearing there."""
        exact = sorted(self.authority_bearing_paths) if repo == self.authority_bearing_repo else []
        entries = self.repo_authority_bearing_paths.get(repo, [])

        def hit(paths: list[str]) -> str | None:
            return next((p for p in exact if p in paths), None) or next(
                (p for entry in entries for p in sorted(paths)
                 if p == entry or (entry.endswith("/") and p.startswith(entry))), None)
        return hit


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True,
                          timeout=300).stdout


@dataclass(frozen=True)
class Authority:
    """The landing authority as configured (`records.LandingAuthority`), read at call time."""
    redline_policy: Path
    #: The checkout of the repository that holds the holds and restriction documents.
    root: Path
    ref: str
    holds: str
    restrictions: str
    approver: str
    #: The status-check contexts a repository's branch rules require (`github.required_checks`),
    #: read at use: the classifier's guard-workflow test needs them, and GitHub is their one home.
    contexts: Callable[[str], list[str]]

    @classmethod
    def from_config(cls, config: Mapping[str, Any], checkout: Path,
                    contexts: Callable[[str], list[str]]) -> Authority:
        return cls(Path(config["redline_policy"]), checkout, config.get("ref", "main"), config["holds"],
                   config["restrictions"], config["approver"], contexts)

    def document(self, path: str) -> bytes:
        """One data document at the repository's branch head, fetched first so a hold declared
        minutes ago applies."""
        try:
            git(self.root, "fetch", "-q", "origin", self.ref)
            return subprocess.run(["git", "-C", str(self.root), "show", f"origin/{self.ref}:{path}"],
                                  check=True, capture_output=True, timeout=60).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise Unavailable(f"{path} unreadable ({type(exc).__name__})") from None

    def policy(self, repo: str | None = None) -> RedLinePolicy:
        """The red-line policy file, and with `repo` the contexts that repository's rules require."""
        try:
            found = load_policy(self.redline_policy)
        except (OSError, ValueError) as exc:  # yaml.YAMLError and ValidationError are ValueErrors
            raise Unavailable(f"red-line policy unreadable ({type(exc).__name__})") from None
        if repo is None:
            return found
        try:
            required = self.contexts(repo)
        except (OSError, GitHubError) as exc:
            raise Unavailable(f"required checks unreadable ({type(exc).__name__})") from None
        return found.model_copy(update={"required_contexts": sorted({*found.required_contexts, *required})})

    def restricted(self) -> Restrictions:
        try:
            return Restrictions.model_validate_json(self.document(self.restrictions))
        except ValidationError as exc:
            raise Unavailable(f"{self.restrictions} invalid ({exc.error_count()} errors)") from None

    def hold(self, repo: str, branch: str, *, pull: int | None = None, now: datetime | None = None) -> str:
        """The id of the live hold covering `repo`, or ""."""
        try:
            holds = Holds.model_validate_json(self.document(self.holds)).holds
        except ValidationError as exc:
            raise Unavailable(f"{self.holds} invalid ({exc.error_count()} errors)") from None
        when = now or datetime.now(UTC)
        return next((row.id for row in holds if row.covers(repo, branch, pull, when)), "")

    def findings(self, root: Path, repo: str, base: str, head: str) -> list[Finding]:
        """Every red-line finding on each commit of exactly `base..head`, oldest first, each graded
        with its own `Red-line:` trailers (`nousergon_lib.redline.classify_git`)."""
        if not SHA.fullmatch(base) or not SHA.fullmatch(head):
            raise ValueError("exact commit required")
        policy, bearing = self.policy(repo), self.restricted().bearing(repo)
        try:
            return [found for sha in git(root, "rev-list", "--reverse", f"{base}..{head}").split()
                    for found in classify_git(root, repo.rsplit("/", 1)[-1], sha, policy, authority=bearing)]
        except (OSError, subprocess.SubprocessError) as exc:
            raise Unavailable(f"the range could not be classified ({type(exc).__name__})") from None


def issue_classifier(authority: Authority) -> Callable[[str, list[str], str, str, list[str]], list[Mark]]:
    """Intake's red-line reading of an issue before it is drafted (`intake.Classifier`): the same
    policy file and authority-bearing paths as landing, over the issue's declared files, labels and
    text (`nousergon_lib.redline.classify_issue`). Raises `Unavailable` when either cannot be read."""
    found, restricted = authority.policy(), authority.restricted()

    def marks(repo: str, files: list[str], title: str, body: str, labels: list[str]) -> list[Mark]:
        findings = classify_issue(repo.rsplit("/", 1)[-1], files, found, title=title, body=body,
                                  labels=labels, authority=restricted.bearing(repo))
        return [RED_LINE_MARK] if findings else []
    return marks


def lines(findings: list[Finding]) -> list[int]:
    return sorted({found.line for found in findings})


def policy(authority: Authority, payload: dict[str, Any], *, root: Path, target: str, ready_label: str,
           found_done_gate: object, read_issue: Callable[[str, int], dict[str, Any]]) -> dict[str, Any]:
    """The authority check on an exact head (`adapters.policy`) with the shared classifier and the
    declared holds. What cannot be read refuses the head with its reason."""
    repo = str(payload["repo"])
    try:
        first = authority.findings(root, repo, payload["base"], payload["head"])[:1]
        hold = authority.hold(repo, target)
    except Unavailable as exc:
        return {"head": payload["head"], "allowed": False, "red_line": "", "reason": str(exc)}
    verdict: dict[str, Any] = dict(authorize(
        payload, root=root, ready_label=ready_label, found_done_gate=found_done_gate,
        classify=lambda _root, _repo, _sha: first[0].text() if first else "",
        declared_hold=lambda _repo, _now: hold or None, read_issue=read_issue))
    return {**verdict, "reason": f"declared hold {hold}"} if hold and not verdict["allowed"] else verdict


AWAITING_APPROVAL = "awaiting the approver's review at this head"


def land(authority: Authority, transport: Transport, payload: dict[str, Any], *, root: Path,
         message: str) -> dict[str, Any]:
    """Open the reviewed draft's pull request (or find the one a lost answer opened) and hand it to
    GitHub only when it carries no red line and no hold covers it. Its receipt records the red-line
    reading the state step needs; an unreadable one is recorded as a red line (fail closed)."""
    repo, head, target = str(payload["repo"]), str(payload["head"]), str(payload["target"])
    marks: list[str] = payload["specification"].get("marks") or []
    try:
        found = lines(authority.findings(root, repo, payload["base"], head))
        hold = authority.hold(repo, target)
        if UNCLASSIFIED_MARK in marks:
            hold = "draft classification unavailable"
    except Unavailable as exc:
        found, hold = [3], str(exc)
    if RED_LINE_MARK in marks and not found:
        found = [3]
    title, _, body = message.partition("\n")
    if found:
        body += f"\nRed-line: {', '.join(map(str, found))}"
    found_pull = find_pull(transport, repo=repo, branch=payload["branch"], base=target)
    if found_pull["state"] == "ambiguous":
        raise GitHubError("the branch's pull requests are ambiguous")
    if found_pull["state"] == "opened":
        pull, url = int(found_pull["pull"]), str(found_pull["url"])
    else:
        opened = open_pull_request(transport, repo=repo, head=payload["branch"], base=target,
                                   title=title, body=body.strip())
        pull, url = int(opened["number"]), str(opened["url"])
    receipt = {"repo": repo, "head": head, "target": target, "pull": pull, "url": url,
               "pending_merge": True, "reviewed_red_line": bool(found) and UNCLASSIFIED_MARK not in marks}
    try:
        return {**receipt, **arm(authority, transport, receipt, hold=hold, red_line=bool(found))}
    except GitHubError as exc:  # the state step hands it over again
        return {**receipt, "auto_merge": False, "reason": f"handing over could not be verified ({exc})"}


def arm(authority: Authority, transport: Transport, receipt: Mapping[str, Any], *, hold: str,
        red_line: bool) -> dict[str, Any]:
    """Reconcile one pull request with the policy at its recorded head, every time it is read:
    handed to GitHub (`github.merge_when_ready`) when it may land, and taken back
    (`github.withdraw`: auto-merge off, out of the merge queue) when a hold covers it, its
    authority could not be read, or it is a red line its approver has not approved at that head."""
    repo, pull, head = str(receipt["repo"]), int(receipt["pull"]), str(receipt["head"])
    read = transport("GET", f"/repos/{repo}/pulls/{pull}", None)
    if not isinstance(read, dict):
        raise GitHubError("the pull request was not returned")
    read = cast(dict[str, Any], read)
    reason = f"held: {hold}" if hold else ""
    if not reason and red_line and not approved_at(transport, repo=repo, number=pull, head=head,
                                                   approver=authority.approver):
        reason = f"{AWAITING_APPROVAL} on {receipt.get('url')}"
    if reason:
        withdraw(transport, pull=read)
        return {"auto_merge": False, "reason": reason}
    status = merge_when_ready(transport, repo=repo, number=pull, sha=head, pull=read)
    return {"auto_merge": True, "reason": status}


_GITHUB = ConfigDict(extra="ignore", frozen=True)


class _Repository(BaseModel):
    model_config = _GITHUB
    full_name: str = ""


class _Ref(BaseModel):
    model_config = _GITHUB
    ref: str = ""
    sha: str = ""
    repo: _Repository | None = None


class _User(BaseModel):
    model_config = _GITHUB
    login: str = ""


class Pull(BaseModel):
    """The fields of a GitHub pull request landing reads."""
    model_config = _GITHUB
    number: int
    node_id: str = ""
    state: str = ""
    draft: bool | None = None
    html_url: str = ""
    head: _Ref
    base: _Ref
    user: _User | None = None
    auto_merge: dict[str, Any] | None = None


_PULLS = TypeAdapter(list[Pull])


def state(authority: Authority, transport: Transport, payload: dict[str, Any]) -> dict[str, Any]:
    """GitHub's state for a queue route's pull request at its recorded head. An open one is handed
    over again (idempotent), so a red line arms once approved and a lifted hold releases it. A head
    that moved is ejected, and its auto-merge is turned off first."""
    repo, pull, head = str(payload["repo"]), int(payload["pull"]), str(payload["head"])
    read = transport("GET", f"/repos/{repo}/pulls/{pull}", None)
    try:
        row = Pull.model_validate(read)
    except ValidationError:
        return {"state": "unknown", "reason": "the pull request could not be read"}
    if row.head.sha != head:
        if row.state == "open":
            withdraw(transport, pull=row.model_dump())
        return {"state": "ejected", "reason": "pull request no longer matches the recorded head"}
    answer = pull_state(transport, repo=repo, number=pull, expected_head=head, pull=read)
    if answer != "open":
        return {"state": answer}
    try:
        hold = authority.hold(repo, row.base.ref, pull=pull)
    except Unavailable as exc:
        hold = str(exc)
    armed = arm(authority, transport, payload, hold=hold, red_line=payload.get("reviewed_red_line") is True)
    return {"state": "open", "reason": armed["reason"]}


def approved(authority: Authority, transport: Transport, repo: str, author: str, *,
             target: str = "main") -> list[dict[str, Any]]:
    """Reconcile every open pull request `author` (an agent's App login) opened in `repo` from its
    own branches, armed or not, with the exact-head policy (`arm`): handed over once the approver
    approved its current head and no hold covers it, taken back when either stops being true.
    Agent pull requests opened outside Praxis land through the same path."""
    armed: list[dict[str, Any]] = []
    listed = transport("GET", f"/repos/{repo}/pulls?state=open&per_page=100", None)
    try:
        pulls = _PULLS.validate_python(listed)
    except ValidationError:
        raise GitHubError("the pull request list could not be read") from None
    if len(pulls) >= 100:  # one page is all it reads: more would leave some unreconciled
        raise GitHubError("the pull request list could not be read")
    for row in pulls:
        source = row.head.repo.full_name if row.head.repo else ""
        if (row.user is None or row.user.login != author or row.draft is not False
                or source != repo or row.base.ref != target or not SHA.fullmatch(row.head.sha)):
            continue
        receipt = {"repo": repo, "pull": row.number, "head": row.head.sha, "url": row.html_url}
        try:
            hold = authority.hold(repo, row.base.ref, pull=row.number)
        except Unavailable as exc:
            hold = str(exc)
        try:
            armed.append({"pull": row.number, **arm(authority, transport, receipt, hold=hold, red_line=True)})
        except GitHubError as exc:  # one unreadable pull request never stops the others
            armed.append({"pull": row.number, "auto_merge": False, "reason": f"not reconciled ({exc})"})
    return armed


#: `merge_group`'s exit statuses: the required check's own pass, fail, and fail-closed unknown.
ALLOW, DENY, UNREADABLE = 0, 1, 2
#: More entries than a merge queue builds into one group: the walk is broken, not long.
GROUP_ENTRIES_MAX = 100


def merge_group(authority: Authority, transport: Transport, *, root: Path, repo: str, target: str,
                base: str, head: str) -> tuple[int, str]:
    """The authority check on the exact revision the merge queue is about to merge, run as a
    required status check on `merge_group` events, so authority revoked after a pull request was
    handed over still stops it at landing. The group `base..head` is a first-parent chain of merge
    commits (the queue's merge method), each merging one queued pull request's head; each must be
    uncovered by a hold, and each red line approved by the approver at exactly that head. Anything
    that cannot be read, or a group of another shape, is `UNREADABLE`: the check fails closed."""
    if not SHA.fullmatch(base) or not SHA.fullmatch(head):
        return UNREADABLE, "exact commits required"
    try:
        git(root, "fetch", "-q", "origin", base, head)
        if hold := authority.hold(repo, target):
            return DENY, f"held: {hold}"
        entries: list[tuple[str, str]] = []
        at = head
        while at != base:
            parents = git(root, "rev-list", "--parents", "-n", "1", at).split()[1:]
            if len(parents) != 2 or len(entries) >= GROUP_ENTRIES_MAX:
                return UNREADABLE, "the merge group is not a chain of merge commits from its base"
            entries.append((parents[0], parents[1]))
            at = parents[0]
        for first, tip in reversed(entries):
            found = [row for row in _PULLS.validate_python(
                transport("GET", f"/repos/{repo}/commits/{tip}/pulls", None))
                if row.head.sha == tip and row.state == "open"]
            if len(found) != 1:
                return UNREADABLE, f"no single open pull request at {tip[:12]}"
            number = found[0].number
            if hold := authority.hold(repo, target, pull=number):
                return DENY, f"#{number} held: {hold}"
            if authority.findings(root, repo, first, tip) and not approved_at(
                    transport, repo=repo, number=number, head=tip, approver=authority.approver):
                return DENY, f"#{number} {AWAITING_APPROVAL}"
    except (Unavailable, GitHubError, ValidationError, OSError, subprocess.SubprocessError) as exc:
        return UNREADABLE, f"authority unreadable ({type(exc).__name__})"
    return ALLOW, f"{len(entries)} pull requests may land"
