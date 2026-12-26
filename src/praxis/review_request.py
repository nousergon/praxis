"""Review requests: a pull request Praxis did not write, reviewed at an exact head on request.

The operator names a review list in host configuration (`records.ReviewRequestSettings`): an issue
whose comments each ask for one round, first line `CODEX REVIEW READY <repo>#<pr> r<round> <head>`
and the round's prompt after it. Serve's tick records each request in the ledger
(`Ledger.admit_requests`, `intake`); a worker slot claims one like an item (`run.Runner.request`),
runs the existing review step at that head with a reviewer of another family than the writer's,
and posts one verdict comment (`verdict_comment`). Nothing here merges, labels or pushes: a request
reads its pull request and writes one comment, and that is all it can reach.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from praxis import github
from praxis.records import ReviewRequestSettings
from praxis.review_findings import review_text

if TYPE_CHECKING:
    from praxis.ledger import Ledger

#: A request comment's first line, kept exactly as requesters already write it.
REQUEST_LINE = re.compile(
    r"CODEX REVIEW READY (?P<repo>[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?)#(?P<pull>[1-9][0-9]*)"
    r" r(?P<round>[0-9]+) (?P<head>[0-9a-f]{40})[ \t]*")
#: A commit message's `Co-Authored-By` trailer values (git interpret-trailers keys are any case).
TRAILER = re.compile(r"(?im)^co-authored-by:[ \t]*(.+?)[ \t]*$")
#: Why a request ends without a verdict. `repository_unrouted`: it names a repository this host
#: has no route for; `fork_pull_request`: its head lives in another repository; `writer_family_unknown`:
#: no configured mapping names exactly one family for its commits' co-authors and its branch;
#: `no_cross_family_reviewer`: no configured reviewer of another family may see it;
#: `same_family_reviewer`: the verdict came from the writer's own family; `head_moved` and
#: `pull_closed` cancel it, as does `already_answered`: the pull request already carries a verdict for
#: that head (`answered`), from Praxis's own earlier attempt or from any other reviewer.
RequestReason = Literal["repository_unrouted", "fork_pull_request", "writer_family_unknown",
                        "no_cross_family_reviewer", "same_family_reviewer", "head_moved", "pull_closed",
                        "already_answered"]
#: The first line a verdict comment starts with, per review verdict: only a pass is a PASS.
VERDICT_WORDS: Mapping[str, str] = {"pass": "PASS", "findings": "FAIL", "unclear": "FAIL"}


@dataclass(frozen=True)
class Desk:
    """What a runner needs to answer review requests: the review list's settings (its writer-family
    mappings) and a GitHub transport for a routed repository."""
    settings: ReviewRequestSettings
    connect: Callable[[str], github.Transport]


def parse(comment: Mapping[str, Any], routes: Collection[str]) -> dict[str, Any] | None:
    """Pure. One review-list comment as its ledger row, or None when its first line is no request.
    A short repository name resolves against the routed repositories; one this host has no route
    for is recorded refused, so it is seen, never silently dropped."""
    body = str(comment.get("body") or "")
    first, _, prompt = body.partition("\n")
    found = REQUEST_LINE.fullmatch(first.rstrip("\r"))
    number, at = comment.get("id"), comment.get("created_at")
    if found is None or type(number) is not int or not isinstance(at, str):
        return None
    named = found["repo"]
    matches = [repo for repo in routes if repo == named or ("/" not in named and repo.split("/")[1] == named)]
    repo = matches[0] if len(matches) == 1 else named
    routed = len(matches) == 1
    return {"repo": repo, "pull": int(found["pull"]), "round": int(found["round"]), "head": found["head"],
            "comment": number, "prompt": prompt.strip(), "requested_at": at,
            "stage": "pending" if routed else "refused", "reason": "" if routed else "repository_unrouted"}


def list_print(transport: github.Transport, settings: ReviewRequestSettings) -> tuple[object, ...]:
    """The review list as serve's rest compares it (`host.Watch`): its comment count and when it
    last changed, one GitHub call; a new comment changes both."""
    issue = github.read_issue(transport, settings["repo"], settings["issue"])
    return issue.get("comments"), issue.get("updated_at")


def intake(transport: github.Transport, ledger: Ledger, settings: ReviewRequestSettings,
           routes: Collection[str]) -> int:
    """Record every request on the review list (`Ledger.admit_requests`): how many new ones wait."""
    comments = github.issue_comments(transport, settings["repo"], settings["issue"])
    rows = [row for comment in comments if (row := parse(comment, routes)) is not None]
    return ledger.admit_requests(rows) if rows else 0


def writer_family(messages: Sequence[str], branch: str, settings: ReviewRequestSettings) -> str | None:
    """Pure. The writer's model family: every commit's `Co-Authored-By` values and the head branch's
    prefix, each mapped by configuration, must name exactly one family between them. A co-author no
    mapping names, or one two families' mappings name, is unknown; unknown is None, never a guess."""
    found: set[str] = set()
    for message in messages:
        for value in TRAILER.findall(message):
            named = {family for text, family in settings["trailers"].items() if text.lower() in value.lower()}
            if len(named) != 1:
                return None
            found |= named
    found |= {family for prefix, family in settings["branches"].items() if branch.startswith(prefix)}
    return next(iter(found)) if len(found) == 1 else None


def head_of(pull: Mapping[str, Any]) -> tuple[str, str, str]:
    """Pure. A pull request's head as GitHub reads it: its commit, branch and repository (each ""
    when GitHub gave none)."""
    source: object = pull.get("head")
    head = cast(dict[str, Any], source) if isinstance(source, dict) else {}
    where: object = head.get("repo")
    repo = cast(dict[str, Any], where) if isinstance(where, dict) else {}
    return str(head.get("sha") or ""), str(head.get("ref") or ""), str(repo.get("full_name") or "")


def moved(pull: Mapping[str, Any], head: str) -> RequestReason | None:
    """Pure. Why a request's pull request no longer stands at its head: closed, or a new head."""
    if pull.get("state") != "open":
        return "pull_closed"
    return "head_moved" if head_of(pull)[0] != head else None


def answered(comments: Sequence[Mapping[str, Any]], head: str) -> bool:
    """Pure. Whether any comment, from any author, already gives a verdict at `head`: its first line
    is `PASS at head <head>` or `FAIL at head <head>`, the line `verdict_comment` writes."""
    lines = {f"{word} at head {head}" for word in set(VERDICT_WORDS.values())}
    return any(str(c.get("body") or "").partition("\n")[0].strip() in lines for c in comments)


def verdict_comment(review: Mapping[str, Any], head: str, *, round_: int | None, writer: str) -> str:
    """Pure. The one verdict text: `PASS at head <sha>` or `FAIL at head <sha>`, the reviewer's
    family beside the writer's, the request's round when it has one, and the findings
    (`review_findings.review_text`), else the reviewer's reason. The reviewer App's review
    (`app_review`) carries the same text."""
    word = VERDICT_WORDS.get(str(review.get("verdict")), "FAIL")
    reason = review.get("reviewer_reason") or review.get("reason") or ""
    body = review_text({"findings": review.get("findings") or [], "reviewer_reason": reason})
    return "\n".join([f"{word} at head {head}", "",
                      f"Reviewer family: {review.get('family')} (writer's family: {writer})"
                      + (f"; round r{round_}." if round_ is not None else "."),
                      "", "Findings:" if review.get("findings") else "Reason:", body or "- none given"])
