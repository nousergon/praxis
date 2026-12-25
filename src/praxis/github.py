"""The GitHub calls: open a pull request and settle it through the native merge queue, and file,
replace and close tracker issues."""
from __future__ import annotations

import base64
import binascii
import http.client
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Collection, Iterable, Mapping
from typing import Any, Literal, NamedTuple, TypeGuard, cast

from nousergon_lib.review_policy import COMPLEXITY_LABEL_PREFIX, complexity_of

from praxis import issue_spec
from praxis.records import (
    COMPLEXITIES,
    SHA,
    Complexity,
    FiledIssue,
    FileReceipt,
    GitHubOutage,
    Replacement,
)

#: The public GitHub REST endpoint. A private deployment may name another one in its config.
API = "https://api.github.com"
#: A pull request's merge state as the ledger acts on it. `open` is still waiting; `checks_red` (a
#: required check failed), `base_red` (every red required check failed outside the change:
#: `outside_change`) and `unknown` are refusals, never a landing; `conflicted` was marked
#: superseded, its auto-merge off, because it could not take its base.
PullState = Literal["merged", "closed", "ejected", "checks_red", "base_red", "conflicted", "open", "unknown",
                    "unapproved_merge"]
#: The comment on a pull request which conflicts with its base: Praxis turned its auto-merge off and
#: drafts the item again; posted once, so a retried pass does not repeat it.
SUPERSEDED = "superseded: merge_conflicted"
#: One GitHub call: method, path, optional JSON body; the decoded JSON answer or an empty mapping.
Transport = Callable[[str, str, dict[str, Any] | None], object]


#: The longest wait a GitHub retry time may set: a backstop against a malformed header, never
#: reached by GitHub's own limits, whose windows reset within the hour.
RETRY_CAP_SECONDS = 3600


class GitHubError(RuntimeError):
    """A GitHub call failed. Only its status or error class is recorded, never the response body;
    `status` is the HTTP status when GitHub answered with one. `throttled` is a rate limit as GitHub
    documents it (429, or 403 with `retry-after` or `x-ratelimit-remaining: 0`), and `retry_at`
    (epoch seconds) when it said to call again."""

    def __init__(self, message: str, status: int | None = None, *, throttled: bool = False,
                 retry_at: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.throttled = throttled
        self.retry_at = retry_at

    @property
    def outage(self) -> GitHubOutage | None:
        """GitHub's own failure, a rate limit or a server error, or None: the one decision that a
        GitHub call failed for no reason of the request's (`process.runner_fault`). A validation
        refusal (422) or a 403 without rate-limit headers (a permission) is the request's."""
        if self.status is None or not (self.throttled or self.status >= 500):
            return None
        return GitHubOutage(status=self.status, throttled=self.throttled, retry_at=self.retry_at)


def http_error(code: int, headers: Mapping[str, str], now: float) -> GitHubError:
    """Pure. A GitHub HTTP error answer as `GitHubError`, read from its status and headers alone:
    GitHub's documented rate-limit signals (`retry-after` seconds, else `x-ratelimit-remaining: 0`
    and the `x-ratelimit-reset` epoch), the retry time bounded by `RETRY_CAP_SECONDS`."""
    def whole(name: str) -> int | None:
        value = str(headers.get(name) or "").strip()
        return int(value) if value.isdigit() else None
    retry, remaining, reset = whole("retry-after"), whole("x-ratelimit-remaining"), whole("x-ratelimit-reset")
    throttled = code == 429 or (code == 403 and (retry is not None or remaining == 0))
    at = (now + retry if retry is not None
          else float(reset) if reset is not None and (throttled or code >= 500) and remaining == 0 else None)
    return GitHubError(f"HTTP {code}", code, throttled=throttled,
                       retry_at=None if at is None else min(at, now + RETRY_CAP_SECONDS))


def _is_dict(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def http_transport(token: str, api: str = API) -> Transport:
    """The real transport: one request to GitHub with the operator's token, its JSON answer decoded."""

    def send(method: str, path: str, body: dict[str, Any] | None = None) -> object:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(api + path, data=data, method=method, headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2026-03-10",
        })
        # Every way a call can fail is a GitHubError, so a caller's one handler covers the class: an
        # HTTP status, a refused connection, a read that timed out after the request was sent
        # (TimeoutError, an OSError urlopen does not wrap), a cut-off answer (http.client's
        # IncompleteRead and its other HTTPExceptions) and an answer that is not JSON.
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
            return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            headers = {key.lower(): value for key, value in (exc.headers or {}).items()}
            raise http_error(exc.code, headers, time.time()) from None
        except urllib.error.URLError as exc:
            raise GitHubError(type(exc.reason).__name__) from None
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise GitHubError(type(exc).__name__) from None

    return send


def repository_file(transport: Transport, repo: str, path: str, revision: str) -> str:
    """Read a regular UTF-8 file from the repository at a specific commit."""
    query = urllib.parse.urlencode({"ref": revision})
    row = transport("GET", f"/repos/{repo}/contents/{urllib.parse.quote(path)}?{query}", None)
    if (not _is_dict(row) or row.get("type") != "file" or row.get("encoding") != "base64"
            or not isinstance(row.get("content"), str)):
        raise GitHubError("repository file is unreadable")
    try:
        return base64.b64decode("".join(row["content"].split()), validate=True).decode("utf-8")
    except (binascii.Error, UnicodeError):
        raise GitHubError("repository file is unreadable") from None


def _label_names(rows: object) -> list[str]:
    if not _is_list(rows):
        raise GitHubError("GitHub did not return pull request labels")
    names: list[str] = []
    for row in rows:
        if not _is_dict(row) or not isinstance(name := row.get("name"), str):
            raise GitHubError("GitHub returned a malformed pull request label")
        names.append(name)
    return names


def pull_complexity(labels: object) -> Complexity | None:
    """Read the shared complexity convention from GitHub REST label objects."""
    try:
        return complexity_of(_label_names(labels))
    except GitHubError:
        return None


def label_pull(transport: Transport, repo: str, number: int, complexity: object) -> None:
    """Add the complexity label and confirm it is the PR's only complexity label."""
    level = complexity if isinstance(complexity, str) and complexity in COMPLEXITIES else "unknown"
    label = COMPLEXITY_LABEL_PREFIX + level
    path = f"/repos/{repo}/issues/{number}/labels"
    names = _label_names(transport("POST", path, {"labels": [label]}))
    if label not in names:
        # Adding an undefined label can succeed without attaching it. Define it using GitHub's
        # repository labels API. A concurrent create is harmless if the definition now exists.
        try:
            transport("POST", f"/repos/{repo}/labels", {"name": label, "color": "ededed"})
        except GitHubError as exc:
            if exc.status != 422:
                raise
            transport("GET", f"/repos/{repo}/labels/{urllib.parse.quote(label, safe='')}", None)
        names = _label_names(transport("POST", path, {"labels": [label]}))
    if [name for name in names if name.startswith(COMPLEXITY_LABEL_PREFIX)] != [label]:
        raise GitHubError("pull request complexity label is missing or ambiguous")


def ask_person(transport: Transport, repo: str, number: int, label: str | None) -> str:
    """Put the operator's ask label (`github.ask_label`) on a pull request Praxis holds for a person,
    so it appears on that person's list of asks; no label configured, nothing is called. Adding a
    label never removes one, and nothing here ever takes it off. Never raises: a failure is logged
    with its reason and returned, and never changes the hold. Returns "" once attached."""
    if not label:
        return ""
    try:
        names = _label_names(transport("POST", f"/repos/{repo}/issues/{number}/labels",
                                       {"labels": [label]}))
        reason = "" if label in names else "GitHub did not attach it"
    except GitHubError as exc:
        reason = f"{exc} ({exc.status})" if exc.status else str(exc)
    if reason:
        logging.getLogger(__name__).warning("ask_label repo=%s pull=%s outcome=failed reason=%s",
                                            repo, number, reason)
    return reason


def open_pull_request(transport: Transport, *, repo: str, head: str, base: str, title: str,
                      body: str, complexity: object) -> dict[str, Any]:
    """Open and label the pull request from branch `head` to `base`. The runner records the
    landing intent before this call,
    so a create whose answer is lost is found again by branch (`find_pull`) during
    reconciliation; the merge handoff (`merge_when_ready`) runs from the state step."""
    created = transport("POST", f"/repos/{repo}/pulls",
                        {"title": title, "head": head, "base": base, "body": body})
    if not _is_dict(created):
        raise GitHubError("the create response was not a pull request")
    number = created.get("number")
    if type(number) is not int or number < 1:
        raise GitHubError("the create response carried no pull number")
    label_pull(transport, repo, number, complexity)
    url = created.get("html_url")
    return {"number": number, "url": url if isinstance(url, str) else ""}


def find_pull(transport: Transport, *, repo: str, branch: str, base: str) -> dict[str, Any]:
    """The pull request a landing opened from `branch` into `base`, read from GitHub itself:
    `opened` with its number and URL when exactly one exists and it is open; `unopened` when no
    matching pull request was found at this lookup, which is only an observation at that moment: a
    create can still be in flight (GitHub may have accepted it and the answer gone unseen), so the
    ledger checks again on a later pass; anything else (several, or only closed ones) is
    `ambiguous`, for a person."""
    owner = repo.split("/", 1)[0]
    query = urllib.parse.urlencode({"state": "all", "head": f"{owner}:{branch}", "base": base,
                                    "per_page": 100})
    found = transport("GET", f"/repos/{repo}/pulls?{query}", None)
    if not _is_list(found):
        raise GitHubError("the pull request list was not returned")
    pulls = [row for row in found if _is_dict(row)]
    if len(pulls) != len(found):
        raise GitHubError("the pull request list held an entry that is not a pull request")
    if not pulls:
        return {"state": "unopened"}
    number = pulls[0].get("number")
    if len(pulls) == 1 and pulls[0].get("state") == "open" and type(number) is int and number > 0:
        url = pulls[0].get("html_url")
        return {"state": "opened", "pull": number, "url": url if isinstance(url, str) else ""}
    return {"state": "ambiguous"}


#: GitHub's native auto-merge (GraphQL `enablePullRequestAutoMerge`): GitHub merges the pull
#: request, or adds it to the branch's merge queue, once its required checks and rules pass, and
#: only while its head is still `expectedHeadOid`.
ENABLE_AUTO_MERGE = ("mutation($id: ID!, $head: GitObjectID!) { enablePullRequestAutoMerge("
                     "input: {pullRequestId: $id, expectedHeadOid: $head}) "
                     "{ pullRequest { autoMergeRequest { enabledAt } } } }")
#: Turns GitHub's auto-merge off: a head that moved past the reviewed commit must not merge.
DISABLE_AUTO_MERGE = ("mutation($id: ID!) { disablePullRequestAutoMerge(input: {pullRequestId: $id}) "
                      "{ pullRequest { autoMergeRequest { enabledAt } } } }")
#: GitHub refuses auto-merge for a pull request whose rules already pass ("clean status"); only a
#: refusal that says that and nothing else merges now. Any other status (unstable, has_hooks,
#: blocked) or a second refusal in the same answer is an error, never a merge.
ALREADY_MERGEABLE = re.compile(r".*\bis in clean status\b.*", re.IGNORECASE)


def _stop_auto_merge(transport: Transport, *, pull: dict[str, Any]) -> None:
    """Turn auto-merge off on a pull request that has it on, confirmed by GitHub's answer. Called
    only by `release`, which first decides whose auto-merge it is."""
    node = pull.get("node_id")
    if not _is_dict(pull.get("auto_merge")):
        return
    if not isinstance(node, str) or not node:
        raise GitHubError("the pull request was not returned")
    answer = transport("POST", "/graphql", {"query": DISABLE_AUTO_MERGE, "variables": {"id": node}})
    # Confirmed off only by GitHub's own answer: the mutation's pull request with no auto-merge.
    data = answer.get("data") if _is_dict(answer) else None
    disabled = data.get("disablePullRequestAutoMerge") if _is_dict(data) else None
    request = disabled.get("pullRequest") if _is_dict(disabled) else None
    if (not _is_dict(answer) or answer.get("errors") or not _is_dict(request)
            or "autoMergeRequest" not in request or request["autoMergeRequest"] is not None):
        raise GitHubError("GitHub did not turn off auto-merge")


#: Takes a pull request out of its branch's merge queue (GraphQL only: REST has no dequeue).
DEQUEUE_PULL_REQUEST = ("mutation($id: ID!) { dequeuePullRequest(input: {id: $id}) "
                        "{ mergeQueueEntry { id } } }")


class HoldUnconfirmed(GitHubError):
    """GitHub did not confirm that a held pull request is out of its merge: the hold is not done,
    so the state step fails, the item keeps waiting and `merge_hold_unconfirmed` pages."""


#: The state a held pull request reads when Praxis's own identity merged it, or had it merged, while
#: Praxis held it: a red line, or an unclassified range, landed with no person's approval.
UNAPPROVED_MERGE = "unapproved_merge"
#: Leads a held pull request's wait reason when a person, not Praxis, armed its auto-merge or put it
#: in the merge queue: the person's handoff, which the hold leaves alone and never pages.
HANDED_OFF = "handed off: "


def _login(user: object) -> str | None:
    """The login of a GitHub user object (an actor, `merged_by`, `enabled_by`), or None unread."""
    login = user.get("login") if _is_dict(user) else None
    return login if isinstance(login, str) and login else None


def held_merged(pull: dict[str, Any], own: str) -> dict[str, Any]:
    """The state answer for a held pull request GitHub reports merged, by who merged it
    (`merged_by`): Praxis's own identity `own` is `UNAPPROVED_MERGE`; anyone else is a person's
    handoff, merged and recorded with their login. Who it was unread, or no `own` to compare with,
    raises `HoldUnconfirmed`: neither landed nor called unapproved on a guess."""
    who = _login(pull.get("merged_by"))
    if who is None or not own:
        raise HoldUnconfirmed("who merged the held pull request is unreadable")
    if who == own:
        return {"state": UNAPPROVED_MERGE, "reason": "Praxis's own identity merged it while Praxis held it"}
    return {"state": "merged", "merged_by": who, "reason": f"merged by {who}"}


def release(transport: Transport, *, repo: str, number: int, pull: dict[str, Any], own: str,
            queue: bool) -> tuple[bool, str]:
    """The one way Praxis takes a pull request back from GitHub's merge: auto-merge turned off and,
    with `queue`, its merge-queue entry removed (the asynchronous merge enqueues with no auto-merge
    request to turn off). Only what Praxis's own login `own` did is undone: auto-merge another
    login turned on (`enabled_by`), or an entry another login made (the latest
    `added_to_merge_queue` actor), is that person's handoff and is left. An actor that cannot be
    read, or no `own` to compare with, raises `HoldUnconfirmed` before anything is undone; so does
    an undo GitHub does not confirm. GitHub keeps auto-merge on when someone with write access
    pushes a new head, so the state steps release a head that moved past its reviewed commit, a
    red check and a conflict here too. Returns whether anything was undone, and the login of a
    person whose handoff was left ("" when none). `pull` reads auto-merge off once it is."""
    acted, handoff = False, ""
    request = pull.get("auto_merge")
    if _is_dict(request):
        enabler = _login(request.get("enabled_by"))
        if enabler is None or not own:
            raise HoldUnconfirmed("who turned on auto-merge is unreadable")
        if enabler == own:
            acted = True
            try:
                _stop_auto_merge(transport, pull=pull)
            except GitHubError as exc:
                raise HoldUnconfirmed(str(exc), exc.status) from None
            pull["auto_merge"] = None
        else:
            handoff = enabler
    if queue:
        place, enqueuer = _merge_queue_entry(transport, repo, number)
        if place == "queued":
            if enqueuer is None or not own:
                raise HoldUnconfirmed("who put the pull request in the merge queue is unreadable")
            if enqueuer == own:
                acted = True
                _dequeue(transport, pull)
            else:
                handoff = handoff or enqueuer
    return acted, handoff


def hold(transport: Transport, *, repo: str, number: int, pull: dict[str, Any],
         own: str) -> dict[str, Any] | None:
    """Hold an open pull request for a person: `release` of everything Praxis's own login `own`
    handed to GitHub's merge, auto-merge and merge-queue entry. A person's handoff is left,
    answered open with `HANDED_OFF` and their login. Unconfirmed raises `HoldUnconfirmed`. Returns
    None when held; the state answer (`held_merged`) when GitHub merged it while it was being held,
    read again after any step that acted or failed; the handoff answer otherwise. One already
    merged when read is not held here: the caller's state read settles it with `held_merged`."""
    if pull.get("merged") is True:
        return None
    try:
        acted, handoff = release(transport, repo=repo, number=number, pull=pull, own=own, queue=True)
    except GitHubError as exc:
        merged = _merged_read(transport, repo, number)
        if merged is not None:
            return held_merged(merged, own)
        if isinstance(exc, HoldUnconfirmed):
            raise
        raise HoldUnconfirmed("GitHub did not confirm the hold", exc.status) from None
    merged = _merged_read(transport, repo, number) if acted else None
    if merged is not None:
        return held_merged(merged, own)
    if handoff:
        return {"state": "open", "handoff": handoff,
                "reason": f"{HANDED_OFF}{handoff} handed it to GitHub's merge"}
    return None


def _dequeue(transport: Transport, pull: dict[str, Any]) -> None:
    node = pull.get("node_id")
    if not isinstance(node, str) or not node:
        raise HoldUnconfirmed("the pull request was not returned")
    answer = transport("POST", "/graphql", {"query": DEQUEUE_PULL_REQUEST, "variables": {"id": node}})
    # Confirmed out only by GitHub's own answer: the mutation's removed queue entry, and no error.
    data = answer.get("data") if _is_dict(answer) else None
    removed = data.get("dequeuePullRequest") if _is_dict(data) else None
    entry = removed.get("mergeQueueEntry") if _is_dict(removed) else None
    if not _is_dict(answer) or answer.get("errors") or not _is_dict(entry) or not entry.get("id"):
        raise HoldUnconfirmed("GitHub did not remove the pull request from its merge queue")


def _merged_read(transport: Transport, repo: str, number: int) -> dict[str, Any] | None:
    """The pull request read now, when GitHub reports it merged; None otherwise. An unreadable
    answer is not merged: the caller's hold then stays unconfirmed."""
    try:
        read = transport("GET", f"/repos/{repo}/pulls/{number}", None)
    except GitHubError:
        return None
    if not _is_dict(read):
        return None
    merged_at = read.get("merged_at")
    merged = read.get("merged") is True or (isinstance(merged_at, str) and bool(merged_at))
    return read if merged else None


def merge_when_ready(transport: Transport, *, repo: str, number: int, sha: str,
                     pull: object) -> str:
    """Hand one pull request to GitHub to merge when its rules pass, pinned to `sha`: native
    auto-merge, or, when GitHub answers that it can already merge, the asynchronous merge of that
    head (a merge queue if the branch has one). Idempotent: a pull request whose auto-merge is
    already on is left as it is. Returns `auto_merge`, or the merge request's status (pending,
    enqueued or merged). Anything else GitHub answers is a `GitHubError`. `pull` is the pull request
    as the caller already read it (the state step reads it once)."""
    if not _is_dict(pull):
        raise GitHubError("the pull request was not returned")
    node = pull.get("node_id")
    if not isinstance(node, str) or not node:
        raise GitHubError("the pull request was not returned")
    if _is_dict(pull.get("auto_merge")):
        return "auto_merge"
    answer = transport("POST", "/graphql", {"query": ENABLE_AUTO_MERGE,
                                            "variables": {"id": node, "head": sha}})
    errors = answer.get("errors") if _is_dict(answer) else None
    if not errors:
        data = answer.get("data") if _is_dict(answer) else None
        enabled = data.get("enablePullRequestAutoMerge") if _is_dict(data) else None
        request = enabled.get("pullRequest") if _is_dict(enabled) else None
        if _is_dict(request) and _is_dict(request.get("autoMergeRequest")):
            return "auto_merge"
        raise GitHubError("GitHub did not turn on auto-merge")
    listed: list[object] = errors if _is_list(errors) else []
    messages = [str(error.get("message") or "") if _is_dict(error) else "" for error in listed]
    if not messages or not all(ALREADY_MERGEABLE.fullmatch(message) for message in messages):
        raise GitHubError("GitHub refused auto-merge")
    try:
        queued = transport("PUT", f"/repos/{repo}/pulls/{number}/merge-async",
                           {"merge_action": "default", "sha": sha})
    except GitHubError as exc:
        if exc.status == 409:  # a request for this pull request is already pending
            return "pending"
        raise
    status = queued.get("status") if _is_dict(queued) else None
    if status not in ("pending", "enqueued", "merged"):
        raise GitHubError("GitHub did not accept the merge request")
    return str(status)


#: A check run conclusion GitHub accepts for a required check; any other completed conclusion is red.
PASSING = frozenset({"success", "neutral", "skipped"})
#: The App whose check runs are GitHub Actions jobs: a run's id is its job's id.
ACTIONS_APP = "github-actions"
#: The steps GitHub Actions itself runs before any of a job's own (`Set up job`: the runner and its
#: actions; `Initialize containers`: the job's container images). A job that failed in one never ran
#: the change's code. `startup_failure` is the conclusion of a run that never started at all.
RUNNER_SETUP_STEPS = frozenset({"Set up job", "Initialize containers"})
NEVER_STARTED = "startup_failure"


class RequiredCheck(NamedTuple):
    context: str
    app_id: int | None


def _required(rows: object, app_key: str) -> set[RequiredCheck]:
    if not _is_list(rows):
        raise GitHubError("the required status checks were not returned")
    checks: set[RequiredCheck] = set()
    for row in rows:
        if not _is_dict(row) or not isinstance(row.get("context"), str) or not row["context"]:
            raise GitHubError("a required status check has no context")
        source = row.get(app_key)
        if source is not None and type(source) is not int:
            raise GitHubError("a required status check has an unreadable source")
        checks.add(RequiredCheck(row["context"], source if source and source > 0 else None))
    return checks


def _pages(transport: Transport, path: str, *, key: str | None = None) -> Iterable[object]:
    separator = "&" if "?" in path else "?"
    page = 1
    while True:
        answer = transport("GET", f"{path}{separator}per_page=100&page={page}", None)
        rows = answer.get(key) if key is not None and _is_dict(answer) else answer
        if not _is_list(rows):
            raise GitHubError("GitHub did not return a page of results")
        yield from rows
        if len(rows) < 100:
            return
        page += 1


def required_checks(transport: Transport, *, repo: str, branch: str) -> set[RequiredCheck]:
    """Required contexts and producers from the effective branch rules or classic protection."""
    path = f"branches/{urllib.parse.quote(branch, safe='')}"
    contexts: set[RequiredCheck] = set()
    for row in _pages(transport, f"/repos/{repo}/rules/{path}"):
        if _is_dict(row) and row.get("type") == "required_status_checks":
            parameters = row.get("parameters")
            checks = parameters.get("required_status_checks") if _is_dict(parameters) else None
            contexts |= _required(checks, "integration_id")
    if contexts:
        return contexts
    answer = transport("GET", f"/repos/{repo}/{path}", None)
    protection = answer.get("protection") if _is_dict(answer) else None
    if not _is_dict(protection):
        raise GitHubError("classic branch protection is unreadable")
    classic = protection.get("required_status_checks")
    if not _is_dict(classic):
        raise GitHubError("classic required status checks are unreadable")
    if "checks" in classic:
        return _required(classic["checks"], "app_id")
    listed = classic.get("contexts")
    if not _is_list(listed):
        raise GitHubError("classic required status checks are unreadable")
    return _required([{"context": name} for name in listed], "app_id")


def _by_context(required: Collection[RequiredCheck]) -> dict[str, set[int | None]]:
    """Pure. Each required context with the App ids that may produce it (None: any)."""
    by_context: dict[str, set[int | None]] = {}
    for context, app_id in required:
        by_context.setdefault(context, set()).add(app_id)
    return by_context


def red_checks(transport: Transport, *, repo: str, sha: str,
               required: Collection[RequiredCheck],
               reported: set[RequiredCheck] | None = None) -> list[str]:
    """Terminal failures on either result surface; optionally collect requirements that reported."""
    by_context = _by_context(required)
    red: set[str] = set()
    path = f"/repos/{repo}/commits/{sha}"
    for run in _pages(transport, f"{path}/check-runs?filter=latest", key="check_runs"):
        if not _is_dict(run) or not isinstance(run.get("name"), str):
            raise GitHubError("a check run is unreadable")
        name = run["name"]
        sources = by_context.get(name, set())
        app = run.get("app")
        app_id = app.get("id") if _is_dict(app) else None
        if reported is not None:
            reported.update(RequiredCheck(name, source) for source in sources
                            if source is None or source == app_id)
        if _red_required(run, sources):
            red.add(name)
    seen: set[tuple[str, str]] = set()
    app_ids: dict[str, int] = {}
    # The statuses endpoint is newest first. Check Runs carry App IDs directly. An App's
    # commit status instead identifies its creator by the App bot account.
    for status in _pages(transport, f"{path}/statuses"):
        if not _is_dict(status) or not isinstance(status.get("context"), str):
            raise GitHubError("a commit status is unreadable")
        name = status["context"]
        sources = by_context.get(name, set())
        creator = status.get("creator")
        login = str(creator.get("login") or "") if _is_dict(creator) else ""
        if not sources or (name, login) in seen:
            continue
        seen.add((name, login))
        if reported is None and status.get("state") not in ("error", "failure"):
            continue
        matched: set[int | None] = {None} if None in sources else set()
        bot = _is_dict(creator) and creator.get("type") == "Bot" and login.endswith("[bot]")
        if None not in sources or (reported is not None and sources != {None} and bot):
            if not bot:
                continue
            if login not in app_ids:
                slug = urllib.parse.quote(login.removesuffix("[bot]"), safe="")
                app = transport("GET", f"/apps/{slug}", None)
                app_id = app.get("id") if _is_dict(app) else None
                if type(app_id) is not int:
                    raise GitHubError("a required commit status producer is unreadable")
                app_ids[login] = app_id
            if app_ids[login] in sources:
                matched.add(app_ids[login])
        if not matched:
            continue
        if reported is not None:
            reported.update(RequiredCheck(name, source) for source in matched)
        if status.get("state") in ("error", "failure"):
            red.add(name)
    return sorted(red)


def _red_required(run: dict[str, Any], sources: Collection[int | None]) -> bool:
    """Pure. Whether a check run is a terminal failure of a required check with these `sources`."""
    app = run.get("app")
    app_id = app.get("id") if _is_dict(app) else None
    return ((None in sources or app_id in sources) and run.get("status") == "completed"
            and run.get("conclusion") not in PASSING)


def _never_ran_the_change(transport: Transport, repo: str, run: dict[str, Any]) -> bool:
    """Whether a red check run failed before any of its own steps: it never started
    (`NEVER_STARTED`), or it is a GitHub Actions job whose first unsuccessful step is one of
    `RUNNER_SETUP_STEPS`. An unreadable job raises."""
    if run.get("conclusion") == NEVER_STARTED:
        return True
    app = run.get("app")
    if not _is_dict(app) or app.get("slug") != ACTIONS_APP or type(run.get("id")) is not int:
        return False
    job = transport("GET", f"/repos/{repo}/actions/jobs/{run['id']}", None)
    steps = job.get("steps") if _is_dict(job) else None
    if not _is_list(steps):
        raise GitHubError("a check run's job steps are unreadable")
    failed = [step for step in steps if _is_dict(step) and step.get("status") == "completed"
              and step.get("conclusion") not in PASSING]
    return bool(failed) and failed[0].get("name") in RUNNER_SETUP_STEPS


def outside_change(transport: Transport, *, repo: str, head: str, base: str, red: Collection[str],
                   required: Collection[RequiredCheck]) -> list[str]:
    """Each of `red` (required checks red on `head`) annotated with why it failed outside the change:
    red on `base` too (the pull request's base commit, as GitHub reports it), or failed before
    running the change's code (`_never_ran_the_change`). Empty unless every one is outside: one red
    check of the change's own is the change's. An unreadable read raises, so the caller counts."""
    on_base = set(red_checks(transport, repo=repo, sha=base, required=required))
    rest = set(red) - on_base
    infra: set[str] = set()
    if rest:
        by_context = _by_context(required)
        runs: dict[str, list[dict[str, Any]]] = {}
        for run in _pages(transport, f"/repos/{repo}/commits/{head}/check-runs?filter=latest",
                          key="check_runs"):
            if not _is_dict(run) or not isinstance(run.get("name"), str):
                raise GitHubError("a check run is unreadable")
            if run["name"] in rest and _red_required(run, by_context.get(run["name"], set())):
                runs.setdefault(run["name"], []).append(run)
        # A name red only as a commit status has no run to read: it stays the change's.
        infra = {name for name, found in runs.items()
                 if all(_never_ran_the_change(transport, repo, run) for run in found)}
    if rest - infra:
        return []
    return sorted([f"{name} (red on the base)" for name in on_base & set(red)]
                  + [f"{name} (failed before running the change)" for name in infra])


def open_check_state(transport: Transport, *, repo: str, sha: str,
                     pull: dict[str, Any]) -> tuple[PullState, str]:
    """Assess an open, reviewed pull request against its actual base branch's required checks.
    Red required checks that all failed outside the change (`outside_change`, against the pull
    request's base sha) are `base_red`; when that cannot be read, they are `checks_red` as ever."""
    base = pull.get("base")
    branch = base.get("ref") if _is_dict(base) else None
    try:
        required: set[RequiredCheck] = set()
        if isinstance(branch, str):
            required = required_checks(transport, repo=repo, branch=branch)
        if not required:
            return "unknown", f"its base branch requires no status check: {branch}"
        red = red_checks(transport, repo=repo, sha=sha, required=required)
    except GitHubError as exc:
        return "unknown", f"required checks unreadable: {exc}"
    if not red:
        return "open", ""
    base_sha = base.get("sha") if _is_dict(base) else None
    if isinstance(base_sha, str) and SHA.fullmatch(base_sha) and base_sha != sha:
        try:
            outside = outside_change(transport, repo=repo, head=sha, base=base_sha, red=red,
                                     required=required)
        except GitHubError:
            outside = []
        if outside:
            return "base_red", (f"required checks red outside the change at base {base_sha}: "
                                + ", ".join(outside))
    return "checks_red", "required checks red: " + ", ".join(red)


def _marked_issues(transport: Transport, path: str, since: str,
                   markers: Collection[str], *, refile: bool = False) -> dict[str, dict[str, Any]]:
    """Look up receipt markers across GitHub's issue pages, skipping pull requests."""
    found: dict[str, dict[str, Any]] = {}
    page = 1
    while True:
        query = urllib.parse.urlencode({"state": "all", "per_page": 100, "page": page,
                                       **({"since": since} if since else {})})
        rows = transport("GET", f"{path}?{query}", None)
        if not _is_list(rows):
            raise GitHubError("the issue list was not returned")
        for row in rows:
            if _is_dict(row) and "pull_request" not in row:
                body = str(row.get("body") or "")
                if refile:
                    reference = issue_spec.refile_reference(body)
                    if reference is None and any(marker in body for marker in markers):
                        raise GitHubError("a replacement marker is ambiguous")
                    body = reference[0].rstrip() if reference else ""
                for marker in markers:
                    if marker in body:
                        if refile and marker in found and found[marker]["number"] != row["number"]:
                            raise GitHubError("multiple issues carry the same replacement marker")
                        found.setdefault(marker, row)
        if len(rows) < 100:
            return found
        page += 1


#: `pull_state`'s marker for "the caller did not read the pull request": GitHub may answer null.
UNREAD: object = object()


def pull_state(transport: Transport, *, repo: str, number: int,
               expected_head: str | None = None, pull: object = UNREAD, held: bool = False) -> PullState:
    """A pull request's state: merged, closed unmerged, ejected from the merge queue, still open, or
    unknown. Ejection is the last merge-queue timeline event being a removal, not an addition; a
    `held` pull request (`hold`: never handed to GitHub's merge, waiting for a person) is never
    graded by the queue, whose removal of it is the hold's own. `pull` is the pull request as the
    caller already read it, if it did. A head that is not `expected_head` is unknown, whatever else
    the pull request says."""
    if pull is UNREAD:
        pull = transport("GET", f"/repos/{repo}/pulls/{number}", None)
    if not _is_dict(pull):
        return "unknown"
    source = pull.get("head")
    if expected_head is not None and (not _is_dict(source) or source.get("sha") != expected_head):
        return "unknown"
    merged_at = pull.get("merged_at")
    if pull.get("merged") is True or (isinstance(merged_at, str) and merged_at):
        return "merged"
    state = pull.get("state")
    if state == "closed":
        return "closed"
    if state != "open":
        return "unknown"
    if held:
        return "open"
    return "ejected" if _merge_queue(transport, repo, number) == "removed" else "open"


def _merge_queue(transport: Transport, repo: str, number: int) -> str:
    """Where an open pull request stands with the branch's merge queue (`_merge_queue_entry`)."""
    return _merge_queue_entry(transport, repo, number)[0]


def _merge_queue_entry(transport: Transport, repo: str, number: int) -> tuple[str, str | None]:
    """Where an open pull request stands with the branch's merge queue, from its timeline: `queued`
    (the last queue event is an addition), `removed` (a removal) or `never`; with the login of
    whoever made the latest addition (None when there is none, or it cannot be read)."""
    # Every page: a long-lived pull request's queue events can sit past the first 100. A failed or
    # malformed read raises, so the item waits for the next pass rather than reading as unknown.
    events = [event for event in _pages(transport, f"/repos/{repo}/issues/{number}/timeline")
              if _is_dict(event)]

    def latest(name: str) -> tuple[str, str | None]:
        return max(((str(event.get("created_at") or ""), _login(event.get("actor"))) for event in events
                    if event.get("event") == name), default=("", None), key=lambda pair: pair[0])

    (removed, _), (added, actor) = latest("removed_from_merge_queue"), latest("added_to_merge_queue")
    place = "removed" if removed and removed >= added else "queued" if added else "never"
    return place, actor


def _conflicting(pull: dict[str, Any]) -> bool:
    """GitHub reports the pull request unmergeable with its base (null is not computed yet)."""
    return pull.get("mergeable") is False or pull.get("mergeable_state") == "dirty"


def _superseded(transport: Transport, repo: str, number: int) -> bool:
    """Whether the pull request carries the `SUPERSEDED` comment."""
    return any(_is_dict(comment) and comment.get("body") == SUPERSEDED
               for comment in _pages(transport, f"/repos/{repo}/issues/{number}/comments"))


def supersede_conflict(transport: Transport, *, repo: str, number: int, pull: dict[str, Any],
                       state: PullState, head: str, own: str) -> PullState:
    """The state of a Praxis pull request at its recorded `head` once a conflict with its base is
    acted on. An open or queue-ejected one GitHub reports unmergeable (`mergeable` false or
    `mergeable_state` dirty; null is not yet computed, so it waits) cannot merge as it is: its
    auto-merge, if Praxis's own login `own` turned it on, is turned off (`release`; a person's is
    left) and it is commented `SUPERSEDED` (once), so it never merges beside its
    redraft unless a person resolves it. It is left open: GitHub's close takes no expected head, so
    a close could shut a head pushed after this read with no way to tell it apart from a person's
    close. The outcome is a fresh read at `head` after auto-merge is off: merged (it landed before
    then) is `merged`, a moved head is `unknown`, and `conflicted` only while GitHub can no longer
    land it unaided: still unmergeable, auto-merge off, and not in the merge queue (`merge-async`
    queues it without auto-merge; the queue removes a conflicting entry, and the next pass reads
    it). Anything else keeps it `open`, waiting. Any other state is returned as it is. Read before
    the required checks, which say nothing about a
    conflict."""
    source = pull.get("head")
    if (not _is_dict(source) or source.get("sha") != head or state not in ("open", "ejected")
            or not _conflicting(pull)):
        return state
    release(transport, repo=repo, number=number, pull=pull, own=own, queue=False)
    if not _superseded(transport, repo, number):
        transport("POST", f"/repos/{repo}/issues/{number}/comments", {"body": SUPERSEDED})
    final = transport("GET", f"/repos/{repo}/pulls/{number}", None)
    after = pull_state(transport, repo=repo, number=number, expected_head=head, pull=final)
    if after not in ("open", "ejected") or not _is_dict(final):
        return after
    landable = (not _conflicting(final) or _is_dict(final.get("auto_merge"))
                or (after == "open" and _merge_queue(transport, repo, number) != "never"))
    return "open" if landable else "conflicted"


def refresh_adopted(transport: Transport, *, repo: str, pull: dict[str, Any],
                    adoption: dict[str, Any], approved: Callable[[], bool],
                    before_update: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Invalidate stale evidence or ask GitHub to update the owned PR branch from its base.

    The update is GitHub's pull request update-branch operation pinned to the head this read saw
    (`expected_head_sha`), so a head pushed after the read is never updated past its approval
    check: GitHub refuses it with 422. A 422 is then classified from a fresh read of the pull
    request: a changed head is `adopt_refreshed` (re-review that head), an unchanged one could not
    take the base (`adopt_conflicted`). GitHub accepts the update asynchronously (202), so the
    merged head is not known here; the item keeps waiting and the next read sees it as a changed
    head and refreshes."""
    source, target = pull.get("head"), pull.get("base")
    if not _is_dict(source) or not _is_dict(target):
        return {}
    source_repo = source.get("repo")
    head, branch, base = source.get("sha"), source.get("ref"), target.get("ref")
    if (pull.get("state") != "open" or pull.get("draft") is not False
            or pull.get("number") != adoption["pull"] or branch != adoption["branch"]
            or not _is_dict(source_repo) or source_repo.get("full_name") != repo
            or not isinstance(head, str) or not SHA.fullmatch(head)
            or not isinstance(base, str) or not base or base == branch):
        return {}
    if head != adoption["head"]:
        if before_update is not None:
            before_update(head)
        return {"state": "adopt_refreshed", "head": head}
    conflicted = pull.get("mergeable") is False or pull.get("mergeable_state") == "dirty"
    if not conflicted and pull.get("mergeable_state") != "behind":
        return {}
    if approved():
        return {"state": "adopt_conflicted"} if conflicted else {}
    if before_update is not None:
        before_update(head)
    new_head = update_branch(transport, repo=repo, number=adoption["pull"], head=head)
    if new_head is None:
        return {"state": "open"}
    if new_head == head:
        return {"state": "adopt_conflicted"}
    if before_update is not None:
        before_update(new_head)
    return {"state": "adopt_refreshed", "head": new_head}


def update_branch(transport: Transport, *, repo: str, number: int, head: str) -> str | None:
    """Ask GitHub to merge the base into a pull request's branch: its update-branch operation pinned
    to `head` (`expected_head_sha`), so a head pushed after the caller's read is never updated;
    GitHub refuses that with 422. None when GitHub accepted (202: it merges asynchronously, so the
    new head is read on a later pass). After a 422, the head a fresh read shows: `head` itself when
    GitHub did not update it, another when the head had moved. A 422 whose fresh read names no
    head raises."""
    try:
        transport("PUT", f"/repos/{repo}/pulls/{number}/update-branch", {"expected_head_sha": head})
    except GitHubError as exc:
        if exc.status != 422:
            raise
        current = transport("GET", f"/repos/{repo}/pulls/{number}", None)
        moved = current.get("head") if _is_dict(current) else None
        new_head = moved.get("sha") if _is_dict(moved) else None
        if not isinstance(new_head, str) or not SHA.fullmatch(new_head):
            raise GitHubError("HTTP 422", 422) from None
        return new_head
    return None


def update_behind(transport: Transport, *, repo: str, number: int, pull: dict[str, Any],
                  head: str, updated: bool = False) -> bool:
    """Update a Praxis pull request that waits `behind` its base (2026-12-22: one sat armed for
    auto-merge for hours behind a base that requires up-to-date branches, its required check red
    for a cause since fixed on the base; GitHub's auto-merge never updates a branch, and with no
    new push nothing re-ran). Also update `blocked` with a required check that never reported on
    a head that lacks its base (2026-12-24: a check rename left older heads waiting forever on
    non-strict bases). Only an open, non-draft pull request at its recorded `head` is updated,
    through `update_branch`. True when the head will move
    or has moved (GitHub accepted, or a 422's fresh read shows another head): the caller then makes
    no terminal decision from the old head's checks, and the next pass reads the new head. False
    when nothing was asked, or GitHub refused and the head did not move: a real conflict reads
    `dirty` and `supersede_conflict` owns it, while a stale `behind` read also answers 422, so the
    caller grades the head as it is.

    A required check already red on `head` is never updated past, so the caller grades it
    `checks_red` and the item goes back at once: on a `blocked` head always, and on a `behind` one
    once `updated` (the head is itself GitHub's update merge, followed). Only a head never updated
    is updated past a red check, once, since its failure may be the base's own, since fixed (the
    2026-12-22 case). 2026-12-24: on a base that moves faster than the checks finish, each pass
    found the head `behind` again and updated it, so a red required check waited two hours as
    "awaiting GitHub" and was never graded."""
    source = pull.get("head")
    if (pull.get("state") != "open" or pull.get("draft") is not False
            or pull.get("mergeable_state") not in ("behind", "blocked")
            or not _is_dict(source) or source.get("sha") != head):
        return False
    base = pull.get("base")
    branch = base.get("ref") if _is_dict(base) else None
    if updated and pull.get("mergeable_state") == "behind" and isinstance(branch, str) and branch \
            and red_checks(transport, repo=repo, sha=head,
                           required=required_checks(transport, repo=repo, branch=branch)):
        return False
    if pull.get("mergeable_state") == "blocked":
        base_sha = base.get("sha") if _is_dict(base) else None
        if (not isinstance(branch, str) or not branch
                or not isinstance(base_sha, str) or not SHA.fullmatch(base_sha)):
            return False
        required = required_checks(transport, repo=repo, branch=branch)
        reported: set[RequiredCheck] = set()
        if red_checks(transport, repo=repo, sha=head, required=required, reported=reported) \
                or not required - reported:
            return False
        compared = transport("GET", f"/repos/{repo}/compare/{base_sha}...{head}", None)
        behind = compared.get("behind_by") if _is_dict(compared) else None
        if type(behind) is not int or behind <= 0:
            return False
    return update_branch(transport, repo=repo, number=number, head=head) != head


def update_parent(transport: Transport, *, repo: str, pull: dict[str, Any], head: str) -> str | None:
    """The base commit GitHub's update-branch merged, when the pull request's head moved from the
    recorded `head` by a commit shaped like that merge: exactly two parents, `head` first, then a
    commit the base branch contains. None otherwise. The shape is provenance only: the caller
    proves the content (`adapters.update_merge_refusal`) before following the head."""
    source, target = pull.get("head"), pull.get("base")
    new = source.get("sha") if _is_dict(source) else None
    base = target.get("ref") if _is_dict(target) else None
    if (not isinstance(new, str) or not SHA.fullmatch(new) or new == head
            or not isinstance(base, str) or not base):
        return None
    commit = transport("GET", f"/repos/{repo}/commits/{new}", None)
    parents = commit.get("parents") if _is_dict(commit) else None
    shas = [row.get("sha") for row in parents if _is_dict(row)] if _is_list(parents) else []
    if len(shas) != 2 or shas[0] != head or not isinstance(shas[1], str) or not SHA.fullmatch(shas[1]):
        return None
    spec = urllib.parse.quote(f"{shas[1]}...{base}", safe="/.")
    compared = transport("GET", f"/repos/{repo}/compare/{spec}", None)
    if not _is_dict(compared) or compared.get("status") not in ("ahead", "identical"):
        return None
    return shas[1]


#: The longest found-done comment Praxis posts (GitHub's own limit is 65,536 characters).
CLOSE_COMMENT_CHARS = 60_000
#: GitHub's largest page of issue comments.
COMMENT_PAGE = 100
#: Backstop only: more pages than this of comments on one tracker issue is a runaway listing.
COMMENT_PAGES_MAX = 100


def _tracker_issue(tracker: str, repo: object, number: object) -> int | None:
    """The issue number a request names on the configured tracker, or None. The request names the
    tracker by full name or by its short key (the repository name)."""
    named = "/" in tracker and repo in (tracker, tracker.rsplit("/", 1)[1])
    return number if named and type(number) is int and number > 0 else None


def _posted_comment(transport: Transport, path: str, comment: str) -> dict[str, Any] | None:
    """The comment with exactly this body already on the issue, or None. Follows GitHub's page-number
    pagination (oldest first) until a short page, so a comment past the first page is still found.
    A listing that is not a list, or one past the backstop, raises: the caller retries rather than
    risk a second post."""
    for page in range(1, COMMENT_PAGES_MAX + 1):
        listed = transport("GET", f"{path}/comments?per_page={COMMENT_PAGE}&page={page}", None)
        if not _is_list(listed):
            raise GitHubError("the comment listing was not returned")
        found = next((row for row in listed if _is_dict(row) and row.get("body") == comment), None)
        if found is not None or len(listed) < COMMENT_PAGE:
            return found
    raise GitHubError(f"the tracker issue lists more than {COMMENT_PAGE * COMMENT_PAGES_MAX} comments")


def comment_once(transport: Transport, tracker: str, number: int, comment: str) -> None:
    """Post `comment` on tracker issue `number` unless that exact comment is already there
    (`_posted_comment`), so a retry after a lost answer never posts it twice."""
    if _tracker_issue(tracker, tracker, number) is None or not comment.strip() or (
            len(comment) > CLOSE_COMMENT_CHARS):
        raise ValueError("a comment names one tracker issue and is bounded")
    path = f"/repos/{tracker}/issues/{number}"
    if _posted_comment(transport, path, comment) is None:
        transport("POST", f"{path}/comments", {"body": comment})


def unlabel(transport: Transport, repo: str, number: int, label: str) -> None:
    """Remove a label idempotently, including a retry after GitHub already removed it."""
    try:
        path = f"/repos/{repo}/issues/{number}/labels/{urllib.parse.quote(label, safe='')}"
        transport("DELETE", path, None)
    except GitHubError as exc:
        if exc.status != 404:
            raise


def read_issue(transport: Transport, tracker: str, number: int) -> dict[str, Any]:
    """Read one tracker issue from GitHub."""
    issue = transport("GET", f"/repos/{tracker}/issues/{number}", None)
    if not _is_dict(issue):
        raise GitHubError("the issue was not returned")
    return issue


def read_pull(transport: Transport, repo: str, number: int) -> dict[str, Any]:
    """Read one pull request from GitHub."""
    pull = transport("GET", f"/repos/{repo}/pulls/{number}", None)
    if not _is_dict(pull):
        raise GitHubError("the pull request was not returned")
    return pull


def commit_messages(transport: Transport, repo: str, number: int) -> list[str]:
    """Every commit message of a pull request (GitHub lists at most 250), oldest first."""
    rows = list(_pages(transport, f"/repos/{repo}/pulls/{number}/commits"))
    return [str(cast(dict[str, Any], row.get("commit") or {}).get("message") or "")
            for row in rows if _is_dict(row)]


def issue_comments(transport: Transport, repo: str, number: int) -> list[dict[str, Any]]:
    """Every comment on an issue, oldest first, as GitHub pages them."""
    return [row for row in _pages(transport, f"/repos/{repo}/issues/{number}/comments") if _is_dict(row)]


def issues_with_label(
    transport: Transport, tracker: str, label: str, *, state: str = "open",
) -> list[dict[str, Any]]:
    """Read a complete, bounded listing of tracker issues with the given label and state filter."""
    issues: list[dict[str, Any]] = []
    seen: set[int] = set()
    for page in range(1, 21):
        query = urllib.parse.urlencode({"state": state, "labels": label, "per_page": 100, "page": page})
        rows = transport("GET", f"/repos/{tracker}/issues?{query}", None)
        if not _is_list(rows) or len(rows) > 100:
            raise GitHubError("invalid tracker issue listing")
        for row in rows:
            if not _is_dict(row):
                raise GitHubError("invalid tracker issue listing")
            number = row.get("number")
            if type(number) is not int or number < 1 or number in seen:
                raise GitHubError("invalid tracker issue number or duplicate listing")
            seen.add(number)
            if "pull_request" not in row:
                issues.append(row)
        if len(rows) < 100:
            return issues
    raise GitHubError("tracker issue listing exceeded its page bound")


class IssueTracker:
    """Read and write labeled tracker issues through the operator's GitHub transport."""

    def __init__(self, transport: Transport, repo: str, label: str) -> None:
        self.transport = transport
        self.repo = repo
        self.label = label
        self.issues = f"/repos/{repo}/issues"

    def marked(self) -> list[dict[str, object]]:
        """Read marked issues in every state, excluding pull requests."""
        return issues_with_label(self.transport, self.repo, self.label, state="all")

    def create(self, payload: dict[str, object]) -> int:
        number = cast(dict[str, object], self.transport("POST", self.issues, payload)).get("number")
        if type(number) is not int:
            raise TypeError("no issue number in the response")
        return number

    def update(self, number: int, payload: dict[str, object]) -> None:
        self.transport("PATCH", f"{self.issues}/{number}", payload)

    def comments(self, number: int) -> list[dict[str, object]]:
        return cast(list[dict[str, object]], self.transport(
            "GET", f"{self.issues}/{number}/comments?per_page={COMMENT_PAGE}", None,
        ))

    def comment(self, number: int, body: str) -> None:
        self.transport("POST", f"{self.issues}/{number}/comments", {"body": body})

    def edit_comment(self, comment_id: int, body: str) -> None:
        self.transport("PATCH", f"{self.issues}/comments/{comment_id}", {"body": body})


def close_issue(transport: Transport, tracker: str, request: Mapping[str, object]) -> dict[str, Any]:
    """Post the found-done comment on one open tracker issue and close it as completed, then read it
    back; the receipt says closed only when the read-back does. An issue already closed is not
    commented again, and a pull request is refused. Idempotent on retry: a call that posted its
    comment and then failed to close finds that exact comment on any page of the issue's comments
    and closes without posting it twice."""
    number = _tracker_issue(tracker, request.get("repo"), request.get("issue"))
    comment = request.get("comment")
    if (number is None or not isinstance(comment, str)
            or not comment.strip() or len(comment) > CLOSE_COMMENT_CHARS):
        raise ValueError("a close request names the tracker, one issue and a bounded comment")
    path = f"/repos/{tracker}/issues/{number}"
    issue = read_issue(transport, tracker, number)
    if "pull_request" in issue:
        raise ValueError("a found-done close never closes a pull request")
    receipt: dict[str, Any] = {"issue": number, "already_closed": issue.get("state") == "closed"}
    if not receipt["already_closed"]:
        posted = _posted_comment(transport, path, comment)
        if posted is None:
            posted = transport("POST", f"{path}/comments", {"body": comment})
        receipt["comment_url"] = posted.get("html_url") if _is_dict(posted) else None
        transport("PATCH", path, {"state": "closed", "state_reason": "completed"})
    receipt["closed"] = read_issue(transport, tracker, number).get("state") == "closed"
    return receipt


def close_landed(transport: Transport, tracker: str, *, repo: str, pull: int, item_tracker: str,
                 issue: int) -> bool:
    """Close the tracker issue of a pull request GitHub reports merged, before the ledger records it
    landed, so landed means merged and closed: a closing keyword in a pull request on another
    repository does not reach the tracker. An issue the pull request's own keyword already closed is
    not commented again. An item whose tracker is not `tracker` is left as it was (True). False, with
    one log line, keeps the item waiting so the next pass retries; every failure of the close is that
    retry, whatever it raises, because an exception escaping into the merge settlement reads as an
    unknown state and would move an already-merged row out of its pending merge."""
    from nousergon_lib.agent_heartbeat import log

    if _tracker_issue(tracker, item_tracker, issue) is None:
        return True
    comment = (f"Landed by Praxis: https://github.com/{repo}/pull/{pull} merged into main. "
               "Closed by Praxis when it recorded the landing.")
    try:
        closed = close_issue(transport, tracker, {"repo": item_tracker, "issue": issue,
                                                  "comment": comment})["closed"] is True
        error = "" if closed else "unconfirmed"
    except Exception as exc:  # noqa: BLE001 - any failed close is retried; a merged row is never demoted.
        closed, error = False, type(exc).__name__
    if not closed:
        log(f"{repo}#{pull}", "tracker_close", f"retry:{error}", "praxis-tracker")
    return closed


#: A tracker answer that the issue is not there: deleted (410), or gone from the tracker (404).
ISSUE_GONE = (404, 410)
#: The head-branch prefix of every pull request Praxis opens (`adapters.GitAdapters`).
BRANCH_PREFIX = "praxis/"
#: The title of every pull request Praxis opens leads with this, then the item (`draft_title`).
DRAFT_TITLE = "Implement "


def item_ref(tracker: str, issue: int) -> str:
    """Pure. How a draft names its tracker item, `<tracker name>-I<issue>`, in its title and trailer."""
    return f"{tracker.split('/')[-1]}-I{issue}"


def issue_references(tracker: str, text: str) -> set[int]:
    """Pure. The issues of `tracker` that `text` names: a link to one (`<tracker>/issues/N`),
    `<tracker>#N`, the tracker's own `<name>-IN` form (`item_ref`), or a bare `#N`. Another
    repository's issue is not the tracker's, so it is not named."""
    name = re.escape(tracker.split("/")[-1])
    whole = re.escape(tracker)
    pattern = rf"(?:{whole}/issues/|{whole}#|(?<![\w/.-]){name}-I|(?<![\w/])#)([1-9][0-9]*)\b"
    return {int(number) for number in re.findall(pattern, text)}


def draft_title(tracker: str, issue: int) -> str:
    """Pure. The title of the pull request Praxis opens for tracker item `issue`."""
    return DRAFT_TITLE + item_ref(tracker, issue)


def _last_comment(transport: Transport, path: str, count: object) -> str:
    """The body of the issue's last comment, from its last page of `count` comments, or ""."""
    if type(count) is not int or count < 1:
        return ""
    page = (count - 1) // COMMENT_PAGE + 1
    listed = transport("GET", f"{path}/comments?per_page={COMMENT_PAGE}&page={page}", None)
    if not _is_list(listed):
        raise GitHubError("the comment listing was not returned")
    last = listed[-1] if listed else None
    return str(last.get("body") or "") if _is_dict(last) else ""


def tracker_closed(transport: Transport, tracker: str, *, item_tracker: str, issue: int) -> str | None:
    """Why a pending pull request's tracker issue no longer stands, or None while it is open: it is
    closed (or gone, `ISSUE_GONE`), named with the replacement issues its last comment names, so its
    row stops holding its files (system-ops#464: an open draft of a replaced issue held the
    replacement itself for hours). An item of another tracker is never judged (None). A read that
    fails is logged and answers None: the pull request's own state stands and the next pass reads
    again."""
    from nousergon_lib.agent_heartbeat import log

    number = _tracker_issue(tracker, item_tracker, issue)
    if number is None:
        return None
    path = f"/repos/{tracker}/issues/{number}"
    try:
        read = read_issue(transport, tracker, number)
        if read.get("state") != "closed":
            return None
        last = _last_comment(transport, path, read.get("comments"))
        named = sorted(issue_references(tracker, last) - {number})
    except Exception as exc:  # noqa: BLE001 - an unread issue leaves the pull request's own state.
        if isinstance(exc, GitHubError) and exc.status in ISSUE_GONE:
            return f"tracker issue {tracker}#{number} is gone (HTTP {exc.status})"
        log(f"{tracker}#{number}", "tracker_closed_read", f"retry:{type(exc).__name__}", "praxis-tracker")
        return None
    replaced = f"; replaced by {', '.join(f'{tracker}#{n}' for n in named)}" if named else ""
    return f"tracker issue {tracker}#{number} is closed{replaced}"


def unarmed_open(transport: Transport, *, repo: str, number: int) -> bool:
    """Whether GitHub reports pull request `number` open, unmerged, with auto-merge off and not in
    its branch's merge queue, by anyone, a person's arming above all: the GitHub half of whether a
    held pull request's row may be withdrawn `tracker_closed` (one Praxis hands is never withdrawn,
    `policy.hands_merge`); an armed or queued one will still land, so its landing must still be
    settled and recorded. A read that fails, or an answer that does
    not say, is logged and answers False: the row keeps waiting and the next pass reads again."""
    from nousergon_lib.agent_heartbeat import log

    try:
        read = transport("GET", f"/repos/{repo}/pulls/{number}", None)
        if (not _is_dict(read) or read.get("state") != "open" or read.get("merged") is not False
                or read.get("merged_at") or "auto_merge" not in read or read["auto_merge"] is not None):
            return False
        return _merge_queue_entry(transport, repo, number)[0] != "queued"
    except Exception as exc:  # noqa: BLE001 - an unread pull request is never withdrawn.
        log(f"{repo}#{number}", "unarmed_open_read", f"retry:{type(exc).__name__}", "praxis-tracker")
        return False


def notify_withdrawn(transport: Transport, *, repo: str, pull: int, reason: str) -> bool:
    """Comment once on the open pull request of a row withdrawn because its tracker issue closed
    (`tracker_closed`): what was closed, and that a person decides whether to close the pull request.
    Praxis never closes it, since no merged pull request supersedes it. False, with one log line,
    leaves the comment due for the next pass; the row stays withdrawn whatever this answers."""
    from nousergon_lib.agent_heartbeat import log

    body = (f"Praxis withdrew this pull request's item: {reason}. It no longer holds the item's files. "
            "A person decides whether to close this pull request.")
    try:
        comment_once(transport, repo, pull, body)
    except Exception as exc:  # noqa: BLE001 - a failed comment is retried; it never moves the row.
        log(f"{repo}#{pull}", "withdrawn_notice", f"retry:{type(exc).__name__}", "praxis-tracker")
        return False
    return True


def close_earlier_drafts(transport: Transport, *, repo: str, pull: int, item_tracker: str,
                         issue: int) -> bool:
    """Close every other open pull request in `repo` that Praxis opened for the same tracker item
    (head branch under `BRANCH_PREFIX`, title `draft_title`) once pull request `pull` merged, each
    with one comment naming the merged one: an item drafted more than once left its earlier drafts
    open. False, with one log line, leaves the cleanup due for the next pass; the landing stands
    whatever this answers."""
    from nousergon_lib.agent_heartbeat import log

    title = draft_title(item_tracker, issue)
    body = (f"Closed by Praxis: https://github.com/{repo}/pull/{pull} merged for "
            f"{item_ref(item_tracker, issue)}.")
    try:
        # Every page is listed before anything is closed: a close shifts later pages, which would
        # skip a draft read page by page.
        drafts: list[int] = []
        for row in list(_pages(transport, f"/repos/{repo}/pulls?state=open")):
            head = row.get("head") if _is_dict(row) else None
            number = row.get("number") if _is_dict(row) else None
            ref = head.get("ref") if _is_dict(head) else None
            if (_is_dict(row) and type(number) is int and number != pull and row.get("title") == title
                    and isinstance(ref, str) and ref.startswith(BRANCH_PREFIX)):
                drafts.append(number)
        for number in drafts:
            comment_once(transport, repo, number, body)
            transport("PATCH", f"/repos/{repo}/pulls/{number}", {"state": "closed"})
    except Exception as exc:  # noqa: BLE001 - a failed close is retried; it never moves the row.
        log(f"{repo}#{pull}", "earlier_drafts_close", f"retry:{type(exc).__name__}", "praxis-tracker")
        return False
    return True


def file_issues(transport: Transport, tracker: str, number: int,
                replacements: list[Replacement]) -> FileReceipt:
    """File typed replacements by record key and confirm the original issue closed."""
    if _tracker_issue(tracker, tracker, number) is None:
        raise ValueError("filing requires one tracker issue")
    markers = {issue_spec.refile_marker(number, record.key()): record for record in replacements}
    if not markers or len(markers) != len(replacements):
        raise ValueError("filing requires distinct replacements")
    path = f"/repos/{tracker}/issues"
    original = read_issue(transport, tracker, number)
    if "pull_request" in original:
        raise ValueError("a proposal never closes a pull request")
    listed = original.get("labels")
    labels = [str(label.get("name")) for label in (listed if _is_list(listed) else []) if _is_dict(label)]
    if not any(label.startswith(COMPLEXITY_LABEL_PREFIX) for label in labels):
        labels.append(COMPLEXITY_LABEL_PREFIX + "mid")
    # The original's creation time precedes every possible replacement, including a partial retry.
    existing = _marked_issues(transport, path, str(original.get("created_at") or ""),
                              markers, refile=True)
    filed: list[FiledIssue] = []
    links: list[str] = []
    for marker, record in markers.items():
        child = existing.get(marker)
        if child is None:
            created = transport("POST", path, {
                "title": record.issue.title.strip(),
                "body": f"{record.body()}\n\nReplaces #{number}.\n{marker}",
                "labels": labels,
            })
            child = created if _is_dict(created) else {}
        child_number = child.get("number")
        if type(child_number) is not int or not child.get("html_url"):
            raise GitHubError("the replacement receipt carried no issue number or link")
        filed.append(FiledIssue(issue=child_number, key=record.key()))
        links.append(str(child["html_url"]))
    receipt = FileReceipt(filed=True, issues=filed)
    action = "rewrite" if len(replacements) == 1 else "split"
    comment = f"Reviewed {action}: replaced by {', '.join(links)}."
    closed = close_issue(transport, tracker, {"repo": tracker, "issue": number, "comment": comment})
    if closed["closed"] is not True:
        raise GitHubError("the original issue's close was not confirmed")
    return receipt
