"""The GitHub calls: open a pull request and settle it through the native merge queue, and file,
replace and close tracker issues."""
from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Collection, Mapping
from typing import Any, Literal, TypeGuard

from praxis import issue_spec
from praxis.records import KEY, REPO, SHA

#: The public GitHub REST endpoint. A private deployment may name another one in its config.
API = "https://api.github.com"
#: A pull request's merge state as the ledger acts on it. `open` is still waiting; `unknown` is a
#: refusal, never a landing.
PullState = Literal["merged", "closed", "ejected", "open", "unknown"]
#: One GitHub call: method, path, optional JSON body; the decoded JSON answer or an empty mapping.
Transport = Callable[[str, str, dict[str, Any] | None], object]


class GitHubError(RuntimeError):
    """A GitHub call failed. Only its status or error class is recorded, never the response body;
    `status` is the HTTP status when GitHub answered with one."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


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
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raise GitHubError(f"HTTP {exc.code}", exc.code) from None
        except urllib.error.URLError as exc:
            raise GitHubError(type(exc.reason).__name__) from None
        return json.loads(raw) if raw else {}

    return send


def open_pull_request(transport: Transport, *, repo: str, head: str, base: str, title: str,
                      body: str, auto_merge: bool) -> dict[str, Any]:
    """Open the pull request from `head` to `base` and, unless `auto_merge` is false, ask GitHub to
    merge it through the repository's configured merge action. A red line passes `auto_merge=False`:
    its pull request stays open for a person to merge."""
    created = transport("POST", f"/repos/{repo}/pulls",
                        {"title": title, "head": head, "base": base, "body": body})
    if not _is_dict(created):
        raise GitHubError("the create response was not a pull request")
    number = created.get("number")
    if type(number) is not int or number < 1:
        raise GitHubError("the create response carried no pull number")
    url = created.get("html_url")
    result: dict[str, Any] = {"number": number, "url": url if isinstance(url, str) else "",
                              "auto_merge": False}
    if auto_merge:
        # The asynchronous merge is the REST call that hands the pull request to the repository's
        # own merge queue; it is a request, not a merge, and GitHub's queue decides when it lands.
        queued = transport("PUT", f"/repos/{repo}/pulls/{number}/merge-async", {"merge_action": "default"})
        status = queued.get("status") if _is_dict(queued) else None
        if status not in ("pending", "enqueued", "merged"):
            raise GitHubError("GitHub did not accept the merge request")
        result["auto_merge"] = True
    return result


def _marked_issues(transport: Transport, path: str, since: str,
                   markers: Collection[str]) -> dict[str, dict[str, Any]]:
    """The first issue (never a pull request) whose body carries each receipt marker, among the
    issues updated since `since`, read through every page of GitHub's 100-a-page listing."""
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
                for marker in markers:
                    if marker in body:
                        found.setdefault(marker, row)
        if len(rows) < 100:
            return found
        page += 1


def open_redesign_issue(transport: Transport, *, repo: str, original: int, epoch: int) -> dict[str, int]:
    """Open one tracker issue for this review budget, reusing a receipt after an interrupted run."""
    if not REPO.fullmatch(repo) or "/" not in repo:
        raise ValueError("redesign requires a full tracker repository name")
    path = f"/repos/{repo}/issues"
    source = transport("GET", f"{path}/{original}", None)
    if not _is_dict(source) or not isinstance(source.get("created_at"), str):
        raise GitHubError("the original issue has no creation time")
    marker = f"<!-- praxis-review-redesign:{original}:{epoch} -->"
    found = _marked_issues(transport, path, source["created_at"], [marker]).get(marker, {})
    if type(found.get("number")) is int and found["number"] > 0:
        return {"issue": found["number"]}
    created = transport("POST", path, {
        "title": f"Redesign #{original} after failed review rounds",
        "body": (f"Redesign the change for #{original}. Review its recorded findings, address the underlying "
                 "problem, and define the regression check before another implementation round."
                 f"\n\n{marker}"),
    })
    if not _is_dict(created) or type(created.get("number")) is not int or created["number"] < 1:
        raise GitHubError("the redesign receipt carried no issue number")
    return {"issue": created["number"]}


def pull_state(transport: Transport, *, repo: str, number: int,
               expected_head: str | None = None) -> PullState:
    """A pull request's state: merged, closed unmerged, ejected from the merge queue, still open, or
    unknown. Ejection is the last merge-queue timeline event being a removal, not an addition."""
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
    timeline = transport("GET", f"/repos/{repo}/issues/{number}/timeline?per_page=100", None)
    if not _is_list(timeline):
        return "unknown"
    events = [event for event in timeline if _is_dict(event)]

    def latest(name: str) -> str:
        return max((str(event.get("created_at") or "") for event in events
                    if event.get("event") == name), default="")

    removed, added = latest("removed_from_merge_queue"), latest("added_to_merge_queue")
    return "ejected" if removed and removed >= added else "open"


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
    try:
        transport("PUT", f"/repos/{repo}/pulls/{adoption['pull']}/update-branch",
                  {"expected_head_sha": head})
    except GitHubError as exc:
        if exc.status != 422:
            raise
        current = transport("GET", f"/repos/{repo}/pulls/{adoption['pull']}", None)
        moved = current.get("head") if _is_dict(current) else None
        new_head = moved.get("sha") if _is_dict(moved) else None
        if not isinstance(new_head, str) or not SHA.fullmatch(new_head):
            raise GitHubError("HTTP 422", 422) from None
        if new_head == head:
            return {"state": "adopt_conflicted"}
        if before_update is not None:
            before_update(new_head)
        return {"state": "adopt_refreshed", "head": new_head}
    return {"state": "open"}


#: The longest found-done comment Praxis posts (GitHub's own limit is 65,536 characters).
CLOSE_COMMENT_CHARS = 60_000
#: GitHub's largest page of issue comments.
COMMENT_PAGE = 100
#: Backstop only: more pages than this of comments on one tracker issue is a runaway listing.
COMMENT_PAGES_MAX = 100
#: The longest replacement title, and the most replacements one split files.
TITLE_CHARS = 200
SPLIT_MAX = 10
COMPLEXITY_LINE = re.compile(r"(?im)^Complexity:[ \t]*(low|mid|high)[ \t]*$")
ACCEPTANCE_LINE = re.compile(r"(?im)^(?:## Acceptance|\*\*Acceptance:?(?:\*\*))")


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


def _read(transport: Transport, path: str) -> dict[str, Any]:
    issue = transport("GET", path, None)
    if not _is_dict(issue):
        raise GitHubError("the issue was not returned")
    return issue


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
    issue = _read(transport, path)
    if "pull_request" in issue:
        raise ValueError("a found-done close never closes a pull request")
    receipt: dict[str, Any] = {"issue": number, "already_closed": issue.get("state") == "closed"}
    if not receipt["already_closed"]:
        posted = _posted_comment(transport, path, comment)
        if posted is None:
            posted = transport("POST", f"{path}/comments", {"body": comment})
        receipt["comment_url"] = posted.get("html_url") if _is_dict(posted) else None
        transport("PATCH", path, {"state": "closed", "state_reason": "completed"})
    receipt["closed"] = _read(transport, path).get("state") == "closed"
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


def file_issues(transport: Transport, tracker: str, request: Mapping[str, object], *,
                targets: Mapping[str, str], exists: Callable[[str, str], bool],
                repo_org: str) -> dict[str, Any]:
    """File a reviewed proposal's replacement issues in the tracker, then retire the original with a
    found-done close naming them. `targets` maps the short names of routable repositories to their
    full names, and `exists(name, path)` says whether a target holds a path; both come from the
    operator's configuration. Every replacement names the original's one target repository and
    declares Files, Checks and Acceptance, and the key of the typed record it was rendered from
    (`records.Replacement.key`). Each carries a content-addressed receipt marker, read back on a
    retry, so an interrupted create or close never files a replacement twice. The answer is a
    `records.FileReceipt`: each filed issue's number with the key it was sent with."""
    number = _tracker_issue(tracker, request.get("repo"), request.get("issue"))
    offer = request.get("proposal")
    if number is None:
        raise ValueError("a file request names one tracker issue")
    action = offer.get("action") if _is_dict(offer) else None
    if not _is_dict(offer) or action not in ("split", "rewrite"):
        raise ValueError("a proposal must split or rewrite")
    proposed = offer.get("issues")
    if not _is_list(proposed) or not (2 <= len(proposed) <= SPLIT_MAX if action == "split"
                                      else len(proposed) == 1):
        raise ValueError("wrong replacement count")
    path = f"/repos/{tracker}/issues"
    original = _read(transport, f"{path}/{number}")
    if "pull_request" in original:
        raise ValueError("a proposal never closes a pull request")
    original_body = str(original.get("body") or "")
    own = str(original.get("repository_url") or tracker).rsplit("/", 1)[-1]
    target = issue_spec.target_of(original_body, issue_spec.declared_files(original_body), own,
                                  dict(targets), exists, repo_org=repo_org)
    if target not in targets:
        raise ValueError("the original needs one routable repository")
    listed = original.get("labels")
    labels = [str(label.get("name")) for label in (listed if _is_list(listed) else []) if _is_dict(label)]
    inherited = [label for label in labels if label.startswith("complexity:")]
    prepared: list[dict[str, Any]] = []
    for candidate in proposed:
        row: dict[str, Any] = candidate if _is_dict(candidate) else {}
        title, body, key = row.get("title"), row.get("body"), row.get("key")
        if not isinstance(key, str) or not KEY.fullmatch(key):
            raise ValueError("a replacement needs the key of its typed record")
        if (not isinstance(title, str) or not 0 < len(title.strip()) <= TITLE_CHARS
                or not isinstance(body, str) or not 0 < len(body.strip()) <= issue_spec.SPEC_BODY_CHARS):
            raise ValueError("a replacement needs a bounded title and body")
        try:
            parsed = issue_spec.specification(body, number, tracker_key=tracker, target=targets[target])
        except ValueError:
            parsed = None
        if (parsed is None or issue_spec.repo_lines(body, repo_org=repo_org) != {target}
                or not parsed.files or not ACCEPTANCE_LINE.search(body)):
            raise ValueError("a replacement needs the same Repo, Files, Checks and Acceptance")
        tier = COMPLEXITY_LINE.search(body)
        complexity = [f"complexity:{tier[1]}"] if tier else inherited or ["complexity:mid"]
        digest = hashlib.sha256(json.dumps({"title": title.strip(), "body": body},
                                           sort_keys=True).encode()).hexdigest()
        marker = f"<!-- praxis-refile:{number}:{digest} -->"
        prepared.append({"title": title.strip(), "body": body + f"\n\nReplaces #{number}.\n{marker}",
                         "labels": [label for label in labels if not label.startswith("complexity:")]
                         + complexity, "marker": marker, "key": key})
    # The original's creation time precedes every possible replacement, including a partial retry.
    existing = _marked_issues(transport, path, str(original.get("created_at") or ""),
                              [row["marker"] for row in prepared])
    filed: list[dict[str, Any]] = []
    for row in prepared:
        child = existing.get(row["marker"])
        if child is None:
            if original.get("state") != "open":
                raise ValueError("a closed original has no matching replacement receipt")
            created = transport("POST", path, {k: v for k, v in row.items() if k not in ("marker", "key")})
            child = created if _is_dict(created) else {}
        if type(child.get("number")) is not int or not child.get("html_url"):
            raise GitHubError("the replacement receipt carried no issue number or link")
        filed.append({**child, "key": row["key"]})
    links = ", ".join(str(child["html_url"]) for child in filed)
    closed = close_issue(transport, tracker, {"repo": request.get("repo"), "issue": number,
                                              "comment": f"Reviewed {action}: replaced by {links}."})
    return {"filed": closed["closed"],
            "issues": [{"issue": child["number"], "key": child["key"]} for child in filed]}
