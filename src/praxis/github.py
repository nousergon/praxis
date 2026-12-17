"""The GitHub calls that open a pull request and settle it through the native merge queue."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any, Literal, TypeGuard

from praxis.records import REPO, SHA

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


def open_redesign_issue(transport: Transport, *, repo: str, original: int, epoch: int) -> dict[str, int]:
    """Open one tracker issue for this review budget, reusing a receipt after an interrupted run."""
    if not REPO.fullmatch(repo) or "/" not in repo:
        raise ValueError("redesign requires a full tracker repository name")
    path = f"/repos/{repo}/issues"
    source = transport("GET", f"{path}/{original}", None)
    if not _is_dict(source) or not isinstance(source.get("created_at"), str):
        raise GitHubError("the original issue has no creation time")
    marker = f"<!-- praxis-review-redesign:{original}:{epoch} -->"
    page = 1
    while True:
        query = urllib.parse.urlencode({"state": "all", "per_page": 100, "page": page,
                                       "since": source["created_at"]})
        rows = transport("GET", f"{path}?{query}", None)
        if not _is_list(rows):
            raise GitHubError("the issue list was not returned")
        for row in rows:
            if (_is_dict(row) and "pull_request" not in row and marker in str(row.get("body") or "")
                    and type(row.get("number")) is int and row["number"] > 0):
                return {"issue": row["number"]}
        if len(rows) < 100:
            break
        page += 1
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
