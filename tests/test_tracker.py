"""Tracker issue operations through the one GitHub transport: found-done close, landing close and
reviewed refiling."""
from __future__ import annotations

import ast
import copy
import re
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path
from typing import Any

import pytest

from praxis import issue_spec
from praxis.github import GitHubError, close_issue, close_landed, file_issues
from praxis.records import Acceptance, FiledIssue, FileReceipt, ProposedIssue, Replacement, ReplacementPolicy

TRACKER = "example/tracker"
ISSUE = f"/repos/{TRACKER}/issues/7"
APP = "example/app"


class TrackerApi:
    """The tracker's REST surface as the close step calls it; records each call."""

    def __init__(self, state: str = "open", pull: bool = False, closes: bool = True) -> None:
        self.state, self.pull, self.closes = state, pull, closes
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.posted: list[str] = []
        self.fail_close: Exception | None = None
        self.pages: list[int] = []

    def __call__(self, method: str, path: str, body: dict[str, Any] | None) -> object:
        self.calls.append((method, path, body))
        if method == "GET" and "/comments?per_page=100&page=" in path:
            page = int(path.rsplit("=", 1)[1])
            self.pages.append(page)
            rows = [{"body": b, "html_url": f"https://example.invalid/c/{i + 1}"}
                    for i, b in enumerate(self.posted)]
            return rows[(page - 1) * 100:page * 100]
        if method == "POST":
            assert body is not None
            self.posted.append(body["body"])
            return {"html_url": f"https://example.invalid/c/{len(self.posted)}"}
        if method == "PATCH" and self.fail_close is not None:
            raise self.fail_close
        if method == "PATCH" and self.closes:
            self.state = "closed"
        issue: dict[str, Any] = {"state": self.state}
        if self.pull:
            issue["pull_request"] = {}
        return issue


def land(api: TrackerApi) -> bool:
    return close_landed(api, TRACKER, repo=APP, pull=3021, item_tracker="tracker", issue=7)


def test_found_done_close_comments_then_closes_one_tracker_issue() -> None:
    api = TrackerApi()
    receipt = close_issue(api, TRACKER, {"repo": "tracker", "issue": 7, "comment": "Found done."})
    assert [(m, p) for m, p, _ in api.calls] == [
        ("GET", ISSUE), ("GET", f"{ISSUE}/comments?per_page=100&page=1"), ("POST", f"{ISSUE}/comments"),
        ("PATCH", ISSUE), ("GET", ISSUE)]
    assert api.calls[2][2] == {"body": "Found done."}
    assert api.calls[3][2] == {"state": "closed", "state_reason": "completed"}
    assert receipt == {"issue": 7, "already_closed": False, "comment_url": "https://example.invalid/c/1",
                       "closed": True}


def test_found_done_close_receipt_says_closed_only_when_the_read_back_does() -> None:
    assert close_issue(TrackerApi(closes=False), TRACKER,
                       {"repo": TRACKER, "issue": 7, "comment": "x"})["closed"] is False
    already = TrackerApi(state="closed")
    receipt = close_issue(already, TRACKER, {"repo": TRACKER, "issue": 7, "comment": "x"})
    assert receipt == {"issue": 7, "already_closed": True, "closed": True}
    assert [m for m, _, _ in already.calls] == ["GET", "GET"]


def test_found_done_close_never_closes_a_pull_request() -> None:
    api = TrackerApi(pull=True)
    with pytest.raises(ValueError, match="never closes a pull request"):
        close_issue(api, TRACKER, {"repo": TRACKER, "issue": 7, "comment": "x"})
    assert [m for m, _, _ in api.calls] == ["GET"]


@pytest.mark.parametrize("request_", [
    {"repo": "example/other", "issue": 7, "comment": "x"},
    {"repo": "other", "issue": 7, "comment": "x"},
    {"repo": "tracker", "issue": "7", "comment": "x"},
    {"repo": "tracker", "issue": 0, "comment": "x"},
    {"repo": "tracker", "issue": 7, "comment": " "},
    {"repo": "tracker", "issue": 7, "comment": "x" * 60001},
])
def test_found_done_close_refuses_an_unconfigured_tracker_or_an_unbounded_comment(
        request_: dict[str, Any]) -> None:
    api = TrackerApi()
    with pytest.raises(ValueError, match="a close request names the tracker"):
        close_issue(api, TRACKER, request_)
    assert api.calls == []


def test_a_merged_cross_repo_landing_closes_its_tracker_issue_before_it_is_recorded_landed(
        capsys: pytest.CaptureFixture[str]) -> None:
    api = TrackerApi()
    assert close_landed(api, TRACKER, repo=APP, pull=3021, item_tracker="tracker", issue=7) is True
    assert api.state == "closed" and len(api.posted) == 1
    assert f"https://github.com/{APP}/pull/3021 merged" in api.posted[0]
    assert close_landed(TrackerApi(closes=False), TRACKER, repo=APP, pull=3021, item_tracker="tracker",
                        issue=7) is False
    assert "retry:unconfirmed" in capsys.readouterr().err

    def refused(method: str, path: str, body: dict[str, Any] | None) -> object:
        raise GitHubError("HTTP 403", 403)

    assert close_landed(refused, TRACKER, repo=APP, pull=3021, item_tracker="tracker", issue=7) is False
    assert "retry:GitHubError" in capsys.readouterr().err
    # An item on a tracker this deployment does not write keeps its earlier behaviour: never held.
    assert close_landed(refused, TRACKER, repo=APP, pull=1, item_tracker="example/other", issue=1) is True


@pytest.mark.parametrize("failure", [GitHubError("HTTP 502", 502), TimeoutError()])
def test_a_failed_close_is_retried_once_commented_and_never_demotes_the_merged_row(
        failure: Exception) -> None:
    """Any failure of the close, not only a GitHub status, reads as a retryable close. A retry after
    the comment posted and the close failed posts no second comment."""
    api = TrackerApi()
    api.fail_close = failure
    assert land(api) is False
    assert len(api.posted) == 1 and api.state == "open"
    assert land(api) is False
    assert len(api.posted) == 1
    api.fail_close = None
    assert land(api) is True
    assert len(api.posted) == 1 and api.state == "closed"


def test_a_retry_finds_its_landing_comment_on_the_second_page_and_posts_no_duplicate() -> None:
    """150 earlier comments put the landing comment on page two of GitHub's 100-a-page listing."""
    api = TrackerApi()
    api.posted = [f"earlier comment {i}" for i in range(150)]
    api.fail_close = GitHubError("HTTP 502", 502)
    assert land(api) is False
    assert len(api.posted) == 151 and api.state == "open"
    api.fail_close, api.pages = None, []
    assert land(api) is True
    assert api.pages == [1, 2]
    assert len(api.posted) == 151 and api.state == "closed"


def test_a_comment_listing_past_the_backstop_refuses_rather_than_posting_again() -> None:
    api = TrackerApi()
    api.posted = ["earlier"] * 10_000
    with pytest.raises(GitHubError, match="more than 10000 comments"):
        close_issue(api, TRACKER, {"repo": TRACKER, "issue": 7, "comment": "Found done."})
    assert api.pages == list(range(1, 101))
    assert len(api.posted) == 10_000


class FilingApi:
    def __init__(self) -> None:
        self.original: dict[str, Any] = {"state": "open", "body": "Repo: app", "labels": [
            {"name": "P0"}, {"name": "ready:agent"}, {"name": "complexity:mid"}]}
        self.children: list[dict[str, Any]] = []
        self.comments: list[str] = []
        self.fail_close = False

    def __call__(self, method: str, path: str, body: dict[str, Any] | None) -> object:
        issues = f"/repos/{TRACKER}/issues"
        if path.startswith(issues + "?"):
            return self.children
        if method == "POST" and path == issues:
            assert body is not None
            number = 100 + len(self.children)
            row = {**body, "number": number, "html_url": f"https://example.invalid/issues/{number}"}
            self.children.append(row)
            return row
        if path == f"{ISSUE}/comments?per_page=100&page=1":
            return [{"body": c, "html_url": "https://example.invalid/comment"} for c in self.comments]
        if path == f"{ISSUE}/comments":
            assert body is not None
            self.comments.append(body["body"])
            return {"html_url": "https://example.invalid/comment"}
        if method == "PATCH":
            if self.fail_close:
                raise GitHubError("HTTP 502", 502)
            assert body is not None
            self.original.update(body)
        return copy.deepcopy(self.original)


def replacement(priority: int = 99) -> Replacement:
    return Replacement(repo=APP, policy=ReplacementPolicy(priority=priority), issue=ProposedIssue(
        title="Fix the queue", changes={"queue.py": "Drain pending items in order"}, inputs=[],
        acceptance=Acceptance(kind="command", target="make check-queue", expected="exit status 0")))


def test_filing_retries_interrupted_close_without_duplicate_replacements() -> None:
    api = FilingApi()
    record = replacement()
    api.fail_close = True
    with pytest.raises(GitHubError):
        file_issues(api, TRACKER, 7, [record])
    api.fail_close = False
    receipt = file_issues(api, TRACKER, 7, [record])
    assert receipt == FileReceipt(filed=True, issues=[FiledIssue(issue=100, key=record.key())])
    assert file_issues(api, TRACKER, 7, [record]) == receipt
    assert len(api.children) == 1
    assert api.children[0]["labels"] == ["P0", "ready:agent", "complexity:mid"]
    assert api.children[0]["title"] == record.issue.title
    marker = f"<!-- praxis-replacement:7:{record.key()} -->"
    assert api.children[0]["body"] == f"{record.body()}\n\nReplaces #7.\n{marker}"
    assert "https://example.invalid/issues/100" in api.comments[-1]
    assert len(api.comments) == 1
    assert api.original["state"] == "closed"


def test_a_retry_with_the_same_title_and_body_but_a_different_key_never_rebinds() -> None:
    api = FilingApi()
    original, different = replacement(), replacement(priority=1)
    assert original.body() == different.body()
    assert original.issue.title == different.issue.title
    assert original.key() != different.key()
    assert file_issues(api, TRACKER, 7, [original]).issues == [FiledIssue(issue=100, key=original.key())]
    assert api.original["state"] == "closed"
    assert file_issues(api, TRACKER, 7, [different]).issues == [FiledIssue(issue=101, key=different.key())]
    assert file_issues(api, TRACKER, 7, [original]).issues == [FiledIssue(issue=100, key=original.key())]
    assert len(api.children) == 2


@pytest.mark.parametrize("failure", ["repo", "pull", "empty", "duplicate"])
def test_filing_refuses_an_invalid_tracker_issue_or_replacement_batch(failure: str) -> None:
    api = FilingApi()
    record = replacement()
    if failure == "pull":
        api.original["pull_request"] = {}
    records = {"empty": [], "duplicate": [record, record]}.get(failure, [record])
    with pytest.raises(ValueError):
        file_issues(api, "tracker" if failure == "repo" else TRACKER, 7, records)
    assert not api.children and not api.comments
    assert api.original["state"] == "open"


def test_tracker_marker_is_the_same_reference_read_by_intake() -> None:
    api = FilingApi()
    record = replacement()
    file_issues(api, TRACKER, 7, [record])
    spec = issue_spec.specification(api.children[0]["body"], 100, tracker_key=TRACKER, target=APP)
    assert spec.replacement == record.key()


def test_filing_refuses_to_retry_an_ambiguous_marker() -> None:
    api = FilingApi()
    record = replacement()
    file_issues(api, TRACKER, 7, [record])
    api.children[0]["body"] += f"\n{issue_spec.refile_marker(7, replacement(priority=1).key())}"
    with pytest.raises(GitHubError, match="marker is ambiguous"):
        file_issues(api, TRACKER, 7, [record])
    assert len(api.children) == 1


def test_the_github_module_imports_only_declared_dependencies() -> None:
    """The GitHub module runs in the core install: an import of a package the core dependencies do
    not declare would fail only on a host without the extras."""
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    requirements: list[str] = project["project"]["dependencies"]

    def normalized(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower()

    declared = {normalized(re.split(r"[^a-zA-Z0-9_.-]", entry, maxsplit=1)[0]) for entry in requirements}
    allowed = sys.stdlib_module_names | {"praxis"} | {
        module for module, distributions in packages_distributions().items()
        if declared.intersection(map(normalized, distributions))
    }
    imports: set[str] = set()
    for node in ast.walk(ast.parse((root / "src" / "praxis" / "github.py").read_text())):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imports.add(node.module.split(".")[0])
    assert imports <= allowed, f"github.py imports undeclared modules: {sorted(imports - allowed)}"
