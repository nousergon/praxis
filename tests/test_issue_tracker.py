"""The labeled issue tracker's REST contract."""
from urllib.parse import parse_qs, urlsplit

import pytest

from praxis.github import GitHubError, IssueTracker

ISSUES = "/repos/example/repo/issues"


def test_marked_follows_full_pages_even_when_pull_requests_are_filtered() -> None:
    closed = {"number": 101, "state": "closed"}
    first_page: list[dict[str, object]] = [{"number": i, "pull_request": {}} for i in range(1, 101)]
    pages = iter([first_page, [closed]])
    queries: list[dict[str, list[str]]] = []

    def transport(method: str, path: str, body: dict[str, object] | None) -> object:
        url = urlsplit(path)
        assert (method, url.path, body) == ("GET", ISSUES, None)
        queries.append(parse_qs(url.query))
        return next(pages)

    assert IssueTracker(transport, "example/repo", "area:alerts & health").marked() == [closed]
    assert queries == [
        {"state": ["all"], "labels": ["area:alerts & health"], "per_page": ["100"], "page": [str(page)]}
        for page in (1, 2)
    ]


def test_marked_refuses_a_response_that_is_not_an_array() -> None:
    tracker = IssueTracker(lambda _method, _path, _body: {}, "example/repo", "area:alerts")
    with pytest.raises(GitHubError, match=r"^invalid tracker issue listing$"):
        tracker.marked()


def test_marked_refuses_a_listing_that_requires_a_21st_page() -> None:
    requested: list[int] = []

    def transport(_method: str, path: str, _body: dict[str, object] | None) -> object:
        page = int(parse_qs(urlsplit(path).query)["page"][0])
        requested.append(page)
        if page == 21:
            return [{"number": 2001}]
        first = (page - 1) * 100 + 1
        return [{"number": number} for number in range(first, first + 100)]

    tracker = IssueTracker(transport, "example/repo", "area:alerts")
    with pytest.raises(GitHubError, match=r"^tracker issue listing exceeded its page bound$"):
        tracker.marked()
    assert requested == list(range(1, 21))


def test_marked_refuses_duplicate_issue_numbers_across_pages() -> None:
    first_page = [{"number": number} for number in range(1, 101)]
    pages = iter([first_page, [{"number": 100}]])
    tracker = IssueTracker(lambda _method, _path, _body: next(pages), "example/repo", "area:alerts")
    with pytest.raises(GitHubError, match=r"^invalid tracker issue number or duplicate listing$"):
        tracker.marked()


def test_issue_and_comment_operations_use_the_tracker_rest_routes() -> None:
    calls: list[tuple[str, str, dict[str, object] | None]] = []
    comments = [{"id": 20, "body": "observed"}]
    answers = iter([{"number": 10}, {}, comments, {}, {}])

    def transport(method: str, path: str, body: dict[str, object] | None) -> object:
        calls.append((method, path, body))
        return next(answers)

    tracker = IssueTracker(transport, "example/repo", "area:alerts")
    assert tracker.create({"title": "Example alert"}) == 10
    tracker.update(10, {"state": "closed"})
    assert tracker.comments(10) == comments
    tracker.comment(10, "observed")
    tracker.edit_comment(20, "observed again")
    assert calls == [
        ("POST", ISSUES, {"title": "Example alert"}),
        ("PATCH", f"{ISSUES}/10", {"state": "closed"}),
        ("GET", f"{ISSUES}/10/comments?per_page=100", None),
        ("POST", f"{ISSUES}/10/comments", {"body": "observed"}),
        ("PATCH", f"{ISSUES}/comments/20", {"body": "observed again"}),
    ]


@pytest.mark.parametrize("number", [None, "10", True])
def test_create_refuses_a_missing_or_noninteger_issue_number(number: object) -> None:
    tracker = IssueTracker(lambda _method, _path, _body: {"number": number}, "example/repo", "area:alerts")
    with pytest.raises(TypeError, match=r"^no issue number in the response$"):
        tracker.create({"title": "Example alert"})
