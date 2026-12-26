"""Review requests (`review_request`): a pull request Praxis did not write, reviewed at an exact head
on request from the review list, answered by one verdict comment and nothing else."""
from __future__ import annotations

import inspect
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg2
import pytest
from test_runner import MODELS
from test_runner_ledger import READY

from praxis import app_review, host, intake, metrics, review_request
from praxis.ledger import Ledger
from praxis.records import Mark, ReviewRequestSettings, default_conditions
from praxis.run import Runner, admission_of

DSN = os.environ.get("PRAXIS_TEST_DSN")
HEAD, MOVED = "a" * 40, "b" * 40
REPO = "example/project"
SETTINGS: ReviewRequestSettings = {"repo": "example/tracker", "issue": 5,
                                   "trailers": {"claude": "anthropic", "codex": "openai"},
                                   "branches": {"claude/": "anthropic", "codex/": "openai"}}
CLAUDE = "Fix the thing\n\nCo-Authored-By: Claude <noreply@example.com>"


@pytest.fixture
def ledger() -> Ledger:
    assert DSN, "Set PRAXIS_TEST_DSN to a disposable database; SQL tests must not skip"
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS praxis CASCADE")
        cur.execute("DROP SCHEMA IF EXISTS nousergon CASCADE")
    store = Ledger(DSN)
    store.install()
    return store


def comment(number: int, first: str, *, prompt: str = "Check the parser.", at: str = "2026-12-01T00:00:00Z"
            ) -> dict[str, Any]:
    return {"id": number, "created_at": at, "body": f"{first}\n{prompt}"}


class GitHub:
    """The pull request and the review list as GitHub answers them, recording every call."""

    def __init__(self, *, messages: tuple[str, ...] = (CLAUDE,), branch: str = "claude/fix",
                 fork: bool = False) -> None:
        self.head, self.state, self.messages, self.branch, self.fork = HEAD, "open", messages, branch, fork
        self.calls: list[tuple[str, str]] = []
        self.posted: list[str] = []
        self.comments: list[dict[str, Any]] = []
        #: The comments already on pull request 7.
        self.pull_comments: list[dict[str, Any]] = []
        #: Run on the second read of the pull request (the fresh check before posting).
        self.before_post: Any = None
        self.reads = 0

    def __call__(self, method: str, path: str, body: dict[str, Any] | None) -> object:
        self.calls.append((method, path))
        if method == "POST":
            assert body is not None
            self.posted.append(body["body"])
            return {}
        if "/commits" in path:
            return [{"commit": {"message": m}} for m in self.messages]
        if path.startswith(f"/repos/{REPO}/issues/7/comments"):
            return self.pull_comments
        if "/issues/5/comments" in path:
            return self.comments
        if path == "/repos/example/tracker/issues/5":
            return {"comments": len(self.comments), "updated_at": f"t{len(self.comments)}"}
        self.reads += 1
        if self.reads == 2 and self.before_post is not None:
            self.before_post()
        repo = "someone/fork" if self.fork else REPO
        return {"state": self.state, "head": {"sha": self.head, "ref": self.branch,
                                             "repo": {"full_name": repo}}}


class Adapters:
    """The adapter steps a request reaches: budget, the adopted head's checkout and review."""
    commands: dict[str, list[str]] = {"release": ["fake"]}  # noqa: RUF012 - a fake's fixed table

    def __init__(self, family: str = "openai", verdict: str = "pass") -> None:
        self.family, self.verdict = family, verdict
        self.steps: list[str] = []
        self.during_review: Any = None

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.steps.append(step)
        if step == "budget":
            now = datetime.now(UTC)
            day = now.replace(hour=0, minute=0, second=0, microsecond=0)
            record = {"usage_percent": 1, "observed_at": now.isoformat(),
                      "window_start": (day - timedelta(days=1)).isoformat(),
                      "window_end": (day + timedelta(days=6)).isoformat(), "daily_allowance_points": 7,
                      "max_age_seconds": 600, "pace_cap_percent": 80, "pace_hours": 120}
            return {"models": {"draft": record, "review": record},
                    "credit": {"claude-api": {"allowed": True}}}
        if step == "draft":
            adoption = payload["specification"]["adopt"]
            return {"drafted": True, "pushed": False, "head": adoption["head"], "branch": adoption["branch"],
                    "family": adoption["author_family"], "base": "c" * 40, "target": "main"}
        if step == "review":
            if self.during_review is not None:
                self.during_review()
            findings = [] if self.verdict == "pass" else [
                {"message": "the parser drops the last field", "trigger": "a trailing comma",
                 "wrong_result": "one field short",
                 "locations": [{"path": "src/parse.py", "startLine": 4, "endLine": 4}]}]
            return {"head": payload["head"], "verdict": self.verdict, "reason": "reviewed",
                    "family": self.family, "findings": findings}
        if step == "release":
            return {"released": True}
        raise AssertionError(f"a review request reached the {step} step")


def runner(ledger: Ledger, adapters: Adapters, github: GitHub, reviewers: list[str]) -> Runner:
    run = Runner(ledger, adapters, lease_seconds=60, models=MODELS, reviewers=reviewers, admission=READY)  # type: ignore[arg-type]
    run.requests = review_request.Desk(settings=SETTINGS, connect=lambda _repo: github)
    return run


def admit(ledger: Ledger, *comments: dict[str, Any]) -> int:
    rows = [row for c in comments if (row := review_request.parse(c, [REPO])) is not None]
    return ledger.admit_requests(rows)


def request_row(ledger: Ledger, round_: int = 1) -> dict[str, Any]:
    return ledger.execute("SELECT * FROM praxis.review_requests WHERE round=%s", (round_,))[0]


def test_a_request_line_is_parsed_and_an_unrouted_repository_is_refused_not_dropped() -> None:
    row = review_request.parse(comment(11, f"CODEX REVIEW READY project#7 r2 {HEAD}"), [REPO])
    assert row is not None
    assert (row["repo"], row["pull"], row["round"], row["head"]) == (REPO, 7, 2, HEAD)
    assert row["stage"] == "pending"
    assert row["prompt"] == "Check the parser."
    other = review_request.parse(comment(12, f"CODEX REVIEW READY other/repo#7 r1 {HEAD}"), [REPO])
    assert other is not None and (other["stage"], other["reason"]) == ("refused", "repository_unrouted")
    assert review_request.parse(comment(13, "PASS at head " + HEAD), [REPO]) is None


def test_a_request_is_reviewed_at_its_head_by_another_family_and_one_verdict_posted(ledger: Ledger) -> None:
    github, adapters = GitHub(), Adapters(verdict="findings")
    assert admit(ledger, comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}")) == 1
    assert runner(ledger, adapters, github, ["claude-api", "codex"]).once() == "review_posted"
    (posted,) = github.posted
    assert posted.splitlines()[0] == f"FAIL at head {HEAD}"
    assert "Reviewer family: openai (writer's family: anthropic)" in posted
    assert "src/parse.py" in posted and "the parser drops the last field" in posted
    row = request_row(ledger)
    assert (row["stage"], row["verdict"]["family"]) == ("posted", "openai")
    assert ledger.waiting_requests() == 0


def test_same_family_reviewer_refused(ledger: Ledger) -> None:
    """No reviewer of the writer's family is ever asked: with only same-family reviewers configured
    the request is refused unreviewed, and a verdict that comes back from the writer's family is
    refused and never posted."""
    github, adapters = GitHub(), Adapters()
    admit(ledger, comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}"))
    assert runner(ledger, adapters, github, ["claude-api"]).once() == "review_refused"
    assert (request_row(ledger)["reason"], github.posted) == ("no_cross_family_reviewer", [])
    assert "review" not in adapters.steps
    admit(ledger, comment(12, f"CODEX REVIEW READY {REPO}#7 r2 {HEAD}"))
    assert runner(ledger, Adapters(family="anthropic"), github, ["codex"]).once() == "review_refused"
    assert (request_row(ledger, 2)["reason"], github.posted) == ("same_family_reviewer", [])


def test_moved_head_cancels(ledger: Ledger) -> None:
    github = GitHub()
    github.before_post = lambda: setattr(github, "head", MOVED)
    admit(ledger, comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}"))
    assert runner(ledger, Adapters(), github, ["codex"]).once() == "review_cancelled"
    assert (request_row(ledger)["stage"], request_row(ledger)["reason"]) == ("cancelled", "head_moved")
    assert github.posted == []


def test_unknown_family_refused(ledger: Ledger) -> None:
    """A co-author no mapping names, a human's unmarked branch, and two families at once are all
    unknown: the request is refused with its reason before any reviewer is asked."""
    assert review_request.writer_family([CLAUDE], "claude/x", SETTINGS) == "anthropic"
    assert review_request.writer_family(["x\n\nCo-Authored-By: Someone <a@b>"], "claude/x", SETTINGS) is None
    assert review_request.writer_family(["plain"], "feature/x", SETTINGS) is None
    assert review_request.writer_family([CLAUDE], "codex/x", SETTINGS) is None
    github, adapters = GitHub(messages=("plain",), branch="feature/x"), Adapters()
    admit(ledger, comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}"))
    assert runner(ledger, adapters, github, ["codex"]).once() == "review_refused"
    assert request_row(ledger)["reason"] == "writer_family_unknown"
    assert "review" not in adapters.steps and github.posted == []


def test_a_superseded_round_never_posted(ledger: Ledger) -> None:
    """A later round arriving while a slot reviews the earlier one supersedes it: the earlier verdict
    is never posted, and the later round waits for its own review."""
    github, adapters = GitHub(), Adapters()
    admit(ledger, comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}"))
    adapters.during_review = lambda: admit(ledger, comment(12, f"CODEX REVIEW READY {REPO}#7 r2 {HEAD}",
                                                            at="2026-12-01T01:00:00Z"))
    run = runner(ledger, adapters, github, ["codex"])
    assert run.once() == "review_superseded"
    assert github.posted == [] and request_row(ledger)["stage"] == "superseded"
    adapters.during_review = None
    assert run.once() == "review_posted"
    assert len(github.posted) == 1 and request_row(ledger, 2)["stage"] == "posted"


def test_no_merge_label_or_push_path_is_reachable_from_a_review_request(ledger: Ledger) -> None:
    """A request reads its pull request and writes one comment: every GitHub call is a read but the
    one comment, and no adapter step but budget, the adopted head's checkout, review and release
    runs. The checkout step pushes nothing, and the request path names no landing step."""
    from praxis.adapters import GitAdapters
    github, adapters = GitHub(), Adapters(verdict="findings")
    admit(ledger, comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}"))
    assert runner(ledger, adapters, github, ["codex"]).once() == "review_posted"
    writes = [(m, p) for m, p in github.calls if m != "GET"]
    assert writes == [("POST", f"/repos/{REPO}/issues/7/comments")]
    assert set(adapters.steps) <= {"budget", "draft", "review", "release"}
    assert '"push"' not in inspect.getsource(GitAdapters.adopt)
    source = inspect.getsource(Runner.answer) + inspect.getsource(Runner.request)
    for reachable in ('"land"', '"state"', '"check"', "merge", "label", "push", "update_branch"):
        assert reachable not in source


def test_a_fork_pull_request_is_refused(ledger: Ledger) -> None:
    github = GitHub(fork=True)
    admit(ledger, comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}"))
    assert runner(ledger, Adapters(), github, ["codex"]).once() == "review_refused"
    assert request_row(ledger)["reason"] == "fork_pull_request"


def test_waiting_over_two_hours_fires(ledger: Ledger) -> None:
    now = datetime.now(UTC)
    ledger.execute(metrics.SCHEMA)
    admit(ledger, comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}",
                          at=(now - timedelta(hours=2, minutes=5)).isoformat()))
    found, detail = metrics.facts(ledger, now, {}, {})
    assert found["review_request_oldest_minutes"] == 125
    condition = {"praxis-review-request-waiting": default_conditions()["praxis-review-request-waiting"]}
    fired = metrics.evaluate(condition, found, detail, "https://example.com")
    assert [row["condition"] for row in fired] == ["praxis-review-request-waiting"]
    ledger.execute("UPDATE praxis.review_requests SET requested_at=%s", (now - timedelta(minutes=90),))
    found, detail = metrics.facts(ledger, now, {}, {})
    assert metrics.evaluate(condition, found, detail, "https://example.com") == []


def test_an_unchanged_review_list_is_not_read_into_the_ledger_again(ledger: Ledger,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """At rest the list is one GitHub read compared with the last pass's (`Watch.unchanged`); a new
    comment is a change. A ledger pass whose list print is unchanged reads no comments."""
    github = GitHub()
    github.comments = [comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}")]
    config: Any = {"review_requests": SETTINGS, "routes": {REPO: {}}, "tracker": "example/tracker"}
    monkeypatch.setattr(host, "tracker_transport", lambda _config, _repo=None: github)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    watch = host.Watch()
    assert host.review_intake(config, ledger, watch) == {host.REVIEWS_ADMITTED: 1, host.REVIEWS_WAITING: 1}
    github.calls.clear()
    assert host.review_intake(config, ledger, watch)[host.REVIEWS_ADMITTED] == 0
    assert not any("/comments" in path for _, path in github.calls)
    assert watch.read_reviews(config) == watch.reviews
    github.comments.append(comment(12, f"CODEX REVIEW READY {REPO}#7 r2 {HEAD}"))
    assert watch.read_reviews(config) != watch.reviews
    assert watch.busy(config) is True  # a waiting request gives the idle tick its ledger pass


def test_a_runner_fault_puts_the_request_back_to_wait_and_holds_the_lane(ledger: Ledger) -> None:
    """A GitHub read that fails says nothing about the request: it waits again with the reason
    `review request held: ...`, nothing is posted, and the slot rests as for a setup hold."""
    from praxis.github import GitHubError

    def down(_method: str, _path: str, _body: dict[str, Any] | None) -> object:
        raise GitHubError("HTTP 502", 502)
    admit(ledger, comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}"))
    run = runner(ledger, Adapters(), GitHub(), ["codex"])
    run.requests = review_request.Desk(settings=SETTINGS, connect=lambda _repo: down)
    assert run.once() == "setup_hold"
    row = request_row(ledger)
    assert row["stage"] == "pending" and row["reason"].startswith("review request held: ")
    assert ledger.waiting_requests() == 1


@pytest.mark.parametrize("word", ["PASS", "FAIL"])
def test_already_answered_cancels_without_a_review(ledger: Ledger, word: str) -> None:
    """A verdict already on the pull request for the request's head, from any author (the laptop
    loop's past verdict, or Praxis's own retry after a lost answer), answers it: the request is
    cancelled `already_answered` before any budget read, checkout or review, and nothing is posted.
    A verdict for another head does not answer it."""
    github, adapters = GitHub(), Adapters()
    github.pull_comments = [{"body": f"{word} at head {MOVED}\n\nolder head"},
                            {"body": f"{word} at head {HEAD}\n\nReviewer family: openai"}]
    admit(ledger, comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}"))
    assert runner(ledger, adapters, github, ["codex"]).once() == "review_cancelled"
    row = request_row(ledger)
    assert (row["stage"], row["reason"]) == ("cancelled", "already_answered")
    assert github.posted == [] and set(adapters.steps) <= {"release"}
    assert not review_request.answered([{"body": f"{word} at head {MOVED}"}], HEAD)
    assert not review_request.answered([{"body": f"See: {word} at head {HEAD}"}], HEAD)


def test_a_request_left_waiting_wakes_the_slots_on_every_ledger_pass(ledger: Ledger,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """A request no reviewer could answer goes back to wait. The idle tick's pass then reads an
    unchanged list and admits nothing; it must still wake the slots, or the request waits for an
    unrelated wake while the waiting alarm pages."""
    github = GitHub()
    github.comments = [comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}")]
    config: Any = {"review_requests": SETTINGS, "routes": {REPO: {}}, "tracker": "example/tracker"}
    monkeypatch.setattr(host, "tracker_transport", lambda _config, _repo=None: github)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    watch = host.Watch()
    assert host.reviews_wake(host.review_intake(config, ledger, watch)) is True
    again = host.review_intake(config, ledger, watch)
    assert again[host.REVIEWS_ADMITTED] == 0
    assert host.reviews_wake(again) is True
    assert host.reviews_wake({host.REVIEWS_ADMITTED: 0, host.REVIEWS_WAITING: 0}) is False


def test_a_review_only_repository_is_reviewed_but_never_drafted(tmp_path: Path) -> None:
    """A `review_only` route checks its repository out for the review list, which accepts its request,
    while intake refuses a ready issue targeting it and a claim retires any row for it."""
    from test_host import CONFIG, write

    gate = {"steps": ["publication"]}
    config = host.load(write(tmp_path, {**CONFIG, "routes": {
        "example/app": {"gate": gate}, "example/project": {"gate": gate, "review_only": True}}}))
    row = review_request.parse(comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}"), config["routes"])
    assert row is not None and (row["stage"], row["reason"]) == ("pending", "")
    native = host.runtime(config, ["praxis"])["native"]
    assert native["repositories"][REPO] == "/srv/praxis/repos/project"
    assert admission_of(native, config["tracker"], None).routable == frozenset({"example/app"})

    def unmarked(_repo: str, _files: list[str], _title: str, _body: str, _labels: list[str]) -> list[Mark]:
        return []

    settings = host.intake_config(config, classify=unmarked)
    issue = {"number": 1, "state": "open", "body": "Repo: project\n",
             "labels": [{"name": settings.ready_label}]}
    assert REPO not in settings.checkouts
    refused = intake.intake_row(issue, settings, dict(settings.checkouts), (), (), {})
    assert refused == "Repo review only: project"


def test_app_review_not_requested_when_review_app_is_off(ledger: Ledger,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Off by default: settings present but not `enabled` reach no runner, and a verdict runs no
    agent pull-request command, while its comment is posted as before."""
    assert app_review.settings_of({"review_app": {"function": "reviews", "region": "here"}}) is None
    ran: list[object] = []
    monkeypatch.setattr(app_review.subprocess, "run", lambda *a, **k: ran.append(a))  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    github = GitHub()
    admit(ledger, comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}"))
    assert runner(ledger, Adapters(), github, ["codex"]).once() == "review_posted"
    assert len(github.posted) == 1 and ran == []


def test_app_review_refusal_is_logged_and_the_verdict_comment_still_posted(
        ledger: Ledger, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Switched on, the reviewer App is asked for a review at the exact head with the comment's own
    text; its refusal (`head_moved`) is one log line and changes neither the comment nor the row."""
    asked: list[tuple[list[str], str]] = []

    def refuse(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        asked.append((command, Path(command[command.index("--body-file") + 1]).read_text()))
        return subprocess.CompletedProcess(command, 1, '{"outcome": "refused", "reason": "head_moved"}\n', "")
    monkeypatch.setattr(app_review.subprocess, "run", refuse)
    github = GitHub()
    admit(ledger, comment(11, f"CODEX REVIEW READY {REPO}#7 r1 {HEAD}"))
    run = runner(ledger, Adapters(), github, ["codex"])
    run.review_app = app_review.settings_of({"review_app": {"enabled": True, "function": "reviews",
                                                            "region": "here"}})
    assert run.once() == "review_posted"
    ((command, body),) = asked
    assert command[command.index("review"):command.index("--body-file")] == [
        "review", "--repo", "project", "--pull", "7", "--head", HEAD, "--verdict", "PASS",
        "--reviewer", "openai", "--writer", "anthropic"]
    assert github.posted == [body] and request_row(ledger)["stage"] == "posted"
    assert '"outcome": "refused head_moved"' in capsys.readouterr().err
