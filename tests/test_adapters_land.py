"""Opening, adopting, landing and reading the state of a pull request, on real local Git repositories."""
import http.client
import json
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from adapter_support import OWN, RUBRIC, SPLIT, FakeGitHub, Repository, agent_job, git, payload, update_merge
from adapter_support import repository as repository
from nousergon_lib.pr_rubric import check_rubric

from praxis.github import ENABLE_AUTO_MERGE, SUPERSEDED, GitHubError, HoldUnconfirmed, open_check_state
from praxis.process import Refusal

#: A landing's recorded red lines when its exact range crosses none (`policy.landing_red_lines`).
NONE: list[int] = []


def test_a_reviewed_draft_opens_a_pull_request_and_hands_it_to_the_merge_queue(
    repository: Repository,
) -> None:
    adapter, repo, remote = repository
    p: dict[str, Any] = {**payload(), "tracker_repo": "example/project", "tracker_issue": 1}
    p.update(adapter.invoke("draft", p))
    assert git(repo, "show", p["head"] + ":example.txt") == "after"
    assert adapter.invoke("check", p)["passed"] is True
    github = FakeGitHub()
    adapter.github = github
    receipt = adapter.invoke("land", p)
    assert receipt == {"head": p["head"], "pending_merge": True, "pull": 7,
                       "url": FakeGitHub.URL, "repo": "example/project", "target": "stage",
                       "red_lines": NONE, "auto_merge": True}
    # The adapter never pushes to the target: the repository's queue is the only landing path.
    assert git(remote, "rev-parse", "stage") != p["head"]
    method, path, sent = github.calls[0]
    assert (method, path) == ("POST", "/repos/example/project/pulls") and sent is not None
    assert {key: sent[key] for key in ("title", "head", "base")} == {
        "title": "Implement project-I1", "head": "praxis/test-claim", "base": "stage"}
    # The commit message, a blank line, then the drafter's rubric block, which the fleet check passes.
    message = "Implement project-I1\n\nTracker: project-I1\nDrafted-by: codex"
    assert sent["body"].startswith(message + "\n\n```yaml\n")
    assert check_rubric(sent["body"]) == [] and p["rubric"] == RUBRIC
    # Land opens and labels the PR. The merge handoff belongs to the state step.
    assert github.calls[1:] == [
        ("POST", "/repos/example/project/issues/7/labels", {"labels": ["complexity:low"]}),
    ]


def test_a_route_changed_since_the_draft_is_refused_before_anything_is_opened(
    repository: Repository,
) -> None:
    """The land step resolved the live route for its POST while the runner recorded the draft's
    target, so a target changed between draft and land opened a pull request the lookup never
    found (2026-12-19 review). The draft's target is the one home; a change refuses the landing."""
    adapter, _, _ = repository
    github = FakeGitHub()
    adapter.github = github
    p: dict[str, Any] = {**payload(), "tracker_repo": "example/project", "tracker_issue": 1}
    p.update(adapter.invoke("draft", p))
    p["target"] = "elsewhere"
    receipt = adapter.invoke("land", p)
    assert receipt["landed"] is False
    assert receipt["reason"] == "the landing route changed since the draft; draft again"
    assert github.calls == []


@pytest.mark.parametrize("rubric", [None, {**RUBRIC, "4c": {"status": "met", "evidence": "n/a"}}])
def test_a_landing_without_a_passing_rubric_opens_no_pull_request(
    repository: Repository, rubric: object,
) -> None:
    """A pull request whose body lacks a passing review rubric block turns red at the fleet's body
    check, so the landing is refused with the draft's refusal code before anything is opened."""
    adapter, _, _ = repository
    github = FakeGitHub()
    adapter.github = github
    p: dict[str, Any] = {**payload(), "tracker_repo": "example/project", "tracker_issue": 1}
    p.update(adapter.invoke("draft", p))
    receipt = adapter.invoke("land", {**p, "rubric": rubric})
    assert receipt["landed"] is False and receipt["pushed"] is False
    assert receipt["reason"].startswith("rubric_incomplete: ") and github.calls == []


@pytest.mark.parametrize("state", ["open", "merged", "closed", "ejected"])
def test_the_state_step_reads_the_pull_request_through_github(
    repository: Repository, state: str,
) -> None:
    adapter, _, _ = repository
    adapter.github = FakeGitHub(state=state, runs=(("checks", "success"),))
    handed = {"repo": "example/project", "pull": 7, "auto_merge": True, "red_lines": NONE, "head": "b" * 40}
    assert adapter.invoke("state", handed) == {"state": state}
    # A held pull request waits for a person: the merge queue's removal of it is no outcome, and
    # its merge is a person's (`github.held_merged`).
    adapter.github = FakeGitHub(state=state, runs=(("checks", "success"),))
    adapter.github.actor = "a-person" if state == "merged" else adapter.github.actor
    by = {"merged_by": "a-person", "reason": "merged by a-person"} if state == "merged" else {}
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40}) == {
        "state": "open" if state == "ejected" else state, **by}


def test_a_missing_github_client_is_a_refusal_before_opening_a_pull_request(
    repository: Repository,
) -> None:
    adapter, _, _ = repository
    adapter.github = None
    adapter.config.pop("github", None)
    with pytest.raises(Refusal, match="no GitHub client configured"):
        adapter.invoke("state", {"repo": "example/project", "pull": 7})


def test_a_missing_github_token_is_a_refusal_before_opening_a_pull_request(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _, _ = repository
    adapter.github = None
    adapter.config["github"] = {"token_env": "PRAXIS_ABSENT_GITHUB_TOKEN"}
    monkeypatch.delenv("PRAXIS_ABSENT_GITHUB_TOKEN", raising=False)
    with pytest.raises(Refusal, match="no GitHub token in the configured environment"):
        adapter.invoke("state", {"repo": "example/project", "pull": 7})


@pytest.mark.parametrize("route", [None, {"base": "main", "target": ""}, {"base": "main", "target": "x"}])
def test_a_repository_with_no_landing_route_is_refused_before_any_effect(
    repository: Repository, route: dict[str, str] | None
) -> None:
    adapter, _, remote = repository
    adapter.config["routes"] = {} if route is None else {"example/project": route}
    with pytest.raises(Exception, match="no landing route configured for the repository"):
        adapter.invoke("draft", payload())
    assert "praxis/" not in git(remote, "for-each-ref", "--format=%(refname)")


def test_file_passes_typed_records_to_the_native_github_transport(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praxis import github
    from praxis.records import FiledIssue, FileReceipt, Replacement

    adapter, _, _ = repository
    p, result = agent_job(adapter, json.dumps(SPLIT))
    documents = [row["record"] for row in result["proposal"]["issues"]]
    p.update(head=result["base"], replacements=documents)
    adapter.config["github"] = {"tracker_repo": "example/tracker"}

    def transport(*_args: object) -> object:
        pytest.fail("the stub filer owns the transport")

    def file_issues(client: github.Transport, tracker: str, number: int,
                    records: list[Replacement]) -> FileReceipt:
        assert client is transport
        assert (tracker, number) == ("example/tracker", 1)
        assert records == [Replacement.model_validate(document) for document in documents]
        return FileReceipt(filed=True, issues=[
            FiledIssue(issue=number, key=record.key()) for number, record in enumerate(records, 7)])

    adapter.github = transport
    monkeypatch.setattr(github, "file_issues", file_issues)
    receipt = adapter.file(p)
    assert isinstance(receipt, FileReceipt)
    assert adapter.invoke("file", p) == receipt.model_dump(mode="json")
    p["tracker_repo"] = "somewhere-else"
    with pytest.raises(Exception, match="filing requires the configured GitHub tracker"):
        adapter.invoke("file", p)


def test_adopt_draft_pins_existing_head_without_calling_a_model(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, repo, remote = repository
    base = git(repo, "rev-parse", "HEAD")
    (repo / "example.txt").write_text("from existing pull request\n")
    git(repo, "commit", "-am", "existing commit")
    head = git(repo, "rev-parse", "HEAD")
    branch = "manual/existing"
    git(repo, "push", "origin", f"HEAD:refs/heads/{branch}")
    request = payload()
    request["specification"]["adopt"] = {"pull": 1, "head": head, "branch": branch,
                                          "author_family": "another-family"}

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("adopted draft called a model")

    monkeypatch.setattr(adapter, "ask", unexpected)
    result = adapter.draft(request)
    assert result == {"drafted": True, "pushed": False, "head": head, "branch": branch,
                      "family": "another-family", "base": base, "target": "stage"}
    _, tree = adapter.pinned({**request, "head": result["head"]})
    assert (tree / "example.txt").read_text() == "from existing pull request\n"
    assert git(remote, "rev-parse", f"refs/heads/{branch}") == head
    adapter.release(request)
    request["specification"]["adopt"]["head"] = base
    assert adapter.draft(request)["reason"] == "adopted pull request head changed"
    request["specification"]["adopt"]["branch"] = "stage"
    with pytest.raises(Refusal, match="invalid adopted head or branch"):
        adapter.draft(request)
    request["specification"]["adopt"].update(branch=branch, head=head)
    adapter.draft(request)
    message = "adoption requires an operator landing adapter for existing pull requests"
    with pytest.raises(Refusal, match=message):
        adapter.land({**request, "head": head})


def adopted_pull(state: str, head: str) -> dict[str, Any]:
    return {"number": 7, "state": "open", "draft": False, "mergeable_state": state,
            "head": {"sha": head, "ref": "manual/branch", "repo": {"full_name": "example/project"}},
            "base": {"ref": "main", "sha": "b" * 40}}


@pytest.mark.parametrize(("state", "approved", "conflict", "attempted"), [
    ("behind", False, False, True),
    ("dirty", False, True, True),
    ("behind", True, False, False),
    ("dirty", True, True, False),
    ("clean", False, False, False),
])
def test_adopt_refresh_uses_update_branch_pinned_to_the_read_head_and_preserves_current_approval(
    state: str, approved: bool, conflict: bool, attempted: bool,
) -> None:
    from praxis.github import GitHubError, refresh_adopted

    old = "a" * 40
    pr = adopted_pull(state, old)
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def send(method: str, path: str, body: dict[str, Any] | None) -> object:
        calls.append((method, path, body))
        if method == "GET":
            return pr  # the head did not move: GitHub could not take the base into it
        if conflict:
            raise GitHubError("HTTP 422", 422)
        return {"message": "Updating pull request branch."}  # 202: GitHub merges asynchronously

    result = refresh_adopted(send, repo="example/project", pull=pr, approved=lambda: approved,
                             adoption={"pull": 7, "branch": "manual/branch", "head": old})
    update = ("PUT", "/repos/example/project/pulls/7/update-branch", {"expected_head_sha": old})
    reread = ("GET", "/repos/example/project/pulls/7", None)
    assert calls == (([update, reread] if conflict else [update]) if attempted else [])
    expected = {"state": "adopt_conflicted"} if conflict else ({"state": "open"} if attempted else {})
    assert result == expected


def test_adopt_refresh_never_updates_a_head_pushed_after_the_approval_check() -> None:
    """praxis#92 review: the author pushes a new head between the read and the write. The update is
    pinned to the read head, GitHub refuses it (422), and the refresh reports the new head for
    re-review instead of updating a revision that never passed the approval check."""
    from praxis.github import GitHubError, refresh_adopted

    old, pushed = "a" * 40, "d" * 40
    live = {"sha": old}
    disabled: list[str] = []

    def send(method: str, path: str, body: dict[str, Any] | None) -> object:
        if method == "PUT":
            assert body == {"expected_head_sha": old}
            if live["sha"] != old:
                raise GitHubError("HTTP 422", 422)
            raise AssertionError("updated a head that moved")
        return adopted_pull("behind", live["sha"])

    def approved() -> bool:
        live["sha"] = pushed  # the push lands after the approval check, before the write
        return False

    result = refresh_adopted(send, repo="example/project", pull=adopted_pull("behind", old),
                             approved=approved, before_update=disabled.append,
                             adoption={"pull": 7, "branch": "manual/branch", "head": old})
    assert result == {"state": "adopt_refreshed", "head": pushed}
    assert disabled == [old, pushed]


@pytest.mark.parametrize("answer", [{"head": {}}, None])
def test_adopt_refresh_raises_a_422_it_cannot_classify(answer: dict[str, Any] | None) -> None:
    from praxis.github import GitHubError, refresh_adopted

    def send(method: str, _path: str, _body: dict[str, Any] | None) -> object:
        if method == "PUT":
            raise GitHubError("HTTP 422", 422)
        return answer

    with pytest.raises(GitHubError, match="HTTP 422"):
        refresh_adopted(send, repo="example/project", pull=adopted_pull("behind", "a" * 40),
                        approved=lambda: False,
                        adoption={"pull": 7, "branch": "manual/branch", "head": "a" * 40})


@pytest.mark.parametrize("merged", [True, False])
@pytest.mark.parametrize("source", [{"sha": "b" * 40}, {}, None])
def test_merge_unknown_when_pull_head_differs_from_expected_head(
    merged: bool, source: dict[str, Any] | None,
) -> None:
    from praxis.github import pull_state

    pull = {"merged": merged, "state": "closed" if merged else "open", "head": source}

    def send(_method: str, path: str, _body: dict[str, Any] | None) -> object:
        return pull if path.endswith("/pulls/7") else []

    assert pull_state(send, repo="example/project", number=7, expected_head="a" * 40) == "unknown"
    pull["head"] = {"sha": "a" * 40}
    assert pull_state(send, repo="example/project", number=7, expected_head="a" * 40) == (
        "merged" if merged else "open")


def test_an_open_landing_without_auto_merge_is_handed_to_githubs_auto_merge_at_its_reviewed_head(
    repository: Repository,
) -> None:
    """A landing that asked to merge but is open with auto-merge off (2026-12-18: four green pull
    requests sat open after a direct merge was requested before their checks finished) is handed
    to GitHub's native auto-merge, pinned to the reviewed head; once on, it is left alone."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open")
    adapter.github = github
    head = "b" * 40
    receipt = {"repo": "example/project", "pull": 7, "auto_merge": True, "red_lines": NONE, "head": head}
    assert adapter.invoke("state", receipt) == {"state": "open"}
    assert ("POST", "/graphql", {"query": ENABLE_AUTO_MERGE,
                                 "variables": {"id": "PR_node7", "head": head}}) in github.calls
    calls = len(github.calls)
    assert adapter.invoke("state", receipt) == {"state": "open"}
    assert not [call for call in github.calls[calls:] if call[1] == "/graphql"]


def test_a_landing_that_can_already_merge_is_merged_at_its_reviewed_head(repository: Repository) -> None:
    """GitHub refuses auto-merge for a pull request already in clean status; that one is asked to
    merge now (the branch's queue if it has one), pinned to the same head."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", mergeable_now=True)
    adapter.github = github
    head = "b" * 40
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "red_lines": NONE, "head": head}) == {"state": "open"}
    assert ("PUT", "/repos/example/project/pulls/7/merge-async",
            {"merge_action": "default", "sha": head}) in github.calls


@pytest.mark.parametrize(("github", "answer"), [
    (FakeGitHub(runs=(("checks", "failure"), ("other", "failure"))),
     {"state": "checks_red", "reason": "required checks red: checks"}),
    (FakeGitHub(rules=(), classic=()),
     {"state": "unknown", "reason": "its base branch requires no status check: main"}),
])
def test_required_checks_are_read_from_the_base_branchs_rules_not_typed_in_config(
    repository: Repository, github: FakeGitHub, answer: dict[str, str],
) -> None:
    """The checks a landing waits on are its base branch's own required checks: a failed one settles
    the landing red, and a branch that requires none, which GitHub would merge unchecked, is refused.
    Neither is handed to auto-merge."""
    adapter, _, _ = repository
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "red_lines": NONE, "head": "b" * 40}) == answer
    assert not [call for call in github.calls if call[1] == "/graphql" or call[0] == "PUT"]


def test_classic_protection_names_the_required_checks_when_no_ruleset_does(repository: Repository) -> None:
    adapter, _, _ = repository
    adapter.github = FakeGitHub(rules=(), classic=("tests",), runs=(("tests", "success"),))
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40}) == {
        "state": "open"}


@pytest.mark.parametrize("payload_extra", [
    {"auto_merge": False, "head": "b" * 40},  # a red line: a person merges it
    {"head": "b" * 40},  # no landing receipt said to merge
])
def test_a_red_line_or_unrequested_landing_is_never_handed_to_auto_merge_by_the_state_step(
    repository: Repository, payload_extra: dict[str, Any],
) -> None:
    adapter, _, _ = repository
    github = FakeGitHub(state="open")
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, **payload_extra}) == {
        "state": "open"}
    assert not [call for call in github.calls
                if call[0] == "PUT" or "enablePullRequestAutoMerge" in json.dumps(call[2])]


def test_any_other_auto_merge_refusal_is_an_error_not_a_merge() -> None:
    from praxis.github import GitHubError, merge_when_ready

    def send(method: str, path: str, body: dict[str, Any] | None = None) -> object:
        if method == "GET":
            return {"node_id": "PR_node7", "auto_merge": None}
        if path == "/graphql":
            return {"errors": [{"message": "Auto merge is not allowed for this repository"}]}
        raise AssertionError("no merge may be requested")

    with pytest.raises(GitHubError, match="refused auto-merge"):
        merge_when_ready(send, repo="example/project", number=7, sha="b" * 40,
                         pull={"node_id": "PR_node7", "auto_merge": None})


def test_a_failed_auto_merge_handoff_happens_after_the_pending_merge_receipt_never_in_land(
    repository: Repository,
) -> None:
    """A handoff that failed inside land, after the pull request was created, left it open with no
    pending-merge receipt (review of 3a3a250: a read timeout). land now only opens the pull
    request and records the ask; the handoff runs from the state step, where a failure raises to
    the reconciliation's retry wait on a row that already holds its receipt."""
    adapter, _, _ = repository
    github = FakeGitHub(graphql_raises=True)
    adapter.github = github
    p = {**payload(), "tracker_repo": "example/project", "tracker_issue": 1}
    p.update(adapter.invoke("draft", p))
    receipt = adapter.invoke("land", p)
    assert receipt["pending_merge"] is True
    assert not [call for call in github.calls if call[1] == "/graphql"]
    with pytest.raises(GitHubError):
        adapter.invoke("state", {"repo": "example/project", "pull": receipt["pull"],
                                 "auto_merge": True, "red_lines": NONE, "head": "b" * 40})


@pytest.mark.parametrize("messages", [
    ["Pull request Pull request is in unstable status"],
    ["Pull request Pull request is in has_hooks status"],
    ["Pull request Pull request is in clean status", "Resource not accessible by integration"],
])
def test_only_an_unambiguous_clean_status_refusal_merges_now(
    repository: Repository, messages: list[str],
) -> None:
    adapter, _, _ = repository
    github = FakeGitHub(state="open", graphql_errors=messages)
    adapter.github = github
    with pytest.raises(GitHubError, match="refused auto-merge"):
        adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True, "red_lines": NONE,
                                 "head": "b" * 40})
    assert not [call for call in github.calls if call[0] == "PUT"]


@pytest.mark.parametrize("github", [
    # Green under classic protection, handed to auto-merge and merged now: the most calls.
    FakeGitHub(state="open", rules=(), classic=("checks",), runs=(("checks", "success"),),
               mergeable_now=True),
    FakeGitHub(state="open", rules=(), classic=("checks",), auto_merge_on=True,
               runs=(("checks", "failure"),)),  # red: auto-merge turned off
    FakeGitHub(state="open", auto_merge_on=True, runs=()),  # checks pending
], ids=["green", "red", "pending"])
def test_a_pending_pull_request_read_makes_at_most_the_calls_serve_budgets(
        repository: Repository, github: FakeGitHub) -> None:
    """Serve stretches its in-flight cadence by `host.PULL_READ_CALLS` per pull request awaiting
    GitHub; a read that grew past it would spend the installation's rate limit unbudgeted."""
    from praxis import host
    adapter, _, _ = repository
    adapter.github = github
    adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True, "red_lines": NONE,
                             "head": "b" * 40})
    assert 0 < len(github.calls) <= host.PULL_READ_CALLS


def test_the_state_step_reads_the_pull_request_once(repository: Repository) -> None:
    adapter, _, _ = repository
    github = FakeGitHub(state="open")
    adapter.github = github
    adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True, "red_lines": NONE,
                             "head": "b" * 40})
    assert [call for call in github.calls if call[:2] == ("GET", "/repos/example/project/pulls/7")] == [
        ("GET", "/repos/example/project/pulls/7", None)]


def test_the_state_step_marks_a_pull_request_conflicting_with_its_base_superseded(
        repository: Repository) -> None:
    """2026-12-22: two pull requests with green checks conflicted with main after a third that
    created the same file merged; GitHub's auto-merge could never fire and the state step read them
    as open, so they waited for a person. A conflicting pull request has its auto-merge turned off
    and is commented `SUPERSEDED` in the same step, so it never merges beside its redraft unless a
    person resolves it. It is never closed: GitHub's close cannot be pinned to a head."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),), auto_merge_on=True)
    github.mergeable = False
    github.queued = False
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "red_lines": NONE, "head": "b" * 40}) == {"state": "conflicted"}
    assert github.comments == [{"body": SUPERSEDED}] and github.auto_merge is None
    assert github.state == "open" and not [call for call in github.calls if call[0] == "PATCH"]
    graphql = [str(call[2]) for call in github.calls if call[1] == "/graphql"]
    assert not [query for query in graphql if "enablePullRequestAutoMerge" in query]


def test_a_conflicted_pr_that_merges_before_its_auto_merge_is_off_settles_merged(
        repository: Repository) -> None:
    """Codex on #163: a pull request read dirty with auto-merge on can land before Praxis turns it
    off; recording it superseded (needs_fix) loses work that landed. The read after auto-merge is
    off decides, at the reviewed head, so a merged one settles merged."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),), auto_merge_on=True)
    github.mergeable, github.on_disable = False, "merges"
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "red_lines": NONE, "head": "b" * 40}) == {"state": "merged"}


def test_a_head_pushed_while_a_conflict_is_acted_on_is_never_closed(repository: Repository) -> None:
    """Codex on #163 rounds 2 and 3: a close takes no expected head, so closing a conflicted pull
    request could shut a corrected head pushed after the read, and a lost close answer left no way
    to tell that close from a person's. Nothing is closed: the new head reads unknown, as any moved
    head does, and its pull request stays open."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),), auto_merge_on=True)
    github.mergeable, github.on_disable = False, "head_moves"
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40}) == {
        "state": "unknown"}
    assert github.state == "open" and not [call for call in github.calls if call[0] == "PATCH"]


def test_a_superseded_comment_is_posted_once_across_retried_passes(repository: Repository) -> None:
    """A pass that commented and then lost its answer is read again: the comment is not repeated."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),))
    github.mergeable, github.comments = False, [{"body": SUPERSEDED}]
    github.queued = False
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40}) == {
        "state": "conflicted"}
    assert github.comments == [{"body": SUPERSEDED}]


@pytest.mark.parametrize("change", ["queued", "rearmed", "cleans"])
def test_a_conflicted_pr_github_can_still_land_keeps_waiting(repository: Repository, change: str) -> None:
    """Codex on #163 round 4: a dirty pull request already in the merge queue (queued by
    `merge-async`, with no auto-merge to turn off) could land from the queue after its item was
    redrafted. The final read must show it unmergeable, its auto-merge off and out of the queue;
    otherwise it waits open, and the queue's removal is read on a later pass."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),), auto_merge_on=True)
    github.mergeable, github.queued = False, change == "queued"
    github.on_disable = "" if change == "queued" else change
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "red_lines": NONE, "head": "b" * 40})["state"] != "conflicted"


def test_a_dirty_pr_ejected_from_the_merge_queue_is_marked_superseded(repository: Repository) -> None:
    """A conflicting pull request the merge queue removed read `ejected` and was redrafted while
    its auto-merge stayed on, free to merge beside its redraft: it is marked like an open one."""
    adapter, _, _ = repository
    github = FakeGitHub(state="ejected", auto_merge_on=True)
    github.mergeable = False
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40}) == {
        "state": "conflicted"}
    assert github.auto_merge is None and github.comments == [{"body": SUPERSEDED}]


def test_the_state_step_waits_while_github_has_not_computed_mergeability(repository: Repository) -> None:
    """GitHub answers `mergeable: null` until it has computed it: that is no conflict, so the pull
    request is never closed on it."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),))
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40}) == {
        "state": "open"}
    assert not github.comments and not [call for call in github.calls if call[0] == "PATCH"]


@pytest.mark.parametrize("state", ["open", "merged"])
def test_a_landing_whose_head_moved_past_its_reviewed_head_is_never_read_as_merged(
    repository: Repository, state: str,
) -> None:
    """GitHub keeps auto-merge on when a writer pushes a new head: a pull request whose head is
    not the reviewed one is unknown (a refusal, never landed), and an open one has its auto-merge
    turned off so the unreviewed head cannot merge."""
    adapter, _, _ = repository
    github = FakeGitHub(state=state, head="c" * 40, auto_merge_on=True)
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "red_lines": NONE, "head": "b" * 40}) == {"state": "unknown", "reason": (
        "the head moved by a commit that is not GitHub's update merge of its base")}
    graphql = [call[2]["query"] for call in github.calls if call[1] == "/graphql" and call[2]]
    assert not [query for query in graphql if "enablePullRequestAutoMerge" in query]
    if state == "open":
        assert [query for query in graphql if "disablePullRequestAutoMerge" in query]
        assert github.auto_merge is None


@pytest.mark.parametrize("failure", [TimeoutError("read timed out"), ValueError("not JSON"),
                                     http.client.IncompleteRead(b"{")])
def test_a_github_call_that_fails_after_it_was_sent_is_a_github_error(
    monkeypatch: pytest.MonkeyPatch, failure: Exception,
) -> None:
    """A read timeout after the request was sent (an OSError urlopen does not wrap) or an answer
    that is not JSON escaped the transport, so a handoff after creating the pull request skipped
    its receipt handler. Every failure of a call is a GitHubError."""
    import urllib.request

    from praxis.github import http_transport

    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            if isinstance(failure, ValueError) and not isinstance(failure, http.client.HTTPException):
                return b"<html>"
            raise failure

    def urlopen(request: object, timeout: float) -> Response:
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(GitHubError):
        http_transport("token")("POST", "/graphql", {"query": "{}"})


@pytest.mark.parametrize(("listed", "expected"), [
    ([], {"state": "unopened"}),
    ([{"number": 7, "state": "open", "html_url": "u"}], {"state": "opened", "pull": 7, "url": "u"}),
    ([{"number": 7, "state": "closed"}], {"state": "ambiguous"}),
    ([{"number": 7, "state": "open"}, {"number": 8, "state": "open"}], {"state": "ambiguous"}),
])
def test_the_state_step_finds_a_landings_pull_request_by_branch(
    repository: Repository, listed: list[dict[str, Any]], expected: dict[str, Any],
) -> None:
    """A landing whose answer was lost is found again from its recorded intent: by branch and
    target, in every state, so a closed or second pull request is a person's call, never merged."""
    adapter, _, _ = repository
    calls: list[str] = []

    def send(method: str, path: str, body: dict[str, Any] | None = None) -> object:
        calls.append(path)
        return listed

    adapter.github = send
    assert adapter.invoke("state", {"repo": "example/project", "branch": "praxis/b",
                                    "target": "main"}) == expected
    assert calls == [
        "/repos/example/project/pulls"
        "?state=all&head=example%3Apraxis%2Fb&base=main&per_page=100"
    ]


def test_reconciliation_labels_a_pr_whose_create_response_was_lost(repository: Repository) -> None:
    adapter, _, _ = repository
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def send(method: str, path: str, body: dict[str, Any] | None = None) -> object:
        calls.append((method, path, body))
        if method == "GET":
            return [{"number": 7, "state": "open", "html_url": "u"}]
        return [{"name": "complexity:low"}]

    adapter.github = send
    assert adapter.invoke("state", {"repo": "example/project", "branch": "praxis/b", "target": "main",
                                    "complexity": "low"}) == {"state": "opened", "pull": 7, "url": "u"}
    assert calls[1:] == [("POST", "/repos/example/project/issues/7/labels", {"labels": ["complexity:low"]})]


@pytest.mark.parametrize("listed", [[None], [{"number": 7, "state": "open"}, "x"], {"number": 7}])
def test_a_malformed_pull_request_list_is_an_error_never_proof_nothing_was_opened(
    listed: object,
) -> None:
    """A list holding something other than pull requests (2026-12-19 review: `[null]`) proves
    nothing about the branch, so the landing stays parked rather than ready to open again."""
    from praxis.github import find_pull

    with pytest.raises(GitHubError):
        def send(method: str, path: str, body: dict[str, Any] | None = None) -> object:
            return listed

        find_pull(send, repo="example/project", branch="praxis/b", base="main")


def test_a_failed_auto_merge_disable_is_an_error_not_a_confirmed_stop() -> None:
    from praxis.github import release

    def send(method: str, path: str, body: dict[str, Any] | None = None) -> object:
        return {"data": {}}

    armed = {"node_id": "PR_node7", "auto_merge": {"enabled_at": "x", "enabled_by": {"login": OWN}}}
    with pytest.raises(HoldUnconfirmed, match="did not turn off auto-merge"):
        release(send, repo="example/project", number=7, pull=armed, own=OWN, queue=False)


def test_a_native_red_check_never_cancels_a_persons_auto_merge(repository: Repository) -> None:
    """The native half of `test_a_red_check_never_cancels_a_persons_auto_merge`: a failed required
    check turns off only Praxis's own auto-merge; a person's is left, and an unread one fails
    closed with nothing turned off."""
    adapter, _, _ = repository
    handed = {"repo": "example/project", "pull": 7, "auto_merge": True, "red_lines": NONE, "head": "b" * 40}
    for actor, kept in (("a-person", True), (OWN, False)):
        github = FakeGitHub(state="open", runs=(("checks", "failure"),))
        github.actor = actor
        github.auto_merge = github.armed()
        adapter.github = github
        assert adapter.invoke("state", handed)["state"] == "checks_red"
        assert (github.auto_merge is not None) is kept
    unread = FakeGitHub(state="open", runs=(("checks", "failure"),))
    unread.actor = None
    unread.auto_merge = unread.armed()
    adapter.github = unread
    with pytest.raises(HoldUnconfirmed):
        adapter.invoke("state", handed)
    assert unread.auto_merge is not None


def test_a_null_pull_request_answer_is_read_once_and_unknown(repository: Repository) -> None:
    adapter, _, _ = repository
    github = FakeGitHub(pull_answer="null")
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "red_lines": NONE, "head": "b" * 40}) == {"state": "unknown"}
    assert len([call for call in github.calls if call[:2] == ("GET", "/repos/example/project/pulls/7")]) == 1


def test_required_status_and_check_run_pages_keep_the_expected_producer() -> None:
    from praxis.github import RequiredCheck, red_checks

    def send(method: str, path: str, body: object) -> object:
        assert method == "GET"
        if "/check-runs?" in path:
            def run(name: str, app: int, conclusion: str) -> dict[str, object]:
                return {"name": name, "app": {"id": app}, "status": "completed", "conclusion": conclusion}
            if path.endswith("per_page=100&page=1"):
                return {"check_runs": [run("trusted", 8, "failure")] * 100}
            assert path.endswith("per_page=100&page=2")
            return {"check_runs": [run("trusted", 7, "success"), run("late-check", 7, "failure")]}
        assert "/statuses?" in path
        if path.endswith("per_page=100&page=1"):
            return [{"context": "other", "state": "success"}] * 100
        assert path.endswith("per_page=100&page=2")
        return [{"context": "legacy", "state": "failure"}, {"context": "legacy", "state": "success"}]

    assert red_checks(send, repo="example/project", sha="b" * 40,
                      required={RequiredCheck("trusted", 7), RequiredCheck("late-check", 7),
                                RequiredCheck("legacy", None)}) == ["late-check", "legacy"]


def test_a_merge_queue_entry_past_the_first_timeline_page_is_still_read() -> None:
    """A pull request with more than 100 timeline events kept its merge-queue addition on a later
    page; reading only the first page saw no queue and could mark a queued pull request superseded
    while the queue could still land it. Every page is read."""
    from praxis.github import pull_state

    noise = [{"event": "commented", "created_at": "2026-01-01T00:00:00Z"}] * 100
    pages = {1: noise, 2: [{"event": "removed_from_merge_queue", "created_at": "2026-01-01T00:05:00Z"}]}

    def transport(method: str, path: str, body: object) -> object:
        if "/timeline" in path:
            return pages.get(int(path.rsplit("page=", 1)[1]), [])
        return {"state": "open", "head": {"sha": "b" * 40}}

    assert pull_state(transport, repo="example/project", number=7) == "ejected"


@pytest.mark.parametrize("failure", ["raises", "malformed"])
def test_an_unreadable_timeline_raises_so_the_item_retries_instead_of_parking(failure: str) -> None:
    """Codex on #163 round 5: a transient timeline failure read as `unknown`, which parks the
    item (`merge_unknown`) where no later pass reconciles it. A failed or malformed read raises,
    so the ledger keeps the item at pending_merge and reads GitHub again (`RECONCILE_RETRY`)."""
    from praxis.github import pull_state

    def transport(method: str, path: str, body: object) -> object:
        if "/timeline" in path:
            if failure == "raises":
                raise GitHubError("HTTP 503", 503)
            return {"message": "Server Error"}
        return {"state": "open", "head": {"sha": "b" * 40}}

    with pytest.raises(GitHubError):
        pull_state(transport, repo="example/project", number=7)


UPDATE_BRANCH = ("PUT", "/repos/example/project/pulls/7/update-branch", {"expected_head_sha": "b" * 40})


def test_an_armed_own_pull_request_behind_its_base_is_updated_pinned_to_its_recorded_head(
        repository: Repository) -> None:
    """2026-12-22: a Praxis pull request sat at pending_merge for hours with auto-merge armed and
    `behind` a base that requires up-to-date branches. GitHub's auto-merge never updates a branch,
    so nothing re-ran. The state step asks GitHub to update it, pinned to the recorded head."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),), auto_merge_on=True)
    github.mergeable_state = "behind"
    adapter.github = github
    receipt = {"repo": "example/project", "pull": 7, "auto_merge": True, "red_lines": NONE, "head": "b" * 40}
    assert adapter.invoke("state", receipt) == {"state": "open"}
    assert UPDATE_BRANCH in github.calls


def test_a_behind_pull_request_whose_check_failed_on_its_old_head_is_updated_not_settled(
        repository: Repository) -> None:
    """Codex on #173: the 2026-12-22 pull request's required check had failed for a cause since
    fixed on the base. Grading the old head first read it `checks_red`, turned auto-merge off and
    parked it for a redraft. The pinned update comes first; the item keeps waiting armed."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "failure"),), auto_merge_on=True)
    github.mergeable_state = "behind"
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "red_lines": NONE, "head": "b" * 40}) == {"state": "open"}
    assert UPDATE_BRANCH in github.calls and github.auto_merge is not None


HEAD, BASE = "b" * 40, "c" * 40


def checks_at(runs: dict[str, list[dict[str, Any]]], jobs: dict[int, object] | None = None,
              unreadable: str = "") -> Any:
    """A GitHub transport whose base branch requires `checks`, with each commit's check runs and
    each Actions job's answer; a path containing `unreadable` raises."""
    def transport(method: str, path: str, body: object) -> object:
        if unreadable and unreadable in path:
            raise GitHubError("HTTP 502", 502)
        if "/rules/branches/main" in path:
            return [{"type": "required_status_checks",
                     "parameters": {"required_status_checks": [{"context": "checks"}]}}]
        if "/statuses" in path:
            return []
        if "/check-runs" in path:
            sha = path.split("/commits/")[1].split("/")[0]
            return {"check_runs": [{"name": "checks", "status": "completed", **run}
                                   for run in runs.get(sha, [])]}
        if "/actions/jobs/" in path:
            return (jobs or {})[int(path.rsplit("/", 1)[1])]
        raise AssertionError(path)
    return transport


PULL = {"base": {"ref": "main", "sha": BASE}}
RED = {"conclusion": "failure"}
ACTIONS = {"conclusion": "failure", "id": 9, "app": {"slug": "github-actions", "id": 15368}}


@pytest.mark.parametrize("runs", [
    {HEAD: [RED], BASE: [RED]},
    {HEAD: [{"conclusion": "startup_failure"}], BASE: []},
])
def test_a_required_check_red_on_the_base_or_before_the_change_ran_is_base_red(
        runs: dict[str, list[dict[str, Any]]]) -> None:
    """A required check red on the pull request's base commit too, or one that never started, failed
    outside the change: `base_red`, which the ledger does not count against the item."""
    state, why = open_check_state(checks_at(runs), repo="example/project", sha=HEAD, pull=PULL)
    assert state == "base_red" and why.startswith(f"required checks red outside the change at base {BASE}")


@pytest.mark.parametrize(("step", "state"), [("Initialize containers", "base_red"),
                                             ("Run tests", "checks_red")])
def test_a_required_job_that_failed_pulling_its_image_is_not_the_changes_failure(
        step: str, state: str) -> None:
    """A CI image that would not pull fails GitHub's own setup step before the change's code runs;
    a failure in the job's own step is the change's."""
    jobs: dict[int, object] = {9: {"steps": [
        {"name": "Set up job", "status": "completed", "conclusion": "success"},
        {"name": step, "status": "completed", "conclusion": "failure"}]}}
    found = open_check_state(checks_at({HEAD: [ACTIONS]}, jobs), repo="example/project", sha=HEAD, pull=PULL)
    assert found[0] == state


@pytest.mark.parametrize(("runs", "pull", "unreadable"), [
    ({HEAD: [RED]}, PULL, ""),
    ({HEAD: [RED], BASE: [RED]}, {"base": {"ref": "main"}}, ""),
    ({HEAD: [RED], BASE: [RED]}, PULL, f"/commits/{BASE}/"),
    ({HEAD: [ACTIONS]}, PULL, "/actions/jobs/"),
])
def test_an_unreadable_base_check_state_counts_as_before(
        runs: dict[str, list[dict[str, Any]]], pull: dict[str, Any], unreadable: str) -> None:
    """A check red on the head alone is the change's; and when the base sha is missing, or the base's
    checks or the job's steps cannot be read, the red check counts as it always did (fail closed)."""
    state, why = open_check_state(checks_at(runs, unreadable=unreadable), repo="example/project",
                                  sha=HEAD, pull=pull)
    assert (state, why) == ("checks_red", "required checks red: checks")


def test_a_red_required_check_sends_the_item_back_at_once(repository: Repository) -> None:
    """2026-12-24: on a base that moved faster than the checks finished, each pass found the pull
    request `behind` again and updated it, so its red required check waited two hours as
    "awaiting GitHub". A head that is already a followed update merge, red on a required check, is
    graded at once: `checks_red` naming the check, auto-merge off, no further update."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "failure"),), auto_merge_on=True)
    github.mergeable_state = "behind"
    adapter.github = github
    receipt = {"repo": "example/project", "pull": 7, "auto_merge": True, "red_lines": NONE,
               "head": "b" * 40, "followed": [{"from": "a" * 40, "to": "b" * 40}]}
    answer = adapter.invoke("state", receipt)
    assert answer == {"state": "checks_red", "reason": "required checks red: checks"}
    assert UPDATE_BRANCH not in github.calls and github.auto_merge is None


@pytest.mark.parametrize("receipt", [{"auto_merge": False},
                                     {"auto_merge": True, "red_lines": NONE, "mergeable_state": "clean"}])
def test_a_red_line_or_up_to_date_pull_request_is_never_updated(
        repository: Repository, receipt: dict[str, Any]) -> None:
    """A red line waits for a person's approval at its exact head: updating it would void that."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),))
    github.mergeable_state = receipt.pop("mergeable_state", "behind")
    adapter.github = github
    adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40, **receipt})
    assert not [call for call in github.calls if call[1].endswith("/update-branch")]


@pytest.mark.parametrize("head", ["b" * 40, "c" * 40])
def test_a_refused_update_of_a_behind_pull_request_is_classified_from_a_fresh_read(head: str) -> None:
    """The 422 is classified as `refresh_adopted` classifies it, through the shared
    `update_branch`: the fresh read's head. Neither settles the item here: a moved head is judged
    by the next pass's read, and an unmoved one is no proof of a conflict (a conflict reads `dirty`
    and `supersede_conflict` owns it), so nothing is commented or turned off."""
    from praxis.github import update_behind, update_branch

    github = FakeGitHub(state="open")
    github.update_refused, github.head = True, head
    assert update_branch(github, repo="example/project", number=7, head="b" * 40) == head
    pull = {"state": "open", "draft": False, "mergeable_state": "behind", "head": {"sha": "b" * 40}}
    update_behind(github, repo="example/project", number=7, pull=pull, head="b" * 40)
    assert github.calls.count(UPDATE_BRANCH) == 2
    assert not github.comments and not [call for call in github.calls if call[1] == "/graphql"]


def _merge_github(remote: Path, work: Path, variant: str = "true") -> tuple[FakeGitHub, str, str]:
    """GitHub answering for a pull request whose head GitHub's update-branch moved (`update_merge`)."""
    head, upstream, moved = update_merge(remote, work, variant)
    github = FakeGitHub(state="open", runs=(("checks", "success"),), auto_merge_on=True, head=moved)
    github.commits[moved] = {"parents": [{"sha": head}, {"sha": upstream}]}
    github.compares[f"{upstream}...main"] = {"status": "identical"}
    return github, head, moved


def test_a_head_moved_by_githubs_update_branch_merge_is_followed(
        repository: Repository, tmp_path: Path) -> None:
    """The update makes a new head: without following it, every pass read the pull request as
    unknown. A merge whose tree is exactly the clean merge Git computes of the base into the
    recorded head is followed, graded at the new head and returned for the ledger to record."""
    adapter, _, remote = repository
    github, head, moved = _merge_github(remote, tmp_path / "author")
    adapter.github = github
    receipt = {"repo": "example/project", "pull": 7, "auto_merge": True, "red_lines": NONE, "head": head}
    assert adapter.invoke("state", receipt) == {"state": "open", "head": moved}
    assert any(call[1].startswith(f"/repos/example/project/commits/{moved}/check-runs")
               for call in github.calls)


@pytest.mark.parametrize("variant", ["both_sides", "dropped"])
def test_an_update_merge_whose_tree_is_not_the_true_merge_is_never_followed(
        repository: Repository, tmp_path: Path, variant: str) -> None:
    """Codex on #173: parents and changed paths prove provenance, not content. A path both sides
    changed given other content than the merge, or a base-only change dropped from the result, has
    the right parents but not the merge's tree: it stays unknown with its reason, auto-merge off."""
    adapter, _, remote = repository
    github, head, _ = _merge_github(remote, tmp_path / "author", variant)
    adapter.github = github
    answer = adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                      "red_lines": NONE, "head": head})
    assert answer == {"state": "unknown", "reason": (
        "the moved head's tree is not the merge of its base into the reviewed head")}
    assert github.auto_merge is None


def test_a_red_line_receipt_is_never_followed_even_by_a_true_update_merge(
        repository: Repository, tmp_path: Path) -> None:
    """A red line's approval is pinned to its exact head: its receipt never asked for auto-merge,
    so a moved head is not followed, whatever made it."""
    adapter, _, remote = repository
    github, head, _ = _merge_github(remote, tmp_path / "author")
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": False,
                                    "head": head}) == {"state": "unknown"}
    assert not [call for call in github.calls if "/commits/" in call[1] and "/check-runs" not in call[1]]


@pytest.mark.parametrize("change", ["single_parent", "first_parent", "off_base"])
def test_a_foreign_push_is_never_followed_and_stays_unknown(
        repository: Repository, tmp_path: Path, change: str) -> None:
    """Only a commit shaped like GitHub's update merge is even tried: a push of any other commit, a
    merge whose first parent is not the recorded head, or one whose second parent is not on the
    base stays unknown with its reason, with auto-merge turned off."""
    adapter, _, remote = repository
    github, head, moved = _merge_github(remote, tmp_path / "author")
    parents = cast(dict[str, list[object]], github.commits[moved])["parents"]
    if change == "single_parent":
        github.commits[moved] = {"parents": parents[:1]}
    if change == "first_parent":
        github.commits[moved] = {"parents": [{"sha": "d" * 40}, parents[1]]}
    if change == "off_base":
        github.compares.clear()
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "red_lines": NONE, "head": head}) == {"state": "unknown", "reason": (
        "the head moved by a commit that is not GitHub's update merge of its base")}
    assert github.auto_merge is None


@pytest.mark.parametrize(("version", "refused"), [("git version 2.37.1", True),
                                                  ("git version 2.38.0", False)])
def test_a_git_without_merge_tree_write_tree_refuses_to_follow_with_its_reason(
        version: str, refused: bool) -> None:
    """`git merge-tree --write-tree` arrived in Git 2.38; an older box Git cannot prove the merge,
    so the moved head is never followed, and the reason names what to install."""
    from praxis.checkout import update_merge_refusal

    def git(*args: str) -> str:
        return {"version": version, "rev-parse": "t" * 40, "merge-tree": "t" * 40}.get(args[0], "")

    why = update_merge_refusal(git, pull=7, base="main", head="a" * 40, upstream="b" * 40,
                               moved="c" * 40)
    old = "the box's Git has no merge-tree --write-tree (needs Git 2.38 or later)"
    assert why == (old if refused else "")


@pytest.mark.parametrize(("answer", "lines"), [("red_lines=[1]", [1]), ("red_lines=None", [3]), ("", [3])])
def test_an_unmarked_item_whose_diff_crosses_a_red_line_is_not_armed(
    repository: Repository, answer: str, lines: list[int],
) -> None:
    """2026-12-22: the native route decided whether to merge from the item's marks alone, so a diff
    that crossed a red line in an item intake had not marked would have been armed. The landing
    reads the exact range's classification from the authority check (`policy.policy`); a red line
    there, or none read (unclassified, red line 3), opens the pull request with its `Red-line:`
    trailer, records `auto_merge: false`, and the state step never arms it."""
    adapter, _, _ = repository
    adapter.config["policy_command"] = [
        sys.executable, "-c", "import json,sys; p=json.load(sys.stdin); "
        f"print(json.dumps(dict(allowed=True,head=p['head']{',' if answer else ''}{answer})))"]
    p: dict[str, Any] = {**payload(), "tracker_repo": "example/project", "tracker_issue": 1}
    p.update(adapter.invoke("draft", p))
    assert adapter.invoke("check", p)["red_lines"] == ([1] if answer == "red_lines=[1]" else None)
    github = FakeGitHub(state="open")
    adapter.github = github
    receipt = adapter.invoke("land", p)
    assert receipt["red_lines"] == lines and receipt["auto_merge"] is False
    opened = cast(dict[str, str], github.calls[0][2])
    # The trailer ends the commit message; the rubric block follows it (`records.pull_body`).
    assert f"\nRed-line: {lines[0]}\n\n```yaml\n" in opened["body"] and check_rubric(opened["body"]) == []
    calls = len(github.calls)
    assert adapter.invoke("state", {**receipt, "head": "b" * 40})["state"] == "open"
    assert not [call for call in github.calls[calls:]
                if call[0] == "PUT" or "enablePullRequestAutoMerge" in json.dumps(call[2])]


@pytest.mark.parametrize(("lines", "asked"), [("[1]", 1), ("[]", 0)])
def test_a_held_red_line_pull_request_carries_the_ask_label_on_the_native_route(
    repository: Repository, lines: str, asked: int,
) -> None:
    """The native route's half of `test_a_held_red_line_pull_request_carries_the_ask_label`: a
    landing held for a person on a red line puts `github.ask_label` on its pull request once, and a
    state pass never adds or removes it; one handed to GitHub's merge carries none."""
    adapter, _, _ = repository
    adapter.config["github"]["ask_label"] = "ask"
    adapter.config["policy_command"] = [
        sys.executable, "-c", "import json,sys; p=json.load(sys.stdin); "
        f"print(json.dumps(dict(allowed=True,head=p['head'],red_lines={lines})))"]
    p: dict[str, Any] = {**payload(), "tracker_repo": "example/project", "tracker_issue": 1}
    p.update(adapter.invoke("draft", p))
    adapter.invoke("check", p)
    github = FakeGitHub(state="open")
    adapter.github = github
    receipt = adapter.invoke("land", p)
    adapter.invoke("state", {**receipt, "head": "b" * 40})
    assert [call for call in github.calls if call[2] == {"labels": ["ask"]}] == [
        ("POST", f"/repos/example/project/issues/{FakeGitHub.PULL}/labels", {"labels": ["ask"]})] * asked
    assert not [call for call in github.calls if call[0] == "DELETE" and "/labels" in call[1]]


@pytest.mark.parametrize("recorded", [{"red_lines": [1]}, {"red_lines": [3]}, {}])
def test_an_armed_red_line_found_at_state_is_disarmed(
    repository: Repository, recorded: dict[str, Any],
) -> None:
    """A pull request armed before the one rule (its receipt said `auto_merge: true` from the item's
    marks alone) whose landing records a red line, or no red lines at all, is disarmed at the next
    state pass and never armed again."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),), auto_merge_on=True)
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "head": "b" * 40, **recorded})["state"] == "open"
    assert github.auto_merge is None
    assert not [call for call in github.calls if call[0] == "PUT"
                or "enablePullRequestAutoMerge" in json.dumps(call[2])]


def test_a_native_red_line_already_in_the_merge_queue_is_removed_from_it(repository: Repository) -> None:
    """The native half of `test_a_red_line_already_in_the_merge_queue_is_removed_from_it`: a held
    pull request the merge queue holds with no auto-merge request is removed from the queue, on
    GitHub's confirmation, and waits open; unconfirmed, the state step raises `HoldUnconfirmed`."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),))
    adapter.github = github
    receipt = {"repo": "example/project", "pull": 7, "auto_merge": False, "red_lines": [1], "head": "b" * 40}
    assert adapter.invoke("state", receipt)["state"] == "open"
    assert github.dequeues == 1 and not github.queued
    refusing = FakeGitHub(state="open", runs=(("checks", "success"),))
    refusing.dequeue_refused = True
    adapter.github = refusing
    with pytest.raises(HoldUnconfirmed):
        adapter.invoke("state", receipt)
    merging = FakeGitHub(state="open", runs=(("checks", "success"),))
    merging.merges_on_dequeue = merging.dequeue_refused = True
    adapter.github = merging
    assert adapter.invoke("state", receipt) == {
        "state": "unapproved_merge", "reason": "Praxis's own identity merged it while Praxis held it"}


def test_a_native_red_line_a_person_handed_to_github_is_left_and_settled_by_who_merged_it(
        repository: Repository) -> None:
    """The native half of `test_a_red_line_a_person_put_in_the_merge_queue_is_left_there` and
    `test_a_held_red_line_is_settled_by_who_merged_it`: a person's queue entry and auto-merge are
    left, recorded with their login; their merge lands; an unread actor is an unconfirmed hold."""
    adapter, _, _ = repository
    receipt = {"repo": "example/project", "pull": 7, "auto_merge": False, "red_lines": [1], "head": "b" * 40}
    person = FakeGitHub(state="open", runs=(("checks", "success"),))
    person.actor = "a-person"
    person.auto_merge = person.armed()
    adapter.github = person
    assert adapter.invoke("state", receipt) == {
        "state": "open", "handoff": "a-person", "reason": "handed off: a-person handed it to GitHub's merge"}
    assert person.dequeues == 0 and person.auto_merge is not None
    person.state = "merged"
    assert adapter.invoke("state", receipt) == {"state": "merged", "merged_by": "a-person",
                                                "reason": "merged by a-person"}
    unread = FakeGitHub(state="open", runs=(("checks", "success"),))
    unread.actor = None
    adapter.github = unread
    with pytest.raises(HoldUnconfirmed):
        adapter.invoke("state", receipt)
    assert unread.dequeues == 0
