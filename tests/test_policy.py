"""What may land: the shared red-line classifier over the authority repository's data (`policy`)."""
import json
import subprocess
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest

from praxis import policy
from praxis.github import GitHubError, required_checks, withdraw

REPO = "example/ops"
STAMP = "%Y-%m-%dT%H:%M:%SZ"


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def commit(root: Path, path: str, text: str, message: str) -> str:
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(text)
    git(root, "add", path)
    git(root, "commit", "-qm", message)
    return git(root, "rev-parse", "HEAD")


def holds(*rows: dict[str, object]) -> str:
    return json.dumps({"_doc": "ignored", "holds": list(rows)})


@pytest.fixture
def setup(tmp_path: Path) -> tuple[policy.Authority, Path, str]:
    """One repository that is both the target and the authority data's home, cloned from an origin."""
    origin, root = tmp_path / "origin", tmp_path / "root"
    git(tmp_path, "init", "-q", "-b", "main", str(origin))
    for key, value in (("user.name", "Example"), ("user.email", "test@example.invalid")):
        git(origin, "config", key, value)
    restrictions = {"schema": "never-merge-sets/1", "authority_bearing_repo": "example/config",
                    "authority_bearing_paths": ["budgets.yaml"],
                    "repo_authority_bearing_paths": {REPO: ["policies/cost.md", "cost_gate/"]}}
    commit(origin, "governance/restrictions.json", json.dumps(restrictions), "restrictions")
    commit(origin, "governance/holds.json", holds(), "no holds")
    git(tmp_path, "clone", "-q", str(origin), str(root))
    for key, value in (("user.name", "Example"), ("user.email", "test@example.invalid")):
        git(root, "config", key, value)
    (tmp_path / "redline.yaml").write_text("schema_version: 1\nguard_code: [scripts/merge_holds.py]\n")
    authority = policy.Authority(tmp_path / "redline.yaml", root, "main", "governance/holds.json",
                                 "governance/restrictions.json", "approver", lambda _repo: ["required"])
    return authority, origin, git(root, "rev-parse", "HEAD")


def verdict(authority: policy.Authority, root: Path, base: str, head: str) -> dict[str, Any]:
    return policy.policy(authority, {"repo": REPO, "base": base, "head": head, "tracker_repo": "tracker",
                                     "tracker_issue": 1},
                         root=root, target="main", ready_label="ready", found_done_gate=False,
                         read_issue=lambda repo, number: {"state": "open", "labels": [{"name": "ready"}]})


def test_a_hold_an_authority_path_and_a_red_line_get_the_ops_landing_verdicts(
        setup: tuple[policy.Authority, Path, str]) -> None:
    """The recorded verdicts of the ops `landing.policy` on the same three kinds of head: an
    ordinary change lands, a red line (a trailer, or an authority-bearing path read from the data)
    is reported and still drafted, and a hold declared on the authority repository's main refuses."""
    authority, origin, base = setup
    root = authority.root
    plain = commit(root, "app.py", "x = 1\n", "plain")
    assert verdict(authority, root, base, plain) == {"head": plain, "allowed": True, "red_line": ""}
    declared = commit(root, "app.py", "x = 2\n", "declared\n\nRed-line: 1")
    assert verdict(authority, root, plain, declared)["red_line"].startswith("red line 1")
    bearing = commit(root, "cost_gate/rule.py", "y = 1\n", "cost gate")
    found = verdict(authority, root, declared, bearing)
    assert found["allowed"] is True and "authority-bearing (cost_gate/rule.py)" in found["red_line"]
    guard = commit(root, "scripts/merge_holds.py", "z = 1\n", "guard")
    assert "red line 3" in verdict(authority, root, bearing, guard)["red_line"]
    now = datetime.now(UTC)
    commit(origin, "governance/holds.json", holds(
        {"id": "freeze", "reason": "weekly", "until": (now + timedelta(hours=1)).strftime(STAMP),
         "repos": [REPO]},
        {"id": "past", "reason": "done", "until": (now - timedelta(hours=1)).strftime(STAMP),
         "repos": ["example/other"]}), "hold")
    assert verdict(authority, root, base, plain) == {
        "head": plain, "allowed": False, "red_line": "", "reason": "declared hold freeze"}


@pytest.mark.parametrize("broken", ["governance/holds.json", "governance/restrictions.json", "policy"])
def test_unreadable_landing_data_refuses_the_head_instead_of_landing_it(
        setup: tuple[policy.Authority, Path, str], broken: str) -> None:
    authority, origin, base = setup
    if broken == "policy":
        authority.redline_policy.write_text("schema_version: 2\n")
    else:
        commit(origin, broken, "{not json", "break")
    head = commit(authority.root, "app.py", "x = 1\n", "plain")
    refused = verdict(authority, authority.root, base, head)
    assert refused["allowed"] is False and refused["reason"]


def test_intake_marks_red_line_work_from_the_landing_policy_and_an_unreadable_one_fails_the_tick(
        setup: tuple[policy.Authority, Path, str]) -> None:
    """Intake reads the same policy file and authority-bearing paths as landing, so an issue is
    marked by the rules its draft will land under; one it cannot read raises, failing the tick."""
    authority, origin, _ = setup
    classify = policy.issue_classifier(authority)
    assert classify(REPO, ["scripts/merge_holds.py"], "t", "", []) == ["red_line"]
    assert classify(REPO, ["cost_gate/rule.py"], "t", "", []) == ["red_line"]
    assert classify(REPO, ["app.py"], "t", "", ["ready"]) == []
    commit(origin, "governance/restrictions.json", "{not json", "break")
    with pytest.raises(policy.Unavailable):
        policy.issue_classifier(authority)


WORKFLOW = ("name: ci\non: [pull_request]\njobs:\n  test:\n    name: {name}\n"
            "    runs-on: ubuntu-latest\n{cond}    steps:\n      - run: make docs\n")


def test_a_skipped_job_is_a_red_line_only_when_the_target_branch_rules_require_its_context(
        setup: tuple[policy.Authority, Path, str]) -> None:
    """The required-check names come from GitHub's branch rules at use, never a copied list: a job
    the rules require is a guard, and one they do not is an ordinary edit."""
    authority, _origin, _base = setup
    root = authority.root
    for name, red in (("required", True), ("optional", False)):
        before = commit(root, f".github/workflows/{name}.yml", WORKFLOW.format(name=name, cond=""), "job")
        after = commit(root, f".github/workflows/{name}.yml",
                       WORKFLOW.format(name=name, cond="    if: github.actor == 'x'\n"), "skip")
        assert ("red line 3" in verdict(authority, root, before, after)["red_line"]) is red, name


def test_unreadable_branch_rules_refuse_the_head(setup: tuple[policy.Authority, Path, str]) -> None:
    authority, _origin, base = setup

    def unreadable(_repo: str) -> list[str]:
        raise GitHubError("the branch rules were not returned")
    head = commit(authority.root, "app.py", "x = 1\n", "plain")
    refused = verdict(replace(authority, contexts=unreadable), authority.root, base, head)
    assert refused["allowed"] is False and refused["reason"].startswith("required checks unreadable (")


def test_required_checks_are_the_union_of_every_ruleset_on_the_branch() -> None:
    pages: dict[int, list[dict[str, Any]]] = {1: [{"type": "required_status_checks",
                  "parameters": {"required_status_checks": [{"context": "ci"}, {"context": "lint"}]}},
                 {"type": "pull_request", "parameters": {}}] + [{"type": "deletion"}] * 98,
             2: [{"type": "required_status_checks",
                  "parameters": {"required_status_checks": [{"context": "ci"}]}}]}

    def transport(method: str, path: str, _body: object) -> object:
        assert method == "GET" and path.startswith("/repos/example/ops/rules/branches/release%2F1?")
        return pages[int(path.rsplit("page=", 1)[1])]
    assert required_checks(transport, repo=REPO, branch="release/1") == ["ci", "lint"]
    with pytest.raises(GitHubError):
        required_checks(lambda _method, _path, _body: {"message": "Not Found"}, repo=REPO, branch="main")


class FakeGitHub:
    """A queue repository's pull request, its approver's reviews, and GitHub's auto-merge answer."""

    def __init__(self, head: str) -> None:
        self.head = head
        self.reviews: list[dict[str, object]] = []
        self.calls: list[tuple[str, str]] = []
        #: GitHub's own state: auto-merge on, and the pull request's merge queue entry.
        self.armed, self.queued = False, False

    def pull(self) -> dict[str, object]:
        return {"number": 7, "node_id": "N", "state": "open", "draft": False, "html_url": "https://x/7",
                "head": {"sha": self.head, "ref": "praxis/c", "repo": {"full_name": REPO}},
                "base": {"ref": "main"}, "user": {"login": "app[bot]"},
                "auto_merge": {"enabled_by": {}} if self.armed else None}

    def __call__(self, method: str, path: str, body: object) -> Any:
        self.calls.append((method, path.split("?")[0]))
        if path.startswith(f"/repos/{REPO}/pulls?state=all"):
            return []
        if path.startswith(f"/repos/{REPO}/pulls?state=open"):
            return [self.pull()]
        if method == "POST" and path == f"/repos/{REPO}/pulls":
            return {"number": 7, "html_url": "https://x/7"}
        if path == f"/repos/{REPO}/pulls/7":
            return self.pull()
        if "/reviews" in path:
            return self.reviews
        if "/timeline" in path:
            return []
        if path == "/graphql":
            query = str(cast(dict[str, object], body)["query"])
            if "enablePullRequestAutoMerge" in query:
                self.armed = True
                return {"data": {"enablePullRequestAutoMerge": {"pullRequest": {"autoMergeRequest": {}}}}}
            if "disablePullRequestAutoMerge" in query:
                self.armed = False
                return {"data": {"disablePullRequestAutoMerge": {"pullRequest": {"autoMergeRequest": None}}}}
            if "dequeuePullRequest" in query:
                self.queued = False
                return {"data": {"dequeuePullRequest": {"mergeQueueEntry": None}}}
            return {"data": {"node": {"mergeQueueEntry": {"id": "Q"} if self.queued else None}}}
        raise AssertionError(path)


def test_a_red_line_is_handed_to_github_only_after_its_approver_approves_its_exact_head(
        setup: tuple[policy.Authority, Path, str]) -> None:
    authority, _, base = setup
    head = commit(authority.root, "app.py", "x = 1\n", "declared\n\nRed-line: 1")
    gh = FakeGitHub(head)
    payload: dict[str, Any] = {"repo": REPO, "base": base, "head": head, "target": "main",
                               "branch": "praxis/c", "specification": {}}
    receipt = policy.land(authority, gh, payload, root=authority.root, message="Implement x\n\nTracker: t")
    assert receipt["reviewed_red_line"] is True and receipt["auto_merge"] is False
    assert not gh.armed
    gh.reviews = [{"user": {"login": "approver"}, "state": "APPROVED", "commit_id": "f" * 40}]
    assert "awaiting" in policy.state(authority, gh, {**payload, **receipt})["reason"]
    gh.reviews.append({"user": {"login": "approver"}, "state": "APPROVED", "commit_id": head})
    assert policy.state(authority, gh, {**payload, **receipt}) == {"state": "open", "reason": "auto_merge"}
    assert gh.armed
    gh.head = "e" * 40
    assert policy.state(authority, gh, {**payload, **receipt}) == {
        "state": "ejected", "reason": "pull request no longer matches the recorded head"}


def test_an_ordinary_queue_landing_is_handed_over_at_once_and_a_hold_keeps_it(
        setup: tuple[policy.Authority, Path, str]) -> None:
    authority, origin, base = setup
    head = commit(authority.root, "app.py", "x = 1\n", "plain")
    payload: dict[str, Any] = {"repo": REPO, "base": base, "head": head, "target": "main",
                               "branch": "praxis/c", "specification": {}}
    receipt = policy.land(authority, FakeGitHub(head), payload, root=authority.root, message="Implement x")
    assert receipt["auto_merge"] is True and receipt["reviewed_red_line"] is False
    until = (datetime.now(UTC) + timedelta(hours=1)).strftime(STAMP)
    commit(origin, "governance/holds.json",
           holds({"id": "pr", "reason": "r", "until": until, "prs": [f"{REPO}#7"]}), "hold the pull")
    gh = FakeGitHub(head)
    assert policy.state(authority, gh, {**payload, **receipt}) == {"state": "open", "reason": "held: pr"}
    assert policy.approved(authority, gh, REPO, "app[bot]") == [
        {"pull": 7, "auto_merge": False, "reason": "held: pr"}]


def test_a_refused_handover_keeps_the_opened_pull_request_recorded_and_an_unreadable_one_is_unknown(
        setup: tuple[policy.Authority, Path, str]) -> None:
    """GitHub refusing auto-merge after the pull request opened is no lost landing: the receipt
    still names the pull request, so the state step hands it over again. A pull request GitHub
    answers unreadably is unknown, never merged."""
    authority, _, base = setup
    head = commit(authority.root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    payload: dict[str, Any] = {"repo": REPO, "base": base, "head": head, "target": "main",
                               "branch": "praxis/c", "specification": {}}

    def refusing(method: str, path: str, body: object) -> Any:
        return {"errors": [{"message": "no"}]} if path == "/graphql" else gh(method, path, body)
    receipt = policy.land(authority, refusing, payload, root=authority.root, message="Implement x")
    assert receipt["pull"] == 7 and receipt["auto_merge"] is False
    assert receipt["reason"].startswith("handing over could not be verified (")
    assert policy.state(authority, lambda method, path, body: {"head": None}, {**payload, **receipt}) == {
        "state": "unknown", "reason": "the pull request could not be read"}

    def unreadable(method: str, path: str, body: object) -> Any:
        return None if path == f"/repos/{REPO}/pulls/7" else gh(method, path, body)
    reconciled = policy.approved(authority, unreadable, REPO, "app[bot]")
    assert reconciled[0]["reason"].startswith("not reconciled (")
    assert policy.approved(authority, gh, REPO, "app[bot]", target="release") == []
    for listed in ({"message": "Bad credentials"}, [gh.pull()] * 100):
        with pytest.raises(GitHubError, match="the pull request list could not be read"):
            policy.approved(authority, lambda method, path, body, listed=listed: listed, REPO, "app[bot]")


@pytest.mark.parametrize("revoke", ["hold", "unreadable holds", "approval moved"])
def test_an_armed_pull_request_is_taken_back_when_its_authority_is_revoked_or_unreadable(
        setup: tuple[policy.Authority, Path, str], revoke: str) -> None:
    """GitHub keeps auto-merge on and a queued pull request queued whatever happens after arming:
    each reconciliation re-applies the exact-head policy and withdraws one that may no longer land."""
    authority, origin, base = setup
    head = commit(authority.root, "app.py", "x = 1\n", "declared\n\nRed-line: 1")
    gh = FakeGitHub(head)
    gh.reviews = [{"user": {"login": "approver"}, "state": "APPROVED", "commit_id": head}]
    payload: dict[str, Any] = {"repo": REPO, "base": base, "head": head, "target": "main",
                               "branch": "praxis/c", "specification": {}}
    receipt = policy.land(authority, gh, payload, root=authority.root, message="Implement x")
    assert receipt["auto_merge"] is True and gh.armed
    gh.queued = True
    if revoke == "hold":
        until = (datetime.now(UTC) + timedelta(hours=1)).strftime(STAMP)
        commit(origin, "governance/holds.json",
               holds({"id": "late", "reason": "r", "until": until, "repos": [REPO]}), "hold")
    elif revoke == "unreadable holds":
        commit(origin, "governance/holds.json", "{not json", "break")
    else:
        gh.reviews.append({"user": {"login": "approver"}, "state": "CHANGES_REQUESTED", "commit_id": head})
    answer = policy.state(authority, gh, {**payload, **receipt})
    assert answer["state"] == "open" and not answer["reason"].startswith("auto_merge")
    assert not gh.armed and not gh.queued
    assert policy.approved(authority, gh, REPO, "app[bot]")[0]["auto_merge"] is False


@pytest.mark.parametrize("failing", [("auto-merge",), ("merge queue",), ("auto-merge", "merge queue")])
def test_a_withdrawal_attempts_both_controls_and_names_each_that_failed(failing: tuple[str, ...]) -> None:
    """Auto-merge left on and a queue entry left in are separate ways to merge: one failing must not
    leave the other unattempted, and the failure says which still stands."""
    gh = FakeGitHub("a" * 40)
    gh.armed, gh.queued = True, True

    def transport(method: str, path: str, body: object) -> Any:
        query = str(cast(dict[str, object], body)["query"]) if path == "/graphql" else ""
        if "auto-merge" in failing and "disablePullRequestAutoMerge" in query:
            return {"errors": [{"message": "no"}]}
        if "merge queue" in failing and "dequeuePullRequest" in query:
            return {"errors": [{"message": "no"}]}
        return gh(method, path, body)
    with pytest.raises(GitHubError, match="withdrawal incomplete") as raised:
        withdraw(transport, pull=gh.pull())
    for control in ("auto-merge", "merge queue"):
        assert (f"{control}: " in str(raised.value)) is (control in failing)
    assert gh.armed is ("auto-merge" in failing) and gh.queued is ("merge queue" in failing)


def merge_queue(root: Path, origin: Path, base: str) -> tuple[str, dict[str, str]]:
    """A merge group built as the queue builds it (merge method): `base`, then one merge commit per
    queued pull request, the second a red line. Pushed so the authority check fetches it by commit."""
    tips: dict[str, str] = {}
    for name, path, message in (("plain", "a.py", "plain"), ("red", "b.py", "red\n\nRed-line: 1")):
        git(root, "checkout", "-q", "-b", name, base)
        tips[name] = commit(root, path, "x = 1\n", message)
    git(root, "checkout", "-q", "-b", "group", base)
    for name in tips:
        git(root, "merge", "-q", "--no-ff", "-m", f"Merge {name}", name)
    git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    git(root, "push", "-q", "origin", "plain", "red", "group")
    return git(root, "rev-parse", "HEAD"), tips


def queue_github(tips: dict[str, str], reviews: list[dict[str, object]]) -> Any:
    numbers = {tip: number for number, tip in enumerate(tips.values(), start=8)}

    def transport(method: str, path: str, _body: object) -> Any:
        assert method == "GET"
        if "/reviews" in path:
            return reviews
        tip = path.split("/commits/")[1].split("/")[0]
        return [{"number": numbers[tip], "state": "open", "head": {"sha": tip, "ref": "b"},
                 "base": {"ref": "main"}}]
    return transport


def test_the_merge_group_check_denies_a_revocation_made_after_the_pull_request_was_handed_over(
        setup: tuple[policy.Authority, Path, str]) -> None:
    """Reconciliation runs on a timer, so the queue could merge between a revocation and the next
    scan; the required check on the exact merge-group revision closes that window."""
    authority, origin, base = setup
    head, tips = merge_queue(authority.root, origin, base)
    reviews: list[dict[str, object]] = [{"user": {"login": "approver"}, "state": "APPROVED",
                                         "commit_id": tips["red"]}]
    gh = queue_github(tips, reviews)

    def check(transport: Any = gh, group_base: str = base, group_head: str = head) -> tuple[int, str]:
        return policy.merge_group(authority, transport, root=authority.root, repo=REPO, target="main",
                                  base=group_base, head=group_head)
    assert check() == (policy.ALLOW, "2 pull requests may land")
    reviews.append({"user": {"login": "approver"}, "state": "CHANGES_REQUESTED", "commit_id": tips["red"]})
    assert check() == (policy.DENY, f"#9 {policy.AWAITING_APPROVAL}")
    reviews.pop()
    until = (datetime.now(UTC) + timedelta(hours=1)).strftime(STAMP)
    commit(origin, "governance/holds.json",
           holds({"id": "late", "reason": "r", "until": until, "prs": [f"{REPO}#8"]}), "hold")
    assert check() == (policy.DENY, "#8 held: late")
    commit(origin, "governance/holds.json", holds({"id": "all", "reason": "r", "until": until,
                                                   "repos": [REPO]}), "hold all")
    assert check() == (policy.DENY, "held: all")


def test_the_merge_group_check_fails_closed_on_anything_it_cannot_read(
        setup: tuple[policy.Authority, Path, str]) -> None:
    authority, origin, base = setup
    head, tips = merge_queue(authority.root, origin, base)
    gh = queue_github(tips, [])

    def check(transport: Any = gh, group_head: str = head) -> tuple[int, str]:
        return policy.merge_group(authority, transport, root=authority.root, repo=REPO, target="main",
                                  base=base, head=group_head)
    assert check(group_head="main") == (policy.UNREADABLE, "exact commits required")
    assert check(group_head=tips["red"]) == (
        policy.UNREADABLE, "the merge group is not a chain of merge commits from its base")
    def answering(value: object) -> Any:
        def transport(_method: str, _path: str, _body: object) -> object:
            return value
        return transport
    assert check(answering({"message": "Not Found"})) == (
        policy.UNREADABLE, "authority unreadable (ValidationError)")
    assert check(answering([])) == (
        policy.UNREADABLE, f"no single open pull request at {tips['plain'][:12]}")
    commit(origin, "governance/holds.json", "{not json", "break")
    assert check()[0] == policy.UNREADABLE and check()[1].startswith("authority unreadable (")
