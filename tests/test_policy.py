"""What may land: the shared red-line classifier over the operator's policy file (`policy`)."""
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest

from praxis import policy
from praxis.github import GitHubError

REPO = "example/ops"


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def commit(root: Path, path: str, text: str, message: str) -> str:
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(text)
    git(root, "add", path)
    git(root, "commit", "-qm", message)
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Path, Path, str]:
    """The red-line policy file, and a target repository at its first commit."""
    root = tmp_path / "root"
    git(tmp_path, "init", "-q", "-b", "main", str(root))
    for key, value in (("user.name", "Example"), ("user.email", "test@example.invalid")):
        git(root, "config", key, value)
    (tmp_path / "redline.yaml").write_text("schema_version: 1\nguard_code: [scripts/guard.py]\n"
                                           "authority_paths: ['cost_gate/*']\n")
    return tmp_path / "redline.yaml", root, commit(root, "README.md", "x\n", "start")


def verdict(redline: Path, root: Path, base: str, head: str) -> dict[str, Any]:
    return policy.policy(redline, {"repo": REPO, "base": base, "head": head, "tracker_repo": "tracker",
                                   "tracker_issue": 1},
                         root=root, ready_label="ready", found_done_gate=False,
                         read_issue=lambda repo, number: {"state": "open", "labels": [{"name": "ready"}]})


def test_an_ordinary_change_lands_and_a_red_line_is_reported_from_the_policy_file(
        setup: tuple[Path, Path, str]) -> None:
    """A red line (a trailer, an authority-bearing path, guard code) is reported and still allowed:
    the merge queue's required checks, not Praxis, hold it for approval."""
    redline, root, base = setup
    plain = commit(root, "app.py", "x = 1\n", "plain")
    assert verdict(redline, root, base, plain) == {"head": plain, "allowed": True, "red_line": ""}
    declared = commit(root, "app.py", "x = 2\n", "declared\n\nRed-line: 1")
    assert verdict(redline, root, plain, declared)["red_line"].startswith("red line 1")
    bearing = commit(root, "cost_gate/rule.py", "y = 1\n", "cost gate")
    found = verdict(redline, root, declared, bearing)
    assert found["allowed"] is True and "authority-bearing" in found["red_line"]
    guard = commit(root, "scripts/guard.py", "z = 1\n", "guard")
    assert "red line 3" in verdict(redline, root, bearing, guard)["red_line"]


def test_an_unreadable_policy_file_refuses_the_head_instead_of_landing_it(
        setup: tuple[Path, Path, str]) -> None:
    redline, root, base = setup
    redline.write_text("schema_version: 2\n")
    refused = verdict(redline, root, base, commit(root, "app.py", "x = 1\n", "plain"))
    assert refused["allowed"] is False and refused["reason"].startswith("red-line policy unreadable (")


def test_intake_marks_red_line_work_from_the_landing_policy_and_an_unreadable_one_fails_the_tick(
        setup: tuple[Path, Path, str]) -> None:
    """Intake reads the same policy file as landing, so an issue is marked by the rules its draft
    will land under; one it cannot read raises, failing the tick."""
    redline, _, _ = setup
    classify = policy.issue_classifier(redline)
    assert classify(REPO, ["scripts/guard.py"], "t", "", []) == ["red_line"]
    assert classify(REPO, ["cost_gate/rule.py"], "t", "", []) == ["red_line"]
    assert classify(REPO, ["app.py"], "t", "", ["ready"]) == []
    redline.write_text("schema_version: 2\n")
    with pytest.raises(policy.Unavailable):
        policy.issue_classifier(redline)


class FakeGitHub:
    """A queue repository's pull request and GitHub's auto-merge answer."""

    def __init__(self, head: str, *, refuse: bool = False) -> None:
        self.head, self.refuse = head, refuse
        self.body, self.armed = "", False

    def __call__(self, method: str, path: str, body: object) -> Any:
        if path.startswith(f"/repos/{REPO}/pulls?state=all"):
            return []
        if method == "POST" and path == f"/repos/{REPO}/pulls":
            self.body = str(cast(dict[str, object], body)["body"])
            return {"number": 7, "html_url": "https://x/7"}
        if path == f"/repos/{REPO}/pulls/7":
            return {"number": 7, "node_id": "N", "state": "open", "head": {"sha": self.head},
                    "auto_merge": None}
        if "/timeline" in path:
            return []
        if path == "/graphql" and not self.refuse:
            self.armed = True
            return {"data": {"enablePullRequestAutoMerge": {"pullRequest": {"autoMergeRequest": {}}}}}
        if path == "/graphql":
            return {"errors": [{"message": "no"}]}
        raise AssertionError(path)


def payload(base: str, head: str, marks: list[str] | None = None) -> dict[str, Any]:
    return {"repo": REPO, "base": base, "head": head, "target": "main", "branch": "praxis/c",
            "specification": {"marks": marks or []}}


@pytest.mark.parametrize("message", ["plain", "declared\n\nRed-line: 1"])
def test_a_queue_landing_writes_its_red_line_trailer_and_enables_auto_merge_once(
        setup: tuple[Path, Path, str], message: str) -> None:
    """Red line or not, GitHub is handed the pull request at once; the trailer is what the merge
    queue's red-line check reads."""
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", message)
    gh = FakeGitHub(head)
    receipt = policy.land(redline, gh, payload(base, head), root=root, message="Implement x\n\nTracker: t")
    red = message != "plain"
    assert gh.armed and receipt["auto_merge"] is True and receipt["reviewed_red_line"] is red
    assert ("Red-line: 1" in gh.body) is red
    assert policy.state(gh, {**payload(base, head), **receipt}) == {"state": "open"}
    gh.head = "e" * 40
    assert policy.state(gh, {**payload(base, head), **receipt}) == {
        "state": "ejected", "reason": "pull request no longer matches the recorded head"}


def test_an_unreadable_or_unclassified_range_lands_as_red_line_3(setup: tuple[Path, Path, str]) -> None:
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    policy.land(redline, gh, payload(base, head, ["unclassified"]), root=root, message="Implement x")
    assert "Red-line: 3" in gh.body
    redline.write_text("schema_version: 2\n")
    gh = FakeGitHub(head)
    policy.land(redline, gh, payload(base, head), root=root, message="Implement x")
    assert "Red-line: 3" in gh.body


def test_github_refusing_auto_merge_fails_the_landing_step(setup: tuple[Path, Path, str]) -> None:
    """No receipt claims a hand-over GitHub refused: the step fails, and the runner's step-failure
    path reports it."""
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    with pytest.raises(GitHubError, match="GitHub refused auto-merge"):
        policy.land(redline, FakeGitHub(head, refuse=True), payload(base, head), root=root, message="x")
    assert policy.state(lambda method, path, body: {"head": None}, {**payload(base, head), "pull": 7}) == {
        "state": "unknown"}
