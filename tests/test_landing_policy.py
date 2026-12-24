import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from adapter_support import FakeGitHub

from praxis.adapters import policy
from praxis.github import RequiredCheck, red_checks, update_behind
from praxis.policy import findings

BASE = "a" * 40
HEAD = "b" * 40


class WaitingGitHub(FakeGitHub):
    """The existing update-branch fake serving the example/app repository."""

    def __call__(self, method: str, path: str, body: dict[str, Any] | None = None) -> object:
        if path.startswith("/repos/example/app/compare/"):
            self.calls.append((method, path, body))
            return self.compares.get(path.rsplit("/compare/", 1)[1], {})
        if method == "PUT" and path == "/repos/example/app/pulls/7/update-branch":
            self.calls.append((method, path, body))
            return {}
        return super().__call__(method, path, body)


def waiting_pull() -> dict[str, Any]:
    return {"state": "open", "draft": False, "mergeable_state": "blocked",
            "head": {"sha": HEAD}, "base": {"ref": "main", "sha": BASE}}


def test_a_required_check_renamed_on_the_base_updates_the_waiting_branch() -> None:
    github = WaitingGitHub(rules=("pytest (py3.12)",), runs=(("pytest", "success"),))
    github.compares[f"{BASE}...{HEAD}"] = {"behind_by": 2}
    assert update_behind(github, repo="example/app", number=7, pull=waiting_pull(), head=HEAD)
    updates = [call for call in github.calls if call[0] == "PUT"]
    assert updates == [("PUT", "/repos/example/app/pulls/7/update-branch", {"expected_head_sha": HEAD})]


@pytest.mark.parametrize("behind", [0, None, "2", True, -1])
def test_a_head_already_containing_its_base_is_not_updated_again(behind: object) -> None:
    github = WaitingGitHub(rules=("pytest (py3.12)",), runs=(("pytest", "success"),))
    github.compares[f"{BASE}...{HEAD}"] = {"behind_by": behind}
    assert not update_behind(github, repo="example/app", number=7, pull=waiting_pull(), head=HEAD)
    assert not [call for call in github.calls if call[0] == "PUT"]


def test_a_failed_required_check_is_not_an_update() -> None:
    github = WaitingGitHub(rules=("pytest (py3.12)",), runs=(("pytest (py3.12)", "failure"),))
    github.compares[f"{BASE}...{HEAD}"] = {"behind_by": 2}
    assert not update_behind(github, repo="example/app", number=7, pull=waiting_pull(), head=HEAD)
    assert not [call for call in github.calls if call[0] == "PUT" or "/compare/" in call[1]]


@pytest.mark.parametrize("state", ["pending", "success", "failure"])
@pytest.mark.parametrize("app_id", [None, 42])
def test_a_required_commit_status_is_not_mistaken_for_a_missing_check(state: str, app_id: int | None) -> None:
    github = WaitingGitHub(rules=("checks",))
    github.compares[f"{BASE}...{HEAD}"] = {"behind_by": 2}

    def transport(method: str, path: str, body: dict[str, Any] | None = None) -> object:
        if "/rules/branches/" in path:
            return [{"type": "required_status_checks", "parameters": {"required_status_checks": [
                {"context": "checks", "integration_id": app_id}]}}]
        if "/statuses?" in path:
            return [{"context": "checks", "state": state,
                     "creator": {"login": "example-ci[bot]", "type": "Bot"}}]
        if path == "/apps/example-ci":
            return {"id": 42}
        return github(method, path, body)

    assert not update_behind(transport, repo="example/app", number=7, pull=waiting_pull(), head=HEAD)
    assert not [call for call in github.calls if call[0] == "PUT" or "/compare/" in call[1]]
    red = red_checks(transport, repo="example/app", sha=HEAD, required={RequiredCheck("checks", app_id)})
    assert red == (["checks"] if state == "failure" else [])


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@pytest.fixture
def checkout(tmp_path: Path) -> tuple[Path, str]:
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Example")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "commit", "--allow-empty", "-qm", "base")
    return tmp_path, git(tmp_path, "rev-parse", "HEAD")


def test_a_red_line_change_is_authorised_and_reported(
    checkout: tuple[Path, str],
) -> None:
    root, base = checkout
    heads: list[str] = []
    for version in ("first", "second", "third"):
        (root / "example.py").write_text(version)
        git(root, "add", "example.py")
        git(root, "commit", "-qm", version)
        heads.append(git(root, "rev-parse", "HEAD"))
    head = heads[-1]
    hold: str | None = None

    def declared_hold(repo: str, now: datetime) -> str | None:
        assert repo == "project" and now.tzinfo is not None
        return hold

    def read_issue(repo: str, issue: int) -> dict[str, object]:
        assert (repo, issue) == ("example/tracker", 1)
        return {"state": "open", "labels": [{"name": "ready:work"}]}

    def check(head: str) -> dict[str, object]:
        return dict(policy({"repo": "example/project", "base": base, "head": head,
                            "tracker_repo": "example/tracker", "tracker_issue": 1},
                           root=root, ready_label="ready:work",
                           finding="review required" if head != base else "",
                           declared_hold=declared_hold, read_issue=read_issue))

    assert check(head) == {"head": head, "allowed": True, "red_line": "review required"}
    hold = "operator hold"
    assert check(head)["allowed"] is False
    hold = None
    assert check(base) == {"head": base, "allowed": False, "red_line": ""}


@pytest.mark.parametrize(("change", "allowed"), [
    ({}, True),
    ({"enabled": False}, False),
    ({"enabled": "true"}, False),
    ({"found": None}, False),
    ({"found": {}}, False),
    ({"found": {"locations": ["a:1"], "excerpts": ["a:1: return 0"], "pulls": [1]}}, True),
    ({"head": "other"}, False),
    ({"held": "operator hold"}, False),
    ({"state": "closed"}, False),
    ({"labels": []}, False),
    ({"labels": [{"name": "ready:work"}, {"name": "gate:approval"}]}, False),
])
def test_found_done_gate_green_allows_only_the_evidenced_current_base_policy_check(
    checkout: tuple[Path, str], change: dict[str, object], allowed: bool,
) -> None:
    root, base = checkout
    git(root, "commit", "--allow-empty", "-qm", "same tree")
    head = git(root, "rev-parse", "HEAD") if "head" in change else base
    found = {"locations": ["example.py:1"], "excerpts": ["example.py:1: return 0"], "commits": [base]}
    assert policy(
        {"repo": "example/project", "base": base, "head": head, "tracker_repo": "example/tracker",
         "tracker_issue": 1, "found_done": change.get("found", found)},
        root=root, ready_label="ready:work", found_done_gate=change.get("enabled", True),
        finding="",
        declared_hold=lambda repo, now: str(change["held"]) if "held" in change else None,
        read_issue=lambda repo, issue: {"state": change.get("state", "OPEN"),
                                        "labels": change.get("labels", [{"name": "ready:work"}])},
    )["allowed"] is allowed


@pytest.mark.parametrize(("base", "head"), [(BASE, "HEAD"), (None, BASE), (BASE.upper(), BASE)])
def test_red_line_requires_exact_commits_before_running_git(
    tmp_path: Path, base: object, head: object,
) -> None:
    with pytest.raises(ValueError, match="exact commit required"):
        findings(lambda repo, sha: pytest.fail("policy read for an invalid range"), tmp_path,
                 "example/project", str(base), str(head))
