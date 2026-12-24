import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from praxis import github
from praxis.adapters import policy
from praxis.policy import findings

BASE = "a" * 40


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


def _waiting(behind_by: int, *, context: str = "pytest (py3.12)",
             conclusion: str | None = None) -> tuple[list[tuple[str, str]], github.Transport]:
    """The fake transport the `update_behind` tests use: a blocked pull request whose base requires
    `context`, whose head carries a check run for it only when `conclusion` names one, and whose
    base...head compare reports `behind_by`."""
    calls: list[tuple[str, str]] = []

    def transport(method: str, path: str, body: dict[str, object] | None = None) -> object:
        calls.append((method, path))
        if path.startswith("/repos/example/app/rules/branches/"):
            return [{"type": "required_status_checks",
                     "parameters": {"required_status_checks": [{"context": context,
                                                                "integration_id": None}]}}]
        if path.startswith("/repos/example/app/commits/") and "/check-runs" in path:
            runs = [] if conclusion is None else [
                {"name": context, "status": "completed", "conclusion": conclusion, "app": None}]
            return {"check_runs": runs}
        if path.startswith("/repos/example/app/commits/") and path.endswith("/statuses"):
            return []
        if path.startswith("/repos/example/app/compare/"):
            return {"status": "diverged", "behind_by": behind_by, "ahead_by": 1}
        if path.startswith("/repos/example/app/pulls/7/update-branch"):
            return {}
        raise AssertionError(f"unexpected call: {method} {path}")

    return calls, transport


def _blocked(head: str) -> dict[str, object]:
    return {"number": 7, "state": "open", "draft": False, "mergeable": True,
            "mergeable_state": "blocked", "head": {"sha": head},
            "base": {"ref": "main", "sha": BASE}}


def test_a_required_check_renamed_on_the_base_updates_the_waiting_branch() -> None:
    head = "b" * 40
    calls, transport = _waiting(2)
    assert github.update_behind(transport, repo="example/app", number=7, pull=_blocked(head),
                                head=head) is True
    assert ("PUT", "/repos/example/app/pulls/7/update-branch") in calls


def test_a_head_already_containing_its_base_is_not_updated_again() -> None:
    head = "b" * 40
    calls, transport = _waiting(0)
    assert github.update_behind(transport, repo="example/app", number=7, pull=_blocked(head),
                                head=head) is False
    assert ("PUT", "/repos/example/app/pulls/7/update-branch") not in calls


def test_a_failed_required_check_is_not_an_update() -> None:
    head = "b" * 40
    calls, transport = _waiting(2, conclusion="failure")
    assert github.update_behind(transport, repo="example/app", number=7, pull=_blocked(head),
                                head=head) is False
    assert ("PUT", "/repos/example/app/pulls/7/update-branch") not in calls


@pytest.mark.parametrize(("base", "head"), [(BASE, "HEAD"), (None, BASE), (BASE.upper(), BASE)])
def test_red_line_requires_exact_commits_before_running_git(
    tmp_path: Path, base: object, head: object,
) -> None:
    with pytest.raises(ValueError, match="exact commit required"):
        findings(lambda repo, sha: pytest.fail("policy read for an invalid range"), tmp_path,
                 "example/project", str(base), str(head))
