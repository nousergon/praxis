import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from praxis.adapters import policy, red_line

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
    first, second, head = heads
    inspected: list[str] = []
    hold: str | None = None

    def classify(path: Path, repo: str, sha: str) -> str:
        assert (path, repo) == (root, "project")
        inspected.append(sha)
        return "review required" if sha != first else ""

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
                           finding=red_line(root, "example/project", base, head, classify),
                           declared_hold=declared_hold, read_issue=read_issue))

    assert check(head) == {"head": head, "allowed": True, "red_line": "review required"}
    assert inspected == [first, second]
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
        red_line(tmp_path, "example/project", base, head,
                 lambda root, repo, sha: pytest.fail("invalid head was classified"))
