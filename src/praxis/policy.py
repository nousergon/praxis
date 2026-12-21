"""What may land: the shared red-line classifier over the operator's red-line policy file.

Classification is `nousergon_lib.redline` (the classifier the fleet's merge queues run). Its result
routes red-line work away from lanes that decline it and writes the pull request's `Red-line:`
trailer; it never merges anything. An unreadable policy or diff fails closed: a refusal with its
reason at the policy step, a red line at landing.

A queue route (`Route.queue`) opens its pull request here and enables GitHub's auto-merge once.
GitHub merges it when the target branch's rules pass; the merge queue's own required checks hold a
red line until it is approved at its exact head, and take a pull request out of the queue when a
check fails or its head moves.
"""
from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from nousergon_lib.redline import Finding, RedLinePolicy, classify_git, classify_issue, load_policy

from praxis.adapters import SHA
from praxis.adapters import policy as authorize
from praxis.github import GitHubError, Transport, find_pull, merge_when_ready, open_pull_request, pull_state
from praxis.issue_spec import RED_LINE_MARK, UNCLASSIFIED_MARK
from praxis.records import Mark


class Unavailable(RuntimeError):
    """What landing must know could not be read."""


def rules(redline_policy: Path) -> RedLinePolicy:
    """The red-line policy file, or `Unavailable`."""
    try:
        return load_policy(redline_policy)
    except (OSError, ValueError) as exc:  # yaml.YAMLError and ValidationError are ValueErrors
        raise Unavailable(f"red-line policy unreadable ({type(exc).__name__})") from None


def findings(redline_policy: Path, root: Path, repo: str, base: str, head: str) -> list[Finding]:
    """Every red-line finding on each commit of exactly `base..head`, oldest first, each graded
    with its own `Red-line:` trailers (`nousergon_lib.redline.classify_git`)."""
    if not SHA.fullmatch(base) or not SHA.fullmatch(head):
        raise ValueError("exact commit required")
    policy = rules(redline_policy)
    try:
        commits = subprocess.run(["git", "-C", str(root), "rev-list", "--reverse", f"{base}..{head}"],
                                 check=True, capture_output=True, text=True, timeout=300).stdout
        return [found for sha in commits.split()
                for found in classify_git(root, repo.rsplit("/", 1)[-1], sha, policy)]
    except (OSError, subprocess.SubprocessError) as exc:
        raise Unavailable(f"the range could not be classified ({type(exc).__name__})") from None


def issue_classifier(redline_policy: Path) -> Callable[[str, list[str], str, str, list[str]], list[Mark]]:
    """Intake's red-line reading of an issue before it is drafted (`intake.Classifier`): the same
    policy file as landing, over the issue's declared files, labels and text
    (`nousergon_lib.redline.classify_issue`). Raises `Unavailable` when the file cannot be read."""
    found = rules(redline_policy)

    def marks(repo: str, files: list[str], title: str, body: str, labels: list[str]) -> list[Mark]:
        return [RED_LINE_MARK] if classify_issue(repo.rsplit("/", 1)[-1], files, found, title=title,
                                                 body=body, labels=labels) else []
    return marks


def policy(redline_policy: Path, payload: dict[str, Any], *, root: Path, ready_label: str,
           found_done_gate: object, read_issue: Callable[[str, int], dict[str, Any]]) -> dict[str, Any]:
    """The authority check on an exact head (`adapters.policy`) with the shared classifier. What
    cannot be read refuses the head with its reason."""
    try:
        first = findings(redline_policy, root, str(payload["repo"]), payload["base"], payload["head"])[:1]
    except Unavailable as exc:
        return {"head": payload["head"], "allowed": False, "red_line": "", "reason": str(exc)}
    return dict(authorize(payload, root=root, ready_label=ready_label, found_done_gate=found_done_gate,
                          classify=lambda _root, _repo, _sha: first[0].text() if first else "",
                          declared_hold=lambda _repo, _now: None, read_issue=read_issue))


def land(redline_policy: Path, transport: Transport, payload: dict[str, Any], *, root: Path,
         message: str) -> dict[str, Any]:
    """Open the reviewed draft's pull request (or find the one a lost answer opened), with its
    `Red-line:` trailer, and enable GitHub's auto-merge on it once (`github.merge_when_ready`). An
    unreadable or unclassified range is a red line (fail closed). GitHub refusing auto-merge raises,
    so the step fails through the runner's step-failure path."""
    repo, head, target = str(payload["repo"]), str(payload["head"]), str(payload["target"])
    marks: list[str] = payload["specification"].get("marks") or []
    try:
        found = sorted({row.line for row in findings(redline_policy, root, repo, payload["base"], head)})
    except Unavailable:
        found = [3]
    if (RED_LINE_MARK in marks or UNCLASSIFIED_MARK in marks) and not found:
        found = [3]
    title, _, body = message.partition("\n")
    if found:
        body += f"\nRed-line: {', '.join(map(str, found))}"
    found_pull = find_pull(transport, repo=repo, branch=payload["branch"], base=target)
    if found_pull["state"] == "ambiguous":
        raise GitHubError("the branch's pull requests are ambiguous")
    if found_pull["state"] == "opened":
        pull, url = int(found_pull["pull"]), str(found_pull["url"])
    else:
        opened = open_pull_request(transport, repo=repo, head=payload["branch"], base=target,
                                   title=title, body=body.strip())
        pull, url = int(opened["number"]), str(opened["url"])
    read = transport("GET", f"/repos/{repo}/pulls/{pull}", None)
    status = merge_when_ready(transport, repo=repo, number=pull, sha=head, pull=read)
    return {"repo": repo, "head": head, "target": target, "pull": pull, "url": url, "pending_merge": True,
            "reviewed_red_line": bool(found), "auto_merge": True, "reason": status}


def state(transport: Transport, payload: dict[str, Any]) -> dict[str, Any]:
    """GitHub's state for a queue route's pull request at its recorded head (`github.pull_state`);
    a head that moved is ejected."""
    repo, pull, head = str(payload["repo"]), int(payload["pull"]), str(payload["head"])
    read: object = transport("GET", f"/repos/{repo}/pulls/{pull}", None)
    answer = pull_state(transport, repo=repo, number=pull, expected_head=head, pull=read)
    source: object = cast(dict[str, Any], read).get("head") if isinstance(read, dict) else None
    if isinstance(source, dict) and cast(dict[str, Any], source).get("sha") != head:
        return {"state": "ejected", "reason": "pull request no longer matches the recorded head"}
    return {"state": answer}
