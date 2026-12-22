"""What may land: the shared red-line classifier over the target's base revision.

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

import fnmatch
import glob
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

import yaml
from nousergon_lib.redline import Finding, RedLinePolicy, classify_git, classify_issue, load_policy
from nousergon_lib.yaml_strict import safe_load_unique
from pydantic import BaseModel, ConfigDict, Field

from praxis.adapters import SHA, checkout_git, follow_update, red_line
from praxis.adapters import policy as authorize
from praxis.github import (
    GitHubError,
    PullState,
    Transport,
    find_pull,
    label_pull,
    merge_when_ready,
    open_check_state,
    open_pull_request,
    pull_state,
    repository_file,
    stop_auto_merge,
    supersede_conflict,
    update_behind,
)
from praxis.issue_spec import RED_LINE_MARK, UNCLASSIFIED_MARK
from praxis.records import Mark


class Unavailable(RuntimeError):
    """What landing must know could not be read."""


DEFAULT_FILE = "redline-policy.yaml"
DEFAULT_POLICY = RedLinePolicy(schema_version=1, guard_code=[DEFAULT_FILE])
PolicyReader = Callable[[str, str], RedLinePolicy]


class Restrictions(BaseModel):
    """The target's exported exact paths and directory prefixes."""
    model_config = ConfigDict(strict=True)
    schema_: Literal["never-merge-sets/1"] = Field(alias="schema")
    authority_bearing_repo: str
    authority_bearing_paths: list[str]
    repo_authority_bearing_paths: dict[str, list[str]]

    def patterns(self, repo: str) -> list[str]:
        exact = self.authority_bearing_paths if repo == self.authority_bearing_repo else []
        return [glob.escape(path) for path in exact] + [
            glob.escape(path) + ("*" if path.endswith("/") else "")
            for path in self.repo_authority_bearing_paths.get(repo, [])
        ]


def target_rules(transport: Transport, repo: str, base: str, *, policy_file: str | None = None,
                 authority_inventory: str | None = None) -> RedLinePolicy:
    """Load policy and auxiliary inputs from the same immutable target commit."""
    if not SHA.fullmatch(base):
        raise ValueError("exact commit required")
    path = policy_file or DEFAULT_FILE
    if PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
        raise ValueError("invalid policy path")
    try:
        try:
            raw = repository_file(transport, repo, path, base)
        except GitHubError as exc:
            if exc.status != 404 or policy_file is not None:
                raise
            # Contents uses 404 for missing paths and inaccessible repositories. Confirm the
            # exact commit is readable before treating a conventional file as absent.
            commit = transport("GET", f"/repos/{repo}/git/commits/{base}", None)
            if not isinstance(commit, dict) or cast(dict[str, object], commit).get("sha") != base:
                raise GitHubError("target commit is unreadable") from None
            found = DEFAULT_POLICY
        else:
            parsed = RedLinePolicy.model_validate(safe_load_unique(raw))
            found = _target_rulesets(transport, repo, base, path, raw, parsed.ruleset_globs)
    except (GitHubError, OSError, ValueError, yaml.YAMLError) as exc:
        raise Unavailable(f"red-line policy unreadable ({type(exc).__name__})") from None
    if authority_inventory is None:
        return found
    try:
        raw_inventory = repository_file(transport, repo, authority_inventory, base)
        restrictions = Restrictions.model_validate_json(raw_inventory)
    except (GitHubError, ValueError) as exc:
        raise Unavailable(f"red-line authority inventory unreadable ({type(exc).__name__})") from None
    return found.model_copy(update={"authority_paths": sorted({
        *found.authority_paths, *restrictions.patterns(repo),
    })})


def _target_rulesets(transport: Transport, repo: str, base: str, path: str, raw: str,
                     patterns: list[str]) -> RedLinePolicy:
    items: list[object] = []
    if patterns:
        answer = transport("GET", f"/repos/{repo}/git/trees/{base}?recursive=1", None)
        tree = cast(dict[str, object], answer) if isinstance(answer, dict) else {}
        rows = tree.get("tree")
        if tree.get("truncated") is not False or not isinstance(rows, list):
            raise GitHubError("target policy tree is unreadable")
        items = cast(list[object], rows)
    parent = PurePosixPath(path).parent
    if any(PurePosixPath(pattern).is_absolute() or ".." in PurePosixPath(pattern).parts
           for pattern in patterns):
        raise ValueError("ruleset globs must stay inside the policy directory")
    # Stage the ruleset inputs for the same loader used by the merge-group classifier.
    with tempfile.TemporaryDirectory() as directory:
        local = Path(directory)
        policy_path = local / path
        policy_path.parent.mkdir(parents=True, exist_ok=True)
        policy_path.write_text(raw, encoding="utf-8")
        for row in items:
            entry = cast(dict[str, object], row) if isinstance(row, dict) else {}
            name = entry.get("path")
            if entry.get("type") != "blob" or not isinstance(name, str):
                continue
            candidate = PurePosixPath(name)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise GitHubError("target policy tree contains an invalid path")
            if not candidate.is_relative_to(parent):
                continue
            relative = str(candidate.relative_to(parent))
            if any(fnmatch.fnmatchcase(relative, pattern)
                   or fnmatch.fnmatchcase(relative, pattern.replace("**/", "")) for pattern in patterns):
                target = local / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(repository_file(transport, repo, name, base), encoding="utf-8")
        return load_policy(policy_path)


def findings(read_policy: PolicyReader, root: Path, repo: str, base: str, head: str) -> list[Finding]:
    """Every finding on each commit of exactly `base..head`, oldest first, including trailers."""
    if not SHA.fullmatch(base) or not SHA.fullmatch(head):
        raise ValueError("exact commit required")
    policy = read_policy(repo, base)
    try:
        commits = subprocess.run(["git", "-C", str(root), "rev-list", "--reverse", f"{base}..{head}"],
                                 check=True, capture_output=True, text=True, timeout=300).stdout
        return [found for sha in commits.split()
                for found in classify_git(root, repo.rsplit("/", 1)[-1], sha, policy)]
    except (OSError, subprocess.SubprocessError) as exc:
        raise Unavailable(f"the range could not be classified ({type(exc).__name__})") from None


def issue_classifier(read_policy: Callable[[str], RedLinePolicy]
                     ) -> Callable[[str, list[str], str, str, list[str]], list[Mark]]:
    """Use the target's base policy for declared paths and issue topics."""
    def marks(repo: str, files: list[str], title: str, body: str, labels: list[str]) -> list[Mark]:
        found = classify_issue(repo.rsplit("/", 1)[-1], files, read_policy(repo),
                               title=title, body=body, labels=labels)
        return [RED_LINE_MARK] if found else []
    return marks


def policy(read_policy: PolicyReader, payload: dict[str, Any], *, root: Path, ready_label: str,
           found_done_gate: object, read_issue: Callable[[str, int], dict[str, Any]]) -> dict[str, Any]:
    """The authority check on an exact head (`adapters.policy`) with the shared classifier. What
    cannot be read refuses the head with its reason."""
    try:
        repo = str(payload["repo"])
        rules = read_policy(repo, payload["base"])

        def classify(checkout: Path, name: str, sha: str) -> str:
            found = classify_git(checkout, name, sha, rules)
            return found[0].text() if found else ""

        first = red_line(root, repo, payload["base"], payload["head"], classify)
    except (OSError, subprocess.SubprocessError) as raw:
        reason = f"the range could not be classified ({type(raw).__name__})"
        return {"head": payload["head"], "allowed": False,
                "red_line": f"red line 3: {reason}", "reason": reason}
    except Unavailable as exc:
        return {"head": payload["head"], "allowed": False,
                "red_line": f"red line 3: {exc}", "reason": str(exc)}
    return dict(authorize(payload, root=root, ready_label=ready_label, found_done_gate=found_done_gate,
                          finding=first,
                          declared_hold=lambda _repo, _now: None, read_issue=read_issue))


def land(read_policy: PolicyReader, transport: Transport, payload: dict[str, Any], *, root: Path,
         message: str) -> dict[str, Any]:
    """Open the reviewed draft's pull request (or find the one a lost answer opened), with its
    `Red-line:` trailer, and enable GitHub's auto-merge once if its required checks allow it. An
    unreadable or unclassified range is a red line. GitHub refusing auto-merge raises through
    the runner's step-failure path."""
    repo, head, target = str(payload["repo"]), str(payload["head"]), str(payload["target"])
    marks: list[str] = payload["specification"].get("marks") or []
    unavailable = ""
    try:
        found = sorted({row.line for row in findings(read_policy, root, repo, payload["base"], head)})
    except Unavailable as exc:
        found, unavailable = [3], str(exc)
    if (RED_LINE_MARK in marks or UNCLASSIFIED_MARK in marks) and not found:
        found = [3]
    title, _, body = message.partition("\n")
    if found:
        body += f"\nRed-line: {', '.join(map(str, found))}"
    complexity = payload["specification"].get("complexity")
    found_pull = find_pull(transport, repo=repo, branch=payload["branch"], base=target)
    if found_pull["state"] == "ambiguous":
        raise GitHubError("the branch's pull requests are ambiguous")
    if found_pull["state"] == "opened":
        pull, url = int(found_pull["pull"]), str(found_pull["url"])
        label_pull(transport, repo, pull, complexity)
    else:
        opened = open_pull_request(transport, repo=repo, head=payload["branch"], base=target,
                                   title=title, body=body.strip(), complexity=complexity)
        pull, url = int(opened["number"]), str(opened["url"])
    read = transport("GET", f"/repos/{repo}/pulls/{pull}", None)
    landing, reason = _landing_state(transport, repo, pull, head, read)
    if landing == "open":
        reason = merge_when_ready(transport, repo=repo, number=pull, sha=head, pull=read)
    return {"repo": repo, "head": head, "target": target, "pull": pull, "url": url, "pending_merge": True,
            "reviewed_red_line": bool(found), "auto_merge": landing == "open",
            "reason": unavailable or reason}


def _landing_state(transport: Transport, repo: str, pull: int, head: str,
                   answer: object) -> tuple[PullState, str]:
    read = cast(dict[str, Any], answer) if isinstance(answer, dict) else {}
    current = pull_state(transport, repo=repo, number=pull, expected_head=head, pull=read)
    reason = ""
    source = read.get("head")
    if isinstance(source, dict) and cast(dict[str, Any], source).get("sha") != head:
        current, reason = "ejected", "pull request no longer matches the recorded head"
    current = supersede_conflict(transport, repo=repo, number=pull, pull=read, state=current, head=head)
    if current == "open":
        current, reason = open_check_state(transport, repo=repo, sha=head, pull=read)
    if current in ("unknown", "checks_red", "ejected") and read.get("state") == "open":
        stop_auto_merge(transport, pull=read)
    return current, reason


def state(transport: Transport, payload: dict[str, Any], *, root: Path) -> dict[str, Any]:
    """Settle a queue route's pull request using its recorded head and GitHub's required checks.
    An own pull request handed to auto-merge (no red line, no adoption) is kept current with its
    base, as on the native route: GitHub's update merge of it is followed once proven in the
    checkout at `root` (`adapters.follow_update`) and returned for the ledger to record, with
    auto-merge handed the followed head; one waiting behind its base is updated before anything is
    decided from its old head's checks."""
    repo, pull, head = str(payload["repo"]), int(payload["pull"]), str(payload["head"])
    read = transport("GET", f"/repos/{repo}/pulls/{pull}", None)
    pulled = cast(dict[str, Any], read) if isinstance(read, dict) else {}
    followed, why = None, ""
    own = not payload.get("reviewed_red_line") and not payload.get("adopt")
    if own and payload.get("auto_merge") is True:
        followed, why = follow_update(transport, checkout_git(root), repo=repo, pull=pull, read=pulled,
                                      head=head)
        head = followed or head
        if update_behind(transport, repo=repo, number=pull, pull=pulled, head=head):
            return {"state": "open", **({"head": followed} if followed else {})}
    current, reason = _landing_state(transport, repo, pull, head, pulled)
    if followed and current == "open":
        # Auto-merge was pinned to the head before the update: re-pin it to the followed head only
        # once that head is graded open. A pull request already merged or closed settles first.
        merge_when_ready(transport, repo=repo, number=pull, sha=head, pull=pulled)
    reason = why or reason
    return {"state": current, **({"reason": reason} if reason else {}),
            **({"head": followed} if followed else {})}
