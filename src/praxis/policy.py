"""What may land: the shared red-line classifier over the target's base revision, and the one
rule that decides whether a pull request is handed to GitHub's merge (`landing_red_lines`).

Classification is `nousergon_lib.redline` (the classifier the fleet's merge queues run). Its result
routes red-line work away from lanes that decline it and writes the pull request's `Red-line:`
trailer. An unreadable policy or diff fails closed: a refusal with its reason at the policy step, a
red line at landing.

Praxis hands a pull request to GitHub's merge (auto-merge, and through it any merge queue) only when
`landing_red_lines` finds none, on every route. A red-line pull request is opened with its trailer
and left open for a person: no target repository is assumed to run a red-line check of its own, so
Praxis never arms one, and holds one it finds handed to GitHub's merge at the next state pass
(`github.hold`: auto-merge off and out of the merge queue, both confirmed by GitHub).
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

from praxis.github import (
    GitHubError,
    PullState,
    Transport,
    ask_person,
    find_pull,
    held_merged,
    hold,
    label_pull,
    merge_when_ready,
    open_check_state,
    open_pull_request,
    pull_state,
    release,
    repository_file,
    supersede_conflict,
    update_behind,
)
from praxis.issue_spec import RED_LINE_MARK, UNCLASSIFIED_MARK
from praxis.records import SHA, Mark, pull_body


class Unavailable(RuntimeError):
    """What landing must know could not be read."""


#: The item marks that are a red line before any diff exists: a classified red line, and an item
#: intake could not classify.
RED_LINE_MARKS: tuple[str, ...] = (RED_LINE_MARK, UNCLASSIFIED_MARK)
#: What an unreadable or unclassified range counts as.
UNCLASSIFIED_LINE = 3


def red_line_marked(marks: object) -> bool:
    """Pure. Whether an item's marks already name a red line. Marks that are not a list (an item
    intake never classified) name one."""
    if not isinstance(marks, (list, tuple)):
        return True
    return not set(RED_LINE_MARKS).isdisjoint(m for m in cast(list[object], marks) if isinstance(m, str))


def landing_red_lines(marks: object, found: object) -> list[int]:
    """Pure. THE rule for handing a pull request to GitHub's merge, on every route: the red lines its
    landing records, empty only when neither the item's `marks` nor `found`, the red-line lines the
    shared classifier found on the exact reviewed range, name one. `found` that is not a list of
    line numbers (an unreadable or unclassified range, or a landing recorded without one) is red
    line 3. Praxis arms GitHub's merge only for an empty answer, and disarms any other."""
    if not isinstance(found, list) or not all(type(line) is int and line > 0
                                              for line in cast(list[object], found)):
        return [UNCLASSIFIED_LINE]
    lines = sorted(set(cast(list[int], found)))
    return lines or ([UNCLASSIFIED_LINE] if red_line_marked(marks) else [])


def hands_merge(receipt: dict[str, object]) -> bool:
    """Pure. Whether Praxis hands a landing's pull request to GitHub's merge, read from the receipt
    the ledger recorded: it asks to merge and records no red line (`landing_red_lines`). The state
    step hands such a pull request on every open pass, by auto-merge, the merge queue or an async
    merge GitHub may still be running with neither showing, so its row is never withdrawn
    `tracker_closed`. Any other receipt is held (`github.hold`), never armed by Praxis."""
    return receipt.get("auto_merge") is True and not landing_red_lines((), receipt.get("red_lines"))


def trailer(lines: list[int]) -> str:
    """The pull request's `Red-line:` trailer for a landing's `landing_red_lines`, or ""."""
    return f"Red-line: {', '.join(map(str, lines))}" if lines else ""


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
    """The authority check on an exact head (`adapters.policy`) with the shared classifier, and the
    red-line lines found on its exact range (`red_lines`, what `landing_red_lines` reads). What
    cannot be read refuses the head with its reason, and is red line 3."""
    from praxis.adapters import policy as authorize
    try:
        found = findings(read_policy, root, str(payload["repo"]), payload["base"], payload["head"])
    except Unavailable as exc:
        return {"head": payload["head"], "allowed": False, "red_line": f"red line 3: {exc}",
                "red_lines": [UNCLASSIFIED_LINE], "reason": str(exc)}
    first = found[0].text() if found else ""
    return {**authorize(payload, root=root, ready_label=ready_label, found_done_gate=found_done_gate,
                        finding=first, declared_hold=lambda _repo, _now: None, read_issue=read_issue),
            "red_lines": sorted({row.line for row in found})}


def land(read_policy: PolicyReader, transport: Transport, payload: dict[str, Any], *, root: Path,
         message: str, own: str, ask_label: str | None = None) -> dict[str, Any]:
    """Open the reviewed draft's pull request (or find the one a lost answer opened), with its
    `Red-line:` trailer, and hand it to GitHub's auto-merge once only when `landing_red_lines`
    finds none and its required checks allow it; a red line is left open for a person, disarmed if
    found armed (`github.hold`, undoing only what Praxis's own login `own` did). GitHub refusing
    auto-merge raises through the runner's step-failure path."""
    repo, head, target = str(payload["repo"]), str(payload["head"]), str(payload["target"])
    unavailable, found = "", None
    try:
        found = [row.line for row in findings(read_policy, root, repo, payload["base"], head)]
    except Unavailable as exc:
        unavailable = str(exc)
    lines = landing_red_lines(payload["specification"].get("marks"), found)
    title, _, body = message.partition("\n")
    if lines:
        body += "\n" + trailer(lines)
    complexity = payload["specification"].get("complexity")
    found_pull = find_pull(transport, repo=repo, branch=payload["branch"], base=target)
    if found_pull["state"] == "ambiguous":
        raise GitHubError("the branch's pull requests are ambiguous")
    if found_pull["state"] == "opened":
        pull, url = int(found_pull["pull"]), str(found_pull["url"])
        label_pull(transport, repo, pull, complexity)
    else:
        try:
            body = pull_body(body.strip(), payload.get("rubric"))
        except ValueError as exc:
            return {"head": head, "landed": False, "pushed": False, "target": target, "reason": str(exc)}
        opened = open_pull_request(transport, repo=repo, head=payload["branch"], base=target,
                                   title=title, body=body, complexity=complexity)
        pull, url = int(opened["number"]), str(opened["url"])
    if lines:
        ask_person(transport, repo, pull, ask_label)
    read = transport("GET", f"/repos/{repo}/pulls/{pull}", None)
    pulled = cast(dict[str, Any], read) if isinstance(read, dict) else {}
    held = _held(transport, repo, pull, pulled, own) if lines and pulled.get("state") == "open" else None
    if held is not None and held["state"] != "open":
        # A pull request a lost answer opened, which GitHub merged while Praxis held it: the
        # landing fails, and the uncertain landing is parked for a person (`resolve_landings`).
        raise GitHubError("a red line merged while Praxis held it")
    landing, reason = _landing_state(transport, repo, pull, head, pulled, own=own, held=bool(lines))
    armed = landing == "open" and not lines
    if armed:
        reason = merge_when_ready(transport, repo=repo, number=pull, sha=head, pull=pulled)
    return {"repo": repo, "head": head, "target": target, "pull": pull, "url": url, "pending_merge": True,
            "red_lines": lines, "auto_merge": armed, "reason": unavailable or reason}


def _held(transport: Transport, repo: str, pull: int, read: dict[str, Any],
          own: str) -> dict[str, Any] | None:
    """`github.hold` on an open pull request as read in `read`. When held (None), `read` is updated
    to the hold's confirmed result (auto-merge off); otherwise the hold's answer: a person's
    handoff, or GitHub's merge while it was being held (`github.held_merged`)."""
    answer = hold(transport, repo=repo, number=pull, pull=read, own=own)
    if answer is None:
        read["auto_merge"] = None
    return answer


def _landing_state(transport: Transport, repo: str, pull: int, head: str,
                   answer: object, *, own: str, held: bool = False) -> tuple[PullState, str]:
    read = cast(dict[str, Any], answer) if isinstance(answer, dict) else {}
    current = pull_state(transport, repo=repo, number=pull, expected_head=head, pull=read, held=held)
    reason = ""
    source = read.get("head")
    if isinstance(source, dict) and cast(dict[str, Any], source).get("sha") != head:
        current, reason = "ejected", "pull request no longer matches the recorded head"
    current = supersede_conflict(transport, repo=repo, number=pull, pull=read, state=current, head=head,
                                 own=own)
    if current == "open":
        current, reason = open_check_state(transport, repo=repo, sha=head, pull=read)
    if current in ("unknown", "checks_red", "ejected") and read.get("state") == "open":
        # Praxis's own auto-merge only: a person's on a red check is theirs (`github.release`).
        release(transport, repo=repo, number=pull, pull=read, own=own, queue=False)
    return current, reason


def state(transport: Transport, payload: dict[str, Any], *, root: Path, own: str) -> dict[str, Any]:
    """Settle a queue route's pull request using its recorded head and GitHub's required checks.
    One whose receipt is not handed to GitHub's merge (`landing_red_lines` names a red line, or
    the receipt records none, as a recovered or older landing) is disarmed if found armed and
    never re-armed; a person's handoff of it is left, and a merge of it is settled by who merged it
    (`github.held_merged`, against Praxis's own login `own`). An own pull request handed to
    auto-merge is kept current with its base, as on the native route: GitHub's update merge of it
    is followed once proven in the checkout at `root` (`adapters.follow_update`) and returned for
    the ledger to record, with auto-merge handed the followed head; one waiting behind its base is
    updated before anything is decided from its old head's checks."""
    from praxis.adapters import checkout_git, follow_update, followed_to
    repo, pull, head = str(payload["repo"]), int(payload["pull"]), str(payload["head"])
    read = transport("GET", f"/repos/{repo}/pulls/{pull}", None)
    pulled = cast(dict[str, Any], read) if isinstance(read, dict) else {}
    handed = payload.get("auto_merge") is True and not landing_red_lines((), payload.get("red_lines"))
    if not handed and pulled.get("state") == "open":
        answer = _held(transport, repo, pull, pulled, own)
        if answer is not None:
            return answer
    followed, why = None, ""
    if handed and not payload.get("adopt"):
        followed, why = follow_update(transport, checkout_git(root), repo=repo, pull=pull, read=pulled,
                                      head=head)
        head = followed or head
        if update_behind(transport, repo=repo, number=pull, pull=pulled, head=head,
                         updated=followed is not None or followed_to(payload, head)):
            return {"state": "open", **({"head": followed} if followed else {})}
    current, reason = _landing_state(transport, repo, pull, head, pulled, own=own, held=not handed)
    if current == "merged" and not handed:
        return held_merged(pulled, own)
    if followed and current == "open":
        # Auto-merge was pinned to the head before the update: re-pin it to the followed head only
        # once that head is graded open. A pull request already merged or closed settles first.
        merge_when_ready(transport, repo=repo, number=pull, sha=head, pull=pulled)
    reason = why or reason
    return {"state": current, **({"reason": reason} if reason else {}),
            **({"head": followed} if followed else {})}
