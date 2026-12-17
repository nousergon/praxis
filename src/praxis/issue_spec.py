"""Parse issue specifications and resolve their target repositories."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from praxis.records import COMPLEXITIES as COMPLEXITIES
from praxis.records import Complexity, Issue, Visibility

SPEC_BODY_CHARS = 20_000
ISSUE_CONTEXT = "Issue context:\n"

# Only headings outside fences delimit issue sections.
FENCE = re.compile(
    r"^[ \t]*(?P<fence>`{3,}|~{3,})[^\n]*\n(?P<code>.*?)(?:^[ \t]*(?P=fence)[ \t]*$|\Z)",
    re.M | re.S,
)
ISSUE_HEADING = re.compile(
    r"^(?:##[ \t]+(?P<heading>[^\n]+)|\*\*(?P<label>[^*\n]+?)\*\*:?[ \t]*)", re.M,
)
ISSUE_COMMENT = re.compile(r"<!--.*?(?:-->|\Z)", re.S)

GENERATED_FILE = re.compile(r"(?:^|/)\.basedpyright/baseline\.json$")
GENERATED_NOTE = (
    "`.basedpyright/baseline.json` is generated: do not edit it. Fix the typing in the listed files."
)

# A path or glob has a directory component, a known file extension, or a leading dot.
PATH_LIKE = re.compile(
    r"(?=[\w.*/-]*(?:/|\.(?:py|pyi|md|json|jsonl|ya?ml|toml|sh|txt|ts|tsx|js|mjs|sql|cfg|ini|"
    r"lock|html|css|csv|tf|hcl|j2|service|timer|conf)$)|\.)[\w.*-]+(?:/[\w.*-]*)*",
)
LEADING_PATH = re.compile(r"^\s*(?:[-*+]|\d+[.)])?\s*`?([^`\s:]+)`?")

REPO_NAME = r"([a-z0-9](?:[a-z0-9._-]*[a-z0-9])?)(?![\w/-])"
REPO_LINES = (
    r"^[ \t]*(?:[-*][ \t]+)?(?:\*\*)?Repo(?:\*\*)?:(?:\*\*)?[ \t]*",
    r"^#{1,6}[ \t]*Repo[ \t]*\n\s*",
)
BLOCKED_BY = re.compile(r"^[ \t]*Blocked[- ]by:?[ \t]*(.+)$", re.I | re.M)

# Issues marked as current failures are claimed first.
BROKEN_NOW = "broken-now"

# Lanes can decline restricted items, items awaiting classification, or items too large for their tools.
RED_LINE_MARK = "red_line"
UNCLASSIFIED_MARK = "unclassified"
OVER_TOOL_CAP_MARK = "over_tool_cap"


def _entries(text: str) -> str:
    """Treat each nonblank line in a fenced Files or Checks entry like inline code."""
    return FENCE.sub(
        lambda match: "\n".join(f"`{line.strip()}`" for line in match["code"].splitlines() if line.strip()),
        text,
    )


def specification(
    body: str,
    number: int,
    *,
    tracker_key: str,
    target: str,
    complexity: Complexity = "low",
    default_checks: list[str] | None = None,
    visibility: Visibility = "private",
) -> Issue:
    """Read prepared sections and validate the ledger item.

    Preserve surrounding prose in acceptance so it travels with the issue. The operator supplies
    fallback checks when an issue omits them and sets visibility for the issue text.
    """
    body = ISSUE_COMMENT.sub("", body.replace("\r\n", "\n"))
    masked = FENCE.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), body)
    headings = list(ISSUE_HEADING.finditer(masked))
    context = [body[:headings[0].start()] if headings else body]
    prepared: dict[str, str] = {}
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
        name = (heading["heading"] or heading["label"]).strip().removesuffix(":")
        if name in ("Files", "Checks", "Acceptance"):
            prepared.setdefault(name, body[heading.end():end].strip())
        elif name.startswith("Prepared by Codex ") and heading["heading"]:
            context.append(body[heading.end():end])
        else:
            context.append(body[heading.start():end])

    declared = prepared.get("Acceptance", "")[:SPEC_BODY_CHARS].rstrip()
    available = SPEC_BODY_CHARS - len(declared) - (len(ISSUE_CONTEXT) if declared else 0)
    prose = "".join(context).strip()[:max(0, available)].rstrip()
    if declared:
        acceptance = [declared]
        if prose:
            acceptance.append(ISSUE_CONTEXT + prose)
    else:
        acceptance = [prose or ("Satisfy the issue's declared checks." if prepared else "")]

    files = file_paths(_entries(prepared.get("Files", "")))
    editable = [path for path in files if not GENERATED_FILE.search(path)]
    if len(editable) != len(files):
        acceptance.append(GENERATED_NOTE)
    checks = re.findall(r"`([^`]+)`", _entries(prepared.get("Checks", ""))) or list(default_checks or [])
    return Issue(
        repo=tracker_key,
        issue=number,
        target_repo=target,
        visibility=visibility,
        complexity=complexity,
        files=editable,
        checks=checks,
        acceptance=acceptance,
    ).validate()


def file_paths(text: str) -> list[str]:
    """Read a Files line's leading path, then any other backticked paths."""
    found: list[str] = []
    for line in text.splitlines():
        lead = LEADING_PATH.match(line)
        tokens = ([lead[1]] if lead else []) + re.findall(r"`([^`]+)`", line)
        root_file = re.fullmatch(r"\s*(?:[-*+]\s+)?`([\w-]+)`\s*", line)
        found += [root_file[1]] if root_file else [token for token in tokens if PATH_LIKE.fullmatch(token)]
    return list(dict.fromkeys(found))


def repo_lines(body: str, *, repo_org: str) -> set[str]:
    """Read short repository names from standalone Repo lines and Repo headings."""
    name = r"[`*]*(?:" + re.escape(repo_org) + r"/)?" + REPO_NAME
    return {
        repo.lower()
        for prefix in REPO_LINES
        for repo in re.findall(prefix + name, body, re.I | re.M)
    }


def blockers(body: str, *, tracker_key: str) -> set[int]:
    """Read local issue numbers from Blocked-by lines."""
    reference = re.compile(r"(?:^|[\s,(])(?:#|" + re.escape(tracker_key) + r"-I)([0-9]{1,7})\b")
    return {int(number) for line in BLOCKED_BY.findall(body) for number in reference.findall(" " + line)}


def located(files: list[str], pool: list[str], exists: Callable[[str, str], bool]) -> list[str]:
    """Return repositories tied for the most matching files, if any files match."""
    hits = {name: sum(exists(name, path) for path in files) for name in pool}
    best = max(hits.values(), default=0)
    return [name for name, count in hits.items() if best and count == best]


def target_of(
    body: str,
    files: list[str],
    own: str,
    targets: dict[str, str],
    exists: Callable[[str, str], bool],
    *,
    repo_org: str,
) -> str:
    """Return the target's short name or a reason the target could not be resolved.

    One named repository takes precedence. Otherwise match files among the named repositories, or
    among all routes when none are named. The issue's own repository wins a tie it is part of.
    """
    named = sorted(repo_lines(body, repo_org=repo_org))
    if len(named) == 1:
        return named[0]
    found = located(files, named or sorted(targets), exists)
    if len(found) == 1 or (found and own in found):
        return found[0] if len(found) == 1 else own
    if named:
        return "several Repo lines"
    if found:
        return "Repo ambiguous from Files"
    # Declared files found nowhere may be new files for the issue's own repository.
    return own if own in targets and files else "no Repo line"


def holds(root: Path, path: str) -> bool:
    """Whether a checkout contains a match for the repository-relative path or glob."""
    pattern = path.strip("/")
    if not pattern or ".." in pattern.split("/"):
        return False
    try:
        return any(root.glob(pattern))
    except (ValueError, NotImplementedError, OSError):
        return False
