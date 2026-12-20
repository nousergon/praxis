"""Parse issue specifications and resolve their target repositories."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import cast

from markdown_it import MarkdownIt

from praxis.records import KEY, Complexity, Issue, Visibility

SPEC_BODY_CHARS = 20_000
ISSUE_CONTEXT = "Issue context:\n"

# GitHub renders issue bodies as GitHub Flavored Markdown: CommonMark plus tables, among other
# extensions that do not change where a block starts.
MARKDOWN = MarkdownIt("commonmark").enable("table")
SECTIONS = ("Files", "Checks", "Acceptance")
CODE = ("fence", "code_block")
ISSUE_COMMENT = re.compile(r"<!--.*?(?:-->|\Z)", re.S)
# The source text of a bold label at the start of a line, its colon, and the spaces after it.
LABEL = re.compile(r"[ \t]*\*\*[^*\n]+?\*\*:?[ \t]*")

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

# Lanes can decline restricted items, items awaiting classification, or items too large for their tools.
RED_LINE_MARK = "red_line"


def asks_merge(specification: Mapping[str, object]) -> bool:
    """Whether a landing asks GitHub to merge its pull request: every one but a red line, whose
    pull request stays open for a person."""
    marks = specification.get("marks")
    listed: list[object] = list(cast(list[object], marks)) if isinstance(marks, list) else []
    return RED_LINE_MARK not in listed


UNCLASSIFIED_MARK = "unclassified"
OVER_TOOL_CAP_MARK = "over_tool_cap"

# Not `praxis-refile:`: the earlier filer wrote that prefix with a content digest of the same shape
# into issues still open, which name no stored record and are read from their bodies.
REFILE_PREFIX = "<!-- praxis-replacement:"
REFILE_MARKER = re.compile(rf"(?m)^{REFILE_PREFIX}[1-9][0-9]*:({KEY.pattern}) -->[ \t]*\r?$")


def refile_marker(original: int, key: str) -> str:
    """The standalone GitHub issue marker for a filed replacement."""
    return f"{REFILE_PREFIX}{original}:{key} -->"


def refile_reference(body: str) -> re.Match[str] | None:
    """A single well-formed marker, shared by retry lookup and ordinary intake."""
    return REFILE_MARKER.search(body) if body.count(REFILE_PREFIX) == 1 else None


def _headings(body: str) -> Iterator[tuple[int, int, str, bool]]:
    """Yield each top-level section heading as GitHub renders it: its start, where its content
    starts, its name, and whether it is a level-two heading rather than a bold label.

    A bold label opens a line of a top-level paragraph, as `**Files:**` or `**Files**:`; the rest of
    that line is the section's content.
    """
    lines = body.split("\n")
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)
    tokens = MARKDOWN.parse(body)
    for index, token in enumerate(tokens):
        if token.level or token.map is None or token.type not in ("heading_open", "paragraph_open"):
            continue
        first, last = token.map
        inline = tokens[index + 1]
        if token.type == "heading_open":
            if token.tag == "h2":
                yield starts[first], starts[last], inline.content.strip(), True
            continue
        line, children = first, [child for child in inline.children or [] if child.content or
                                  child.type != "text"]
        for at, child in enumerate(children):
            if child.type in ("softbreak", "hardbreak"):
                line += 1
            elif (child.type == "strong_open" and child.markup == "**"
                  and (at == 0 or children[at - 1].type in ("softbreak", "hardbreak"))
                  and [c.type for c in children[at + 1:at + 3]] == ["text", "strong_close"]
                  and (label := LABEL.match(lines[line]))):
                yield starts[line], starts[line] + label.end(), children[at + 1].content.strip(), False


def _entries(text: str) -> str:
    """Treat each nonblank line of a code block in a Files or Checks entry like inline code."""
    lines = text.split("\n")
    for token in reversed(MARKDOWN.parse(text)):
        if token.type in CODE and token.map:
            lines[token.map[0]:token.map[1]] = [
                f"`{line.strip()}`" for line in token.content.splitlines() if line.strip()
            ]
    return "\n".join(lines)


def _sections(body: str, preparer_heading: str | None = None) -> tuple[dict[str, str], list[str]]:
    """Split a body into its prepared sections and the surrounding prose, in order."""
    # CommonMark line endings, so that block line numbers index these lines.
    body = ISSUE_COMMENT.sub("", body.replace("\r\n", "\n").replace("\r", "\n"))
    headings = list(_headings(body))
    context = [body[:headings[0][0]] if headings else body]
    prepared: dict[str, str] = {}
    for index, (start, content, title, is_heading) in enumerate(headings):
        end = headings[index + 1][0] if index + 1 < len(headings) else len(body)
        name = title.removesuffix(":")
        if name in SECTIONS:
            prepared.setdefault(name, body[content:end].strip())
        elif preparer_heading and is_heading and name.startswith(preparer_heading):
            context.append(body[content:end])
        else:
            context.append(body[start:end])
    return prepared, context


def declared_files(body: str) -> list[str]:
    """The paths a body's Files section declares, read as `specification` reads them, without
    validating the rest of the issue."""
    return file_paths(_entries(_sections(body)[0].get("Files", "")))


def specification(
    body: str,
    number: int,
    *,
    tracker_key: str,
    target: str,
    complexity: Complexity = "low",
    default_checks: list[str] | None = None,
    visibility: Visibility = "private",
    preparer_heading: str | None = None,
    generated_files: Mapping[str, str] | None = None,
    record_defaults: bool = False,
) -> Issue:
    """Read prepared sections and validate the ledger item.

    Preserve surrounding prose in acceptance so it travels with the issue. The operator supplies
    fallback checks when an issue omits them and sets visibility for the issue text. A `##` heading
    that starts with `preparer_heading` is dropped from that prose and its text kept.
    `generated_files` maps repository-relative path patterns of generated files to the note a
    drafter reads instead of editing them. With `record_defaults`, include the check and
    acceptance defaults applied while parsing.
    """
    if REFILE_PREFIX in body:
        marker = refile_reference(body)
        # A damaged or ambiguous marker still identifies a refile and must fail closed at admission.
        return Issue.from_refile(tracker_key, number, marker[1] if marker else "")
    prepared, context = _sections(body, preparer_heading)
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
    patterns = generated_files or {}
    generated = {
        path: [note for pattern, note in patterns.items() if PurePosixPath(path).match(pattern)]
        for path in files
    }
    editable = [path for path in files if not generated[path]]
    acceptance += dict.fromkeys(note for notes in generated.values() for note in notes)
    checks = re.findall(r"`([^`]+)`", _entries(prepared.get("Checks", "")))
    defaults: list[str] = []
    if record_defaults:
        if not checks and default_checks:
            defaults.append("default gate used")
        if not declared:
            defaults.append("acceptance is the issue text")
    return Issue(
        repo=tracker_key,
        issue=number,
        target_repo=target,
        visibility=visibility,
        complexity=complexity,
        files=editable,
        checks=checks or list(default_checks or []),
        acceptance=acceptance,
        defaults=tuple(defaults),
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
