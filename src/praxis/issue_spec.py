"""Parse issue specifications and resolve their target repositories."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from fnmatch import fnmatchcase
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, cast

import yaml
from markdown_it import MarkdownIt
from markdown_it.token import Token
from pydantic import BaseModel, Field, model_validator

from praxis.records import (
    CONTRACT,
    KEY,
    Complexity,
    Issue,
    Positive,
    RelativePath,
    Replacement,
    Text,
    Visibility,
)

SPEC_BODY_CHARS = 20_000
ISSUE_CONTEXT = "Issue context:\n"

# GitHub renders issue bodies as GitHub Flavored Markdown: CommonMark plus tables, among other
# extensions that do not change where a block starts.
MARKDOWN = MarkdownIt("commonmark").enable("table")
SECTIONS = ("Files", "Checks", "Acceptance")
BASE_FILES = "Required base files"
#: The fields of the GitHub issue form, in its order (`issue_template`).
FORM_FIELDS = ("Repo", "Goal", *SECTIONS, BASE_FILES)
#: What GitHub writes for a form field left empty.
NO_ANSWER = "_No response_"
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
SIZE_LINE = re.compile(r"^[ \t]*Size:[ \t]*(.*)$", re.I | re.M)
CREATED = re.compile(r"`([^`]+)`[ \t]+\(create\)[ \t]*$", re.I)
BLOCKED_BY = re.compile(r"^[ \t]*Blocked[- ]by:?[ \t]*(.+)$", re.I | re.M)

# Lanes can decline restricted items, items awaiting classification, or items too large for their tools.
RED_LINE_MARK = "red_line"


class IssueFile(BaseModel):
    """A repository-relative file declaration."""

    model_config = CONTRACT
    path: RelativePath
    create: bool = False


class IssueSize(BaseModel):
    """Scope in files, with an optional estimate for work larger than its listed surface."""

    model_config = CONTRACT
    file_count: Positive
    estimate: Positive | None = None

    @property
    def effective(self) -> int:
        return max(self.file_count, self.estimate or 0)


class IssueContract(BaseModel):
    """The parsed issue form required for draft admission."""

    model_config = CONTRACT
    repo: Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", description=(
        "The one repository whose files this changes."))]
    files: Annotated[list[IssueFile], Field(min_length=1, description=(
        "Each file this changes, one per line in backticks. Add (create) after a file that does not "
        "exist yet."))]
    checks: Annotated[list[Text], Field(min_length=1, description=(
        "Each command that must pass, one per line in backticks."))]
    acceptance: Annotated[list[Text], Field(min_length=1, description=(
        "What is true when this is done. The pull request alone must show it: nothing that happens "
        "after a merge or a deploy."))]
    size: IssueSize
    #: The base files a drafter reads and never changes (`required_base_files`).
    inputs: Annotated[list[RelativePath], Field(description=(
        "Existing files the writer must read but not change, one per line in backticks."))] = []

    @model_validator(mode="after")
    def consistent_surface(self) -> IssueContract:
        paths = {file.path for file in self.files}
        if len(paths) != len(self.files) or self.size.file_count != len(paths):
            raise ValueError("size.file_count must equal the number of distinct file declarations")
        return self

    def ledger_item(self, tracker_key: str, number: int, complexity: Complexity, files: list[str]) -> Issue:
        return Issue(repo=tracker_key, issue=number, target_repo=self.repo, complexity=complexity,
                     files=files, checks=self.checks, acceptance=self.acceptance, visibility="private",
                     inputs=self.inputs)


def _checks(prepared: dict[str, str]) -> list[str]:
    return re.findall(r"`([^`]+)`", _entries(prepared.get("Checks", "")))


def _acceptance(prepared: dict[str, str], context: list[str]) -> tuple[str, str]:
    declared = prepared.get("Acceptance", "")[:SPEC_BODY_CHARS].rstrip()
    available = SPEC_BODY_CHARS - len(declared) - (len(ISSUE_CONTEXT) if declared else 0)
    return declared, "".join(context).strip()[:max(0, available)].rstrip()



def _metadata_text(body: str) -> str:
    lines = ISSUE_COMMENT.sub("", body).splitlines()
    for token in MARKDOWN.parse("\n".join(lines)):
        if token.type in CODE and token.map:
            for line in range(*token.map):
                lines[line] = ""
    return "\n".join(lines)


def issue_form(body: str, repo: str) -> dict[str, object]:
    """Project the existing Markdown sections onto the typed form, without guessing missing fields."""
    prepared, context = _sections(body)
    entries = _entries(prepared.get("Files", ""))
    created = {match[1] for line in entries.splitlines() if (match := CREATED.search(line))}
    files = [{"path": path, "create": path in created} for path in file_paths(entries)]
    declared, prose = _acceptance(prepared, context)
    acceptance = ([declared, ISSUE_CONTEXT + prose] if prose else [declared]) if declared else []
    sizes = SIZE_LINE.findall(_metadata_text("".join(context)))
    estimate: object = None
    if sizes:
        value = sizes[0].strip()
        # Keep malformed declarations for Pydantic to refuse, including duplicate Size lines.
        estimate = int(value) if len(sizes) == 1 and re.fullmatch(r"[0-9]{1,9}", value) else sizes
    return {"repo": repo, "files": files, "checks": _checks(prepared), "acceptance": acceptance,
            "size": {"file_count": len(files), "estimate": estimate}, "inputs": required_base_files(body)}



#: The form's name in GitHub's template chooser.
FORM_NAME = "Work for Praxis"


def issue_template(repositories: Sequence[str]) -> str:
    """GitHub's issue form (`.github/ISSUE_TEMPLATE/*.yml`) for the contract: its headings are the ones
    the parser reads and its help is the contract's own field descriptions. GitHub renders each answer
    under a level-three heading, which `_form_headings` reads."""
    def field(kind: str, label: str, help_text: str | None, *, required: bool = True,
              **attributes: object) -> dict[str, object]:
        shown = {"description": help_text} if help_text else {}
        return {"type": kind, "attributes": {"label": label, **shown, **attributes},
                "validations": {"required": required}}

    contract = IssueContract.model_fields
    document = {
        "name": FORM_NAME,
        "description": "One change to one repository, written so that a pull request alone can finish it.",
        "body": [
            field("dropdown", "Repo", contract["repo"].description, options=sorted(repositories)),
            field("textarea", "Goal", "What is wrong or missing, why it matters, and what to do about it."),
            *(field("textarea", name, contract[name.lower()].description) for name in SECTIONS),
            field("textarea", BASE_FILES, contract["inputs"].description, required=False),
        ],
    }
    return ("# Generated by `praxis issue form`; change the contract in Praxis, not this file.\n"
            + yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=110))


def replacement_form(record: Replacement) -> dict[str, object]:
    """Project the immutable replacement rather than its editable tracker rendering."""
    spec = record.specification()
    created = set(record.created_files or ())
    files = [{"path": path, "create": path in created} for path in spec["files"]]
    return {"repo": record.repo, "files": files, "checks": spec["checks"],
            "acceptance": spec["acceptance"], "size": {"file_count": len(files)},
            "inputs": list(record.issue.inputs)}


#: The heading of the base files a drafter reads but never changes, at any heading level or as a bold
#: label: the form an agent's reviewed rewrite renders (`records.Replacement.acceptance`).
#: A bold label is the whole line, closed, with an optional colon (`**Required base files:**`), as the
#: form and a Markdown label write it: a paragraph that merely begins with the phrase is a criterion.
BASE_FILES_HEADING = re.compile(
    rf"^[ \t]*(?:#{{1,6}}[ \t]+{BASE_FILES}\b[^\n]*|\*\*{BASE_FILES}:?\*\*:?[ \t]*)$", re.I | re.M)
NEXT_HEADING = re.compile(r"^[ \t]*(?:#{1,6}[ \t]|\*\*[^*\n]+\*\*:?[ \t]*$)", re.M)
NAMED_TEST = re.compile(r"(?<![\w/.-])test_\w+(?!\w|\.py\b|/)")


#: The `::` names of a pytest node in a command; its parameter id (`[...]`) names no test.
PYTEST_NODE = re.compile(r"(?<![^\s'\"])[\w/.-]+\.py(::[^\s\['\"]+)")


def _declared(acceptance: Sequence[str]) -> str:
    """The declared Acceptance a reviewer answers: the item's first acceptance entry, which is the
    issue's Acceptance section as its container ends it (`_sections`), comments removed. No heading
    inside it cuts it, but the `Required base files` heading, which opens its own section
    (`required_base_files`, and a replacement's rendering, `records.Replacement.acceptance`)."""
    text = ISSUE_COMMENT.sub("", acceptance[0].replace("\r\n", "\n")) if acceptance else ""
    lines = text.split("\n")
    cut = next((token.map[0] for token in MARKDOWN.parse(text) if token.map and not token.level
                and BASE_FILES_HEADING.match(lines[token.map[0]])), len(lines))
    return "\n".join(lines[:cut])


def named_tests(acceptance: Sequence[str], checks: Sequence[str] = ()) -> list[str]:
    """Distinct test names the declared Acceptance names (`_declared`, the whole section a reviewer
    answers, outside code blocks), then those the Checks name as a pytest node
    (`<module>.py::<test>`), in order."""
    accepted = _metadata_text(_declared(acceptance))
    nodes = " ".join(node for check in checks for node in PYTEST_NODE.findall(check))
    return list(dict.fromkeys(NAMED_TEST.findall(accepted) + NAMED_TEST.findall(nodes)))


def _label(token: Token, source: list[str], opened: list[Token]) -> bool:
    """Whether a top-level paragraph is a bold label: one bold line followed by a list, which it
    titles. A bold line standing alone is a criterion."""
    if token.level or token.type != "paragraph_open" or not token.map or token.map[1] - token.map[0] != 1:
        return False
    following = opened[opened.index(token) + 1:]
    return (bool(re.fullmatch(r"[ \t]*\*\*[^*\n]+\*\*:?[ \t]*", source[token.map[0]]))
            and bool(following) and following[0].type in ("bullet_list_open", "ordered_list_open"))


def acceptance_lines(acceptance: Sequence[str]) -> list[str]:
    """Pure. The declared Acceptance (`_declared`) as the numbered lines a reviewer answers one by one
    (`records.ReviewVerdict.acceptance`): each top-level list item, and each other top-level block,
    as one line with its whitespace collapsed; a code block belongs to the line before it. A heading,
    a bold label introducing a list (`_label`), an HTML block and a thematic break are no line: a
    reviewer answers criteria, not their titles."""
    text = _declared(acceptance)
    source, blocks = text.splitlines(), list[str]()
    tokens = MARKDOWN.parse(text)
    opened = [token for token in tokens if token.level == 0 and token.nesting != -1]
    for token in tokens:
        if (token.level == 0 and token.type == "heading_open") or _label(token, source, opened):
            continue
        top = token.level == 0 and token.type not in ("bullet_list_open", "ordered_list_open")
        item = token.level == 1 and token.type == "list_item_open"
        if (token.map is None or token.nesting == -1 or token.type in ("html_block", "hr")
                or not (top or item)):
            continue
        line = " ".join(" ".join(source[token.map[0]:token.map[1]]).split())
        if token.type in CODE and blocks:
            blocks.append(blocks.pop() + " " + line)
        elif line:
            blocks.append(line)
    return blocks


def reviewed_lines(payload: Mapping[str, Any]) -> list[str]:
    """The acceptance lines a review step's verdict answers (`acceptance_lines`); none for a proposal
    review, which judges a rewrite's issues, not a change against these lines."""
    if payload.get("proposal"):
        return []
    specification: Mapping[str, Any] = payload.get("specification") or {}
    given: object = specification.get("acceptance")
    return acceptance_lines([entry for entry in cast(list[object], given) if isinstance(entry, str)]
                            if isinstance(given, list) else [])


def required_base_files(body: str) -> list[str]:
    """The paths listed under the issue's `Required base files` heading, up to the next heading;
    [] when it has none. Comments and code blocks are not read (`_metadata_text`)."""
    text = _metadata_text(body.replace("\r\n", "\n"))
    found: list[str] = []
    for heading in BASE_FILES_HEADING.finditer(text):
        rest = text[heading.end():]
        end = NEXT_HEADING.search(rest)
        found += file_paths(rest[:end.start()] if end else rest)
    return list(dict.fromkeys(found))


#: A repository an issue's text names. A GitHub address of a repository other than an issue,
#: pull request or discussion page (those name context, not code); an `<organization>/<name>`
#: reference in the tracker's own organization that is not an issue reference (`#<n>`); or a known
#: repository's short name leading a path (`<name>/<path>`, as in "port from <name>/scripts/x.py").
GITHUB_URL = re.compile(r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)(/[a-z]+)?")
CONTEXT_PAGES = frozenset({"/issues", "/pull", "/pulls", "/discussions"})
#: Lines that name a repository for a reason other than reading its code: the Repo line and the
#: Blocked-by line.
NAMING_LINES = re.compile(r"^[ \t]*(?:[-*][ \t]+)?(?:\*\*)?(?:Repo|Blocked[- ]by)\b", re.I)
#: An acceptance line whose result only exists outside the pull request: after it merges, deploys or
#: is released, in a deployed environment (in or to production, a production run, its data or
#: traffic), live, or on a later scheduled run. A pull request's landing gate can prove none of these,
#: so no draft can meet it. Matched case-insensitively, whole words. "Production" alone is never
#: enough: the production code, or a production change to it, is what a pull request holds
#: (2026-12-23: an item was refused for rerunning a test "after the production change").
OUTSIDE_PULL_REQUEST = re.compile(
    r"(?i)\b(?:after (?:the |this |it |its )?(?:pr |pull request |change )?(?:is |has been |was )?"
    r"(?:merg|deploy|releas|roll(?:ed)? ?out|ship)\w*"
    r"|post-(?:merge|deploy\w*|release)"
    r"|once (?:the |this |it )?(?:pr |pull request |change )?(?:is |has been )?"
    r"(?:merged|deployed|released|shipped|live)\b"
    r"|(?:is|are|been|was|were|gets?) deployed\b"
    r"|(?:in|on|against|to|into) (?:the )?production\b(?!\s*(?:-\s*)?(?:code|change|module|file|path|source"
    r"|logic|class|function|tree|repo|implementation)s?\b)"
    r"|production (?:run|deploy\w*|data|traffic|environment|host|database)s?\b"
    r"|(?:goes|go|is|are|went|be) live\b"
    r"|live (?:run|data|traffic|system|environment|account|service|host)s?\b"
    r"|next (?:scheduled |nightly |daily |production )?run\b)")
DONE_LINE = re.compile(r"(?i)\bdone (?:means|when)\b")


def _lines(text: str) -> Iterator[str]:
    yield from (" ".join(line.split()) for line in text.splitlines() if line.strip())


def _holds(own: Collection[str], path: str) -> bool:
    """Whether a repository with the files `own` holds `path`: a file, a glob over its files, a folder,
    or a new name in a folder it has."""
    folder = path.rstrip("/").rpartition("/")[0] + "/"
    return any(found == path or found.startswith(folder) or fnmatchcase(found, path) for found in own)


def foreign_repository(body: str, *, target: str, readable: Collection[str], repo_org: str,
                       known: Collection[str],
                       own: Callable[[], Collection[str]]) -> tuple[str, str] | None:
    """The first repository other than `target` and the `readable` ones that the issue names (see
    `GITHUB_URL`), with the line that names it, or None. A writer reads only the target's checkout,
    so code it is told to port or call from elsewhere is out of its reach. `known` holds the full
    names of the operator's repositories, whose short names lead a path. Such a path is the target's own
    when its base has it (`own` reads the base's files), as in a repository with a folder per product
    named like the product's repository (2026-12-23: an issue naming its own files there was refused),
    or when it is a declared file named in Files or Checks. A declared file proves nothing elsewhere:
    prose may name the same path as the code to port. Everything the text alone decides is decided
    before `own` is called, so a failed read never hides it. Comments, code blocks, and the Repo and
    Blocked-by lines are not read."""
    allowed = {name.lower() for repo in (target, *readable) for name in (repo, repo.rsplit("/", 1)[-1])}
    org = re.compile(r"(?<![\w./-])" + re.escape(repo_org) + r"/([A-Za-z0-9_.-]+)", re.I)
    lines = [line for line in _lines(_metadata_text(body)) if not NAMING_LINES.match(line)]
    for line in lines:
        named = [f"{m[1]}/{m[2].removesuffix('.git')}" for m in GITHUB_URL.finditer(line)
                 if m[3] not in CONTEXT_PAGES]
        named += [f"{repo_org}/{m[1].rstrip('.')}" for m in org.finditer(line)
                  if not line[m.end():].startswith("#")]
        for repo in named:
            if repo.lower() not in allowed and repo.rsplit("/", 1)[-1].lower() not in allowed:
                return repo, line
    short = sorted({repo.rsplit("/", 1)[-1].lower() for repo in known} - allowed, key=len, reverse=True)
    if not short:
        return None
    pathed = re.compile(r"(?<![\w./-])(" + "|".join(map(re.escape, short)) + r")/[\w.*-][\w./*-]*", re.I)
    prepared, _ = _sections(body)
    declared = set(file_paths(_entries(prepared.get("Files", ""))))
    declaring = {line for name in ("Files", "Checks") for line in _lines(prepared.get(name, ""))}
    for line in lines:
        for match in pathed.finditer(line):
            path = match[0].rstrip(".")
            if not (line in declaring and path in declared) and not _holds(own(), path):
                return match[1], line
    return None


def cited_paths(body: str) -> list[str]:
    """The backticked tokens the issue's prose cites, outside its Files and Checks sections (what it
    edits and what it runs), comments and code blocks, in order: the base files a writer is told
    about (`intake.validate_contract`)."""
    prepared, context = _sections(body)
    text = _metadata_text("\n".join([prepared.get("Acceptance", ""), *context]))
    return list(dict.fromkeys(re.findall(r"`([^`\s]+)`", text)))


def acceptance_outside_pull_request(body: str) -> str | None:
    """The first acceptance line that needs something outside the pull request (`OUTSIDE_PULL_REQUEST`),
    or None. Read is every line from the first Acceptance heading, label or form answer to the end of
    the body, whatever ends the section itself, so no heading, label or section boundary can hide a
    line from it; and, before that heading, every line saying what done means or when it is done, that
    line alone, since background prose may talk about production without making it the result. This
    reads every line the section and its context ever held, so a change to where the section ends
    (`_acceptance_end`) can only tighten it. Comments and code blocks are not read."""
    text, _, _, headings = _outline(body)
    start = next((heading[0] for heading in headings if heading[2].removesuffix(":") == "Acceptance"),
                 len(text))
    lines = _metadata_text(text).split("\n")
    at = text[:start].count("\n")
    before = [line for line in _lines("\n".join(lines[:at])) if DONE_LINE.search(line)]
    return next((line for line in [*before, *_lines("\n".join(lines[at:]))]
                 if OUTSIDE_PULL_REQUEST.search(line)), None)


def acceptance_without_lines(body: str) -> bool:
    """Whether the issue's Acceptance section has text but no line a reviewer could answer
    (`acceptance_lines`), such as an HTML block or headings alone. Review would then check no
    acceptance line, so intake refuses it (`issue_acceptance_without_lines`)."""
    prepared, _ = _sections(body)
    accepted = prepared.get("Acceptance", "")
    return bool(accepted.strip()) and not acceptance_lines([accepted])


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


def _headings(body: str) -> Iterator[tuple[int, int, str, int]]:
    """Yield each top-level heading and bold label as GitHub renders it: its start, where its content
    starts, its name, and its heading level (0 for a bold label).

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
            yield starts[first], starts[last], inline.content.strip(), int(token.tag[1])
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
                yield starts[line], starts[line] + label.end(), children[at + 1].content.strip(), 0


def _form_headings(body: str) -> list[tuple[int, int, str, int]]:
    """The field headings of an issue written in the GitHub form, or none for any other body. The form
    renders every field, in order, so only the next field's own label ends an answer: an answer is free
    Markdown and may hold headings and bold labels itself."""
    found: list[tuple[int, int, str, int]] = []
    for heading in _headings(body):
        if len(found) < len(FORM_FIELDS) and heading[3] == 3 and heading[2] == FORM_FIELDS[len(found)]:
            found.append(heading)
    return found if len(found) == len(FORM_FIELDS) else []


def _entries(text: str) -> str:
    """Treat each nonblank line of a code block in a Files or Checks entry like inline code."""
    lines = text.split("\n")
    for token in reversed(MARKDOWN.parse(text)):
        if token.type in CODE and token.map:
            lines[token.map[0]:token.map[1]] = [
                f"`{line.strip()}`" for line in token.content.splitlines() if line.strip()
            ]
    return "\n".join(lines)


#: The rank of a bold label naming a field of the form: below every heading level.
FIELD_LABEL = 7


def _acceptance_end(body: str, headings: Sequence[tuple[int, int, str, int]]) -> int:
    """Where a Markdown Acceptance section ends, given its own heading and every top-level heading and
    bold label after it (`_headings`): at the first that ranks at or above it, or at the end of the
    body. A heading ranks by its level; a bold label naming a form field (`FORM_FIELDS`) ranks below
    every heading (`FIELD_LABEL`); any other bold label, and anything quoted or listed, never ends
    it. The one rule for where a Markdown Acceptance ends (`_sections`); a form answer ends at the
    next field (`_form_headings`)."""
    def rank(heading: tuple[int, int, str, int]) -> int | None:
        return heading[3] or (FIELD_LABEL if heading[2].removesuffix(":") in FORM_FIELDS else None)

    own = rank(headings[0]) or FIELD_LABEL
    return next((heading[0] for heading in headings[1:] if (found := rank(heading)) and found <= own),
                len(body))


def _outline(body: str) -> tuple[str, list[tuple[int, int, str, int]], list[tuple[int, int, str, int]],
                             list[tuple[int, int, str, int]]]:
    """The body with CommonMark line endings and no comments, so that block line numbers index its
    lines; its form fields (`_form_headings`); every top-level heading and bold label (`_headings`);
    and those that open a section: the form's fields, or each `##` heading, bold label, and
    Acceptance heading of any level."""
    body = ISSUE_COMMENT.sub("", body.replace("\r\n", "\n").replace("\r", "\n"))
    form = _form_headings(body)
    every = list(_headings(body))
    return body, form, every, form or [heading for heading in every if heading[3] in (0, 2)
                                       or heading[2].removesuffix(":") == "Acceptance"]


def _sections(body: str, preparer_heading: str | None = None) -> tuple[dict[str, str], list[str]]:
    """Split a body into its prepared sections and the surrounding prose, in order. A Markdown section
    opens at a `##` heading or a bold label, and an Acceptance section at a heading of any level too;
    each ends where the next opens, but Acceptance, which ends only by `_acceptance_end`: the text
    between its end and the next section is context. A section named twice keeps its first, but
    Acceptance, whose sections are all read, joined in order."""
    body, form, every, headings = _outline(body)
    context = [body[:headings[0][0]] if headings else body]
    prepared: dict[str, str] = {}
    index = 0
    while index < len(headings):
        start, content, title, level = headings[index]
        index += 1
        end = headings[index][0] if index < len(headings) else len(body)
        name = title.removesuffix(":")
        if name == "Acceptance" and not form:
            end = _acceptance_end(body, every[every.index(headings[index - 1]):])
            while index < len(headings) and headings[index][0] < end:
                index += 1
            following = headings[index][0] if index < len(headings) else len(body)
            if following > end:
                context.append(body[end:following])
        if name in SECTIONS:
            text = body[content:end].strip()
            text = "" if text == NO_ANSWER else text
            if name == "Acceptance":
                # Every Acceptance section is a reviewer's, in order: a second is never dropped.
                prepared[name] = "\n\n".join(part for part in (prepared.get(name), text) if part)
            else:
                prepared.setdefault(name, text)
        elif preparer_heading and level == 2 and name.startswith(preparer_heading):
            context.append(body[content:end])
        else:
            context.append(body[start:end])
    return prepared, context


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
    declared, prose = _acceptance(prepared, context)
    if declared:
        acceptance = [declared]
        if prose:
            acceptance.append(ISSUE_CONTEXT + prose)
    else:
        acceptance = [prose or ("Satisfy the issue's declared checks." if prepared else "")]

    files = file_paths(_entries(prepared.get("Files", "")))
    notes = generated(files, generated_files or {})
    editable = [path for path in files if not notes[path]]
    acceptance += dict.fromkeys(note for found in notes.values() for note in found)
    checks = _checks(prepared)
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


def generated(files: list[str], patterns: Mapping[str, str]) -> dict[str, list[str]]:
    """Each file's notes from the generated-file `patterns` it matches (`PurePosixPath.match`):
    a file with any is generated, so a drafter reads the note instead of editing it. The one home of
    that match, for parsed specifications and intake alike."""
    return {path: [note for pattern, note in patterns.items() if PurePosixPath(path).match(pattern)]
            for path in files}


def file_paths(text: str) -> list[str]:
    """Read a Files line's leading path, then any other backticked paths."""
    found: list[str] = []
    for line in text.splitlines():
        lead = LEADING_PATH.match(line)
        tokens = ([lead[1]] if lead else []) + re.findall(r"`([^`]+)`", line)
        root_file = re.fullmatch(r"\s*(?:[-*+]\s+)?`([^\s`]+)`(?:[ \t]+\(create\))?\s*", line, re.I)
        found += [root_file[1]] if root_file else [token for token in tokens if PATH_LIKE.fullmatch(token)]
    return list(dict.fromkeys(found))


def repo_lines(body: str, *, repo_org: str) -> set[str]:
    """Read short repository names from standalone Repo lines and Repo headings."""
    name = r"[`*]*(?:" + re.escape(repo_org) + r"/)?" + REPO_NAME
    text = _metadata_text(body)
    return {
        repo.lower()
        for prefix in REPO_LINES
        for repo in re.findall(prefix + name, text, re.I | re.M)
    }


def tracker_key(tracker: str) -> str:
    """The ledger key of the configured tracker `owner/name`: its name. Intake keys every row it
    admits by it, and a claim takes only rows under it (`Ledger.claim`), so a row admitted under a
    former tracker stays history and is never drafted."""
    owner, _, name = tracker.partition("/")
    if not owner or not name or "/" in name:
        raise ValueError("the tracker is a full owner/name repository")
    return name


#: An issue's readiness as intake reads it (`readiness`): `ready`, or why it is not.
Readiness = Literal["ready", "closed", "unlabelled", "gated", "pull_request"]
#: Why a claimed item may never be drafted now (`Runner.claim`): its issue is not ready
#: (`readiness`), its issue now names another target repository than its row (`claim_refusal`),
#: or its target is not a route a draft may be written for (`draft_route`). Each retires the row
#: with this code.
ClaimRefusal = Literal["issue_not_ready", "target_changed", "no_landing_route"]


def readiness(issue: Mapping[str, Any], ready_label: str) -> Readiness:
    """The one rule for whether a tracker issue is ready work: an open issue, not a pull request,
    carrying `ready_label` and no `gate:` label. Intake admits by it (`intake.intake_row`), every
    claim re-reads it (`claim_refusal`) and the authority check refuses a head by it
    (`adapters.policy`). Labels that are not named objects are no labels (fail closed)."""
    raw: object = issue.get("labels")
    listed: list[object] = cast(list[object], raw) if isinstance(raw, list) else []
    labels = [str(cast(dict[str, object], row).get("name")) for row in listed if isinstance(row, dict)]
    if "pull_request" in issue:
        return "pull_request"
    if str(issue.get("state") or "").lower() != "open":
        return "closed"
    if ready_label not in labels:
        return "unlabelled"
    if any(label.startswith("gate:") for label in labels):
        return "gated"
    return "ready"


def landing_route(route: object) -> bool:
    """Whether a runtime route (`host.runtime`) can land a draft: a base and a target branch and a
    landing gate. The draft step refuses a repository without one
    (`adapter_process.AdapterProcess.route`), and a route a draft may be written for needs one
    (`draft_route`)."""
    if not isinstance(route, dict):
        return False
    found = cast(dict[str, object], route)
    check: object = found.get("check")
    return (all(isinstance(found.get(key), str) and found[key] for key in ("base", "target"))
            and isinstance(check, list) and len(cast(list[object], check)) > 0)


def draft_route(route: object) -> bool:
    """Whether an item may be drafted for a runtime route: it can land (`landing_route`) and is not
    `review_only`, whose pull requests are only reviewed. A claim retires any other item
    (`no_landing_route`)."""
    return landing_route(route) and not cast(dict[str, object], route).get("review_only")


def claim_refusal(issue: Mapping[str, Any], *, target: str, ready_label: str,
                  repo_org: str) -> tuple[ClaimRefusal, str] | None:
    """Why the claimed item of tracker issue `issue`, whose row targets `target`, may not be
    drafted, or None: the issue is not ready (`readiness`), or it no longer names `target` on its
    one Repo line (`repo_lines`, the rule intake derived the target by). A replacement's target is
    its stored record's, so only its readiness is read again."""
    state = readiness(issue, ready_label)
    if state != "ready":
        return "issue_not_ready", state
    body = str(issue.get("body") or "")
    if REFILE_PREFIX in body:
        return None
    named = repo_lines(body, repo_org=repo_org)
    if named != {target.rsplit("/", 1)[-1].lower()}:
        return "target_changed", f"the issue names {', '.join(sorted(named)) or 'no repository'}"
    return None


def blockers(body: str, *, tracker_key: str) -> set[int]:
    """Read local issue numbers from Blocked-by lines."""
    reference = re.compile(r"(?:^|[\s,(])(?:#|" + re.escape(tracker_key) + r"-I)([0-9]{1,7})\b")
    return {int(number) for line in BLOCKED_BY.findall(body) for number in reference.findall(" " + line)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the Praxis issue contract")
    parser.add_argument("command", choices=["schema"])
    parser.parse_args()
    print(json.dumps(IssueContract.model_json_schema(), indent=2))


if __name__ == "__main__":
    main()
