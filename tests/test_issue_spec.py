from pathlib import Path
from typing import cast

import pytest

from praxis import issue_spec
from praxis.records import Complexity, Issue

TRACKER = "example/tracker"
APP = "example/app"
DEFAULT_CHECKS = ["gate --base {base}"]


def test_specification_uses_fallback_checks_when_sections_are_missing() -> None:
    body = "## Files\n`example.py`\n## Checks\n`pytest`\n## Acceptance\nWorks"
    row = issue_spec.specification(body, 1, tracker_key=TRACKER, target=APP)
    assert isinstance(row, Issue)
    assert (row.files, row.checks, row.acceptance) == (["example.py"], ["pytest"], ["Works"])
    assert (row.repo, row.issue, row.target_repo, row.visibility) == (TRACKER, 1, APP, "private")

    bare = issue_spec.specification(
        "Make it work.\n", 1, tracker_key=TRACKER, target=APP, default_checks=DEFAULT_CHECKS,
    )
    assert (bare.files, bare.checks, bare.acceptance) == ([], DEFAULT_CHECKS, ["Make it work."])


def test_fenced_files_and_checks_are_read_one_entry_per_nonblank_line() -> None:
    body = (
        "**Files:**\n~~~text\nsrc/example.py\n~~~\n"
        "**Checks:**\n```bash\npytest -q a.py\n\nruff check a.py\n```\n"
    )
    row = issue_spec.specification(body, 1, tracker_key=TRACKER, target=APP)
    assert row.files == ["src/example.py"]
    assert row.checks == ["pytest -q a.py", "ruff check a.py"]


@pytest.mark.parametrize(("opening", "closing"), [
    ("    ```", "    ```"),
    ("```", "````"),
])
def test_issue_fences_keep_legacy_section_boundaries(opening: str, closing: str) -> None:
    body = f"{opening}text\n## Checks\n`fake`\n{closing}\n## Acceptance\nExample\n"
    row = issue_spec.specification(
        body, 1, tracker_key=TRACKER, target=APP, default_checks=DEFAULT_CHECKS,
    )
    assert row.checks == DEFAULT_CHECKS
    if opening.startswith(" "):
        assert row.acceptance[0] == "Example"
    else:
        assert "## Acceptance" in row.acceptance[0]


def test_prepared_bold_sections_preserve_configured_complexity_and_checks() -> None:
    body = (
        "**Acceptance**\nWorks\n\n**Repo:** `example/app`\n\n"
        "**Files:** `example.py`\n\n**Checks:** `pytest`\n"
    )
    row = issue_spec.specification(
        body, 1, tracker_key=TRACKER, target=APP, complexity="mid", visibility="public",
    )
    assert row.files == ["example.py"]
    assert row.checks == ["pytest"]
    assert row.acceptance == ["Works", issue_spec.ISSUE_CONTEXT + "**Repo:** `example/app`"]
    assert (row.complexity, row.visibility) == ("mid", "public")


def test_specification_keeps_issue_context_without_comments_or_prepared_sections() -> None:
    body = (
        "The fixture loses a quote. <!-- hide me --> The quote explains why.\n"
        "**Evidence:** producer got an empty record\n~~~text\n## Checks\nquoted example\n~~~\n"
        "## Acceptance\nKeep the quote.\n<!-- automation:end -->\n"
        "## Files\n- `src/example.py`\n## Checks\n- `pytest`\n"
        "## Background\nThe reproduction used a blank record.\n"
    )
    row = issue_spec.specification(body, 1, tracker_key=TRACKER, target=APP)
    assert row.files == ["src/example.py"]
    assert row.checks == ["pytest"]
    acceptance, context = row.acceptance
    assert acceptance == "Keep the quote."
    assert context.startswith(issue_spec.ISSUE_CONTEXT)
    for line in ("The quote explains why.", "producer got an empty record", "quoted example",
                 "The reproduction used a blank record."):
        assert line in context
    for text in ("hide me", "automation:end", "src/example.py", "pytest", acceptance):
        assert text not in context


def test_acceptance_and_context_share_the_character_budget() -> None:
    body = "é" * issue_spec.SPEC_BODY_CHARS + "\n## Acceptance\nWorks"
    row = issue_spec.specification(
        body, 1, tracker_key=TRACKER, target=APP, default_checks=DEFAULT_CHECKS,
    )
    assert row.acceptance[0] == "Works"
    assert sum(map(len, row.acceptance)) == issue_spec.SPEC_BODY_CHARS


def test_a_generated_typing_baseline_is_never_a_declared_file_to_edit() -> None:
    body = (
        "## Files\n- `scripts/a.py`\n- `.basedpyright/baseline.json` (remove its entries)\n"
        "- `sub/.basedpyright/baseline.json`\n## Acceptance\nscripts/a.py passes type checking\n"
    )
    row = issue_spec.specification(body, 1, tracker_key=TRACKER, target=APP, default_checks=DEFAULT_CHECKS)
    assert row.files == ["scripts/a.py"]
    assert row.acceptance == ["scripts/a.py passes type checking", issue_spec.GENERATED_NOTE]
    files_only = issue_spec.specification(
        "## Files\n- `scripts/a.py`\n", 2, tracker_key=TRACKER, target=APP, default_checks=DEFAULT_CHECKS,
    )
    assert files_only.acceptance == ["Satisfy the issue's declared checks."]


def test_specification_refuses_missing_checks_or_invalid_issue_fields() -> None:
    with pytest.raises(ValueError, match="checks"):
        issue_spec.specification("Make it work.", 1, tracker_key=TRACKER, target=APP)
    with pytest.raises(ValueError, match="target_repo"):
        issue_spec.specification("Make it work.", 1, tracker_key=TRACKER, target="app",
                                 default_checks=DEFAULT_CHECKS)
    with pytest.raises(ValueError, match="complexity"):
        issue_spec.specification("Make it work.", 1, tracker_key=TRACKER, target=APP,
                                 default_checks=DEFAULT_CHECKS, complexity=cast(Complexity, "unknown"))


@pytest.mark.parametrize(("body", "expected"), [
    ("Blocked-by: #42\n", {42}),
    ("blocked by: example/tracker-I42, #43\n", {42, 43}),
    ("Text mentions #12 but has no blocker line\n", set[int]()),
    ("Blocked-by: example/other#3\n", set[int]()),
])
def test_blockers_read_only_local_references_on_blocked_by_lines(body: str, expected: set[int]) -> None:
    assert issue_spec.blockers(body, tracker_key=TRACKER) == expected


def test_files_include_leading_bare_paths_and_exclude_inline_code() -> None:
    text = (
        "- scripts/queue.py: `build(...)` gains a `root: str | None = None` parameter\n"
        '- `tests/test_queue.py`: a test that `build(..., root="checks")` works\n'
        "- tests/test_new.py (new): parses `scripts/worker.py` and `queue.run` calls\n"
        "- `.basedpyright/baseline.json` (regenerated)\n"
    )
    assert issue_spec.file_paths(text) == [
        "scripts/queue.py", "tests/test_queue.py", "tests/test_new.py",
        "scripts/worker.py", ".basedpyright/baseline.json",
    ]


def test_a_checkout_holds_repository_relative_paths_and_globs(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "a.py").write_text("")
    for path in ("scripts/a.py", "scripts/", "scripts/*.py"):
        assert issue_spec.holds(tmp_path, path)
    for text in ("", "/", "../scripts/a.py", "scripts/b.py", "workflow(app)", "gate:decision"):
        assert not issue_spec.holds(tmp_path, text)


@pytest.mark.parametrize(("body", "expected"), [
    ("**Repo:** `app`\n", {"app"}),
    ("**Repo**: example/app\n", {"app"}),
    ("- Repo: `example/tracker`\n", {"tracker"}),
    ("Repo: app\n", {"app"}),
    ("Repo: example/worker · Parent: example/tracker#12\n", {"worker"}),
    ("- Repo: app. Files: `scripts/worker.py`\n**Repo:** tracker\n", {"app", "tracker"}),
    ("## Repo\ntracker (the tracker)\n", {"tracker"}),
    ("### Repo\n\nexample/app\n", {"app"}),
    ("A note. Repo: **worker** (see above).\n", set[str]()),
    ("The repo: is mentioned in prose\n## Repository notes\napp\n", set[str]()),
    ("Repo: other/app\n", set[str]()),
])
def test_repo_lines_read_standalone_spellings_for_the_configured_org(body: str, expected: set[str]) -> None:
    assert issue_spec.repo_lines(body, repo_org="example") == expected


@pytest.mark.parametrize(("body", "files", "own", "expected"), [
    ("Repo: example/app", ["common.py", "tracker.py"], "tracker", "app"),
    ("Repo: app\nRepo: tracker", ["common.py", "tracker.py"], "app", "tracker"),
    ("Repo: app\nRepo: tracker", ["common.py"], "tracker", "tracker"),
    ("Repo: app\nRepo: tracker", ["new.py"], "tracker", "several Repo lines"),
    ("", ["tracker.py"], "app", "tracker"),
    ("", ["common.py"], "other", "Repo ambiguous from Files"),
    ("", ["new.py"], "tracker", "tracker"),
    ("", [], "tracker", "no Repo line"),
])
def test_target_resolution_prefers_explicit_routes_then_checkout_matches(
    body: str, files: list[str], own: str, expected: str,
) -> None:
    routes = {"app": APP, "tracker": TRACKER}
    checkout_files = {"app": {"common.py"}, "tracker": {"common.py", "tracker.py"}}

    def exists(repo: str, path: str) -> bool:
        return path in checkout_files[repo]

    assert issue_spec.target_of(body, files, own, routes, exists, repo_org="example") == expected
