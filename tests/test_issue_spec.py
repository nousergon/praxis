from typing import cast

import pytest

from praxis import issue_spec
from praxis.records import Complexity, Issue

TRACKER = "example/tracker"
APP = "example/app"
DEFAULT_CHECKS = ["gate --base {base}"]


@pytest.mark.parametrize(("acceptance", "expected"), [
    (["Done when `pytest -q tests/test_host_release.py` passes with test_a_slow_start_is_kept "
      "and tests/test_x.py::test_y passing.\n### Implementation\n- add test_in_implementation"
      "\n### Required base files\n- `tests/test_not_named.py` test_not_named"],
     ["test_a_slow_start_is_kept", "test_y", "test_in_implementation"]),
    (["test_x.py tests/test_x.py test_folder/thing.py"], []),
    (["test_first test_second test_first", "Issue context:\ntest_not_named"],
     ["test_first", "test_second"]),
    (["test_first\n```python\n# Example\ndef test_not_named(): pass\n```\n"
      "<!-- test_hidden -->\n\n    test_indented\n\ntest_second"], ["test_first", "test_second"]),
    ([], []),
])
def test_a_test_file_path_in_the_acceptance_is_not_read_as_a_named_test(
    acceptance: list[str], expected: list[str],
) -> None:
    assert issue_spec.named_tests(acceptance) == expected


@pytest.mark.parametrize(("acceptance", "expected"), [
    ("### Done when\n- one\n- two", ["- one", "- two"]),
    ("- one\n\n**Also**\n\n- two", ["- one", "- two"]),
    ("**`old.py` is deleted**", ["**`old.py` is deleted**"]),
    ("- one\n\n### Required base files\n- `src/base.py`", ["- one"]),
])
def test_a_heading_or_list_label_is_no_acceptance_line(acceptance: str, expected: list[str]) -> None:
    """Review of strategy#62: a leading `### Done when` or a bold label cut the Acceptance to no lines,
    so its per-line review was skipped. Their criteria are lines; the titles themselves are not."""
    assert issue_spec.acceptance_lines([acceptance]) == expected


FORM = ("### Repo\n\nproject\n\n### Goal\n\nG\n\n### Files\n\n- `src/app.py`\n\n### Checks\n\n"
        "- `pytest -q`\n\n### Acceptance\n\n{}\n\n### Required base files\n\n_No response_\n")


def test_a_heading_inside_a_form_answer_never_ends_its_acceptance() -> None:
    """Review of strategy#62: a `##` inside the form's Acceptance answer dropped the criteria after it
    from review, or refused the issue when it came first. The whole answer is the section."""
    middle = issue_spec.specification(FORM.format("- one\n\n## Edge cases\n\n- two"), 1,
                                      tracker_key=TRACKER, target=APP)
    assert issue_spec.acceptance_lines(middle.acceptance) == ["- one", "- two"]
    first = FORM.format("## Edge cases\n\n- two")
    assert not issue_spec.acceptance_without_lines(first)
    assert issue_spec.acceptance_lines(issue_spec.specification(
        first, 1, tracker_key=TRACKER, target=APP).acceptance) == ["- two"]


def _reviewed(body: str) -> list[str]:
    row = issue_spec.specification(body, 1, tracker_key=TRACKER, target=APP)
    return issue_spec.reviewed_lines({"specification": {"acceptance": row.acceptance}})


MARKDOWN = "## Files\n- `a.py`\n## Checks\n- `pytest -q`\n\n{}"


@pytest.mark.parametrize(("acceptance", "expected"), [
    ("## Acceptance\n- one\n\n**Also**\n\n- two", ["- one", "- two"]),
    ("## Acceptance\n\n**Works as described.**\n\n- Works too.", ["- Works too."]),
    ("## Acceptance\n\n**Works.**\n\nAlso fine.\n\n**Files:** `b.py`", ["**Works.**", "Also fine.",
                                                                     "**Files:** `b.py`"]),
    ("## Acceptance\n- one\n\n> # quoted\n\n- two", ["- one", "> # quoted", "- two"]),
    ("## Acceptance\n- one\n### More\n- two\n# Notes\n- background", ["- one", "- two"]),
    ("### Acceptance\n- one\n#### More\n- two", ["- one", "- two"]),
    ("### Acceptance\n- one\n## Notes\n- background", ["- one"]),
    ("## Acceptance\n- one\n\nNotes\n=====\n- background", ["- one"]),
    ("**Acceptance:** one\n\n**Also:** two\n\n**Files:** `b.py`", ["one", "**Also:** two"]),
])
def test_a_markdown_acceptance_ends_only_at_a_top_level_heading_at_or_above_its_level(
    acceptance: str, expected: list[str],
) -> None:
    """Five review rounds of strategy#62 found criteria dropped from review: a bold label, a quoted
    `# ...` or a deeper heading ended a Markdown Acceptance, or a bold first line emptied it. The
    section ends only at a top-level heading at or above its own level, or one opened by a bold label
    at the next field label (`_acceptance_end`)."""
    assert _reviewed(MARKDOWN.format(acceptance)) == expected


def test_a_test_named_after_a_bold_line_inside_the_acceptance_is_collected() -> None:
    """Review of praxis PR 255: `named_tests` cut the Acceptance at its first bold line or heading,
    so a test the section named after one was never required of the draft, though a reviewer answers
    that line. Every reader takes the one section `_sections` returns."""
    row = issue_spec.specification(MARKDOWN.format("## Acceptance\n\n**Works.**\n\n- test_after_bold passes"),
                                   1, tracker_key=TRACKER, target=APP)
    assert issue_spec.named_tests(row.acceptance) == ["test_after_bold"]


@pytest.mark.parametrize("body", [
    "## Acceptance\n**Behaviour**\n\nDone when the job runs after merge.",
    "## Acceptance\n- Works.\n\nNotes\n=====\n\nThe job runs after merge.",
])
def test_an_after_merge_line_past_any_acceptance_boundary_is_refused(body: str) -> None:
    """Review rounds 5 and 6 of praxis PR 255: each new rule for where Acceptance ends (a bold first
    line, a setext heading) moved an after-merge line out of the section, and intake admitted what
    main refused. The check reads from the Acceptance heading to the end of the body, whatever ends
    the section."""
    assert issue_spec.acceptance_outside_pull_request(body)


#: Bodies and whether main (942c9bf) refused each as needing a result outside the pull request,
#: recorded by running its `acceptance_outside_pull_request` on them.
MAIN_REFUSED = [
    ("## Acceptance\n- Works.\n\nNotes\n=====\n\nThe job runs after merge.", True),
    ("## Acceptance\n**Behaviour**\n\nDone when the job runs after merge.", True),
    ("## Acceptance\n- Works.\n\n### Implementation\nDeploy after merge.", False),
    ("## Acceptance\n- Works after merge.", True),
    ("## Acceptance\n- Works.\n\n## Notes\nDone when it is deployed to production.", True),
    ("Done when the next scheduled run passes.\n\n## Acceptance\n- Works.", True),
    ("**Acceptance:**\n- Works.\n\n**Notes:**\nThe production run is fine.", False),
    ("## Acceptance\n- Works.\n\n# Background\nWe saw it in production data.", False),
    ("### Acceptance\n- First.\n\n## Acceptance\n- Second.\n\nThe job runs after merge.", True),
    ("## Acceptance\n- Works.\n\n**Required base files** listed below; it goes live once merged.", False),
    ("## Acceptance\n- Works.\n\n## Files\n- `a.py`\n\n## Checks\n- `pytest -q`", False),
    ("## Acceptance\n- Works.\n\n```\nafter merge\n```", False),
    ("Background: production traffic grew.\n\n## Acceptance\n- Works.", False),
    ("## Acceptance\n- Works.\n\n> Done when deployed to production.", True),
    (FORM.format("- Works.\n\n#### Later\n\nAfter merge it runs."), False),
    ("## Acceptance\n- Works.\n\n<details>\nafter merge\n</details>", True),
]


@pytest.mark.parametrize(("body", "refused"), MAIN_REFUSED)
def test_intake_never_admits_an_acceptance_main_refused(body: str, refused: bool) -> None:
    """Seven review rounds of praxis PR 255 each found a section boundary that let intake admit an
    after-merge line main refused. The check reads a superset of the lines main read, so whatever
    main refused stays refused."""
    assert issue_spec.acceptance_outside_pull_request(body) or not refused


@pytest.mark.parametrize(("acceptance", "expected"), [
    ("## Acceptance\n- one\n\n**Required base files are unchanged.**\n\nTwo.",
     ["- one", "**Required base files are unchanged.**", "Two."]),
    ("## Acceptance\n- one\n\n**Required base files** stay as they are.\n\n- two",
     ["- one", "**Required base files** stay as they are.", "- two"]),
    ("## Acceptance\n- one\n\n**Required base files:**\n- `b.py`", ["- one"]),
    ("## Acceptance\n- one\n\n### Required base files\n- `b.py`", ["- one"]),
])
def test_only_the_whole_required_base_files_label_ends_the_reviewed_lines(
    acceptance: str, expected: list[str],
) -> None:
    """Review of praxis PR 255: any paragraph beginning `**Required base files` cut the declared
    Acceptance, hiding the criteria after it from review. Only the full label or a heading cuts it."""
    assert _reviewed(MARKDOWN.format(acceptance)) == expected


def test_every_acceptance_section_is_reviewed_in_order() -> None:
    """Review of praxis PR 255: an earlier `### Acceptance` claimed the section, and a later
    `## Acceptance` was dropped from review entirely. Every Acceptance section is read, in order."""
    body = MARKDOWN.format("### Acceptance\n- First.\n\n## Acceptance\n- Second.\n\n"
                           "The job runs after merge.")
    assert _reviewed(body) == ["- First.", "- Second.", "The job runs after merge."]
    assert issue_spec.acceptance_outside_pull_request(body) == "The job runs after merge."


def test_a_test_only_the_checks_name_is_one_the_draft_must_hold() -> None:
    """2026-12-25: the test an issue asked for stood in its Checks alone, so its absence was never told."""
    assert issue_spec.named_tests(["test_first"], [
        "pytest -q tests/test_x.py::test_added[test_one] tests/test_y.py::TestKept::test_c",
        "pytest 'tests/test_x.py::test_added[tests/test_z.py::test_two]'",
        "pytest tests/test_z.py", "pytest -k test_part"]) == ["test_first", "test_added", "test_c"]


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


@pytest.mark.parametrize(("opening", "closing", "checks", "context"), [
    # A four-space-indented opener is an indented code block, which the next heading ends.
    ("    ```", "    ```", ["fake"], "```text"),
    # A longer closing fence closes a shorter opener.
    ("```", "````", DEFAULT_CHECKS, "```text\n## Checks\n`fake`\n````"),
])
def test_a_heading_github_renders_is_never_lost_to_a_misread_fence(
    opening: str, closing: str, checks: list[str], context: str,
) -> None:
    body = f"{opening}text\n## Checks\n`fake`\n{closing}\n## Acceptance\nExample\n"
    row = issue_spec.specification(
        body, 1, tracker_key=TRACKER, target=APP, default_checks=DEFAULT_CHECKS,
    )
    assert row.checks == checks
    assert row.acceptance == ["Example", issue_spec.ISSUE_CONTEXT + context]


def test_a_bold_label_opens_a_section_on_any_line_of_a_paragraph_but_not_inside_a_list() -> None:
    body = "**Repo:** app\n**Checks:** `pytest`\n\n- **Files:** `nested.py`\n\n**Acceptance**: Works\n"
    row = issue_spec.specification(body, 1, tracker_key=TRACKER, target=APP)
    assert (row.files, row.checks) == ([], ["pytest", "nested.py"])
    assert row.acceptance == ["Works", issue_spec.ISSUE_CONTEXT + "**Repo:** app"]


def test_the_operator_preparer_heading_is_dropped_from_context_and_its_text_kept() -> None:
    body = "## Prepared by a drafter on day 1\nWhy it matters.\n## Acceptance\nWorks\n"
    kept = issue_spec.specification(body, 1, tracker_key=TRACKER, target=APP, default_checks=DEFAULT_CHECKS)
    assert kept.acceptance[1] == (
        f"{issue_spec.ISSUE_CONTEXT}## Prepared by a drafter on day 1\nWhy it matters."
    )
    dropped = issue_spec.specification(
        body, 1, tracker_key=TRACKER, target=APP, default_checks=DEFAULT_CHECKS,
        preparer_heading="Prepared by ",
    )
    assert dropped.acceptance[1] == issue_spec.ISSUE_CONTEXT + "Why it matters."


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


def test_an_operator_generated_file_is_never_a_declared_file_to_edit() -> None:
    body = (
        "## Files\n- `scripts/a.py`\n- `.cache/baseline.json` (remove its entries)\n"
        "- `sub/.cache/baseline.json`\n## Acceptance\nscripts/a.py passes type checking\n"
    )
    note = "The baseline is generated: do not edit it."
    generated = {".cache/baseline.json": note}
    row = issue_spec.specification(
        body, 1, tracker_key=TRACKER, target=APP, default_checks=DEFAULT_CHECKS, generated_files=generated,
    )
    assert row.files == ["scripts/a.py"]
    assert row.acceptance == ["scripts/a.py passes type checking", note]
    unconfigured = issue_spec.specification(
        body, 1, tracker_key=TRACKER, target=APP, default_checks=DEFAULT_CHECKS,
    )
    assert unconfigured.files == ["scripts/a.py", ".cache/baseline.json", "sub/.cache/baseline.json"]
    files_only = issue_spec.specification(
        "## Files\n- `scripts/a.py`\n", 2, tracker_key=TRACKER, target=APP, default_checks=DEFAULT_CHECKS,
        generated_files=generated,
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


def test_an_issue_the_earlier_filer_marked_is_read_from_its_body_not_refused_as_a_replacement() -> None:
    """The earlier filer wrote `<!-- praxis-refile:<n>:<64-hex digest> -->` into issues still open.
    The digest names no stored record, so reading it as a replacement key would refuse every one of
    them as record_missing; they are read from their bodies, and only the new marker is a key."""
    body = ("## Files\n`example.py`\n## Checks\n`pytest`\n## Acceptance\nWorks\n\nReplaces #7.\n"
            f"<!-- praxis-refile:7:{'d' * 64} -->")
    row = issue_spec.specification(body, 9, tracker_key=TRACKER, target=APP)
    assert (row.files, row.checks) == (["example.py"], ["pytest"])
    assert row == issue_spec.specification(body.replace("praxis-refile", "unrelated"), 9,
                                           tracker_key=TRACKER, target=APP)
    marker = issue_spec.refile_marker(7, "d" * 64)
    keyed = issue_spec.specification(marker, 9, tracker_key=TRACKER, target=APP)
    assert keyed != row and keyed == Issue.from_refile(TRACKER, 9, "d" * 64)


def test_exported_contract_refuses_unknown_fields_and_ignored_markdown_metadata() -> None:
    form = issue_spec.issue_form(
        "```text\nSize: 99\n```\n\n## Files\n- `src/new.py` (create)\n\n"
        "## Checks\n- `pytest -q`\n\n## Acceptance\nWorks",
        APP,
    )
    model = issue_spec.IssueContract
    assert model.model_validate(form).size.effective == 1
    assert model.model_json_schema()["additionalProperties"] is False
    with pytest.raises(ValueError, match="extra_forbidden"):
        model.model_validate({**form, "unknown": True})
    assert not issue_spec.repo_lines("```text\nRepo: example/worker\n```", repo_org="example")
