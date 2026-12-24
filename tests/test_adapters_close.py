"""Found-done claims, the close command, and agent jobs that propose a split."""
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from adapter_support import (
    CLOSE_TOOL,
    GREEN,
    GREEN_DOCUMENT,
    JOB,
    SPLIT,
    Repository,
    agent_job,
    events,
    git,
    payload,
)
from adapter_support import repository as repository
from adapter_support import stub_client as _stub_client

from praxis.adapters import (
    PROPOSAL_REVIEW,
    GitAdapters,
    ran,
)
from praxis.records import GatePassed
from praxis.run import unproven


def done(evidence: str, *locations: tuple[str, int, int], commits: tuple[str, ...] = (),
         pulls: tuple[int, ...] = (), tests: tuple[str, ...] = ()) -> str:
    """A drafter's whole answer as a typed done claim (`records.DoneClaim`)."""
    return json.dumps({"action": "done", "evidence": evidence, "commits": list(commits), "pulls": list(pulls),
                       "tests": list(tests),
                       "locations": [{"path": p, "startLine": a, "endLine": b} for p, a, b in locations]})


EXAMPLE_DONE = done("example.txt:1 already says it", ("example.txt", 1, 1))


def found_done_draft(adapter: GitAdapters, answer: str) -> tuple[dict[str, Any], dict[str, Any]]:
    adapter.config["close_command"] = CLOSE_TOOL
    adapter.models["codex"]["draft_argv"] = events(answer)
    p = payload()
    p.update(lane="codex", run_id="test-run", tracker_repo="tracker", tracker_issue=1)
    return p, adapter.invoke("draft", p)


def test_found_done_evidence_is_read_from_the_base_with_the_commit_that_made_it(
    repository: Repository,
) -> None:
    """A done claim's location is read at the base and `git blame` names the commit behind it, so the
    claim carries a commit even when the drafter could not run git (a CLI drafter has no shell)."""
    adapter, repo, _ = repository
    _, result = found_done_draft(adapter, EXAMPLE_DONE)
    found = result["found_done"]
    assert result["pushed"] is False and result["base"] == git(repo, "rev-parse", "origin/stage")
    assert found["locations"] == ["example.txt:1"] and found["excerpts"] == ["example.txt:1: before"]
    assert found["commits"] == [git(repo, "rev-parse", "--short=12", "HEAD") + " initial"]


def test_found_done_cites_a_test_and_a_pull_request(repository: Repository) -> None:
    adapter, repo, _ = repository
    (repo / "test_x.py").write_text("import os\n\n\ndef test_it():\n    assert True\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "test")
    git(repo, "push", "origin", "HEAD:stage")
    _, result = found_done_draft(adapter, done("test_it covers it", ("test_x.py", 4, 5), pulls=(42,)))
    assert result["found_done"]["locations"] == ["test_x.py:4-5"]
    assert result["found_done"]["pulls"] == ["#42"]
    assert "test_x.py:4: def test_it():" in result["found_done"]["excerpts"]


#: A landing gate that selects tests by change, as a diff-scoped gate does: it writes pytest's
#: report-log (`{report_log}`) for each test file changed between `{base}` and `{head}`, so at
#: base == head it runs nothing and still exits 0.
SELECTING_GATE = [sys.executable, "-c", (
    "import json, subprocess, sys\n"
    "base, head, out = sys.argv[1:]\n"
    "changed = subprocess.run(['git', 'diff', '--name-only', base, head], capture_output=True,"
    " text=True, check=True).stdout.split()\n"
    "lines = [{'$report_type': 'SessionStart', 'pytest_version': '9'}]\n"
    "for path in changed:\n"
    "    if path.startswith('test_'):\n"
    "        for when in ('setup', 'call', 'teardown'):\n"
    "            lines.append({'$report_type': 'TestReport', 'nodeid': path + '::test_it', 'when': when,"
    " 'outcome': 'passed', 'location': [path, 3, 'test_it'], 'longrepr': None})\n"
    "lines.append({'$report_type': 'SessionFinish', 'exitstatus': 0})\n"
    "open(out, 'w').write(''.join(json.dumps(line) + '\\n' for line in lines))\n"
    f"print({GREEN_DOCUMENT!r})\n"),
    "{base}", "{head}", "{report_log}"]


def test_found_done_is_checked_over_the_change_its_evidence_names(repository: Repository) -> None:
    """A done claim's gate runs from the commit before its evidence (`since`) to the base, never over
    an empty range: a gate that selects by change then runs the cited test, and the check reports it
    from the gate's report-log, so the runner can tell the claim is proven (`run.unproven`)."""
    adapter, repo, _ = repository
    (repo / "test_x.py").write_text("import os\n\n\ndef test_it():\n    assert True\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "test")
    git(repo, "push", "origin", "HEAD:stage")
    adapter.config["routes"]["example/project"]["check"] = SELECTING_GATE
    p, result = found_done_draft(adapter, done("test_it covers it", ("test_x.py", 4, 5),
                                               tests=("test_x.py::test_it", "test_x.py::test_it")))
    found, base = result["found_done"], result["base"]
    assert found["tests"] == ["test_x.py::test_it"]
    assert found["since"] == git(repo, "rev-parse", "HEAD^") != base
    p.update(head=base, base=base, found_done=found)
    check = adapter.invoke("check", p)
    assert check == {"head": base, "passed": True, "measures": {}, "since": found["since"],
                     "changed": True, "selected": 1, "tests": {"test_x.py::test_it": "passed"}}
    assert unproven(found, base, check) is None
    # The same gate over base..base, as every found-done check ran before: green, and it ran nothing.
    empty = {**found, "since": base}
    check = adapter.invoke("check", {**p, "found_done": empty})
    assert (check["passed"], check["selected"]) == (True, 0)
    assert unproven(empty, base, check) == "no_diff"


def test_done_unproven_no_diff_when_the_evidence_commit_has_no_parent(repository: Repository) -> None:
    """Evidence resting on a root commit leaves no commit to check from: the range is empty."""
    adapter, _, _ = repository
    p, result = found_done_draft(adapter, done("example.txt:1 says it", ("example.txt", 1, 1),
                                               tests=("test_x.py::test_it",)))
    base, found = result["base"], result["found_done"]
    assert found["since"] == base
    check = adapter.invoke("check", {**p, "head": base, "base": base, "found_done": found})
    assert unproven(found, base, check) == "no_diff"


def test_empty_tree_diff_refuses_done(repository: Repository) -> None:
    adapter, repo, _ = repository
    (repo / "test_x.py").write_text("def test_it():\n    assert True\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Add a test")
    since = git(repo, "rev-parse", "HEAD")
    git(repo, "commit", "--allow-empty", "-m", "Keep the same tree")
    git(repo, "push", "origin", "HEAD:stage")
    cited = "test_x.py::test_it"
    report = "".join(phase(cited, when, "passed") + "\n" for when in ("setup", "call", "teardown"))
    adapter.config["routes"]["example/project"]["check"] = [
        sys.executable, "-c",
        "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2]); " + GREEN,
        "{report_log}", report,
    ]
    p, result = found_done_draft(adapter, done("test_it passes", ("test_x.py", 1, 2), tests=(cited,)))
    base, found = result["base"], {**result["found_done"], "since": since}
    assert since != base
    p.update(head=base, base=base, found_done=found, comment="Found done.")
    check = adapter.invoke("check", p)
    assert (check["passed"], check["changed"], check["tests"]) == (True, False, {cited: "passed"})
    assert unproven(found, base, check) == "no_diff"
    assert adapter.invoke("close", {**p, "check": check}) == {"closed": False, "reason": "no_diff"}


def test_done_unproven_no_test_report_when_the_gate_writes_none(repository: Repository) -> None:
    """A route whose gate takes no `{report_log}` proves no test ran: green, and not proof."""
    adapter, repo, _ = repository
    (repo / "test_x.py").write_text("def test_it():\n    assert True\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "test")
    git(repo, "push", "origin", "HEAD:stage")
    p, result = found_done_draft(adapter, done("test_it", ("test_x.py", 1, 2), tests=("test_x.py::test_it",)))
    p.update(head=result["base"], base=result["base"], found_done=result["found_done"])
    check = adapter.invoke("check", p)
    assert check["passed"] is True and check["report"] == "the gate wrote no report-log"
    assert unproven(result["found_done"], result["base"], check) == "no_test_report"


def phase(nodeid: str, when: str, outcome: str, **extra: object) -> str:
    return json.dumps({"$report_type": "TestReport", "nodeid": nodeid, "when": when, "outcome": outcome,
                       "duration": 0.1, **extra})


def test_the_report_log_is_read_only_as_its_record() -> None:
    """Each test's outcome comes from pytest's report-log lines alone: a call that passed with no
    failed phase is a pass, a failed teardown fails it, an unexpected pass of an expected failure is
    not a pass, and a test that skipped never ran its call. A line off its record refuses the whole
    report (fail closed), and nothing else in the gate's output is read."""
    report = "\n".join([
        json.dumps({"$report_type": "SessionStart", "pytest_version": "9.1"}),
        json.dumps({"$report_type": "CollectReport", "nodeid": "", "outcome": "passed", "result": []}),
        phase("t.py::a", "setup", "passed"), phase("t.py::a", "call", "passed"),
        phase("t.py::a", "teardown", "passed"),
        phase("t.py::b", "call", "passed"), phase("t.py::b", "teardown", "failed"),
        phase("t.py::c", "call", "passed", wasxfail="flaky"),
        phase("t.py::d", "setup", "skipped"),
        json.dumps({"$report_type": "WarningMessage", "message": "w"}),
        json.dumps({"$report_type": "SessionFinish", "exitstatus": 1}),
    ])
    assert ran(report) == {"t.py::a": "passed", "t.py::b": "failed", "t.py::c": "xpassed",
                           "t.py::d": "skipped"}
    assert ran("") == {}
    for line in ("tests passed: t.py::a", json.dumps({"$report_type": "Unknown"}),
                 phase("t.py::a", "call", "PASSED"), ""):
        refused = ran("\n".join([phase("t.py::a", "call", "passed"), line,
                                  phase("t.py::b", "call", "passed")]))
        assert isinstance(refused, str) and refused.startswith("report-log refused: ")


@pytest.mark.parametrize("answer", [
    done("missing.py:4 already has it", ("missing.py", 4, 4), commits=("abc1234",)),
    done("example.txt:9 is past the end of the file", ("example.txt", 9, 9)),
    done("the base already meets the acceptance: example.txt:1, commit abc1234, PR #42"),
])
def test_done_evidence_not_verifiable_is_an_ordinary_needs_fix(repository: Repository, answer: str) -> None:
    """Fail closed: a claim with no location that exists at the base is never sent for review, and
    locations, commits or pull requests named only in its evidence text are never read."""
    adapter, _, _ = repository
    _, result = found_done_draft(adapter, answer)
    assert "found_done" not in result
    assert result["reason"].startswith("draft made no changes: the drafter gave no reason")
    assert result["reason"].endswith(
        "; done evidence not verifiable: a location at this base, a commit or pull request")


@pytest.mark.parametrize("answer", [
    "I read the files.\n" + EXAMPLE_DONE,
    "```json\n" + EXAMPLE_DONE + "\n```",
    "NO-CHANGE: done: example.txt:1 already says it",
    EXAMPLE_DONE.replace('"startLine": 1', '"startLine": "1"'),
])
def test_a_done_claim_in_prose_or_off_its_contract_closes_nothing(
    repository: Repository, answer: str
) -> None:
    """The done claim is the drafter's whole answer, validated as `records.DoneClaim`: one in prose
    or a fence, a NO-CHANGE line, or a claim off its schema is no claim, and nothing is read out of it."""
    adapter, _, _ = repository
    _, result = found_done_draft(adapter, answer)
    assert "found_done" not in result and result["pushed"] is False
    assert result["reason"].startswith("draft made no changes: ")


def test_found_done_review_is_of_the_base_with_the_claim_and_no_diff(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    p, result = found_done_draft(adapter, EXAMPLE_DONE)
    p.update(head=result["base"], base=result["base"], found_done=result["found_done"],
             draft_family="openai", reviewer="claude-api")
    seen: list[str] = []

    def handle(messages: list[dict[str, Any]]) -> dict[str, Any]:
        seen.append(str(messages[0]["content"]))
        return {"content": [{"type": "tool_use", "name": "verdict", "input": {
            "head": p["head"], "verdict": "pass", "reason": "line 1 says it", "findings": []}}],
            "usage": {}, "model": "m"}

    _stub_client(adapter, monkeypatch, handle)
    review = adapter.invoke("review", p)
    assert (review["verdict"], review["head"], review["family"]) == ("pass", result["base"], "anthropic")
    assert seen[0].startswith("A drafter claims this issue needs no change") and "Diff:" not in seen[0]
    assert "example.txt:1: before" in seen[0]
    with pytest.raises(ValueError, match="a found-done or proposal review is of the base itself"):
        adapter.invoke("review", {**p, "head": "d" * 40})


def test_found_done_close_sends_the_tracker_issue_and_comment_to_the_close_command(
    repository: Repository,
) -> None:
    adapter, repo, _ = repository
    (repo / "test_x.py").write_text("def test_it():\n    assert True\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Add a test")
    git(repo, "push", "origin", "HEAD:stage")
    adapter.config["routes"]["example/project"]["check"] = SELECTING_GATE
    p, result = found_done_draft(adapter, done("test_it passes", ("test_x.py", 1, 2),
                                               tests=("test_x.py::test_it",)))
    p.update(head=result["base"], base=result["base"], found_done=result["found_done"],
             comment="Found already done.")
    p["check"] = adapter.invoke("check", p)
    assert adapter.invoke("close", p)["closed"] is True
    sent = json.loads((Path(adapter.config["worktrees"]) / "closed.json").read_text())
    assert sent == {"repo": "tracker", "issue": 1, "comment": "Found already done."}


def test_no_close_command_configured_refuses_to_close_and_never_claims_found_done(
    repository: Repository,
) -> None:
    adapter, _, _ = repository
    p, result = found_done_draft(adapter, EXAMPLE_DONE)
    del adapter.config["close_command"]
    with pytest.raises(Exception, match="no close command configured"):
        adapter.invoke("close", {**p, "head": result["base"], "comment": "x"})
    assert "found_done" not in adapter.invoke("draft", {**payload(), "claim": "second-claim"})


def test_an_agent_job_is_briefed_with_its_stop_and_proposes_a_split_without_pushing(
    repository: Repository,
) -> None:
    adapter, repo, remote = repository
    _, result = agent_job(adapter, json.dumps(SPLIT))
    offer = result["proposal"]
    assert offer["action"] == "split" and offer["reason"] == SPLIT["reason"] and result["pushed"] is False
    assert [item["title"] for item in offer["issues"]] == ["Return the total", "Check the input"]
    assert offer["issues"][0]["body"] == (
        "Repo: example/project\n\n## Files\n- `example.txt`\n\n## Checks\n- `example.txt`\n\n"
        "## Acceptance\nDone when the file `example.txt` has this result: line 1 equals 42\n\n"
        "### Implementation\n- `example.txt`: Write the total on line 1"
    )
    assert result["base"] == git(repo, "rev-parse", "origin/stage")
    assert not git(remote, "branch", "--list", "praxis/*")
    prompt = (Path(adapter.config["worktrees"]) / "prompt.txt").read_text()
    assert prompt.startswith("This issue stopped for an agent. Do not implement it") and JOB in prompt
    assert "Implement only this issue" not in prompt


def test_agent_job_outside_the_drafters_complexities_is_not_refused(repository: Repository) -> None:
    """The draft complexity guard bounds drafts the runner pushes; an agent job pushes none."""
    adapter, _, _ = repository
    adapter.models["codex"]["draft"] = ["high"]
    _, result = agent_job(adapter, json.dumps(SPLIT))
    assert result["proposal"]["action"] == "split" and result["pushed"] is False


@pytest.mark.parametrize(("answer", "wrong"), [
    ("I could not decide.", "the answer is not one done claim or proposal: Invalid JSON"),
    ("I split it.\n" + json.dumps(SPLIT), "the answer is not one done claim or proposal: Invalid JSON"),
    (json.dumps({**SPLIT, "issues": SPLIT["issues"][:1]}), "a split of 1 issue(s)"),
    (json.dumps({**SPLIT, "action": "rewrite"}), "a rewrite of 2 issue(s)"),
    (json.dumps({**SPLIT, "issues": [{**SPLIT["issues"][0], "title": ""}, SPLIT["issues"][1]]}),
     "replacement title is missing or over its bound"),
])
def test_an_agent_job_with_no_valid_proposal_names_what_is_wrong(
    repository: Repository, answer: str, wrong: str
) -> None:
    adapter, _, _ = repository
    _, result = agent_job(adapter, answer)
    assert "proposal" not in result
    assert result["reason"].startswith(f"spec_blocked: proposal: {wrong}")


def test_record_shows_prose_is_not_an_acceptance_check(repository: Repository) -> None:
    adapter, _, _ = repository
    candidate = {**SPLIT["issues"][0], "acceptance": "A run record shows the total was produced"}
    _, result = agent_job(adapter, json.dumps({"action": "rewrite", "issues": [candidate]}))
    assert "proposal" not in result
    assert result["reason"].startswith("spec_blocked: proposal: the answer is not one done claim or "
                                       "proposal: rewrite.issues[0].acceptance")


def test_bundled_acceptance_requires_independent_issues(repository: Repository) -> None:
    adapter, _, _ = repository
    candidate = {**SPLIT["issues"][0], "acceptance": [row["acceptance"] for row in SPLIT["issues"]]}
    _, result = agent_job(adapter, json.dumps({"action": "rewrite", "issues": [candidate]}))
    assert "proposal" not in result
    assert result["reason"].startswith("spec_blocked: proposal: the answer is not one done claim or "
                                       "proposal: rewrite.issues[0].acceptance")


@pytest.mark.parametrize(("fields", "missing"), [
    ({"inputs": ["schemas/input.json"]}, "required input is missing at the base: schemas/input.json"),
    ({"changes": {}}, "missing writable files and implementation instructions"),
    ({"changes": {"example.txt": "Change the reader"}},
     "acceptance file is absent at the base and missing from changes: test_x.py"),
])
def test_consumer_code_not_writable_from_the_spec_names_the_missing_fact(
    repository: Repository, fields: dict[str, Any], missing: str,
) -> None:
    adapter, _, _ = repository
    candidate = {**SPLIT["issues"][1], **fields}
    _, result = agent_job(adapter, json.dumps({"action": "rewrite", "issues": [candidate]}))
    assert "proposal" not in result
    assert result["reason"].startswith(f"spec_blocked: proposal: {missing}")


def test_placeholder_file_paths_are_not_draftable(repository: Repository) -> None:
    adapter, _, _ = repository
    candidate = {**SPLIT["issues"][0], "changes": {"docs/<topic>/report.md": "Record the total"}}
    _, result = agent_job(adapter, json.dumps({"action": "rewrite", "issues": [candidate]}))
    assert "proposal" not in result
    assert "each change needs a concrete repository file" in result["reason"]


def test_a_split_cannot_assume_an_unfiled_sibling_supplies_its_input(repository: Repository) -> None:
    adapter, _, _ = repository
    producer = {**SPLIT["issues"][0], "changes": {"schema.json": "Define the total field"},
                "acceptance": {"kind": "file", "target": "schema.json", "expected": "total is an integer"}}
    consumer = {**SPLIT["issues"][1], "inputs": ["schema.json"]}
    _, result = agent_job(adapter, json.dumps({**SPLIT, "issues": [producer, consumer]}))
    assert "proposal" not in result
    assert "required input is missing at the base: schema.json" in result["reason"]


def test_a_proposal_cannot_require_an_edit_the_drafter_cannot_push(repository: Repository) -> None:
    adapter, _, _ = repository
    adapter.config["unpushable"] = [".github/workflows/"]
    candidate = {**SPLIT["issues"][0], "changes": {".github/workflows/ci.yml": "Add a required job"}}
    _, result = agent_job(adapter, json.dumps({"action": "rewrite", "issues": [candidate]}))
    assert "proposal" not in result
    assert "file is not writable by the drafter: .github/workflows/ci.yml" in result["reason"]


def test_an_unavailable_producer_fact_blocks_before_proposal_review(repository: Repository) -> None:
    adapter, _, _ = repository
    _, result = agent_job(adapter, "NO-CHANGE: blocked: missing the producer's version field and type")
    assert "proposal" not in result
    assert result["reason"].startswith("spec_blocked: the drafter says blocked: missing the producer's")


@pytest.mark.parametrize(("kind", "target", "expected"), [
    ("command", "python -m unittest test_reader", "exit status 0"),
    ("s3", "s3://example-bucket/check.json", "status equals ok"),
])
def test_proposal_keeps_the_command_or_object_key_and_result(
    repository: Repository, kind: str, target: str, expected: str,
) -> None:
    adapter, _, _ = repository
    candidate = {**SPLIT["issues"][0], "inputs": ["example.txt"],
                 "acceptance": {"kind": kind, "target": target, "expected": expected}}
    _, result = agent_job(adapter, json.dumps({"action": "rewrite", "issues": [candidate]}))
    body = result["proposal"]["issues"][0]["body"]
    assert f"Done when the {kind} `{target}` has this result: {expected}" in body
    assert "### Required base files\n- `example.txt`" in body


def test_an_agent_job_that_changes_files_is_refused_and_pushes_nothing(
    repository: Repository,
) -> None:
    adapter, _, remote = repository
    p = payload()
    p.update(lane="codex", run_id="test-run", job=JOB)
    result = adapter.invoke("draft", p)
    assert (result["pushed"], result["reason"]) == (False, "an agent job changed files")
    assert not git(remote, "branch", "--list", "praxis/*")


def test_an_agent_job_can_close_through_a_done_claim(repository: Repository) -> None:
    adapter, _, _ = repository
    _, result = agent_job(adapter, EXAMPLE_DONE)
    assert result["found_done"]["locations"] == ["example.txt:1"]


def test_a_proposal_review_is_of_the_base_with_the_stop_and_the_proposal(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    p, result = agent_job(adapter, json.dumps(SPLIT))
    p.update(head=result["base"], base=result["base"], proposal=result["proposal"],
             draft_family="openai", reviewer="claude-api")
    seen: list[str] = []

    def handle(messages: list[dict[str, Any]]) -> dict[str, Any]:
        seen.append(str(messages[0]["content"]))
        return {"content": [{"type": "tool_use", "name": "verdict", "input": {
            "head": p["head"], "verdict": "pass", "reason": "covers it", "findings": []}}],
            "usage": {}, "model": "m"}

    _stub_client(adapter, monkeypatch, handle)
    assert adapter.invoke("review", p)["verdict"] == "pass"
    assert seen[0].startswith("An agent proposes replacing this stopped issue") and "Diff:" not in seen[0]
    assert f"Stop: {JOB}" in seen[0] and "Return the total" in seen[0]


def test_a_proposal_reviews_ask_only_what_the_contract_leaves_open(repository: Repository) -> None:
    """The reproduction of the 2026-12-14 refusal class: a straight rewrite of a specification
    whose acceptance names a v1 schema and whose files do not exist at the base yet. The contract
    admits it (`proposal_issue`), and the old rubric let a reviewer refuse it for the bundling and
    for the open content, both of which the contract or the specification had already settled."""
    assert "Do not report those as findings" in PROPOSAL_REVIEW
    assert "Missing, bundled or unverifiable requirements are findings" not in PROPOSAL_REVIEW
    for settled in ("was already checked against the proposal contract", "exactly one structured acceptance",
                    "every listed input exists"):
        assert settled in PROPOSAL_REVIEW
    assert "answer the stop" in PROPOSAL_REVIEW and "cover the original acceptance" in PROPOSAL_REVIEW


def test_a_proposal_review_records_that_the_proposal_met_the_contract(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    p, result = agent_job(adapter, json.dumps(SPLIT))
    p.update(head=result["base"], base=result["base"], proposal=result["proposal"],
             draft_family="openai", reviewer="claude-api")
    _stub_client(adapter, monkeypatch, lambda messages: {
        "content": [{"type": "tool_use", "name": "verdict",
                     "input": {"head": p["head"], "verdict": "pass", "reason": "covers it",
                               "findings": []}}], "usage": {}, "model": "m"})
    assert adapter.invoke("review", p)["proposal_checked"] is True


@pytest.mark.parametrize("when", ["before_gate", "during_gate", "before_close"])
def test_found_done_gate_green_refuses_a_moved_current_base(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, when: str,
) -> None:
    adapter, repo, _ = repository
    p, result = found_done_draft(adapter, EXAMPLE_DONE)
    p.update(head=result["base"], base=result["base"], found_done=result["found_done"], comment="Found done.")

    def move() -> None:
        (repo / "example.txt").write_text("base advanced\n")
        git(repo, "add", ".")
        git(repo, "commit", "-m", "advance base")
        git(repo, "push", "origin", "HEAD:stage")
    if when == "before_gate":
        move()
    elif when == "during_gate":
        def gate(_route: dict[str, Any], _base: str, _head: str, _tree: Path,
                 report: Path | None = None) -> GatePassed:
            move()
            return GatePassed(outcome="green", steps=["tests"])
        monkeypatch.setattr(adapter, "gate", gate)
    check = adapter.invoke("check", p)
    if when == "before_close":
        assert check["passed"] is True
        p["check"] = check
        move()
        refused = adapter.invoke("close", p)
        assert refused["closed"] is False
        assert refused["reason"] == "found done base moved since draft"
    else:
        assert check["passed"] is False
        assert check["detail"] == "found done base moved since draft"
    assert not (Path(adapter.config["worktrees"]) / "closed.json").exists()


@pytest.mark.parametrize("check", [None, {"passed": False}, {"passed": True, "head": "f" * 40}])
def test_found_done_gate_green_requires_a_green_check_before_close(
    repository: Repository, check: object,
) -> None:
    adapter, _, _ = repository
    p, result = found_done_draft(adapter, EXAMPLE_DONE)
    p.update(head=result["base"], base=result["base"], found_done=result["found_done"],
             check=check, comment="x")
    with pytest.raises(Exception, match="found_done_gate_green requires a green check at the exact base"):
        adapter.invoke("close", p)
    assert not (Path(adapter.config["worktrees"]) / "closed.json").exists()
