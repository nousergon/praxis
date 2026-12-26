"""The draft step: drafters, their sessions, spend lines and no-change reasons, on real Git repositories."""
import json
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import URLError

import pytest
from adapter_support import (
    BOX,
    CHANGED,
    FINISH,
    GREEN,
    GREEN_DOCUMENT,
    MET,
    RED_GATE,
    RUBRIC,
    WRITE,
    Repository,
    credit_model,
    drafting,
    event_rows,
    events,
    git,
    payload,
    public_only,
    red_document,
)
from adapter_support import no_gate as _no_gate
from adapter_support import repository as _repository
from adapter_support import stub_client as _stub_client
from test_runner import MODELS, Adapters
from test_runner_ledger import READY, issue, later, requeue
from test_runner_ledger import ledger as _ledger

from praxis.adapters import (
    GitAdapters,
)
from praxis.chat import SpendLineReached
from praxis.credit_tools import DEADLINE
from praxis.ledger import Ledger
from praxis.process import CommandFailed, Refusal
from praxis.reasons import SETUP_FAILURE, SPEND_LINE_STOP, SPEND_SHARE_WAIT, THROTTLED_DEADLINE, code
from praxis.records import SHA, GatePassed
from praxis.review_findings import finding_test, finding_tests
from praxis.run import Runner

ledger = _ledger
repository = _repository


def test_a_draft_missing_a_named_test_is_red_before_the_landing_gate_runs(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _, remote = repository
    p = payload()
    p["specification"]["acceptance"] = ["Done when test_example_value_is_new passes."]
    gates: list[str] = []

    def gate(repo: str, route: dict[str, Any], base: str, head: str, tree: Path,
             regenerated: Path | None = None, declared: Sequence[str] = ()) -> GatePassed:
        gates.append(head)
        return _no_gate(repo, route, base, head, tree)

    monkeypatch.setattr(adapter, "gate", gate)
    result = adapter.invoke("draft", p)
    assert result["reason"].startswith(
        "draft checks red: named tests missing: test_example_value_is_new")
    assert result["pushed"] is False
    assert git(remote, "branch", "--list", "praxis/*") == ""
    assert gates == []
    assert adapter.gate_refusal is None and adapter.gate_reason_code is None
    assert adapter.gated_tests == []


#: A failed review round as the ledger keeps it (`Claim.review_failures`): one finding, its test given.
NAMED_FINDING: dict[str, Any] = {
    "message": "an empty input totals one", "trigger": "an empty input", "wrong_result": "total 1, not 0",
    "locations": [{"path": "example.txt", "startLine": 1, "endLine": 1}],
    "test": "test_an_empty_input_totals_zero"}


def test_a_redraft_without_the_test_named_for_a_review_finding_is_refused(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-12-25: a redraft failed review on the defect the round before had named, until the item's
    review rounds ran out. Each finding's named test is a required test of the next draft, refused
    by the named-test check before the landing gate runs."""
    adapter, _, remote = repository
    p = payload()
    p["review_failures"] = [{"verdict": "findings", "findings": [NAMED_FINDING]}]
    gates: list[str] = []

    def gate(repo: str, route: dict[str, Any], base: str, head: str, tree: Path,
             regenerated: Path | None = None, declared: Sequence[str] = ()) -> GatePassed:
        gates.append(head)
        return _no_gate(repo, route, base, head, tree)

    monkeypatch.setattr(adapter, "gate", gate)
    result = adapter.invoke("draft", p)
    assert result["reason"].startswith(
        "draft checks red: named tests missing: test_an_empty_input_totals_zero")
    assert result["pushed"] is False and gates == []
    assert git(remote, "branch", "--list", "praxis/*") == ""


RULED_FINDING = {**{k: v for k, v in NAMED_FINDING.items() if k != "test"}, "ruleId": "Empty-Input"}


@pytest.mark.parametrize(("finding", "name"), [
    (NAMED_FINDING, "test_an_empty_input_totals_zero"), (RULED_FINDING, finding_test(RULED_FINDING, 1))])
def test_a_redraft_adds_each_review_finding_test_in_a_test_file_the_issue_does_not_list(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, finding: dict[str, Any], name: str,
) -> None:
    """2026-12-25 (PR #254 review): with only a source file listed, a redraft could not add the test
    its finding required without changing a file outside Files. The drafter is told each required
    name, the reviewer's own or one derived from the finding, and that it may add test files; a
    draft that defines it in one reaches the landing gate."""
    adapter, _, _ = repository
    p = payload()
    p["specification"]["files"] = ["example.txt"]
    p["review_failures"] = [{"verdict": "findings", "findings": [finding]}]
    adapter.models["codex"]["draft_argv"] = drafting(
        "import sys; from pathlib import Path; prompt = sys.stdin.read(); "
        "Path('example.txt').write_text('after\\n'); Path('tests').mkdir(exist_ok=True); "
        f"Path('tests/test_example.py').write_text('def {name}(): pass\\n') "
        f"if {name!r} in prompt and 'any test module' in prompt else None")
    gates: list[str] = []

    def gate(repo: str, route: dict[str, Any], base: str, head: str, tree: Path,
             regenerated: Path | None = None, declared: Sequence[str] = ()) -> GatePassed:
        gates.append(head)
        return _no_gate(repo, route, base, head, tree)

    monkeypatch.setattr(adapter, "gate", gate)
    result = adapter.invoke("draft", p)
    assert "reason" not in result
    assert gates == [result["head"]]


@pytest.mark.parametrize("redraft", [
    "", "Path('tests/test_other.py').write_text('def test_an_empty_input_totals_zero(): pass\\n')"])
def test_a_review_finding_test_already_in_the_base_does_not_satisfy_the_redraft(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, redraft: str,
) -> None:
    """2026-12-25 (PR #254 review): a finding's test was satisfied by a def the base already had, so a
    redraft passed the gate without a test for its defect, also when it defined the name again in a
    new test module. The draft must add a name the whole base tree does not define."""
    adapter, repo, _ = repository
    (repo / "tests").mkdir()
    (repo / "tests" / "test_example.py").write_text("def test_an_empty_input_totals_zero():\n    pass\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "an earlier test")
    git(repo, "push", "origin", "main:stage")
    p = payload()
    p["review_failures"] = [{"verdict": "findings", "findings": [NAMED_FINDING]}]
    adapter.models["codex"]["draft_argv"] = drafting(
        f"from pathlib import Path; Path('example.txt').write_text('after\\n'); {redraft}")
    gates: list[str] = []

    def gate(repo: str, route: dict[str, Any], base: str, head: str, tree: Path,
             regenerated: Path | None = None, declared: Sequence[str] = ()) -> GatePassed:
        gates.append(head)
        return _no_gate(repo, route, base, head, tree)

    monkeypatch.setattr(adapter, "gate", gate)
    result = adapter.invoke("draft", p)
    assert result["reason"].startswith(
        "draft checks red: named tests not added by this draft: test_an_empty_input_totals_zero")
    assert result["pushed"] is False and gates == []


def test_a_review_finding_test_in_a_source_module_does_not_satisfy_the_redraft(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-12-25 (PR #254 review): a finding's test defined in a declared source module, which pytest
    never collects, passed the gate. Only a test module (test_*.py or *_test.py) counts."""
    adapter, _, _ = repository
    p = payload()
    p["specification"]["files"] = ["example.txt", "example.py"]
    p["review_failures"] = [{"verdict": "findings", "findings": [NAMED_FINDING]}]
    adapter.models["codex"]["draft_argv"] = drafting(
        "from pathlib import Path; Path('example.txt').write_text('after\\n'); "
        "Path('example.py').write_text('def test_an_empty_input_totals_zero(): pass\\n')")
    gates: list[str] = []

    def gate(repo: str, route: dict[str, Any], base: str, head: str, tree: Path,
             regenerated: Path | None = None, declared: Sequence[str] = ()) -> GatePassed:
        gates.append(head)
        return _no_gate(repo, route, base, head, tree)

    monkeypatch.setattr(adapter, "gate", gate)
    result = adapter.invoke("draft", p)
    assert result["reason"].startswith(
        "draft checks red: named tests not added by this draft: test_an_empty_input_totals_zero")
    assert gates == []


#: Text that spells a finding's test without defining it: a string literal and a comment.
SPELLED = ('TEXT = "def test_an_empty_input_totals_zero(): pass"\n'
           "# def test_an_empty_input_totals_zero(): pass\n")


def test_a_def_in_a_base_string_or_comment_does_not_block_the_redraft(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-12-25 (PR #254 review): a textual match counted `def test_*` in a string literal the base
    held as a base test, so a finding naming it could never be satisfied and the item stuck. Only a
    parsed function definition counts: a draft adding the real test reaches the landing gate."""
    adapter, repo, _ = repository
    (repo / "tests").mkdir()
    (repo / "tests" / "test_strings.py").write_text(SPELLED)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "a test module that spells the name")
    git(repo, "push", "origin", "main:stage")
    p = payload()
    p["review_failures"] = [{"verdict": "findings", "findings": [NAMED_FINDING]}]
    adapter.models["codex"]["draft_argv"] = drafting(
        "from pathlib import Path; Path('example.txt').write_text('after\\n'); "
        "Path('tests/test_example.py').write_text("
        "'class TestEmpty:\\n    def test_an_empty_input_totals_zero(self): pass\\n')")
    gates: list[str] = []

    def gate(repo: str, route: dict[str, Any], base: str, head: str, tree: Path,
             regenerated: Path | None = None, declared: Sequence[str] = ()) -> GatePassed:
        gates.append(head)
        return _no_gate(repo, route, base, head, tree)

    monkeypatch.setattr(adapter, "gate", gate)
    result = adapter.invoke("draft", p)
    assert "reason" not in result and gates == [result["head"]]


def test_a_finding_test_only_in_a_draft_comment_or_string_is_missing(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-12-25 (PR #254 review): a new test module spelling the finding's test only in a comment
    or a string passed the named-test check, so the gate went green without the regression test."""
    adapter, _, _ = repository
    p = payload()
    p["review_failures"] = [{"verdict": "findings", "findings": [NAMED_FINDING]}]
    adapter.models["codex"]["draft_argv"] = drafting(
        "from pathlib import Path; Path('example.txt').write_text('after\\n'); "
        f"Path('tests').mkdir(exist_ok=True); Path('tests/test_example.py').write_text({SPELLED!r})")
    gates: list[str] = []

    def gate(repo: str, route: dict[str, Any], base: str, head: str, tree: Path,
             regenerated: Path | None = None, declared: Sequence[str] = ()) -> GatePassed:
        gates.append(head)
        return _no_gate(repo, route, base, head, tree)

    monkeypatch.setattr(adapter, "gate", gate)
    result = adapter.invoke("draft", p)
    assert result["reason"].startswith(
        "draft checks red: named tests missing: test_an_empty_input_totals_zero")
    assert gates == []


def test_a_finding_test_outside_the_gate_test_roots_does_not_satisfy_the_redraft(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-12-25 (PR #254 review): a test module outside the roots the repository's CI collects
    (`gate.test_roots`) satisfied a finding's test though no run ever collects it."""
    adapter, _, _ = repository
    adapter.config["routes"]["example/project"]["gate"] = {"steps": ["tests"], "test_roots": ["tests/"]}
    p = payload()
    p["review_failures"] = [{"verdict": "findings", "findings": [NAMED_FINDING]}]
    adapter.models["codex"]["draft_argv"] = drafting(
        "from pathlib import Path; Path('example.txt').write_text('after\\n'); "
        "Path('test_example.py').write_text('def test_an_empty_input_totals_zero(): pass\\n')")
    gates: list[str] = []

    def gate(repo: str, route: dict[str, Any], base: str, head: str, tree: Path,
             regenerated: Path | None = None, declared: Sequence[str] = ()) -> GatePassed:
        gates.append(head)
        return _no_gate(repo, route, base, head, tree)

    monkeypatch.setattr(adapter, "gate", gate)
    result = adapter.invoke("draft", p)
    assert result["reason"].startswith(
        "draft checks red: named tests not added by this draft: test_an_empty_input_totals_zero")
    assert gates == []


def test_two_review_findings_of_one_rule_require_distinct_tests() -> None:
    """2026-12-25 (PR #254 review): a name derived from `ruleId` alone was shared by two findings of
    one rule, so the second redraft passed on the first's test. Each derived name carries the item
    and the finding instance, and is the same in every later round."""
    other = {**RULED_FINDING, "locations": [{"path": "example.txt", "startLine": 2, "endLine": 2}]}
    names, unnamed = finding_tests([{"findings": [RULED_FINDING]}, {"findings": [other]}], 1)
    assert unnamed == 0 and len(names) == 2 and names[0] != names[1]
    assert all(name.startswith("test_review_empty_input_1_") for name in names)
    assert finding_test(RULED_FINDING, 2) != names[0]
    assert finding_test(dict(RULED_FINDING), 1) == names[0]


def test_a_review_finding_that_names_no_test_does_not_block_the_redraft(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
) -> None:
    """A finding with no test name and no identifier fails open, alone: the draft reaches the landing
    gate, and the drafter logs how many findings named no test."""
    adapter, _, _ = repository
    p = payload()
    p["review_failures"] = [{"verdict": "findings", "findings": [
        {k: v for k, v in NAMED_FINDING.items() if k != "test"}]}]
    gates: list[str] = []

    def gate(repo: str, route: dict[str, Any], base: str, head: str, tree: Path,
             regenerated: Path | None = None, declared: Sequence[str] = ()) -> GatePassed:
        gates.append(head)
        return _no_gate(repo, route, base, head, tree)

    monkeypatch.setattr(adapter, "gate", gate)
    result = adapter.invoke("draft", p)
    assert "reason" not in result and gates == [result["head"]]
    logged = [json.loads(line) for line in capfd.readouterr().err.splitlines() if line.startswith("{")]
    assert any(line.get("step") == "review_finding_unnamed" for line in logged)


@pytest.mark.parametrize("defined_at", ["draft", "base", "repair"])
def test_a_draft_that_defines_every_named_test_reaches_the_landing_gate(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, defined_at: str,
) -> None:
    adapter, repo, remote = repository
    p = payload()
    p["specification"]["acceptance"] = ["Done when test_example_value_is_new passes."]
    p["specification"]["files"] = ["example.txt", "tests/test_example.py"]
    definition = "def test_example_value_is_new(): pass\n"
    if defined_at == "base":
        (repo / "tests").mkdir()
        (repo / "tests/test_example.py").write_text(definition)
        git(repo, "add", ".")
        git(repo, "commit", "-m", "existing test")
        git(repo, "push", "origin", "HEAD:stage")
        adapter.models["codex"]["draft_argv"] = drafting(
            "from pathlib import Path; Path('example.txt').write_text('after')",
            leaving({"tests/test_example.py": "the base already defines the named test"}))
    else:
        adapter.models["codex"]["draft_argv"] = drafting(
            "import sys; from pathlib import Path; prompt = sys.stdin.read(); "
            "Path('example.txt').write_text('after\\n'); Path('tests').mkdir(exist_ok=True); "
            f"Path('tests/test_example.py').write_text({definition!r}) "
            f"if {defined_at == 'draft'!r} or 'gate is red on them' in prompt else None")
    gates: list[str] = []

    def gate(repo: str, route: dict[str, Any], base: str, head: str, tree: Path,
             regenerated: Path | None = None, declared: Sequence[str] = ()) -> GatePassed:
        gates.append(head)
        return _no_gate(repo, route, base, head, tree)

    monkeypatch.setattr(adapter, "gate", gate)
    result = adapter.invoke("draft", p)
    assert "reason" not in result
    assert gates == [result["head"]]
    assert git(remote, "rev-parse", result["branch"]) == result["head"]


def test_a_draft_that_fixes_a_recorded_error_commits_a_smaller_baseline(repository: Repository) -> None:
    """The repository's CI never rewrites its type checker's baseline and fails on an entry the code
    no longer produces: a draft with 0 errors and 14 such entries exited 3 there. The baseline the
    green gate run shrank (`process.REGENERATED`) is committed into the one draft commit before the push,
    and is no issue file; a file the draft does not track is never added."""
    adapter, repo, remote = repository
    baseline = ".basedpyright/baseline.json"
    recorded = {"files": {"./a.py": [{"code": "reportAssignmentType"}],
                          "./b.py": [{"code": "reportCallIssue"}]}}
    (repo / ".basedpyright").mkdir()
    (repo / baseline).write_text(json.dumps(recorded))
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "baseline")
    git(repo, "push", "-q", "origin", "HEAD:stage")
    base = git(repo, "rev-parse", "HEAD")
    shrunk = json.dumps({"files": {"./b.py": [{"code": "reportCallIssue"}]}})
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        "import os; from pathlib import Path; out = Path(os.environ['PRAXIS_REGENERATED']); "
        f"(out / '.basedpyright').mkdir(); (out / {baseline!r}).write_text({shrunk!r}); "
        f"(out / 'new.txt').write_text('x'); print({GREEN_DOCUMENT!r})"]
    result = adapter.invoke("draft", payload())
    assert "reason" not in result
    assert git(remote, "show", f"{result['head']}:{baseline}") == shrunk
    assert git(remote, "show", f"{result['head']}:example.txt") == "after"
    assert git(remote, "rev-parse", f"{result['head']}^") == base
    assert git(remote, "diff", "--name-only", base, result["head"]).split() == [baseline, "example.txt"]


def test_a_listed_file_left_unchanged_is_sent_back_for_the_drafter_to_finish(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _, remote = repository
    p = payload()
    p["specification"]["files"] = ["example.txt", "second.txt"]
    adapter.models["codex"]["draft_argv"] = drafting(
        "import sys; from pathlib import Path; prompt = sys.stdin.read(); "
        "Path('example.txt').write_text('after\\n'); "
        "Path('second.txt').write_text('done\\n') if 'untouched_files' in prompt else None")

    monkeypatch.setattr(adapter, "gate", _no_gate)
    result = adapter.invoke("draft", p)
    assert "reason" not in result
    assert git(remote, "rev-parse", result["branch"]) == result["head"]


def test_draft_outside_issue_files_is_refused_before_push(repository: Repository) -> None:
    adapter, _, remote = repository
    adapter.models["codex"]["draft_argv"] = [
        sys.executable, "-c", "from pathlib import Path; "
        "Path('outside.txt').write_text('bad'); Path('also.txt').write_text('bad')"]
    p = payload()
    assert adapter.invoke("draft", p) == {
        "drafted": False, "pushed": False, "family": "openai",
        "reason": "out_of_scope_files: draft changed 2 file(s) outside the issue files: also.txt, "
                  "outside.txt"}
    assert git(remote, "branch", "--list", "praxis/*") == ""


def leaving(reasons: dict[str, str]) -> str:
    """A change answer (`records.ChangeAnswer`) naming each listed file it leaves unchanged, with why."""
    return json.dumps({"action": "change", "rubric": RUBRIC, "untouched": reasons})


def with_old_module(repo: Path) -> dict[str, Any]:
    (repo / "old.py").write_text("x = 1\n")
    git(repo, "add", "old.py")
    git(repo, "commit", "-m", "old module")
    git(repo, "push", "origin", "HEAD:stage")
    p = payload()
    p["specification"]["files"] = ["example.txt", "old.py", "keep.txt"]
    return p


def test_a_draft_leaving_a_listed_file_untouched_without_a_reason_is_refused_before_push(
    repository: Repository,
) -> None:
    """2026-12-24: a draft that deleted none of the listed files changed one other line and landed."""
    adapter, repo, remote = repository
    p = with_old_module(repo)
    adapter.models["codex"]["draft_argv"] = drafting(
        "from pathlib import Path; Path('example.txt').write_text('after')")
    result = adapter.invoke("draft", p)
    assert (result["pushed"], result["reason"]) == (False, (
        "untouched_files: finish every listed file or say why it is untouched: 2 listed file(s) "
        "unchanged with no stated reason: old.py, keep.txt"))
    assert code(result["reason"]) == "untouched_files"
    assert git(remote, "branch", "--list", "praxis/*") == ""


def test_a_deletion_counts_and_a_stated_reason_rides_the_draft_to_review(repository: Repository) -> None:
    adapter, repo, _ = repository
    p = with_old_module(repo)
    adapter.models["codex"]["draft_argv"] = drafting(
        "from pathlib import Path; Path('example.txt').write_text('after'); Path('old.py').unlink()",
        leaving({"keep.txt": "it already holds the new value"}))
    result = adapter.invoke("draft", p)
    assert result["untouched"] == {"keep.txt": "it already holds the new value"}
    assert "old.py" not in git(repo, "ls-tree", "--name-only", result["head"]).split()


def test_a_draft_with_no_declared_files_is_bounded_by_the_route_gate_only(repository: Repository) -> None:
    adapter, repo, _ = repository
    adapter.models["codex"]["draft_argv"] = drafting(
        "from pathlib import Path; Path('outside.txt').write_text('fine')")
    p = payload()
    p["specification"]["files"] = []
    p.update(adapter.invoke("draft", p))
    assert "reason" not in p and git(repo, "show", p["head"] + ":outside.txt") == "fine"


def test_draft_cannot_redirect_host_git_to_worktree_metadata(repository: Repository) -> None:
    adapter, _, remote = repository
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        "from pathlib import Path; Path('.git').write_text('gitdir: evil\\n'); "
        "Path('example.txt').write_text('after')"]
    before = git(remote, "rev-parse", "stage")
    with pytest.raises(ValueError, match="metadata"):
        adapter.invoke("draft", payload())
    assert git(remote, "rev-parse", "stage") == before


def test_host_git_uses_registered_metadata_and_keeps_hooks(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    # A fresh adapter must revalidate against trusted repository registration.
    fresh = GitAdapters(adapter.config)
    captured: list[list[str]] = []
    command = fresh.command

    def observe(
        argv: list[str],
        cwd: Path,
        text: str = "",
        *,
        environment: dict[str, str] | None = None,
        timeout: float | None = None,
        deadline: float | None = None,
        raw: bool = False,
    ) -> str:
        captured.append(argv)
        return command(argv, cwd, text, environment=environment, timeout=timeout, deadline=deadline,
                        raw=raw)

    monkeypatch.setattr(fresh, "command", observe)
    fresh.pinned(p)
    worktree_commands = [argv for argv in captured if "--work-tree" in argv]
    assert worktree_commands and all("--git-dir" in argv for argv in worktree_commands)
    assert not any("core.hooksPath" in arg for argv in captured for arg in argv)


def test_credit_draft_gets_codex_review_only(repository: Repository) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    p.update(lane="claude-api", draft_family="anthropic", run_id="test-run", reviewer="codex")
    text = json.dumps({"head": p["head"], "verdict": "pass", "reason": "checked", "findings": [],
                       "acceptance": MET})
    events = [{"type": "item.completed", "item": {"type": "agent_message", "text": text}},
              {"type": "turn.completed", "usage": {"input_tokens": 8, "output_tokens": 4}}]
    adapter.models["codex"]["review_argv"] = [sys.executable, "-c", "print(" + repr(
        "\n".join(json.dumps(e) for e in events)) + ")"]
    result = adapter.invoke("review", p)
    assert result["family"] == "openai" and result["head"] == p["head"]
    assert result["usage"]["input_tokens"] == 8


def test_native_session_totals_all_completed_turns(repository: Repository) -> None:
    adapter, repo, _ = repository
    events = [{"type": "turn.completed", "usage": usage} for usage in (
        {"input_tokens": 8, "output_tokens": 4, "cached_input_tokens": 3},
        {"input_tokens": 10, "output_tokens": 2, "cached_input_tokens": 5})]
    argv = [sys.executable, "-c", "print(" + repr(
        "\n".join(json.dumps(e) for e in events)) + ")"]
    adapter.models["codex"]["review_argv"] = argv
    _, usage = adapter.native_call("codex", repo, "test", payload(), "review")
    assert usage == {"input_tokens": 18, "output_tokens": 6, "cache_read_input_tokens": 8}
    # The turn cap is gone, so the session's turns and its largest turn are measured instead.
    receipt = json.loads(next(Path(adapter.config["trace_spool"]).glob("*.json")).read_text())
    assert (receipt["turns"], receipt["max_turn_output_tokens"]) == (2, 4)


def test_credit_draft_tools_produce_a_real_isolated_git_commit(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, repo, _ = repository
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    replies: list[dict[str, Any]] = [
        {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "edit", "name": "write_file",
            "input": {"path": "example.txt", "content": "credit change"}}]},
        FINISH,
    ]
    sent: list[str] = []

    def handle(messages: list[dict[str, Any]]) -> dict[str, Any]:
        sent.append(str(messages[0]["content"]))
        return replies.pop(0)

    _stub_client(adapter, monkeypatch, handle)
    result = adapter.invoke("draft", p)
    assert result["family"] == "anthropic"
    # The credit drafter gets the same edit surface as every drafter, not a bare specification.
    assert "Change only what this list allows" in sent[0] and "- example.txt" in sent[0]
    assert git(repo, "show", result["head"] + ":example.txt") == "credit change"
    assert (repo / "example.txt").read_text() == "before\n"


def test_api_drafter_can_delete_a_declared_file(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2026-12-24: an issue whose acceptance was deleting its declared files ended spec_blocked on
    both API drafters ("needs an authorized file-deletion tool"). delete_file removes a declared
    file, and the draft commit records the deletion as the CLI lanes' shell deletions are."""
    adapter, repo, _ = repository
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    replies: list[dict[str, Any]] = [
        {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "rm", "name": "delete_file",
            "input": {"path": "example.txt"}}]},
        FINISH,
    ]
    _stub_client(adapter, monkeypatch, lambda messages: replies.pop(0))
    result = adapter.invoke("draft", p)
    assert git(repo, "diff", "--name-status", result["head"] + "^", result["head"]) == "D\texample.txt"
    assert (repo / "example.txt").read_text() == "before\n"


def test_policy_refusal_cannot_land(repository: Repository) -> None:
    adapter, _, remote = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    before = git(remote, "rev-parse", "stage")
    adapter.config["policy_command"] = [
        sys.executable, "-c", 'print(\'{"allowed": false}\')']
    receipt = adapter.invoke("land", p)
    assert (receipt["landed"], receipt["pushed"], receipt["reason"]) == (
        False, False, "authority check refused this head")
    assert git(remote, "rev-parse", "stage") == before


def test_an_authority_refusal_at_check_is_a_red_verdict_not_a_chain_error(
    repository: Repository,
) -> None:
    # 2026-12-07: a held head raised ValueError at check and counted as a chain error.
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    adapter.config["policy_command"] = [sys.executable, "-c", 'print(\'{"allowed": false}\')']
    assert adapter.invoke("check", p) == {"head": p["head"], "passed": False,
                                          "detail": "authority check refused this head"}


def test_main_ahead_of_stage_does_not_contaminate_draft(repository: Repository) -> None:
    adapter, repo, remote = repository
    (repo / "main-only.txt").write_text("unrelated")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "main ahead")
    git(repo, "push", "origin", "main")
    p = payload()
    p.update(adapter.invoke("draft", p))
    assert git(repo, "diff", "--name-only", p["base"], p["head"]) == "example.txt"
    assert git(remote, "rev-parse", "stage") == p["base"]


def test_unreviewed_draft_cannot_enter_batch_lane(repository: Repository) -> None:
    adapter, _, remote = repository
    result = adapter.invoke("draft", payload())
    assert result["branch"].startswith("praxis/")
    assert git(remote, "for-each-ref", "--format=%(refname)", "refs/heads/batch/") == ""


@pytest.mark.parametrize("step", ["draft", "check", "policy"])
def test_commands_do_not_inherit_runner_secrets(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    adapter, _, _ = repository
    monkeypatch.setenv("TEST_REVIEW_KEY", "synthetic-review-secret")
    monkeypatch.setenv("PRAXIS_DSN", "synthetic-database-secret")
    probe = "import os; assert 'TEST_REVIEW_KEY' not in os.environ; assert 'PRAXIS_DSN' not in os.environ; "
    argv = [sys.executable, "-c", probe + {
        "draft": "from pathlib import Path; Path('example.txt').write_text('after')",
        "check": GREEN,
        "policy": ("import json,sys; p=json.load(sys.stdin); "
                   "print(json.dumps(dict(allowed=True,head=p['head'])))"),
    }[step]]
    if step == "check":
        adapter.config["routes"]["example/project"]["check"] = argv
    elif step == "draft":
        adapter.models["codex"]["draft_argv"] = drafting(argv[2])
    else:
        adapter.config[step + "_command"] = argv
    p = payload()
    p.update(adapter.invoke("draft", p))
    assert adapter.invoke("check", p)["passed"] is True


def test_failed_git_command_says_what_failed(repository: Repository) -> None:
    adapter, repo, _ = repository
    with pytest.raises(CommandFailed) as failed:
        adapter.git(repo, "fetch", "origin", "no-such-branch")
    assert failed.value.program == "git" and failed.value.returncode != 0
    assert "no-such-branch" in str(failed.value)
    assert str(failed.value).startswith("adapter command failed: git exited")
    # Existing callers that catch RuntimeError keep working.
    assert isinstance(failed.value, RuntimeError)


def test_failed_command_detail_is_masked_and_bounded(repository: Repository) -> None:
    adapter, repo, _ = repository
    secret = "ghs_" + "A1b2C3d4" * 5
    noise = "".join(f"print('line {n}', file=sys.stderr); " for n in range(40))
    argv = [sys.executable, "-c",
            "import sys; " + noise
            + f"print('remote: https://x-access-token:{secret}@github.com/o/r.git', file=sys.stderr); "
            + f"print('token={secret} Authorization: Bearer {secret}', file=sys.stderr); "
            + "sys.exit(3)"]
    with pytest.raises(CommandFailed) as failed:
        adapter.command(argv, repo)
    message = str(failed.value)
    assert secret not in message and secret[:12] not in message
    assert "exited 3" in message and "line 39" in message and "line 0 " not in message
    assert len(failed.value.detail) <= 600


def test_red_gate_detail_comes_from_its_stdout_verdict(repository: Repository) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    verdict: dict[str, Any] = {
        "outcome": "red", "failed_step": "typecheck", "failing": [],
        "detail": "/t/scripts/x.py\n"
                  "  /t/scripts/x.py:3:5 - error: Type of \"a\" is partially unknown\n"
                  "    Type of \"a\" is \"dict[Unknown, Unknown]\"\n" + "    note\n" * 20
                  + "1 error, 0 warnings, 0 notes\n",
    }
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        "import json, sys; sys.stderr.write('[stage-precheck] banner\\n'); "
        f"print(json.dumps({verdict!r})); sys.exit(1)"]
    result = adapter.invoke("check", p)
    assert result["passed"] is False
    assert result["detail"].startswith("typecheck red")
    assert "x.py:3:5 - error: Type of" in result["detail"] and "1 error, 0 warnings" in result["detail"]
    assert len(result["detail"]) <= 600


def test_red_gate_names_failing_tests_and_masks_them(repository: Repository) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    secret = "ghs_" + "A1b2C3d4" * 5
    verdict = {"outcome": "red", "failed_step": "suite", "failing": ["tests/test_x.py::test_y"],
               "detail": f"FAILED tests/test_x.py::test_y - token={secret}\n1 failed"}
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        f"import json, sys; print(json.dumps({verdict!r})); sys.exit(1)"]
    detail = adapter.invoke("check", p)["detail"]
    assert detail.startswith("suite red | failing: tests/test_x.py::test_y")
    assert secret not in detail and "1 failed" in detail


def test_a_red_suite_reason_carries_the_first_failing_assertion_line(repository: Repository) -> None:
    """2026-12-09: test_codex_tick_box was red only on the box, and the needs_fix named the test but
    not its assertion: pytest's short summary drops the message past the terminal width. The first
    `E   ` line now leads the detail, masked and bounded like the rest."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    secret = "ghs_" + "A1b2C3d4" * 5
    detail = ("    def test_y():\n>       assert run(token) == 0\n"
              f"E       AssertionError: pass failed: token={secret}\n"
              "E       assert 1 == 0\n\ntests/test_x.py:3: AssertionError\n"
              + "x" * 3000 + "\nFAILED tests/test_x.py::test_y\n1 failed in 0.1s")
    verdict = {"outcome": "red", "failed_step": "suite", "failing": ["tests/test_x.py::test_y"],
               "detail": detail}
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        f"import json, sys; print(json.dumps({verdict!r})); sys.exit(1)"]
    first = adapter.invoke("check", p)["detail"].splitlines()[0]
    assert first.startswith("suite red | failing: tests/test_x.py::test_y | "
                            "E AssertionError: pass failed: token=")
    assert secret not in first and "assert 1 == 0" not in first and "1 failed" in first
    assert len(first) <= 600


def test_drafter_is_shown_the_route_gate_itself(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One source: the prompt names the route's `check` command, never a separate description."""
    adapter, repo, _ = repository
    adapter.models["codex"]["draft_argv"] = drafting(
        "import sys; from pathlib import Path; Path('example.txt').write_text(sys.stdin.read())")
    adapter.config["routes"]["example/project"]["check"] = ["gate-tool", "--base", "{base}"]
    monkeypatch.setattr(adapter, "gate", _no_gate)
    p = payload()
    p.update(adapter.invoke("draft", p))
    prompt = git(repo, "show", p["head"] + ":example.txt")
    assert f"- gate-tool --base {p['base']}" in prompt
    assert prompt.index("landing gate") < prompt.index('"acceptance"')


def _raised(statement: str, filename: str) -> BaseException:
    """The exception `statement` raises, with its deepest traceback frame in `filename`: the
    object a step boundary summarizes (`process.failure_summary`)."""
    try:
        exec(compile(statement, filename, "exec"), {})
    except Exception as exc:  # noqa: BLE001 - the test returns whatever was raised.
        return exc
    raise AssertionError("nothing raised")


def test_a_praxis_refusal_reaches_the_needs_fix_reason() -> None:
    from praxis.process import failure_summary
    assert failure_summary(Refusal("draft made no changes")) == "Refusal: draft made no changes"
    # Any other ValueError still forwards its class only: its text may be provider data.
    assert failure_summary(_raised("raise ValueError('provider said something')", __file__)) == "ValueError"


def test_a_praxis_message_is_masked_and_bounded() -> None:
    """Own-code text is forwarded like a Refusal: masked over the whole line, then bounded."""
    import praxis
    from praxis.process import REFUSAL_CHARS, failure_summary
    secret = "ghs_" + "A1b2C3d4" * 5
    frame = str(Path(praxis.__file__ or "").resolve().parent / "run.py")
    summary = failure_summary(_raised(f"raise ValueError('token={secret} refused')", frame))
    assert summary == "ValueError: token=[REDACTED] refused"
    summary = failure_summary(_raised("raise ValueError('x' * 1000)", frame))
    assert len(summary) == len("ValueError: ") + REFUSAL_CHARS


def test_value_error_from_a_host_path_named_praxis_is_not_own() -> None:
    """A third-party frame under a praxis-named host path is not Praxis's own: its text stays out."""
    from praxis.process import failure_summary
    frame = "/home/praxis/venv/lib/python3.12/site-packages/httpx/_models.py"
    assert failure_summary(_raised("raise ValueError('provider said secret-text')", frame)) == "ValueError"


def test_stdout_over_limit_is_named(repository: Repository) -> None:
    """A child over the 1 MiB stdout cap says how many bytes it wrote, never any of their content."""
    adapter, repo, _ = repository
    size = 1024 * 1024 + 1
    argv = [sys.executable, "-c", f"import sys; sys.stdout.write('x' * {size})"]
    with pytest.raises(ValueError) as over:
        adapter.command(argv, repo)
    assert str(over.value) == f"stdout over limit: {size} bytes"


def test_a_draft_with_no_changes_says_so(repository: Repository) -> None:
    adapter, _, _ = repository
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c", "pass"]
    result = adapter.invoke("draft", payload())
    assert (result["drafted"], result["pushed"], result["reason"]) == (
        False, False, "draft made no changes: the drafter gave no reason")


def test_a_draft_that_produced_no_commit_is_refused_before_push(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    # The model rewrote a declared file with its current content: changed, but no new commit.
    adapter.models["codex"]["draft_argv"] = drafting(
        "from pathlib import Path; p = Path('example.txt'); p.write_text(p.read_text())")
    real = adapter.git

    def fake_git(tree: Path, *args: str, raw: bool = False) -> str:
        return "example.txt" if args[:2] == ("diff", "--name-only") else real(tree, *args, raw=raw)

    monkeypatch.setattr(adapter, "git", fake_git)
    result = adapter.invoke("draft", payload())
    assert result["reason"] == "draft produced no commit" and result["pushed"] is False


def test_the_drafter_is_told_which_files_it_may_change(repository: Repository) -> None:
    adapter, repo, _ = repository
    adapter.models["codex"]["draft_argv"] = drafting(
        "import sys; from pathlib import Path; Path('example.txt').write_text(sys.stdin.read())")
    p = payload()
    p.update(adapter.invoke("draft", p))
    prompt = git(repo, "show", p["head"] + ":example.txt")
    assert "Change only what this list allows" in prompt and "- example.txt" in prompt


def test_a_failed_command_names_its_program_and_status_but_not_a_model_clis_output() -> None:
    from praxis.process import failure_summary
    assert failure_summary(CommandFailed("codex", 1, "provider text here")) == "CommandFailed: codex exited 1"


def test_a_failed_git_command_keeps_its_masked_stderr_to_the_shared_bound() -> None:
    """2026-12-08 03:56-04:03Z: 134 claims ended "CommandFailed: git exited 128" with Git's own
    reason cut off, so nothing said why. Git's stderr carries no provider text: it is forwarded,
    masked and bounded like any child tail."""
    from praxis.process import TAIL_CHARS, failure_summary
    summary = failure_summary(CommandFailed(
        "git", 128, "x" * 2000 + " | token=abc123 | fatal: could not read Username"))
    assert summary.startswith("CommandFailed: git exited 128: ...")
    assert summary.endswith("token=[REDACTED] | fatal: could not read Username")
    assert "abc123" not in summary and len(summary) <= len("CommandFailed: git exited 128: ") + TAIL_CHARS


def test_setup_failed_before_a_model_call_returns_the_item_unpushed(repository: Repository) -> None:
    """A fetch or worktree failure is Praxis's own, before any model call: the item goes back to
    ready (unclaim) with the step and Git's reason, and the drafter never runs."""
    adapter, repo, _ = repository
    marker = repo.parent / "drafter-ran"
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')"]
    git(repo, "remote", "set-url", "origin", str(repo.parent / "missing.git"))
    result = adapter.invoke("draft", payload())
    assert result["unclaim"] is True and result["pushed"] is False and result["setup"] == "fetch"
    assert result["reason"].startswith("setup failed before a model call: fetch: adapter command failed: "
                                       "git exited 128: ")
    assert not marker.exists()


def test_a_checkout_whose_credential_helper_cannot_run_is_a_setup_hold_before_any_model_call(
        repository: Repository) -> None:
    """2026-12-22: a checkout's helper named a pruned virtualenv, and two CLI drafts that hit it ended
    spec_blocked, an infrastructure failure charged to the item. It is the lane's setup: the item
    goes back to ready, the lane holds, and no drafter runs."""
    adapter, repo, _ = repository
    marker = repo.parent / "drafter-ran"
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')"]
    pruned = repo.parent / "venvs" / "pruned" / "bin" / "git-credential-github-app"
    git(repo, "config", "credential.helper", f"{pruned} --mode push")
    result = adapter.invoke("draft", payload())
    assert result["unclaim"] is True and result["pushed"] is False and result["setup"] == "credential_helper"
    assert result["reason"] == ("setup failed before a model call: credential_helper: "
                                f"credential.helper does not resolve to an executable: {pruned}")
    assert not marker.exists()


def disk(used: int) -> Callable[[object], SimpleNamespace]:
    """`shutil.disk_usage` on a filesystem `used` percent full."""
    return lambda _path: SimpleNamespace(total=100, used=used, free=100 - used)


def test_no_new_draft_starts_when_the_host_disk_is_nearly_full(
        repository: Repository, monkeypatch: pytest.MonkeyPatch) -> None:
    """2026-12-08: the host's disk filled and every service on it stopped. At or above
    `retention.stop_drafts_at_percent` used, a new draft is a setup hold named `disk_full`: no
    worktree is cut, no drafter runs, the item goes back to ready uncounted and the lane holds."""
    adapter, repo, _ = repository
    marker = repo.parent / "drafter-ran"
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')"]
    adapter.config["stop_drafts_at_percent"] = 95
    monkeypatch.setattr("praxis.retention.shutil.disk_usage", disk(95))
    result = adapter.invoke("draft", payload())
    assert result["unclaim"] is True and result["pushed"] is False and result["setup"] == "disk_full"
    assert result["reason"] == "setup failed before a model call: disk_full: disk 95% used, at or above 95%"
    assert re.search(SETUP_FAILURE, result["reason"])
    assert not marker.exists() and not (Path(adapter.config["worktrees"]) / "test-claim").exists()
    monkeypatch.setattr("praxis.retention.shutil.disk_usage", disk(94))
    assert adapter.invoke("draft", payload()).get("setup") is None and marker.exists()


def test_an_unreadable_disk_usage_refuses_the_draft_with_its_reason(
        repository: Repository, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail closed: a disk usage that cannot be read is never headroom. The draft is held with the
    read's own failure as its reason, as is a runtime document that names no state root."""
    adapter, _repo, _ = repository
    def unreadable(_path: object) -> object:
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr("praxis.retention.shutil.disk_usage", unreadable)
    result = adapter.invoke("draft", payload())
    assert result["unclaim"] is True and result["setup"] == "disk_full"
    assert result["reason"] == ("setup failed before a model call: disk_full: disk usage unreadable: "
                                "PermissionError: [Errno 13] Permission denied")
    del adapter.config["state_root"]
    assert adapter.invoke("draft", payload())["reason"].endswith(
        "disk_full: disk usage unreadable: no state root configured")


def test_a_draft_push_failing_on_a_missing_credential_helper_is_a_setup_hold_not_an_item_failure(
        repository: Repository) -> None:
    """A helper that vanishes while a draft runs (a release pruned mid-item) fails the push; that
    says nothing about the item, so the draft is unclaimed as setup, never needs_fix."""
    adapter, repo, _ = repository
    helper = repo.parent / "bin" / "git-credential-github-app"
    helper.parent.mkdir()
    helper.write_text("#!/bin/sh\nexit 0\n")
    helper.chmod(0o755)
    git(repo, "config", "credential.helper", f"{helper} --mode push")
    git(repo, "config", "remote.origin.pushurl", str(repo.parent / "unreachable.git"))
    adapter.models["codex"]["draft_argv"] = drafting(
        "from pathlib import Path; Path('example.txt').write_text('after\\n'); "
        f"Path({str(helper)!r}).unlink()")
    result = adapter.invoke("draft", payload())
    assert result["unclaim"] is True and result["pushed"] is False and result["setup"] == "push"
    assert result["reason"] == ("setup failed at the draft push: credential_helper: "
                                f"credential.helper does not resolve to an executable: {helper}")


def test_a_push_failing_for_a_runner_fault_is_a_setup_hold_never_fed_to_the_next_drafter(
        repository: Repository, ledger: Ledger) -> None:
    """2026-12-22: a draft push failed on the runner's own Git (its credential helper was gone), the
    item went needs_fix with that push error, and its retry's drafter, told it as a prior failure,
    answered spec_blocked. A push that never reached the remote is the runner's: the item goes back
    to ready uncounted, the lane holds under the stage's name, and no drafter ever reads it."""
    adapter, repo, remote = repository
    git(repo, "config", "remote.origin.pushurl", str(repo.parent / "unreachable.git"))
    result = adapter.invoke("draft", payload())
    assert result["unclaim"] is True and result["pushed"] is False and result["setup"] == "push"
    assert result["reason"].startswith("runner failed at the draft: push: CommandFailed: git exited 128: ")
    assert git(remote, "branch", "--list", "praxis/*") == ""
    assert code(result["reason"]) == "setup_failed"

    class Pushless(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            return dict(result) if step == "draft" else super().invoke(step, payload)

    ledger.admit(issue())
    run = Runner(ledger, Pushless(), lease_seconds=60, models=MODELS, admission=READY)
    assert run.once() == "setup_hold" and run.reason == result["reason"]
    row = ledger.get("example/project", 1)
    assert row["stage"] == "ready" and not [h for h in row["history"] if h["stage"] == "needs_fix"]
    claim = ledger.claim(60, lane="claude-api")
    assert claim is not None and claim.failures == () and claim.runner_faults == (result["reason"],)


def test_a_push_the_remote_rejects_for_its_content_stays_a_draft_failure(repository: Repository) -> None:
    """A remote's policy on the pushed diff (a pre-receive hook, a protected-branch rule) refuses the
    draft, not the runner: it is the draft's needs_fix, never a setup hold."""
    adapter, _, remote = repository
    hook = remote / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\necho 'policy refuses this diff' >&2\nexit 1\n")
    hook.chmod(0o755)
    result = adapter.invoke("draft", payload())
    assert "unclaim" not in result and result["pushed"] is False
    assert result["reason"].startswith("draft branch push rejected by GitHub: CommandFailed: git exited 1: ")
    assert "[remote rejected]" in result["reason"] and code(result["reason"]) == "draft_failed"


def test_a_missing_drafting_tool_is_a_setup_hold_not_an_item_failure(repository: Repository) -> None:
    """A drafter CLI the box does not have fails before any model ran: the runner's fault, held."""
    adapter, repo, _ = repository
    adapter.models["codex"]["draft_argv"] = [str(repo.parent / "missing-cli")]
    result = adapter.invoke("draft", payload())
    assert result["unclaim"] is True and result["setup"] == "draft"
    assert result["reason"] == "runner failed at the draft: draft: FileNotFoundError"


def test_parallel_slots_take_the_checkout_lock_in_turn(tmp_path: Path) -> None:
    import threading
    import time

    from praxis.process import locked
    order: list[str] = []

    def slot(name: str) -> None:
        with locked(tmp_path / "praxis.lock"):
            order.append(name + " in")
            time.sleep(0.2)
            order.append(name + " out")

    first = threading.Thread(target=slot, args=("a",))
    first.start()
    time.sleep(0.05)
    slot("b")
    first.join()
    assert order == ["a in", "a out", "b in", "b out"]


def test_an_authority_refusal_names_the_policy_reason(repository: Repository) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    adapter.config["policy_command"] = [sys.executable, "-c",
                                        'print(\'{"allowed": false, "reason": "declared hold"}\')']
    assert adapter.invoke("check", p)["detail"] == "authority check refused this head: declared hold"
    assert adapter.invoke("land", p)["reason"] == "authority check refused this head: declared hold"


def test_a_credit_drafter_whose_credit_closed_returns_the_item_unpushed(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    from praxis.credit import CreditClosed
    adapter, _, remote = repository

    def closed(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        raise CreditClosed("HTTP 502: credit proxy refused admission; no upstream request sent")

    _stub_client(adapter, monkeypatch, closed)
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    result = adapter.invoke("draft", p)
    assert result["unclaim"] is True and result["pushed"] is False
    assert result["reason"] == ("credit closed: HTTP 502: credit proxy refused "
                                "admission; no upstream request sent")
    assert git(remote, "branch", "--list", "praxis/*") == ""


class Replay(Adapters):
    """The runner's adapters, whose draft step answers with a real adapter's draft result."""

    def __init__(self, draft: dict[str, Any]) -> None:
        super().__init__()
        self.draft = draft

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        return dict(self.draft) if step == "draft" else super().invoke(step, payload)


def _spend_line_draft(repository: Repository, monkeypatch: pytest.MonkeyPatch,
                      replies: list[dict[str, Any]]) -> dict[str, Any]:
    """A tool-loop draft whose route answers `replies`, then refuses its next request at the line."""
    adapter, _, remote = repository

    def send(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        if not replies:
            raise SpendLineReached("chat request exceeds the admitted spend line")
        return replies.pop(0)

    _stub_client(adapter, monkeypatch, send)
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    result = adapter.invoke("draft", p)
    assert result["pushed"] is False and git(remote, "branch", "--list", "praxis/*") == ""
    return result


def _spend_stops(ledger: Ledger) -> object:
    from praxis import metrics
    ledger.execute(metrics.SCHEMA)
    return metrics.facts(ledger, datetime.now(UTC), {}, {})[0]["lane_spend_stops_24h"]


def test_a_draft_refused_before_its_first_call_is_unclaimed_not_needs_fix(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, ledger: Ledger,
) -> None:
    """Measured: three draft slots on one per-day line; one draft held the whole line, and each
    draft started beside it was refused before its first call and parked as a needs_fix. A refusal
    with no call sent says nothing about the item: it goes back to ready and the slot rests."""
    result = _spend_line_draft(repository, monkeypatch, [])
    # Its own reason, never "credit closed": the provider refused nothing.
    assert result["unclaim"] is True and result["reason"] == SPEND_SHARE_WAIT
    ledger.admit(issue())
    assert Runner(ledger, Replay(result), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "budget_stop"
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["holder"], row["chain_error"]) == ("ready", "", False)
    assert _spend_stops(ledger) == {"codex:spend_share_wait": 1}


@pytest.mark.reason("spend_line_stopped")
def test_a_draft_stopped_at_the_line_after_calls_is_uncounted(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, ledger: Ledger,
) -> None:
    """A draft that made calls and then could not fit its next one in its held share is a certain
    non-draft that says nothing about the item: it never spends one of the item's attempts."""
    result = _spend_line_draft(repository, monkeypatch, [WRITE])
    assert result["reason"] == SPEND_LINE_STOP and "unclaim" not in result
    ledger.admit(issue())
    assert Runner(ledger, Replay(result), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "needs_fix"
    assert ledger.get("example/project", 1)["history"][-1]["reason_code"] == "spend_line_stopped"
    assert _spend_stops(ledger) == {"codex:spend_line_stopped": 1}
    keys = [("example/project", 1)]
    assert requeue(ledger, keys, reason="spend line stop", before=later()) == 1
    retry = ledger.claim(60, lane="deepseek")
    assert retry is not None
    ledger.advance(retry, "needs_fix", reason="draft: ValueError")
    # Only the second failure counted: the item keeps its one retry.
    assert requeue(ledger, keys, reason="first counted failure", before=later()) == 1


def test_a_repeated_spend_line_stop_is_counted_and_cannot_spend_daily_forever(ledger: Ledger) -> None:
    """An item that always needs more than its share makes paid calls up to it and stops. Uncounted
    each time, it would requeue and spend again every day without bound; only its first stop is free."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    stop = "draft refused before push: " + SPEND_LINE_STOP
    codes: list[str] = []
    requeued: list[int] = []
    for lane in ("codex", "deepseek", "chat"):
        claim = ledger.claim(60, lane=lane)
        assert claim is not None
        ledger.advance(claim, "needs_fix", reason=stop)
        codes.append(ledger.get("example/project", 1)["history"][-1]["reason_code"])
        requeued.append(requeue(ledger, keys, reason="spend line stop", before=later()))
    assert codes == ["spend_line_stopped", "draft_failed", "draft_failed"]
    # The repeats spend the item's ATTEMPTS: it stops for an agent instead of drafting again.
    assert requeued == [1, 1, 0]
    assert ledger.get("example/project", 1)["stage"] == "needs_fix"


def test_release_removes_a_finished_claims_worktree_and_local_branch(repository: Repository) -> None:
    """2026-12-08: every claim left its worktree behind and the box's disk filled, so each later
    draft setup failed with git exit 128. Release removes the tree and the local branch; the
    pushed branch stays."""
    adapter, repo, remote = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    tree = Path(adapter.config["worktrees"]) / p["claim"]
    assert tree.exists()
    assert adapter.invoke("release", p) == {"released": True, "claim": p["claim"]}
    assert not tree.exists()
    assert str(tree) not in git(repo, "worktree", "list")
    assert git(repo, "branch", "--list", "praxis/*") == ""
    assert git(remote, "branch", "--list", "praxis/*") != ""
    # Idempotent: a claim with no tree left releases cleanly.
    assert adapter.invoke("release", p)["released"] is True


def test_draft_made_no_changes_names_the_clis_subtype_turns_and_permission_denials(
    repository: Repository,
) -> None:
    """2026-12-08 15:37-15:41Z: four live CLI drafts each ended "draft made no changes" after one
    call, and nothing said whether a tool was denied or the model only described the work. The
    reason now carries the CLI's own result: subtype, turns and the denied tools' names, never
    their inputs."""
    adapter, _, _ = repository
    result = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 3,
              "permission_denials": [{"tool_name": "Edit", "tool_input": {"file_path": "/private/x.py"}},
                                     {"tool_name": "Write", "tool_input": {"content": "secret text"}}],
              "usage": {"input_tokens": 1, "output_tokens": 2}}
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
                                             f"import json; print(json.dumps({result!r}))"]
    reason = adapter.invoke("draft", payload())["reason"]
    assert reason == ("draft made no changes: the drafter gave no reason "
                      "(cli: success, 3 turns, 2 permission denial(s): Edit, Write)")
    assert "/private" not in reason and "secret" not in reason


def test_a_cli_with_no_result_row_adds_nothing_to_the_reason() -> None:
    from praxis.brief import cli_note, cli_result
    # Malformed output (a line that is no document) is read as nothing, never scavenged.
    assert cli_result("not json\n{\"type\": \"turn.completed\"}", "events") == {} and cli_note({}) == ""
    assert cli_result('{"type": "turn.completed"}', "events") == {}
    assert cli_result('{"type": "result", "subtype": "error_max_turns", "is_error": true, '
                      '"num_turns": 30}', "result")["subtype"] == "error_max_turns"


@pytest.mark.parametrize(("line", "reason"), [
    ("NO-CHANGE: done: scripts/x.py:12 already reads the meter",
     "draft made no changes: the drafter says done: scripts/x.py:12 already reads the meter; "
     "a done claim is the whole answer as one JSON object (records.DoneClaim), never a line"),
    ("`NO-CHANGE: unclear: which of the two pages should own the total?`",
     "draft made no changes: the drafter says unclear: which of the two pages should own the total?"),
    ("**NO-CHANGE: blocked** - needs .github/workflows/ci.yml, which is not declared",
     "spec_blocked: the drafter says blocked: "
     "needs .github/workflows/ci.yml, which is not declared"),
])
def test_a_draft_that_changed_nothing_names_the_drafters_own_reason(
    repository: Repository, line: str, reason: str
) -> None:
    """2026-12-09: 17 of 60 subscription-CLI claims ended "draft made no changes", and nothing said whether
    the issue was already done, unclear, or beyond the draft: three causes with three different fixes.
    The drafter is asked for one NO-CHANGE line, and the needs_fix reason carries it."""
    adapter, _, remote = repository
    adapter.models["codex"]["draft_argv"] = events("I looked at the files.\n" + line)
    result = adapter.invoke("draft", payload())
    assert (result["pushed"], result["reason"]) == (False, reason)
    assert git(remote, "branch", "--list", "praxis/*") == ""


def test_a_claude_result_drafters_no_change_line_reaches_the_reason(repository: Repository) -> None:
    adapter, _, _ = repository
    answer = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 4,
              "result": "NO-CHANGE: done: the baseline holds no entry for scripts/x.py"}
    adapter.models["codex"] = {**adapter.models["codex"], "output": "result", "draft_argv": [
        sys.executable, "-c", f"import json; print(json.dumps({answer!r}))"]}
    assert adapter.invoke("draft", payload())["reason"] == (
        "draft made no changes: the drafter says done: the baseline holds no entry for scripts/x.py; "
        "a done claim is the whole answer as one JSON object (records.DoneClaim), never a line "
        "(cli: success, 4 turns, 0 permission denial(s))")


def test_a_tool_loop_drafters_no_change_line_reaches_the_reason_without_a_gate_run(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    adapter.config["routes"]["example/project"]["check"] = RED_GATE  # never run: nothing was written
    credit_model(adapter, monkeypatch, [{"stop_reason": "end_turn", "content": [
        {"type": "text", "text": "NO-CHANGE: unclear: the issue names no file"}]}])
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    assert adapter.invoke("draft", p)["reason"] == (
        "draft made no changes: the drafter says unclear: the issue names no file")


@pytest.mark.parametrize("second", [
    "NO-CHANGE: blocked: the alert record is outside the declared files", "I looked around."])
def test_draft_failed_the_drafter_gave_no_reason_is_asked_once_for_its_no_change_line(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, second: str,
) -> None:
    """2026-12-16: a tool-loop drafter finished with no change and no NO-CHANGE line, recorded as
    `draft_failed: the drafter gave no reason`; its next claim stated the blocker. The finish is
    asked once for the line, so the reason is the drafter's own; a second silent finish ends as
    before, and no third turn is spent."""
    from praxis.brief import NO_REASON
    adapter, _, _ = repository
    adapter.config["routes"]["example/project"]["check"] = RED_GATE  # never run: nothing was written
    seen: list[list[dict[str, Any]]] = []
    credit_model(adapter, monkeypatch, [
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "Nothing to do here."}]},
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": second}]}], seen)
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    reason = adapter.invoke("draft", p)["reason"]
    assert len(seen) == 2 and seen[1][-1] == {"role": "user", "content": NO_REASON}
    assert reason == ("spec_blocked: the drafter says blocked: the alert record is outside the declared files"
                      if second.startswith("NO-CHANGE") else
                      "draft made no changes: the drafter gave no reason")


#: A change answer led by a sentence and wrapped in a fence: the measured refused shape (2026-12-26).
PROSE_ANSWER = "The change is done. Here is my answer:\n```json\n" + CHANGED + "\n```"
NOT_JSON = ("rubric_incomplete: the answer is not one change, done claim or proposal: Invalid JSON: "
            "expected value at line 1 column 1")


def _credit_draft(adapter: GitAdapters, monkeypatch: pytest.MonkeyPatch, answers: list[str],
                  seen: list[list[dict[str, Any]]]) -> dict[str, Any]:
    monkeypatch.setattr(adapter, "gate", _no_gate)
    credit_model(adapter, monkeypatch, [WRITE] + [
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": text}]} for text in answers], seen)
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    return adapter.invoke("draft", p)


def _draft_step(capsys: pytest.CaptureFixture[str]) -> str:
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    [step] = [line for line in lines if line["step"] == "draft_step"]
    return step["outcome"]


def test_a_final_answer_that_is_not_json_is_asked_again_once(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """2026-12-26: two drafts on two families (one after 21 turns of work) changed files, passed the
    gate and ended `rubric_incomplete` because the answer opened with a sentence or a fence. The
    refusal goes back to the same conversation once, and the corrected answer lands the draft."""
    from praxis.adapters import REASK
    adapter, _, remote = repository
    seen: list[list[dict[str, Any]]] = []
    result = _credit_draft(adapter, monkeypatch, [PROSE_ANSWER, CHANGED], seen)
    assert "reason" not in result and result["rubric"] == json.loads(CHANGED)["rubric"]
    assert git(remote, "rev-parse", result["branch"]) == result["head"]
    assert len(seen) == 3
    told = seen[2][-1]
    assert told["role"] == "user" and told["content"] == (
        REASK.lstrip("\n") + NOT_JSON.removeprefix("rubric_incomplete: "))
    assert " answer_reasks=1 " in _draft_step(capsys)


def test_a_second_final_answer_that_is_not_json_still_fails_rubric_incomplete(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """The re-ask loosens nothing: the second answer is parsed whole like the first, a refused one
    ends `rubric_incomplete` with the same refusal, nothing is pushed, and no third answer is asked."""
    adapter, _, remote = repository
    seen: list[list[dict[str, Any]]] = []
    result = _credit_draft(adapter, monkeypatch, [PROSE_ANSWER, PROSE_ANSWER], seen)
    assert (result["pushed"], result["reason"]) == (False, NOT_JSON)
    assert len(seen) == 3 and git(remote, "branch", "--list", "praxis/*") == ""
    assert " answer_reasks=1 " in _draft_step(capsys)


@pytest.mark.parametrize("fixed", [True, False])
def test_a_cli_final_answer_that_is_not_json_is_sent_back_once(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, fixed: bool,
) -> None:
    """The CLI lane's form of the same re-ask: a new session in the same worktree is told the
    refusal (`REASK`), once; a second refused answer still ends `rubric_incomplete`."""
    adapter, _, remote = repository
    good = event_rows(CHANGED) if fixed else event_rows(PROSE_ANSWER)
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        "import json, sys; from pathlib import Path; prompt = sys.stdin.read(); "
        "calls = Path('../calls'); calls.write_text(calls.read_text() + 'x' if calls.exists() else 'x'); "
        "Path('example.txt').write_text('after\\n'); "
        f"rows = {good!r} if 'refused your final answer' in prompt else {event_rows(PROSE_ANSWER)!r}; "
        "[print(json.dumps(r)) for r in rows]"]
    monkeypatch.setattr(adapter, "gate", _no_gate)
    result = adapter.invoke("draft", payload())
    assert (Path(adapter.config["worktrees"]) / "calls").read_text() == "xx"
    assert adapter.times.answer_reasks == 1
    if fixed:
        assert "reason" not in result and git(remote, "rev-parse", result["branch"]) == result["head"]
    else:
        assert (result["pushed"], result["reason"]) == (False, NOT_JSON)


def _assert_no_change_prompts_after_tools(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]],
) -> None:
    from praxis.brief import NO_REASON

    adapter, _, _ = repository
    def unexpected_gate(*_args: object) -> str:
        pytest.fail("ran the gate on the base")

    monkeypatch.setattr(adapter, "draft_checks", unexpected_gate)
    seen: list[list[dict[str, Any]]] = []
    credit_model(adapter, monkeypatch, [
        {"stop_reason": "tool_use", "content": calls},
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "Finished."}]},
        {"stop_reason": "end_turn", "content": [
            {"type": "text", "text": "NO-CHANGE: unclear: need details"}]},
    ], seen)
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"

    assert adapter.invoke("draft", p)["reason"] == (
        "draft made no changes: the drafter says unclear: need details")
    assert len(seen) == 3
    assert [result["is_error"] for result in seen[1][-1]["content"]] == [False] * len(calls)
    assert seen[2][-1] == {"role": "user", "content": NO_REASON}


def test_identical_write_counts_as_no_change(repository: Repository, monkeypatch: pytest.MonkeyPatch) -> None:
    _assert_no_change_prompts_after_tools(repository, monkeypatch, [
        {"type": "tool_use", "id": "write", "name": "write_file",
         "input": {"path": "example.txt", "content": "before\n"}},
    ])


def test_reverted_edit_counts_as_no_change(repository: Repository, monkeypatch: pytest.MonkeyPatch) -> None:
    _assert_no_change_prompts_after_tools(repository, monkeypatch, [
        {"type": "tool_use", "id": "edit", "name": "edit_file",
         "input": {"path": "example.txt", "old": "before", "new": "after"}},
        {"type": "tool_use", "id": "revert", "name": "edit_file",
         "input": {"path": "example.txt", "old": "after", "new": "before"}},
    ])


def test_a_no_change_reason_is_masked_and_bounded() -> None:
    from praxis.brief import no_change
    said = no_change("NO-CHANGE: blocked: token AKIA" + "A" * 16 + " " + "x" * 2000)
    assert said.startswith("the drafter says blocked: ") and "AKIA" + "A" * 16 not in said
    assert len(said) < 700
    assert no_change("I could not find the file.") == "the drafter gave no reason"
    assert no_change("NO-CHANGE: done") == "the drafter says done"


def test_the_drafter_is_asked_to_say_why_when_it_changes_nothing(repository: Repository) -> None:
    adapter, repo, _ = repository
    adapter.models["codex"]["draft_argv"] = drafting(
        "import sys; from pathlib import Path; Path('example.txt').write_text(sys.stdin.read())")
    p = payload()
    p.update(adapter.invoke("draft", p))
    assert "NO-CHANGE: <kind>: <evidence>" in git(repo, "show", p["head"] + ":example.txt")


def test_a_draft_that_changes_a_path_the_runner_cannot_push_is_refused_before_push(
    repository: Repository,
) -> None:
    """2026-12-09: three subscription-CLI drafts edited workflow files and the remote rejected each push,
    after the draft was paid for, as a chain error. The operator's unpushable paths are told before
    the task, and a change under one is a needs_fix naming the path, before any push."""
    adapter, _, remote = repository
    adapter.config["unpushable"] = [".github/workflows/"]
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        "import sys; from pathlib import Path; Path('.github/workflows').mkdir(parents=True); "
        "Path('.github/workflows/ci.yml').write_text(sys.stdin.read())"]
    p = payload()
    p["specification"]["files"] = []
    result = adapter.invoke("draft", p)
    assert (result["pushed"], result["reason"]) == (
        False, "draft changed a path the runner cannot push: .github/workflows/ci.yml")
    assert git(remote, "branch", "--list", "praxis/*") == ""
    tree = Path(adapter.config["worktrees"]) / p["claim"]
    told = (tree / ".github/workflows/ci.yml").read_text()
    assert "the runner cannot push them:\n- .github/workflows/" in told


#: A CLI drafter that writes `after`, then `fixed` once its prompt carries a red gate; it counts sessions.
SEND_BACK_DRAFTER = drafting(
    "import sys; from pathlib import Path; prompt = sys.stdin.read(); "
    "calls = Path('../calls'); calls.write_text(calls.read_text() + 'x' if calls.exists() else 'x'); "
    "Path('example.txt').write_text('fixed' if 'gate is red on them' in prompt else 'after\\n')")


FIXED_GATE = [sys.executable, "-c",
    "import sys; from pathlib import Path; text = Path('example.txt').read_text(); "
    f"print({red_document('FAILED tests/test_x.py::test_y')!r} if text != 'fixed' "
    f"else {GREEN_DOCUMENT!r}); sys.exit(text != 'fixed')"]


def test_draft_checks_red_a_cli_drafter_gets_the_red_gate_back_and_lands_its_fix(
    repository: Repository,
) -> None:
    """2026-12-10 05:05-08:19Z: 9 of 60 subscription-CLI claims ended "draft checks red" on findings a
    second pass fixes (ANN202, a format diff, S607): a CLI drafter has no shell, and its first red gate
    was final. The runner now starts a new session in the same worktree with the red output, as the
    tool loop already does."""
    adapter, repo, _ = repository
    adapter.config["routes"]["example/project"]["check"] = FIXED_GATE
    adapter.models["codex"]["draft_argv"] = SEND_BACK_DRAFTER
    p = payload()
    p.update(adapter.invoke("draft", p))
    assert git(repo, "show", p["head"] + ":example.txt") == "fixed"
    assert git(repo, "rev-list", "--count", f"{p['base']}..{p['head']}") == "1"
    assert (Path(adapter.config["worktrees"]) / "calls").read_text() == "xx"
    assert adapter.invoke("check", p)["passed"] is True


def test_draft_checks_red_after_every_send_back_is_refused_before_push(
    repository: Repository,
) -> None:
    from praxis.brief import SEND_BACKS
    adapter, _, remote = repository
    adapter.config["routes"]["example/project"]["check"] = RED_GATE
    adapter.models["codex"]["draft_argv"] = SEND_BACK_DRAFTER
    result = adapter.invoke("draft", payload())
    assert result["pushed"] is False and result["reason"].startswith("draft checks red: ")
    assert (Path(adapter.config["worktrees"]) / "calls").read_text() == "x" * (SEND_BACKS + 1)
    assert git(remote, "branch", "--list", "praxis/*") == ""


@pytest.mark.parametrize("lane", ["codex", "claude-api", "chat"])
@pytest.mark.parametrize("session", ["first", "send_back"])
def test_drafter_deadline_is_counted_on_every_session(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, ledger: Ledger, lane: str, session: str,
) -> None:
    from test_credit import ANSWER
    adapter, _, remote = repository
    p = payload()
    p.update(lane=lane, run_id="test-run")
    p["specification"]["complexity"] = "mid"
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    adapter.models["codex"]["draft_argv"] = SEND_BACK_DRAFTER
    router = [sys.executable, "-m", "krepis.router"]
    adapter.config.update(router_context="test", router_registry="test",
                          credit={"max_tokens": 1, "reserve_microusd": 1})
    adapter.timeout = 3600
    tree = Path(adapter.config["worktrees"]) / p["claim"]
    gates: list[str] = []

    def gate(_repo: str, _route: dict[str, Any], _base: str, _head: str, tree: Path,
             regenerated: Path | None = None, declared: Sequence[str] = (),
             ) -> tuple[CommandFailed, tuple[str, str]]:
        gates.append((tree / "example.txt").read_text())
        return CommandFailed("gate", 1, "tests red"), ("verdict_missing", "exit 1")

    def time_out() -> None:
        (tree / "example.txt").write_text("partial edit before timeout")
        if lane == "chat":
            raise URLError(TimeoutError())
        raise subprocess.TimeoutExpired(["drafter"], 1.0)

    original = adapter.command

    def command(argv: list[str], cwd: Path, text: str = "", **kwargs: Any) -> str:
        if argv == SEND_BACK_DRAFTER and (session == "first" or "gate is red on them" in text):
            time_out()
        if argv[:len(router)] == router:
            # The router call, like every child of a draft, is cut at the draft deadline (`command`).
            assert adapter.cutoff == adapter.deadline < float("inf")
            return json.dumps({**ANSWER, **send([])})
        return original(argv, cwd, text, **kwargs)

    replies = [] if session == "first" else [WRITE, FINISH]

    def send(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        if not replies:
            time_out()
        return replies.pop(0)

    monkeypatch.setattr(adapter, "gate", gate)
    monkeypatch.setattr(adapter, "command", command)
    if lane == "chat":
        _stub_client(adapter, monkeypatch, send)

    result = adapter.invoke("draft", p)
    assert result["drafted"] is False and result["pushed"] is False
    assert result["reason"].startswith(DEADLINE + " (setup_s=") and result["reason"].endswith(")")
    assert (tree / "example.txt").read_text() == "partial edit before timeout"
    first_edit = "after\n" if lane == "codex" else "credit change"
    assert gates == ([] if session == "first" else [first_edit])
    assert git(remote, "branch", "--list", "praxis/*") == ""

    ledger.admit(issue())
    runner = Runner(ledger, adapter, lease_seconds=60, models=MODELS, admission=READY)
    claim = ledger.claim(60)
    assert claim is not None and len(claim.failures) == 0
    recorded = runner.refused(claim, "draft", result)
    assert code(recorded) == "draft_failed"
    keys = [("example/project", 1)]
    assert requeue(ledger, keys, reason="retry the draft", before=later()) == 1
    retry = ledger.claim(60, lane="deepseek")
    assert retry is not None and retry.failures == (recorded,)
    runner.refused(retry, "draft", result)
    assert requeue(ledger, keys, reason="draft attempts exhausted", before=later()) == 0


def test_draft_checks_red_with_no_time_left_for_another_session_sends_nothing_back(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    adapter.config["routes"]["example/project"]["check"] = RED_GATE
    adapter.models["codex"]["draft_argv"] = SEND_BACK_DRAFTER
    # The first session's timeout, then less time left than that session took, then the gate's timeout.
    left = iter([600.0, 0.0])

    def remaining() -> float:
        return next(left, 600.0)

    monkeypatch.setattr(adapter, "remaining", remaining)
    result = adapter.invoke("draft", payload())
    assert result["reason"].startswith("draft checks red: ")
    assert (Path(adapter.config["worktrees"]) / "calls").read_text() == "x"


def test_the_cli_drafter_is_told_the_runner_hands_back_a_red_gate(repository: Repository) -> None:
    adapter, _, _ = repository
    adapter.models["codex"]["draft_argv"] = drafting(
        "import sys; from pathlib import Path; Path('example.txt').write_text(sys.stdin.read())")
    p = payload()
    p.update(adapter.invoke("draft", p))
    assert "You have no shell and need none" in git(repository[1], "show", p["head"] + ":example.txt")


def test_a_public_only_model_may_not_read_this_issue_unless_it_passes_at_send_time(
    repository: Repository,
) -> None:
    """The send-time check on the exact specification the prompt embeds: a public-only drafter is
    refused before any worktree or model call when the item's target is not listed public or its
    text fails the publication check, and drafts once both pass."""
    adapter, _, _ = repository
    adapter.models["codex"]["visibility"] = ["public"]
    result = adapter.invoke("draft", payload())
    assert (result["drafted"], result["pushed"], result["reason"]) == (
        False, False, "a public-only model may not read this issue: private: public_repos is not configured")
    adapter.config.update(public_repos=["example/project"],
                          publication_patterns={"bucket name": "example-private-bucket"})
    leaking = payload()
    leaking["specification"] = {**leaking["specification"], "target_repo": "example/project",
                                "acceptance": ["Write it to example-private-bucket"]}
    assert adapter.invoke("draft", leaking)["reason"] == (
        "a public-only model may not read this issue: private: publication check found bucket name")
    assert not (Path(adapter.config["worktrees"]) / "test-claim").exists()
    clean = payload()
    clean["specification"] = {**clean["specification"], "target_repo": "example/project"}
    assert SHA.fullmatch(adapter.invoke("draft", clean)["head"])
    clean.update(head=git(Path(adapter.config["worktrees"]) / "test-claim", "rev-parse", "HEAD"),
                 base=git(Path(adapter.config["worktrees"]) / "test-claim", "rev-parse", "HEAD^"),
                 reviewer="codex", draft_family="anthropic", run_id="test-run")
    clean["specification"] = leaking["specification"]
    with pytest.raises(ValueError, match="a public-only model may not read this issue"):
        adapter.invoke("review", clean)


def test_a_failed_draft_back_in_the_shared_queue_is_drafted_with_its_failure_note(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next drafter is briefed with each earlier counted failure as its code and evidence,
    before the task; a first draft carries no brief."""
    adapter, repo, _ = repository
    adapter.models["codex"]["draft_argv"] = drafting(
        "import sys; from pathlib import Path; Path('example.txt').write_text(sys.stdin.read())")
    monkeypatch.setattr(adapter, "gate", _no_gate)
    p = payload()
    p["failures"] = ["draft refused before push: draft checks red: lint red | failing: Ruff check"]
    p.update(adapter.invoke("draft", p))
    prompt = git(repo, "show", p["head"] + ":example.txt")
    note = prompt.index("An earlier draft of this issue failed")
    assert note < prompt.index("- failed checks_red: draft refused before push: draft checks red: lint red") \
        < prompt.index('"acceptance"')
    assert "earlier draft" not in adapter.earlier("codex", []) + adapter.earlier("codex", None)


def test_a_failure_note_carrying_a_private_fact_is_withheld_from_a_public_only_model(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A private fact in an earlier failure never turns the item away from a public lane: the brief
    keeps the code and withholds the evidence, and the draft goes ahead."""
    adapter, _, _ = repository
    p = public_only(adapter)
    p["failures"] = [f"draft: adapter command failed: Traceback {BOX}/gate.py line 3"]
    monkeypatch.setattr(adapter, "gate", _no_gate)
    told: list[str] = []

    def fake_native_call(
        _name: str,
        tree: Path,
        prompt: str,
        _payload: dict[str, Any],
        _step: str,
        timeout: float | None = None,
    ) -> tuple[str, dict[str, Any]]:
        del timeout
        told.append(prompt)
        Path(tree, "example.txt").write_text("after\n")
        return "\n".join(json.dumps(row) for row in event_rows(CHANGED)), {}

    monkeypatch.setattr(adapter, "native_call", fake_native_call)
    assert SHA.fullmatch(adapter.invoke("draft", p)["head"])
    assert BOX not in told[0]
    assert "- failed draft_failed (evidence withheld from a public-only model" in told[0]


def test_non_object_budget_result_raises_type_error(repository: Repository) -> None:
    adapter, _, _ = repository
    adapter.config["budget_command"] = [sys.executable, "-c", "print('[]')"]
    with pytest.raises(TypeError, match="invalid budget result"):
        adapter.budget(["codex"])


@pytest.mark.reason("rubric_incomplete")
@pytest.mark.parametrize("answer", [
    "done", json.dumps({"action": "change", "rubric": {**RUBRIC, "1d": {"status": "unknown",
                                                                         "evidence": "not seen firing"}}}),
    json.dumps({"action": "change", "rubric": {name: line for name, line in RUBRIC.items() if name != "4b"}}),
])
def test_a_draft_that_changed_files_without_a_passing_rubric_is_refused_before_push(
    repository: Repository, ledger: Ledger, answer: str,
) -> None:
    """Every pull request Praxis opens carries the fleet review rubric block, which a fleet check
    requires. A drafter that changed files but omitted the block, or left a line unknown or
    unanswered, is refused before any push, by its own code, and another model drafts the item."""
    adapter, _, remote = repository
    adapter.models["codex"]["draft_argv"] = drafting(
        "from pathlib import Path; Path('example.txt').write_text('after\\n')", answer)
    result = adapter.invoke("draft", payload())
    assert result["pushed"] is False and result["reason"].startswith("rubric_incomplete: ")
    assert git(remote, "branch", "--list", "praxis/*") == ""
    ledger.admit(issue())
    assert Runner(ledger, Replay(result), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "needs_fix"
    assert ledger.get("example/project", 1)["history"][-1]["reason_code"] == "rubric_incomplete"


def test_rubric_evidence_carrying_a_private_fact_never_reaches_a_public_pull_request(
    repository: Repository,
) -> None:
    """The rubric evidence is the drafter's own text, and a public repository's pull request body
    shows it: evidence that fails the publication check refuses the draft before any push."""
    adapter, _, remote = repository
    public_only(adapter)
    adapter.models["codex"]["visibility"] = ["public", "private"]
    leaky = {**RUBRIC, "4b": {"status": "met", "evidence": f"reads {BOX}/config.yaml"}}
    adapter.models["codex"]["draft_argv"] = drafting(
        "from pathlib import Path; Path('example.txt').write_text('after\\n')",
        json.dumps({"action": "change", "rubric": leaky}))
    p = payload()
    p["specification"] = {**p["specification"], "target_repo": "example/project"}
    result = adapter.invoke("draft", p)
    assert result["reason"] == ("rubric_incomplete: the rubric evidence fails the publication check "
                                "(private: publication check found box path in the prompt)")
    assert BOX not in result["reason"] and git(remote, "branch", "--list", "praxis/*") == ""


def deadline_throttled(repository: Repository, monkeypatch: pytest.MonkeyPatch, share: float | None,
                       p: dict[str, Any]) -> dict[str, Any]:
    """A CLI draft that reaches its step deadline while this process's cgroup was CPU-throttled for
    `share` of the step's wall time so far (None: `cpu.stat` unreadable)."""
    adapter, _, _ = repository
    adapter.models["codex"]["draft_argv"] = SEND_BACK_DRAFTER
    original = adapter.command

    def command(argv: list[str], cwd: Path, text: str = "", **kwargs: Any) -> str:
        if argv == SEND_BACK_DRAFTER:
            time.sleep(0.05)
            raise subprocess.TimeoutExpired(["drafter"], 1.0)
        return original(argv, cwd, text, **kwargs)

    def throttled() -> int | None:
        return None if share is None else int((time.monotonic() - adapter.begun) * share * 1_000_000)

    monkeypatch.setattr(adapter, "command", command)
    monkeypatch.setattr("praxis.adapters.cpu_throttled_usec", throttled)
    return adapter.invoke("draft", p)


def test_a_deadline_under_cpu_throttling_never_spends_the_attempt(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A host that starved the draft of CPU spent the item's attempt at the step deadline. Throttled
    for 40 % of the step, the deadline is the runner's: a setup hold, uncounted."""
    result = deadline_throttled(repository, monkeypatch, 0.4, payload())
    assert re.search(SETUP_FAILURE, result["reason"]), result["reason"]
    assert result["reason"] == THROTTLED_DEADLINE
    assert f"setup failed at the draft: {DEADLINE} under CPU throttling" == THROTTLED_DEADLINE
    assert (result["unclaim"], result["setup"], result["pushed"]) == (True, "draft", False)


def test_a_throttled_deadline_after_one_already_recorded_is_counted(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A draft that burns CPU itself throttles the shared service cgroup: with a throttled deadline
    already in the item's runner failures, the next is an ordinary counted deadline, not another hold."""
    p = payload()
    p["runner_faults"] = [THROTTLED_DEADLINE]
    result = deadline_throttled(repository, monkeypatch, 0.4, p)
    assert result["reason"].startswith(DEADLINE + " (setup_s=") and "unclaim" not in result
    assert code("draft refused before push: " + result["reason"]) == "draft_failed"


def test_a_throttled_deadline_reason_groups_as_one_setup_hold_key(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Seconds in the reason made each throttled hold its own `setup_holds_1h` key (grouped by
    `reason.split(": ", 2)[1]`), so the alert named no stage. The reason is stable; the throttled
    and wall seconds and the step times go to the draft_step line."""
    keys: set[str] = set()
    for n, share in enumerate((0.4, 0.9)):
        p = payload()
        p.update(run_id="test-run", tracker_issue=7, claim=f"test-claim-{n}")
        result = deadline_throttled(repository, monkeypatch, share, p)
        keys.add(result["reason"].split(": ", 2)[1])
        lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
        [step] = [line for line in lines if line["step"] == "draft_step"]
        logged = dict(pair.split("=", 1) for pair in shlex.split(step["outcome"]))
        assert {"setup_s", "model_s", "throttled_s", "of_s"} <= logged.keys()
        assert logged["reason"] == THROTTLED_DEADLINE
    assert keys == {"draft step deadline reached under CPU throttling"}


@pytest.mark.parametrize("share", [0.05, None])
def test_a_deadline_on_an_unthrottled_host_is_still_counted(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, share: float | None,
) -> None:
    """A drafter that loops on a healthy host is still counted; so is one whose throttling is
    unknown (fail closed)."""
    result = deadline_throttled(repository, monkeypatch, share, payload())
    assert result["reason"].startswith(DEADLINE + " (setup_s=") and "unclaim" not in result
    assert code("draft refused before push: " + result["reason"]) == "draft_failed"


def test_the_draft_log_line_names_the_issue_and_reason(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A deadline in the journal could not be paired with its item: the draft step's one line
    carries the tracker issue and the outcome reason."""
    p = payload()
    p.update(run_id="test-run", tracker_issue=7)
    result = deadline_throttled(repository, monkeypatch, 0.05, p)
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    [step] = [line for line in lines if line["step"] == "draft_step"]
    logged = dict(pair.split("=", 1) for pair in shlex.split(step["outcome"]))
    assert (logged["issue"], logged["reason"]) == ("7", result["reason"])
