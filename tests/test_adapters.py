"""Real local Git repositories exercise landing, not mocked Git return values."""
import http.client
import json
import os
import random
import re
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar
from urllib.error import URLError

import pytest
from pydantic import ValidationError
from test_runner import HEAD, MODELS, Adapters
from test_runner_ledger import issue, later, requeue
from test_runner_ledger import ledger as ledger

from praxis.adapters import (
    PROPOSAL_REVIEW,
    REJECTED,
    REVIEW_DIFF_BYTES,
    Brief,
    GitAdapters,
    locate,
    patch_brief,
    ran,
    rejected_brief,
)
from praxis.chat import SpendLineReached
from praxis.credit import CreditClient
from praxis.credit_tools import DEADLINE
from praxis.github import ENABLE_AUTO_MERGE, SUPERSEDED, GitHubError
from praxis.ledger import SHA, SPEND_LINE_STOP, SPEND_SHARE_WAIT, Issue, Ledger, code, rejected
from praxis.models import Transport, table
from praxis.process import STDOUT_BYTES, CommandFailed, GateCouldNotRun, GateNotStarted, Refusal
from praxis.records import (
    LINE_MAX,
    REVIEW_VERDICT_SCHEMA,
    GateVerdict,
    Location,
    Refused,
    RejectedDraft,
    ReviewVerdict,
)
from praxis.run import CommandAdapters, Runner, unproven

Repository = tuple[GitAdapters, Path, Path]


class _StubCreditClient(CreditClient):
    def __init__(self, handler: Callable[[list[dict[str, Any]]], dict[str, Any]]) -> None:
        super().__init__(
            lambda _args, _text="": "{}",
            {"max_tokens": 1, "reserve_microusd": 1},
            plan="test",
            source="praxis-test",
            family="anthropic",
            timeout=1,
            emit=lambda _event: None,
        )
        self._handler = handler

    def send(
        self,
        messages: list[dict[str, Any]],
        *,
        run_id: str,
        step: str,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del run_id, step, tools, tool_choice
        return self._handler(messages)


def _no_gate(_route: dict[str, Any], _base: str, _head: str, _tree: Path) -> None:
    return None


def _stub_client(
    adapter: GitAdapters,
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[list[dict[str, Any]]], dict[str, Any]],
) -> None:
    def get_client(_name: str, _payload: dict[str, Any] | None = None, *,
                   deadline: float = float("inf")) -> CreditClient:
        return _StubCreditClient(handler)

    monkeypatch.setattr(adapter, "client", get_client)


class FakeGitHub:
    """A fake GitHub transport: the calls it received, and the states a test asks it to answer."""
    PULL = 7
    URL = "https://github.example.test/example/project/pull/7"

    def __init__(self, state: str = "open", *, mergeable_now: bool = False,
                 graphql_errors: list[str] | None = None, graphql_raises: bool = False,
                 head: str = "b" * 40, auto_merge_on: bool = False, pull_answer: object = None,
                 rules: tuple[str, ...] = ("checks",), classic: tuple[str, ...] = (),
                 runs: tuple[tuple[str, str], ...] = ()) -> None:
        #: The base branch's required checks: from its rulesets, from classic protection, and the
        #: head's check runs as (name, conclusion).
        self.rules, self.classic, self.runs = rules, classic, runs
        #: GitHub's answer to a pull request read, when a test sets it.
        self.pull_answer = pull_answer
        self.state = state
        #: The pull request's current head commit.
        self.head = head
        #: GitHub's refusal messages for auto-merge, or a transport failure on the call.
        self.graphql_errors = graphql_errors
        self.graphql_raises = graphql_raises
        #: GitHub's answer to auto-merge on a pull request that can already merge.
        self.mergeable_now = mergeable_now
        self.auto_merge: dict[str, Any] | None = (
            {"enabled_at": "2026-01-01T00:00:00Z"} if auto_merge_on else None)
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        #: GitHub's `mergeable` answer (None: not computed yet) and the pull request's comments.
        self.mergeable: bool | None = None
        self.comments: list[dict[str, Any]] = []
        #: What happens while auto-merge is turned off: nothing, the pull request merges, or a writer
        #: pushes a new head.
        self.on_disable = ""
        #: Whether the merge queue holds the open pull request (its timeline's last queue event).
        self.queued = True

    def __call__(self, method: str, path: str, body: dict[str, Any] | None = None) -> object:
        self.calls.append((method, path, body))
        comments = f"/repos/example/project/issues/{self.PULL}/comments"
        if method == "POST" and path == comments:
            assert body is not None
            self.comments.append({"body": body["body"]})
            return self.comments[-1]
        if method == "GET" and path.startswith(comments + "?"):
            return self.comments
        if method == "POST" and path == "/repos/example/project/pulls":
            return {"number": self.PULL, "html_url": self.URL, "state": "open"}
        if method == "POST" and path == f"/repos/example/project/issues/{self.PULL}/labels":
            assert body is not None
            return [{"name": name} for name in body["labels"]]
        disabling = bool(body) and "disablePullRequestAutoMerge" in str((body or {}).get("query"))
        if method == "POST" and path == "/graphql" and disabling:
            self.auto_merge = None
            if self.on_disable == "merges":
                self.state = "merged"
            elif self.on_disable == "head_moves":
                self.head = "c" * 40
            elif self.on_disable == "rearmed":
                self.auto_merge = {"enabled_at": "2026-01-01T00:03:00Z"}
            elif self.on_disable == "cleans":
                self.mergeable = True
            return {"data": {"disablePullRequestAutoMerge": {"pullRequest": {"autoMergeRequest": None}}}}
        if method == "POST" and path == "/graphql":
            if self.graphql_raises:
                raise GitHubError("HTTP 502", 502)
            if self.graphql_errors is not None:
                return {"errors": [{"message": message} for message in self.graphql_errors]}
            if self.mergeable_now:
                return {"errors": [{"message": "Pull request Pull request is in clean status"}]}
            self.auto_merge = {"enabled_at": "2026-01-01T00:00:00Z"}
            return {"data": {"enablePullRequestAutoMerge": {"pullRequest": {
                "autoMergeRequest": {"enabledAt": "2026-01-01T00:00:00Z"}}}}}
        if method == "PUT" and path == f"/repos/example/project/pulls/{self.PULL}/merge-async":
            return {"status": "enqueued"}
        if method == "GET" and "/timeline" in path:
            if not self.queued and self.state != "ejected":
                return []
            return [{"event": "added_to_merge_queue", "created_at": "2026-01-01T00:00:00Z"},
                    *([{"event": "removed_from_merge_queue", "created_at": "2026-01-01T00:01:00Z"}]
                      if self.state == "ejected" else [])]
        if method == "GET" and "/rules/branches/main" in path:
            return [{"type": "required_status_checks", "parameters": {"required_status_checks": [
                {"context": name} for name in self.rules]}}] if self.rules else []
        if method == "GET" and path == "/repos/example/project/branches/main":
            return {"protection": {"required_status_checks": {"contexts": list(self.classic)}}}
        if method == "GET" and "/statuses?" in path:
            return []
        if method == "GET" and "/check-runs" in path:
            return {"total_count": len(self.runs), "check_runs": [
                {"name": name, "status": "completed", "conclusion": result} for name, result in self.runs]}
        if method == "GET" and "/pulls/" in path and self.pull_answer is not None:
            return None if self.pull_answer == "null" else self.pull_answer
        if method == "GET" and "/pulls/" in path:
            merged = self.state == "merged"
            return {"state": "closed" if self.state == "closed" else "open", "merged": merged,
                    "mergeable": self.mergeable,
                    "merged_at": "2026-01-01T00:02:00Z" if merged else None, "node_id": "PR_node7",
                    "auto_merge": self.auto_merge, "head": {"sha": self.head}, "base": {"ref": "main"}}
        return {}


def git(path: Path | str, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


#: A landing gate's documents (`records.GateDocument`), as a fake gate prints them on stdout.
GREEN_DOCUMENT = json.dumps({"outcome": "green", "steps": ["test"]})
GREEN = f"print({GREEN_DOCUMENT!r})"


def red_document(detail: str, step: str = "tests") -> str:
    return json.dumps({"outcome": "red", "failed_step": step, "detail": detail})


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    repo = tmp_path / "checkout"
    subprocess.run(["git", "clone", str(remote), str(repo)], check=True, capture_output=True)
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "example.txt").write_text("before\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "initial")
    git(repo, "branch", "-M", "main")
    git(repo, "push", "origin", "main")
    git(repo, "push", "origin", "main:stage")
    config: dict[str, Any] = {
        "repositories": {"example/project": str(repo)}, "worktrees": str(tmp_path / "worktrees"),
        "models": {**MODELS, "codex": {**MODELS["codex"], "draft_argv": [sys.executable, "-c",
                   "from pathlib import Path; Path('example.txt').write_text('after\\n')"]}},
        "routes": {"example/project": {"base": "stage", "target": "stage",
                                       "check": [sys.executable, "-c", GREEN]}},
        "budget_command": [sys.executable, "-c", 'print(\'{"allowed": true}\')'],
        "timeout_seconds": 20, "step_seconds": 600,
        "trace_spool": str(tmp_path / "traces"),
        "policy_command": [sys.executable, "-c",
                           "import json,sys; p=json.load(sys.stdin); "
                           "print(json.dumps(dict(allowed=True,head=p[\"head\"])))"],
    }
    adapter = GitAdapters(config)
    adapter.github = FakeGitHub()
    return adapter, repo, remote


def payload() -> dict[str, Any]:
    return {"repo": "example/project", "issue": 1, "claim": "test-claim", "lane": "codex",
            "specification": {"files": ["example.txt"], "checks": ["test"], "complexity": "low",
                              "acceptance": ["File has the new value"]}}


def test_a_reviewed_draft_opens_a_pull_request_and_hands_it_to_the_merge_queue(
    repository: Repository,
) -> None:
    adapter, repo, remote = repository
    p: dict[str, Any] = {**payload(), "tracker_repo": "example/project", "tracker_issue": 1}
    p.update(adapter.invoke("draft", p))
    assert git(repo, "show", p["head"] + ":example.txt") == "after"
    assert adapter.invoke("check", p)["passed"] is True
    github = FakeGitHub()
    adapter.github = github
    receipt = adapter.invoke("land", p)
    assert receipt == {"head": p["head"], "pending_merge": True, "pull": 7,
                       "url": FakeGitHub.URL, "repo": "example/project", "target": "stage"}
    # The adapter never pushes to the target: the repository's queue is the only landing path.
    assert git(remote, "rev-parse", "stage") != p["head"]
    assert github.calls[0] == (
        "POST", "/repos/example/project/pulls",
        {"title": "Implement project-I1", "head": "praxis/test-claim", "base": "stage",
         "body": "Implement project-I1\n\nTracker: project-I1\nDrafted-by: codex"})
    # Land opens and labels the PR. The merge handoff belongs to the state step.
    assert github.calls[1:] == [
        ("POST", "/repos/example/project/issues/7/labels", {"labels": ["complexity:low"]}),
    ]


def test_a_route_changed_since_the_draft_is_refused_before_anything_is_opened(
    repository: Repository,
) -> None:
    """The land step resolved the live route for its POST while the runner recorded the draft's
    target, so a target changed between draft and land opened a pull request the lookup never
    found (2026-12-19 review). The draft's target is the one home; a change refuses the landing."""
    adapter, _, _ = repository
    github = FakeGitHub()
    adapter.github = github
    p: dict[str, Any] = {**payload(), "tracker_repo": "example/project", "tracker_issue": 1}
    p.update(adapter.invoke("draft", p))
    p["target"] = "elsewhere"
    receipt = adapter.invoke("land", p)
    assert receipt["landed"] is False
    assert receipt["reason"] == "the landing route changed since the draft; draft again"
    assert github.calls == []


@pytest.mark.parametrize("state", ["open", "merged", "closed", "ejected"])
def test_the_state_step_reads_the_pull_request_through_github(
    repository: Repository, state: str,
) -> None:
    adapter, _, _ = repository
    adapter.github = FakeGitHub(state=state)
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7}) == {"state": state}


def test_a_missing_github_client_is_a_refusal_before_opening_a_pull_request(
    repository: Repository,
) -> None:
    adapter, _, _ = repository
    adapter.github = None
    adapter.config.pop("github", None)
    with pytest.raises(Refusal, match="no GitHub client configured"):
        adapter.invoke("state", {"repo": "example/project", "pull": 7})


def test_a_missing_github_token_is_a_refusal_before_opening_a_pull_request(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _, _ = repository
    adapter.github = None
    adapter.config["github"] = {"token_env": "PRAXIS_ABSENT_GITHUB_TOKEN"}
    monkeypatch.delenv("PRAXIS_ABSENT_GITHUB_TOKEN", raising=False)
    with pytest.raises(Refusal, match="no GitHub token in the configured environment"):
        adapter.invoke("state", {"repo": "example/project", "pull": 7})


@pytest.mark.parametrize("route", [None, {"base": "main", "target": ""}, {"base": "main", "target": "x"}])
def test_a_repository_with_no_landing_route_is_refused_before_any_effect(
    repository: Repository, route: dict[str, str] | None
) -> None:
    adapter, _, remote = repository
    adapter.config["routes"] = {} if route is None else {"example/project": route}
    with pytest.raises(Exception, match="no landing route configured for the repository"):
        adapter.invoke("draft", payload())
    assert "praxis/" not in git(remote, "for-each-ref", "--format=%(refname)")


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


def test_a_draft_with_no_declared_files_is_bounded_by_the_route_gate_only(repository: Repository) -> None:
    adapter, repo, _ = repository
    adapter.models["codex"]["draft_argv"] = [
        sys.executable, "-c", "from pathlib import Path; Path('outside.txt').write_text('fine')"]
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


def test_review_uses_exact_diff_and_records_usage(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    from test_credit import ANSWER, client
    answer: dict[str, Any] = {"head": None, "verdict": "pass", "reason": "Meets acceptance", "findings": []}
    verdict = {**ANSWER, "stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "toolu_test", "name": "verdict", "input": answer}]}
    api, calls, _ = client(verdict)

    def get_client(_name: str, _payload: dict[str, Any] | None = None) -> CreditClient:
        return api

    monkeypatch.setattr(adapter, "client", get_client)
    adapter.config["review"] = {"max_tokens": 1000}
    p["reviewer"] = "claude-api"
    result = adapter.invoke("review", p)
    assert result["head"] == p["head"]
    assert result["family"] == "anthropic"
    assert result["usage"]["input_tokens"] == 10
    assert result["locations"] == [] and result["dropped"] == {}
    body = calls[0][1]
    assert body is not None
    prompt = body["messages"][0]["content"]
    assert p["head"] in prompt and "+after" in prompt and "File has the new value" in prompt
    # The verdict is a forced, schema-shaped tool call, never free text to be parsed.
    assert body["tool_choice"] == {"type": "tool", "name": "verdict"}
    assert [tool["name"] for tool in body["tools"]] == ["verdict"]


@pytest.mark.parametrize("text", [
    '```json\n{"verdict": "findings", "reason": "missing test"}\n```\nThe test for X is absent.',
    'Here is my review.\n{"verdict": "findings", "reason": "missing test"}',
    '{"verdict": "findings", "reason": "missing test"} Also see a.py:3.',
    "no json here",
    '{"verdict": "pass", "reason": "a"} {"verdict": "findings", "reason": "b"}',
])
def test_a_verdict_embedded_in_prose_is_refused(text: str) -> None:
    """The whole answer is one verdict or none: a verdict-shaped object in a fence, after a preamble
    or before a note is not searched for (`ReviewVerdict`)."""
    with pytest.raises(ValidationError, match="Invalid JSON"):
        ReviewVerdict.model_validate_json(text, context={"head": "a" * 40})


@pytest.mark.parametrize(("answer", "refused"), [
    ({"verdict": "findings", "reason": "r", "findings": ["a.py:3 is wrong"]}, "findings[0]"),
    ({"verdict": "findings", "reason": "r", "locations": []}, "locations"),
    ({"verdict": "findings", "reason": "r", "findings": [{"message": "m", "locations": [
        {"path": "a.py", "startLine": 9, "endLine": 3}]}]}, "startLine to endLine"),
    ({"verdict": "findings", "reason": "r", "findings": [{"message": "m", "locations": [
        {"path": "../a.py", "startLine": 3, "endLine": 3}]}]}, "repository-relative"),
    ({"verdict": "findings", "reason": "r", "findings": [{"message": "m", "locations": [
        {"path": "a.py", "startLine": "3", "endLine": 3}]}]}, "startLine"),
    ({"verdict": "maybe", "reason": "r"}, "verdict"),
])
def test_a_verdict_off_the_findings_contract_is_refused_with_its_reason(
    answer: dict[str, Any], refused: str
) -> None:
    """Fail closed: a reviewer answer that is not the typed findings contract (`records.ReviewVerdict`:
    a loose finding string, an undeclared field, a reversed or escaping location, a string line) is
    refused with the failed field named, never read as text for what it might mean."""
    from praxis.records import refusal
    with pytest.raises(ValidationError) as error:
        ReviewVerdict.model_validate({"head": "a" * 40, **answer}, context={"head": "a" * 40})
    assert refused in refusal(error.value)


def _events(text: object, completed: bool = True) -> list[dict[str, Any]]:
    turn = {"type": "turn.completed", "usage": {"input_tokens": 8, "output_tokens": 4}}
    return [{"type": "item.completed", "item": {"type": "agent_message", "text": text}},
            *([turn] if completed else [])]


#: One real exit per refusal code: what the `codex` CLI prints (or how it fails) for each.
REFUSAL_EXITS: dict[str, str] = {
    "command_failed": "import sys; sys.stderr.write('invalid_json_schema'); sys.exit(1)",
    "malformed_envelope": "print('{\"type\": \"item.completed\", \"item\": {\"type\": \"agent_message\"'"
                          " + ', \"text\": 5}}\\n{\"type\": \"turn.completed\"}')",
}


@pytest.mark.parametrize("code", sorted(REFUSAL_EXITS))
def test_cli_review_failure_before_validation_is_reported(repository: Repository, code: str) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    p.update(lane="claude-api", draft_family="anthropic", run_id="test-run", reviewer="codex")
    adapter.models["codex"]["review_argv"] = [sys.executable, "-c", REFUSAL_EXITS[code]]
    result = adapter.invoke("review", p)
    assert "verdict" not in result and result["invalid_verdict"]["code"] == code
    Refused.model_validate(result["invalid_verdict"])


@pytest.fixture(params=["cli", "chat", "credit", "command"])
def verdict_transport(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def submit_verdict(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, verdict_transport: str,
    request: pytest.FixtureRequest,
) -> Callable[[dict[str, Any]], str]:
    adapter, _, _ = repository

    def submit(answer: dict[str, Any]) -> str:
        if verdict_transport == "command":
            # Run the actual JSON command step and inspect the runner's invalid-verdict alarm.
            store: Ledger = request.getfixturevalue("ledger")
            item = issue(complexity="mid")
            store.admit(item)
            executed = Adapters()
            replies = {step: executed.invoke(step, {})
                       for step in ("budget", "draft", "check", "land", "state")}
            replies["review"] = {"family": "anthropic", **answer}
            commands = {step: [sys.executable, "-c", f"print({json.dumps(result)!r})"]
                        for step, result in replies.items()}
            runner = Runner(store, CommandAdapters(commands, 5), lease_seconds=60, models=MODELS)
            assert runner.once() == "needs_fix"
            row = store.get(item.repo, item.issue)
            assert row["reviewed_sha"] == ""
            counts = row["history"][-1]["evidence"]["invalid_verdicts"]
            assert sum(counts.values()) == 1
            return str(next(iter(counts)))
        text = json.dumps(answer)
        match verdict_transport:
            case "cli":
                name = "codex"
                events = "\n".join(json.dumps(row) for row in _events(text))
                adapter.models[name]["review_argv"] = [sys.executable, "-c", f"print({events!r})"]
            case "chat":
                name = "gemini"
                _stub_client(adapter, monkeypatch, lambda _: {
                    "content": [{"type": "text", "text": text}], "usage": {}, "model": name})
            case "credit":
                name = "claude-api"
                _stub_client(adapter, monkeypatch, lambda _: {
                    "content": [{"type": "tool_use", "name": "verdict", "input": answer}],
                    "usage": {}, "model": name})
            case _:
                raise AssertionError(verdict_transport)
        result, _, _ = adapter.ask(name, repository[1], "review", {"claim": "contract-test"}, HEAD)
        assert isinstance(result, Refused)
        return result.code

    return submit


PASS_ANSWER: dict[str, Any] = {"head": HEAD, "verdict": "pass", "reason": "ok", "findings": []}


CONTRADICTORY: list[tuple[str, list[object]]] = [
    ("pass", [{"message": "missing test", "locations": []}]), ("findings", []),
]


@pytest.mark.parametrize("verdict,findings", CONTRADICTORY)
def test_contradictory_verdict_is_refused(
    submit_verdict: Callable[[dict[str, Any]], str], verdict: str, findings: list[object],
) -> None:
    assert submit_verdict({**PASS_ANSWER, "verdict": verdict, "findings": findings}) == "contract_refused"


@pytest.mark.parametrize("missing", ["head", "reason", "findings", "verdict"])
def test_incomplete_verdict_is_refused(
    submit_verdict: Callable[[dict[str, Any]], str], missing: str,
) -> None:
    answer = {key: value for key, value in PASS_ANSWER.items() if key != missing}
    assert submit_verdict(answer) == "contract_refused"


@pytest.mark.parametrize(("verdict_transport", "wrong_head"), [
    ("cli", "b" * 40), ("chat", "b" * 40), ("credit", "b" * 40), ("command", "b" * 40),
    ("cli", None), ("chat", None), ("command", None),
], indirect=["verdict_transport"])
def test_wrong_head_verdict_is_refused(
    submit_verdict: Callable[[dict[str, Any]], str], wrong_head: str | None,
) -> None:
    assert submit_verdict({**PASS_ANSWER, "head": wrong_head}) == "wrong_head"


def test_a_malformed_chat_or_credit_envelope_is_a_refusal_not_an_exception() -> None:
    """The transport envelopes are typed (`verdict.envelope`): a reply of the wrong shape is a
    ValueError the choke point counts as `malformed_envelope`, never a KeyError or TypeError."""
    from praxis.verdict import envelope
    cases: list[tuple[Transport, object]] = [
        ("chat", {"content": [{"type": "text"}]}), ("chat", {"content": "x"}),
        ("credit", {"content": [{"type": "tool_use", "name": "verdict"}]}), ("credit", {}),
        ("cli", "not json")]
    for transport, reply in cases:
        with pytest.raises(ValueError):
            envelope(transport, reply, "events")
    assert envelope("chat", {"content": [{"type": "text", "text": "a"}, {"type": "x"}]}, "events") == "a"


def test_red_gate_is_a_verdict_and_a_broken_gate_is_an_error(repository: Repository) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        f"import sys; print({red_document('FAILED tests/test_x.py::test_y')!r}); sys.exit(1)"]
    result = adapter.invoke("check", p)
    assert result["passed"] is False and result["head"] == p["head"]
    assert result["detail"].startswith("tests red | FAILED tests/test_x.py::test_y")
    could_not_run = json.dumps({"outcome": "could_not_run", "could_not_run": "tests", "reason": "exit 4",
                                "reason_code": "gate_step_failed"})
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        f"import sys; sys.stderr.write('image build failed'); print({could_not_run!r}); sys.exit(2)"]
    with pytest.raises(GateCouldNotRun) as broken:
        adapter.invoke("check", p)
    assert isinstance(broken.value, CommandFailed) and broken.value.returncode == 2
    assert broken.value.detail == "tests could not run: exit 4: image build failed"
    assert broken.value.reason_code == "gate_step_failed"


def gate_says(adapter: GitAdapters, stdout: str, status: int) -> list[str]:
    """`adapter`'s route gate made to print `stdout` and exit `status`, on stderr a banner."""
    argv = [sys.executable, "-c", f"import sys; sys.stderr.write('banner'); "
            f"sys.stdout.write({stdout!r}); sys.exit({status})"]
    adapter.config["routes"]["example/project"]["check"] = argv
    return argv


def test_exit_0_with_a_valid_green_document_is_the_only_green(repository: Repository) -> None:
    """Fail closed: green needs exit 0 AND a green document. Every other pairing of an exit status
    and a document is red (exit 1) or a gate that could not run, never green."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    red = red_document("FAILED t")
    could_not_run = json.dumps({"outcome": "could_not_run", "could_not_run": "tests", "reason": "r"})
    gate_says(adapter, GREEN_DOCUMENT, 0)
    assert adapter.invoke("check", p)["passed"] is True
    for stdout, status in [(GREEN_DOCUMENT, 1), (GREEN_DOCUMENT, 2), ("", 0), ("passed", 0), (red, 0),
                           (could_not_run, 0), (json.dumps({"outcome": "green", "steps": []}), 0)]:
        gate_says(adapter, stdout, status)
        try:
            result = adapter.invoke("check", p)
        except GateCouldNotRun:
            continue
        assert result["passed"] is False and status == 1, (stdout, status)


def test_verdict_missing_exit_0_with_no_document_could_not_run(repository: Repository) -> None:
    """A gate that exits 0 after a broken run wrote no document: it proved nothing, so it is not
    green but a gate that could not run, its reason code first (2026-12-17: exit status alone was
    trusted for green, and only red was ever read)."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    gate_says(adapter, "\n", 0)
    with pytest.raises(GateCouldNotRun) as broken:
        adapter.invoke("check", p)
    assert broken.value.returncode == 0 and broken.value.gate_refusal == "verdict_missing"
    assert broken.value.detail == "verdict_missing: exit 0 with no document on stdout"
    gate_says(adapter, "", 1)  # A red gate with no document stays red, its refusal recorded.
    result = adapter.invoke("check", p)
    assert result["passed"] is False and result["dropped"] == {"invalid_verdict": 1}
    assert result["gate_refusal"] == "verdict_missing"
    assert "gate verdict refused: verdict_missing: exit 1 with no document on stdout" in result["detail"]


def test_verdict_invalid_exit_0_with_a_broken_document_could_not_run(repository: Repository) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    gate_says(adapter, json.dumps({"outcome": "green", "steps": ["lint"], "ok": True}), 0)
    with pytest.raises(GateCouldNotRun) as broken:
        adapter.invoke("check", p)
    assert broken.value.detail == "verdict_invalid: green.ok: Extra inputs are not permitted"
    assert broken.value.gate_refusal == "verdict_invalid"
    gate_says(adapter, "FAILED t", 1)  # Prose is no document: red, its refusal recorded.
    result = adapter.invoke("check", p)
    assert result["passed"] is False and result["gate_refusal"] == "verdict_invalid"
    assert "gate verdict refused: verdict_invalid: Invalid JSON" in result["detail"]


def test_verdict_exit_mismatch_exit_0_with_a_red_document_could_not_run(repository: Repository) -> None:
    """The exit status and the document's `outcome` must agree: 0 green, 1 red, else could_not_run."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    gate_says(adapter, red_document("FAILED t"), 0)
    with pytest.raises(GateCouldNotRun) as broken:
        adapter.invoke("check", p)
    assert broken.value.detail == "verdict_exit_mismatch: exit 0 with a red document"
    gate_says(adapter, GREEN_DOCUMENT, 3)
    with pytest.raises(GateCouldNotRun) as broken:
        adapter.invoke("check", p)
    assert broken.value.detail == "verdict_exit_mismatch: exit 3 with a green document: banner"
    assert broken.value.gate_refusal == "verdict_exit_mismatch"
    gate_says(adapter, GREEN_DOCUMENT, 1)
    result = adapter.invoke("check", p)
    assert result["passed"] is False and result["gate_refusal"] == "verdict_exit_mismatch"
    gate_says(adapter, red_document("FAILED t"), 1)  # A proven red carries no refusal code.
    assert "gate_refusal" not in adapter.invoke("check", p)
    assert "gate verdict refused: verdict_exit_mismatch: exit 1 with a green document" in result["detail"]


def test_a_red_draft_gate_whose_document_was_refused_carries_its_code_as_a_field(
    repository: Repository,
) -> None:
    """The drafter's own gate run, red at exit 1 with no document: the draft is refused before push
    and its result carries the refusal as `gate_refusal`, the typed field its needs_fix entry
    records; a proven red document carries none."""
    adapter, _, _ = repository
    gate_says(adapter, "", 1)
    result = adapter.invoke("draft", payload())
    assert result["pushed"] is False and result["reason"].startswith("draft checks red: ")
    assert result["gate_refusal"] == "verdict_missing"
    adapter.config["routes"]["example/project"]["check"] = RED_GATE
    adapter.verdicts.clear()  # The same tree's run is reused within one adapter process.
    p = {**payload(), "claim": "test-claim-2"}
    result = adapter.invoke("draft", p)
    assert result["reason"].startswith("draft checks red: ") and "gate_refusal" not in result


def test_a_gate_refusal_code_survives_the_chain_error_summary() -> None:
    """The reason code leads the detail and a failure summary keeps a detail's tail, so the lead is
    bounded to fit: a long stderr is cut in the middle, never the code."""
    from praxis.adapters import led
    from praxis.process import failure_summary
    summary = failure_summary(GateCouldNotRun("gate", 0, led("verdict_missing: exit 0", "x" * 5000)))
    assert summary.startswith("GateCouldNotRun: gate exited 0: verdict_missing: exit 0: ...xxx")


def test_a_gate_that_could_not_run_names_its_reason_in_the_chain_error() -> None:
    """2026-12-09: a chain error read only "CommandFailed: python exited 2", the gate's own reason
    cut off. A gate that could not run is the operator's command, not a model
    CLI: its stderr tail reaches the record through the adapter's failure summary, masked and bounded.
    Only Praxis's own GateCouldNotRun is forwarded; another module's class of that name is not."""
    from praxis.process import TAIL_CHARS, failure_summary
    summary = failure_summary(GateCouldNotRun(
        "python", 2, "x" * 2000 + " | token=abc123 | gate step tests could not run (exit 4)"))
    assert summary.startswith("GateCouldNotRun: python exited 2: ...")
    assert summary.endswith("token=[REDACTED] | gate step tests could not run (exit 4)")
    assert "abc123" not in summary and len(summary) <= len("GateCouldNotRun: python exited 2: ") + TAIL_CHARS

    impostor = type("GateCouldNotRun", (RuntimeError,), {})  # Another module's class of that name.
    assert failure_summary(impostor("adapter command failed: codex exited 2: provider text")) == (
        "unclassified child failure")


def test_credit_draft_gets_codex_review_only(repository: Repository) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    p.update(lane="claude-api", draft_family="anthropic", run_id="test-run", reviewer="codex")
    text = json.dumps({"head": p["head"], "verdict": "pass", "reason": "checked", "findings": []})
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
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]},
    ]
    sent: list[str] = []

    def handle(messages: list[dict[str, Any]]) -> dict[str, Any]:
        sent.append(str(messages[0]["content"]))
        return replies.pop(0)

    _stub_client(adapter, monkeypatch, handle)
    result = adapter.invoke("draft", p)
    assert result["family"] == "anthropic"
    # The credit drafter gets the same edit surface as every drafter, not a bare specification.
    assert "Change only these files" in sent[0] and "- example.txt" in sent[0]
    assert git(repo, "show", result["head"] + ":example.txt") == "credit change"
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
        adapter.models["codex"]["draft_argv"] = argv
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
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        "import sys; from pathlib import Path; Path('example.txt').write_text(sys.stdin.read())"]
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
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        "from pathlib import Path; p = Path('example.txt'); p.write_text(p.read_text())"]
    real = adapter.git

    def fake_git(tree: Path, *args: str, raw: bool = False) -> str:
        return "example.txt" if args[:2] == ("diff", "--name-only") else real(tree, *args, raw=raw)

    monkeypatch.setattr(adapter, "git", fake_git)
    result = adapter.invoke("draft", payload())
    assert result["reason"] == "draft produced no commit" and result["pushed"] is False


def test_the_drafter_is_told_which_files_it_may_change(repository: Repository) -> None:
    adapter, repo, _ = repository
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        "import sys; from pathlib import Path; Path('example.txt').write_text(sys.stdin.read())"]
    p = payload()
    p.update(adapter.invoke("draft", p))
    prompt = git(repo, "show", p["head"] + ":example.txt")
    assert "Change only these files" in prompt and "- example.txt" in prompt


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


def test_check_carries_the_report_only_measures_and_a_broken_measure_is_never_a_verdict(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    assert adapter.invoke("check", p)["measures"] == {}
    script = "import json, sys; print(json.dumps({'lint': 2, 'base': sys.argv[1], 'repo': sys.argv[2]}))"
    adapter.config["measure_command"] = [sys.executable, "-c", script, "{base}", "{repo}"]
    assert adapter.invoke("check", p)["measures"] == {"lint": 2, "base": p["base"], "repo": p["repo"]}
    adapter.config["measure_command"] = [sys.executable, "-c", "import sys; sys.exit(3)"]
    result = adapter.invoke("check", p)
    assert result["passed"] is True and result["measures"] == {"error": "CommandFailed"}
    bin_dir = tmp_path / "release-bin"
    bin_dir.mkdir()
    ruff = bin_dir / "ruff"
    ruff.write_text("#!/bin/sh\nprintf '%s\\n' '{\"lint\": 2}'\n")
    ruff.chmod(0o755)
    with monkeypatch.context() as staged:
        staged.setattr(sys, "executable", str(bin_dir / "python"))
        adapter.config["measure_command"] = ["ruff"]
        assert adapter.measure(p, tmp_path) == {"lint": 2}
        ruff.unlink()
        assert adapter.measure(p, tmp_path) == {"error": "FileNotFoundError"}


RED_GATE = [sys.executable, "-c",
            f"print({red_document('FAILED tests/test_x.py::test_y - assert 1 == 2')!r}); exit(1)"]


def credit_model(
    adapter: GitAdapters,
    monkeypatch: pytest.MonkeyPatch,
    replies: list[dict[str, Any]],
    seen: list[list[dict[str, Any]]] | None = None,
) -> None:
    def handle(messages: list[dict[str, Any]]) -> dict[str, Any]:
        if seen is not None:
            seen.append(json.loads(json.dumps(messages)))
        return replies.pop(0)

    _stub_client(adapter, monkeypatch, handle)


WRITE: dict[str, Any] = {
    "stop_reason": "tool_use",
    "content": [{"type": "tool_use", "id": "w", "name": "write_file",
                 "input": {"path": "example.txt", "content": "credit change"}}],
}
FINISH: dict[str, Any] = {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]}


@pytest.mark.parametrize("lane", ["codex", "claude-api", "chat"])
def test_draft_checks_red_never_push_whatever_the_drafter(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, lane: str
) -> None:
    """2026-12-08: four API drafts spent their credit and every one failed at the landing gate,
    because the drafter's checks were not the gate and its finish was taken on its word. The
    runner now runs the route's gate after every drafter, before any push; no family is exempt."""
    adapter, _, remote = repository
    adapter.config["routes"]["example/project"]["check"] = RED_GATE
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat", "family": "another"}
    p = payload()
    p.update(lane=lane, run_id="test-run")
    p["specification"]["complexity"] = "mid"
    # A tool-loop drafter that keeps finishing on red runs out of step time, red checks named.
    credit_model(adapter, monkeypatch, [WRITE] + [FINISH] * 5)
    calls = iter(range(100))

    class _Clock:
        @staticmethod
        def monotonic() -> float:
            return 0.0 if next(calls) < 6 else float("inf")

    monkeypatch.setattr("praxis.credit_tools.time", _Clock)
    pushed: list[tuple[str, ...]] = []
    original = adapter.git

    def fake_git(tree: Path, *args: str, raw: bool = False) -> str:
        if args[:1] == ("push",):
            pushed.append(args)
            return ""
        return original(tree, *args, raw=raw)

    monkeypatch.setattr(adapter, "git", fake_git)
    result = adapter.invoke("draft", p)
    assert pushed == [] and result["pushed"] is False and result["drafted"] is False
    named = "FAILED tests/test_x.py::test_y"
    if lane == "codex":
        assert result["reason"].startswith("draft checks red: ")
        assert named in result["reason"]
    else:
        assert result["reason"] == DEADLINE
        assert result["detail"].startswith(DEADLINE + " with the landing gate red: ")
        assert named in result["detail"]
    assert git(remote, "branch", "--list", "praxis/*") == ""


def test_the_drafter_gets_the_red_gate_back_and_lands_its_fix(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, repo, _ = repository
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        "import sys; from pathlib import Path; text = Path('example.txt').read_text(); "
        f"print({red_document('FAILED tests/test_x.py::test_y')!r} if text != 'fixed' "
        f"else {GREEN_DOCUMENT!r}); sys.exit(text != 'fixed')"]
    fix: dict[str, Any] = {
        "stop_reason": "tool_use",
        "content": [{"type": "tool_use", "id": "f", "name": "write_file",
                     "input": {"path": "example.txt", "content": "fixed"}}],
    }
    seen: list[list[dict[str, Any]]] = []
    credit_model(adapter, monkeypatch, [WRITE, FINISH, fix, FINISH], seen)
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    p.update(adapter.invoke("draft", p))
    assert "FAILED tests/test_x.py::test_y" in seen[2][-1]["content"]
    assert git(repo, "show", p["head"] + ":example.txt") == "fixed"
    # One draft commit on its base, whatever the gate runs before it.
    assert git(repo, "rev-list", "--count", f"{p['base']}..{p['head']}") == "1"
    assert adapter.invoke("check", p)["passed"] is True


def test_the_drafter_check_and_the_landing_gate_run_one_command(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    adapter.config["routes"]["example/project"]["check"] = ["gate-tool", "--base", "{base}",
                                                            "--head", "{head}"]
    ran: list[list[str]] = []
    original = adapter.command

    def command(
        argv: list[str],
        cwd: Path,
        text: str = "",
        *,
        environment: dict[str, str] | None = None,
        timeout: float | None = None,
        deadline: float | None = None,
        raw: bool = False,
    ) -> str:
        if argv[0] == "gate-tool":
            ran.append(argv)
            return GREEN_DOCUMENT
        return original(argv, cwd, text, environment=environment, timeout=timeout, deadline=deadline,
                        raw=raw)

    monkeypatch.setattr(adapter, "command", command)
    credit_model(adapter, monkeypatch, [WRITE, {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}, FINISH])
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    p.update(adapter.invoke("draft", p))
    adapter.invoke("check", p)
    # The tool's run and the runner's finish share one verdict for one draft commit; the check
    # step runs the same command on it again.
    assert ran == [["gate-tool", "--base", p["base"], "--head", p["head"]]] * 2


def test_the_landing_gate_did_not_finish_before_the_draft_step_deadline(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    original = adapter.command

    def command(
        argv: list[str],
        cwd: Path,
        text: str = "",
        *,
        environment: dict[str, str] | None = None,
        timeout: float | None = None,
        deadline: float | None = None,
        raw: bool = False,
    ) -> str:
        if argv[0] == "gate-tool":
            raise subprocess.TimeoutExpired(argv, timeout if timeout is not None else adapter.timeout)
        return original(argv, cwd, text, environment=environment, timeout=timeout, deadline=deadline,
                        raw=raw)

    monkeypatch.setattr(adapter, "command", command)
    adapter.config["routes"]["example/project"]["check"] = ["gate-tool"]
    result = adapter.invoke("draft", payload())
    assert result["reason"] == ("draft checks red: the landing gate did not finish before the draft "
                                "step deadline") and result["pushed"] is False


def _gone(pid: int) -> bool:
    """The process has exited: no longer listed, or a zombie waiting for a reaper."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except (FileNotFoundError, ProcessLookupError):
        return True


def test_a_check_run_cannot_outlive_the_draft_deadline(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """2026-12-21: drafts ran 847 to 934 s against an 840 s deadline. Killing only the gate at the
    deadline left its test run, a captured grandchild, running on the host with no limit at all.
    The gate's whole process group now dies at the deadline."""
    from praxis.process import GATE_STARTED
    adapter, _, _ = repository
    marker = tmp_path / "grandchild.pid"
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        f"import subprocess, sys; sys.stderr.write({GATE_STARTED!r} + '\\n'); sys.stderr.flush(); "
        "p = subprocess.Popen(['sleep', '60'], stdout=subprocess.PIPE, stderr=subprocess.PIPE); "
        f"open({str(marker)!r}, 'w').write(str(p.pid)); p.communicate(timeout=600)"]
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    adapter.step_seconds = 3  # A 2.4-second draft after its closing reserve.
    credit_model(adapter, monkeypatch, [WRITE, {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}, FINISH])
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    result = adapter.invoke("draft", p)
    assert result["reason"] == DEADLINE and result["pushed"] is False
    pid = int(marker.read_text())
    settle = time.monotonic() + 5
    while not _gone(pid) and time.monotonic() < settle:
        time.sleep(0.05)
    alive = not _gone(pid)
    if alive:
        os.kill(pid, 9)
    assert not alive


def test_a_git_child_cannot_outlive_the_draft_deadline(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Git child (here a commit hook) had only its fixed `timeout_seconds`, never the time left to
    the draft deadline, so a draft could run past its step. It is now cut at the deadline, which
    ends the draft with the deadline reason, and the cut is logged with its seconds."""
    adapter, repo, _ = repository
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nsleep 30\n")
    hook.chmod(0o755)
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    adapter.step_seconds = 3
    credit_model(adapter, monkeypatch, [WRITE, {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}, FINISH])
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    started = time.monotonic()
    result = adapter.invoke("draft", p)
    assert time.monotonic() - started < 10
    assert result["reason"] == DEADLINE and result["pushed"] is False
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    cut = [line for line in lines if line["step"] == "draft child git commit"]
    assert len(cut) == 1 and cut[0]["run_id"] == "test-run" and cut[0]["source"] == "praxis-draft"
    assert re.fullmatch(r"timeout [12]\.[0-9]s", cut[0]["outcome"])


def test_each_check_run_of_a_draft_is_logged_with_its_seconds_and_outcome(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run record could not say which step spent a draft's time. Every landing gate run of a
    draft is one structured line; a millisecond Git read is none."""
    adapter, _, _ = repository
    credit_model(adapter, monkeypatch, [WRITE, {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}, FINISH])
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    assert "head" in adapter.invoke("draft", p)
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    children = [line for line in lines if line["step"].startswith("draft child ")]
    assert [line["step"] for line in children] == ["draft child landing gate"]
    assert re.fullmatch(r"ok [0-9]+\.[0-9]s", children[0]["outcome"])


def test_a_grandchild_does_not_outlive_a_clean_return(repository: Repository, tmp_path: Path) -> None:
    """Each child leads its own process group, out of reach of the runner's kill of the adapter's
    group. A background process a child leaves behind is killed when the call returns."""
    adapter, _, _ = repository
    marker = tmp_path / "background.pid"
    adapter.command([sys.executable, "-c",
                     "import subprocess; p = subprocess.Popen(['sleep', '60'], stdout=subprocess.DEVNULL, "
                     f"stderr=subprocess.DEVNULL); open({str(marker)!r}, 'w').write(str(p.pid))"], tmp_path)
    pid = int(marker.read_text())
    settle = time.monotonic() + 5
    while not _gone(pid) and time.monotonic() < settle:
        time.sleep(0.05)
    alive = not _gone(pid)
    if alive:
        os.kill(pid, 9)
    assert not alive


def test_check_children_are_cut_at_the_step_end(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check step set no cutoff, so its children (here the authority check) kept their own
    fixed limit past the runner's kill. Every step's children are now cut before its end."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    adapter.config["policy_command"] = [sys.executable, "-c", "import time; time.sleep(30)"]
    adapter.step_end = time.time() + 2
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        adapter.invoke("check", p)
    assert time.monotonic() - started < 5


def test_the_adapter_cuts_its_children_before_the_runner_kills_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The adapter's cutoff came from its own step start plus `step_seconds`, which always fell after
    the runner's kill at its launch plus `command_timeout_seconds`, so a push, commit or gate still
    running was orphaned by that kill. The runner now hands the adapter its end."""
    from praxis.process import STEP_END
    seen = tmp_path / "end"
    probe = [sys.executable, "-c",
             f"import os; open({str(seen)!r}, 'w').write(os.environ[{STEP_END!r}]); print('{{}}')"]
    runner_side = CommandAdapters({step: probe for step in ("budget", "draft", "review", "check", "land")},
                                  timeout_seconds=900)
    launched = time.time()
    runner_side.command("draft", {})
    end = float(seen.read_text())
    assert launched < end <= time.time() + 900  # No later than the runner's own kill.
    adapter = GitAdapters({"timeout_seconds": 900, "step_seconds": 3600, "models": MODELS})
    adapter.step_end = end
    def budget(_models: list[str]) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(adapter, "budget", budget)
    adapter.invoke("budget", {"lane": "codex"})
    assert adapter.cutoff < time.monotonic() + (end - time.time())


def test_a_logged_git_child_names_only_its_subcommand() -> None:
    """The log line's Git parser skipped only --git-dir and --work-tree, so a `-c` value or a `-C`
    path could be logged as the command's name. Only a subcommand-shaped word is ever logged."""
    from praxis.adapters import child_name
    assert child_name(["git", "-C", "/srv/x", "-c", "a.b=c", "--git-dir", "/g", "commit", "-m", "m"],
                      gate=False) == "git commit"
    assert child_name(["git", "-c", "core.hooksPath=/srv/hooks"], gate=False) == "git"
    assert child_name(["git", "/srv/not-a-subcommand"], gate=False) == "git"
    assert child_name(["/usr/bin/python3", "/srv/tool"], gate=True) == "landing gate"


def test_a_gate_permit_wait_is_logged_and_bounded_by_the_cutoff(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A gate's wait for a host permit was invisible: a doc-only draft could spend its step queued
    and the run record could not say so. The wait is its own line, and it ends at the cutoff."""
    adapter, _, _ = repository
    adapter.config["routes"]["example/project"]["check"] = gate_script(1.2, 0.0)
    credit_model(adapter, monkeypatch, [WRITE, FINISH])
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    assert "head" in adapter.invoke("draft", p)
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    waits = [line["outcome"] for line in lines if line["step"] == "draft child landing gate permit wait"]
    assert len(waits) == 1 and re.fullmatch(r"ok 1\.[2-9]s", waits[0])
    adapter.cutoff = time.monotonic() + 0.5
    adapter.deadline = float("inf")
    with pytest.raises(GateNotStarted):
        adapter.command(gate_script(30.0, 0.0, start=False), Path.cwd(), timeout=60, deadline=float("inf"))


def test_a_step_end_in_the_environment_reaches_only_the_adapter_its_runner_started(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A PRAXIS_STEP_END inherited from a parent process must not cut an unrelated adapter's
    children: only the adapter entry point reads it, and it takes it out of its environment."""
    from praxis.process import STEP_END
    adapter, _, _ = repository
    monkeypatch.setenv(STEP_END, str(time.time() - 3600))
    p = payload()
    assert "head" in adapter.invoke("draft", p)
    seen = tmp_path / "env"
    adapter.command([sys.executable, "-c",
                     f"import os; open({str(seen)!r}, 'w').write(repr(os.environ.get({STEP_END!r})))"],
                    tmp_path)
    assert seen.read_text() == "None"


def test_a_short_step_keeps_usable_time_for_its_children(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A 5-second step (a supported configuration) equalled the 5-second teardown reserve, so its
    cutoff was its start and every child timed out unstarted after 0 seconds. A reserve is now at
    most its share of the step, so a short step's children keep most of its time."""
    adapter, _, _ = repository
    adapter.step_seconds = 5

    def budget(_models: list[str]) -> dict[str, Any]:
        return {"left": adapter.cutoff - time.monotonic(), "draft": adapter.deadline - time.monotonic(),
                "ran": adapter.command([sys.executable, "-c", "import time; time.sleep(1); print('ok')"],
                                       tmp_path)}

    monkeypatch.setattr(adapter, "budget", budget)
    answer = adapter.invoke("budget", {"lane": "codex"})
    assert answer["ran"] == "ok" and answer["left"] > 4.5 and answer["draft"] > 3.5


def gate_script(queue: float, run: float, *, start: bool = True, code: int = 0, said: str = "") -> list[str]:
    """A route check that waits `queue` seconds for its host, says it started, then runs `run`."""
    from praxis.process import GATE_STARTED
    return [sys.executable, "-c",
            f"import sys, time; time.sleep({queue}); "
            + (f"sys.stderr.write({GATE_STARTED!r} + '\\n'); sys.stderr.flush(); " if start else "")
            + f"time.sleep({run}); sys.stderr.write({said!r}); "
            + (f"print({GREEN_DOCUMENT!r}); " if code == 0 else "") + f"sys.exit({code})"]


def test_a_gate_queued_for_a_host_permit_is_not_charged_its_own_limit_for_the_wait(
    repository: Repository,
) -> None:
    """2026-12-11: with host-wide gate permits live, a gate queued for a permit was charged the
    wait against its own limit, so gates timed out on time they never ran. The limit now runs
    from the gate's start line: 1.5s queued plus 1s running passes a 2s limit."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    adapter.config["routes"]["example/project"]["check"] = gate_script(1.5, 1.0)
    adapter.timeout = 2
    assert adapter.invoke("check", p)["passed"] is True


def test_a_started_gate_still_times_out_on_its_own_limit(repository: Repository) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    adapter.config["routes"]["example/project"]["check"] = gate_script(0.0, 30.0)
    adapter.timeout = 1
    with pytest.raises(subprocess.TimeoutExpired):
        adapter.invoke("check", p)


def test_a_gate_that_never_started_by_the_step_deadline_is_not_a_gate_timeout(
    repository: Repository,
) -> None:
    """Queued past the step's deadline, the gate judged nothing: GateNotStarted, never the gate's
    own timeout and never a chain error. The step's deadline still bounds the whole run."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    adapter.config["routes"]["example/project"]["check"] = gate_script(30.0, 0.0, start=False)
    adapter.step_seconds = 3  # A 2.4-second step after its closing reserve.
    started = time.monotonic()
    result = adapter.invoke("check", p)
    assert time.monotonic() - started < 10
    assert result["passed"] is False
    assert result["detail"] == "the landing gate did not start before the step deadline"
    fresh = GitAdapters(adapter.config)  # One process per step: no verdict carried from the draft above.
    fresh.step_seconds = 3
    result = fresh.invoke("draft", {**payload(), "claim": "queued-claim"})
    assert result["reason"] == "draft checks red: the landing gate did not start before the step deadline"


def test_a_host_that_gave_up_queueing_is_a_gate_not_started_not_a_chain_error(
    repository: Repository,
) -> None:
    """The host's own permit wait ran out (exit 75, GATE_NOT_STARTED): the gate never started, so
    the check is not passed and names why, never a GateCouldNotRun chain error."""
    from praxis.process import GATE_NOT_STARTED
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    body = json.dumps({"outcome": "could_not_run", "could_not_run": "gate permit",
                       "reason": "waited 420s", "reason_code": "gate_permit_wait_expired"})
    gate_says(adapter, body, GATE_NOT_STARTED)
    result = adapter.invoke("check", p)
    assert result["passed"] is False
    assert result["detail"] == "the landing gate did not start: waited 420s: banner"
    assert result["gate_reason_code"] == "gate_permit_wait_expired"
    fresh = GitAdapters(adapter.config)
    draft = fresh.invoke("draft", {**payload(), "claim": "queued-claim"})
    assert draft["drafted"] is False and draft["gate_reason_code"] == "gate_permit_wait_expired"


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


class _Replay(Adapters):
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
    assert Runner(ledger, _Replay(result), lease_seconds=60, models=MODELS).once() == "budget_stop"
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
    assert Runner(ledger, _Replay(result), lease_seconds=60, models=MODELS).once() == "needs_fix"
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
    from praxis.adapters import cli_note, cli_result
    # Malformed output (a line that is no document) is read as nothing, never scavenged.
    assert cli_result("not json\n{\"type\": \"turn.completed\"}", "events") == {} and cli_note({}) == ""
    assert cli_result('{"type": "turn.completed"}', "events") == {}
    assert cli_result('{"type": "result", "subtype": "error_max_turns", "is_error": true, '
                      '"num_turns": 30}', "result")["subtype"] == "error_max_turns"


def events(text: str) -> list[str]:
    """A CLI drafter's event stream whose final answer is `text`."""
    rows = [{"type": "item.completed", "item": {"type": "agent_message", "text": text}},
            {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}]
    return [sys.executable, "-c", "import json; [print(json.dumps(r)) for r in " + repr(rows) + "]"]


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
    from praxis.adapters import NO_REASON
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


def _assert_no_change_prompts_after_tools(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]],
) -> None:
    from praxis.adapters import NO_REASON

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
    from praxis.adapters import no_change
    said = no_change("NO-CHANGE: blocked: token AKIA" + "A" * 16 + " " + "x" * 2000)
    assert said.startswith("the drafter says blocked: ") and "AKIA" + "A" * 16 not in said
    assert len(said) < 700
    assert no_change("I could not find the file.") == "the drafter gave no reason"
    assert no_change("NO-CHANGE: done") == "the drafter says done"


def test_the_drafter_is_asked_to_say_why_when_it_changes_nothing(repository: Repository) -> None:
    adapter, repo, _ = repository
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        "import sys; from pathlib import Path; Path('example.txt').write_text(sys.stdin.read())"]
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
SEND_BACK_DRAFTER = [sys.executable, "-c",
    "import sys; from pathlib import Path; prompt = sys.stdin.read(); "
    "calls = Path('../calls'); calls.write_text(calls.read_text() + 'x' if calls.exists() else 'x'); "
    "Path('example.txt').write_text('fixed' if 'gate is red on them' in prompt else 'after\\n')"]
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
    from praxis.adapters import SEND_BACKS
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

    def gate(_route: dict[str, Any], _base: str, _head: str, tree: Path,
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
    assert result["reason"] == DEADLINE
    assert (tree / "example.txt").read_text() == "partial edit before timeout"
    first_edit = "after\n" if lane == "codex" else "credit change"
    assert gates == ([] if session == "first" else [first_edit])
    assert git(remote, "branch", "--list", "praxis/*") == ""

    ledger.admit(issue())
    runner = Runner(ledger, adapter, lease_seconds=60, models=MODELS)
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
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        "import sys; from pathlib import Path; Path('example.txt').write_text(sys.stdin.read())"]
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


CLOSE_TOOL = [sys.executable, "-c", "import json, sys; from pathlib import Path; "
              "request = json.load(sys.stdin); "
              "Path('../closed.json').write_text(json.dumps(request)); "
              "print(json.dumps({'closed': True, 'comment_url': 'https://example.invalid/c/1'}))"]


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
            "head": None, "verdict": "pass", "reason": "line 1 says it", "findings": []}}],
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


JOB = "to_agent: split (token_limit): draft refused before push: draft response hit the output token limit"
SPLIT: dict[str, Any] = {"action": "split", "reason": "two halves", "issues": [
    {"title": "Return the total", "changes": {"example.txt": "Write the total on line 1"}, "inputs": [],
     "acceptance": {"kind": "file", "target": "example.txt", "expected": "line 1 equals 42"}},
    {"title": "Check the input", "changes": {"test_x.py": "Test zero is a valid input"}, "inputs": [],
     "acceptance": {"kind": "test", "target": "test_x.py::test_zero", "expected": "passes"}}]}


def agent_job(adapter: GitAdapters, answer: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """A codex agent job on the stopped item, its answer `answer`; the payload and the draft result."""
    adapter.config.update(close_command=CLOSE_TOOL)
    rows = [{"type": "item.completed", "item": {"type": "agent_message", "text": answer}},
            {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}]
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c", (
        "import json, sys; from pathlib import Path; Path('../prompt.txt').write_text(sys.stdin.read()); "
        "[print(json.dumps(r)) for r in " + repr(rows) + "]")]
    p = payload()
    p.update(lane="codex", run_id="test-run", tracker_repo="tracker", tracker_issue=1, job=JOB)
    return p, adapter.invoke("draft", p)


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
            "head": None, "verdict": "pass", "reason": "covers it", "findings": []}}],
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
                     "input": {"head": None, "verdict": "pass", "reason": "covers it",
                               "findings": []}}], "usage": {}, "model": "m"})
    assert adapter.invoke("review", p)["proposal_checked"] is True


def test_file_passes_typed_records_to_the_native_github_transport(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praxis import github
    from praxis.records import FiledIssue, FileReceipt, Replacement

    adapter, _, _ = repository
    p, result = agent_job(adapter, json.dumps(SPLIT))
    documents = [row["record"] for row in result["proposal"]["issues"]]
    p.update(head=result["base"], replacements=documents)
    adapter.config["github"] = {"tracker_repo": "example/tracker"}

    def transport(*_args: object) -> object:
        pytest.fail("the stub filer owns the transport")

    def file_issues(client: github.Transport, tracker: str, number: int,
                    records: list[Replacement]) -> FileReceipt:
        assert client is transport
        assert (tracker, number) == ("example/tracker", 1)
        assert records == [Replacement.model_validate(document) for document in documents]
        return FileReceipt(filed=True, issues=[
            FiledIssue(issue=number, key=record.key()) for number, record in enumerate(records, 7)])

    adapter.github = transport
    monkeypatch.setattr(github, "file_issues", file_issues)
    receipt = adapter.file(p)
    assert isinstance(receipt, FileReceipt)
    assert adapter.invoke("file", p) == receipt.model_dump(mode="json")
    p["tracker_repo"] = "somewhere-else"
    with pytest.raises(Exception, match="filing requires the configured GitHub tracker"):
        adapter.invoke("file", p)


BOX = "/srv/example-box"


def public_only(adapter: GitAdapters) -> dict[str, Any]:
    """`codex` as a public-only model, the item's target listed public, and an operator box path."""
    adapter.models["codex"]["visibility"] = ["public"]
    adapter.config.update(public_repos=["example/project"], publication_patterns={"box path": BOX})
    p = payload()
    p["specification"] = {**p["specification"], "target_repo": "example/project"}
    return p


def test_a_prompt_carrying_an_operator_box_path_is_refused_for_a_public_only_model(
    repository: Repository,
) -> None:
    """The issue text passes, but the prompt as sent would carry a box path (here in a gate argument
    that is not itself a path): the whole prompt is checked, and nothing is set up or sent."""
    adapter, _, _ = repository
    p = public_only(adapter)
    adapter.config["routes"]["example/project"]["check"] = [
        sys.executable, "-c", GREEN, f"--root={BOX}/venv"]
    result = adapter.invoke("draft", p)
    assert (result["drafted"], result["pushed"], result["reason"]) == (
        False, False, "a public-only model may not read this issue: "
                      "private: publication check found box path in the prompt")
    assert not (Path(adapter.config["worktrees"]) / "test-claim").exists()
    adapter.models["codex"]["visibility"] = ["public", "private"]
    assert SHA.fullmatch(adapter.invoke("draft", p)["head"])


def test_the_gate_line_names_the_command_never_where_the_operator_installed_it(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    p = public_only(adapter)
    adapter.config["routes"]["example/project"]["check"] = [f"{BOX}/venv/bin/python", f"{BOX}/gate.py",
                                                            "--base", "{base}"]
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
        return "", {}

    monkeypatch.setattr(adapter, "native_call", fake_native_call)
    assert SHA.fullmatch(adapter.invoke("draft", p)["head"])
    assert "- python gate.py --base " in told[0] and BOX not in told[0]


def test_a_red_gate_output_carrying_a_box_path_is_withheld_from_a_public_only_model(
    repository: Repository,
) -> None:
    adapter, _, _ = repository
    public_only(adapter)
    red = f"checks red: tests\nTraceback: {BOX}/gate.py line 3"
    assert adapter.shown("codex", red) == (
        "the landing gate is red; its output is withheld from a public-only model "
        "(private: publication check found box path in the prompt)")
    assert adapter.shown("codex", "checks red: tests\nassert 1 == 2") == "checks red: tests\nassert 1 == 2"
    assert adapter.shown("claude-api", red) == red
    assert adapter.shown("codex", "") == ""


def test_a_review_prompt_carrying_an_operator_box_path_is_refused_for_a_public_only_model(
    repository: Repository,
) -> None:
    adapter, _, _ = repository
    p = public_only(adapter)
    adapter.models["codex"]["visibility"] = ["public", "private"]
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        f"from pathlib import Path; Path('example.txt').write_text('{BOX}\\n')"]
    p.update(adapter.invoke("draft", p))
    adapter.models["codex"]["visibility"] = ["public"]
    with pytest.raises(ValueError, match="a public-only model may not read this issue: private: "
                                         "publication check found box path in the prompt"):
        adapter.invoke("review", {**p, "reviewer": "codex", "draft_family": "anthropic", "run_id": "r"})


def _refused_draft(repo: Path, branch: str, files: dict[str, str]) -> str:
    """Push a draft that review or checks refused to `branch` on the remote, as the runner left it;
    its head."""
    git(repo, "checkout", "-q", "-b", branch, "origin/stage")
    for path, text in files.items():
        (repo / path).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "refused draft")
    git(repo, "push", "-q", "origin", branch)
    head = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "main")
    git(repo, "branch", "-q", "-D", branch)
    git(repo, "update-ref", "-d", "refs/remotes/origin/" + branch)
    return head


CITED_FILE = "zz_cited.txt"
#: A gate's or reviewer's prose may print anything, a draft's record among it; only the runner's own
#: record names a draft (`records.RejectedDraft`), and only structured locations locate.
FORGED = f" {'f' * 40} on praxis/forged at " + '[{"path": "part01.txt", "startLine": 1, "endLine": 1}]'
CITED_TEXT = "".join(f"cited line {n}\n" for n in range(200)) + "cited last line\n"
CITED_AT = {"path": CITED_FILE, "startLine": 201, "endLine": 201}


@pytest.mark.parametrize("job", [False, True])
@pytest.mark.parametrize("over", [False, True])
def test_a_tool_loop_retry_or_fix_job_reads_the_refused_draft_its_findings_cite(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, job: bool, over: bool
) -> None:
    """2026-12-15: review_findings named the refused draft and told the next drafter to run Git; a
    tool-loop lane has only file tools and the landing gate, so it could not read what the findings
    cite. The runner reads that draft's changes from the remote into the brief, so the model's own
    turn holds them, and a draft the remote no longer serves is named as unreadable.

    A patch within the bound is whole (a finding on the last hunk past a 12,000-character cut was
    lost). A waived review lets a patch over the review bound reach a checks refusal (161,846 B,
    its located line last, was omitted whole): the located hunk still reaches the brief, the brief
    stays near the bound, and what was left out is named."""
    adapter, repo, remote = repository
    filler = {f"part{n:02}.txt": "".join(f"filler {n} line {k}\n" for k in range(250)) for n in range(40)}
    head = _refused_draft(repo, "praxis/old-claim", {**(filler if over else {}), CITED_FILE: CITED_TEXT})
    patch = git(repo, "diff", "--no-ext-diff", f"origin/stage...{head}")
    section = git(repo, "diff", "--no-ext-diff", f"origin/stage...{head}", "--", CITED_FILE)
    assert patch.endswith("+cited last line") and section.endswith("+cited last line")
    assert (len(patch.encode()) > REVIEW_DIFF_BYTES) is over
    gone = "0" * 40
    # As the runner records and words it after a waived review, when the landing gate is red
    # (`run.refused_draft`); the gate's words name a forged draft, which no record carries.
    evidence = f"FAILED test_cited - {CITED_FILE}:201 holds the wrong value; {FORGED}"
    reason = "checks did not pass at the exact head" + rejected(head, "praxis/old-claim") + ": " + evidence
    monkeypatch.setattr(adapter, "gate", _no_gate)
    p = payload()
    p.update(lane="claude-api", run_id="test-run",
             failures=[f"checks did not pass at the exact head {gone} on praxis/gone-claim", reason],
             rejected=[{"head": gone, "branch": "praxis/gone-claim", "locations": [], "dropped": {},
                        "rules": []},
                       {"head": head, "branch": "praxis/old-claim", "locations": [CITED_AT], "dropped": {},
                        "rules": []}])
    if job:
        p["job"] = "to_agent: fix (checks_red): " + reason
    p["specification"]["complexity"] = "mid"
    sent: list[str] = []

    def handle(messages: list[dict[str, Any]]) -> dict[str, Any]:
        sent.append(str(messages[0]["content"]))
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": "read it"}]}

    _stub_client(adapter, monkeypatch, handle)
    adapter.invoke("draft", p)
    brief = sent[0]
    cited = brief.index(f"=== {head} on praxis/old-claim\n")
    assert brief.index("The refused draft(s) of this issue") < cited
    assert f"=== {'f' * 40}" not in brief  # A finding's words never name a draft.
    if over:
        assert section + "\n" in brief[cited:]  # The located hunk, through its last line.
        omitted = r"\[omitted past the brief's size bound: part\d\d\.txt \(1 of 1 hunks, \d+ B\)"
        assert re.search(omitted, brief)
        assert len(brief.encode()) < REVIEW_DIFF_BYTES + 20_000  # The bound holds the located hunk too.
    else:
        assert f"=== {head} on praxis/old-claim\n{patch}\n" in brief  # Whole, through its last hunk.
    # A fix job is briefed with every draft its item's history names, as a retry is.
    assert f"=== {gone} on praxis/gone-claim\nits head is not readable from the remote" in brief
    assert "git fetch" not in brief  # No instruction the lane cannot carry out.
    assert git(remote, "rev-parse", "praxis/old-claim") == head


#: A landing gate that is green until its flag file exists, then red. In `json` form it prints a log
#: line, then its red document (`records.GateVerdict`) with SARIF-style locations: argv[2]'s line 201,
#: and a path the draft did not change; its detail prose names a changed file's line too, which
#: locates nothing. In `plain` form it prints only prose: no verdict, so nothing is located.
RED_WHEN_FLAGGED = (
    "import json, sys; from pathlib import Path\n"
    "flag, cited, form, forged = sys.argv[1:]\n"
    "said = cited + ':201: AssertionError: holds the wrong value; see part00.txt:3' + forged\n"
    "if Path(flag).exists():\n"
    "    print('gate: tests ran', file=sys.stderr)\n"
    "    print(json.dumps({'outcome': 'red', 'failed_step': 'tests', 'failing': ['test_cited'],\n"
    "                      'detail': said,\n"
    "                      'locations': [\n"
    "        {'path': cited, 'startLine': 201, 'endLine': 201},\n"
    "        {'path': 'not-changed.txt', 'startLine': 1, 'endLine': 1}]})\n"
    "          if form == 'json' else 'FAILED test_cited - ' + said)\n"
    "    sys.exit(1)\n"
    f"print({GREEN_DOCUMENT!r})\n")


class _WaivedRedRun(Adapters):
    """The runner's adapters for a waived review whose landing gate is red: the real Git draft and
    check steps (credit lanes through a stub client), the gate going red at the check (`flag`)."""
    commands: ClassVar[dict[str, list[str]]] = {}

    def __init__(self, git_adapters: GitAdapters, flag: Path) -> None:
        super().__init__()
        self.git_adapters, self.flag = git_adapters, flag

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        if step == "draft":
            self.effects.append(step)
            return self.git_adapters.invoke("draft", payload)
        if step == "check":
            self.effects.append(step)
            self.flag.touch()  # The draft's own gate run was green; the landing gate is red.
            return self.git_adapters.invoke("check", payload)
        if step == "budget":
            return {**super().invoke(step, payload),
                    "credit": {name: {"allowed": True} for name in ("claude-api", "other-api")}}
        if step == "review":
            raise AssertionError("a waived review calls no reviewer")
        return super().invoke(step, payload)


@pytest.mark.parametrize(("cited", "form"), [
    *((path, "json") for path in ("zz_cited.txt", "zz cited.txt", "zz_citéd.txt", "zz/nested/cited.txt",
                                  "zz/x\rcited.txt", "zz/x\ncited.txt")),
    ("zz/x\rcited.txt", "plain"), ("zz_cited.txt", "plain")])
def test_a_waived_review_then_red_checks_over_the_bound_reaches_the_retry_and_the_fix_job(
    repository: Repository, ledger: Ledger, monkeypatch: pytest.MonkeyPatch, cited: str, form: str
) -> None:
    """Codex's regression for praxis PR 94, through the real runner: a credit draft whose single patch
    is over the review bound lands on a waived review, its checks go red with a gate verdict locating
    the patch's last line, and both the retry (another family's credit lane) and then the fix job are
    briefed, in their first model turn, with the located hunk. The located path is any valid Git
    path: an underscore, a space, a non-ASCII character, a nested directory, and a `\r` or `\n`
    beside its twin. A location the draft did not change is dropped and counted; a path in the
    verdict's prose locates nothing. A gate that prints no verdict fails closed: the refusal records
    why, no location is guessed from its text, and the brief keeps patch order."""
    adapter, repo, _ = repository
    filler = {f"part{n:02}.txt": "".join(f"filler {n} line {k}\n" for k in range(250)) for n in range(40)}
    twin = {"zz/x\rcited.txt": "zz/x\ncited.txt", "zz/x\ncited.txt": "zz/x\rcited.txt"}.get(cited)
    files = {**filler, **({twin: "the other twin\n"} if twin else {}), cited: CITED_TEXT}
    models = table({
        **{k: v for k, v in MODELS.items() if k == "codex"},
        "claude-api": {**MODELS["claude-api"], "draft": ["low"]},
        "other-api": {**MODELS["claude-api"], "family": "google", "draft": ["low"], "target": "other-api"},
    })
    adapter.models = models
    flag = repo.parent / "landing-gate-red"
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c", RED_WHEN_FLAGGED, str(flag),
                                                            cited, form, FORGED]
    first: list[str] = []

    def handle(messages: list[dict[str, Any]]) -> dict[str, Any]:
        if len(messages) == 1:
            first.append(str(messages[0]["content"]))
        if len(first) == 1 and len(messages) == 1:  # The first draft writes the over-bound patch.
            return {"stop_reason": "tool_use", "content": [
                {"type": "tool_use", "id": f"w{n}", "name": "write_file",
                 "input": {"path": path, "content": text}} for n, (path, text) in enumerate(files.items())]}
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": "nothing to change"}]}

    _stub_client(adapter, monkeypatch, handle)
    item = Issue(repo="example/project", issue=1, files=sorted(files), checks=["python -m pytest"],
                 acceptance=["Returns the expected result"], visibility="public", complexity="low")
    ledger.admit(item)
    waiver = {"active": True, "complexities": ["low"]}

    def run(lane: str, **kwargs: Any) -> str:
        return Runner(ledger, _WaivedRedRun(adapter, flag), lease_seconds=60, models=models, drafters=[lane],
                      reviewers=["codex"], review_waiver=waiver, **kwargs).once()

    assert run("claude-api") == "needs_fix"
    row = ledger.get("example/project", 1)
    assert [h["stage"] for h in row["history"][-3:]] == ["drafted", "reviewed", "needs_fix"]
    assert row["history"][-2]["evidence"]["verdict"] == "waived"  # Review waived, then checks red.
    head = row["history"][-3]["evidence"]["head"]
    patch = git(repo, "diff", "--no-ext-diff", f"origin/stage...{head}")
    section = os.fsdecode(subprocess.check_output(  # Bytes: a text pipe would turn `\r` into `\n`.
        ["git", "-C", str(repo), "diff", "--no-ext-diff", f"origin/stage...{head}", "--",
         ":(literal)" + cited])).strip()
    # Over the bound, the located file sorted after all the filler, its located line its last.
    assert len(patch.encode()) > REVIEW_DIFF_BYTES and section.endswith("+cited last line")
    assert code(row["reason"]) == "checks_red" and row["reason"].startswith(
        f"checks did not pass at the exact head {head} on praxis/")
    # The display line repeats the gate's words, a forged draft record among them; the runner's
    # record keeps the structured location's path and names only the real draft.
    assert "test_cited" in row["reason"] and FORGED.split(" at ")[0] in row["reason"]
    record = row["history"][-1]["evidence"]["rejected"]
    if form == "json":
        assert (record["head"], record["locations"], record["dropped"]) == (
            head, [{"path": cited, "startLine": 201, "endLine": 201}], {"not_changed": 1})
    else:
        assert "gate verdict refused" in row["reason"]
        assert (record["head"], record["locations"], record["dropped"]) == (head, [], {"invalid_verdict": 1})
    assert ledger.daily(datetime.now(UTC).date())["refused_drafts"] == {
        "located": form == "json", "unlocated": form == "plain", "dropped": record["dropped"],
        "invalid_verdicts": {}, "done_refusals": {}, "replacement_refusals": {}}
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1
    assert run("other-api") == "needs_fix"  # The retry, by another model: it changes nothing.
    assert ledger.requeue_outcomes([("example/project", 1)], reason="retry", now=datetime.now(UTC),
                                   environment="", before=later()).agent_jobs == 1
    assert ledger.get("example/project", 1)["reason"].startswith("to_agent: fix")
    run("claude-api", agents=["claude-api"])  # The fix job.
    assert len(first) == 3
    for brief in first[1:]:  # The retry's first turn, then the fix job's.
        at = brief.index(f"=== {head} on praxis/")
        # Located: the hunk, through its last line. Unlocated: patch order, nothing guessed.
        assert (section + "\n" in brief[at:]) is (form == "json")
        assert "[omitted past the brief's size bound: part" in brief[at:]
        assert f"=== {'f' * 40}" not in brief  # A finding's words never name a draft.
    assert first[2].startswith("Work only through") and "This issue stopped for an agent" in first[2]


def test_an_older_refused_draft_that_does_not_fit_beside_newer_ones_is_named_not_cut(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every hunk is whole or named with its file's size: never cut mid-hunk. Newest first."""
    adapter, repo, _ = repository
    older = _refused_draft(repo, "praxis/older", {"example.txt": "older\n" * 50})
    newer = _refused_draft(repo, "praxis/newer", {"example.txt": "newer\n"})
    size = len(git(repo, "diff", "--no-ext-diff", f"origin/stage...{newer}").encode())
    # Room for the lead, both headings, the newer patch and a note naming the older one: not its patch.
    headings = len(f"=== {newer} on praxis/newer\n=== {older} on praxis/older\n")
    monkeypatch.setattr("praxis.adapters.REVIEW_DIFF_BYTES", len(REJECTED) + headings + size + 80)
    base = git(repo, "rev-parse", "origin/stage")
    drafts: list[RejectedDraft] = [
        {"head": older, "branch": "praxis/older", "locations": [], "dropped": {}},
        {"head": newer, "branch": "praxis/newer", "locations": [], "dropped": {}}]
    brief = adapter.rejected_changes("claude-api", repo, base, drafts)
    first = brief.index(f"=== {newer} on praxis/newer\n")
    assert first < brief.index(f"=== {older} on praxis/older\n[omitted past the brief's size bound: "
                               "example.txt (1 of 1 hunks, ")
    assert "+newer" in brief and "+older" not in brief


def _at(path: str, first: int, last: int | None = None) -> Location:
    return Location(path=path, startLine=first, endLine=first if last is None else last)


def test_a_patch_over_the_bound_keeps_the_located_hunks_then_whole_hunks_and_names_the_rest() -> None:
    """Pure: within the room, the located hunk first, then the located file's other hunks, then any
    other whole hunk that fits; nothing past the room, and what is left out is named. A patch within
    the room is returned as it is."""
    def hunk(start: int, body: str) -> str:
        return f"@@ -{start},1 +{start},1 @@\n-old\n+{body}\n"
    a = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n" + hunk(1, "a1" * 20) + hunk(50, "a50")
    b = "diff --git a/b.py b/b.py\n--- a/b.py\n+++ b/b.py\n" + hunk(1, "b1" * 40)
    patch = [("a.py", a), ("b.py", b)]
    assert _brief(patch, [], len(a + b)) == (a + b, len(a + b))
    # No exemption from the bound: with no room for even the note, nothing is emitted.
    assert _brief(patch, [_at("a.py", 50)], 1) == ("", 0)
    assert _brief(patch, [_at("a.py", 50)], 10) == ("[omitted]\n", 10)
    every = "[omitted past the brief's size bound: a.py (2 of 2 hunks, 91 B); b.py (1 of 1 hunks, 103 B)]\n"
    assert _brief(patch, [_at("a.py", 50)], len(every)) == (every, len(every))
    head_a = len(a.split("@@")[0])
    note = "[omitted past the brief's size bound: a.py (1 of 2 hunks, 63 B); b.py (1 of 1 hunks, 103 B)]\n"
    text, _ = _brief(patch, [_at("a.py", 50)], head_a + 28 + len(note))
    assert "+a50" in text and "+a1a1" not in text and "+b1" not in text and text.endswith(note)
    rest_b = "[omitted past the brief's size bound: b.py (1 of 1 hunks, 103 B)]\n"
    text, _ = _brief(patch, [_at("a.py", 50)], len(a) + len(rest_b))
    assert "+a1a1" in text and "+a50" in text and text.endswith(rest_b)  # Located file next.
    text, _ = _brief(patch, [], len(a) + len(rest_b))
    assert text.startswith(a) and text.endswith(rest_b)  # No location: patch order.
    # Lines 0-0 locate the whole file; a range locates each hunk it overlaps.
    rest_a = "[omitted past the brief's size bound: a.py (2 of 2 hunks, 91 B)]\n"
    text, _ = _brief(patch, [_at("b.py", 0)], len(b) + len(rest_a))
    assert text.startswith(b.split("@@")[0]) and "+b1" in text and text.endswith(rest_a)
    text, _ = _brief(patch, [_at("a.py", 1, LINE_MAX)], len(a) + len(rest_b))
    assert "+a1a1" in text and "+a50" in text and text.endswith(rest_b)


def _brief(files: list[tuple[str, str]], cited: list[Location], room: int) -> tuple[str, int]:
    brief = Brief(room)
    patch_brief(files, cited, brief)
    return brief.text, brief.used


def test_every_emitted_brief_byte_is_accounted_within_the_bound() -> None:
    """Property, over many generated patches, locations, drafts and rooms (0 included): what a
    brief emits is exactly the bytes it accounts, never past its room, and every hunk in it is whole
    (2026-12-16: with no room left a brief reported 0 bytes used and emitted 62, an omission note
    and a draft heading that were never counted)."""
    rng = random.Random(94)
    for _ in range(400):
        drafts: list[tuple[str, str, list[tuple[str, str]] | None, list[Location]]] = []
        for d in range(rng.randrange(0, 4)):
            files: list[tuple[str, str]] = []
            for f in range(rng.randrange(0, 4)):
                path = rng.choice(["a.py", "dir/b é.py", f"f{f}.txt"])
                bodies = ["x", "é" * 9, "y" * 70]
                hunks = "".join(f"@@ -{n * 10},1 +{n * 10},1 @@\n-old\n+{rng.choice(bodies)}\n"
                                for n in range(1, rng.randrange(1, 5)))
                files.append((path, f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n" + hunks))
            cited = [_at(rng.choice(["a.py", "f0.txt", "other.py"]), rng.randrange(0, 40))
                     for _ in range(rng.randrange(0, 3))]
            read = None if rng.random() < 0.2 else files
            drafts.append((f"{d:040x}", f"praxis/d{d}", read, cited))
        whole = sum(len("".join(diff for _, diff in read or []).encode()) for _, _, read, _ in drafts)
        for room in (0, 1, 9, 10, rng.randrange(0, whole + 400), whole + 400):
            for _, _, read, cited in drafts:
                text, used = _brief(read or [], cited, room)
                assert used == len(text.encode()) <= room
                hunks = [re.split(r"(?m)^(?:diff --git|\[omitted)", h)[0]
                         for h in re.split(r"(?m)^(?=@@ )", text)[1:]]
                assert all(h in "".join(d for _, d in read or []) for h in hunks)
            text = rejected_brief(drafts, room)
            assert len(text.encode()) <= room
            assert text == "" or text.startswith(REJECTED)


def test_only_a_changed_path_is_located_once_under_the_cap() -> None:
    """Pure (`adapters.locate`): a location's path must be byte-equal to one the draft changed, else
    it is dropped as `not_changed`; a duplicate is kept once; past 50, `over_cap`. Nothing is read
    from text: the given list is already the validated contract."""
    changed = {os.fsencode(path) for path in ("a.py", "x\rb.py", "é.py", "pkg/mod.py")}
    found, dropped = locate(changed, [
        _at("a.py", 3), _at("a.py", 3), _at("x\rb.py", 1), _at("x\nb.py", 1), _at("é.py", 2),
        _at("mod.py", 4), _at("other-a.py", 3)])
    assert found == [_at("a.py", 3), _at("x\rb.py", 1), _at("é.py", 2)]
    assert dropped == {"not_changed": 3}  # A twin, a bare name and a longer name are other paths.
    found, dropped = locate(changed, [_at("pkg/mod.py", n) for n in range(1, 60)])
    assert len(found) == 50 and found[0] == _at("pkg/mod.py", 1) and dropped == {"over_cap": 9}
    assert locate(changed, []) == ([], {})


def test_a_reviewer_finding_with_locations_is_located_and_its_prose_is_not(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A review's findings carry SARIF-style locations (`records.Finding`): the ones on a changed path
    are recorded, one on another path is dropped and counted, and a finding whose message names a
    changed line but gives no location locates nothing. The credit reviewer is forced to the
    contract's own schema."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    from test_credit import ANSWER, client
    located: dict[str, Any] = {"ruleId": "correctness",
                               "message": "example.txt:1 holds the old value; other.txt:9 too",
                               "locations": [{"path": "example.txt", "startLine": 1, "endLine": 1},
                                             {"path": "other.txt", "startLine": 9, "endLine": 9}]}
    prose: dict[str, Any] = {"message": "see example.txt:2 and example.txt",
                             "locations": []}
    answer = {"head": None, "verdict": "findings", "reason": "example.txt:1 is wrong",
              "findings": [located, prose]}
    verdict = {**ANSWER, "stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "toolu_test", "name": "verdict", "input": answer}]}
    api, calls, _ = client(verdict)

    def get_client(_name: str, _payload: dict[str, Any] | None = None) -> CreditClient:
        return api

    monkeypatch.setattr(adapter, "client", get_client)
    adapter.config["review"] = {"max_tokens": 1000}
    p["reviewer"] = "claude-api"
    result = adapter.invoke("review", p)
    assert result["locations"] == [{"path": "example.txt", "startLine": 1, "endLine": 1}]
    assert result["dropped"] == {"not_changed": 1}
    # One home: history keeps the findings' messages; their locations only in the filtered record.
    assert result["findings"] == [{**located, "locations": []}, prose]
    body = calls[0][1]
    assert body is not None
    assert body["tools"][0]["input_schema"] == REVIEW_VERDICT_SCHEMA
    # An answer off the contract is no verdict: recorded with its reason, never read for meaning.
    loose = {**answer, "findings": ["example.txt:1 holds the old value"]}
    api, _, _ = client({**ANSWER, "stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "toolu_test", "name": "verdict", "input": loose}]})
    invalid = adapter.invoke("review", p)
    assert "verdict" not in invalid and "locations" not in invalid
    assert invalid["invalid_verdict"]["code"] == "contract_refused"
    assert invalid["invalid_verdict"]["detail"].startswith("review verdict refused: findings[0]")


def test_a_codex_reviewer_is_given_the_shipped_verdict_schema(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An `events` (codex exec) CLI reviewer gets the shipped `review_verdict.schema.json` as its
    structured-output schema; a draft step does not."""
    from praxis.adapters import REVIEW_SCHEMA
    adapter, repo, _ = repository
    seen: list[list[str]] = []

    def command(argv: list[str], *_args: Any, **_kwargs: Any) -> str:
        seen.append(argv)
        return ""

    monkeypatch.setattr(adapter, "command", command)
    for step in ("review", "draft"):
        adapter.native_call("codex", repo, "prompt", {"claim": "c", "run_id": "r"}, step)
    assert seen[0][-2:] == ["--output-schema", REVIEW_SCHEMA] and "--output-schema" not in seen[1]
    adapter.models["codex"]["review_argv"] = ["codex", "exec", "--json", "-"]
    adapter.native_call("codex", repo, "prompt", {"claim": "c", "run_id": "r"}, "review")
    assert seen[2] == ["codex", "exec", "--json", "--output-schema", REVIEW_SCHEMA, "-"]
    assert json.loads(Path(REVIEW_SCHEMA).read_text())["title"] == "ReviewVerdict"


def test_no_brief_builder_reads_a_prose_field() -> None:
    """Since praxis#94, locations come only from the typed contracts' fields, never out of a prose or
    summary field, and an answer is parsed whole or not at all. Every function that turns a refusal
    or a done claim into the next brief (its record, its locations, its patch selection, its
    excerpts) is read here, and none may touch a prose field (a finding's `message`, a verdict's
    `reason`, a gate's `detail` or `failing`, a claim's `evidence`, a refusal's reason text) except
    to mask it for display. No ingress (a reviewer's, gate's or drafter's answer) searches a reply
    for JSON. The retired text matchers are gone."""
    import ast
    import inspect
    import textwrap

    import praxis.adapters
    import praxis.verdict
    from praxis import run
    prose = {"message", "reason", "detail", "failing", "findings", "evidence", "output"}
    builders = [praxis.adapters.locate, praxis.adapters.patch_brief, GitAdapters.located,
                GitAdapters.rejected_changes, GitAdapters.done_evidence, run.refused_draft]
    ingress = [praxis.adapters.gate_document, praxis.adapters.drafter_answer,
               GitAdapters.ask, GitAdapters.review, GitAdapters.check]
    scavenging = {"raw_decode", "JSONDecoder", "loads", "find", "index", "findall", "finditer", "search"}

    def tree_of(function: Callable[..., Any]) -> ast.AST:
        return ast.parse(textwrap.dedent(inspect.getsource(function)))

    for builder in builders:
        tree = tree_of(builder)
        masked = {id(node) for call in ast.walk(tree) if isinstance(call, ast.Call)
                  and ast.unparse(call.func) == "failure_tail" for node in ast.walk(call)}
        names = {node.attr for node in ast.walk(tree)
                 if isinstance(node, ast.Attribute) and id(node) not in masked}
        # A prose key read: `x["reason"]`, `x.get("reason")` or `"reason" in x`.
        read = [node.slice for node in ast.walk(tree) if isinstance(node, ast.Subscript)]
        read += [node.args[0] for node in ast.walk(tree) if isinstance(node, ast.Call) and node.args
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "get"]
        read += [node.left for node in ast.walk(tree) if isinstance(node, ast.Compare)]
        keys = {node.value for node in read if isinstance(node, ast.Constant) and node.value in prose}
        assert not (names & prose) and not keys, builder.__name__
    for function in ingress:
        calls = {ast.unparse(node.func).rsplit(".", 1)[-1] for node in ast.walk(tree_of(function))
                 if isinstance(node, ast.Call)}
        assert not (calls & scavenging), (function.__name__, calls & scavenging)
    for retired in ("citations", "cited_lines", "CITED_LINE", "gate_evidence", "_path_char", "CITED_LINES",
                    "CITED_TEST", "CITED_COMMIT", "CITED_PULL", "one_object"):
        assert not hasattr(praxis.adapters, retired), retired
    for retired in ("object_text", "one_object", "verdict_object", "VERDICTS"):
        assert not hasattr(praxis.verdict, retired), retired
    # The gate's document is the contract or a refusal: its prose is display only.
    def refused(output: str) -> tuple[str, str]:
        found = praxis.adapters.gate_document(output, 1)
        assert isinstance(found, tuple), found
        return found
    assert refused("FAILED a.py:3 is wrong\n")[0] == "verdict_invalid"
    row: dict[str, object] = {"pin_replay_row": {}}
    red = {"outcome": "red", "failed_step": "lint", "detail": "a.py:3"}
    assert refused(json.dumps({**red, **row})) == (
        "verdict_invalid", "red.pin_replay_row: Extra inputs are not permitted")
    bagged = json.dumps({**red, "properties": row}) + "\n"
    assert praxis.adapters.gate_document(bagged, 1) == GateVerdict(
        outcome="red", failed_step="lint", detail="a.py:3", properties=row)
    # The whole stdout is the one document: a log line before it, or a second document, refuses it.
    assert refused("log\n" + bagged)[1].startswith("Invalid JSON")
    assert refused(bagged + bagged)[1].startswith("Invalid JSON")
    # Over the size bound: refused by its size, never cut to a tail that happens to parse.
    over = " " * (STDOUT_BYTES + 1 - len(bagged)) + bagged
    assert refused(over) == ("verdict_invalid", f"stdout over limit: {STDOUT_BYTES + 1} bytes")


def test_a_failed_draft_back_in_the_shared_queue_is_drafted_with_its_failure_note(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next drafter is briefed with each earlier counted failure as its code and evidence,
    before the task; a first draft carries no brief."""
    adapter, repo, _ = repository
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c",
        "import sys; from pathlib import Path; Path('example.txt').write_text(sys.stdin.read())"]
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
        return "", {}

    monkeypatch.setattr(adapter, "native_call", fake_native_call)
    assert SHA.fullmatch(adapter.invoke("draft", p)["head"])
    assert BOX not in told[0]
    assert "- failed draft_failed (evidence withheld from a public-only model" in told[0]


def test_non_object_budget_result_raises_type_error(repository: Repository) -> None:
    adapter, _, _ = repository
    adapter.config["budget_command"] = [sys.executable, "-c", "print('[]')"]
    with pytest.raises(TypeError, match="invalid budget result"):
        adapter.budget(["codex"])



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
                 report: Path | None = None) -> CommandFailed | None:
            move()
            return None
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


def test_adopt_draft_pins_existing_head_without_calling_a_model(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, repo, remote = repository
    base = git(repo, "rev-parse", "HEAD")
    (repo / "example.txt").write_text("from existing pull request\n")
    git(repo, "commit", "-am", "existing commit")
    head = git(repo, "rev-parse", "HEAD")
    branch = "manual/existing"
    git(repo, "push", "origin", f"HEAD:refs/heads/{branch}")
    request = payload()
    request["specification"]["adopt"] = {"pull": 1, "head": head, "branch": branch,
                                          "author_family": "another-family"}

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("adopted draft called a model")

    monkeypatch.setattr(adapter, "ask", unexpected)
    result = adapter.draft(request)
    assert result == {"drafted": True, "pushed": False, "head": head, "branch": branch,
                      "family": "another-family", "base": base, "target": "stage"}
    _, tree = adapter.pinned({**request, "head": result["head"]})
    assert (tree / "example.txt").read_text() == "from existing pull request\n"
    assert git(remote, "rev-parse", f"refs/heads/{branch}") == head
    adapter.release(request)
    request["specification"]["adopt"]["head"] = base
    assert adapter.draft(request)["reason"] == "adopted pull request head changed"
    request["specification"]["adopt"]["branch"] = "stage"
    with pytest.raises(Refusal, match="invalid adopted head or branch"):
        adapter.draft(request)
    request["specification"]["adopt"].update(branch=branch, head=head)
    adapter.draft(request)
    message = "adoption requires an operator landing adapter for existing pull requests"
    with pytest.raises(Refusal, match=message):
        adapter.land({**request, "head": head})


def adopted_pull(state: str, head: str) -> dict[str, Any]:
    return {"number": 7, "state": "open", "draft": False, "mergeable_state": state,
            "head": {"sha": head, "ref": "manual/branch", "repo": {"full_name": "example/project"}},
            "base": {"ref": "main", "sha": "b" * 40}}


@pytest.mark.parametrize(("state", "approved", "conflict", "attempted"), [
    ("behind", False, False, True),
    ("dirty", False, True, True),
    ("behind", True, False, False),
    ("dirty", True, True, False),
    ("clean", False, False, False),
])
def test_adopt_refresh_uses_update_branch_pinned_to_the_read_head_and_preserves_current_approval(
    state: str, approved: bool, conflict: bool, attempted: bool,
) -> None:
    from praxis.github import GitHubError, refresh_adopted

    old = "a" * 40
    pr = adopted_pull(state, old)
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def send(method: str, path: str, body: dict[str, Any] | None) -> object:
        calls.append((method, path, body))
        if method == "GET":
            return pr  # the head did not move: GitHub could not take the base into it
        if conflict:
            raise GitHubError("HTTP 422", 422)
        return {"message": "Updating pull request branch."}  # 202: GitHub merges asynchronously

    result = refresh_adopted(send, repo="example/project", pull=pr, approved=lambda: approved,
                             adoption={"pull": 7, "branch": "manual/branch", "head": old})
    update = ("PUT", "/repos/example/project/pulls/7/update-branch", {"expected_head_sha": old})
    reread = ("GET", "/repos/example/project/pulls/7", None)
    assert calls == (([update, reread] if conflict else [update]) if attempted else [])
    expected = {"state": "adopt_conflicted"} if conflict else ({"state": "open"} if attempted else {})
    assert result == expected


def test_adopt_refresh_never_updates_a_head_pushed_after_the_approval_check() -> None:
    """praxis#92 review: the author pushes a new head between the read and the write. The update is
    pinned to the read head, GitHub refuses it (422), and the refresh reports the new head for
    re-review instead of updating a revision that never passed the approval check."""
    from praxis.github import GitHubError, refresh_adopted

    old, pushed = "a" * 40, "d" * 40
    live = {"sha": old}
    disabled: list[str] = []

    def send(method: str, path: str, body: dict[str, Any] | None) -> object:
        if method == "PUT":
            assert body == {"expected_head_sha": old}
            if live["sha"] != old:
                raise GitHubError("HTTP 422", 422)
            raise AssertionError("updated a head that moved")
        return adopted_pull("behind", live["sha"])

    def approved() -> bool:
        live["sha"] = pushed  # the push lands after the approval check, before the write
        return False

    result = refresh_adopted(send, repo="example/project", pull=adopted_pull("behind", old),
                             approved=approved, before_update=disabled.append,
                             adoption={"pull": 7, "branch": "manual/branch", "head": old})
    assert result == {"state": "adopt_refreshed", "head": pushed}
    assert disabled == [old, pushed]


@pytest.mark.parametrize("answer", [{"head": {}}, None])
def test_adopt_refresh_raises_a_422_it_cannot_classify(answer: dict[str, Any] | None) -> None:
    from praxis.github import GitHubError, refresh_adopted

    def send(method: str, _path: str, _body: dict[str, Any] | None) -> object:
        if method == "PUT":
            raise GitHubError("HTTP 422", 422)
        return answer

    with pytest.raises(GitHubError, match="HTTP 422"):
        refresh_adopted(send, repo="example/project", pull=adopted_pull("behind", "a" * 40),
                        approved=lambda: False,
                        adoption={"pull": 7, "branch": "manual/branch", "head": "a" * 40})


@pytest.mark.parametrize("merged", [True, False])
@pytest.mark.parametrize("source", [{"sha": "b" * 40}, {}, None])
def test_merge_unknown_when_pull_head_differs_from_expected_head(
    merged: bool, source: dict[str, Any] | None,
) -> None:
    from praxis.github import pull_state

    pull = {"merged": merged, "state": "closed" if merged else "open", "head": source}

    def send(_method: str, path: str, _body: dict[str, Any] | None) -> object:
        return pull if path.endswith("/pulls/7") else []

    assert pull_state(send, repo="example/project", number=7, expected_head="a" * 40) == "unknown"
    pull["head"] = {"sha": "a" * 40}
    assert pull_state(send, repo="example/project", number=7, expected_head="a" * 40) == (
        "merged" if merged else "open")


def test_redesign_reuses_one_linked_tracker_issue_after_a_lost_receipt(repository: Repository) -> None:
    adapter, _, _ = repository
    requests: list[tuple[str, str]] = []
    issues: list[dict[str, object]] = []

    def tracker(method: str, path: str, body: dict[str, Any] | None) -> object:
        requests.append((method, path))
        if method == "POST":
            assert body and "#17" in body["body"]
            issue: dict[str, object] = {"number": 42, **body}
            issues.append(issue)
            return issue
        if "?" in path:
            return issues
        return {"created_at": "2026-01-01T00:00:00Z"}

    adapter.github = tracker
    adapter.config["github"] = {"tracker_repo": "example/project"}
    context = {"tracker_repo": "project", "tracker_issue": 17, "review_epoch": 0}
    assert adapter.invoke("redesign", context) == {"issue": 42}
    assert adapter.invoke("redesign", context) == {"issue": 42}
    assert [path for method, path in requests if method == "POST"] == ["/repos/example/project/issues"]


def test_an_open_landing_without_auto_merge_is_handed_to_githubs_auto_merge_at_its_reviewed_head(
    repository: Repository,
) -> None:
    """A landing that asked to merge but is open with auto-merge off (2026-12-18: four green pull
    requests sat open after a direct merge was requested before their checks finished) is handed
    to GitHub's native auto-merge, pinned to the reviewed head; once on, it is left alone."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open")
    adapter.github = github
    head = "b" * 40
    receipt = {"repo": "example/project", "pull": 7, "auto_merge": True, "head": head}
    assert adapter.invoke("state", receipt) == {"state": "open"}
    assert ("POST", "/graphql", {"query": ENABLE_AUTO_MERGE,
                                 "variables": {"id": "PR_node7", "head": head}}) in github.calls
    calls = len(github.calls)
    assert adapter.invoke("state", receipt) == {"state": "open"}
    assert not [call for call in github.calls[calls:] if call[1] == "/graphql"]


def test_a_landing_that_can_already_merge_is_merged_at_its_reviewed_head(repository: Repository) -> None:
    """GitHub refuses auto-merge for a pull request already in clean status; that one is asked to
    merge now (the branch's queue if it has one), pinned to the same head."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", mergeable_now=True)
    adapter.github = github
    head = "b" * 40
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "head": head}) == {"state": "open"}
    assert ("PUT", "/repos/example/project/pulls/7/merge-async",
            {"merge_action": "default", "sha": head}) in github.calls


@pytest.mark.parametrize(("github", "answer"), [
    (FakeGitHub(runs=(("checks", "failure"), ("other", "failure"))),
     {"state": "checks_red", "reason": "required checks red: checks"}),
    (FakeGitHub(rules=(), classic=()),
     {"state": "unknown", "reason": "its base branch requires no status check: main"}),
])
def test_required_checks_are_read_from_the_base_branchs_rules_not_typed_in_config(
    repository: Repository, github: FakeGitHub, answer: dict[str, str],
) -> None:
    """The checks a landing waits on are its base branch's own required checks: a failed one settles
    the landing red, and a branch that requires none, which GitHub would merge unchecked, is refused.
    Neither is handed to auto-merge."""
    adapter, _, _ = repository
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "head": "b" * 40}) == answer
    assert not [call for call in github.calls if call[1] == "/graphql" or call[0] == "PUT"]


def test_classic_protection_names_the_required_checks_when_no_ruleset_does(repository: Repository) -> None:
    adapter, _, _ = repository
    adapter.github = FakeGitHub(rules=(), classic=("tests",), runs=(("tests", "success"),))
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40}) == {
        "state": "open"}


@pytest.mark.parametrize("payload_extra", [
    {"auto_merge": False, "head": "b" * 40},  # a red line: a person merges it
    {"head": "b" * 40},  # no landing receipt said to merge
])
def test_a_red_line_or_unrequested_landing_is_never_handed_to_auto_merge_by_the_state_step(
    repository: Repository, payload_extra: dict[str, Any],
) -> None:
    adapter, _, _ = repository
    github = FakeGitHub(state="open")
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, **payload_extra}) == {
        "state": "open"}
    assert not [call for call in github.calls if call[1] == "/graphql" or call[0] == "PUT"]


def test_any_other_auto_merge_refusal_is_an_error_not_a_merge() -> None:
    from praxis.github import GitHubError, merge_when_ready

    def send(method: str, path: str, body: dict[str, Any] | None = None) -> object:
        if method == "GET":
            return {"node_id": "PR_node7", "auto_merge": None}
        if path == "/graphql":
            return {"errors": [{"message": "Auto merge is not allowed for this repository"}]}
        raise AssertionError("no merge may be requested")

    with pytest.raises(GitHubError, match="refused auto-merge"):
        merge_when_ready(send, repo="example/project", number=7, sha="b" * 40,
                         pull={"node_id": "PR_node7", "auto_merge": None})


def test_a_failed_auto_merge_handoff_happens_after_the_pending_merge_receipt_never_in_land(
    repository: Repository,
) -> None:
    """A handoff that failed inside land, after the pull request was created, left it open with no
    pending-merge receipt (review of 3a3a250: a read timeout). land now only opens the pull
    request and records the ask; the handoff runs from the state step, where a failure raises to
    the reconciliation's retry wait on a row that already holds its receipt."""
    adapter, _, _ = repository
    github = FakeGitHub(graphql_raises=True)
    adapter.github = github
    p = {**payload(), "tracker_repo": "example/project", "tracker_issue": 1}
    p.update(adapter.invoke("draft", p))
    receipt = adapter.invoke("land", p)
    assert receipt["pending_merge"] is True
    assert not [call for call in github.calls if call[1] == "/graphql"]
    with pytest.raises(GitHubError):
        adapter.invoke("state", {"repo": "example/project", "pull": receipt["pull"],
                                 "auto_merge": True, "head": "b" * 40})


@pytest.mark.parametrize("messages", [
    ["Pull request Pull request is in unstable status"],
    ["Pull request Pull request is in has_hooks status"],
    ["Pull request Pull request is in clean status", "Resource not accessible by integration"],
])
def test_only_an_unambiguous_clean_status_refusal_merges_now(
    repository: Repository, messages: list[str],
) -> None:
    adapter, _, _ = repository
    github = FakeGitHub(state="open", graphql_errors=messages)
    adapter.github = github
    with pytest.raises(GitHubError, match="refused auto-merge"):
        adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                 "head": "b" * 40})
    assert not [call for call in github.calls if call[0] == "PUT"]


def test_the_state_step_reads_the_pull_request_once(repository: Repository) -> None:
    adapter, _, _ = repository
    github = FakeGitHub(state="open")
    adapter.github = github
    adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True, "head": "b" * 40})
    assert [call for call in github.calls if call[:2] == ("GET", "/repos/example/project/pulls/7")] == [
        ("GET", "/repos/example/project/pulls/7", None)]


def test_the_state_step_marks_a_pull_request_conflicting_with_its_base_superseded(
        repository: Repository) -> None:
    """2026-12-22: two pull requests with green checks conflicted with main after a third that
    created the same file merged; GitHub's auto-merge could never fire and the state step read them
    as open, so they waited for a person. A conflicting pull request has its auto-merge turned off
    and is commented `SUPERSEDED` in the same step, so it never merges beside its redraft unless a
    person resolves it. It is never closed: GitHub's close cannot be pinned to a head."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),), auto_merge_on=True)
    github.mergeable = False
    github.queued = False
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "head": "b" * 40}) == {"state": "conflicted"}
    assert github.comments == [{"body": SUPERSEDED}] and github.auto_merge is None
    assert github.state == "open" and not [call for call in github.calls if call[0] == "PATCH"]
    graphql = [str(call[2]) for call in github.calls if call[1] == "/graphql"]
    assert not [query for query in graphql if "enablePullRequestAutoMerge" in query]


def test_a_conflicted_pr_that_merges_before_its_auto_merge_is_off_settles_merged(
        repository: Repository) -> None:
    """Codex on #163: a pull request read dirty with auto-merge on can land before Praxis turns it
    off; recording it superseded (needs_fix) loses work that landed. The read after auto-merge is
    off decides, at the reviewed head, so a merged one settles merged."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),), auto_merge_on=True)
    github.mergeable, github.on_disable = False, "merges"
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40}) == {
        "state": "merged"}


def test_a_head_pushed_while_a_conflict_is_acted_on_is_never_closed(repository: Repository) -> None:
    """Codex on #163 rounds 2 and 3: a close takes no expected head, so closing a conflicted pull
    request could shut a corrected head pushed after the read, and a lost close answer left no way
    to tell that close from a person's. Nothing is closed: the new head reads unknown, as any moved
    head does, and its pull request stays open."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),), auto_merge_on=True)
    github.mergeable, github.on_disable = False, "head_moves"
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40}) == {
        "state": "unknown"}
    assert github.state == "open" and not [call for call in github.calls if call[0] == "PATCH"]


def test_a_superseded_comment_is_posted_once_across_retried_passes(repository: Repository) -> None:
    """A pass that commented and then lost its answer is read again: the comment is not repeated."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),))
    github.mergeable, github.comments = False, [{"body": SUPERSEDED}]
    github.queued = False
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40}) == {
        "state": "conflicted"}
    assert github.comments == [{"body": SUPERSEDED}]


@pytest.mark.parametrize("change", ["queued", "rearmed", "cleans"])
def test_a_conflicted_pr_github_can_still_land_keeps_waiting(repository: Repository, change: str) -> None:
    """Codex on #163 round 4: a dirty pull request already in the merge queue (queued by
    `merge-async`, with no auto-merge to turn off) could land from the queue after its item was
    redrafted. The final read must show it unmergeable, its auto-merge off and out of the queue;
    otherwise it waits open, and the queue's removal is read on a later pass."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),), auto_merge_on=True)
    github.mergeable, github.queued = False, change == "queued"
    github.on_disable = "" if change == "queued" else change
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40})[
        "state"] != "conflicted"


def test_a_dirty_pr_ejected_from_the_merge_queue_is_marked_superseded(repository: Repository) -> None:
    """A conflicting pull request the merge queue removed read `ejected` and was redrafted while
    its auto-merge stayed on, free to merge beside its redraft: it is marked like an open one."""
    adapter, _, _ = repository
    github = FakeGitHub(state="ejected", auto_merge_on=True)
    github.mergeable = False
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40}) == {
        "state": "conflicted"}
    assert github.auto_merge is None and github.comments == [{"body": SUPERSEDED}]


def test_the_state_step_waits_while_github_has_not_computed_mergeability(repository: Repository) -> None:
    """GitHub answers `mergeable: null` until it has computed it: that is no conflict, so the pull
    request is never closed on it."""
    adapter, _, _ = repository
    github = FakeGitHub(state="open", runs=(("checks", "success"),))
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "head": "b" * 40}) == {
        "state": "open"}
    assert not github.comments and not [call for call in github.calls if call[0] == "PATCH"]


@pytest.mark.parametrize("state", ["open", "merged"])
def test_a_landing_whose_head_moved_past_its_reviewed_head_is_never_read_as_merged(
    repository: Repository, state: str,
) -> None:
    """GitHub keeps auto-merge on when a writer pushes a new head: a pull request whose head is
    not the reviewed one is unknown (a refusal, never landed), and an open one has its auto-merge
    turned off so the unreviewed head cannot merge."""
    adapter, _, _ = repository
    github = FakeGitHub(state=state, head="c" * 40, auto_merge_on=True)
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "head": "b" * 40}) == {"state": "unknown"}
    graphql = [call[2]["query"] for call in github.calls if call[1] == "/graphql" and call[2]]
    assert not [query for query in graphql if "enablePullRequestAutoMerge" in query]
    if state == "open":
        assert [query for query in graphql if "disablePullRequestAutoMerge" in query]
        assert github.auto_merge is None


@pytest.mark.parametrize("failure", [TimeoutError("read timed out"), ValueError("not JSON"),
                                     http.client.IncompleteRead(b"{")])
def test_a_github_call_that_fails_after_it_was_sent_is_a_github_error(
    monkeypatch: pytest.MonkeyPatch, failure: Exception,
) -> None:
    """A read timeout after the request was sent (an OSError urlopen does not wrap) or an answer
    that is not JSON escaped the transport, so a handoff after creating the pull request skipped
    its receipt handler. Every failure of a call is a GitHubError."""
    import urllib.request

    from praxis.github import http_transport

    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            if isinstance(failure, ValueError) and not isinstance(failure, http.client.HTTPException):
                return b"<html>"
            raise failure

    def urlopen(request: object, timeout: float) -> Response:
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(GitHubError):
        http_transport("token")("POST", "/graphql", {"query": "{}"})


@pytest.mark.parametrize(("listed", "expected"), [
    ([], {"state": "unopened"}),
    ([{"number": 7, "state": "open", "html_url": "u"}], {"state": "opened", "pull": 7, "url": "u"}),
    ([{"number": 7, "state": "closed"}], {"state": "ambiguous"}),
    ([{"number": 7, "state": "open"}, {"number": 8, "state": "open"}], {"state": "ambiguous"}),
])
def test_the_state_step_finds_a_landings_pull_request_by_branch(
    repository: Repository, listed: list[dict[str, Any]], expected: dict[str, Any],
) -> None:
    """A landing whose answer was lost is found again from its recorded intent: by branch and
    target, in every state, so a closed or second pull request is a person's call, never merged."""
    adapter, _, _ = repository
    calls: list[str] = []

    def send(method: str, path: str, body: dict[str, Any] | None = None) -> object:
        calls.append(path)
        return listed

    adapter.github = send
    assert adapter.invoke("state", {"repo": "example/project", "branch": "praxis/b",
                                    "target": "main"}) == expected
    assert calls == [
        "/repos/example/project/pulls"
        "?state=all&head=example%3Apraxis%2Fb&base=main&per_page=100"
    ]


def test_reconciliation_labels_a_pr_whose_create_response_was_lost(repository: Repository) -> None:
    adapter, _, _ = repository
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def send(method: str, path: str, body: dict[str, Any] | None = None) -> object:
        calls.append((method, path, body))
        if method == "GET":
            return [{"number": 7, "state": "open", "html_url": "u"}]
        return [{"name": "complexity:low"}]

    adapter.github = send
    assert adapter.invoke("state", {"repo": "example/project", "branch": "praxis/b", "target": "main",
                                    "complexity": "low"}) == {"state": "opened", "pull": 7, "url": "u"}
    assert calls[1:] == [("POST", "/repos/example/project/issues/7/labels", {"labels": ["complexity:low"]})]


@pytest.mark.parametrize("listed", [[None], [{"number": 7, "state": "open"}, "x"], {"number": 7}])
def test_a_malformed_pull_request_list_is_an_error_never_proof_nothing_was_opened(
    listed: object,
) -> None:
    """A list holding something other than pull requests (2026-12-19 review: `[null]`) proves
    nothing about the branch, so the landing stays parked rather than ready to open again."""
    from praxis.github import find_pull

    with pytest.raises(GitHubError):
        def send(method: str, path: str, body: dict[str, Any] | None = None) -> object:
            return listed

        find_pull(send, repo="example/project", branch="praxis/b", base="main")


def test_a_failed_auto_merge_disable_is_an_error_not_a_confirmed_stop() -> None:
    from praxis.github import stop_auto_merge

    def send(method: str, path: str, body: dict[str, Any] | None = None) -> object:
        return {"data": {}}

    with pytest.raises(GitHubError, match="did not turn off auto-merge"):
        stop_auto_merge(send, pull={"node_id": "PR_node7", "auto_merge": {"enabled_at": "x"}})


def test_a_null_pull_request_answer_is_read_once_and_unknown(repository: Repository) -> None:
    adapter, _, _ = repository
    github = FakeGitHub(pull_answer="null")
    adapter.github = github
    assert adapter.invoke("state", {"repo": "example/project", "pull": 7, "auto_merge": True,
                                    "head": "b" * 40}) == {"state": "unknown"}
    assert len([call for call in github.calls if call[:2] == ("GET", "/repos/example/project/pulls/7")]) == 1



def test_required_status_and_check_run_pages_keep_the_expected_producer() -> None:
    from praxis.github import RequiredCheck, red_checks

    def send(method: str, path: str, body: object) -> object:
        assert method == "GET"
        if "/check-runs?" in path:
            def run(name: str, app: int, conclusion: str) -> dict[str, object]:
                return {"name": name, "app": {"id": app}, "status": "completed", "conclusion": conclusion}
            if path.endswith("per_page=100&page=1"):
                return {"check_runs": [run("trusted", 8, "failure")] * 100}
            assert path.endswith("per_page=100&page=2")
            return {"check_runs": [run("trusted", 7, "success"), run("late-check", 7, "failure")]}
        assert "/statuses?" in path
        if path.endswith("per_page=100&page=1"):
            return [{"context": "other", "state": "success"}] * 100
        assert path.endswith("per_page=100&page=2")
        return [{"context": "legacy", "state": "failure"}, {"context": "legacy", "state": "success"}]

    assert red_checks(send, repo="example/project", sha="b" * 40,
                      required={RequiredCheck("trusted", 7), RequiredCheck("late-check", 7),
                                RequiredCheck("legacy", None)}) == ["late-check", "legacy"]


def test_a_merge_queue_entry_past_the_first_timeline_page_is_still_read() -> None:
    """A pull request with more than 100 timeline events kept its merge-queue addition on a later
    page; reading only the first page saw no queue and could mark a queued pull request superseded
    while the queue could still land it. Every page is read."""
    from praxis.github import pull_state

    noise = [{"event": "commented", "created_at": "2026-01-01T00:00:00Z"}] * 100
    pages = {1: noise, 2: [{"event": "removed_from_merge_queue", "created_at": "2026-01-01T00:05:00Z"}]}

    def transport(method: str, path: str, body: object) -> object:
        if "/timeline" in path:
            return pages.get(int(path.rsplit("page=", 1)[1]), [])
        return {"state": "open", "head": {"sha": "b" * 40}}

    assert pull_state(transport, repo="example/project", number=7) == "ejected"


@pytest.mark.parametrize("failure", ["raises", "malformed"])
def test_an_unreadable_timeline_raises_so_the_item_retries_instead_of_parking(failure: str) -> None:
    """Codex on #163 round 5: a transient timeline failure read as `unknown`, which parks the
    item (`merge_unknown`) where no later pass reconciles it. A failed or malformed read raises,
    so the ledger keeps the item at pending_merge and reads GitHub again (`RECONCILE_RETRY`)."""
    from praxis.github import pull_state

    def transport(method: str, path: str, body: object) -> object:
        if "/timeline" in path:
            if failure == "raises":
                raise GitHubError("HTTP 503", 503)
            return {"message": "Server Error"}
        return {"state": "open", "head": {"sha": "b" * 40}}

    with pytest.raises(GitHubError):
        pull_state(transport, repo="example/project", number=7)
