"""Shared fakes, fixtures and helpers for the adapter tests (`test_adapters_*.py`).

Real local Git repositories exercise landing, not mocked Git return values."""
import json
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from nousergon_lib.pr_rubric import IDS
from test_runner import MODELS

from praxis import adapters, chat, credit_tools
from praxis.adapters import (
    GateWatch,
    GitAdapters,
)
from praxis.chat import ROUTED, ChatClient, Router
from praxis.github import GitHubError
from praxis.process import CLOSING_SECONDS, CLOSING_SHARE, TEARDOWN_SECONDS, TEARDOWN_SHARE, reserve
from praxis.records import GatePassed

Repository = tuple[GitAdapters, Path, Path]

#: A drafter's change answer with every review rubric line answered (`records.ChangeAnswer`).
RUBRIC: dict[str, dict[str, str]] = {
    name: {"status": "met", "evidence": f"tests/test_example.py checks line {name}"} for name in IDS}
CHANGED = json.dumps({"action": "change", "rubric": RUBRIC})


#: The stderr line by which a fake landing gate says simulated seconds pass (`StepClock`).
CLOCK_LINE = "praxis-test: clock +"


class StepClock:
    """The clocks a step reads (`time` in `praxis.adapters`, `praxis.credit_tools` and `praxis.chat`,
    and the drafter's request timer), on simulated seconds that pass only when the test says so
    (`skip`) or a fake landing gate does (`passes`). A step's deadline, a gate's own limit and its
    permit wait then fall at a known point of the step, whatever the machine's load: 2026-12-25, a
    test that raced a 2.4-second step against real Git and gate processes failed under parallel
    load (praxis#232). A gate's line is taken in order with its other stderr lines (`GateWatch.seen`),
    so a phase it says started before the seconds pass is charged them. With `running`, real time
    passes as well, for a child that only a real timeout ends (a Git hook)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, running: bool = False) -> None:
        self.running, self.skipped = running, 0.0
        self.base_monotonic, self.base_time = time.monotonic(), time.time()
        for module in (adapters, credit_tools, chat):
            monkeypatch.setattr(module, "time", self)
        monkeypatch.setattr(credit_tools, "perf_counter", self.monotonic)
        seen = GateWatch.seen

        def seen_or_passes(watch: GateWatch, line: bytes) -> bool:
            text = line.decode(errors="replace").strip()
            if text.startswith(CLOCK_LINE):
                self.skip(float(text.removeprefix(CLOCK_LINE)))
                return True
            return seen(watch, line)

        monkeypatch.setattr(GateWatch, "seen", seen_or_passes)

    def elapsed(self) -> float:
        return self.skipped + (time.monotonic() - self.base_monotonic if self.running else 0.0)

    def monotonic(self) -> float:
        return self.base_monotonic + self.elapsed()

    def time(self) -> float:
        return self.base_time + self.elapsed()

    def skip(self, seconds: float) -> None:
        self.skipped += seconds


def passes(seconds: float) -> str:
    """A fake gate's Python statement: `seconds` pass on the test's `StepClock` (its script imports sys)."""
    return f"sys.stderr.write({CLOCK_LINE + repr(seconds) + chr(10)!r}); sys.stderr.flush(); "


#: A fake gate's last statement when it runs on until it is killed; bounded, so a step that never
#: cuts it fails its test instead of hanging it.
UNTIL_KILLED = "time.sleep(60)"


def past_deadline(step_seconds: float) -> float:
    """Seconds into a step `step_seconds` long, midway between its deadline and its cutoff: past the
    deadline, with time left for the step's closing work (`process.reserve`)."""
    return step_seconds - (reserve(CLOSING_SECONDS, CLOSING_SHARE, step_seconds)
                           + reserve(TEARDOWN_SECONDS, TEARDOWN_SHARE, step_seconds)) / 2


def event_rows(text: str) -> list[dict[str, Any]]:
    """A completed CLI event stream whose final answer is `text`."""
    return [{"type": "item.completed", "item": {"type": "agent_message", "text": text}},
            {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}]


def drafting(code: str, answer: str = CHANGED) -> list[str]:
    """A CLI drafter that runs `code` in its worktree, then ends its event stream with `answer`."""
    return [sys.executable, "-c",
            code + "\nimport json; [print(json.dumps(r)) for r in " + repr(event_rows(answer)) + "]"]


#: Where the operator's router answers in the tests, and a priced target that it serves.
ROUTER = Router("https://router.example.test", lambda: "fixture-key")
ROUTE: dict[str, Any] = {
    "kind": "api", "provider": "litellm", "route": ROUTED, "wire": "openai", "api_base_url": ROUTER.base_url,
    "deployment_id": "served-model", "capabilities": {"tool_choice": True},
    "cache_pricing": {"cost_per_1m_input": 1.0, "cost_per_1m_output": 2.0, "cost_per_1m_cache_read": 0.1}}
ANSWER: dict[str, Any] = {
    "id": "msg-test", "model": "claude-sonnet-4-6", "stop_reason": "end_turn",
    "content": [{"type": "text", "text": "OK"}], "cost_usd": 0.000075,
    "usage": {"input_tokens": 10, "output_tokens": 3, "cache_read_input_tokens": 0}}


class StubClient(ChatClient):
    """A chat client whose answers come from `handler`, each request kept in `calls`."""

    def __init__(self, handler: Callable[[list[dict[str, Any]]], dict[str, Any]]) -> None:
        super().__init__(ROUTE, source="praxis-test", family="anthropic", max_tokens=1, timeout=1,
                         emit=lambda _event: None, router=ROUTER)
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def send(
        self,
        messages: list[dict[str, Any]],
        *,
        run_id: str,
        step: str,
        tools: list[dict[str, Any]] | None = None,
        answer_with: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.calls.append({"messages": messages, "answer_with": answer_with})
        return self._handler(messages)


def verdict_reply(answer: dict[str, Any]) -> dict[str, Any]:
    """A reviewer's reply through the forced verdict call."""
    return {**ANSWER, "stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "toolu_test", "name": "verdict", "input": answer}]}


def no_gate(_repo: str, _route: dict[str, Any], _base: str, _head: str, _tree: Path,
            regenerated: Path | None = None, declared: Sequence[str] = ()) -> GatePassed:
    return GatePassed(outcome="green", steps=["tests"])


def stub_client(
    adapter: GitAdapters,
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[list[dict[str, Any]]], dict[str, Any]],
) -> StubClient:
    stub = StubClient(handler)

    def get_client(_name: str, _payload: dict[str, Any] | None = None, *,
                   deadline: float = float("inf")) -> ChatClient:
        return stub

    monkeypatch.setattr(adapter, "client", get_client)
    return stub


#: Praxis's own GitHub login (the host's `github.login`, `records.github_login`).
OWN = "praxis-fixture[bot]"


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
        #: Who armed, queued or merged it, as GitHub reports the actor (None: unreadable).
        self.actor: str | None = OWN
        self.auto_merge: dict[str, Any] | None = self.armed() if auto_merge_on else None
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        #: GitHub's `mergeable` answer (None: not computed yet) and the pull request's comments.
        self.mergeable: bool | None = None
        self.comments: list[dict[str, Any]] = []
        #: What happens while auto-merge is turned off: nothing, the pull request merges, or a writer
        #: pushes a new head.
        self.on_disable = ""
        #: Whether the merge queue holds the open pull request (its timeline's last queue event).
        self.queued = True
        #: Dequeue requests received, and whether GitHub refuses to confirm them.
        self.dequeues, self.dequeue_refused, self.merges_on_dequeue = 0, False, False
        #: GitHub's `mergeable_state`; update-branch's answer (accepted, or 422 refused); commits by
        #: SHA; and three-dot comparisons by their `base...head` spec.
        self.mergeable_state: str | None = None
        self.update_refused = False
        self.commits: dict[str, object] = {}
        self.compares: dict[str, object] = {}

    def armed(self, at: str = "2026-01-01T00:00:00Z") -> dict[str, Any]:
        """GitHub's auto-merge request, turned on by `actor`."""
        return {"enabled_at": at, "enabled_by": {"login": self.actor} if self.actor else None}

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
                self.auto_merge = self.armed("2026-01-01T00:03:00Z")
            elif self.on_disable == "cleans":
                self.mergeable = True
            return {"data": {"disablePullRequestAutoMerge": {"pullRequest": {"autoMergeRequest": None}}}}
        if method == "POST" and path == "/graphql" and "dequeuePullRequest" in str((body or {}).get("query")):
            self.dequeues += 1
            if self.merges_on_dequeue:
                self.state = "merged"
            if self.dequeue_refused:
                return {"errors": [{"message": "not removed"}]}
            self.queued = False
            return {"data": {"dequeuePullRequest": {"mergeQueueEntry": {"id": "MQE_node7"}}}}
        if method == "POST" and path == "/graphql":
            if self.graphql_raises:
                raise GitHubError("HTTP 502", 502)
            if self.graphql_errors is not None:
                return {"errors": [{"message": message} for message in self.graphql_errors]}
            if self.mergeable_now:
                return {"errors": [{"message": "Pull request Pull request is in clean status"}]}
            self.auto_merge = self.armed()
            return {"data": {"enablePullRequestAutoMerge": {"pullRequest": {
                "autoMergeRequest": {"enabledAt": "2026-01-01T00:00:00Z"}}}}}
        if method == "PUT" and path == f"/repos/example/project/pulls/{self.PULL}/merge-async":
            return {"status": "enqueued"}
        if method == "PUT" and path == f"/repos/example/project/pulls/{self.PULL}/update-branch":
            if self.update_refused:
                raise GitHubError("HTTP 422", 422)
            return {"message": "Updating pull request branch."}
        if method == "GET" and path.startswith("/repos/example/project/commits/") and "/" not in path[31:]:
            return self.commits.get(path.rsplit("/", 1)[1], {})
        if method == "GET" and path.startswith("/repos/example/project/compare/"):
            return self.compares.get(path.rsplit("/compare/", 1)[1], {})
        if method == "GET" and "/timeline" in path:
            if not self.queued and self.state != "ejected":
                return []
            return [{"event": "added_to_merge_queue", "created_at": "2026-01-01T00:00:00Z",
                     **({"actor": {"login": self.actor}} if self.actor else {})},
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
                    "mergeable": self.mergeable, "mergeable_state": self.mergeable_state, "draft": False,
                    "merged_at": "2026-01-01T00:02:00Z" if merged else None, "node_id": "PR_node7",
                    "merged_by": {"login": self.actor} if merged and self.actor else None,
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
        "models": {**MODELS, "codex": {**MODELS["codex"], "draft_argv": drafting(
                   "from pathlib import Path; Path('example.txt').write_text('after\\n')")}},
        "routes": {"example/project": {"base": "stage", "target": "stage",
                                       "check": [sys.executable, "-c", GREEN]}},
        "budget_command": [sys.executable, "-c", 'print(\'{"allowed": true}\')'],
        "timeout_seconds": 20, "step_seconds": 600,
        "trace_spool": str(tmp_path / "traces"),
        "gate_runs_spool": str(tmp_path / "gate-runs"),
        "github": {"login": OWN},
        "policy_command": [sys.executable, "-c",
                           "import json,sys; p=json.load(sys.stdin); "
                           "print(json.dumps(dict(allowed=True,head=p[\"head\"],red_lines=[])))"],
    }
    adapter = GitAdapters(config)
    adapter.github = FakeGitHub()
    return adapter, repo, remote


def payload() -> dict[str, Any]:
    return {"repo": "example/project", "issue": 1, "claim": "test-claim", "lane": "codex",
            "specification": {"files": ["example.txt"], "checks": ["test"], "complexity": "low", "marks": [],
                              "acceptance": ["File has the new value"]}}


RED_GATE = [sys.executable, "-c",
            f"print({red_document('FAILED tests/test_x.py::test_y - assert 1 == 2')!r}); exit(1)"]


def chat_model(
    adapter: GitAdapters,
    monkeypatch: pytest.MonkeyPatch,
    replies: list[dict[str, Any]],
    seen: list[list[dict[str, Any]]] | None = None,
) -> None:
    def handle(messages: list[dict[str, Any]]) -> dict[str, Any]:
        if seen is not None:
            seen.append(json.loads(json.dumps(messages)))
        return replies.pop(0)

    stub_client(adapter, monkeypatch, handle)


WRITE: dict[str, Any] = {
    "stop_reason": "tool_use",
    "content": [{"type": "tool_use", "id": "w", "name": "write_file",
                 "input": {"path": "example.txt", "content": "chat change"}}],
}


FINISH: dict[str, Any] = {"stop_reason": "end_turn", "content": [{"type": "text", "text": CHANGED}]}


def events(text: str) -> list[str]:
    """A CLI drafter's event stream whose final answer is `text`."""
    return drafting("", text)


CLOSE_TOOL = [sys.executable, "-c", "import json, sys; from pathlib import Path; "
              "request = json.load(sys.stdin); "
              "Path('../closed.json').write_text(json.dumps(request)); "
              "print(json.dumps({'closed': True, 'comment_url': 'https://example.invalid/c/1'}))"]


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


BOX = "/srv/example-box"


def public_only(adapter: GitAdapters) -> dict[str, Any]:
    """`codex` as a public-only model, the item's target listed public, and an operator box path."""
    adapter.models["codex"]["visibility"] = ["public"]
    adapter.config.update(public_repos=["example/project"], publication_patterns={"box path": BOX})
    p = payload()
    p["specification"] = {**p["specification"], "target_repo": "example/project"}
    return p


def update_merge(remote: Path, work: Path, variant: str = "true") -> tuple[str, str, str]:
    """A reviewed head `H`, the base commit `U` GitHub's update-branch merges into it, and the
    moved head `M` pushed as the pull request's head (`refs/pull/7/head`), with `U` as the remote's
    `main`. Both sides change `shared.txt` (different lines) and each adds a file of its own.
    `variant`: `true` is the real merge; `both_sides` gives the path both sides changed other
    content than the merge; `dropped` keeps the reviewed tree, dropping the base's own changes."""
    subprocess.run(["git", "clone", "-q", str(remote), str(work)], check=True, capture_output=True)
    git(work, "config", "user.email", "test@example.invalid")
    git(work, "config", "user.name", "Test")
    git(work, "checkout", "-q", "-B", "main", "origin/main")
    (work / "shared.txt").write_text("1\n2\n3\n4\n5\n")
    git(work, "add", ".")
    git(work, "commit", "-qm", "fork point")
    git(work, "checkout", "-q", "-b", "feature")
    (work / "shared.txt").write_text("one\n2\n3\n4\n5\n")
    (work / "change.py").write_text("x = 1\n")
    git(work, "add", ".")
    git(work, "commit", "-qm", "change")
    head = git(work, "rev-parse", "HEAD")
    git(work, "checkout", "-q", "main")
    (work / "shared.txt").write_text("1\n2\n3\n4\nfive\n")
    (work / "base.py").write_text("y = 1\n")
    git(work, "add", ".")
    git(work, "commit", "-qm", "base")
    upstream = git(work, "rev-parse", "HEAD")
    git(work, "checkout", "-q", "feature")
    git(work, "merge", "-q", "--no-edit", *(["-s", "ours"] if variant == "dropped" else []), upstream)
    if variant == "both_sides":
        (work / "shared.txt").write_text("one\n2\nslipped in\n4\nfive\n")
        git(work, "commit", "-q", "--amend", "--no-edit", "-a")
    moved = git(work, "rev-parse", "HEAD")
    git(work, "push", "-q", "origin", f"{upstream}:refs/heads/main", f"{moved}:refs/pull/7/head")
    return head, upstream, moved
