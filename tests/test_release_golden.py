"""The release proof uses the installed runner, Postgres, and local Git."""
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import pytest
from adapter_support import FakeGitHub, Repository, git
from adapter_support import repository as repository
from test_runner import Adapters
from test_runner_ledger import READY, issue
from test_runner_ledger import ledger as ledger

from praxis.ledger import Ledger
from praxis.models import table
from praxis.run import Runner

GOLDEN = Path(__file__).with_name("fixtures") / "release-golden.json"

REVIEW = """
import json
import re
import subprocess
import sys
from pathlib import Path
prompt = sys.stdin.read()
head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert re.search(r"^Head: " + head + "$", prompt, re.MULTILINE)
assert "+after" in prompt and Path("example.txt").read_text() == "after\\n"
print(json.dumps({"result": json.dumps({
    "head": head, "verdict": "pass", "reason": "Synthetic change meets acceptance", "findings": [],
    "acceptance": [{"line": 1, "met": True, "evidence": "example.txt:1 reads after"}]
})}))
"""
GATE = """
import subprocess
import sys
from pathlib import Path
assert Path("example.txt").read_text() == "after\\n"
head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert head == sys.argv[2]
with Path(sys.argv[1]).open("a") as log:
    print(head, file=log)
print('{"outcome":"green","steps":["example content"]}')
"""


def compare_golden(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    # Compare every field, with pytest's diff at the whole persisted document boundary.
    assert actual == expected, "release golden drift"


@pytest.mark.release_golden
def test_release_golden(ledger: Ledger, repository: Repository) -> None:
    adapter, _, remote = repository
    base = git(remote, "rev-parse", "stage")

    class LocalMergeQueue(FakeGitHub):
        def __init__(self) -> None:
            super().__init__(mergeable_now=True)
            self.branch = ""
            self.target = ""

        def __call__(self, method: str, path: str, body: dict[str, Any] | None = None) -> object:
            if method == "POST" and path == "/repos/example/project/pulls" and body is not None:
                self.branch, self.target = body["head"], body["base"]
                assert self.target == "stage"
                self.head = git(remote, "rev-parse", self.branch)
            if method == "PUT":
                assert self.branch and git(remote, "rev-parse", self.target) == base
                assert body == {"merge_action": "default", "sha": self.head}
                git(remote, "merge-base", "--is-ancestor", base, self.head)
                git(remote, "update-ref", f"refs/heads/{self.target}", self.head, base)
                self.state = "merged"
            return super().__call__(method, path, body)

    queue = LocalMergeQueue()
    adapter.github = queue
    author = adapter.models["codex"]
    adapter.models = table({
        "codex": author,
        "fixture-reviewer": {**author, "family": "anthropic", "output": "result", "meter_key": "review",
                             "review_argv": [sys.executable, "-c", REVIEW]},
    })
    gate_log = remote.parent / "gate-runs"
    adapter.config["routes"]["example/project"]["check"] = [
        sys.executable, "-c", GATE, str(gate_log), "{head}",
    ]
    budget = Adapters().invoke("budget", {})
    adapter.config["budget_command"] = [sys.executable, "-c", f"print({json.dumps(budget)!r})"]

    class NativeSteps:
        commands: ClassVar[dict[str, list[str]]] = {"state": [], "release": []}

        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            return adapter.invoke(step, payload)

    runner = Runner(ledger, NativeSteps(), lease_seconds=60,
                    models=adapter.models, reviewers=["fixture-reviewer"], admission=READY)
    item = replace(issue(complexity="mid"), files=["example.txt"], checks=["example content"],
                   acceptance=["File has the new value"])
    assert ledger.admit(item)
    assert runner.once() == "pending_merge", ledger.get(item.repo, item.issue)["reason"]
    assert runner.reconcile()["merged"] == 1
    row = ledger.get(item.repo, item.issue)
    head = git(remote, "rev-parse", row["receipt"]["target"])
    assert head == row["reviewed_sha"] == row["receipt"]["head"]
    assert git(remote, "show", f"{head}:example.txt") == "after"
    assert gate_log.read_text().splitlines() == [head, head]
    # Read both GitHub result surfaces before handing the reviewed head to the queue.
    assert [method for method, _, _ in queue.calls] == [
        "POST", "POST", "GET", "GET", "GET", "GET", "GET", "POST", "PUT", "GET"]
    assert queue.calls[1][2] == {"labels": ["complexity:mid"]}
    assert "/check-runs?" in queue.calls[5][1] and "/statuses?" in queue.calls[6][1]

    # Substitute only the IDs from this run. A wrong reference stays different.
    claim = row["history"][2]["run"]
    history = row["history"]
    for entry in history:
        assert datetime.fromisoformat(entry["at"]).tzinfo is not None
        entry["at"] = "<time>"
        if "seconds" in entry.get("evidence", {}):
            assert isinstance(entry["evidence"]["seconds"], (int, float))
            entry["evidence"]["seconds"] = "<duration>"
    receipt = row["receipt"]
    for stamp in ("inspected", "answered"):
        assert datetime.fromisoformat(receipt[stamp]).tzinfo is not None
        receipt[stamp] = "<time>"
    actual = {"stage": row["stage"], "history": history, "receipt": receipt,
              "reviewed_sha": row["reviewed_sha"]}
    normalized = json.dumps(actual).replace(head, "<head>").replace(base, "<base>")
    normalized = normalized.replace(claim, "<claim>")
    compare_golden(json.loads(normalized), json.loads(GOLDEN.read_text(encoding="utf-8")))


def test_release_golden_drift_is_refused() -> None:
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = {**expected, "stage": "pending_merge"}
    with pytest.raises(AssertionError, match="release golden drift"):
        compare_golden(actual, expected)
