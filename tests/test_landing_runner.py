import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from praxis import run
from praxis.ledger import Ledger
from praxis.process import CommandFailed
from praxis.records import CanaryReport, ProbeReport, Replacement, StepFailure
from praxis.run import CommandAdapters, LandingCallbacks, LandingRoute, ReportRefused

REPO = "example/project"
TRACKER = "example/tracker"
TOKEN_ENV = "EXAMPLE_GITHUB_TOKEN"
PROBE = ProbeReport(
    kind="probe", model="example", family=None, route="resolved", stop="none", sent=False, ok=True,
)
CANARY = CanaryReport(kind="canary", probe=PROBE, canary="landed", ok=True)


def unexpected_transport(method: str, path: str, body: dict[str, Any] | None = None) -> object:
    pytest.fail(f"unexpected tracker call {method} {path}")


def test_claims_run_only_under_the_always_on_worker(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="always-on serve"):
        run.run(tmp_path / "config.json", [])


def commands(command: list[str]) -> dict[str, list[str]]:
    return dict.fromkeys(("budget", "draft", "review", "check", "land", "state"), command)


def test_github_push_refusal_is_a_counted_draft_failure() -> None:
    detail = "CommandFailed: git exited 1: ! [remote rejected] HEAD -> draft (workflow permission)"
    failure = StepFailure(failure=detail).model_dump_json()
    adapter = CommandAdapters(commands([sys.executable, "-c", f"print({failure!r}); raise SystemExit(1)"]), 5)
    assert adapter.invoke("draft", {}) == {
        "drafted": False, "pushed": False, "reason": "draft branch push rejected by GitHub: " + detail,
    }
    with pytest.raises(CommandFailed):
        adapter.invoke("check", {})
    failure = StepFailure(failure="CommandFailed: git exited 128: could not read Username").model_dump_json()
    adapter.commands["draft"] = [sys.executable, "-c", f"print({failure!r}); raise SystemExit(128)"]
    with pytest.raises(CommandFailed):
        adapter.invoke("draft", {})


def test_native_file_child_uses_the_configured_tracker_write_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_cli import ORDERS

    tree = tmp_path / "claim"
    parent = tmp_path / "parent"
    parent.mkdir()

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(parent), *args], text=True).strip()

    git("init", "-q")
    git("-c", "user.name=Example", "-c", "user.email=test@example.invalid",
        "commit", "--allow-empty", "-qm", "base")
    git("worktree", "add", "-q", "--detach", str(tree))
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({
        "dsn_env": "EXAMPLE_TEST_DSN", "command_timeout_seconds": 5, "lease_seconds": 80,
        "sweep_day": {"timezone_name": "UTC", "start_hour": 0},
        "native": {"github": {"token_env": TOKEN_ENV, "tracker_repo": TRACKER, "api": "https://tracker.invalid"},
                   "worktrees": str(tmp_path), "repositories": {REPO: str(parent)}, "timeout_seconds": 5},
        **ORDERS,
    }))
    replacement = Replacement.model_validate({
        "repo": REPO,
        "issue": {"title": "Replacement", "changes": {"example.py": "Update the example."}, "inputs": [],
                  "acceptance": {"kind": "test", "target": "tests/test_example.py", "expected": "Passes."}},
    })
    request = {"repo": REPO, "claim": tree.name, "head": git("rev-parse", "HEAD"),
               "tracker_repo": TRACKER, "tracker_issue": 7,
               "replacements": [replacement.model_dump(mode="json")]}
    child = tmp_path / "fake_tracker.py"
    child.write_text(f"""\
import io
import json
import runpy
import sys
import urllib.request

issue_path = {f'https://tracker.invalid/repos/{TRACKER}/issues'!r}
state = "open"
filed = False

def github(request, timeout):
    global state, filed
    assert request.get_header("Authorization") == "Bearer synthetic-filing-token"
    url, method = request.full_url, request.get_method()
    if method == "GET" and url == issue_path + "/7":
        response = {{"state": state, "created_at": "2026-01-01T00:00:00Z", "labels": []}}
    elif method == "GET" and url.startswith(issue_path + "?"):
        response = []
    elif method == "POST" and url == issue_path:
        assert {replacement.key()!r} in json.loads(request.data)["body"]
        filed = True
        response = {{"number": 8, "html_url": "https://tracker.invalid/issues/8"}}
    elif method == "GET" and url.startswith(issue_path + "/7/comments?"):
        response = []
    elif method == "POST" and url == issue_path + "/7/comments":
        assert filed
        response = {{"html_url": "https://tracker.invalid/issues/7#comment"}}
    elif method == "PATCH" and url == issue_path + "/7":
        assert filed and json.loads(request.data)["state"] == "closed"
        state, response = "closed", {{"state": "closed"}}
    else:
        raise AssertionError((method, url))
    return io.BytesIO(json.dumps(response).encode())

urllib.request.urlopen = github
sys.argv = sys.argv[2:]
runpy.run_module("praxis.adapters", run_name="__main__")
""")

    def token(step: str, payload: dict[str, Any]) -> str:
        assert step == "file" and payload["tracker_repo"] == TRACKER
        return "synthetic-filing-token"

    def preview(ledger: Ledger, limit: int) -> list[object]:
        assert ledger.dsn == "postgres://unused-lazy" and limit == 3
        return []

    real_runner = run.runner

    def factory(config: dict[str, Any], args: argparse.Namespace, *, landing: LandingCallbacks) -> run.Runner:
        job = real_runner(config, args, landing=landing)
        adapter = job.adapters
        assert isinstance(adapter, CommandAdapters)
        executable, *command = adapter.commands["file"]
        assert command[:2] == ["-m", "praxis.adapters"]
        adapter.commands["file"] = [executable, str(child), *command]
        assert adapter.invoke("file", request) == {
            "filed": True, "issues": [{"issue": 8, "key": replacement.key()}],
        }
        assert os.environ[TOKEN_ENV] == "parent-token"
        return job

    monkeypatch.setenv(TOKEN_ENV, "parent-token")
    monkeypatch.setenv("EXAMPLE_TEST_DSN", "postgres://unused-lazy")
    monkeypatch.setattr(Ledger, "preview", preview)
    monkeypatch.setattr(run, "runner", factory)
    assert run.run(config_file, ["--dry-run"], bind=lambda _: LandingCallbacks(
        token, TRACKER, unexpected_transport)) == 0


def test_land_refreshes_policy_and_state_refuses_missing_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allowed = False
    closed = False

    def route_policy(_: dict[str, Any]) -> dict[str, bool]:
        return {"allowed": allowed}

    def close(*_: object, **__: object) -> bool:
        return closed

    monkeypatch.setattr(run, "close_landed", close)
    route = LandingRoute(route_policy, lambda _: {"pending_merge": True}, lambda _: {"state": "merged"})
    callbacks = LandingCallbacks(lambda step, payload: "", TRACKER, unexpected_transport, {REPO: route})
    adapter = CommandAdapters(commands([sys.executable, "-c", "print('{}')"]), 5, landing=callbacks)
    assert adapter.invoke("land", {"repo": REPO, "head": "b" * 40}) == {
        "head": "b" * 40, "landed": False, "pushed": False,
        "reason": "route policy no longer permits this draft",
    }
    allowed = True
    assert adapter.invoke("land", {"repo": REPO}) == {"pending_merge": True}
    assert adapter.invoke("state", {"repo": REPO, "branch": "example", "target": "main"}) == {}
    pending: dict[str, Any] = {"repo": REPO, "pull": 1, "item": {"repo": TRACKER, "issue": 7}}
    assert adapter.invoke("state", pending) == {
        "state": "unknown", "reason": "queue landing recovered without its classification",
    }
    pending["reviewed_red_line"] = False
    assert adapter.invoke("state", pending) == {"state": "open"}
    closed = True
    assert adapter.invoke("state", pending) == {"state": "merged"}


@pytest.mark.parametrize(("document", "code", "expected"), [
    (None, 1, "verdict_missing"),
    ("{}", 0, "verdict_invalid"),
    (PROBE.model_dump_json(), 0, "verdict_invalid"),
    (CANARY.model_dump_json(), 1, "verdict_exit_mismatch"),
    (CANARY.model_dump_json(), 0, None),
])
def test_run_report_uses_only_the_typed_result_file(
    document: str | None, code: int, expected: str | None,
) -> None:
    script = ("import sys; from pathlib import Path; print('human output'); "
              + (f"Path(sys.argv[2]).write_text({document!r}); " if document is not None else "")
              + f"sys.exit({code})")
    command = [sys.executable, "-c", script]
    if expected is None:
        assert run.run_report(command, CanaryReport, 5).ok
    else:
        with pytest.raises(ReportRefused, match=expected) as refused:
            run.run_report(command, CanaryReport, 5)
        assert refused.value.reason == expected


def test_refusal_counts_include_known_zero_counts() -> None:
    reports = [PROBE.model_dump(), {"refusal": "unrelated"}, {"refusal": "verdict_missing"}]
    assert run.refusal_counts(reports) == {
        "verdict_missing": 1, "verdict_invalid": 0, "verdict_exit_mismatch": 0,
    }
