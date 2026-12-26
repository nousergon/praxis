"""The runner is exercised through real Postgres; only external adapters are substituted."""
import dataclasses
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, cast, get_args

import pytest
from test_runner_ledger import READY, issue, later, requeue
from test_runner_ledger import ledger as ledger

from praxis import intake, issue_spec, metrics
from praxis.ledger import Ledger
from praxis.ledger_base import LostLease, RequeueOutcome
from praxis.models import table
from praxis.reasons import code
from praxis.records import (
    COMPLEXITIES,
    PUSHED_DRAFT,
    Acceptance,
    Issue,
    ProposedIssue,
    Replacement,
    VerdictRefusal,
    pushed_draft,
)
from praxis.run import NO_STATE_STEP, Runner, unproven

HEAD = "a" * 40
BOTH = ["public", "private"]
#: The test model table: codex is listed first, so it drafts when no order is given.
MODELS = table({
    "codex": {"family": "openai", "transport": "cli", "draft": ["low", "mid", "high"], "visibility": BOTH,
              "meter": "pace", "meter_key": "draft", "draft_argv": ["agent"], "review_argv": ["agent"]},
    "claude-api": {"family": "anthropic", "transport": "credit", "draft": ["low", "mid"],
                   "visibility": BOTH, "meter": "credit", "target": "claude-api", "provider": "anthropic"},
    "gemini": {"family": "google", "transport": "chat", "visibility": BOTH, "meter": "spend",
               "daily_usd": 5.0, "target": "chat-model", "provider": "chat-provider", "max_tokens": 8192},
})


#: A concrete finding, as the findings contract requires of a failing review (`records.Finding`).
FINDING: dict[str, Any] = {"message": "one blocking finding", "trigger": "an empty input",
                           "wrong_result": "the total is wrong",
                           "locations": [{"path": "src/example.py", "startLine": 3, "endLine": 3}]}


def met(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Each acceptance line a review of `payload` answers (`issue_spec.reviewed_lines`), met."""
    return [{"line": number, "met": True, "evidence": "shown in the diff"}
            for number in range(1, len(issue_spec.reviewed_lines(payload)) + 1)]


class Adapters:
    #: The landing steps this fake implements: `state` answers from `self.pull_state` (merged unless a
    #: test says otherwise), so an opened pull request settles in the same run.
    commands: ClassVar[dict[str, list[str]]] = {"state": ["fake"]}

    def __init__(self, verdict: str = "pass", reviewed_head: str = HEAD, checks: bool = True) -> None:
        self.verdict = verdict
        self.findings: list[dict[str, Any]] = (
            [FINDING] if verdict == "findings" else [])
        self.reviewed_head = reviewed_head
        self.checks = checks
        self.effects: list[str | tuple[str, object]] = []
        self.pull_state = "merged"
        #: What the exact range's red-line classification found (`policy.landing_red_lines`).
        self.red_lines: list[int] | None = []

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.effects.append(step)
        if step == "budget":
            now = datetime.now(UTC)
            day = now.replace(hour=0, minute=0, second=0, microsecond=0)
            record = {"usage_percent": 1, "observed_at": now.isoformat(),
                      "window_start": (day-timedelta(days=1)).isoformat(),
                      "window_end": (day+timedelta(days=6)).isoformat(),
                      "daily_allowance_points": 7, "max_age_seconds": 600,
                      "pace_cap_percent": 80, "pace_hours": 120}
            return {"models": {"draft": record, "review": record},
                    "credit": {"claude-api": {"allowed": True}}}
        if step == "draft":
            adoption = payload.get("specification", {}).get("adopt")
            return {"head": adoption["head"] if adoption else HEAD, "branch": "work/example",
                    "family": "openai", "target": "stage"}
        if step == "review":
            # As GitAdapters.review: the field says only that this review is of a proposal, which
            # reached it after the contract check; the verdict is the reviewer's.
            return {"head": self.reviewed_head, "verdict": self.verdict, "reason": "review result",
                    "family": "anthropic", "proposal_checked": bool(payload.get("proposal")),
                    "findings": self.findings, "acceptance": met(payload)}
        if step == "check":
            return {"head": payload.get("head", HEAD), "passed": self.checks, "red_lines": self.red_lines}
        if step == "land":
            adoption = payload.get("specification", {}).get("adopt")
            return {"head": payload.get("head", HEAD), "pending_merge": True,
                    "pull": adoption["pull"] if adoption else 3,
                    "url": "https://github.example.test/example/project/pull/3",
                    "auto_merge": True, "red_lines": self.red_lines, "repo": "example/project",
                    "target": "stage"}
        if step == "state":
            adoption = payload.get("adopt")
            return {"state": self.pull_state, **({"head": adoption["head"]} if adoption else {})}
        raise AssertionError(step)


def test_success_records_complete_chain(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    adapters = Adapters()
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once() == "landed"
    row = ledger.get("example/project", 1)
    assert [r["stage"] for r in row["history"]] == [
        "ready", "claimed", "drafted", "reviewed", "pending_merge", "landed"]
    assert row["reviewed_sha"] == HEAD
    assert row["receipt"]["target"] == "stage"
    assert row["pull"] == 3
    assert row["lease_until"] is None
    assert adapters.effects == ["budget", "draft", "review", "check", "land", "state"]


@pytest.mark.parametrize("verdict,reviewed,checks", [
    ("findings", HEAD, True), ("pass", HEAD, False),
])
def test_failed_review_or_check_never_lands(
    ledger: Ledger, verdict: str, reviewed: str, checks: bool
) -> None:
    ledger.admit(issue(complexity="mid"))
    adapters = Adapters(verdict, reviewed, checks)
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["reason"]
    assert "land" not in adapters.effects


def test_red_gate_is_needs_fix_with_its_detail_not_a_chain_error(ledger: Ledger) -> None:
    ledger.admit(issue())

    class Red(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "check":
                self.effects.append(step)
                return {"head": HEAD, "passed": False, "detail": "gate exited 1: FAILED test_y"}
            return super().invoke(step, payload)

    adapters = Red()
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["reason"] == (f"checks did not pass at the exact head {HEAD} on work/example: "
                             "gate exited 1: FAILED test_y")
    assert row["chain_error"] is False
    assert row["history"][-1]["evidence"]["detail"] == "gate exited 1: FAILED test_y"
    assert "land" not in adapters.effects


@pytest.mark.parametrize("refused_step", ["draft", "check"])
def test_unstarted_gate_code_reaches_the_ledger_from_a_step_result(
    ledger: Ledger, refused_step: str,
) -> None:
    ledger.admit(issue())

    class Unstarted(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == refused_step:
                result = {"gate_reason_code": "gate_permit_wait_expired"}
                if step == "draft":
                    return {**result, "drafted": False, "pushed": False, "reason": "gate never started"}
                return {**result, "head": HEAD, "passed": False, "reason_code": "gate_could_not_run",
                        "detail": "gate never started"}
            return super().invoke(step, payload)

    assert Runner(ledger, Unstarted(), lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["chain_error"] is False
    assert row["history"][-1]["evidence"]["gate_reason_code"] == "gate_permit_wait_expired"


def test_a_refusal_before_push_is_a_requeueable_needs_fix(ledger: Ledger) -> None:
    ledger.admit(issue())

    class Moved(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "land":
                self.effects.append(step)
                return {"head": HEAD, "landed": False, "pushed": False, "target": "stage",
                        "reason": "stage moved since review; new review required"}
            return super().invoke(step, payload)

    assert Runner(ledger, Moved(), lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["reason"] == "land refused before push: stage moved since review; new review required"
    assert row["chain_error"] is False and "uncertain" not in row["reason"]
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1


@pytest.mark.reason("reconcile")
def test_a_landing_receipt_without_pushed_false_stays_uncertain(ledger: Ledger) -> None:
    ledger.admit(issue())

    class Odd(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "land":
                return {"head": HEAD, "landed": False, "target": "stage", "reason": "?"}
            return super().invoke(step, payload)

    assert Runner(ledger, Odd(), lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert "landing uncertain" in row["reason"]
    assert row["history"][-1]["reason_code"] == "reconcile"
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0


def test_dry_run_is_read_only_and_calls_no_adapter(ledger: Ledger) -> None:
    ledger.admit(issue())
    adapters = Adapters()
    assert ledger.preview(3)[0]["issue"] == 1
    assert ledger.get("example/project", 1)["stage"] == "ready"
    assert adapters.effects == []


@pytest.mark.reason("draft_failed")
def test_draft_failed_an_adapter_error_is_recorded_without_leaking_error_text(ledger: Ledger) -> None:
    """A failure no `REASONS` row names is `OTHER` (draft_failed): recorded by its class, never
    the provider's text, and retried once by another model."""
    ledger.admit(issue())

    class Fails(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                raise RuntimeError("secret from provider")
            return super().invoke(step, payload)

    assert Runner(ledger, Fails(), lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    assert ledger.get("example/project", 1)["reason"] == "draft: RuntimeError"
    assert ledger.get("example/project", 1)["history"][-1]["reason_code"] == "draft_failed"
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1


def test_command_failure_reason_names_the_masked_cause(ledger: Ledger) -> None:
    from praxis.process import CommandFailed, failure_tail

    ledger.admit(issue())
    secret = "ghs_" + "A1b2C3d4" * 5

    class Fails(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                raise CommandFailed("git", 128, failure_tail(
                    f"fatal: could not read Username for 'https://{secret}@github.com'"))
            return super().invoke(step, payload)

    assert Runner(ledger, Fails(), lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    reason = ledger.get("example/project", 1)["reason"]
    assert reason.startswith("draft: adapter command failed: git exited 128: fatal: could not read Username")
    assert secret not in reason


def test_unfunded_runner_claims_nothing(ledger: Ledger) -> None:
    ledger.admit(issue())

    class Stopped(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            assert step == "budget"
            return {"allowed": False}

    assert Runner(ledger, Stopped(), lease_seconds=60, models=MODELS, admission=READY).once() == "budget_stop"
    assert ledger.get("example/project", 1)["stage"] == "ready"


def test_the_runner_claims_with_the_drafters_declined_marks(ledger: Ledger) -> None:
    """A drafter row's `decline` reaches the claim: an item marked red_line is not its work."""
    ledger.admit(issue(marks=("red_line",)))
    models = {**MODELS, "codex": {**MODELS["codex"], "decline": ["red_line"]}}
    assert Runner(ledger, Adapters(), lease_seconds=60, models=models, drafters=["codex"],
                  admission=READY).once() == "idle"
    assert ledger.get("example/project", 1)["stage"] == "ready"
    assert Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, drafters=["codex"],
                  admission=READY).once() == "landed"


def test_wrong_family_is_rejected(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))

    class SameFamily(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            result = super().invoke(step, payload)
            if step == "review":
                result["family"] = "openai"
            return result

    assert Runner(ledger, SameFamily(), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "needs_fix"


class CreditAdapters(Adapters):
    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        result = super().invoke(step, payload)
        if step == "budget":
            result["credit"] = {"claude-api": {"allowed": True}}
        if step in ("draft", "review"):
            assert payload["lane"] == "claude-api"
            result["family"] = "anthropic" if step == "draft" else "openai"
        return result


def test_a_red_line_is_never_handed_to_auto_merge_whatever_the_land_step_answers(
    ledger: Ledger,
) -> None:
    """A command land step that answered `auto_merge: true` for a red line had its pull request
    merged by the state step (2026-12-19 review): whether to merge is the recorded intent's."""
    ledger.admit(issue(marks=("red_line",)))
    adapters = Adapters()
    adapters.pull_state = "open"
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS,
                  admission=READY).once() == "pending_merge"
    row = ledger.get("example/project", 1)
    assert row["stage"] == "pending_merge" and row["receipt"]["auto_merge"] is False


def credit_runner(ledger: Ledger, adapters: Adapters) -> Runner:
    return Runner(ledger, adapters, lease_seconds=60, models=MODELS, drafters=["claude-api"], admission=READY)


def test_credit_draft_requires_codex_review_and_same_landing(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    assert credit_runner(ledger, CreditAdapters()).once() == "landed"
    row = ledger.get("example/project", 1)
    assert row["history"][2]["evidence"]["family"] == "anthropic"
    assert row["history"][3]["evidence"]["family"] == "openai"


def test_claude_cannot_review_credit_draft(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    class WrongReviewer(CreditAdapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            result = super().invoke(step, payload)
            if step == "review":
                result["family"] = "anthropic"
            return result
    adapters = WrongReviewer()
    assert credit_runner(ledger, adapters).once() == "needs_fix"
    assert "land" not in adapters.effects


def test_credit_lane_does_not_claim_when_credit_admission_unknown(ledger: Ledger) -> None:
    ledger.admit(issue())

    class Unknown(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            result = super().invoke(step, payload)
            if step == "budget":
                del result["credit"]
            return result

    assert credit_runner(ledger, Unknown()).once() == "budget_stop"
    assert ledger.get("example/project", 1)["stage"] == "ready"


def test_old_token_cannot_record_terminal_success(ledger: Ledger) -> None:
    ledger.admit(issue())
    claim = ledger.claim(60)
    assert claim is not None
    with pytest.raises(Exception, match="claim lost"):
        ledger.advance(dataclasses.replace(claim, token="stale"), "needs_fix", reason="stop")


def test_land_with_no_state_step_is_refused_at_startup() -> None:
    """Named reason: land opens pull requests but no state step settles them. Without it every
    item would wait at pending_merge forever with no signal, so the runner refuses to start."""
    import sys

    from praxis.run import CommandAdapters

    commands = {step: [sys.executable, "-c", "print('{}')"]
                for step in ("budget", "draft", "review", "check", "land")}
    with pytest.raises(ValueError, match=NO_STATE_STEP):
        Runner(Ledger("postgresql://invalid"), CommandAdapters(commands, 5), lease_seconds=60,
               models=MODELS, admission=READY)


def test_command_timeout_is_bounded(tmp_path: Path) -> None:
    import sys

    from praxis.run import CommandAdapters

    commands = {step: [sys.executable, "-c", "import time; time.sleep(30)"]
                for step in ("budget", "draft", "review", "check", "land")}
    adapter = CommandAdapters(commands, 1)
    import subprocess
    with pytest.raises(subprocess.TimeoutExpired):
        adapter.invoke("draft", {})


def test_an_adapter_childs_step_lines_reach_the_runners_journal_and_a_draft_gets_its_grace(
        capfd: pytest.CaptureFixture[str]) -> None:
    """2026-12-24: four drafts ran the whole step and the journal held none of the adapter's inner
    step times: the runner kept the child's stderr only for a failure's tail. Its structured step
    lines now pass through as they arrive (anything else stays captured), and a draft step's kill
    waits its grace (`process.STEP_GRACE`), which the child is told; no other step gets one."""
    import sys

    from praxis.run import CommandAdapters

    script = ("import json, os, sys, time; print(json.dumps({'run_id': 'r', 'step': 'draft step times', "
              "'outcome': os.environ.get('PRAXIS_STEP_GRACE', 'none'), 'source': 'praxis-draft'}), "
              "file=sys.stderr, flush=True); print('opaque-private-prompt', file=sys.stderr); "
              "time.sleep(1.5); print('{}')")
    child = [sys.executable, "-c", script]
    adapter = CommandAdapters({s: child for s in ("budget", "draft", "review", "check", "land")}, 1,
                              draft_grace_seconds=2)
    assert adapter.invoke("draft", {}) == {}
    lines = capfd.readouterr().err.splitlines()
    assert [json.loads(line)["outcome"] for line in lines] == ["2"]
    import subprocess
    with pytest.raises(subprocess.TimeoutExpired):
        adapter.invoke("review", {})


def stepped(body: str) -> str:
    """A child adapter script whose step runs `body` inside Praxis's step boundary (`run_step`),
    as `python -m praxis.adapters` does: its failure leaves as a typed record on stdout."""
    return f"from praxis.process import run_step\ndef step():\n    {body}\nraise SystemExit(run_step(step))\n"


@pytest.mark.parametrize("failure,expected", [
    ("import json; json.loads('private-response-content')", "JSONDecodeError line=1 column=1"),
    ("from urllib.error import HTTPError; raise HTTPError('https://private.invalid', 403, "
     "'private-response-content', {}, None)", "HTTPError status=403"),
    ("from praxis.github import GitHubError; raise GitHubError('HTTP 503', 503)", "GitHubError status=503"),
    ("raise ValueError('private-response-content')", "ValueError"),
    ("raise LookupError('private-response-content')", "unclassified child failure"),
])
def test_real_child_failure_keeps_structure_without_response_text(failure: str, expected: str) -> None:
    import sys

    from praxis.process import UNCLASSIFIED_CHILD_FAILURE, CommandFailed
    from praxis.run import CommandAdapters, chain_error

    noise = "import sys; sys.stderr.buffer.write(b'x' * 100000 + b'\\xff\\n'); "
    noise += "print('opaque-private-prompt', file=sys.stderr); "
    child = [sys.executable, "-c", stepped(noise + failure)]
    adapter = CommandAdapters({s: child for s in ("budget", "draft", "review", "check", "land")}, 5)
    with pytest.raises(CommandFailed) as failed:
        adapter.invoke("review", {})
    assert failed.value.returncode != 0
    assert failed.value.detail == expected
    assert adapter.unclassified_child_failures == int(expected == UNCLASSIFIED_CHILD_FAILURE)
    assert failed.value.stderr_tail == ""
    reason, evidence = chain_error("review", failed.value)
    assert reason.endswith(expected)
    assert "private" not in json.dumps([str(failed.value), reason, evidence])


@pytest.mark.parametrize("stdout_kind", ["empty", "invalid", "oversized"])
def test_unclassified_child_failure_keeps_masked_stderr_tail(
        stdout_kind: str, caplog: pytest.LogCaptureFixture) -> None:
    import sys

    from praxis.process import STDOUT_BYTES, TAIL_CHARS, UNCLASSIFIED_CHILD_FAILURE, CommandFailed
    from praxis.run import CommandAdapters

    token = "example-token-for-test"
    stdout = {"empty": "", "invalid": "print('{}')",
              "oversized": f"print('x' * {STDOUT_BYTES})"}[stdout_kind]
    child = [sys.executable, "-c", f"""
import sys
{stdout}
print('discarded prefix ' + 'x' * {STDOUT_BYTES}, file=sys.stderr)
print('x' * {TAIL_CHARS}, file=sys.stderr)
print('token=' + {token!r}, file=sys.stderr)
raise RuntimeError('synthetic traceback')
"""]
    adapter = CommandAdapters({s: child for s in ("budget", "draft", "review", "check", "land")}, 5)
    with pytest.raises(CommandFailed) as failed:
        adapter.invoke("review", {})
    assert failed.value.returncode == 1
    assert failed.value.detail == UNCLASSIFIED_CHILD_FAILURE
    tail = failed.value.stderr_tail
    assert tail.startswith("...") and len(tail) == TAIL_CHARS
    assert "token=[REDACTED]" in tail and token not in tail
    assert "Traceback" in tail and tail.endswith("RuntimeError: synthetic traceback")
    assert "discarded prefix" not in tail
    assert caplog.text.count(tail) == 1
    # A child that failed without a record is an error, not a warning.
    [record] = [r for r in caplog.records if tail in r.getMessage()]
    assert record.levelno == logging.ERROR
    assert token not in caplog.text and tail not in str(failed.value)
    assert adapter.unclassified_child_failures == 1


def test_the_adapter_command_reports_its_failure_as_a_typed_record(tmp_path: Path) -> None:
    """`python -m praxis.adapters` fails through its step boundary: its whole stdout is one
    `StepFailure` the runner reads (`CommandAdapters`), with the summary taken from the exception
    object."""
    import sys

    from praxis.process import CommandFailed
    from praxis.records import StepFailure
    from praxis.run import CommandAdapters

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"native": {"timeout_seconds": 0}, "models": {},
                                  "command_timeout_seconds": 1}))
    child = [sys.executable, "-m", "praxis.adapters", "--config", str(config), "draft"]
    adapter = CommandAdapters({s: child for s in ("budget", "draft", "review", "check", "land")}, 30)
    with pytest.raises(CommandFailed) as failed:
        adapter.invoke("draft", {})
    assert failed.value.detail == "ValueError: no model table configured"
    import subprocess
    out = subprocess.run(child, input="{}", capture_output=True, text=True).stdout
    assert StepFailure.model_validate_json(out) == StepFailure(failure=failed.value.detail)


@pytest.mark.parametrize("typed", [True, False])
def test_real_review_child_failure_reaches_ledger_without_raw_output(
        ledger: Ledger, typed: bool, tmp_path: Path) -> None:
    import argparse
    import sys

    from praxis.metrics import QUERIES
    from praxis.process import UNCLASSIFIED_CHILD_FAILURE
    from praxis.reasons import ENGINE, RUNNER_FAILED
    from praxis.run import CommandAdapters, main

    commands = {step: [sys.executable, "-c", "print(" + repr(json.dumps(Adapters().invoke(step, {}))) + ")"]
                for step in ("budget", "draft", "review", "check", "land", "state")}
    failure = ("import json,sys; print('opaque-private-prompt', file=sys.stderr); "
               "json.loads('private-response-content')")
    commands["review"] = [sys.executable, "-c", stepped(failure) if typed else failure]
    ledger.admit(issue(complexity="mid"))
    runner = Runner(ledger, CommandAdapters(commands, 5), lease_seconds=60, models=MODELS, admission=READY)
    def make_runner(_config: dict[str, Any], _args: argparse.Namespace) -> Runner:
        return runner

    config, result = tmp_path / "config.json", tmp_path / "result.json"
    config.write_text("{}")
    assert main(["--config", str(config), "--result-file", str(result)], make_runner=make_runner) == 0
    row = ledger.get("example/project", 1)
    event = row["history"][-1]
    # No reviewer gave a verdict: held uncounted, each reviewer's failure in the history.
    assert row["stage"] == "ready"
    assert event["reason"] == RUNNER_FAILED + "review: Refusal: no reviewer gave a valid verdict"
    detail = event["evidence"]["failed_reviewers"][0]
    assert detail.startswith("claude-api: adapter command failed:")
    assert detail.endswith("JSONDecodeError line=1 column=1" if typed else UNCLASSIFIED_CHILD_FAILURE)
    assert "private" not in detail
    assert row["reviewed_sha"] == ""
    assert row["receipt"] == {}
    report = json.loads(result.read_text())
    assert report["result"] == "setup_hold"
    runs = ledger.execute("SELECT reason FROM praxis.runs")
    now = datetime.now(UTC)
    assert not ledger.execute(QUERIES["chain"], (ENGINE, now - timedelta(hours=24), now))
    for record in (row["reason"], row["history"], report, runs):
        rendered = json.dumps(record)
        assert "opaque-private-prompt" not in rendered
        assert "private-response-content" not in rendered


@pytest.mark.parametrize(("failure", "evidence"), [
    ("'gate', 0, 'verdict_missing: exit 0 with no document on stdout', gate_refusal='verdict_missing'",
     {"gate_refusal": "verdict_missing"}),
    ("'gate', 2, 'workflow text mentions spot_worker_unavailable', reason_code='gate_step_failed'",
     {"gate_reason_code": "gate_step_failed"}),
])
def test_a_gate_refusal_reaches_the_ledger_as_a_typed_field_from_the_child_record(
    ledger: Ledger, failure: str, evidence: dict[str, str],
) -> None:
    """A check child whose landing gate's document proved no outcome fails with `GateCouldNotRun`;
    its refusal code crosses the step boundary as `StepFailure.gate_refusal` and the chain error's
    needs_fix entry records it as `evidence.gate_refusal`, never parsed back out of the summary.
    The reason code stays `gate_could_not_run`, so its backoff and route hold are unchanged."""
    import json
    import sys

    from praxis.run import CommandAdapters

    commands = {step: [sys.executable, "-c", "print(" + repr(json.dumps(Adapters().invoke(step, {}))) + ")"]
                for step in ("budget", "draft", "review", "check", "land", "state")}
    commands["check"] = [sys.executable, "-c", stepped(
        f"from praxis.process import GateCouldNotRun; raise GateCouldNotRun({failure})")]
    ledger.admit(issue())
    assert Runner(ledger, CommandAdapters(commands, 5), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "needs_fix"
    event = ledger.get("example/project", 1)["history"][-1]
    assert event["reason_code"] == "gate_could_not_run"
    assert event["evidence"] == evidence
    assert "GateCouldNotRun: gate exited " in event["reason"]


def test_outer_adapter_scrubs_every_runner_secret_from_every_step(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from praxis.run import CommandAdapters

    monkeypatch.setenv("PRAXIS_DSN", "synthetic-database-secret")
    monkeypatch.setenv("TEST_REVIEW_KEY", "synthetic-review-secret")
    command = [sys.executable, "-c",
               "import os,json; print(json.dumps({'dsn': 'PRAXIS_DSN' in os.environ, "
               "'review_key': 'TEST_REVIEW_KEY' in os.environ}))"]
    adapter = CommandAdapters({s: command for s in ("budget", "draft", "review", "check", "land")}, 5)
    for step in ("budget", "draft", "review", "check", "land"):
        assert adapter.invoke(step, {}) == {"dsn": False, "review_key": False}


def test_recovery_records_a_reason_even_when_model_times_out(ledger: Ledger) -> None:
    import subprocess
    ledger.admit(issue(complexity="mid"))

    class Timeout(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "review":
                raise subprocess.TimeoutExpired("review", 1)
            return super().invoke(step, payload)

    assert Runner(ledger, Timeout(), lease_seconds=60, models=MODELS, admission=READY).once() == "setup_hold"
    event = ledger.get("example/project", 1)["history"][-1]
    assert event["stage"] == "ready"
    assert event["evidence"]["failed_reviewers"] == ["claude-api: TimeoutExpired"]


@pytest.mark.parametrize(("verdict", "reason_code", "requeued"), [
    pytest.param("findings", "review_findings", 1, marks=pytest.mark.reason("review_findings")),
    pytest.param("unclear", "issue_unclear", 0, marks=pytest.mark.reason("issue_unclear")),
])
def test_a_failed_review_records_verdict_and_prose_separately(
    ledger: Ledger, verdict: str, reason_code: str, requeued: int
) -> None:
    ledger.admit(issue(complexity="mid"))
    assert Runner(ledger, Adapters(verdict=verdict), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "needs_fix"
    event = ledger.get("example/project", 1)["history"][-1]
    assert event["reason"] == f"review did not pass at the exact head {HEAD} on work/example"
    assert event["reason_code"] == reason_code
    assert event["evidence"]["review_failure"]["reviewer_reason"] == "review result"
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == requeued
    if verdict == "unclear":
        stopped = f"to_agent: rewrite (issue_unclear): {event['reason']}"
        assert ledger.get("example/project", 1)["reason"] == stopped
    else:
        assert code("review did not pass at the exact head: the total skips refunds") == reason_code


def test_review_findings_name_the_rejected_draft_for_the_next_drafter(ledger: Ledger) -> None:
    """2026-12-15: an agent fix job on a review_findings stop could not see the refused draft its
    findings cite and stopped spec_blocked asking for "the rejected head or diff". The reason names
    the pushed head and branch and keeps its code (the brief says how to read it: test_adapters_brief)."""
    locations = [{"path": "src/example.py", "startLine": 3, "endLine": 3}]
    forged: dict[str, Any] = {"head": "f" * 40, "branch": "praxis/forged", "locations": [], "dropped": {}}

    class Cited(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            result = super().invoke(step, payload)
            return ({**result, "locations": locations, "dropped": {"not_changed": 2}, "rejected": forged}
                    if step == "review" else result)

    ledger.admit(issue(complexity="mid"))
    assert Runner(ledger, Cited(verdict="findings"), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert code(row["reason"]) == "review_findings"
    assert row["reason"].startswith(f"review did not pass at the exact head {HEAD} on work/example")
    # One copy: the step's loose `locations` and `dropped` became the runner's record; an adapter's
    # own `rejected` did not.
    record = {"head": HEAD, "branch": "work/example", "locations": locations, "dropped": {"not_changed": 2}}
    evidence = row["history"][-1]["evidence"]
    assert "locations" not in evidence and "dropped" not in evidence and evidence["rejected"] == record
    # The daily report counts it located and its dropped locations by reason
    # (`review_findings.refused_drafts`).
    assert ledger.daily(datetime.now(UTC).date())["refused_drafts"] == {
        "located": 1, "unlocated": 0, "dropped": {"not_changed": 2}, "invalid_verdicts": {},
        "done_refusals": {}, "replacement_refusals": {}}
    # A needs_fix of another kind whose evidence holds a well-formed record is never read as one.
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1
    other = ledger.claim(60, complexities=("mid",), lane="claude-api", visibilities=("public", "private"))
    assert other is not None and other.rejected == (record,)
    ledger.advance(other, "needs_fix", reason="spec_blocked: the draft needs an undeclared file",
                   evidence={"rejected": forged})
    assert ledger.requeue_outcomes([("example/project", 1)], reason="retry", now=datetime.now(UTC),
                                   environment="", before=later()).agent_jobs == 1
    job = ledger.claim(60, complexities=(), lane="claude-api", visibilities=("public", "private"),
                       jobs=("mid",))
    assert job is not None and job.job and job.rejected == (record,)


# A reviewer refused for payment is its lane's budget stop, not a fault: its own test is
# test_a_prepaid_reviewer_whose_balance_is_spent_is_a_budget_stop_never_a_review_fault.
@pytest.mark.parametrize("code", sorted(set(get_args(VerdictRefusal)) - {"credit_closed"}))
def test_a_round_with_no_valid_verdict_never_uses_a_round(ledger: Ledger, code: str) -> None:
    """2026-12-24: a round in which no reviewer gave a verdict was counted as a used review round, and
    PR #199 review: so was one whose only verdict its own named test refuted; on the item's last round
    either exhausted its review rounds on invalid verdicts alone. Whatever way every reviewer call yields no
    valid verdict (`records.VerdictRefusal`), nothing judged the draft: the item goes back to ready
    uncounted (`run.ReviewUnavailable`, a `process.RunnerUnavailable`), never `review_rounds_exhausted`,
    with each reviewer's reason and the counts, which the day's report shows once under
    `invalid_verdicts`, however often the item is claimed again."""
    from praxis.reasons import RUNNER_FAILED
    finding = {**FINDING, "reproduce": "tests/test_example.py::test_total"}

    class Invalid(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "review":
                self.effects.append(step)
                refused = {"code": code, "detail": "review verdict refused: x",
                           **({"refuted": [finding]} if code == "refuted" else {})}
                return {"head": HEAD, "family": "anthropic", "invalid_verdict": refused}
            return super().invoke(step, payload)

    ledger.admit(issue(complexity="mid"))
    adapters = Invalid()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, review_round_limit=1, admission=READY)
    assert runner.once() == "setup_hold"
    row = ledger.get("example/project", 1)
    event = row["history"][-1]
    assert (row["stage"], row["chain_error"]) == ("ready", False)
    assert event["reason"].startswith(f"{RUNNER_FAILED}review: Refusal: no reviewer gave a valid verdict")
    assert ("tests/test_example.py::test_total" in event["reason"]) == (code == "refuted")
    assert not any(h.get("reason_code") == "review_rounds_exhausted" for h in row["history"])
    assert event["evidence"]["invalid_verdicts"] == {code: 1}
    assert event["evidence"]["failed_reviewers"] == [f"claude-api: {code}: review verdict refused: x"]
    today = datetime.now(UTC).date()
    assert ledger.daily(today)["refused_drafts"]["invalid_verdicts"] == {code: 1}
    claim = ledger.claim(60, complexities=("mid",), lane="codex", visibilities=("public", "private"))
    assert claim is not None and not claim.review_failures and not claim.failures
    assert ledger.daily(today)["refused_drafts"]["invalid_verdicts"] == {code: 1}
    assert ledger.daily(today - timedelta(days=1))["refused_drafts"]["invalid_verdicts"] == {}


def adopted_runner(ledger: Ledger, adapters: Adapters) -> tuple[Issue, Runner]:
    """An adopted pull request and a runner that reviews it: a refused head is fixed by the operator
    pushing a new one, so the item comes back to review as often as it is pushed."""
    item = dataclasses.replace(issue(complexity="mid"), adopt={"pull": 1, "branch": "work/existing",
                                               "head": HEAD, "author_family": "openai"})
    ledger.admit(item)
    return item, Runner(ledger, adapters, lease_seconds=60, models=MODELS, drafters=["codex"],
                        reviewers=["claude-api"], agents=["codex"], admission=READY)


def test_adopted_low_item_can_land_on_checks_without_a_reviewer(ledger: Ledger) -> None:
    item = dataclasses.replace(issue(3), adopt={"pull": 3, "branch": "work/example", "head": HEAD,
                                               "author_family": "openai"})
    ledger.admit(item)
    adapters = Adapters()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, reviewers=["codex"], admission=READY)
    assert runner.once() == "landed"
    assert adapters.effects == ["budget", "draft", "check", "land", "state"]
    assert ledger.get(item.repo, item.issue)["history"][3]["evidence"]["verdict"] == "waived"


@pytest.mark.parametrize(("marks", "found"), [
    (("red_line",), []), (("unclassified",), []), ((), [1]), ((), None)])
def test_a_low_red_line_item_is_reviewed_before_it_lands(
        ledger: Ledger, marks: tuple[str, ...], found: list[int] | None) -> None:
    """2026-12-22: the review waiver freed whole complexities whatever the item's marks, so a low
    red-line item landed with no model review before the person's merge. An item marked a red line
    is never review-free; a waived item whose exact range the check finds crossing a red line (or
    cannot classify) is reviewed by another family before it lands. Neither is handed to GitHub's
    merge."""
    ledger.admit(issue(complexity="low", marks=marks))
    adapters = Adapters()
    adapters.red_lines, adapters.pull_state = found, "open"
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, drafters=["codex"],
                    reviewers=["claude-api"], admission=READY)
    assert runner.once() == "pending_merge"
    assert "review" in adapters.effects
    assert adapters.effects.index("review") < adapters.effects.index("land")
    row = ledger.get("example/project", 1)
    reviewed = next(entry for entry in row["history"] if entry["stage"] == "reviewed")
    assert reviewed["evidence"]["verdict"] == "pass" and reviewed["evidence"]["family"] == "anthropic"
    assert row["receipt"]["auto_merge"] is False and row["receipt"]["red_lines"] == (found or [3])


def test_a_low_item_whose_range_crosses_no_red_line_still_lands_on_checks_alone(ledger: Ledger) -> None:
    """Non-red-line rules are unchanged: a low item that crosses no red line needs no review and is
    handed to GitHub's merge."""
    ledger.admit(issue(complexity="low"))
    adapters = Adapters()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, drafters=["codex"],
                    reviewers=["claude-api"], admission=READY)
    assert runner.once() == "landed"
    assert adapters.effects == ["budget", "draft", "check", "land", "state"]
    assert ledger.get("example/project", 1)["receipt"]["auto_merge"] is True


def test_an_adoptions_failed_land_is_never_reconciled_as_a_landing_it_opened(ledger: Ledger) -> None:
    """An adoption's land refusal parked as an uncertain landing, and the next pass found the
    adopted pull request on its branch and recorded it as this landing's, waiting to merge
    (2026-12-19 review). An adoption opens nothing, so it records no intent to resolve."""

    class Refusing(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "land":
                raise RuntimeError("adoption requires an operator landing adapter")
            return super().invoke(step, payload)

    item, runner = adopted_runner(ledger, Refusing())
    assert runner.once() == "needs_fix"
    row = ledger.get(item.repo, item.issue)
    assert "landing uncertain" in row["reason"] and "branch" not in (row["receipt"] or {})
    assert ledger.resolve_landings(lambda _: {"state": "opened", "pull": 1}) == {
        "opened": 0, "unresolved": 0}
    assert ledger.get(item.repo, item.issue)["stage"] == "needs_fix"


def test_review_rounds_exhausted_refuses_round_three_and_a_new_head_does_not_rearm_it(ledger: Ledger) -> None:
    adapters = Adapters(verdict="findings")
    item, runner = adopted_runner(ledger, adapters)
    key = (item.repo, item.issue)
    today = ledger.calendar.day(datetime.now(UTC))
    adapters.findings = [{**FINDING, "message": "the gate did not start; the change needs a regression test"}]
    assert runner.once() == "needs_fix"
    event = ledger.get(*key)["history"][-1]
    assert event["reason_code"] == "review_findings"
    assert "gate did not start" not in event["reason"]
    assert event["evidence"]["review_failure"]["findings"] == adapters.findings
    assert ledger.daily(today)["review_rounds_exhausted"] == 0
    assert requeue(ledger, [key], reason="retry", before=later()) == 1

    adapters.findings = [{**FINDING, "message": "a different finding"}]
    assert runner.once() == "needs_fix"
    event = ledger.get(*key)["history"][-1]
    assert event["reason_code"] == "review_rounds_exhausted"
    # Parked for a person: neither a requeue nor a new adopted head starts another review budget.
    assert ledger.refresh_adopted(*key, HEAD, "d" * 40) == 0
    assert requeue(ledger, [key], reason="retry", before=later()) == 0
    assert runner.once() == "idle"
    assert adapters.effects.count("review") == 2
    assert ledger.daily(today)["review_rounds_exhausted"] == 1


def test_a_second_review_failing_on_the_finding_round_one_named_is_counted(ledger: Ledger) -> None:
    """A later review round that fails on a finding whose test an earlier round named means the
    required regression test did not keep the defect out: the daily report counts each such item
    (`repeated_review_findings`), and a round naming a new test is not counted."""
    adapters = Adapters(verdict="findings")
    item, runner = adopted_runner(ledger, adapters)
    key, today = (item.repo, item.issue), ledger.calendar.day(datetime.now(UTC))
    adapters.findings = [{**FINDING, "test": "test_an_empty_input_totals_zero"}]
    assert runner.once() == "needs_fix"
    assert ledger.daily(today)["repeated_review_findings"] == 0
    assert requeue(ledger, [key], reason="retry", before=later()) == 1
    adapters.findings = [{**FINDING, "message": "still one", "test": "test_an_empty_input_totals_zero"}]
    assert runner.once() == "needs_fix"
    assert ledger.daily(today)["repeated_review_findings"] == 1


@pytest.mark.reason("checks_red")
def test_checks_red_and_one_failed_review_do_not_exhaust_review_rounds(ledger: Ledger) -> None:
    adapters = Adapters(checks=False)
    item, runner = adopted_runner(ledger, adapters)
    key = (item.repo, item.issue)
    assert runner.once() == "needs_fix"
    assert ledger.get(*key)["history"][-1]["reason_code"] == "checks_red"
    assert requeue(ledger, [key], reason="retry", before=later()) == 1
    adapters.verdict, adapters.findings = "findings", [{**FINDING, "message": "one failure"}]
    assert runner.once() == "needs_fix"
    assert ledger.get(*key)["history"][-1]["reason_code"] == "review_findings"
    assert requeue(ledger, [key], reason="retry", before=later()) == 1
    assert ledger.daily(ledger.calendar.day(datetime.now(UTC)))["review_rounds_exhausted"] == 0


@pytest.mark.reason("review_rounds_exhausted")
def test_exhausted_review_rounds_return_the_item_to_a_person_with_the_findings(ledger: Ledger) -> None:
    """2026-12-24: an item whose review budget was spent got a new tracker issue, "Redesign #N after
    failed review rounds", that carried none of the findings and fed the queue again, so one item
    could be redesigned twice and whoever picked it up had to dig for why. Another model round will
    not help: the item itself stops for a person, at the configured limit, opening no issue. Its one
    tracker notice, on the original issue, carries the last round's findings (`file:line` and
    message); only a relabel re-arms it."""
    from praxis import intake

    ledger.admit(issue(complexity="mid"))
    adapters = Adapters(verdict="findings")
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, review_round_limit=1, admission=READY)
    assert runner.once() == "needs_fix"
    assert runner.once() == "idle"
    row = ledger.get("example/project", 1)
    event = row["history"][-1]
    assert (row["stage"], row["chain_error"], event["reason_code"]) == (
        "needs_fix", False, "review_rounds_exhausted")
    assert code(event["reason"]) == "review_rounds_exhausted"
    assert "redesign_issue" not in event["evidence"] and "redesign_error" not in event["evidence"]
    assert adapters.effects.count("review") == 1
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0
    (stop,) = ledger.stops("example/project", claimable=(), agent_lanes=())
    assert (stop["issue"], stop["code"]) == (1, "review_rounds_exhausted")
    comment = intake.stop_comment(stop, "ready")
    assert "`review_rounds_exhausted`" in comment
    assert "- `src/example.py:3`: one blocking finding\n  - trigger: an empty input" in comment
    assert intake.STOP_ACTION["needs_fix"].format(ready_label="ready") in comment


def test_a_refusal_off_the_closed_set_counts_as_contract_refused(ledger: Ledger) -> None:
    """An adapter response with an unknown refusal code breaks the adapter's contract."""

    class Unknown(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "review":
                return {"head": HEAD, "family": "anthropic",
                        "invalid_verdict": {"code": "other", "detail": ""}}
            return super().invoke(step, payload)

    ledger.admit(issue(complexity="mid"))
    assert Runner(ledger, Unknown(), lease_seconds=60, models=MODELS, admission=READY).once() == "setup_hold"
    invalid = ledger.daily(datetime.now(UTC).date())["refused_drafts"]["invalid_verdicts"]
    assert invalid == {"contract_refused": 1}


class Unanswered(Adapters):
    """A reviewer that answers no valid verdict for its first `faults` review steps (each off the
    findings contract), then `verdict`; each draft step's `review_retry`, as the runner sent it."""

    def __init__(self, faults: int, verdict: str = "pass") -> None:
        super().__init__(verdict)
        self.faults = faults
        self.retries: list[Any] = []

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        if step == "draft":
            self.retries.append(payload.get("review_retry"))
        if step == "review" and self.faults:
            self.faults -= 1
            self.effects.append(step)
            return {"head": HEAD, "family": "anthropic",
                    "invalid_verdict": {"code": "contract_refused", "detail": "review verdict refused: x"}}
        return super().invoke(step, payload)


def test_a_review_fault_retries_the_review_not_the_draft(ledger: Ledger) -> None:
    """PR #199 review: a review step with no valid verdict went back to ready uncounted, and the next
    claim paid for a new draft though nothing about the reviewer changed. The step records its pushed
    draft (`Ledger.unclaim`'s `review_retry`): the next claim reviews that head again, under its own
    drafter's family, with no new draft (`adapters.GitAdapters.resume`)."""
    ledger.admit(issue(complexity="mid"))
    adapters = Unanswered(faults=1)
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY)
    assert runner.once() == "setup_hold"
    retry: dict[str, Any] = {"head": HEAD, "branch": "work/example", "base": "", "target": "stage",
                             "gated_tests": [], "gated_checks": [], "family": "openai", "faults": 1,
                             "host_faults": 0}
    assert ledger.get("example/project", 1)["history"][-1]["review_retry"] == retry
    assert runner.once() == "landed"
    assert adapters.retries == [None, retry]
    row = ledger.get("example/project", 1)
    assert row["reviewed_sha"] == HEAD and not any("review_retry" in h for h in row["history"][-5:])


class Resumable(Unanswered):
    """`Unanswered` whose draft carries a rubric and a stated untouched file, and whose resumed draft
    is exactly what its review step persisted, as `adapters.GitAdapters.resume` restores it; each
    land step's payload, as the runner sent it."""

    RUBRIC: ClassVar[dict[str, dict[str, str]]] = {"1a": {"status": "met", "evidence": "a test"}}
    UNTOUCHED: ClassVar[dict[str, str]] = {"keep.txt": "it already holds the new value"}

    def __init__(self) -> None:
        super().__init__(faults=1)
        self.landed: list[dict[str, Any]] = []

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        if step == "land":
            self.landed.append(payload)
        retry = payload.get("review_retry")
        if step == "draft" and isinstance(retry, dict):
            persisted = cast(dict[str, Any], retry)
            self.retries.append(persisted)
            return {"head": persisted["head"], "family": persisted["family"], **pushed_draft(persisted)}
        answer = super().invoke(step, payload)
        return ({**answer, "rubric": self.RUBRIC, "untouched": self.UNTOUCHED} if step == "draft"
                else answer)


def test_a_draft_resumed_after_review_unavailable_lands_with_its_rubric_and_untouched_reasons(
        ledger: Ledger) -> None:
    """Codex on #170: a review step with no valid verdict persisted the pushed draft's branch, base,
    target and gated tests but dropped its rubric, so the resumed draft's landing refused
    rubric_incomplete. The retry record carries every field landing reads (`records.PUSHED_DRAFT`)."""
    ledger.admit(issue(complexity="mid"))
    adapters = Resumable()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY)
    assert runner.once() == "setup_hold"
    retry = ledger.get("example/project", 1)["history"][-1]["review_retry"]
    assert set(PUSHED_DRAFT) <= set(retry)
    assert runner.once() == "landed"
    landed = adapters.landed[-1]
    assert (landed["rubric"], landed["untouched"]) == (Resumable.RUBRIC, Resumable.UNTOUCHED)


@pytest.mark.reason("review_unavailable")
def test_repeated_review_faults_park_the_item_without_a_new_draft(ledger: Ledger) -> None:
    """The backstop (`run.REVIEW_FAULT_LIMIT`): review steps that keep giving no valid verdict at one
    head park the item for a person (`review_unavailable`, announced on its tracker issue) with the
    reviewers' evidence, after one draft and no other; never counted against the item or its drafter."""
    from praxis.ledger_sql import COUNTED, FAILURES
    from praxis.metrics import needs_fix_key
    from praxis.run import REVIEW_FAULT_LIMIT
    ledger.admit(issue(complexity="mid"))
    adapters = Unanswered(faults=REVIEW_FAULT_LIMIT)
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY)
    assert [runner.once() for _ in range(REVIEW_FAULT_LIMIT)] == ["setup_hold"] * 2 + ["needs_fix"]
    assert adapters.retries[0] is None and [r["faults"] for r in adapters.retries[1:]] == [1, 2]
    assert adapters.effects.count("review") == REVIEW_FAULT_LIMIT
    row = ledger.get("example/project", 1)
    event = row["history"][-1]
    assert event["reason_code"] == needs_fix_key(row["reason"]) == "review_unavailable"
    assert row["reason"] == (f"review could not produce a verdict: 3 review steps in a row gave none at "
                             f"{HEAD}: claude-api: contract_refused: review verdict refused: x")
    assert event["evidence"]["review_retry"]["faults"] == REVIEW_FAULT_LIMIT
    assert event["evidence"]["invalid_verdicts"] == {"contract_refused": 1}
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0
    assert ledger.execute("SELECT " + FAILURES + " AS f FROM praxis.issue_ledger", COUNTED)[0]["f"] == []


class IndexDown(Unanswered):
    """Every review's reproduction finds the package index unreachable, `faults` times."""

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        if step == "draft":
            self.retries.append(payload.get("review_retry"))
        if step == "review" and self.faults:
            self.faults -= 1
            return {"head": HEAD, "family": "anthropic", "invalid_verdict": {
                "code": "reproduction_could_not_run", "gate_reason_code": "gate_index_unreachable",
                "detail": "tests could not run: the package index could not be reached: timed out"}}
        return Adapters.invoke(self, step, payload)


def test_a_reproduction_the_package_index_could_not_serve_never_parks_the_item(ledger: Ledger) -> None:
    """2026-12-24: a review's reproduction whose gate install timed out at the package index three
    times parked the item (`review_unavailable`). An unreachable index is the host's
    (`records.HOST_FAULT_GATE_CODES`): each such step goes back to ready uncounted with the lane held,
    reviews the same head again, and never adds to the REVIEW_FAULT_LIMIT count."""
    from praxis.run import REVIEW_FAULT_LIMIT

    ledger.admit(issue(complexity="mid"))
    adapters = IndexDown(faults=REVIEW_FAULT_LIMIT + 1)
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY)
    assert [runner.once() for _ in range(REVIEW_FAULT_LIMIT + 1)] == ["setup_hold"] * (REVIEW_FAULT_LIMIT + 1)
    assert [r["faults"] for r in adapters.retries[1:]] == [0] * REVIEW_FAULT_LIMIT
    assert [r["host_faults"] for r in adapters.retries[1:]] == list(range(1, REVIEW_FAULT_LIMIT + 1))
    assert not any(h["stage"] == "needs_fix" for h in ledger.get("example/project", 1)["history"])
    assert runner.once() == "landed"


def test_a_host_fault_that_never_ends_parks_the_head_uncounted_instead_of_retrying_forever(
        ledger: Ledger) -> None:
    """A host fault adds nothing to REVIEW_FAULT_LIMIT, so an outage that never ended retried one
    head forever, a reviewer call each time. HOST_FAULT_LIMIT steps in a row at one head park it for
    a person (`review_unavailable`), never counted against the item or its drafter."""
    from praxis.ledger_sql import COUNTED, FAILURES
    from praxis.run import HOST_FAULT_LIMIT

    ledger.admit(issue(complexity="mid"))
    adapters = IndexDown(faults=HOST_FAULT_LIMIT)
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY)
    outcomes = [runner.once() for _ in range(HOST_FAULT_LIMIT)]
    assert outcomes == ["setup_hold"] * (HOST_FAULT_LIMIT - 1) + ["needs_fix"]
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix" and row["history"][-1]["reason_code"] == "review_unavailable"
    assert f"{HOST_FAULT_LIMIT} found the host unable to reproduce" in row["reason"]
    assert ledger.execute("SELECT " + FAILURES + " AS f FROM praxis.issue_ledger", COUNTED)[0]["f"] == []


def test_a_refused_verdict_names_its_reason_in_the_log_and_stop_comment(
        ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    """2026-12-24: a reviewer's refused verdict logged and published only `invalid:contract_refused`;
    its reason (`Refused.detail`) was written nowhere an operator reads. The review step's log line
    quotes it, masked, the review_unavailable stop's reason names each reviewer's, and a review round's
    findings in the stop comment list each reviewer's reason under "no reviewer gave a verdict"."""
    import nousergon_lib.agent_heartbeat

    from praxis.intake import stop_comment
    from praxis.run import REVIEW_FAULT_LIMIT
    lines: list[str] = []
    def log(_run: str, step: str, said: str, _source: str) -> None:
        lines.append(f"{step} {said}")
    monkeypatch.setattr(nousergon_lib.agent_heartbeat, "log", log)
    ledger.admit(issue(complexity="mid"))
    runner = Runner(ledger, Unanswered(faults=REVIEW_FAULT_LIMIT), lease_seconds=60, models=MODELS,
                    admission=READY)
    for _ in range(REVIEW_FAULT_LIMIT):
        runner.once()
    reviewed = [line for line in lines if line.startswith("review ")]
    assert reviewed and all(line.endswith("verdict=invalid:contract_refused findings=0: "
                                          "review verdict refused: x") for line in reviewed)
    row = ledger.get("example/project", 1)
    assert (row["stage"], code(row["reason"])) == ("needs_fix", "review_unavailable")
    assert row["reason"].endswith(": claude-api: contract_refused: review verdict refused: x")
    failure = {"failed_reviewers": ["claude-api: contract_refused: review verdict refused: x"]}
    stopped = {"reason": "review_rounds_exhausted: x", "code": "review_rounds_exhausted",
               "stage": "needs_fix", "marker": "m",
               "history": [{"stage": "needs_fix", "evidence": {"review_failure": failure}}]}
    assert ("- no reviewer gave a verdict\n  - claude-api: contract_refused: review verdict refused: x"
            in stop_comment(stopped, "ready"))


def test_daily_metrics_come_from_terminal_records(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, admission=READY).once()
    ledger.admit(issue(2, complexity="mid"))
    Runner(ledger, Adapters(verdict="findings"), lease_seconds=60, models=MODELS, admission=READY).once()
    report = ledger.daily(datetime.now(UTC).date())
    # The refused draft's review gave no structured location: its brief falls back to patch order.
    assert report["refused_drafts"] == {"located": 0, "unlocated": 1, "dropped": {}, "invalid_verdicts": {},
                                        "done_refusals": {}, "replacement_refusals": {}}
    assert report["landed"] == 1
    assert report["drafted_by"] == {"example/project#1": "codex"}
    assert report["needs_fix"] == 1
    assert report["claimed"] == 2
    assert report["unresolved"] == 0
    assert report["clean"] is False
    assert report["complete_day"] is False


def test_tracker_identity_is_distinct_from_code_repository(ledger: Ledger) -> None:
    ledger.admit(dataclasses.replace(issue(), target_repo="example/code"))

    class Captures(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step not in ("budget", "state"):
                assert payload["repo"] == "example/code"
                assert payload["tracker_repo"] == "example/project"
                assert payload["tracker_issue"] == 1
            return super().invoke(step, payload)

    assert Runner(ledger, Captures(), lease_seconds=60, models=MODELS, admission=READY).once() == "landed"
    assert ledger.get("example/project", 1)["stage"] == "landed"


def test_only_a_completed_utc_day_can_be_clean(ledger: Ledger) -> None:
    ledger.admit(issue())
    Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, admission=READY).once()
    ledger.execute("""UPDATE praxis.issue_ledger SET history=(
        SELECT jsonb_agg(h || jsonb_build_object('at',
          ((h->>'at')::timestamptz - interval '1 day')))
        FROM jsonb_array_elements(history) h)""")
    report = ledger.daily(datetime.now(UTC).date() - timedelta(days=1))
    assert report["landed"] == 1
    assert report["complete_day"] is True
    assert report["clean"] is True


def test_a_draft_refused_before_push_is_needs_fix_with_its_reason_not_a_chain_error(ledger: Ledger) -> None:
    ledger.admit(issue())

    class Outside(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                self.effects.append(step)
                return {"drafted": False, "pushed": False, "family": "openai",
                        "reason": "draft changed 1 file(s) outside the issue files"}
            return super().invoke(step, payload)

    adapters = Outside()
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["reason"] == "draft refused before push: draft changed 1 file(s) outside the issue files"
    assert row["chain_error"] is False and "check" not in adapters.effects


def test_a_draft_without_pushed_false_is_still_a_chain_error(ledger: Ledger) -> None:
    ledger.admit(issue())

    class Odd(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            return {"drafted": False, "reason": "?"} if step == "draft" else super().invoke(step, payload)

    assert Runner(ledger, Odd(), lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    assert ledger.get("example/project", 1)["chain_error"] is True


@pytest.mark.reason("spec_blocked")
def test_spec_blocked_records_the_drafters_text_and_refiles(ledger: Ledger) -> None:
    """A drafter that needs a file outside the issue's Files, or an exception to a frozen area, says
    so: the issue's specification must change, so the item stops for an agent rewrite, not another
    draft."""
    ledger.admit(issue())

    class Blocked(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                self.effects.append(step)
                return {"drafted": False, "pushed": False, "family": "openai",
                        "reason": "spec_blocked: the drafter says blocked: needs "
                                  ".github/workflows/ci.yml, which is not declared"}
            return super().invoke(step, payload)

    adapters = Blocked()
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["reason"] == ("spec_blocked: the drafter says blocked: needs "
                             ".github/workflows/ci.yml, which is not declared")
    assert row["history"][-1]["reason_code"] == "spec_blocked"
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0
    assert ledger.get("example/project", 1)["reason"] == (
        "to_agent: rewrite (spec_blocked): the drafter says blocked: needs "
        ".github/workflows/ci.yml, which is not declared")


@pytest.mark.reason("out_of_scope_files")
def test_out_of_scope_files_lists_the_files_and_refiles(ledger: Ledger) -> None:
    """A draft that changed files outside the issue's Files names them, so the rewritten issue can
    declare its real edit surface; it stops for the refile path, never another draft."""
    ledger.admit(issue())

    class Outside(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                self.effects.append(step)
                return {"drafted": False, "pushed": False, "family": "openai",
                        "reason": "out_of_scope_files: draft changed 1 file(s) outside the issue "
                                  "files: outside.txt"}
            return super().invoke(step, payload)

    adapters = Outside()
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["reason"] == ("out_of_scope_files: draft changed 1 file(s) outside the issue "
                             "files: outside.txt")
    assert row["history"][-1]["reason_code"] == "out_of_scope_files"
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0
    assert ledger.get("example/project", 1)["reason"] == (
        "to_agent: rewrite (out_of_scope_files): draft changed 1 file(s) outside the issue "
        "files: outside.txt")


UNTOUCHED_REASON = ("untouched_files: finish every listed file or say why it is untouched: 1 listed file(s) "
                    "unchanged with no stated reason: src/old.py")


@pytest.mark.reason("untouched_files")
def test_a_draft_that_leaves_a_listed_file_untouched_without_a_reason_is_refused(ledger: Ledger) -> None:
    """2026-12-24: an issue listed two modules and their tests to delete; the draft changed one README
    line, passed review, landed and closed the issue. Such a draft is now refused before any review
    as a counted draft failure, and the next drafter is told to finish every listed file."""
    ledger.admit(issue())

    class Unfinished(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                self.effects.append((step, list(payload["failures"])))
                if not payload["failures"]:
                    return {"drafted": False, "pushed": False, "family": "openai", "reason": UNTOUCHED_REASON}
            return super().invoke(step, payload)

    adapters = Unfinished()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY)
    assert runner.once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["reason"] == UNTOUCHED_REASON
    assert row["history"][-1]["reason_code"] == "untouched_files"
    assert "review" not in adapters.effects
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1
    assert runner.once() == "landed"
    assert ("draft", [UNTOUCHED_REASON]) in adapters.effects


def test_a_drafters_reason_for_an_untouched_listed_file_reaches_the_reviewer(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    reviewed: list[object] = []

    class Explained(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                return {**super().invoke(step, payload), "untouched": {"src/old.py": "already deleted"}}
            if step == "review":
                reviewed.append(payload.get("untouched"))
            return super().invoke(step, payload)

    assert Runner(ledger, Explained(), lease_seconds=60, models=MODELS, admission=READY).once() == "landed"
    assert reviewed == [{"src/old.py": "already deleted"}]


def only_an_agent_job(ledger: Ledger, visibility: str = "private") -> str:
    """Item 1 stopped for an agent at `visibility`; item 2 done: the job is all the queue holds."""
    import psycopg2
    from test_runner_ledger import DSN
    job = stop_for_an_agent(ledger)
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("""UPDATE praxis.issue_ledger SET specification=specification
            || jsonb_build_object('visibility', %s::text) WHERE issue=1""", (visibility,))
        cur.execute("UPDATE praxis.issue_ledger SET stage='done' WHERE issue=2")
    return job


PUBLIC_REVIEWER = {**MODELS, "claude-api": {**MODELS["claude-api"], "visibility": ("public",)}}


@pytest.mark.parametrize(("models", "reviewers", "waiver"), [
    (PUBLIC_REVIEWER, ["claude-api"], None),
    # praxis PR 93 review: the waiver for the job's complexity made the count read zero while the
    # runner claimed the job and refused it for want of a reviewer before any draft.
    (PUBLIC_REVIEWER, ["claude-api"],
     {"active": True, "drafters": ["codex"], "until": "2999-01-01T00:00:00Z"}),
    (MODELS, ["codex"], {"active": True, "drafters": ["codex"], "until": "2999-01-01T00:00:00Z"}),
])
def test_an_agent_job_no_reviewer_may_see_stays_queued_and_counted(
    ledger: Ledger, models: dict[str, dict[str, Any]], reviewers: list[str], waiver: dict[str, Any] | None,
) -> None:
    """An agent job may file a split or rewrite, which always needs a reviewer of another family,
    so `pick` claims one only at a visibility the agent lane and such a reviewer both see, waiver
    or not. A private job only a public reviewer (or only the agent's own family) may see is never
    claimed: no pass changes it, and `unclaimable_agent_jobs` over `Runner.agent_lanes`, the same
    routing, counts it until a person configures a reviewer."""
    job = only_an_agent_job(ledger)
    adapters = JobAdapters()
    runner = Runner(ledger, adapters, lease_seconds=60, models=models, drafters=["codex"],
                    reviewers=reviewers, agents=["codex"], review_waiver=waiver, admission=READY)
    assert ledger.unclaimable_agent_jobs(runner.agent_lanes(), tracker_key=None) == 1
    assert runner.once() == ("budget_stop" if reviewers == ["codex"] else "idle")
    assert "draft" not in adapters.effects
    assert (ledger.get("example/project", 1)["stage"], ledger.get("example/project", 1)["reason"]) == (
        "needs_fix", job)


def test_an_agent_job_a_reviewer_may_see_is_claimable_and_not_counted(ledger: Ledger) -> None:
    """A reviewer of another family that sees private items makes the private job claimable."""
    only_an_agent_job(ledger)
    runner = Runner(ledger, JobAdapters(), lease_seconds=60, models=MODELS, drafters=["codex"],
                    reviewers=["claude-api"], agents=["codex"], admission=READY)
    assert runner.agent_lanes() == ({"jobs": list(COMPLEXITIES), "visibility": ["public", "private"],
                                     "decline": []},)
    assert ledger.unclaimable_agent_jobs(runner.agent_lanes(), tracker_key=None) == 0
    claim = ledger.claim(60, lane="codex", complexities=(), jobs=("low",), visibilities=("public", "private"))
    assert claim is not None and claim.issue == 1


@pytest.mark.reason("adopt_stopped")
def test_adopt_stopped_an_adopted_pull_request_never_becomes_an_agent_job(ledger: Ledger) -> None:
    """praxis PR 93 review: a public low adopted pull request, an opposite-family reviewer and an
    eligible agent lane; two exact-head check failures and a requeue made it `to_agent: fix`, which
    the adoption claim (no job filter) and the agent claim (no adopted rows) both refused, so the
    runner idled while `unclaimable_agent_jobs` read 0. No agent action reaches an existing pull
    request, so it parks for a person (`adopt_stopped`); and claim and the count share one
    predicate (`agent_job`), so a legacy adopted agent job is never claimed. It is not counted
    either: no lane could ever claim it, so counting it kept the count red for good (2026-12-23)."""
    import psycopg2
    from test_runner_ledger import DSN

    item = dataclasses.replace(issue(complexity="mid"), adopt={"pull": 1, "branch": "work/existing",
                                               "head": HEAD, "author_family": "openai"})
    ledger.admit(item)
    adapters = Adapters(checks=False)
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, drafters=["codex"],
                    reviewers=["claude-api"], agents=["codex"], admission=READY)
    outcomes: list[RequeueOutcome] = []
    for _ in range(2):
        assert runner.once() == "needs_fix"
        assert code(ledger.get(item.repo, item.issue)["reason"]) == "checks_red"
        outcomes.append(ledger.requeue_outcomes([(item.repo, item.issue)], reason="retry", before=later(),
                                                now=datetime.now(UTC), environment=""))
    assert [(o.ready, o.agent_jobs) for o in outcomes] == [(1, 0), (0, 0)]
    row = ledger.get(item.repo, item.issue)
    assert row["stage"] == "needs_fix"
    assert row["reason"].startswith("adopt_stopped: to_agent: fix (checks_red): ")
    assert row["history"][-1]["reason_code"] == "adopt_stopped"
    assert code(row["reason"]) == "adopt_stopped"
    assert requeue(ledger, [(item.repo, item.issue)], reason="retry", before=later()) == 0
    assert ledger.get(item.repo, item.issue)["reason"] == row["reason"]
    assert ledger.unclaimable_agent_jobs(runner.agent_lanes(), tracker_key=None) == 0
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("UPDATE praxis.issue_ledger SET reason=%s WHERE issue=1",
                    (row["reason"].removeprefix("adopt_stopped: "),))
    assert runner.once() == "idle"
    assert ledger.unclaimable_agent_jobs(runner.agent_lanes(), tracker_key=None) == 0
    assert ledger.get(item.repo, item.issue)["stage"] == "needs_fix"


def test_opposite_family_reviewers_unavailable_now_leave_the_agent_job_waiting(ledger: Ledger) -> None:
    """A configured reviewer that is stopped now is not a configuration gap: no pass claims the
    agent job, even under a waiver, so it waits unchanged for the reviewer, spends no draft, and is
    not counted unclaimable (a refusal is transient)."""
    job = only_an_agent_job(ledger, "public")

    class Unavailable(JobAdapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            result = super().invoke(step, payload)
            return {**result, "unavailable": {"claude-api": "outage"}} if step == "budget" else result

    adapters = Unavailable()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, drafters=["codex"],
                    reviewers=["claude-api"], agents=["codex"],
                    review_waiver={"active": True, "drafters": ["codex"], "until": "2999-01-01T00:00:00Z"},
                    admission=READY)
    assert runner.once() == "budget_stop"
    assert "draft" not in adapters.effects and "review" not in adapters.effects
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"]) == ("needs_fix", job)
    assert ledger.unclaimable_agent_jobs(runner.agent_lanes(), tracker_key=None) == 0


def test_credit_closed_before_a_call_was_sent_returns_the_item_to_ready_and_idles(ledger: Ledger) -> None:
    """2026-12-08 01:56-01:58Z: with $2.19 left against a $2 reserve, the budget step said the
    credit was open, and 25 items each ended as a chain error at their first call. A call the
    credit route refused before sending anything is a budget stop: the item stays ready."""
    ledger.admit(issue())

    class Closed(CreditAdapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                self.effects.append(step)
                return {"drafted": False, "pushed": False, "unclaim": True, "family": "anthropic",
                        "reason": "credit closed before a call was sent: HTTP 502: credit proxy "
                                  "refused admission; no upstream request sent"}
            return super().invoke(step, payload)

    adapters = Closed()
    assert credit_runner(ledger, adapters).once() == "budget_stop"
    row = ledger.get("example/project", 1)
    assert row["stage"] == "ready" and row["chain_error"] is False
    assert row["holder"] == "" and row["lease_until"] is None and row["claim_token"] == ""
    assert row["reason"].startswith("credit closed before a call was sent")
    assert "review" not in adapters.effects
    # Returned untouched: the next run claims it again, and a later failure is still its first.
    assert credit_runner(ledger, CreditAdapters()).once() == "landed"


@pytest.mark.parametrize("ending", ["landed", "needs_fix", "chain_error"])
def test_release_removes_every_claims_worktree_whatever_the_outcome(ledger: Ledger, ending: str) -> None:
    """2026-12-08: claim worktrees were never removed and filled the box's disk. Every claim's
    tree is released after its terminal row, and a failed release never changes the outcome."""
    ledger.admit(issue())

    class Releasing(Adapters):
        commands: ClassVar[dict[str, list[str]]] = {**Adapters.commands, "release": ["release"]}

        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "release":
                self.effects.append(("release", payload["claim"]))
                raise RuntimeError("release failed")
            if step == "draft" and ending == "chain_error":
                raise RuntimeError("draft broke")
            return super().invoke(step, payload)

    adapters = Releasing(checks=ending != "needs_fix")
    outcome = Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once()
    assert outcome == ("landed" if ending == "landed" else "needs_fix")
    released = [e for e in adapters.effects if isinstance(e, tuple)]
    assert len(released) == 1 and released[0][1]
    if "land" in adapters.effects:
        assert adapters.effects.index(released[0]) > adapters.effects.index("land")


@pytest.mark.parametrize(("step", "reason"), [
    ("fetch", "setup failed before a model call: fetch: adapter command failed: git exited 128: fatal: x"),
    ("push", "setup failed at the draft push: credential_helper: "
             "credential.helper does not resolve to an executable: github-app"),
])
def test_a_setup_failure_or_a_push_without_a_runnable_helper_returns_the_item_and_holds_the_lane(
    ledger: Ledger, step: str, reason: str,
) -> None:
    """2026-12-08 03:56-04:03Z: a Git failure in Praxis's own draft setup moved 134 items to
    needs_fix as chain errors, one per claim, before any model was called. A setup failure says
    nothing about the item: it goes back to ready, and the outcome holds the lane and names the step.
    2026-12-22: a push refused because the checkout's credential helper could not run is the same."""
    ledger.admit(issue())

    class Broken(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                self.effects.append(step)
                return {"drafted": False, "pushed": False, "unclaim": True, "setup": failed_step,
                        "family": "openai", "reason": reason}
            return super().invoke(step, payload)

    failed_step = step
    run = Runner(ledger, Broken(), lease_seconds=60, models=MODELS, admission=READY)
    assert run.once() == "setup_hold" and run.reason == reason
    row = ledger.get("example/project", 1)
    assert row["stage"] == "ready" and row["chain_error"] is False and row["claim_token"] == ""
    assert Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, admission=READY).once() == "landed"


#: The chain error an earlier runner recorded, as `draft_failed`, for a push its credential helper
#: could not authenticate (2026-12-22): the runner's failure, under a counted code.
RUNNER_PUSH = ("draft: adapter command failed: python exited 1: CommandFailed: git exited 128: "
               "git: 'credential-github-app' is not a git command. | fatal: could not read Username")


def test_a_spec_blocked_answer_to_only_runner_failures_requeues_uncounted(ledger: Ledger) -> None:
    """2026-12-22: three items whose only failure was the runner's push stopped for a rewrite when
    their retry's drafter answered spec_blocked ("restore the runner's credential helper"). Such an
    answer is read as one more runner failure, once per item: the item goes back to ready uncounted
    and the lane holds. A second spec_blocked answer stands, so a real block still stops the item."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    ledger.advance(ledger.claim(60, lane="gemini") or pytest.fail("no claim"), "needs_fix",
                   reason=RUNNER_PUSH, reason_code="draft_failed")
    assert requeue(ledger, keys, reason="retry", before=later()) == 1
    blocked = "spec_blocked: the drafter says blocked: restore the runner's credential helper"

    class Blocked(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                assert payload["failures"] == []  # the runner's failure never reaches a drafter
                return {"drafted": False, "pushed": False, "family": "openai", "reason": blocked}
            return super().invoke(step, payload)

    run = Runner(ledger, Blocked(), lease_seconds=60, models=MODELS, admission=READY)
    assert run.once() == "setup_hold"
    assert run.reason == "runner failed at the draft: spec_blocked: the drafter says blocked: " \
                         "restore the runner's credential helper"
    row = ledger.get("example/project", 1)
    assert row["stage"] == "ready" and code(run.reason) == "setup_failed"
    assert run.once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix" and row["history"][-1]["reason_code"] == "spec_blocked"


def test_draft_and_release_log_lines_carry_the_issue_ref_and_reason_code(
    ledger: Ledger, capsys: pytest.CaptureFixture[str],
) -> None:
    """2026-12-22: a runner failure went unseen for 80 minutes because the draft and release lines
    carried only a run id. Each now names the item (repo#issue) and the reason code."""
    ledger.admit(issue())

    class Held(Adapters):
        commands: ClassVar[dict[str, list[str]]] = {"state": ["fake"], "release": ["fake"]}

        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                return {"drafted": False, "pushed": False, "unclaim": True, "setup": "push",
                        "family": "openai", "reason": "runner failed at the draft: push: OSError"}
            return {} if step == "release" else super().invoke(step, payload)

    assert Runner(ledger, Held(), lease_seconds=60, models=MODELS, admission=READY).once() == "setup_hold"
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    steps = {line["step"]: line["outcome"] for line in lines}
    assert steps["draft example/project#1"] == "ok setup_failed: runner failed at the draft: push: OSError"
    assert steps["release example/project#1"] == "ok setup_hold setup_failed"


def test_draft_log_line_names_the_reason_of_a_round_that_did_not_stop_the_item(
    ledger: Ledger, capsys: pytest.CaptureFixture[str],
) -> None:
    """2026-12-24: an item had two spec_blocked rounds, and the journal and the issue showed only the
    code: the reason reached the issue only with a stop. The draft line quotes it, on one line,
    masked and cut like a stop notice's."""
    from praxis.process import REASON_CHARS
    ledger.admit(issue())
    blocked = "spec_blocked: the drafter says blocked:\n needs ghp_" + "A1b2C3d4" * 5 + " and " + "x" * 2000

    class Blocked(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                return {"drafted": False, "pushed": False, "family": "openai", "reason": blocked}
            return super().invoke(step, payload)

    assert Runner(ledger, Blocked(), lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    assert ledger.get("example/project", 1)["stage"] == "needs_fix"
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    said = next(line["outcome"] for line in lines if line["step"] == "draft example/project#1")
    lead = "ok spec_blocked: spec_blocked: the drafter says blocked: needs "
    assert said.startswith(lead) and "\n" not in said and "A1b2C3d4" not in said
    assert said.endswith("...") and len(said) == len("ok spec_blocked: ") + REASON_CHARS


def test_every_claim_and_step_writes_one_heartbeat_whatever_the_model(
    ledger: Ledger, tmp_path: Path
) -> None:
    import json
    ledger.admit(issue())
    run = Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, heartbeat=f"file://{tmp_path}/",
                 admission=READY)
    assert run.once() == "landed"
    (beat,) = tmp_path.rglob("*.json")  # one object per agent, overwritten at each step
    rec = json.loads(beat.read_text())
    assert (rec["harness"], rec["model"], rec["status"]) == ("praxis", "codex", "ended")
    assert rec["step"] == "landed"
    assert rec["issue_ref"] == "example/project#1" and rec["session_id"] == beat.parent.name
    assert beat.parent.parent.name == "praxis" and beat.name == "main.json"


def _last_record(tmp_path: Path, run_id: str) -> dict[str, Any]:
    """The run's newest heartbeat record by `at`, as the console's working table reads it."""
    records = [json.loads(p.read_text()) for p in tmp_path.rglob(f"praxis/{run_id}/main.json")]
    return max(records, key=lambda r: r["at"])


@pytest.mark.parametrize("ended_by", ["recover", "release_orphans", "unclaim", "retire"])
def test_a_run_the_ledger_ends_without_finishing_leaves_an_ending_record(
    ledger: Ledger, tmp_path: Path, ended_by: str,
) -> None:
    """2026-12-24: three runs parked by lease expiry still read 'working' on the console a day later:
    only the runner's own terminal step wrote an ending record, and lease expiry (`Ledger.recover`),
    an orphan's release (`Ledger.release_orphans`) and a claim taken back with no terminal step
    following (`Ledger.unclaim`) wrote none. Every run the ledger ends gets one, its step the outcome,
    from the next pass of any slot, once."""
    from praxis.process import process_identity
    ledger.admit(issue())
    worker = None
    if ended_by == "release_orphans":
        worker = f"{process_identity().split(':')[0]}:an-earlier-boot:4242:1"
    claim = ledger.claim(8460, item="example/project#1", worker=worker)
    assert claim is not None
    run = Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, heartbeat=f"file://{tmp_path}/",
                 admission=READY)
    run.beat(claim, "draft", "working")
    assert _last_record(tmp_path, claim.token)["status"] == "working"
    if ended_by == "recover":
        ledger.execute("UPDATE praxis.issue_ledger SET lease_until=now()-interval '1 second'")
    elif ended_by == "unclaim":
        ledger.unclaim(claim, reason="credit closed before a call was sent")
    elif ended_by == "retire":  # its issue withdrawn at the claim (closed, unlabelled)
        ledger.retire(claim, "issue_not_ready", "the issue is closed")
    if ended_by in ("unclaim", "retire"):
        assert run.publish_ends() == 1  # the runner's own terminal step never followed
    else:
        run.once()  # the next pass of any slot
    rec = _last_record(tmp_path, claim.token)
    outcome = {"recover": "needs_fix", "release_orphans": "released", "unclaim": "released",
               "retire": "withdrawn"}[ended_by]
    assert (rec["status"], rec["step"], rec["issue_ref"]) == ("ended", outcome, "example/project#1")
    assert rec["started_at"] <= rec["at"]
    assert run.publish_ends() == 0  # published once
    ledger.execute(metrics.SCHEMA)
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["run_ends_unpublished"] == 0
    assert found["runs_unended"] == 0  # every path ended its own run


def test_a_run_whose_lease_expired_is_recorded_as_ended(ledger: Ledger, tmp_path: Path) -> None:
    """A slot still working after its lease expired wrote one more step: the run row went back to
    open and its heartbeat back to 'working', after lease expiry had ended it and published the end,
    so the console showed the run as working (then not responding) once the slot was gone. A run
    the ledger ended takes no further step, so its ending stays its last record."""
    ledger.admit(issue())
    claim = ledger.claim(8460, item="example/project#1")
    assert claim is not None
    run = Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, heartbeat=f"file://{tmp_path}/",
                 admission=READY)
    run.beat(claim, "draft", "working")
    ledger.execute("UPDATE praxis.issue_ledger SET lease_until=now()-interval '1 second'")
    assert ledger.recover() == 1
    assert run.publish_ends() == 1
    with pytest.raises(LostLease):
        run.call(claim, "review", {})  # the late step of the slot that lost its lease
    rec = _last_record(tmp_path, claim.token)
    assert (rec["status"], rec["step"]) == ("ended", "needs_fix")
    [row] = ledger.execute("SELECT ended_at IS NOT NULL ended, outcome FROM praxis.runs")
    assert row == {"ended": True, "outcome": "needs_fix"}


def test_a_run_whose_worker_died_is_recorded_as_ended(ledger: Ledger, tmp_path: Path) -> None:
    """A claim the ledger took back by a path that ended no run, its worker gone, left the run open
    and its last record 'working' for good: no lease expiry or orphan release finds a claim the
    ledger no longer holds. The next pass ends it as released (`run_unended`), publishes its ending
    record and counts it, and `praxis-runs-unended` pages naming it."""
    from praxis.records import default_conditions
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue())
    claim = ledger.claim(8460, item="example/project#1")
    assert claim is not None
    run = Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, heartbeat=f"file://{tmp_path}/",
                 admission=READY)
    run.beat(claim, "draft", "working")
    ledger.execute("""UPDATE praxis.issue_ledger SET stage='ready',holder='',claim_token='',
        lease_until=NULL""")  # a path that took the claim back and wrote no ending
    assert ledger.end_unheld_runs() == ["example/project#1"]
    assert ledger.end_unheld_runs() == []
    run.publish_ends()
    rec = _last_record(tmp_path, claim.token)
    assert (rec["status"], rec["step"]) == ("ended", "released")
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["runs_unended"] == 1
    assert detail["runs_unended"] == "example/project#1 (ended by the pass)."
    conditions = {"praxis-runs-unended": default_conditions()["praxis-runs-unended"]}
    [alert] = metrics.evaluate(conditions, found, detail, "https://console.example/page/metrics")
    assert detail["runs_unended"] in alert["message"]


def test_unended_runs_are_counted(ledger: Ledger) -> None:
    """A run whose claim the ledger no longer holds, open over an hour with no pass to end it, is
    counted: else a stopped pass hides every run it would have ended. A run under a live claim,
    however old, is working and is not counted."""
    ledger.execute(metrics.SCHEMA)
    for number in (1, 2):
        ledger.admit(issue(number))
        assert ledger.claim(8460, item=f"example/project#{number}") is not None
    ledger.execute("UPDATE praxis.runs SET last_seen=now()-interval '2 hours'")
    ledger.execute("""UPDATE praxis.issue_ledger SET stage='ready',holder='',claim_token='',lease_until=NULL
        WHERE issue=1""")
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["runs_unended"] == 1
    assert detail["runs_unended"] == "example/project#1 (open)."


def test_a_merge_settled_after_its_run_ended_publishes_the_landed_outcome(
    ledger: Ledger, tmp_path: Path,
) -> None:
    """Review of praxis#242: a pull request merged on a later pass moved the run's ledger outcome from
    pending_merge to landed, but its ending was already marked published, so the heartbeat kept
    saying pending_merge. Any write that changes an ended run's outcome clears the mark."""
    ledger.admit(issue())
    adapters = Adapters()
    adapters.pull_state = "open"
    run = Runner(ledger, adapters, lease_seconds=60, models=MODELS, heartbeat=f"file://{tmp_path}/",
                 admission=READY)
    assert run.once() == "pending_merge"
    token = str(ledger.execute("SELECT run_id FROM praxis.runs")[0]["run_id"])
    assert _last_record(tmp_path, token)["step"] == "pending_merge"
    ledger.settle_merges(lambda _receipt: {"state": "merged"}, read_again_seconds=0)  # a later pass
    assert run.publish_ends() == 1
    assert ledger.get("example/project", 1)["stage"] == "landed"
    rec = _last_record(tmp_path, token)
    assert (rec["status"], rec["step"]) == ("ended", "landed")


def test_adding_the_end_marker_marks_old_runs_published_without_writing_them(
    ledger: Ledger,
) -> None:
    """Review of praxis#242: the migration held the table's exclusive lock through a backfill of
    every historical run. The column is added as metadata only (old runs read as published), and
    only runs ended in the last two days are made owed, in a separate statement."""
    ledger.execute("ALTER TABLE praxis.runs DROP COLUMN end_published_at")
    for run_id, age in (("old", "5 days"), ("recent", "1 hour")):
        ledger.execute("""INSERT INTO praxis.runs (run_id,key,kind,name,last_seen,ended_at,outcome,
            source,updated_at) VALUES (%s,'k','issue','n',now(),now()-%s::interval,'needs_fix','praxis-codex',
            now())""", (run_id, age))

    def version() -> object:  # the old run's row version: a backfill would write a new one
        return ledger.execute("SELECT xmin::text v FROM praxis.runs WHERE run_id='old'")[0]["v"]
    before = version()
    ledger.install()
    ledger.install()
    assert version() == before  # no historical row written
    owed = ledger.execute("SELECT run_id FROM praxis.runs WHERE end_published_at IS NULL")
    assert owed == [{"run_id": "recent"}]


def test_a_run_ended_with_no_ending_record_fires_a_condition(ledger: Ledger) -> None:
    """The alarm that would have caught 2026-12-24's stuck runs: a run the ledger ended over an hour
    ago whose ending record is unpublished is counted, and `run-end-unpublished` pages naming it."""
    from praxis.records import default_conditions
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue())
    assert ledger.claim(8460, item="example/project#1") is not None
    ledger.execute("UPDATE praxis.issue_ledger SET lease_until=now()-interval '1 second'")
    assert ledger.recover() == 1
    ledger.execute("UPDATE praxis.runs SET ended_at=now()-interval '2 hours'")
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["run_ends_unpublished"] == 1
    assert detail["run_ends_unpublished"] == "example/project#1 (needs_fix)."
    conditions = {"run-end-unpublished": default_conditions()["run-end-unpublished"]}
    [row] = metrics.evaluate(conditions, found, detail, "https://console.example/page/metrics")
    assert detail["run_ends_unpublished"] in row["message"]
    assert ledger.publish_ends(lambda _: True) == 1
    assert metrics.facts(ledger, datetime.now(UTC), {}, {})[0]["run_ends_unpublished"] == 0


BASE = "c" * 40
#: The commit before the done claim's evidence: the gate checks SINCE..BASE.
SINCE = "d" * 40
CITED = "tests/test_example.py::test_returns_expected"
FOUND: dict[str, Any] = {
    "evidence": "src/example.py:3 already returns it; abc1234 made it",
    "locations": ["src/example.py:3"], "excerpts": ["src/example.py:3: return expected"],
    "commits": ["abc1234def56 Return it"], "pulls": [], "tests": [CITED], "since": SINCE,
}
#: A green gate's check of FOUND: its range, and the cited test ran and passed (`brief.ran`).
PROVED: dict[str, Any] = {"head": BASE, "passed": True, "since": SINCE, "changed": True, "selected": 3,
                          "tests": {CITED: "passed"}}


class FoundAdapters(Adapters):
    """The draft step reports an evidenced already-done claim; a close command is configured."""
    commands: ClassVar[dict[str, list[str]]] = {"close": ["close-tool"]}

    def __init__(self, verdict: str = "pass", closed: bool = True) -> None:
        super().__init__(verdict=verdict, reviewed_head=BASE)
        self.closed = closed
        self.payloads: dict[str, dict[str, Any]] = {}

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.payloads[step] = dict(payload)
        if step == "draft":
            self.effects.append(step)
            return {"drafted": False, "pushed": False, "found_done": FOUND, "base": BASE,
                    "family": payload["draft_family"],
                    "reason": "draft made no changes: the drafter says done: src/example.py:3"}
        if step == "check":
            self.effects.append(step)
            return {**PROVED, "passed": self.checks}
        if step == "close":
            self.effects.append(step)
            return {"closed": self.closed, "comment_url": "https://example.invalid/c/1"}
        return super().invoke(step, payload)


@pytest.mark.parametrize("lane", ["codex", "claude-api"])
@pytest.mark.parametrize("waiver", [False, True])
def test_found_done_gate_green_closes_current_base_and_never_redrafts(
    ledger: Ledger, lane: str, waiver: bool,
) -> None:
    ledger.admit(issue(complexity="low" if waiver else "mid"))
    adapters = FoundAdapters()
    # A waiver admits a drafter without an available reviewer; the close never calls one.
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, drafters=[lane],
                    reviewers=[lane] if waiver else list(MODELS), admission=READY)
    assert runner.once() == "found_done"
    assert adapters.effects == ["budget", "draft", "check", "close"]
    checked = adapters.payloads["check"]
    assert (checked["head"], checked["base"], checked["found_done"]) == (BASE, BASE, FOUND)
    close = adapters.payloads["close"]
    assert close["check"] == PROVED
    comment = close["comment"]
    assert f"`{BASE}`" in comment and FOUND["evidence"] in comment
    assert f"`{SINCE}..{BASE}`" in comment and f"- `{CITED}`" in comment
    assert "found_done_gate_green" in comment and "No reviewer model was called" in comment
    row = ledger.get("example/project", 1)
    assert [h["stage"] for h in row["history"]] == ["ready", "claimed", "found_done"]
    assert (row["stage"], row["reason"], row["receipt"]["closed"]) == (
        "found_done", "found_done_gate_green", True)
    assert row["history"][-1]["evidence"] == {"found": FOUND, "check": close["check"]}
    run = ledger.execute("SELECT outcome,reason FROM praxis.runs WHERE run_id=%s", (row["claim_token"],))[0]
    assert (run["outcome"], run["reason"]) == ("found_done", "found_done_gate_green")
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0
    assert runner.once() == ("budget_stop" if waiver else "idle")
    assert adapters.effects.count("draft") == 1


#: One found-done draft or green check per `records.DoneRefusal`: evidence that does not prove the
#: issue never closes it, whatever the gate said.
UNPROVEN: dict[str, tuple[dict[str, Any], dict[str, Any] | None]] = {
    "no_cited_test": ({**FOUND, "tests": []}, None),
    "no_diff": (FOUND, {**PROVED, "changed": False}),
    "no_test_report": (FOUND, {"head": BASE, "passed": True, "since": SINCE, "changed": True,
                               "report": "the gate wrote no report-log"}),
    "no_tests_selected": (FOUND, {**PROVED, "selected": 0, "tests": {CITED: "not_selected"}}),
    "cited_test_not_passed": (FOUND, {**PROVED, "tests": {CITED: "skipped"}}),
}


def assert_done_refused(ledger: Ledger, found: dict[str, Any], check: dict[str, Any] | None,
                        refusal: str) -> None:
    assert unproven(found, BASE, check) == refusal

    class Unproven(FoundAdapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                return {**super().invoke(step, payload), "found_done": found}
            if step == "check" and check is not None:
                self.effects.append(step)
                return check
            return super().invoke(step, payload)
    ledger.admit(issue())
    adapters = Unproven()
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    assert "close" not in adapters.effects and "review" not in adapters.effects
    assert ("check" in adapters.effects) is (check is not None)
    row = ledger.get("example/project", 1)
    assert row["reason"] == f"done_unproven: {refusal}" and code(row["reason"]) == "done_unproven"
    assert row["history"][-1]["reason_code"] == "done_unproven"
    assert row["history"][-1]["evidence"]["done_refusal"] == refusal
    assert ledger.daily(datetime.now(UTC).date())["refused_drafts"]["done_refusals"] == {refusal: 1}
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1


@pytest.mark.reason("done_unproven")
@pytest.mark.parametrize("refusal", list(UNPROVEN))
def test_done_unproven_refuses_closure_records_the_code_and_counts_it(ledger: Ledger, refusal: str) -> None:
    assert_done_refused(ledger, *UNPROVEN[refusal], refusal)


@pytest.mark.reason("done_unproven")
@pytest.mark.parametrize("endpoint", ["since", "head"])
def test_range_mismatch_refuses_done(ledger: Ledger, endpoint: str) -> None:
    assert_done_refused(ledger, FOUND, {**PROVED, endpoint: HEAD}, "range_mismatch")


def test_done_proven_needs_every_cited_test_to_pass() -> None:
    assert unproven(FOUND, BASE) is None and unproven(FOUND, BASE, PROVED) is None
    two = {**FOUND, "tests": [CITED, "tests/test_example.py::test_other"]}
    assert unproven(two, BASE, PROVED) == "cited_test_not_passed"
    assert unproven(FOUND, BASE, {**PROVED, "tests": {CITED: "xpassed"}}) == "cited_test_not_passed"


@pytest.mark.parametrize("invalid", [{}, {"changed": 1}])
def test_unreadable_check_refuses_done(ledger: Ledger, invalid: dict[str, Any]) -> None:
    check = {key: value for key, value in PROVED.items() if key != "changed"}
    assert_done_refused(ledger, FOUND, {**check, **invalid}, "check_unreadable")


@pytest.mark.parametrize("check", [
    {"head": BASE, "passed": False, "detail": "gate red"},
    {"head": BASE, "passed": None},
    {"head": BASE, "passed": 1},
])
@pytest.mark.reason("claimed_done_gate_red")
def test_claimed_done_gate_red_keeps_needs_fix_without_closing(
    ledger: Ledger, check: dict[str, Any],
) -> None:
    class Checked(FoundAdapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "check":
                self.effects.append(step)
                return check
            return super().invoke(step, payload)
    ledger.admit(issue())
    adapters = Checked()
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    assert "close" not in adapters.effects and "review" not in adapters.effects
    row = ledger.get("example/project", 1)
    assert row["reason"].startswith("claimed_done_gate_red")
    assert row["history"][-1]["reason_code"] == "claimed_done_gate_red"
    if isinstance(check.get("detail"), str):
        assert check["detail"] in row["reason"]


def test_found_done_gate_green_refused_close_remains_retryable_without_uncertain_effect(
    ledger: Ledger,
) -> None:
    class Moved(FoundAdapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "close":
                self.effects.append(step)
                return {"closed": False, "reason": "found done base moved since draft"}
            return super().invoke(step, payload)
    ledger.admit(issue())
    adapters = Moved()
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["reason"] == "found done refused before close: found done base moved since draft"
    assert row["stage"] == "needs_fix" and row["chain_error"] is False
    assert "review" not in adapters.effects


@pytest.mark.parametrize("waived", [False, True])
def test_found_done_no_close_command_is_a_needs_fix_before_any_review(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch, waived: bool,
) -> None:
    ledger.admit(issue(complexity="low" if waived else "mid"))
    adapters = FoundAdapters()
    monkeypatch.setattr(FoundAdapters, "commands", {})
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    assert "review" not in adapters.effects
    assert ledger.get("example/project", 1)["reason"].endswith("; found done: no close command")


@pytest.mark.parametrize("waived", [False, True])
def test_found_done_whose_close_receipt_does_not_say_closed_is_a_chain_error(
    ledger: Ledger, waived: bool,
) -> None:
    ledger.admit(issue(complexity="low" if waived else "mid"))
    assert Runner(ledger, FoundAdapters(closed=False), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["chain_error"] is True
    assert row["reason"] == "close: ValueError; closing uncertain; reconcile the issue before retry"


def replacement(path: str) -> Replacement:
    return Replacement(repo="example/project", issue=ProposedIssue(
        title=f"Change {path}", changes={path: "Change it"}, inputs=[],
        acceptance=Acceptance(kind="file", target=path, expected="changed")))


#: A reviewed split as the draft step returns it: each issue's typed record and its rendering.
SPLIT = {"action": "split", "reason": "two halves", "issues": [
    {"title": r.issue.title, "body": r.body(), "record": r.model_dump(mode="json")}
    for r in (replacement("a.py"), replacement("b.py"))]}


def filed(issues: list[dict[str, Any]]) -> dict[str, Any]:
    """Issues 7, 8, ... filed in order, each with the key of the record sent."""
    return {"filed": True, "issues": [{"issue": 7 + n, "key": Replacement.model_validate(item).key()}
                                      for n, item in enumerate(issues)]}


class JobAdapters(FoundAdapters):
    """An agent job's draft step proposes a split, or with `draft` returns that result instead."""
    commands: ClassVar[dict[str, list[str]]] = {"close": ["close-tool"], "file": ["file-tool"]}

    def __init__(
        self, verdict: str = "pass", receipt: Callable[[list[dict[str, Any]]], object] | None = None,
        draft: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(verdict=verdict)
        self.receipt = receipt or filed
        self.draft = draft

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        if step == "draft" and payload["job"]:
            self.payloads[step] = dict(payload)
            self.effects.append(step)
            return self.draft or {"drafted": False, "pushed": False, "proposal": SPLIT, "base": BASE,
                                  "family": "openai", "reason": "draft made no changes"}
        if step == "file":
            self.payloads[step] = dict(payload)
            self.effects.append(step)
            return self.receipt(payload["replacements"])  # pyright: ignore[reportReturnType]
        return super().invoke(step, payload)


def stop_for_an_agent(ledger: Ledger) -> str:
    """Item 1 stopped `to_agent: split`, and a ready item 2 ahead of it by priority; its to_agent reason."""
    ledger.admit(issue(1))
    claim = ledger.claim(60)
    assert claim is not None
    ledger.advance(claim, "needs_fix", reason="draft response hit the output token limit")
    requeue(ledger, [("example/project", 1)], reason="retry", before=later())
    ledger.admit(issue(2, priority=0))
    reason = ledger.get("example/project", 1)["reason"]
    assert isinstance(reason, str)
    return reason


def test_an_agent_lane_files_a_reviewed_split_and_the_item_ends_refiled(ledger: Ledger) -> None:
    """Brian 12-11 16:21Z: the agent lanes take the flagged items first; a split or rewrite goes through
    an opposite-family review at the exact base, then the operator's file command for intake."""
    job = stop_for_an_agent(ledger)
    adapters = JobAdapters()
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, agents=["codex"],
                  admission=READY).once() == "refiled"
    assert adapters.effects[-3:] == ["draft", "review", "file"]
    assert adapters.payloads["draft"]["job"] == job
    review = adapters.payloads["review"]
    assert (review["head"], review["base"], review["proposal"]) == (BASE, BASE, SPLIT)
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reviewed_sha"]) == ("refiled", BASE)
    assert [item["issue"] for item in row["receipt"]["issues"]] == [7, 8]
    assert ledger.get("example/project", 2)["stage"] == "ready"


@pytest.mark.parametrize("failure", ["route_unavailable", "github_outage"])
def test_an_agent_job_hit_by_a_runner_fault_keeps_its_instruction_and_is_never_parked(
    ledger: Ledger, failure: str,
) -> None:
    """2026-12-23 review: a split or rewrite job's review (`Runner.settle`) with every reviewer's
    route unreachable was held at the claim boundary, but its reason took the agent-job prefix, which
    the ledger parks for a person; returned as a plain item instead, a split job would be drafted
    whole. A runner fault held there (an unreachable route, a GitHub outage) returns the claim
    through `Ledger.unclaim`, the one path for every job kind and plain item: the job keeps its own
    instruction for the next agent lane, and the fault is counted as the runner's, never the item's."""
    from praxis.github import GitHubError
    from praxis.reasons import AGENT_JOB_FAILED, RUNNER_FAILED

    class Unreachable(JobAdapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft" and failure == "github_outage":
                raise GitHubError("HTTP 503", 503)
            if step == "review" and failure == "route_unavailable":
                return {"head": payload["head"], "family": "anthropic", "invalid_verdict": {
                    "code": "route_unavailable", "detail": "model route unreachable: ConnectionRefusedError"}}
            return super().invoke(step, payload)

    job = stop_for_an_agent(ledger)
    outcome = Runner(ledger, Unreachable(), lease_seconds=60, models=MODELS, agents=["codex"],
                     admission=READY).once()
    row = ledger.get("example/project", 1)
    assert outcome == "setup_hold", row["reason"]
    assert (row["stage"], row["reason"], row["holder"]) == ("needs_fix", job, "")
    assert not row["chain_error"] and not row["reason"].startswith(AGENT_JOB_FAILED)
    fault = row["history"][-1]["reason"]
    step = "review" if failure == "route_unavailable" else "draft"
    assert fault.startswith(f"{RUNNER_FAILED}{step}: ")
    claim = ledger.claim(60, lane="codex", complexities=(), jobs=COMPLEXITIES)
    # The job, its instruction intact; only the item's own earlier failure; the fault the runner's.
    assert claim is not None and claim.job == job
    assert claim.failures == ("draft response hit the output token limit",)
    assert claim.runner_faults == (fault,)


def test_an_agent_job_claimed_under_a_review_waiver_records_review_required(ledger: Ledger) -> None:
    """A low agent job under an active low waiver was recorded `waived=True` although its split went
    through cross-family review: the waiver never applies to an agent job."""
    stop_for_an_agent(ledger)
    adapters = JobAdapters()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, agents=["codex"],
                    review_waiver={"active": True, "drafters": ["codex"], "until": "2999-01-01T00:00:00Z"},
                    admission=READY)
    assert runner.once() == "refiled"
    assert adapters.effects[-3:] == ["draft", "review", "file"]
    selection = ledger.execute(
        "SELECT budget_metrics->'selection' AS s FROM praxis.sweep_day ORDER BY day DESC LIMIT 1")[0]["s"]
    assert selection["waived"] is False


def test_agent_lane_claims_low_mid_agent_jobs(ledger: Ledger) -> None:
    """An agent lane whose model drafts only high items left every low and mid item stopped for an
    agent without a lane. An agent job pushes no draft, so the lane takes it at any complexity, while
    its ready claims keep the model's own draft complexities."""
    job = stop_for_an_agent(ledger)
    models = {**MODELS, "codex": {**MODELS["codex"], "draft": ["high"]}}
    adapters = JobAdapters()
    runner = Runner(ledger, adapters, lease_seconds=60, models=models, agents=["codex"], admission=READY)
    assert runner.once() == "refiled"
    assert adapters.payloads["draft"]["job"] == job
    assert runner.once() == "idle"
    assert ledger.get("example/project", 2)["stage"] == "ready"


def test_a_lane_not_listed_as_an_agent_never_takes_an_agent_job(ledger: Ledger) -> None:
    stop_for_an_agent(ledger)
    adapters = JobAdapters()
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once() == "found_done"
    assert ledger.get("example/project", 2)["stage"] == "found_done"
    assert ledger.get("example/project", 1)["stage"] == "needs_fix"


def test_a_proposal_refused_by_review_parks_the_item_with_the_reviewers_reason(ledger: Ledger) -> None:
    stop_for_an_agent(ledger)
    adapters = JobAdapters(verdict="findings")
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, agents=["codex"],
                  admission=READY).once() == "needs_fix"
    assert "file" not in adapters.effects
    row = ledger.get("example/project", 1)
    assert row["reason"] == ("agent job failed: proposal refused by review of a contract-valid "
                             "proposal: ")
    assert row["history"][-1]["evidence"]["proposal_checked"] is True
    assert requeue(ledger, [("example/project", 1)], reason="intake", before=later()) == 0
    assert ledger.claim(60, lane="claude-api", item="example/project#1", jobs=COMPLEXITIES) is None


def test_a_refused_proposal_says_it_met_the_contract(ledger: Ledger) -> None:
    """The reproduction of the 2026-12-14 top needs_fix code (12 of 63 in 24 hours: a reviewer
    refused a proposal that had already passed the proposal contract, for bundling, a schema the
    base does not yet hold, or a step it read as unverifiable). The evidence the adapter returns
    carries `proposal_checked`, so the reason names the refusal as one of a contract-valid
    proposal, and a reviewer that dismisses a valid proposal is countable against its rubric.
    Any verdict still stops the item for a person; nothing here requeues it."""
    stop_for_an_agent(ledger)
    adapters = JobAdapters(verdict="findings")
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, agents=["codex"],
                  admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["reason"] == ("agent job failed: proposal refused by review of a contract-valid "
                             "proposal: ")
    assert code(row["reason"]) == "agent_job_failed"
    assert requeue(ledger, [("example/project", 1)], reason="intake", before=later()) == 0


def test_a_review_of_a_draft_is_never_labelled_a_proposal_refusal() -> None:
    """The prefix is only for a proposal: an ordinary draft review carries no `proposal_checked`,
    so its needs_fix reason is unchanged."""
    review = {"verdict": "findings", "reason": "the diff weakens a guard", "proposal_checked": False}
    assert Runner.settled_reason("review did not pass at the exact head: x", review) == (
        "review did not pass at the exact head: x")
    assert Runner.settled_reason("proposal refused by review: x", {"verdict": "findings"}) == (
        "proposal refused by review: x")


def test_a_proposal_with_no_file_step_is_a_needs_fix_before_any_review(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop_for_an_agent(ledger)
    adapters = JobAdapters()
    monkeypatch.setattr(JobAdapters, "commands", {"close": ["close-tool"]})
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, agents=["codex"],
                  admission=READY).once() == "needs_fix"
    assert "review" not in adapters.effects
    assert ledger.get("example/project", 1)["reason"].endswith("; proposal: no file command")


@pytest.mark.reason("agent_job_failed")
def test_agent_job_failed_an_agent_job_that_pushes_a_draft_waits_for_a_person(ledger: Ledger) -> None:
    """An agent job that ends without its action done is parked: a person looks next, and no
    lane claims it again, so an agent job never loops between lanes."""
    stop_for_an_agent(ledger)
    adapters = JobAdapters(draft={"head": HEAD, "branch": "work/x", "family": "openai", "target": "stage"})
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, agents=["codex"],
                  admission=READY).once() == "needs_fix"
    assert adapters.effects[-1] == "draft"
    reason = ledger.get("example/project", 1)["reason"]
    assert reason == "agent job failed: an agent job may not push a draft"
    assert ledger.get("example/project", 1)["history"][-1]["reason_code"] == "agent_job_failed"
    assert requeue(ledger, [("example/project", 1)], reason="intake", before=later()) == 0
    assert ledger.claim(60, lane="claude-api", item="example/project#1", jobs=COMPLEXITIES) is None


@pytest.mark.reason("refile_stopped")
def test_a_second_rewrite_stops_for_a_person_with_its_reasons(ledger: Ledger) -> None:
    """2026-12-26: one item was rewritten five times in a row, each replacement admitted with an empty
    history and offered to an agent again when it stopped on the same runner fault. An agent's refile
    that would stop for an agent parks for a person instead, its history and stop comment naming the
    refile chain from the filing receipts and each round's reason."""
    stop_for_an_agent(ledger)
    record = service_and_schema()
    proposal = {"action": "rewrite", "reason": "one issue", "issues": [
        {"title": record.issue.title, "body": record.body(), "record": record.model_dump(mode="json")}]}
    adapters = JobAdapters(draft={"drafted": False, "pushed": False, "proposal": proposal, "base": BASE,
                                  "family": "openai", "reason": "draft made no changes"})
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, agents=["codex"],
                  admission=READY).once() == "refiled"
    (key,) = (item["key"] for item in ledger.get("example/project", 1)["receipt"]["issues"])
    assert ledger.admit(Issue.from_refile("example/project", 7, key)) == "admitted"
    claim = ledger.claim(60, item="example/project#7")
    assert claim is not None
    ledger.advance(claim, "needs_fix", reason="draft response hit the output token limit")

    assert requeue(ledger, [("example/project", 7)], reason="retry", before=later()) == 0
    assert ledger.claim(60, lane="claude-api", item="example/project#7", jobs=COMPLEXITIES) is None
    row = ledger.get("example/project", 7)
    assert row["stage"] == "needs_fix" and code(row["reason"]) == "refile_stopped"
    assert row["reason"].startswith("refile_stopped: refile of #1, so no agent refiles it again: "
                                    "to_agent: split (token_limit)")
    chain = [{"issue": 1, "code": "token_limit", "reason": "draft response hit the output token limit"}]
    assert row["history"][-1]["reason_code"] == "refile_stopped"
    assert row["history"][-1]["evidence"] == {"refile_chain": chain}
    (stop,) = ledger.stops("example/project", claimable=(), agent_lanes=())
    comment = intake.stop_comment(stop, "ready")
    assert "`refile_stopped`" in comment and intake.PARK_ACTION["refile_stopped"] in comment
    assert "- #1 `token_limit`: draft response hit the output token limit" in comment
    assert requeue(ledger, [("example/project", 7)], reason="retry", before=later()) == 0
    assert ledger.get("example/project", 7)["reason"] == row["reason"]


def service_and_schema() -> Replacement:
    return Replacement(repo="example/project", issue=ProposedIssue(
        title="Add the service and its schema",
        changes={"service.conf": "Declare the service", "schema.custom": "Declare its schema"},
        inputs=[], acceptance=Acceptance(kind="file", target="service.conf", expected="names the schema")))


@pytest.mark.parametrize("intake_first", [True, False])
def test_filing_receipt_leaves_admission_to_intake(ledger: Ledger, intake_first: bool) -> None:
    stop_for_an_agent(ledger)
    record = service_and_schema()
    proposal = {"action": "rewrite", "reason": "one issue", "issues": [
        {"title": record.issue.title, "body": record.body(), "record": record.model_dump(mode="json")}]}

    def intake(key: str) -> str:
        # The tracker's copy loses a file and its metadata disagrees with the stored record.
        body = record.body().replace("- `schema.custom`", "") + f"\n{issue_spec.refile_marker(1, key)}"
        item = issue_spec.specification(body, 7, tracker_key="example/project", target="example/other",
                                        visibility="private", complexity="high")
        return ledger.admit(item)

    def lossy_tracker(issues: list[dict[str, Any]]) -> dict[str, Any]:
        receipt = filed(issues)
        if intake_first:
            assert intake(receipt["issues"][0]["key"]) == "admitted"
        return receipt

    adapters = JobAdapters(receipt=lossy_tracker, draft={
        "drafted": False, "pushed": False, "proposal": proposal, "base": BASE, "family": "openai",
        "reason": "draft made no changes"})
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, agents=["codex"],
                  admission=READY).once() == "refiled"
    (sent,) = adapters.payloads["file"]["replacements"]
    stored = Replacement.model_validate(sent)
    key = stored.key()
    assert ledger.execute("SELECT issue FROM praxis.issue_ledger WHERE issue=7") == (
        [{"issue": 7}] if intake_first else []
    )
    assert intake(key) == ("" if intake_first else "admitted")
    admitted = ledger.execute("SELECT stage,specification,replacement FROM praxis.issue_ledger "
                              "WHERE repo='example/project' AND issue=7")[0]
    assert (admitted["stage"], admitted["replacement"]) == ("ready", key)
    assert admitted["specification"] == stored.ledger_item("example/project", 7).specification()
    assert admitted["specification"]["files"] == ["service.conf", "schema.custom"]


def drop_key(issues: list[dict[str, Any]]) -> object:
    return {"filed": True, "issues": [{"issue": 7 + n} for n in range(len(issues))]}


def drop_issue(issues: list[dict[str, Any]]) -> object:
    return {"filed": True, "issues": filed(issues)["issues"][1:]}


def say_not_filed(issues: list[dict[str, Any]]) -> object:
    return {"filed": False, "issues": filed(issues)["issues"]}


def raise_from_filing(_issues: list[dict[str, Any]]) -> object:
    raise RuntimeError("tracker filing failed")


def non_object_receipt(_issues: list[dict[str, Any]]) -> object:
    return []


@pytest.mark.parametrize(("receipt", "why"), [
    (raise_from_filing, "receipt_invalid"), (non_object_receipt, "receipt_invalid"),
    (drop_key, "receipt_invalid"), (say_not_filed, "receipt_invalid"), (drop_issue, "key_dropped")])
def test_filing_exception_invalid_receipt_or_dropped_key_is_counted(
    ledger: Ledger, receipt: Callable[[list[dict[str, Any]]], object], why: str,
) -> None:
    """A receipt that is not a `FileReceipt`, or whose keys are not the keys sent, admits no filed
    issue from anything else: the item stops for a person (the issues may be filed), and the daily
    `refused_drafts.replacement_refusals` count is the alarm."""
    stop_for_an_agent(ledger)
    assert Runner(ledger, JobAdapters(receipt=receipt), lease_seconds=60, models=MODELS,
                  agents=["codex"], admission=READY).once() == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["reason"] == (f"agent job failed: replacement {why}; filing uncertain; "
                             "reconcile the tracker before retry")
    assert row["history"][-1]["reason_code"] == "agent_job_failed"
    assert row["chain_error"] is False
    assert ledger.execute("SELECT issue FROM praxis.issue_ledger WHERE issue >= 7") == []
    counts = ledger.daily(datetime.now(UTC).date())["refused_drafts"]["replacement_refusals"]
    assert counts == {why: 1}


def test_a_missing_record_refuses_the_entire_filed_receipt_and_is_counted(ledger: Ledger) -> None:
    stop_for_an_agent(ledger)

    def lose_record(issues: list[dict[str, Any]]) -> dict[str, Any]:
        receipt = filed(issues)
        ledger.execute("DELETE FROM praxis.replacement WHERE key=%s", (receipt["issues"][1]["key"],))
        return receipt

    assert Runner(ledger, JobAdapters(receipt=lose_record), lease_seconds=60, models=MODELS,
                  agents=["codex"], admission=READY).once() == "needs_fix"
    assert ledger.execute("SELECT issue FROM praxis.issue_ledger WHERE issue >= 7") == []
    assert "filing uncertain" in ledger.get("example/project", 1)["reason"]
    assert ledger.daily(datetime.now(UTC).date())["refused_drafts"]["replacement_refusals"] == {
        "record_missing": 1}

def test_command_adapter_non_object_json_raises_type_error() -> None:
    import sys

    from praxis.run import CommandAdapters

    cmd = [sys.executable, "-c", "print('[]')"]
    adapters = CommandAdapters({step: cmd for step in ("budget", "draft", "review", "check", "land")}, 10)
    with pytest.raises(TypeError, match="adapter must return a JSON object"):
        adapters.invoke("budget", {})



def test_ready_reason_never_makes_an_adopted_claim_an_agent_job(ledger: Ledger) -> None:
    """praxis PR 93 review: a public low adopted pull request and an opposite-family reviewer; one
    exact-head review failure, then a requeue whose caller reason leads with `TO_AGENT`, put the row
    in ready. The adoption claim took it, but `Claim.job` was re-read from the reason text, so the
    next pass refused it as an agent job (`agent_job_failed`) before review. `Claim.job` is the
    claim's own routing decision: a ready row is never a job, whatever its reason says."""
    item = dataclasses.replace(issue(complexity="mid"), adopt={"pull": 1, "branch": "work/existing",
                                               "head": HEAD, "author_family": "openai"})
    ledger.admit(item)
    runner = Runner(ledger, Adapters(verdict="findings"), lease_seconds=60, models=MODELS, drafters=["codex"],
                    reviewers=["claude-api"], agents=["codex"], review_round_limit=3, admission=READY)
    assert runner.once() == "needs_fix"
    assert ledger.requeue_outcomes([(item.repo, item.issue)], reason="to_agent: retry note",
                                   before=later(), now=datetime.now(UTC), environment="").ready == 1
    assert ledger.get(item.repo, item.issue)["stage"] == "ready"
    assert runner.once() == "needs_fix"
    assert code(ledger.get(item.repo, item.issue)["reason"]) == "review_findings"


def test_a_native_github_step_gets_the_token_and_no_model_step_does(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native filing refused `no GitHub token in the configured environment`: the runner forwarded
    the token to redesign alone, though file, land and state also call GitHub."""
    import sys

    from praxis.run import CommandAdapters

    monkeypatch.setenv("TEST_TRACKER_TOKEN", "test-credential")
    command = [sys.executable, "-c",
               "import os,json; print(json.dumps({'available': 'TEST_TRACKER_TOKEN' in os.environ}))"]
    steps = ("budget", "draft", "review", "check", "land", "state", "probe", "release", "close", "file")
    adapters = CommandAdapters(dict.fromkeys(steps, command), 5, github_token_env="TEST_TRACKER_TOKEN")
    assert {step for step in steps if adapters.invoke(step, {}) == {"available": True}} == {
        "land", "state", "file"}


def test_the_github_steps_are_exactly_the_adapter_steps_that_call_github() -> None:
    """A new adapter step that calls GitHub without being listed would refuse for want of a token."""
    import ast
    import inspect

    from praxis import adapters
    from praxis.process import GITHUB_STEPS

    tree = ast.parse(inspect.getsource(adapters.GitAdapters))
    calling = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
               and node.name in adapters.ADAPTER_STEPS
               and any(isinstance(call, ast.Attribute) and call.attr == "github_transport"
                       for call in ast.walk(node))}
    assert calling == GITHUB_STEPS
    assert not GITHUB_STEPS & {"draft", "review"}


def admit_with_legacy_review_failures(ledger: Ledger, item: Issue) -> tuple[str, int]:
    ledger.admit(item)
    key = (item.repo, item.issue)
    for lane, head in (("codex", "a" * 40), ("claude-api", "b" * 40)):
        claim = ledger.claim(60, lane=lane)
        assert claim
        ledger.advance(claim, "needs_fix",
                       reason=f"review did not pass at the exact head {head} on work/example")
        ledger.execute("UPDATE praxis.issue_ledger SET history=history #- '{-1,reason_code}'")
        assert requeue(ledger, [key], reason="retry", before=later()) == 1
    return key


def test_review_rounds_exhausted_stops_a_ready_item_with_legacy_review_failures(ledger: Ledger) -> None:
    key = admit_with_legacy_review_failures(ledger, issue(complexity="mid"))
    adapters = Adapters()
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).once() == "needs_fix"
    event = ledger.get(*key)["history"][-1]
    assert event["reason_code"] == "review_rounds_exhausted"
    assert code(event["reason"]) == "review_rounds_exhausted"
    assert event["evidence"] == {}
    assert "draft" not in adapters.effects and "review" not in adapters.effects


@pytest.mark.reason("review_rounds_exhausted")
def test_review_rounds_exhausted_stops_a_review_required_item_under_a_drafter_waiver(ledger: Ledger) -> None:
    key = admit_with_legacy_review_failures(ledger, issue(complexity="mid"))
    adapters = Adapters()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, reviewers=["codex"],
                    review_waiver={"active": True, "drafters": ["codex"], "until": "2999-01-01T00:00:00Z"},
                    admission=READY)
    assert runner.once() == "needs_fix"
    event = ledger.get(*key)["history"][-1]
    assert event["reason_code"] == "review_rounds_exhausted"
    assert event["evidence"] == {}
    assert adapters.effects == ["budget"]


def test_review_free_item_lands_with_exhausted_legacy_review_failures(ledger: Ledger) -> None:
    key = admit_with_legacy_review_failures(ledger, issue(complexity="low"))
    adapters = Adapters()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, reviewers=["codex"], admission=READY)
    assert runner.once() == "landed"
    assert adapters.effects == ["budget", "draft", "check", "land", "state"]
    reviewed = next(event for event in ledger.get(*key)["history"] if event["stage"] == "reviewed")
    assert reviewed["evidence"]["verdict"] == "waived"



def review_failures(ledger: Ledger) -> int:
    """How many review rounds the item has spent, as its next claim reads them."""
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1
    claim = ledger.claim(60, complexities=("mid",), lane="claude-api", visibilities=("public", "private"))
    assert claim is not None
    return len(claim.review_failures)


def test_a_fail_verdict_with_a_file_line_trigger_and_wrong_result_counts_as_a_round(ledger: Ledger) -> None:
    """A findings verdict whose finding names a file, a line, what triggers it and the wrong result is
    a verdict: the item needs a fix, the round is spent and its finding is kept whole."""
    ledger.admit(issue(complexity="mid"))
    assert Runner(ledger, Adapters(verdict="findings"), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "needs_fix"
    event = ledger.get("example/project", 1)["history"][-1]
    assert event["reason_code"] == "review_findings"
    assert event["evidence"]["review_failure"]["findings"] == [FINDING]
    assert review_failures(ledger) == 1
