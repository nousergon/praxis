"""The measurement pass: the declared conditions' one evaluator, and one tick over a real ledger."""
from __future__ import annotations

import io
import json
import secrets
import subprocess
import threading
from collections.abc import Iterator
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from test_runner_ledger import _must_claim, issue  # pyright: ignore[reportPrivateUsage]
from test_runner_ledger import ledger as ledger

from praxis import metrics, process
from praxis.adapters import GitAdapters
from praxis.budget import Meter
from praxis.ledger import AGENT_JOB_FAILED, Ledger
from praxis.process import CommandFailed
from praxis.records import ALERT_CONDITIONS, METRICS, AlertCondition, MetricsSpec, StepFailure, validated
from praxis.run import chain_error

LINK = "https://console.example/page/metrics"
#: Deployment-shaped values are generated per run, so no fixture reads as a real bucket.
STORE = f"s3://{secrets.token_hex(4)}/"
SPEC: MetricsSpec = {"component": "praxis", "page": f"{STORE}page.json", "link": LINK, "source": "producer"}
MODELS = {"m": {"transport": "cli", "meter": "pace", "visibility": ["public"], "family": "f",
                "draft_argv": ["m"], "review_argv": ["m"]}}


@pytest.fixture(autouse=True)
def fresh_schema() -> None:
    """Each test's ledger is a new schema, so the once-per-process column install runs again."""
    metrics._INSTALLED.clear()  # pyright: ignore[reportPrivateUsage]


def declared(rows: dict[str, dict[str, Any]]) -> dict[str, AlertCondition]:
    return validated(ALERT_CONDITIONS, {name: {"dedup_minutes": 360, "action": "Act.", **row}
                                        for name, row in rows.items()})


def keys(conditions: dict[str, AlertCondition], found: dict[str, object]) -> list[str]:
    return [row["key"] for row in metrics.evaluate(conditions, found, {}, LINK)]


def test_a_chain_error_no_gate_rule_names_pages_the_rest_condition_and_a_named_one_does_not() -> None:
    """Every chain failure pages exactly once: by its gate rule when one names its code, else by the
    catch-all. Without `rest`, an unclassified failure pages nothing or pages twice."""
    conditions = declared({
        "gate-permit": {"metric": "chain_24h", "match": "^gate_permit_wait_expired$", "above": 0},
        "adapter-value-error": {"metric": "chain_24h", "match": "python exited 1: ValueError", "above": 0},
        "chain-errors": {"metric": "chain_24h", "rest": True, "above": 0}})
    assert keys(conditions, {"chain_24h": {"gate_permit_wait_expired": 2}}) == ["gate-permit"]
    assert keys(conditions, {"chain_24h": {"lease expired": 1}}) == ["chain-errors"]
    assert keys(conditions, {"chain_24h": {"adapter command failed: python exited 1: ValueError x": 1}}) == [
        "adapter-value-error"]


def test_a_higher_budget_level_silences_the_lower_one_for_the_same_meter_only() -> None:
    conditions = declared({
        "budget-80": {"metric": "budget_used_pct", "each": True, "at_least": 80},
        "budget-100": {"metric": "budget_used_pct", "each": True, "at_least": 100,
                       "supersedes": ["budget-80"]}})
    found: dict[str, object] = {"budget_used_pct": {"a": 100.0, "b": 85.0, "c": 10}}
    assert keys(conditions, found) == ["budget-100:a", "budget-80:b"]


def test_a_supersession_chain_silences_the_lower_levels_and_its_top_condition_still_fires() -> None:
    """Suppression may never empty a firing set: over the load-checked DAG, the top of a chain that
    all fires is kept, and a lower level fires alone when the higher ones do not."""
    conditions = declared({
        "stall-1h": {"metric": "stall_minutes", "at_least": 60},
        "stall-3h": {"metric": "stall_minutes", "at_least": 180, "supersedes": ["stall-1h"]},
        "stall-1d": {"metric": "stall_minutes", "at_least": 1440, "supersedes": ["stall-3h"]}})
    assert keys(conditions, {"stall_minutes": 2000}) == ["stall-1d"]
    assert keys(conditions, {"stall_minutes": 200}) == ["stall-3h"]
    assert keys(conditions, {"stall_minutes": 61}) == ["stall-1h"]


def test_an_unmeasured_or_misshapen_fact_pages_its_condition_unmeasured_never_quiet() -> None:
    """A condition whose fact was absent paged nothing unless it declared `unmeasured_action`, so a
    metric the producer never emitted read as healthy. Every condition now pages `-unmeasured`,
    with its own action or the generic one, and never as zero."""
    conditions = declared({
        "stranded": {"metric": "runner.unclaimable_agent_jobs", "above": 0, "unmeasured_action": "Check."},
        "intake-failed": {"metric": "alert_intake.status", "equals": "error"}})
    assert keys(conditions, {}) == ["intake-failed-unmeasured", "stranded-unmeasured"]
    assert keys(conditions, {"runner.unclaimable_agent_jobs": "3", "alert_intake.status": 1}) == [
        "intake-failed-unmeasured", "stranded-unmeasured"]
    rows = metrics.evaluate(conditions, {"runner.unclaimable_agent_jobs": 0}, {}, LINK)
    assert "Restore what measures alert_intake.status." in str(rows[0]["message"])
    assert keys(conditions, {"runner.unclaimable_agent_jobs": 0, "alert_intake.status": "ok"}) == []
    assert keys(conditions, {"runner.unclaimable_agent_jobs": 1, "alert_intake.status": "error"}) == [
        "intake-failed", "stranded"]


def test_a_parked_agent_job_pages_its_inner_code_when_declared_else_agent_job_failed() -> None:
    conditions = declared({
        "spec_blocked": {"metric": "needs_fix_24h", "match": "^(agent_job_failed:)?spec_blocked$",
                         "above": 0},
        "agent_job_failed": {"metric": "needs_fix_24h", "match": "^agent_job_failed", "rest": True,
                             "above": 0}})
    blocked = metrics.needs_fix_key(AGENT_JOB_FAILED + "spec_blocked: the producer contract is missing")
    other = metrics.needs_fix_key(AGENT_JOB_FAILED + "unrecognised failure")
    assert keys(conditions, {"needs_fix_24h": {blocked: 1}}) == ["spec_blocked"]
    assert keys(conditions, {"needs_fix_24h": {other: 1}}) == ["agent_job_failed"]


@pytest.mark.parametrize("row", [{"metric": "chain_24h", "above": 1, "equals": "y"}, {"metric": "chain_24h"},
                                 {"metric": "chain_24h", "above": 1, "match": "("},
                                 {"metric": "never_emitted", "above": 0},
                                 {"metric": "stall_minutes", "above": 0, "each": True},
                                 {"metric": "intake.outcome", "equals": True}])
def test_a_condition_that_could_never_fire_or_fires_ambiguously_is_refused(row: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="condition"):
        declared({"c": row})


class Store:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    def read(self, url: str) -> bytes:
        return self.files[url]

    def keys(self, prefix: str) -> list[str]:
        return sorted(url for url in self.files if url.startswith(prefix))

    def write(self, url: str, body: bytes) -> None:
        self.files[url] = body


def test_one_tick_writes_the_day_pages_a_stall_and_rewrites_the_console_page(ledger: Ledger) -> None:
    """Work ready for four hours with no landing pages the stall from the ledger alone (no state
    carried between ticks), the sweep day's columns are written, and the page names the alert."""
    assert ledger.admit(issue(1)) == "admitted"
    ledger.execute("UPDATE praxis.issue_ledger SET since=now()-interval '4 hours'")
    conditions = declared({
        "stalled": {"metric": "stall_minutes", "at_least": 180},
        "budget": {"metric": "budget_used_pct", "each": True, "at_least": 80, "dedup_minutes": 1440}})
    store, sent = Store({}), list[dict[str, object]]()

    def publish(message: str, **fields: object) -> None:
        sent.append({"message": message, **fields})
    line: Meter = {"line_usd": 10.0, "spent_usd": 9.0, "period_start": "2026-01-01T00:00:00+00:00"}
    meters = {"line": line, "draft": {}}
    queue = {"status": "ok", "armed": 1, "held": 0, "unreconciled": 0}
    reports = {"intake": {"outcome": "ok", "stale needs_fix": 2}, "gate_runs": {"quarantined": 0},
               "queue": queue}
    summary = metrics.tick(SPEC, conditions, ledger, store.write, publish, meters=meters, reports=reports,
                           now=datetime.now(UTC))
    assert summary["alerts"] == ["producer:budget:line", "producer:stalled"]
    assert [s["dedup_key"] for s in sent] == summary["alerts"] and sent[1]["dedup_window_min"] == 360
    day = ledger.execute("SELECT praxis_claims, praxis_stale_needs_fix, praxis_family, praxis_queue "
                         "FROM praxis.sweep_day")[0]
    assert (day["praxis_claims"], day["praxis_stale_needs_fix"], day["praxis_queue"]) == (0, 2, queue)
    assert day["praxis_family"]["budget_used_pct"] == {"line": 90.0}
    page = json.loads(store.files[SPEC["page"]])
    assert page["status"] == "error"  # the day's runner record is unmeasured: unknown, never ok
    assert {r["table"] for r in page["rows"]} >= {"day", "alert", "family", "policy-status"}
    assert datetime.fromisoformat(page["generated_utc"]) > datetime.now(UTC) - timedelta(minutes=1)
    # The registry is the producer's: on a fresh ledger every registered fact of the pass's own is
    # measured in its shape except the two whose source holds no record yet.
    found, _ = metrics.facts(ledger, datetime.now(UTC), meters, reports)
    unmeasured = {m for m, kind in METRICS.items()
                  if kind.step is None and not metrics.measured(m, found.get(m))}
    assert unmeasured == {"runner.unclaimable_agent_jobs", "gate_runs_age_minutes"}


class Unauthorized(BaseHTTPRequestHandler):
    """A Git host that answers every request with a credential challenge."""

    def do_GET(self) -> None:
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="git"')
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def git_host() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Unauthorized)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/example/app.git"
    server.shutdown()


@pytest.mark.parametrize(("outcome", "reason", "code"), [
    pytest.param("refused", "repo_not_allowed", "credential_refused",
                 marks=pytest.mark.reason("credential_refused")),
    pytest.param("mint_failed", "mint", "credential_mint_failed",
                 marks=pytest.mark.reason("credential_mint_failed")),
])
def test_a_worker_push_whose_credential_was_refused_records_its_code_and_pages_it_without_the_token(
        ledger: Ledger, tmp_path: Path, git_host: str, outcome: str, reason: str, code: str) -> None:
    """lib#649: a push whose GitHub App token the helper refused or could not mint read as a bare
    `git exited 128`, a draft failure that spent the item's retry and paged nothing. The helper's
    sanitized event is typed through the step boundary into the item's reason code and evidence,
    and the declared condition pages it with the helper's reason code, never any token text."""
    token = "ghs_" + secrets.token_hex(18)
    helper = tmp_path / "git-credential-github-app"
    event = f"git-credential-github-app: op=get mode=push repo=app outcome={outcome} reason={reason}"
    helper.write_text(f"#!/bin/sh\n# {token}\ncat >/dev/null\necho '{event}' >&2\nexit 1\n")
    helper.chmod(0o755)
    tree = tmp_path / "tree"
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "init", "-q", str(tree)], check=True)
    subprocess.run(["git", *identity, "commit", "-q", "--allow-empty", "-m", "x"], cwd=tree, check=True)
    with pytest.raises(CommandFailed) as pushed:
        GitAdapters({"timeout_seconds": 30, "models": MODELS}).git(
            tree, "-c", "credential.helper=", "-c", f"credential.helper={helper}", "push", git_host,
            "HEAD:refs/heads/b")

    def draft() -> object:
        raise pushed.value

    child = io.StringIO()
    with redirect_stdout(child):
        assert process.run_step(draft) == 1
    failure = StepFailure.model_validate_json(child.getvalue())  # the parent's read (`run.CommandAdapters`)
    parent = CommandFailed("python", 1, failure.failure, credential=failure.credential)
    why, evidence = chain_error("draft", parent)
    ledger.admit(issue())
    ledger.advance(_must_claim(ledger), "needs_fix", reason=why, chain_error=True, evidence=evidence)
    assert ledger.get("example/project", 1)["history"][-1]["reason_code"] == code
    ledger.execute(metrics.SCHEMA)
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {})
    rule = declared({"credential": {"metric": "chain_24h", "match": "^credential_", "each": True,
                                    "above": 0}})
    fired = metrics.evaluate(rule, found, detail, LINK)
    assert [row["key"] for row in fired] == [f"credential:{code}:{reason}"]
    recorded = json.dumps([why, evidence, fired, ledger.get("example/project", 1)["history"]], default=str)
    assert token not in recorded and "password" not in recorded

