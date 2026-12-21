"""The measurement pass: the declared conditions' one evaluator, and one tick over a real ledger."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import yaml
from test_runner_ledger import issue
from test_runner_ledger import ledger as ledger

from praxis import metrics
from praxis.budget import Meter
from praxis.ledger import AGENT_JOB_FAILED, Ledger
from praxis.records import ALERT_CONDITIONS, AlertCondition, MetricsSpec, validated

LINK = "https://console.example/page/metrics"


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


def test_a_missing_fact_pages_only_its_declared_unmeasured_condition() -> None:
    """Missing data is unknown, never healthy: it pages where the row says so, and never as zero."""
    conditions = declared({
        "stranded": {"metric": "runner.unclaimable_agent_jobs", "above": 0, "unmeasured_action": "Check."},
        "intake-failed": {"metric": "alert_intake.status", "equals": "error"}})
    assert keys(conditions, {}) == ["stranded-unmeasured"]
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


@pytest.mark.parametrize("row", [{"metric": "x", "above": 1, "equals": "y"}, {"metric": "x"},
                                 {"metric": "x", "above": 1, "match": "("}])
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
    spec: MetricsSpec = {"component": "praxis", "page": "s3://bucket/page.json", "link": LINK,
                         "source": "producer"}
    row = {"component_id": "praxis", "alert_conditions": {
        "stalled": {"metric": "stall_minutes", "at_least": 180, "dedup_minutes": 360, "action": "Restore."},
        "budget": {"metric": "budget_used_pct", "each": True, "at_least": 80, "dedup_minutes": 1440,
                   "action": "Slow down."}}}
    store = Store({"s3://bucket/registry/praxis.yaml": yaml.safe_dump(row).encode()})
    sent: list[dict[str, object]] = []

    def publish(message: str, **fields: object) -> None:
        sent.append({"message": message, **fields})
    line: Meter = {"line_usd": 10.0, "spent_usd": 9.0, "period_start": "2026-01-01T00:00:00+00:00"}
    meters = {"line": line, "draft": {}}
    summary = metrics.tick(spec, ledger, store, store.write, publish,
                           registry="s3://bucket/registry/", meters=meters,
                           reports={"intake": {"outcome": "ok", "stale needs_fix": 2}}, now=datetime.now(UTC))
    assert summary["alerts"] == ["producer:budget:line", "producer:stalled"]
    assert [s["dedup_key"] for s in sent] == summary["alerts"] and sent[1]["dedup_window_min"] == 360
    day = ledger.execute("SELECT praxis_claims, praxis_stale_needs_fix, praxis_family "
                         "FROM praxis.sweep_day")[0]
    assert (day["praxis_claims"], day["praxis_stale_needs_fix"]) == (0, 2)
    assert day["praxis_family"]["budget_used_pct"] == {"line": 90.0}
    page = json.loads(store.files["s3://bucket/page.json"])
    assert page["status"] == "error"  # the day's runner record is unmeasured: unknown, never ok
    assert {r["table"] for r in page["rows"]} >= {"day", "alert", "family", "policy-status"}
    assert datetime.fromisoformat(page["generated_utc"]) > datetime.now(UTC) - timedelta(minutes=1)
