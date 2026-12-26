"""The measurement pass: the declared conditions' one evaluator, and one tick over a real ledger."""
from __future__ import annotations

import io
import json
import re
import secrets
import subprocess
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast, get_args

import pytest
from nousergon_lib import github_app
from test_runner_ledger import CHECKS_FAILURE, _must_claim, issue  # pyright: ignore[reportPrivateUsage]
from test_runner_ledger import ledger as ledger

from praxis import history, host, metrics, policy, process
from praxis.adapters import GitAdapters
from praxis.budget import Meter
from praxis.ledger import Ledger
from praxis.process import CommandFailed
from praxis.reasons import AGENT_JOB_FAILED, ReasonCode
from praxis.records import (
    ALERT_CONDITIONS,
    GATE_REASON_CODES,
    METRICS,
    AlertCondition,
    HostConfigSpec,
    MetricsSpec,
    StepFailure,
    default_conditions,
    validated,
)
from praxis.run import chain_error

LINK = "https://console.example/page/metrics"
#: Deployment-shaped values are generated per run, so no fixture reads as a real bucket.
STORE = f"s3://{secrets.token_hex(4)}/"
SPEC: MetricsSpec = {"component": "praxis", "page": f"{STORE}page.json", "link": LINK, "source": "producer"}
MODELS = {"m": {"transport": "cli", "meter": "pace", "visibility": ["public"], "family": "f",
                "draft_argv": ["m"], "review_argv": ["m"]}}


class Alerts:
    """An alert transport (`metrics.Publish`): each page goes to `page`, each clear into `clears`."""

    def __init__(self, page: Callable[..., object] | None = None) -> None:
        self.page = page
        self.clears: list[dict[str, object]] = []

    def publish(self, message: str, **fields: object) -> object:
        return None if self.page is None else self.page(message, **fields)

    def publish_clear(self, message: str, **fields: object) -> object:
        self.clears.append({"message": message, **fields})
        return None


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


@pytest.mark.parametrize(("readings", "expected"), [
    ({"known": 90}, {"budget-80:known", "budget-100-unmeasured:missing"}),
    ({}, {"budget-100-unmeasured:known", "budget-100-unmeasured:missing"}),
])
def test_missing_configured_budget_meters_page_while_known_meters_still_evaluate(
        readings: dict[str, int], expected: set[str]) -> None:
    conditions = declared({
        "budget-80": {"metric": "budget_used_pct", "each": True, "at_least": 80},
        "budget-100": {"metric": "budget_used_pct", "each": True, "at_least": 100,
                       "supersedes": ["budget-80"]}})
    rows = metrics.evaluate(conditions, {"budget_used_pct": readings}, {}, LINK,
                            expected_meters={"known", "missing"})
    assert {row["key"] for row in rows} == expected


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


def test_each_condition_pages_under_its_own_source(ledger: Ledger) -> None:
    """Every condition paged under the one configured source, so the alert sorter saw item stops,
    code faults and budget pages as one class and could not route them apart. Each page now carries
    `<source>:<condition>`, an unmeasured one its `-unmeasured` name, and the dedup key is unchanged."""
    conditions = declared({
        "stall-1h": {"metric": "stall_minutes", "at_least": 60},
        "budget-80": {"metric": "budget_used_pct", "each": True, "at_least": 80},
        "intake-failed": {"metric": "alert_intake.status", "equals": "error"}})
    sent: list[tuple[str, str]] = []

    def publish(message: str, **fields: object) -> None:
        sent.append((str(fields["source"]), str(fields["dedup_key"])))

    found = {"stall_minutes": 61, "budget_used_pct": {"a": 90.0}, "alert_intake.status": 1}
    fired = [{**row, "key": f"{SPEC['source']}:{row['key']}"}
             for row in metrics.evaluate(conditions, found, {}, SPEC["link"])]
    assert metrics.raise_alerts(ledger, SPEC, datetime.now(UTC), fired, Alerts(publish)) == {}
    assert sorted(sent) == [
        ("producer:budget-80", "producer:budget-80:a"),
        ("producer:intake-failed-unmeasured", "producer:intake-failed-unmeasured"),
        ("producer:stall-1h", "producer:stall-1h")]


def test_only_fired_conditions_carry_a_condition_on_the_page(ledger: Ledger) -> None:
    """The alert sorter raises one alert per condition from the page's findings; a finding without
    its condition name folded every one into a single failed check, and a report line carrying one
    (the intake outcome) was listed as an open fault."""
    conditions = declared({"stalled": {"metric": "stall_minutes", "at_least": 0},
                           "parked": {"metric": "needs_fix_24h", "above": -1}})
    store = Store({})

    def publish(message: str, **fields: object) -> None:
        pass
    metrics.tick(SPEC, conditions, ledger, store.write, Alerts(publish), meters={},
                 reports={"intake": {"outcome": "ok", "ready": 0}}, now=datetime.now(UTC))
    findings = json.loads(store.files[SPEC["page"]])["findings"]
    assert {f["condition"] for f in findings if "condition" in f} == {"stalled", "parked"}
    assert [sorted(f) for f in findings if "condition" not in f] == [["detail", "key"]]


class AlertDeliveryError(RuntimeError):
    """The transport's own refusal when every delivery surface failed (`krepis.alerts`)."""


def test_a_refused_page_names_the_transport_error_and_every_other_page_and_the_console_still_go(
        ledger: Ledger) -> None:
    """2026-12-24: once pages carried their alert class, the transport raised its own error class on
    every tick. It is not a class `failure_summary` knows, so the step logged only "unclassified
    child failure", and the raise left the later pages unsent and the console page unwritten. Each
    page is now attempted, the page record is written, and the step fails naming the class."""
    conditions = declared({"stalled": {"metric": "stall_minutes", "at_least": 0},
                           "parked": {"metric": "needs_fix_24h", "above": -1}})
    store, sent = Store({}), list[str]()

    def publish(message: str, **fields: object) -> None:
        sent.append(str(fields["alert_class"]))
        if fields["alert_class"] == "parked":
            raise AlertDeliveryError("NOUSERGON_ALERT_TOTAL_DELIVERY_FAILURE")
    with pytest.raises(RuntimeError) as raised:
        metrics.tick(SPEC, conditions, ledger, store.write, Alerts(publish), meters={},
                     reports={"intake": {"outcome": "ok", "ready": 0}}, now=datetime.now(UTC))
    assert sorted(sent) == ["parked", "stalled"] and SPEC["page"] in store.files
    summary = process.failure_summary(raised.value)
    assert summary == ("RuntimeError: alert transport refused 1 of 2 pages "
                       "(test_metrics.AlertDeliveryError): producer:parked")
    assert host.failure_report(AlertDeliveryError("x")) == {"error": "test_metrics.AlertDeliveryError"}


def test_the_published_history_misses_a_decision_or_carries_a_token(ledger: Ledger) -> None:
    """A reader without the database replays Praxis's decisions from this file, so an item or a step that
    is not in it would never be compared; a claim's token has no business outside the database."""
    history._WRITTEN.clear()  # pyright: ignore[reportPrivateUsage]
    for number in (1, 2):
        ledger.admit(issue(number))
    claim = _must_claim(ledger, item="example/project#1")
    ledger.advance(claim, "drafted", head="a" * 40, evidence={"receipt": "secret"})
    ledger.advance(claim, "needs_fix", reason=f"spec_blocked: branch {claim.token}",
                   evidence={"verdict": "fail"})
    ledger.record_evidence("example/project", 2, {"run_id": "r1"})
    store, now = Store({}), datetime.now(UTC)
    spec: MetricsSpec = {**SPEC, "history": f"{STORE}history.jsonl"}
    writes: list[str] = []

    def write(url: str, body: bytes) -> None:
        writes.append(url)
        store.write(url, body)

    def publish(message: str, **fields: object) -> None:
        pass
    for _ in range(2):
        metrics.tick(spec, {}, ledger, write, Alerts(publish), meters={}, reports={}, now=now)
    assert writes.count(f"{STORE}history.jsonl") == 1
    text = store.files[f"{STORE}history.jsonl"].decode()
    assert claim.token and claim.token not in text and "secret" not in text
    rows = [json.loads(line) for line in text.split("\n") if line]
    stored = [ledger.get("example/project", n)["history"] for n in (1, 2)]
    decided = [[(h.get("stage"), h["at"]) for h in steps] for steps in stored]
    assert [[(h.get("stage"), h["at"]) for h in row["history"]] for row in rows] == decided
    assert [row["issue"] for row in rows] == [1, 2]
    last = rows[0]["history"][-1]
    assert (last["reason_code"], last["verdict"]) == ("spec_blocked", "fail")


def test_a_history_that_cannot_be_written_shows_nowhere(ledger: Ledger) -> None:
    """2026-12-24: the file was never written, and only the host's log said that the step failed. A former
    tracker's text in place of an object must not stop the file, and a refused write is named on the page."""
    history._WRITTEN.clear()  # pyright: ignore[reportPrivateUsage]
    ledger.admit(issue(1))
    moved = '["moved", {"stage": "ready", "evidence": "a link"}]'
    ledger.execute("UPDATE praxis.issue_ledger SET history=%s::jsonb", (moved,))
    store, now = Store({}), datetime.now(UTC)
    spec: MetricsSpec = {**SPEC, "history": f"{STORE}history.jsonl"}

    def refuse(url: str, body: bytes) -> None:
        if url.endswith("history.jsonl"):
            raise PermissionError("no detail of the store on the page")
        store.write(url, body)

    publish = Alerts()
    with pytest.raises(PermissionError):
        metrics.tick(spec, {}, ledger, refuse, publish, meters={}, reports={}, now=now)
    findings = json.loads(store.files[SPEC["page"]])["findings"]
    assert [f["detail"] for f in findings if f["condition"] == "history"] == [
        "the history file was not written: PermissionError"]
    metrics.tick(spec, {}, ledger, store.write, publish, meters={}, reports={}, now=now)
    assert json.loads(store.files[f"{STORE}history.jsonl"])["history"] == [{}, {"stage": "ready"}]


def test_the_needs_fix_count_is_one_per_item_at_needs_fix(ledger: Ledger) -> None:
    """2026-12-23: the spec_blocked count read 6 with two such items at needs_fix: it counted each
    failed run, so an item that failed three times counted three. It counts the items at needs_fix
    now that reached it in 24 hours, the rows its alert names."""
    ledger.execute(metrics.SCHEMA)
    for number in (1, 2):
        ledger.admit(issue(number))
        claim = _must_claim(ledger, item=f"example/project#{number}")
        ledger.advance(claim, "needs_fix", reason="spec_blocked: the producer contract is missing")
    ledger.execute("""INSERT INTO praxis.runs (run_id,key,kind,name,lane,repo,issue,doing,started_at,
        last_seen,source,updated_at,outcome,reason,ended_at) SELECT 'extra-'||n,'k','issue','n','codex',
        'example/project',1,'needs_fix',now(),now(),'praxis-codex',now(),'needs_fix',
        'spec_blocked: the producer contract is missing',now() FROM generate_series(1,4) n""")
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["needs_fix_24h"] == {"spec_blocked": 2}


def test_a_pull_request_settled_with_checks_red_on_its_base_pages_its_target_repository(
        ledger: Ledger) -> None:
    """An uncounted base_checks_red settle leaves needs_fix at once, so `needs_fix_24h` never sees
    it: the runs carry it, and the packaged condition pages per target repository (not the tracker
    key the run is recorded under) and names the red checks, so a person fixes that base."""
    ledger.execute(metrics.SCHEMA)
    ledger.admit(replace(issue(1), repo="tracker", target_repo="example/app"))
    claim = ledger.claim(60, tracker_key="tracker")
    assert claim is not None
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=7,
                         receipt={"repo": "example/app", "url": "https://github.example/pull/7"})
    answer = {"state": "base_red", "reason": "required checks red outside the change at base c: lint"}
    assert ledger.settle_merges(lambda _receipt: answer)["base_red"] == 1
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["base_checks_red_24h"] == {"example/app": 1}
    assert "example/app: base_checks_red: required checks red outside the change at base c: lint" in (
        detail["base_checks_red_24h"])
    conditions = {"praxis-base-checks-red": default_conditions()["praxis-base-checks-red"]}
    assert keys(conditions, found) == ["praxis-base-checks-red:example/app"]


def test_a_stale_billing_reading_is_unmeasured_not_spent(ledger: Ledger) -> None:
    """Codex on PR 200: a bill retained after its collector stopped read as current on the page, so
    every lane could read spent on a stale figure that admission already refuses. The page judges a
    dollar meter's freshness by admission's own rule, so a stale one is unknown and
    `praxis-all-lanes-spent` reports unmeasured."""
    ledger.execute(metrics.SCHEMA)
    now = datetime.now(UTC)
    stale: Meter = {"line_usd": 10.0, "spent_usd": 10.0, "max_age_seconds": 3600,
                    "period_start": (now - timedelta(days=1)).isoformat(),
                    "period_end": (now + timedelta(days=9)).isoformat(),
                    "observed_at": (now - timedelta(hours=2)).isoformat()}
    found, _ = metrics.facts(ledger, now, {"bill": stale}, {})
    assert found["budget_used_pct"] == {} and found["budget_least_used_pct"] is None
    conditions = {"praxis-all-lanes-spent": default_conditions()["praxis-all-lanes-spent"]}
    assert keys(conditions, found) == ["praxis-all-lanes-spent-unmeasured"]
    fresh, _ = metrics.facts(ledger, now, {"bill": {**stale, "observed_at": now.isoformat()}}, {})
    assert keys(conditions, fresh) == ["praxis-all-lanes-spent"]


def test_an_unmeasured_budget_page_names_each_unknown_meter_and_why(ledger: Ledger) -> None:
    """2026-12-24: `praxis-all-lanes-spent` read unmeasured with every meter file fresh, and its page
    said only that the metric was unmeasured, so nobody could tell which meter or why. The page now
    names each unknown meter and its cause."""
    ledger.execute(metrics.SCHEMA)
    now = datetime.now(UTC)
    stale: Meter = {"line_usd": 10.0, "spent_usd": 1.0, "max_age_seconds": 3600,
                    "period_start": (now - timedelta(days=1)).isoformat(),
                    "period_end": (now + timedelta(days=9)).isoformat(),
                    "observed_at": (now - timedelta(hours=2)).isoformat()}
    found, detail = metrics.facts(ledger, now, {"bill": stale, "review": {}, "draft": {"usage_percent": 4}},
                                  {}, expected_meters={"bill", "review", "draft", "absent"})
    assert detail["budget_least_used_pct"] == (
        f"Unknown meters: absent: no reading; bill: reading stale or malformed (observed "
        f"{stale['observed_at']}); review: no reading.")
    conditions = {"praxis-all-lanes-spent": default_conditions()["praxis-all-lanes-spent"]}
    [row] = metrics.evaluate(conditions, found, detail, LINK)
    assert detail["budget_least_used_pct"] in row["message"]


def test_working_items_with_no_live_worker_fire_a_condition(ledger: Ledger) -> None:
    """2026-12-24: seven items were left claimed by slots a deploy's stop killed, and nothing paged
    until each lease would have expired hours later. A working item whose holding process is gone
    is a fact the pass measures, and the packaged `claim-without-worker` condition pages it naming
    the item; a claim whose process runs is not counted."""
    from praxis.process import process_identity
    ledger.execute(metrics.SCHEMA)
    machine = process_identity().split(":")[0]
    assert machine, "this test needs a readable machine and boot id"
    for number in (1, 2):
        ledger.admit(issue(number))
    ledger.claim(8460, item="example/project#1", worker=f"{machine}:an-earlier-boot:4242:1")
    ledger.claim(8460, item="example/project#2")
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["claims_without_worker"] == 1
    assert detail["claims_without_worker"] == "example/project#1 (claimed)."
    conditions = {"claim-without-worker": default_conditions()["claim-without-worker"]}
    assert keys(conditions, found) == ["claim-without-worker"]
    assert keys(conditions, {**found, "claims_without_worker": 0}) == []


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


def test_packaged_alert_conditions_cannot_reference_retired_names() -> None:
    # The package loader validates the condition keys and metrics against the closed schema and registry.
    reasons: set[str] = set(get_args(ReasonCode))
    credential_prefix = "credential_"
    credentials = {code for code in reasons if code.startswith(credential_prefix)}
    code_names = {
        "chain_24h": set(GATE_REASON_CODES) | credentials,
        "needs_fix_24h": reasons | {metrics.PROPOSAL_REVIEW_REFUSED},
    }
    chain_patterns = {str(CommandFailed("python", 1, "ValueError"))}
    if credentials:
        chain_patterns.add(f"^{credential_prefix}")
    for name, condition in default_conditions().items():
        metric, match = condition["metric"], condition.get("match")
        if match and metric in code_names and (metric != "chain_24h" or match not in chain_patterns):
            # Inspect every identifier, including alternatives in a regex that can still fire.
            unknown = set(re.findall(r"[\w-]+", match)) - code_names[metric]
            assert not unknown, f"{name} references unknown {metric} codes: {sorted(unknown)}"
        for action in (condition["action"], condition.get("unmeasured_action", "")):
            unknown = set(re.findall(r"<([^<>]+)>", action)) - HostConfigSpec.__annotations__.keys()
            assert not unknown, f"{name} references unknown host config keys: {sorted(unknown)}"


class Store:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    def read(self, url: str) -> bytes:
        return self.files[url]

    def write(self, url: str, body: bytes) -> None:
        self.files[url] = body


def test_a_ledger_that_does_not_balance_is_counted_and_named(ledger: Ledger) -> None:
    now = datetime.now(UTC)
    ledger.execute(metrics.SCHEMA)
    for n in (1, 2, 4):
        ledger.admit(issue(n))
    adopted = replace(issue(3), adopt={"pull": 3, "branch": "work/example", "head": "a" * 40,
                                     "author_family": "writer"})
    ledger.admit(adopted)
    for ready in (1, 0):
        claim = ledger.claim(60, item="example/project#3", adopt_reviewers={"public": ["reader"]},
                             author_families=("writer",))
        assert claim is not None
        ledger.advance(claim, "needs_fix", reason=CHECKS_FAILURE, reason_code="checks_red")
        end = datetime.now(UTC) + timedelta(seconds=1)
        outcome = ledger.requeue_outcomes([(adopted.repo, adopted.issue)], reason="retry", now=end,
                                          before=end, environment="test")
        assert outcome.ready == ready
    assert ledger.get(adopted.repo, adopted.issue)["history"][-1]["stage"] == "adopt_stopped"
    ledger.advance(_must_claim(ledger, item="example/project#1"), "needs_fix", reason=CHECKS_FAILURE)
    before = now - timedelta(days=2)
    ledger.execute("UPDATE praxis.issue_ledger SET updated_at=%s WHERE issue=1", (before,))
    assert ledger.withdraw({("example/project", 1): "Not ready"}, environment="test", now=now) == 1
    assert ledger.admit(issue(1)) == "readmitted"
    ledger.execute("UPDATE praxis.issue_ledger SET engine='other', history='[]' WHERE issue=4")
    found, detail = metrics.facts(ledger, now, {}, {})
    assert found["ledger_unbalanced"] == found["ledger_items_lost"] == 0
    assert found["ledger_items"] == 3
    assert "ledger_unbalanced" not in detail

    ledger.execute("UPDATE praxis.issue_ledger SET stage='withdrawn' WHERE issue=2")
    found, detail = metrics.facts(ledger, now, {}, {})
    assert found["ledger_unbalanced"] == 1
    assert "example/project#2: row withdrawn, history ready" in detail["ledger_unbalanced"]

    # The last history entry with a stage wins, even if a later entry is only a note.
    ledger.execute("UPDATE praxis.issue_ledger SET history='[{\"note\":\"test\"}]' WHERE issue=3")
    ledger.execute("UPDATE praxis.issue_ledger SET history=history || '[{\"note\":\"test\"}]' WHERE issue=2")
    day = ledger.calendar.day(now)
    for offset, count in ((2, 5), (1, None), (0, 8)):
        earlier = day - timedelta(days=offset)
        ledger.execute("""INSERT INTO praxis.sweep_day
            (day, day_start, status, written_at, praxis_ledger_items) VALUES (%s, %s, 'open', now(), %s)""",
            (earlier, ledger.calendar.bounds(earlier)[0], count))
    found, detail = metrics.facts(ledger, now, {}, {})
    assert found["ledger_unbalanced"] == 2
    assert found["ledger_items_lost"] == 2
    assert "example/project#3: row needs_fix, no history stage" in detail["ledger_unbalanced"]
    conditions = {name: rule for name, rule in default_conditions().items()
                  if name in {"ledger-unbalanced", "ledger-items-lost"}}
    assert set(keys(conditions, found)) == {"ledger-unbalanced", "ledger-items-lost"}

    ledger.execute("UPDATE praxis.sweep_day SET praxis_ledger_items=2 WHERE day<%s", (day,))
    found, _ = metrics.facts(ledger, now, {}, {})
    assert found["ledger_items_lost"] == 0
    metrics.record(ledger, now, found)
    assert ledger.execute("SELECT praxis_ledger_items FROM praxis.sweep_day WHERE day=%s", (day,)) == [
        {"praxis_ledger_items": 3}]


def test_files_busy_names_each_waiting_item_its_blocker_and_the_blockers_age(ledger: Ledger) -> None:
    """A ready item held back by an overlapping one in flight (`Ledger.claim`) is not a wait nobody
    can see: its hold names its blocker, the blocker's stage and the shared paths (`hold_busy`), the
    pass counts it and its age, and a blocker that leaves releases it."""
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue(1, files=["tests/test_store.py"], priority=1))
    ledger.admit(issue(2, files=["tests/test_store.py", "src/other.py"], priority=2))
    claim = _must_claim(ledger)
    assert ledger.hold_busy() == 1
    hold = ledger.get("example/project", 2)["hold"]
    assert {k: hold[k] for k in ("code", "blocker", "stage", "paths")} == {
        "code": "files_busy", "blocker": "example/project#1", "stage": "claimed",
        "paths": ["tests/test_store.py"]}
    assert ledger.hold_busy() == 1 and ledger.get("example/project", 2)["hold"]["since"] == hold["since"]
    found, detail = metrics.facts(ledger, datetime.now(UTC) + timedelta(minutes=3), {}, {})
    assert found["files_busy"] == 1 and found["files_busy_oldest_minutes"] == 3
    assert detail["files_busy"] == ("example/project#2 waits on example/project#1 (claimed, "
                                    "tests/test_store.py) for 3 min.")
    ledger.unclaim(claim, reason="released")
    assert ledger.hold_busy() == 0 and ledger.get("example/project", 2)["hold"] == {}


def test_a_former_trackers_open_pull_request_neither_holds_files_nor_is_in_flight(ledger: Ledger) -> None:
    """Every count leaves out a row admitted under a former tracker, but the busy-file rule did not: one
    left in flight by an old pull request held each ready item over its files behind a row that nothing
    moves, while the queue read as empty."""
    old = replace(issue(1, files=[], priority=1), repo="former", target_repo="example/project")
    ledger.admit(old)
    ledger.advance(_must_claim(ledger), "drafted", head="a" * 40)
    ledger.admit(replace(issue(2, files=["src/new.py"], priority=2), repo="tracker",
                         target_repo="example/project"))
    assert ledger.in_flight("former")["working"] == 1 and ledger.in_flight("tracker")["working"] == 0
    assert ledger.hold_busy() == 0
    claim = ledger.claim(60, tracker_key="tracker")
    assert claim is not None and claim.issue == 2


def test_an_item_whose_only_overlap_is_a_required_base_file_is_claimed(ledger: Ledger) -> None:
    """A read-only base file (`Issue.inputs`) is never written, so an item in flight that writes it
    does not block an item that only reads it, nor the other way round."""
    ledger.admit(issue(1, files=["src/base.py"], priority=1))
    ledger.admit(replace(issue(2, files=["src/new.py"], priority=2), inputs=["src/base.py"]))
    assert {_must_claim(ledger).issue, _must_claim(ledger).issue} == {1, 2}
    assert ledger.hold_busy() == 0


def at(ledger: Ledger, number: int, ago: timedelta) -> None:
    """Move every history entry and time of item `number` back by `ago`."""
    ledger.execute("""UPDATE praxis.issue_ledger SET since=since-%s, done_at=done_at-%s,
        history=(SELECT jsonb_agg(jsonb_set(h,'{at}',to_jsonb((h->>'at')::timestamptz-%s)) ORDER BY i)
                 FROM jsonb_array_elements(history) WITH ORDINALITY x(h, i)) WHERE issue=%s""",
                   (ago, ago, ago, number))


def land(ledger: Ledger, number: int) -> None:
    claim = _must_claim(ledger, item=f"example/project#{number}")
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.advance(claim, "landed", head=head)


def a_day_later(ledger: Ledger) -> tuple[dict[str, object], dict[str, str]]:
    """The facts one day on, so today's stage changes are the previous complete sweep day's, under
    the packaged daily floor."""
    return metrics.facts(ledger, datetime.now(UTC) + timedelta(days=1), {}, {},
                         tracker_key="example/project",
                         daily_floor=metrics.daily_floor(default_conditions()))


def test_a_sweep_day_with_fewer_than_ten_completed_items_pages_below_daily_floor(ledger: Ledger) -> None:
    """2026-12-24: the health measure is at least ten items completed (landed or found done) per
    sweep day, not a full queue. Three landed and one failed attempt page `praxis-below-daily-floor`
    the next day, the page naming short supply as the cause."""
    ledger.execute(metrics.SCHEMA)
    for number in range(1, 5):
        ledger.admit(issue(number))
    for number in (1, 2, 3):
        land(ledger, number)
    ledger.advance(_must_claim(ledger, item="example/project#4"), "needs_fix",
                   reason="spec_blocked: the producer contract is missing")
    found, detail = a_day_later(ledger)
    assert found["completed_prev_day"] == 3
    assert detail["completed_prev_day"] == "supply: only 4 admissible issues that day."
    assert "praxis-below-daily-floor" in keys(default_conditions(), found)
    today, _ = metrics.facts(ledger, datetime.now(UTC), {}, {}, tracker_key="example/project")
    assert today["completed_prev_day"] == 0  # today's completions are not yet a complete day


def test_ten_completed_items_in_a_sweep_day_meet_the_daily_floor(ledger: Ledger) -> None:
    ledger.execute(metrics.SCHEMA)
    for number in range(1, 11):
        ledger.admit(issue(number))
        land(ledger, number)
    found, _ = a_day_later(ledger)
    assert found["completed_prev_day"] == 10
    assert "praxis-below-daily-floor" not in keys(default_conditions(), found)


def test_a_short_day_with_ample_supply_names_the_largest_failure_reason(ledger: Ledger) -> None:
    """With at least the floor admissible, the shortfall's cause is the day's failed attempts, by
    their largest reason class (`needs_fix_key`), not supply."""
    ledger.execute(metrics.SCHEMA)
    for number in range(1, 13):
        ledger.admit(issue(number))
    for number in (1, 2):
        land(ledger, number)
    for number, reason in ((3, "spec_blocked: a"), (4, "spec_blocked: b"), (5, "spec_blocked: c"),
                           (6, "review_rounds_exhausted: three rounds refused")):
        ledger.advance(_must_claim(ledger, item=f"example/project#{number}"), "needs_fix", reason=reason)
    found, detail = a_day_later(ledger)
    assert found["completed_prev_day"] == 2
    assert detail["completed_prev_day"].startswith("failures: 4 needs_fix, largest reason spec_blocked (3)")
    assert "praxis-below-daily-floor" in keys(default_conditions(), found)


def test_stalled_means_work_waits_and_nothing_landed(ledger: Ledger) -> None:
    """Stalled is only work waiting (ready or in flight) with no landing for 3 h, counted from the
    later of the newest landing and the start of this stretch of waiting work."""
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue(1))
    land(ledger, 1)
    at(ledger, 1, timedelta(hours=5))
    ledger.admit(issue(2))
    _must_claim(ledger, item="example/project#2")
    at(ledger, 2, timedelta(hours=4))
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {}, tracker_key="example/project")
    assert 239 <= cast(int, found["stall_minutes"]) <= 241
    assert detail["stall_minutes"].startswith("0 ready, 1 in flight")
    assert "praxis-stalled" in keys(default_conditions(), found)


@pytest.mark.parametrize("receipt", [
    {"repo": "example/project", "auto_merge": True, "red_lines": [2]},
    {"repo": "example/project", "auto_merge": False, "red_lines": []},
    {"repo": "example/project", "auto_merge": True}])
def test_items_held_for_a_person_do_not_count_as_a_stall(ledger: Ledger, receipt: dict[str, object]) -> None:
    """Praxis cannot move a pull request it holds for a person (a red line, none recorded, or a landing
    that did not ask to merge: not `policy.hands_merge`), so one waiting alone at
    pending_merge is no stall: the stall's queue leaves it out, now and in the rebuilt timeline, and
    its detail names the held count. A ready item restores the stall clock."""
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue(1))
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=1, receipt=receipt)
    at(ledger, 1, timedelta(hours=5))
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {}, tracker_key="example/project")
    assert found["stall_minutes"] == 0 and found["waiting_for_person"] == 1
    assert detail["stall_minutes"].startswith("0 ready, 0 in flight, 1 held for a person;")
    assert "praxis-stalled" not in keys(default_conditions(), found)
    ledger.admit(issue(2))
    at(ledger, 2, timedelta(hours=4))
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {}, tracker_key="example/project")
    assert 239 <= cast(int, found["stall_minutes"]) <= 241
    assert detail["stall_minutes"].startswith("1 ready, 0 in flight, 1 held for a person;")
    assert "praxis-stalled" in keys(default_conditions(), found)


def test_the_person_wait_detail_does_not_call_an_unarmed_landing_a_red_line(ledger: Ledger) -> None:
    """An own landing that did not ask to merge is held for a person (`HELD_FOR_PERSON`), but no
    red line is involved; the detail named every held pull request a red line."""
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue(1))
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=1, receipt={"auto_merge": False, "red_lines": []})
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {}, tracker_key="example/project")
    assert found["waiting_for_person"] == 1
    assert detail["waiting_for_person"].startswith("Pull requests held for a person: ")
    assert "Red-line" not in detail["waiting_for_person"]


@pytest.mark.parametrize("receipt", [
    {"auto_merge": True, "red_lines": []},
    {"auto_merge": True, "red_lines": [1]},
    {"auto_merge": True},
    {"auto_merge": True, "red_lines": "not-a-list"},
    {"auto_merge": False, "red_lines": []},
    {"auto_merge": False, "red_lines": [1]},
    {"auto_merge": False},
    {"auto_merge": False, "red_lines": "not-a-list"},
    {"red_lines": []},
    {"red_lines": [1]},
    {},
    {"red_lines": "not-a-list"},
])
def test_the_sql_person_hold_agrees_with_hands_merge_for_every_receipt_shape(
        ledger: Ledger, receipt: dict[str, object]) -> None:
    """The person hold is written twice, in Python as `policy.hands_merge` and in SQL as
    `metrics.HELD_FOR_PERSON`. Every receipt shape agrees, so the stall alarm and the person-wait
    count cannot silently disagree with what the state step does."""
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue(1))
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    stored = {"repo": "example/project", **receipt}
    ledger.pending_merge(claim, head=head, pull=1, receipt=stored)
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["waiting_for_person"] == (0 if policy.hands_merge(stored) else 1)


def test_success_rate_counts_the_last_twenty_finished_items(ledger: Ledger) -> None:
    """The daily record carries the success rates over the newest finished items: of 21 landed and
    one stopped, only the newest 20 count; one redrafted after needs_fix is landed but not first
    attempt; and an item stopped with no retry left counts as finished, not landed."""
    ledger.execute(metrics.SCHEMA)
    for number in range(1, 22):
        ledger.admit(issue(number))
        land(ledger, number)
    at(ledger, 1, timedelta(days=1))  # the oldest: out of the window
    ledger.execute("""UPDATE praxis.issue_ledger SET history=history || '[{"stage": "needs_fix"}]'::jsonb
        WHERE issue=20""")
    ledger.admit(issue(22))
    claim = _must_claim(ledger, item="example/project#22")
    ledger.advance(claim, "needs_fix", reason="review_rounds_exhausted: three rounds refused")
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["success"] == {"finished": 20, "landed": 19, "first_attempt": 18,
                                "final_pct": 95.0, "first_attempt_pct": 90.0}
    metrics.record(ledger, datetime.now(UTC), found)
    day = ledger.execute("""SELECT praxis_last20_finished, praxis_last20_first_attempt_pct
        FROM praxis.sweep_day""")[0]
    assert (day["praxis_last20_finished"], day["praxis_last20_first_attempt_pct"]) == (20, 90.0)


@pytest.mark.parametrize(("receipt", "armed"), [
    ({"auto_merge": True, "red_lines": []}, True), ({"auto_merge": False, "red_lines": []}, False),
    ({"auto_merge": True, "red_lines": [1]}, False), ({"auto_merge": True}, False)])
def test_an_armed_pull_request_stuck_at_pending_merge_pages_after_six_hours(
        ledger: Ledger, receipt: dict[str, Any], armed: bool) -> None:
    """2026-12-22: an own pull request handed to auto-merge sat at pending_merge for over five hours
    behind its base and nothing paged: the only pending-merge alarm waits three days, sized for
    red lines that wait on a person. The armed age is its own signal, paged at six hours."""
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue(1))
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=7, receipt={"repo": "example/project", **receipt})
    found, detail = metrics.facts(ledger, datetime.now(UTC) + timedelta(hours=6), {}, {})
    assert 359 <= cast(int, found["pending_merge_oldest_minutes"]) <= 361
    paged = keys(default_conditions(), found)
    if armed:
        assert 359 <= cast(int, found["pending_merge_armed_oldest_minutes"]) <= 361
        assert detail["pending_merge_armed_oldest_minutes"].startswith("Oldest example/project#1, since")
        assert "pending-merge-armed-stuck" in paged
    else:
        assert found["pending_merge_armed_oldest_minutes"] == 0 and "pending-merge-armed-stuck" not in paged


def test_red_line_pull_requests_left_for_a_person_are_counted_with_the_oldest_age_in_hours(
        ledger: Ledger) -> None:
    """2026-12-24: a red-line pull request Praxis left for a person waited with nothing telling anyone.
    The pass counts those at pending_merge (a red line found, or none recorded: unclassified) with the
    oldest one's age in hours, and the sweep day keeps both; one handed to auto-merge is not counted."""
    ledger.execute(metrics.SCHEMA)
    head = "a" * 40
    receipts: list[dict[str, Any]] = [{"red_lines": [2]}, {}, {"auto_merge": True, "red_lines": []}]
    for number, receipt in enumerate(receipts, 1):
        ledger.admit(issue(number))
        claim = _must_claim(ledger)
        ledger.advance(claim, "drafted", head=head)
        ledger.advance(claim, "reviewed", head=head)
        ledger.pending_merge(claim, head=head, pull=number, receipt={"repo": "example/project", **receipt})
    now = datetime.now(UTC) + timedelta(hours=5)
    found, detail = metrics.facts(ledger, now, {}, {})
    assert found["waiting_for_person"] == 2
    assert 4.9 <= cast(float, found["waiting_for_person_oldest_hours"]) <= 5.1
    assert detail["waiting_for_person"].startswith(
        "Pull requests held for a person: example/project#1, example/project#2; "
        "oldest example/project#1")
    metrics.record(ledger, now, found)
    day = ledger.execute("SELECT praxis_waiting_for_person, praxis_waiting_for_person_oldest_h "
                         "FROM praxis.sweep_day")[0]
    assert day["praxis_waiting_for_person"] == 2 and 4.9 <= day["praxis_waiting_for_person_oldest_h"] <= 5.1
    ledger.execute("UPDATE praxis.issue_ledger SET stage='landed' WHERE issue IN (1, 2)")
    found, _ = metrics.facts(ledger, now, {}, {})
    assert found["waiting_for_person"] == 0 and found["waiting_for_person_oldest_hours"] == 0.0


def test_a_hold_github_did_not_confirm_pages_at_once(ledger: Ledger) -> None:
    """Codex on #181: a red line GitHub may still merge on its own must page, not wait out the
    three-day pending-merge alarm. A state pass whose hold GitHub did not confirm
    (`github.HoldUnconfirmed`) keeps the item waiting with that reason; the next tick pages
    `merge-hold-unconfirmed` naming it, and a confirmed hold clears it."""
    from praxis.github import HoldUnconfirmed
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue(1))
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=7, receipt={"repo": "example/project", "red_lines": [1]})

    def unconfirmed(_: dict[str, Any]) -> dict[str, Any]:
        raise HoldUnconfirmed("GitHub did not remove the pull request from its merge queue")
    ledger.settle_merges(unconfirmed)
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["merge_hold_unconfirmed"] == 1 and detail["merge_hold_unconfirmed"] == "example/project#1."
    assert "merge-hold-unconfirmed" in keys(default_conditions(), found)
    ledger.execute("UPDATE praxis.issue_ledger SET receipt=receipt-'inspected'")
    ledger.settle_merges(lambda _: {"state": "open"})
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["merge_hold_unconfirmed"] == 0


@pytest.mark.reason("unapproved_merge")
@pytest.mark.parametrize("path", ["merged_while_held", "merged_after_unconfirmed_hold"])
def test_a_held_pull_request_github_merged_is_parked_and_paged_never_landed(
        ledger: Ledger, path: str) -> None:
    """Codex on #181: a red line Praxis's own identity merged while Praxis was holding it, or after a
    hold GitHub never confirmed (`github.held_merged`), landed with no person's approval. It is
    never reported held or landed: the item is parked `unapproved_merge` for a person and
    `unapproved-merge` pages naming it."""
    from praxis.github import HoldUnconfirmed
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue(1))
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=7, receipt={"repo": "example/project", "red_lines": [1],
                                                             "url": "https://example.test/pull/7"})
    if path == "merged_while_held":
        ledger.settle_merges(lambda _: {"state": "unapproved_merge"})
    else:
        def unconfirmed(_: dict[str, Any]) -> dict[str, Any]:
            raise HoldUnconfirmed("GitHub did not remove the pull request from its merge queue")
        ledger.settle_merges(unconfirmed)
        ledger.execute("UPDATE praxis.issue_ledger SET receipt=receipt-'inspected'")
        ledger.settle_merges(lambda _: {"state": "unapproved_merge"})
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix" and row["reason"].startswith("unapproved_merge: ")
    assert row["history"][-1]["reason_code"] == "unapproved_merge"
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["unapproved_merges"] == 1 and detail["unapproved_merges"] == "example/project#1."
    assert "unapproved-merge" in keys(default_conditions(), found)


def test_a_held_pull_request_a_person_merged_lands_with_their_login_and_never_pages(ledger: Ledger) -> None:
    """Codex on #181 at 71272f41: after a hold GitHub never confirmed, the ledger called any merge
    unapproved without reading who merged it, so a red line Brian approved and queued himself paged
    `unapproved-merge`. The state step reads who (`github.held_merged`): a person's queue entry
    waits with their login, and their merge lands with it; neither pages."""
    from praxis.github import HoldUnconfirmed
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue(1))
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=7, receipt={"repo": "example/project", "red_lines": [1],
                                                             "url": "https://example.test/pull/7"})

    def unconfirmed(_: dict[str, Any]) -> dict[str, Any]:
        raise HoldUnconfirmed("who put the pull request in the merge queue is unreadable")

    def again(answer: dict[str, Any]) -> None:
        ledger.execute("UPDATE praxis.issue_ledger SET receipt=receipt-'inspected'")
        ledger.settle_merges(lambda _: answer)

    ledger.settle_merges(unconfirmed)
    again({"state": "open", "handoff": "a-person",
           "reason": "handed off: a-person handed it to GitHub's merge"})
    row = ledger.get("example/project", 1)
    assert row["stage"] == "pending_merge" and row["reason"].startswith("handed off: a-person")
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["merge_hold_unconfirmed"] == 0 and found["unapproved_merges"] == 0
    ledger.execute("UPDATE praxis.issue_ledger SET receipt=receipt-'inspected'")
    ledger.settle_merges(unconfirmed)
    again({"state": "merged", "merged_by": "a-person", "reason": "merged by a-person"})
    row = ledger.get("example/project", 1)
    assert row["stage"] == "landed" and row["reason"] == "merged by a-person"
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["unapproved_merges"] == 0 and "unapproved-merge" not in keys(default_conditions(), found)


def test_a_failed_pull_request_read_does_not_clear_pending_unread(ledger: Ledger) -> None:
    """Review of bd13177: the read stamp was written before GitHub was asked, so a 503, a rate limit
    or a timeout read as a fresh answer and cleared `pending-unread` while the pull request's state
    was still unknown, again on every failed retry. Only an answered read resets the latency."""
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue(1))
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=7, receipt={"repo": "example/project"})
    ledger.execute("""UPDATE praxis.issue_ledger SET updated_at=now()-interval '46 minutes',
        history=(SELECT jsonb_agg(jsonb_set(h,'{at}',to_jsonb(now()-interval '46 minutes')))
                 FROM jsonb_array_elements(history) h)""")
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert cast(int, found["pending_unread_seconds"]) >= 46 * 60 - 1

    def unavailable(_receipt: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("HTTP 503")

    for _ in range(2):  # every failed retry, not only the first
        ledger.settle_merges(unavailable)
        found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {})
        assert cast(int, found["pending_unread_seconds"]) >= 46 * 60 - 1
    assert ledger.get("example/project", 1)["stage"] == "pending_merge"
    ledger.settle_merges(lambda _receipt: {"state": "open"})
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert cast(int, found["pending_unread_seconds"]) <= 1


def test_the_reaction_latency_is_how_long_a_pending_pull_request_went_unread_and_the_day_keeps_its_worst(
        ledger: Ledger) -> None:
    """2026-12-22: a red check sat unread for 27 minutes and nothing measured it. The pass reports
    the longest any pull request at pending_merge has gone since a claim pass read it (since it
    entered the stage if never), and the sweep day keeps the largest the day's passes saw."""
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue(1))
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=7, receipt={"repo": "example/project"})
    now = datetime.now(UTC)
    found, _ = metrics.facts(ledger, now + timedelta(minutes=27), {}, {})
    assert 1619 <= cast(int, found["pending_unread_seconds"]) <= 1621
    metrics.record(ledger, now, found)
    ledger.settle_merges(lambda _receipt: {"state": "open"})
    found, _ = metrics.facts(ledger, now + timedelta(seconds=90), {}, {})
    assert 89 <= cast(int, found["pending_unread_seconds"]) <= 91
    metrics.record(ledger, now, found)
    day = ledger.execute("SELECT praxis_pending_unread_max_s FROM praxis.sweep_day")[0]
    assert 1619 <= day["praxis_pending_unread_max_s"] <= 1621
    empty, _ = metrics.facts(ledger, now, {}, {})
    assert empty["pending_unread_seconds"] in range(0, 2)


def test_one_tick_writes_the_day_pages_a_stall_and_rewrites_the_console_page(ledger: Ledger) -> None:
    """Work ready for four hours with no landing pages the stall from the ledger alone (no state
    carried between ticks), the sweep day's columns are written, and the page names the alert."""
    assert ledger.admit(issue(1)) == "admitted"
    at(ledger, 1, timedelta(hours=4))
    conditions = declared({
        "stalled": {"metric": "stall_minutes", "at_least": 180},
        "budget": {"metric": "budget_used_pct", "each": True, "at_least": 80, "dedup_minutes": 1440}})
    store, sent = Store({}), list[dict[str, object]]()

    def publish(message: str, **fields: object) -> None:
        sent.append({"message": message, **fields})
    line: Meter = {"line_usd": 10.0, "spent_usd": 9.0, "max_age_seconds": 3600,
                   "period_start": (datetime.now(UTC) - timedelta(days=1)).isoformat(),
                   "period_end": (datetime.now(UTC) + timedelta(days=9)).isoformat(),
                   "observed_at": datetime.now(UTC).isoformat()}
    meters = {"line": line, "draft": {}}
    reports: dict[str, dict[str, object]] = {
        "intake": {"outcome": "ok", "stale needs_fix": 2, "undraftable": {}, "stopped": {}},
        "gate_runs": {"quarantined": 0}, "retention": {"freed_bytes": 10, "state_bytes": 4096,
                                                     "disk_used_percent": 50.0,
                                                     "gate_cache": {"over_bytes": 0}}}
    summary = metrics.tick(SPEC, conditions, ledger, store.write, Alerts(publish), meters=meters,
                           reports=reports, now=datetime.now(UTC))
    assert summary["alerts"] == ["producer:budget:line", "producer:stalled"]
    assert [s["dedup_key"] for s in sent] == summary["alerts"] and sent[1]["dedup_window_min"] == 360
    # 2026-12-24: a page with no class was classified generic, so no registry entry could match it.
    assert [(s["alert_class"], s["source"]) for s in sent] == [
        ("budget", f"{SPEC['source']}:budget"), ("stalled", f"{SPEC['source']}:stalled")]
    day = ledger.execute(
        "SELECT praxis_claims, praxis_stale_needs_fix, praxis_family FROM praxis.sweep_day")[0]
    assert (day["praxis_claims"], day["praxis_stale_needs_fix"]) == (0, 2)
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
    assert unmeasured == {"runner.unclaimable_agent_jobs", "gate_runs_age_minutes", "budget_least_used_pct"}


Pass = tuple[list[str], list[tuple[str, str, str]]]


def passes(ledger: Ledger, conditions: dict[str, AlertCondition],
           readings: Sequence[Mapping[str, Mapping[str, object]]]) -> list[Pass]:
    """One measurement pass per entry of `readings`: each pass's paged keys, and its clears as
    (identity, source, class)."""
    out: list[Pass] = []
    for reports in readings:
        sent: list[dict[str, object]] = []

        def page(message: str, **fields: object) -> None:
            sent.append(fields)  # noqa: B023 - called within its own pass
        alerts = Alerts(page)
        metrics.tick(SPEC, conditions, ledger, Store({}).write, alerts, meters={}, reports=reports,
                     now=datetime.now(UTC))
        clears = [(str(c["identity_key"]), str(c["source"]), str(c["alert_class"])) for c in alerts.clears]
        out.append(([str(f["dedup_key"]) for f in sent], clears))
    return out


def test_a_recovered_condition_is_cleared_once(ledger: Ledger) -> None:
    """A recovered condition sent no clear, so the alert catalog listed it as an open error for a day
    after it stopped. The pass that measures it not firing clears it once, under the page's own key,
    source and class; a later pass sends nothing, and a new episode is cleared again."""
    conditions = declared({"quarantined": {"metric": "gate_runs.quarantined", "at_least": 1},
                           "stopped": {"metric": "intake.undraftable", "each": True, "at_least": 1}})
    firing = {"gate_runs": {"quarantined": 2}, "intake": {"undraftable": {"a": 1, "b": 1}}}
    calm = {"gate_runs": {"quarantined": 0}, "intake": {"undraftable": {"a": 1}}}
    cleared = [("producer:quarantined", "producer:quarantined", "quarantined"),
               ("producer:stopped:b", "producer:stopped", "stopped")]
    assert passes(ledger, conditions, [firing, calm, calm, firing, calm]) == [
        (["producer:quarantined", "producer:stopped:a", "producer:stopped:b"], []),
        (["producer:stopped:a"], cleared),
        (["producer:stopped:a"], []),
        (["producer:quarantined", "producer:stopped:a", "producer:stopped:b"], []),
        (["producer:stopped:a"], cleared)]


def test_a_page_fired_by_a_tick_that_started_before_the_day_boundary_is_cleared_by_a_recovery_after_it(
    ledger: Ledger,
) -> None:
    """Codex review of PR 213: the open keys lived on the sweep day's row, so a tick spanning midnight
    recorded a key on yesterday's row while another page opened today's, and recovery, reading only
    the newest row, never cleared it. Open keys are one table, not keyed by day: a page fired on the
    clock before the boundary is cleared by the pass after it."""
    conditions = declared({"quarantined": {"metric": "gate_runs.quarantined", "at_least": 1},
                           "stopped": {"metric": "intake.undraftable", "each": True, "above": 0}})
    today = datetime.now(UTC)
    before = ledger.calendar.bounds(ledger.calendar.day(today))[0] - timedelta(minutes=1)
    alerts = Alerts()
    metrics.raise_alerts(ledger, SPEC, today, [metrics.page("stopped", "a", conditions["stopped"], LINK,
                                                            "stopped.", "Act.")
                                               | {"key": "producer:stopped:a"}], alerts)
    metrics.tick(SPEC, conditions, ledger, Store({}).write, alerts, meters={},
                 reports={"gate_runs": {"quarantined": 1}, "intake": {"undraftable": {"a": 1}}}, now=before)
    metrics.tick(SPEC, conditions, ledger, Store({}).write, alerts, meters={},
                 reports={"gate_runs": {"quarantined": 0}, "intake": {"undraftable": {}}}, now=today)
    assert sorted(str(c["identity_key"]) for c in alerts.clears) == [
        "producer:quarantined", "producer:stopped:a"]
    assert ledger.execute("SELECT key FROM praxis.alerts_open") == []


def test_a_clear_the_transport_refuses_stays_open_and_the_next_pass_sends_it(ledger: Ledger) -> None:
    """A clear the transport refuses rolls back its claim, so the key stays open and the step fails;
    the next pass sends it."""
    conditions = declared({"quarantined": {"metric": "gate_runs.quarantined", "at_least": 1}})
    refusing = [True]

    class Flaky(Alerts):
        def publish_clear(self, message: str, **fields: object) -> object:
            if refusing:
                refusing.pop()
                raise ConnectionError("alert transport down")
            return super().publish_clear(message, **fields)
    alerts = Flaky()
    for quarantined in (1, 0):
        try:
            metrics.tick(SPEC, conditions, ledger, Store({}).write, alerts, meters={},
                         reports={"gate_runs": {"quarantined": quarantined}}, now=datetime.now(UTC))
        except ConnectionError:
            assert quarantined == 0
    assert alerts.clears == [] and ledger.execute("SELECT key FROM praxis.alerts_open") == [
        {"key": "producer:quarantined"}]
    metrics.tick(SPEC, conditions, ledger, Store({}).write, alerts, meters={},
                 reports={"gate_runs": {"quarantined": 0}}, now=datetime.now(UTC))
    assert [c["identity_key"] for c in alerts.clears] == ["producer:quarantined"]
    assert ledger.execute("SELECT key FROM praxis.alerts_open") == []


def test_a_pass_killed_before_its_clear_is_sent_leaves_the_key_for_the_next_pass(ledger: Ledger) -> None:
    """Codex review of PR 213: the open key was deleted before its clear was sent, so a process killed
    between the two lost the clear for good. The row is held locked while the clear is sent and is
    deleted only once the transport accepted it; a kill rolls back and the next pass clears it."""
    conditions = declared({"quarantined": {"metric": "gate_runs.quarantined", "at_least": 1}})

    class Killed(BaseException):
        pass

    class Dying(Alerts):
        def publish_clear(self, message: str, **fields: object) -> object:
            raise Killed

    metrics.tick(SPEC, conditions, ledger, Store({}).write, Alerts(), meters={},
                 reports={"gate_runs": {"quarantined": 1}}, now=datetime.now(UTC))
    with pytest.raises(Killed):
        metrics.tick(SPEC, conditions, ledger, Store({}).write, Dying(), meters={},
                     reports={"gate_runs": {"quarantined": 0}}, now=datetime.now(UTC))
    assert ledger.execute("SELECT key FROM praxis.alerts_open") == [{"key": "producer:quarantined"}]
    alerts = Alerts()
    metrics.tick(SPEC, conditions, ledger, Store({}).write, alerts, meters={},
                 reports={"gate_runs": {"quarantined": 0}}, now=datetime.now(UTC))
    assert [c["identity_key"] for c in alerts.clears] == ["producer:quarantined"]
    assert ledger.execute("SELECT key FROM praxis.alerts_open") == []


def test_a_key_another_pass_holds_locked_is_skipped_not_cleared_twice(ledger: Ledger) -> None:
    """Two passes recovering one key at once: the one holding its row lock sends the clear; the other
    skips it (`SKIP LOCKED`) rather than clearing it a second time."""
    conditions = declared({"quarantined": {"metric": "gate_runs.quarantined", "at_least": 1}})
    metrics.tick(SPEC, conditions, ledger, Store({}).write, Alerts(), meters={},
                 reports={"gate_runs": {"quarantined": 1}}, now=datetime.now(UTC))
    alerts = Alerts()
    with ledger.transaction() as cur:
        cur.execute("SELECT key FROM praxis.alerts_open FOR UPDATE")
        metrics.tick(SPEC, conditions, ledger, Store({}).write, alerts, meters={},
                     reports={"gate_runs": {"quarantined": 0}}, now=datetime.now(UTC))
    assert alerts.clears == []
    assert ledger.execute("SELECT key FROM praxis.alerts_open") == [{"key": "producer:quarantined"}]


def test_an_unmeasured_condition_is_never_cleared(ledger: Ledger) -> None:
    """Unknown is never healthy: a paged condition whose fact goes unmeasured pages `-unmeasured` and
    stays open however many passes it stays unknown; the pass that measures it not firing clears
    both."""
    conditions = declared({"quarantined": {"metric": "gate_runs.quarantined", "at_least": 1}})
    firing, unread, calm = {"gate_runs": {"quarantined": 2}}, {}, {"gate_runs": {"quarantined": 0}}
    assert passes(ledger, conditions, [firing, unread, unread, calm]) == [
        (["producer:quarantined"], []),
        (["producer:quarantined-unmeasured"], []),
        (["producer:quarantined-unmeasured"], []),
        ([], [("producer:quarantined", "producer:quarantined", "quarantined"),
              ("producer:quarantined-unmeasured", "producer:quarantined-unmeasured",
               "quarantined-unmeasured")])]


def test_the_day_records_the_state_size_and_every_pass_freed_bytes(ledger: Ledger) -> None:
    """Disk growth was invisible until the host's own alarm: the day's row keeps the state root's
    newest size and the sum of the bytes each retention pass freed; a pass whose retention step
    failed adds nothing to the sum."""
    def publish(message: str, **_fields: object) -> None:
        pass
    for freed, size, used in ((100, 9000, 91.5), (None, None, None), (50, 8000, 90.0)):
        report = {} if freed is None else {"freed_bytes": freed, "state_bytes": size,
                                           "disk_used_percent": used}
        metrics.tick(SPEC, declared({}), ledger, Store({}).write, Alerts(publish), meters={},
                     reports={"retention": report}, now=datetime.now(UTC))
    day = ledger.execute("""SELECT praxis_state_bytes, praxis_disk_freed_bytes, praxis_disk_used_pct
        FROM praxis.sweep_day""")[0]
    assert (day["praxis_state_bytes"], day["praxis_disk_freed_bytes"], day["praxis_disk_used_pct"]) == (
        8000, 150, 91.5)


def test_drafts_refused_for_a_full_disk_page_praxis_disk_full_and_not_the_setup_hold_too() -> None:
    """A disk-full hold names its own action (free disk); every other setup hold still pages the
    generic one, and neither pages twice."""
    conditions = {name: default_conditions()[name] for name in ("praxis-disk-full", "praxis-setup-hold")}
    assert keys(conditions, {"setup_holds_1h": {"disk_full": 2}}) == ["praxis-disk-full"]
    assert keys(conditions, {"setup_holds_1h": {"fetch": 1}}) == ["praxis-setup-hold:fetch"]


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


def _worker_failure(ledger: Ledger, number: int, step: Callable[[], object]) -> None:
    """One worker step failing in its child (`process.run_step`), read back by the parent as
    `run.CommandAdapters` does, and recorded on item `number` as the runner records a chain error."""
    child = io.StringIO()
    with redirect_stdout(child):
        assert process.run_step(step) == 1
    failure = StepFailure.model_validate_json(child.getvalue())
    parent = CommandFailed("python", 1, failure.failure, credential=failure.credential)
    why, evidence = chain_error("draft", parent)
    ledger.admit(issue(number))
    ledger.advance(_must_claim(ledger, item=f"example/project#{number}"), "needs_fix", reason=why,
                   chain_error=True, evidence=evidence)


def test_credential_event_reads_fields_and_keeps_the_last_valid_failure() -> None:
    stderr = (
        "git-credential-github-app: op=get mode=push repo=app outcome=refused reason=repo_not_allowed\n"
        "git-credential-github-app: op=token mode=tracker outcome=mint_failed reason=mint status=403\n"
        "git-credential-github-app: op=get mode=push repo=app outcome=issued\n"
        "git-credential-github-app: op=get mode=push outcome=refused reason=not-valid!\n"
    )
    found = process.credential_event(stderr)
    assert found is not None
    assert (found.outcome, found.reason) == ("mint_failed", "mint")
    assert process.credential_event("unrelated: outcome=refused reason=mint") is None


@pytest.mark.reason("credential_refused")
@pytest.mark.reason("credential_mint_failed")
def test_a_failed_worker_or_tracker_credential_pages_through_the_alert_transport_without_the_token(
        ledger: Ledger, tmp_path: Path, git_host: str, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    """lib#649: a deploy datapoint observes only the deploy mode, so a worker push or tick-step token
    the App refused or could not mint read as a bare `git exited 128` or tick error and paged
    nothing. Every mode's failure is one class (`nousergon_lib.github_app.CredentialError`, or the
    helper's event for a Git command); its sanitized outcome and reason reach the alert transport
    through the packaged conditions, and no token or provider text does."""
    token = "ghs_" + secrets.token_hex(18)
    # A worker push: Git's helper refuses the repository (its one event on stderr).
    helper = tmp_path / "git-credential-github-app"
    event = "git-credential-github-app: op=get mode=push repo=app outcome=refused reason=repo_not_allowed"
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

    def push() -> object:
        raise pushed.value
    _worker_failure(ledger, 1, push)
    # A worker's in-process token: the real mint fails, and GitHub's error body echoes the token.
    grants = github_app.CredentialConfig.model_validate({
        "owner": "example", "ssm_prefix": f"/{secrets.token_hex(4)}/",
        "modes": {"issues": {"permissions": {"issues": "write"}, "repositories": ["tracker"]}}})

    def provider_error(**_: object) -> str:
        raise github_app.GitHubAppTokenError(f"HTTP 401: {token} rejected", status=401)
    monkeypatch.setattr(github_app, "installation_token", provider_error)
    _worker_failure(ledger, 2, lambda: github_app.mode_token(grants, "issues", "tracker"))
    # The tick's tracker token, refused before any mint.
    with pytest.raises(github_app.CredentialError) as tracker:
        github_app.mode_token(grants, "issues", "other")
    reports: dict[str, dict[str, object]] = {
        "intake": {"outcome": "error", **host.failure_report(tracker.value)}}
    # A registered tick step's token, whose provider answers with a body that is not JSON and
    # echoes the token.
    def malformed_response(*_: object, **_kwargs: object) -> io.BytesIO:
        return io.BytesIO(f"Expecting value: {token}".encode())

    def provider_response(**_: object) -> str:
        return github_app.mint_installation_token(
            app_id="test", installation_id="test", private_key_pem="fixture").token

    def jwt_fixture(*_: object) -> str:
        return "fixture"

    monkeypatch.setattr(github_app, "build_app_jwt", jwt_fixture)
    monkeypatch.setattr(github_app, "_safe_urlopen", malformed_response)
    monkeypatch.setattr(github_app, "installation_token", provider_response)
    with pytest.raises(github_app.CredentialError) as malformed:
        github_app.mode_token(grants, "issues", "tracker")
    reports["alert_intake"] = {"outcome": "error", **host.failure_report(malformed.value)}
    assert [ledger.get("example/project", n)["history"][-1]["reason_code"] for n in (1, 2)] == [
        "credential_refused", "credential_mint_failed"]

    store, sent = Store({}), list[dict[str, object]]()

    def publish(message: str, **fields: object) -> None:
        sent.append({"message": message, **fields})
    metrics.tick(SPEC, default_conditions(), ledger, store.write, Alerts(publish), meters={}, reports=reports,
                 now=datetime.now(UTC))
    # One page per failure class: the step's token failure pages once, as credential-tick.
    assert [str(s["dedup_key"]) for s in sent if "alert_intake" in str(s["dedup_key"])] == [
        "producer:credential-tick:alert_intake:credential_mint_failed:malformed"]
    assert sorted(str(s["dedup_key"]) for s in sent if "credential" in str(s["dedup_key"])) == [
        "producer:credential-tick:alert_intake:credential_mint_failed:malformed",
        "producer:credential-tick:intake:credential_refused:repo_not_allowed"]
    chain = [str(s["message"]) for s in sent if s["dedup_key"] == "producer:praxis-chain-errors"]
    assert len(chain) == 1 and "credential_mint_failed:mint 1" in chain[0]
    assert "credential_refused:repo_not_allowed 1" in chain[0]
    journal = capsys.readouterr()
    history = ledger.execute("SELECT history FROM praxis.issue_ledger")
    published = json.dumps([sent, journal.out, journal.err, history,
                            {k: v.decode() for k, v in store.files.items()}], default=str)
    assert token not in published and "rejected" not in published and "password" not in published


def test_the_day_records_each_measured_roots_largest_entries(ledger: Ledger) -> None:
    """The state root's one total named no directory, so a growing one could not be found: the day's
    row keeps each measured root's newest size and largest entries, and the page shows them."""
    def publish(message: str, **_fields: object) -> None:
        pass
    roots = [{"root": "/state", "bytes": 900, "largest": [{"name": "repos", "bytes": 800},
                                                          {"name": "gate-cache", "bytes": 90}]},
             {"root": "/home", "bytes": 1000, "largest": [{"name": "state", "bytes": 900}]}]
    store = Store({})
    metrics.tick(SPEC, declared({}), ledger, store.write, Alerts(publish), meters={},
                 reports={"retention": {"freed_bytes": 0, "state_bytes": 900, "roots": roots}},
                 now=datetime.now(UTC))
    day = ledger.execute("SELECT praxis_disk_roots FROM praxis.sweep_day")[0]
    assert day["praxis_disk_roots"] == roots
    page = json.loads(store.files[SPEC["page"]])
    disk = {r["root"]: r for r in page["rows"] if r["table"] == "disk"}
    assert disk["/state"]["largest"] == "repos=800; gate-cache=90" and disk["/home"]["bytes"] == 1000
    assert all("disk_roots" not in r for r in page["rows"] if r["table"] == "day")


SAME_REASON = {"praxis-same-reason-stops": default_conditions()["praxis-same-reason-stops"]}
EXHAUSTED = "review_rounds_exhausted: review did not pass at the exact head"


def stop_at(ledger: Ledger, number: int, reason: str, minute: int) -> None:
    """Item `number` stopped at needs_fix with `reason`, `minute` minutes past a fixed hour."""
    ledger.admit(issue(number))
    claim = _must_claim(ledger, item=f"example/project#{number}")
    ledger.advance(claim, "needs_fix", reason=reason)
    at = datetime(2029, 12, 31, 12, minute, tzinfo=UTC).isoformat()
    ledger.execute("""UPDATE praxis.issue_ledger SET history=jsonb_set(history,
        ARRAY[(jsonb_array_length(history)-1)::text,'at'], to_jsonb(%s::text)) WHERE issue=%s""",
                   (at, number))


def same_reason_pages(ledger: Ledger) -> list[dict[str, Any]]:
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {})
    return metrics.evaluate(SAME_REASON, found, detail, LINK)


def test_a_single_stopped_item_pages_no_one(ledger: Ledger) -> None:
    """2026-12-24: every stopped or parked item paged a person at once (17 pages in a day), though
    each one's tracker issue already carries its code, reason and action. One stop pages no one;
    neither do two in a row."""
    ledger.execute(metrics.SCHEMA)
    stop_at(ledger, 1, EXHAUSTED, 1)
    assert same_reason_pages(ledger) == []
    stop_at(ledger, 2, EXHAUSTED, 2)
    assert same_reason_pages(ledger) == []
    assert "item-stopped" not in default_conditions() and "item-parked" not in default_conditions()


def test_three_items_stopped_by_the_same_reason_in_a_row_page_once(ledger: Ledger) -> None:
    """Three stops in a row with one code are a class failure: one page names the code and the
    items. Its key is the run's code and first item, so a fourth stop in the same run keeps the key
    (the transport's dedup sends it once), and a landing after it ends the run."""
    ledger.execute(metrics.SCHEMA)
    for number in (1, 2, 3):
        stop_at(ledger, number, EXHAUSTED, number)
    (page,) = same_reason_pages(ledger)
    key = "praxis-same-reason-stops:review_rounds_exhausted since example/project#1"
    assert page["key"] == key
    assert "3 items stopped in a row with review_rounds_exhausted" in page["message"]
    assert "example/project#3, example/project#2, example/project#1" in page["message"]
    stop_at(ledger, 4, EXHAUSTED, 4)
    assert [p["key"] for p in same_reason_pages(ledger)] == [key]
    ledger.execute("""UPDATE praxis.issue_ledger SET stage='landed', done_at=%s WHERE issue=4""",
                   (datetime(2029, 12, 31, 12, 5, tzinfo=UTC),))
    assert same_reason_pages(ledger) == []


def test_a_different_reason_between_stops_breaks_the_run(ledger: Ledger) -> None:
    """A stop with another code ends the run: two of one code after it do not page, though three
    of that code stopped in all."""
    ledger.execute(metrics.SCHEMA)
    stop_at(ledger, 1, EXHAUSTED, 1)
    stop_at(ledger, 2, "claimed_done_gate_red: the base's gate is red", 2)
    stop_at(ledger, 3, EXHAUSTED, 3)
    stop_at(ledger, 4, EXHAUSTED, 4)
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["same_reason_stop_run"] == {"review_rounds_exhausted since example/project#3": 2}
    assert same_reason_pages(ledger) == []


def test_a_merge_unknown_park_is_never_silent(ledger: Ledger) -> None:
    """2026-12-24: one stop no longer pages, as its tracker issue carries the notice; but a
    merge_unknown park, an uncertain landing and an adopted pull request's park get no tracker notice,
    so each still pages alone (`praxis-unannounced-stop`). A park the tracker notice reaches does not."""
    from praxis.reasons import LANDING_UNCERTAIN
    ledger.execute(metrics.SCHEMA)
    stop_at(ledger, 1, "pull request state unknown: GitHub did not answer", 1)
    stop_at(ledger, 2, "land step lost its answer" + LANDING_UNCERTAIN, 2)
    stop_at(ledger, 3, "adopt_stopped: needs_fix (checks_red): the adopted pull request's checks are red", 3)
    ledger.execute("""UPDATE praxis.issue_ledger SET specification=specification||'{"adopt": true}'
        WHERE issue=3""")
    stop_at(ledger, 4, "lease expired while drafting", 4)
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {})
    assert found["same_reason_stop_run"] == {"reconcile since example/project#4": 1}
    conditions = {"praxis-unannounced-stop": default_conditions()["praxis-unannounced-stop"]}
    assert [row["key"] for row in metrics.evaluate(conditions, found, detail, LINK)] == [
        "praxis-unannounced-stop:example/project#1 merge_unknown",
        "praxis-unannounced-stop:example/project#2 reconcile",
        "praxis-unannounced-stop:example/project#3 adopt_stopped"]


def test_the_day_counts_gate_busy_stops_landings_per_claim_and_the_gates_permit_use(ledger: Ledger) -> None:
    """2026-12-24: drafts lost whole permit waits to a starved landing gate and nothing on the day's
    record showed it. The day now counts gate-busy stops apart from deadline hits, landings per
    claim, the share of the day the gate held a permit, its queue's median and longest wait (an
    expired wait included) and gate runs per claim."""
    ledger.execute(metrics.SCHEMA)
    ledger.execute("""INSERT INTO praxis.runs (run_id,key,kind,name,lane,repo,issue,started_at,last_seen,
        source,updated_at,outcome) SELECT 'r'||n,'k','issue','n','deepinfra','example/project',n,now(),now(),
        'praxis-deepinfra',now(),CASE WHEN n=1 THEN 'landed' ELSE 'gate_busy' END
        FROM generate_series(1,4) n""")
    ledger.execute("CREATE TABLE test_gate_runs (run_id text PRIMARY KEY, environment text, "
                   "observed_at text, seconds double precision, queue_seconds double precision)")
    ledger.execute("""INSERT INTO test_gate_runs VALUES ('a','praxis',now()::text,100,40),
        ('b','praxis',now()::text,600,600),('c','praxis',now()::text,30,0),('d','other',now()::text,9,9)""")
    now = datetime.now(UTC)
    found, _ = metrics.facts(ledger, now, {}, {})
    metrics.record(ledger, now, found)
    day = ledger.execute("""SELECT praxis_gate_busy, praxis_landed_per_claim, praxis_gate_busy_share,
        praxis_gate_wait_p50_s, praxis_gate_wait_max_s, praxis_gate_runs_per_claim
        FROM praxis.sweep_day""")[0]
    elapsed = (now - ledger.calendar.bounds(ledger.calendar.day(now))[0]).total_seconds()
    assert (day["praxis_gate_busy"], day["praxis_landed_per_claim"]) == (3, 0.25)
    assert day["praxis_gate_busy_share"] == pytest.approx(90 / elapsed)
    assert (day["praxis_gate_wait_p50_s"], day["praxis_gate_wait_max_s"]) == (40.0, 600.0)
    assert day["praxis_gate_runs_per_claim"] == 0.75
