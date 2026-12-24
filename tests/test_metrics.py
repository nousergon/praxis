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
from test_runner_ledger import _must_claim, issue  # pyright: ignore[reportPrivateUsage]
from test_runner_ledger import ledger as ledger

from praxis import history, host, metrics, process
from praxis.adapters import GitAdapters
from praxis.budget import Meter
from praxis.ledger import AGENT_JOB_FAILED, Ledger, ReasonCode
from praxis.process import CommandFailed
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
    """Every condition paged under the one configured source, so the alert sorter saw item-stopped,
    code faults and budget pages as one class and could not route them apart. Each page now carries
    `<source>:<condition>`, an unmeasured one its `-unmeasured` name, and the dedup key is unchanged."""
    conditions = declared({
        "stall-1h": {"metric": "stall_minutes", "at_least": 60},
        "budget-80": {"metric": "budget_used_pct", "each": True, "at_least": 80},
        "intake-failed": {"metric": "alert_intake.status", "equals": "error"}})
    sent: list[tuple[str, str]] = []

    def publish(message: str, **fields: object) -> None:
        sent.append((str(fields["source"]), str(fields["dedup_key"])))

    metrics.page_now(SPEC, conditions, {"stall_minutes": 61, "budget_used_pct": {"a": 90.0},
                                        "alert_intake.status": 1}, Alerts(publish),
                     ledger=ledger, now=datetime.now(UTC))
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

    def keys(self, prefix: str) -> list[str]:
        return sorted(url for url in self.files if url.startswith(prefix))

    def write(self, url: str, body: bytes) -> None:
        self.files[url] = body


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


def test_a_queue_with_no_ready_item_and_nothing_in_flight_pages_out_of_work(ledger: Ledger) -> None:
    """2026-12-22: the ready queue ran empty for hours and nothing paged; then one stall condition
    named two causes. An empty queue is its own fact, counted from the moment the last item left the
    queue (its history), and pages `praxis-out-of-work` after an hour, silencing `praxis-ready-low`;
    stall stays 0, since no work waits."""
    ledger.execute(metrics.SCHEMA)
    ledger.admit(issue(1))
    land(ledger, 1)
    at(ledger, 1, timedelta(minutes=61))
    found, detail = metrics.facts(ledger, datetime.now(UTC), {}, {}, tracker_key="example/project")
    assert 60 <= cast(int, found["out_of_work_minutes"]) <= 61 and found["stall_minutes"] == 0
    assert detail["out_of_work_minutes"].startswith("0 ready, 0 in flight")
    paged = keys(default_conditions(), found)
    assert "praxis-out-of-work" in paged and "praxis-ready-low" not in paged
    assert "praxis-stalled" not in paged
    ledger.admit(issue(2))  # work again: no longer out of work
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {}, tracker_key="example/project")
    assert found["out_of_work_minutes"] == 0


def test_three_ready_items_is_a_low_record_not_a_page(ledger: Ledger) -> None:
    """A short queue is a record for the track owner to refill, not out of work: three ready items
    for half an hour fire `praxis-ready-low` alone; a former tracker's ready rows are not queue."""
    ledger.execute(metrics.SCHEMA)
    for number in (1, 2, 3):
        ledger.admit(issue(number))
        at(ledger, number, timedelta(minutes=31))
    ledger.admit(issue(4))
    at(ledger, 4, timedelta(minutes=40))
    ledger.execute("UPDATE praxis.issue_ledger SET repo='former/tracker' WHERE issue=4")
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {}, tracker_key="example/project")
    assert 30 <= cast(int, found["ready_low_minutes"]) <= 31 and found["out_of_work_minutes"] == 0
    paged = keys(default_conditions(), found)
    assert "praxis-ready-low" in paged and "praxis-out-of-work" not in paged
    for number in (5, 6):  # five ready: not low
        ledger.admit(issue(number))
    found, _ = metrics.facts(ledger, datetime.now(UTC), {}, {}, tracker_key="example/project")
    assert found["ready_low_minutes"] == 0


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
    assert 239 <= cast(int, found["stall_minutes"]) <= 241 and found["out_of_work_minutes"] == 0
    assert detail["stall_minutes"].startswith("0 ready, 1 in flight")
    assert "praxis-stalled" in keys(default_conditions(), found)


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
        "Red-line pull requests held for a person: example/project#1, example/project#2; "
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
                           "stopped": {"metric": "intake.stopped", "each": True, "at_least": 1}})
    firing = {"gate_runs": {"quarantined": 2}, "intake": {"stopped": {"a": 1, "b": 1}}}
    calm = {"gate_runs": {"quarantined": 0}, "intake": {"stopped": {"a": 1}}}
    cleared = [("producer:quarantined", "producer:quarantined", "quarantined"),
               ("producer:stopped:b", "producer:stopped", "stopped")]
    assert passes(ledger, conditions, [firing, calm, calm, firing, calm]) == [
        (["producer:quarantined", "producer:stopped:a", "producer:stopped:b"], []),
        (["producer:stopped:a"], cleared),
        (["producer:stopped:a"], []),
        (["producer:quarantined", "producer:stopped:a", "producer:stopped:b"], []),
        (["producer:stopped:a"], cleared)]


def test_an_item_stopped_page_sent_between_measurements_is_cleared_when_the_stop_resolves(
    ledger: Ledger,
) -> None:
    """Codex review of PR 213: intake paged a stop at once (`page_now`), between measurement passes,
    and never recorded its key open, so recovery, which clears only recorded keys, left the alert
    open for good once the stop resolved before the next pass. Every page records its key on the
    one send path; the next pass that measures the stop resolved clears it once."""
    conditions = declared({"item-stopped": {"metric": "intake.stopped", "each": True, "above": 0}})
    alerts = Alerts()
    paged = metrics.page_now(SPEC, conditions, {"intake.stopped": {"tracker#1 spec_blocked": 1}}, alerts,
                             ledger=ledger, now=datetime.now(UTC))
    assert [row["key"] for row in paged] == ["producer:item-stopped:tracker#1 spec_blocked"]
    for _ in range(2):
        metrics.tick(SPEC, conditions, ledger, Store({}).write, alerts, meters={},
                     reports={"intake": {"stopped": {}}}, now=datetime.now(UTC))
    assert [(c["identity_key"], c["source"]) for c in alerts.clears] == [
        ("producer:item-stopped:tracker#1 spec_blocked", "producer:item-stopped")]
    assert ledger.execute("SELECT key FROM praxis.alerts_open") == []


def test_a_page_fired_by_a_tick_that_started_before_the_day_boundary_is_cleared_by_a_recovery_after_it(
    ledger: Ledger,
) -> None:
    """Codex review of PR 213: the open keys lived on the sweep day's row. A tick spanning midnight
    paged a stop at once on the new day's row, then its measurement pass, on the tick's earlier clock,
    recorded another condition's key on yesterday's; recovery read only the newest row, so that page
    was never cleared. Open keys are one table, not keyed by day: both clear after the boundary."""
    conditions = declared({"item-stopped": {"metric": "intake.stopped", "each": True, "above": 0},
                           "quarantined": {"metric": "gate_runs.quarantined", "at_least": 1}})
    today = datetime.now(UTC)
    before = ledger.calendar.bounds(ledger.calendar.day(today))[0] - timedelta(minutes=1)
    alerts = Alerts()
    metrics.page_now(SPEC, conditions, {"intake.stopped": {"tracker#1 spec_blocked": 1}}, alerts,
                     ledger=ledger, now=today)
    metrics.tick(SPEC, conditions, ledger, Store({}).write, alerts, meters={},
                 reports={"gate_runs": {"quarantined": 1},
                          "intake": {"stopped": {"tracker#1 spec_blocked": 1}}}, now=before)
    metrics.tick(SPEC, conditions, ledger, Store({}).write, alerts, meters={},
                 reports={"gate_runs": {"quarantined": 0}, "intake": {"stopped": {}}}, now=today)
    assert sorted(str(c["identity_key"]) for c in alerts.clears) == [
        "producer:item-stopped:tracker#1 spec_blocked", "producer:quarantined"]
    assert ledger.execute("SELECT key FROM praxis.alerts_open") == []


def test_a_clear_the_transport_refuses_stays_open_and_the_next_pass_sends_it(ledger: Ledger) -> None:
    """A clear is claimed (`release`) before it is sent, so concurrent passes never clear one key twice;
    one the transport refuses is recorded open again and the step fails, so the next pass retries it."""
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
    for freed, size in ((100, 9000), (None, None), (50, 8000)):
        report = {} if freed is None else {"freed_bytes": freed, "state_bytes": size}
        metrics.tick(SPEC, declared({}), ledger, Store({}).write, Alerts(publish), meters={},
                     reports={"retention": report}, now=datetime.now(UTC))
    day = ledger.execute("SELECT praxis_state_bytes, praxis_disk_freed_bytes FROM praxis.sweep_day")[0]
    assert (day["praxis_state_bytes"], day["praxis_disk_freed_bytes"]) == (8000, 150)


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
