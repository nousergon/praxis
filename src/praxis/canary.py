"""Schedule model canaries and record their outcomes through operator-supplied adapters."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, TypeVar, cast, get_args

from praxis.issue_spec import repo_lines
from praxis.ledger import VISIBILITY, RequeueOutcome
from praxis.records import CanaryReport, Complexity, GateRefusal

Json = dict[str, object]
ReceiptPath = Callable[[str], Path]
Query = Callable[[str, tuple[object, ...]], list[Json]]
FailureFields = Callable[[Exception], Json]

AUTO_ITEM = "auto"
ROUTE_RETRY_SECONDS = 600
PROBE_FAILED = "not run: probe --send failed"
NO_OUTCOME = (None, "started", "budget_stop", "setup_hold", "idle", PROBE_FAILED)
NO_CHANGE_REASON = "draft refused before push: draft made no changes: the drafter says done"
CANARY_CANDIDATE_LIMIT = 20
CANARY_CANDIDATES = f"""SELECT repo, issue FROM praxis.issue_ledger
  WHERE engine='praxis-run' AND stage='ready' AND holder='' AND lease_until IS NULL AND repo=%s
    AND jsonb_array_length(coalesce(specification->'files','[]'::jsonb))>0
    AND specification->>'complexity'=ANY(%s) AND {VISIBILITY}=ANY(%s)
    AND (cardinality(%s::text[])=0 OR jsonb_typeof(specification->'marks')='array'
         AND NOT (specification->'marks') ?| %s::text[])
  ORDER BY priority,since,repo,issue LIMIT %s"""
CANARY_REASON = "SELECT reason FROM praxis.issue_ledger WHERE repo=%s AND issue=%s"


class ReportRefused(ValueError):
    """The child report could not prove an outcome."""

    def __init__(self, reason: GateRefusal, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


class CanaryChild(Protocol):
    def poll(self) -> int | None: ...


class RequeueOutcomes(Protocol):
    def __call__(self, keys: list[tuple[str, int]], *, reason: str, now: datetime,
                 environment: str, before: datetime) -> RequeueOutcome: ...


@dataclass(frozen=True)
class CanaryRun:
    """Adapters for a canary run, bound to the operator's configuration."""

    receipt_path: ReceiptPath
    installed_version: Callable[[], str]
    choose_item: Callable[[str], str | None]
    requeue: Callable[[str], int | None]
    execute: Callable[[list[str], float], CanaryReport]
    ledger_reason: Callable[[str], str | None]
    failure_fields: FailureFields


def _refusal_counts(reports: list[Json]) -> dict[str, int]:
    counts: dict[str, int] = dict.fromkeys(get_args(GateRefusal), 0)
    for report in reports:
        reason = report.get("refusal")
        if reason in counts:
            counts[str(reason)] += 1
    return counts


def canary_envelope(report: Json) -> Json:
    """One canary's check envelope. A success requires a successful probe and a landed item."""
    ok = report.get("ok") is True and report.get("canary") == "landed"
    return {
        "schema_version": 1, "check_id": "praxis_canary", "label": "Praxis family switch-on canary",
        "ran_at": report.get("ran_at"), "cadence_minutes": None, "status": "ok" if ok else "attention",
        "summary": f"{report.get('model')} on {report.get('item')}: {report.get('canary', 'no outcome')}",
        "refusals": _refusal_counts([report]),
        "findings": [{"key": "report", "detail": json.dumps(report, sort_keys=True)}],
    }


def canaries_envelope(reports: list[Json]) -> Json:
    """A check covering every canary, with a finding per model when several are configured."""
    if len(reports) == 1:
        return canary_envelope(reports[0])
    parts = [canary_envelope(report) for report in reports]
    return {
        **parts[0],
        "ran_at": max((str(part["ran_at"] or "") for part in parts), default=None),
        "status": "ok" if all(part["status"] == "ok" for part in parts) else "attention",
        "summary": "; ".join(str(part["summary"]) for part in parts),
        "refusals": _refusal_counts(reports),
        "findings": [
            {"key": str(report.get("model")), "detail": json.dumps(report, sort_keys=True)}
            for report in reports
        ],
    }


def publish_canary(reports: list[Json], publish: Callable[[Json], None]) -> Json:
    """Publish the combined envelope and return it."""
    envelope = canaries_envelope(reports)
    publish(envelope)
    return envelope


def _read_receipt(path: Path) -> Json | None:
    try:
        prior: object = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return cast(Json, prior) if isinstance(prior, dict) else None


def canary_receipt(path: Path, item: str, version: str = "") -> Json | None:
    """Return a finished receipt for the item or version it spent.

    A landed auto canary spends its pin. Other finished auto outcomes spend the full
    installed version, except when the drafter found the item already done.
    """
    record = _read_receipt(path)
    if record is None or record.get("canary") in NO_OUTCOME:
        return None
    if item != AUTO_ITEM:
        return record if record.get("item") == item else None
    if record.get("canary") == "landed":
        pin = str(record.get("version") or "").split("+")[0]
        return record if pin == version.split("+")[0] else None
    return record if record.get("version") == version and not found_it_done(record) else None


def canary_item(config: Mapping[str, object], model: str, *, tracker_key: str, tracker_org: str,
                query: Query, read_issue: Callable[[int], Mapping[str, object]]) -> str | None:
    """Choose the first claimable candidate whose issue names a repository."""
    row = cast(Json, cast(dict[str, object], config["models"])[model])
    declined = [str(mark) for mark in cast(list[object], row.get("decline") or [])]
    rows = query(CANARY_CANDIDATES, (
        tracker_key, list(cast(list[object], row.get("draft") or get_args(Complexity))),
        list(cast(list[object], row.get("visibility") or [])), declined, declined, CANARY_CANDIDATE_LIMIT,
    ))
    for candidate in rows:
        issue = int(cast("str | int", candidate["issue"]))
        if repo_lines(str(read_issue(issue).get("body") or ""), repo_org=tracker_org):
            return f"{candidate['repo']}#{issue}"
    return None


def canary_specs(config: Mapping[str, object]) -> list[Json]:
    """Read a single canary or a list, accepting at most one valid entry per model."""
    raw = config.get("canary")
    entries = cast(list[object], raw) if isinstance(raw, list) else [raw]
    specs = [
        cast(Json, entry) for entry in entries if isinstance(entry, dict)
        and all(isinstance(cast(Json, entry).get(k), str) and cast(Json, entry)[k] for k in ("model", "item"))
    ]
    if len({spec["model"] for spec in specs}) != len(specs):
        raise ValueError("one canary per model")
    return specs


def _retry_elapsed(report: Json, now: datetime) -> bool:
    try:
        ran = datetime.fromisoformat(str(report.get("ran_at")))
    except ValueError:
        return True
    return ran.tzinfo is None or (now - ran).total_seconds() >= ROUTE_RETRY_SECONDS


def route_refused(report: Json, now: datetime) -> bool:
    """A failed probe with a refused route is eligible to retry after the delay."""
    return (report.get("canary") == PROBE_FAILED
            and str(report.get("route") or "").startswith("refused") and _retry_elapsed(report, now))


def found_it_done(report: Json) -> bool:
    """Whether a draft recorded that the item had already been done."""
    return (report.get("canary") == "needs_fix"
            and str(report.get("reason") or "").startswith(NO_CHANGE_REASON))


def idle_waiting(report: Json, item: str, now: datetime) -> bool:
    """An auto canary retries after the delay when it found no item or its item was already done."""
    idle = report.get("canary") == "idle" and report.get("item") == AUTO_ITEM
    return item == AUTO_ITEM and (idle or found_it_done(report)) and _retry_elapsed(report, now)


def due_canaries(config: Mapping[str, object], now: datetime, receipt_path: ReceiptPath) -> list[str]:
    """Return configured models whose last receipt calls for another run between installs."""
    due: list[str] = []
    for spec in canary_specs(config):
        model = str(spec["model"])
        prior = _read_receipt(receipt_path(model))
        if prior is not None and (route_refused(prior, now) or idle_waiting(prior, str(spec["item"]), now)):
            due.append(model)
    return due


def canary_due(config: Mapping[str, object], now: datetime, receipt_path: ReceiptPath) -> bool:
    return bool(due_canaries(config, now, receipt_path))


def _log_error(step: str, exc: Exception, failure_fields: FailureFields) -> None:
    print(json.dumps({"component": "praxis_canary", "step": step, "outcome": "error",
                      **failure_fields(exc)}), flush=True)


Child = TypeVar("Child", bound=CanaryChild)


def rearm_canary(
    config: Mapping[str, object], proc: Child | None, *, receipt_path: ReceiptPath,
    launch: Callable[[str], Child], failure_fields: FailureFields, now: datetime,
) -> Child | None:
    """Launch the first due model if the previous child is no longer running."""
    if proc is not None and proc.poll() is None:
        return proc
    try:
        due = due_canaries(config, now, receipt_path)
    except Exception as exc:  # noqa: BLE001 - log only safe fields and retry on the next tick.
        _log_error("rearm", exc, failure_fields)
        return proc
    if not due:
        return proc
    print(json.dumps({"component": "praxis_canary", "step": "rearm", "outcome": "started",
                      "model": due[0]}), flush=True)
    return launch(due[0])


def _item_key(item: str) -> tuple[str, int]:
    repo, _, number = item.rpartition("#")
    return repo.rsplit("/", 1)[-1], int(number)


def canary_requeue(item: str, *, requeue_outcomes: RequeueOutcomes, environment: Callable[[], str],
                   failure_fields: FailureFields) -> int | None:
    """Ask the ledger to requeue a named item using one cutoff for the retry decision."""
    try:
        now = datetime.now(UTC)
        return int(requeue_outcomes([_item_key(item)], reason="requeued for the configured canary",
                                    before=now, now=now, environment=environment()).ready)
    except Exception as exc:  # noqa: BLE001 - the canary can still run if the item is ready.
        _log_error("requeue", exc, failure_fields)
        return None


def ledger_reason(item: str, *, query: Query, failure_fields: FailureFields) -> str | None:
    """Read a failed item's recorded reason, returning None if it cannot be read."""
    try:
        rows = query(CANARY_REASON, _item_key(item))
        return str(rows[0]["reason"]) if rows else None
    except Exception as exc:  # noqa: BLE001 - the receipt records the reason as unknown.
        _log_error("reason", exc, failure_fields)
        return None


def run_canary(config: Mapping[str, object], run: CanaryRun, publish: Callable[[Json], None],
               model: str | None = None) -> Json:
    """Run the selected canaries, publishing the latest known outcome for every configured model."""
    specs = canary_specs(config)
    if not specs:
        return {"canary": "none configured"}
    reports: list[Json] = []
    for spec in specs:
        if model is None or spec["model"] == model:
            reports.append(run_one_canary(spec, run))
            continue
        prior = _read_receipt(run.receipt_path(str(spec["model"])))
        reports.append(prior if prior is not None else
                       {"model": spec["model"], "item": spec["item"], "canary": "no outcome", "ok": False})
    return publish_canary(reports, publish)


def run_one_canary(spec: Mapping[str, object], run: CanaryRun) -> Json:
    """Reuse a spent receipt or write a new one before and after the child runs."""
    model, item = str(spec["model"]), str(spec["item"])
    receipt = run.receipt_path(model)
    version = run.installed_version()
    prior = canary_receipt(receipt, item, version)
    if prior is not None:
        return prior
    receipt.parent.mkdir(parents=True, exist_ok=True)
    ran_at = datetime.now(UTC).isoformat()
    if item == AUTO_ITEM:
        try:
            chosen = run.choose_item(model)
        except Exception as exc:  # noqa: BLE001 - record a safe reason so the next try can retry.
            chosen, why = None, f"auto item unreadable: {type(exc).__name__}"
        else:
            why = "no ready item has a Repo line and a Files list"
        if chosen is None:
            idle: Json = {"model": model, "item": AUTO_ITEM, "ran_at": ran_at, "canary": "idle",
                          "ok": False, "stop": why, "version": version}
            receipt.write_text(json.dumps(idle))
            return idle
        item, requeued = chosen, 0
    else:
        requeued = run.requeue(item)
    report: Json = {"model": model, "item": item, "ran_at": ran_at, "canary": "started",
                    "requeued_for_canary": requeued, "version": version}
    receipt.write_text(json.dumps(report))
    try:
        ran = run.execute(["--canary", model, "--item", item], 4200)
        report.update(ran.probe.model_dump(exclude={"kind"}), canary=ran.canary, ok=ran.ok,
                      model=model, item=item)
        if ran.canary == "needs_fix":
            report["reason"] = run.ledger_reason(item)
    except ReportRefused as exc:
        report.update(canary="no outcome", ok=False, refusal=exc.reason, detail=str(exc)[:600])
    except Exception as exc:  # noqa: BLE001 - record the failure with operator-supplied safe fields.
        report.update(canary="no outcome", ok=False, **run.failure_fields(exc))
    report["finished_at"] = datetime.now(UTC).isoformat()
    receipt.write_text(json.dumps(report))
    return report
