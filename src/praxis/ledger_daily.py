"""The sweep day's ledger counts."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any

from psycopg2.extras import Json

from praxis.ledger_base import LedgerBase
from praxis.ledger_sql import AGENT_JOBS, OF_TRACKER, agent_job, lane_field
from praxis.models import marks, words
from praxis.reasons import ENGINE, REVIEW_EXHAUSTED, TERMINAL
from praxis.records import (
    COMPLEXITIES,
    GATE_REFUSAL,
    VISIBILITIES,
    validated,
)
from praxis.review_findings import refused_drafts, repeated_finding, review_rounds


class DailyLedger(LedgerBase):
    """The sweep day's ledger counts: the pairing record, the daily outcome and refusal counts and
    their publication."""

    def daily(self, day: date) -> dict[str, Any]:
        """Sweep-day outcomes for claims made by this engine, never draft counts as output."""
        start, end = self.calendar.bounds(day)
        rows = self._execute("""
            SELECT l.repo||'#'||l.issue item,l.issue,coalesce(r.lane,'unknown') drafter,stage,chain_error,
                   history, specification->'adopt'->>'author_family' author_family
            FROM praxis.issue_ledger l LEFT JOIN praxis.runs r ON r.run_id=l.claim_token
            WHERE engine=%s AND EXISTS (
              SELECT 1 FROM jsonb_array_elements(history) h
              WHERE h->>'stage'='claimed'
                AND (h->>'at')::timestamptz >= %s
                AND (h->>'at')::timestamptz < %s)
            """, (ENGINE, start, end))
        result: dict[str, Any] = {name: sum(r["stage"] == name for r in rows) for name in TERMINAL}
        result["claimed"] = len(rows)
        result["adopted"] = sum(bool(r["author_family"]) for r in rows)
        result["drafted_by"] = {r["item"]: r["author_family"] or r["drafter"]
                                for r in rows if r["stage"] == "landed"}
        result["unresolved"] = sum(r["stage"] not in TERMINAL for r in rows)
        result["chain_errors"] = sum(bool(r["chain_error"]) for r in rows)
        result["expired_leases"] = sum(any(
            str(h.get("reason", "")).startswith("lease expired") for h in r["history"]) for r in rows)
        # Each refusal once, on the day its entry was written, whatever day its item was claimed.
        result["refused_drafts"] = refused_drafts([row["evidence"] for row in self._execute("""
            SELECT h->'evidence' evidence FROM praxis.issue_ledger, jsonb_array_elements(history) h
            WHERE engine=%s AND (h->>'at')::timestamptz >= %s AND (h->>'at')::timestamptz < %s
              AND (h->'evidence' ?| array['rejected','invalid_verdicts','done_refusal','replacement_refusal'])
            """, (ENGINE, start, end))])
        # Each landing gate whose document proved nothing, by its typed reason code
        # (`evidence.gate_refusal`, `records.GateRefusal`), on the day its entry was written.
        refusals = self._execute("""
            SELECT h->'evidence'->'gate_refusal' code
            FROM praxis.issue_ledger, jsonb_array_elements(history) h
            WHERE engine=%s AND (h->>'at')::timestamptz >= %s AND (h->>'at')::timestamptz < %s
              AND h->>'stage'='needs_fix' AND h->'evidence' ? 'gate_refusal'""", (ENGINE, start, end))
        result["gate_refusals"] = dict(Counter(validated(GATE_REFUSAL, row["code"]) for row in refusals))
        # Items whose later review round failed on a finding an earlier round had named a test for.
        result["repeated_review_findings"] = sum(repeated_finding(
            [e["review_failure"] for e in review_rounds(r["history"])], r["issue"]) for r in rows)
        result[REVIEW_EXHAUSTED] = self._execute("""
            SELECT count(*) AS n FROM praxis.issue_ledger, jsonb_array_elements(history) h
            WHERE engine=%s AND (h->>'at')::timestamptz >= %s AND (h->>'at')::timestamptz < %s
              AND h->>'stage'='needs_fix' AND h->>'reason_code'=%s""",
                                         (ENGINE, start, end, REVIEW_EXHAUSTED))[0]["n"]
        # Claims its last drafter took because no other lane that may draft the item had a free slot.
        result["last_drafter_retries"] = self._execute("""
            SELECT count(*) AS n FROM praxis.issue_ledger, jsonb_array_elements(history) h
            WHERE engine=%s AND (h->>'at')::timestamptz >= %s AND (h->>'at')::timestamptz < %s
              AND h->>'stage'='claimed' AND h @> '{"last_drafter_retry": true}'""",
                                                       (ENGINE, start, end))[0]["n"]
        result["ready"] = self._execute("SELECT count(*) AS n FROM praxis.issue_ledger WHERE engine=%s AND "
                                        "stage='ready'", (ENGINE,))[0]["n"]
        result["complete_day"] = end <= datetime.now(UTC)
        metrics = self._execute(
            "SELECT budget_metrics,intake_replacement_refusals,intake_contract_refusals "
            "FROM praxis.sweep_day WHERE day=%s", (day,))
        result["intake_contract_refusals"] = metrics[0]["intake_contract_refusals"] if metrics else {}
        if metrics:
            counts: Counter[str] = Counter(result["refused_drafts"]["replacement_refusals"])
            counts.update(metrics[0]["intake_replacement_refusals"])
            result["refused_drafts"]["replacement_refusals"] = dict(counts)
        result["no_reviewer_waits"] = (metrics[0]["budget_metrics"].get("no_reviewer_waits", {})
                                       if metrics else {})
        result["clean"] = bool(result["complete_day"] and result["landed"] >= 1 and not any(
            result[k] for k in ("unresolved", "chain_errors", "expired_leases")))
        return result

    def unclaimable_agent_jobs(self, lanes: tuple[dict[str, list[str]], ...], *,
                               tracker_key: str | None) -> int:
        """Agent jobs of the configured tracker (`OF_TRACKER`) that no agent-job filter may ever
        claim: `lanes` is every (`jobs` complexities, `visibility`, `decline`) filter an agent lane
        passes `claim` for agent jobs (`Runner.agent_lanes`: the reviewer routing `pick` applies), and
        a job counts when `agent_job`, the predicate `claim` itself applies, admits it under none.
        Only a row some lane could be configured to claim counts: a former tracker's row or an adopted
        pull request (`ADOPT_STOPPED`) is never claimed whatever the lanes, so counting it kept the
        count red for good (2026-12-23: about 92, never clearing). A hold or backoff is transient, so
        it is not counted. With no filter every agent job is stranded."""
        if not all(set(lane) == {"jobs", "visibility", "decline"} and words(lane["jobs"], COMPLEXITIES)
                   and words(lane["visibility"], VISIBILITIES) and marks(lane["decline"]) for lane in lanes):
            raise ValueError("invalid agent lanes")
        return self._execute("""
            SELECT count(*) AS n FROM praxis.issue_ledger
            WHERE engine=%s AND """ + AGENT_JOBS + " AND " + OF_TRACKER + """ AND NOT EXISTS (
              SELECT 1 FROM jsonb_array_elements(%s::jsonb) o
              WHERE """ + agent_job(lane_field("jobs"), lane_field("visibility"),
                                    lane_field("decline")) + """)
            """, (ENGINE, tracker_key, tracker_key, json.dumps([dict(lane) for lane in lanes])))[0]["n"]

    def publish_daily(self, day: date, *, package_lines: int, agent_lanes: tuple[dict[str, list[str]], ...],
                      tracker_key: str | None) -> dict[str, Any]:
        """Write to the shared nightly table without replacing another producer's columns.
        `agent_lanes` (`Runner.agent_lanes`: every agent-job filter the routing allows) and
        `tracker_key` (`Runner.tracker_key`) have no default: the stranded agent-job count
        (`unclaimable_agent_jobs`) is only true against the lanes and tracker the claim uses."""
        if package_lines < 0:
            raise ValueError("line counts must be measured nonnegative integers")
        report = {**self.daily(day), "package_lines": package_lines,
                  "unclaimable_agent_jobs": self.unclaimable_agent_jobs(agent_lanes, tracker_key=tracker_key)}
        start, _ = self.calendar.bounds(day)
        self._execute("""
            INSERT INTO praxis.sweep_day (day,day_start,status,written_at,runner_metrics)
            VALUES (%s,%s,'open',now(),%s)
            ON CONFLICT (day) DO UPDATE SET runner_metrics=EXCLUDED.runner_metrics
            """, (day, start, Json(report)))
        return report

    def record_selection(self, now: datetime, selection: dict[str, Any],
                         unpriced: Mapping[str, float] | None = None,
                         sources: Mapping[str, Sequence[str]] | None = None) -> None:
        """The latest pairing decision and every refusal reason, beside the day's meters; and, merged
        by meter, what admission counted each dollar line from: the figure it counted unpriced own
        calls at (`budget.unpriced_call_usd`) and the call sources that spend the line
        (`Runner.line_sources`), which the measurement pass counts them from too."""
        day = self.calendar.day(now)
        start, _ = self.calendar.bounds(day)
        figures = Json(dict(unpriced or {}))
        lines = Json({key: list(found) for key, found in (sources or {}).items()})
        with self._cursor() as cur:
            cur.execute("""INSERT INTO praxis.sweep_day(day,day_start,status,written_at,budget_metrics)
                VALUES (%s,%s,'open',now(),
                        jsonb_build_object('selection',%s::jsonb,'unpriced_call_usd',%s::jsonb,
                                           'line_sources',%s::jsonb))
                ON CONFLICT(day) DO UPDATE SET budget_metrics=praxis.sweep_day.budget_metrics
                  || jsonb_build_object('selection',%s::jsonb,'unpriced_call_usd',
                       coalesce(praxis.sweep_day.budget_metrics->'unpriced_call_usd','{}'::jsonb)
                       || %s::jsonb,'line_sources',
                       coalesce(praxis.sweep_day.budget_metrics->'line_sources','{}'::jsonb)
                       || %s::jsonb)""",
                (day, start, Json(selection), figures, lines, Json(selection), figures, lines))
            if selection.get("result") == "wait: no allowed drafter with an allowed reviewer":
                refusals: dict[str, Any] = selection.get("refusals") or {}
                for lane in dict.fromkeys(selection["drafters"]):
                    if (lane not in refusals or refusals[lane] is not None
                            or lane in (selection.get("no_draft_adapter") or [])):
                        continue
                    cur.execute("""UPDATE praxis.sweep_day SET budget_metrics=jsonb_set(
                        budget_metrics,'{no_reviewer_waits}',
                        coalesce(budget_metrics->'no_reviewer_waits','{}'::jsonb) ||
                        jsonb_build_object(%s::text,
                          coalesce((budget_metrics->'no_reviewer_waits'->>%s)::int,0)+1))
                        WHERE day=%s""", (lane, lane, day))
