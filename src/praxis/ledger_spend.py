"""Spend admission over the ledger: what an own call costs, the budget and the spend hold."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

import psycopg2
from psycopg2.extras import Json

from praxis.ledger_base import LedgerBase
from praxis.reasons import ENGINE

#: An own-receipts line's refusal: a receipt in its period carries neither its cost nor the bound
#: it was admitted at, so the line's spend is unknown (`Ledger.spend`).
UNBOUNDED_RECEIPT = "an own-receipts line has a receipt with neither its cost nor its admitted bound"
#: SQL: the own calls of callsites `sources` (a text[]) started at or after a period start that had
#: not settled by a watermark (`budget.own_calls_since`): finished at or after it, or of unknown
#: duration (its step killed mid-call, so its receipt never recorded an end). No reading says it is
#: complete through a time, so an unended call is never taken as billed: it counts, at its bound or
#: the fallback, until its period rolls past it. A call that ran across a provider's billing poll may
#: sit in the bill and here too: counted twice, which errs high, never low. Counting only calls
#: started after the poll would drop one that started before it and settled after.
_OWN_CALL = """callsite=ANY(%s) AND started_at>=%s AND (duration_ms IS NULL
      OR started_at + duration_ms * interval '1 millisecond'>=%s)"""
#: SQL select items: those calls each at its measured cost, else at the bound its receipt recorded
#: before the call went out, else at the fallback (NULL: left out) (`calls`); and how many carry
#: neither (`unbounded`, which the fallback counts in `calls` when given), and the earliest of
#: those's start (`unbounded_since`). Parameters:
#: `own_calls_params`. The one home of what an own call costs, for admission (`Ledger.spend`) and
#: the measurement pass's budget reading (`metrics.budget_used`).
OWN_CALLS = """(SELECT coalesce(sum(coalesce(cost_usd_estimate,
      (record #>> '{krepis,cost,bound_usd}')::float8, %s::float8)),0)
    FROM nousergon.llm_trace_v1 WHERE """ + _OWN_CALL + """) AS calls,
  (SELECT count(*) FROM nousergon.llm_trace_v1 WHERE """ + _OWN_CALL + """
    AND cost_usd_estimate IS NULL AND record #>> '{krepis,cost,bound_usd}' IS NULL) AS unbounded,
  (SELECT min(started_at) FROM nousergon.llm_trace_v1 WHERE """ + _OWN_CALL + """
    AND cost_usd_estimate IS NULL AND record #>> '{krepis,cost,bound_usd}' IS NULL) AS unbounded_since"""


def own_calls_params(fallback: float | None, sources: Sequence[str], start: datetime,
                     watermark: datetime) -> tuple[object, ...]:
    """Pure. `OWN_CALLS`'s parameters: the unpriced fallback, the callsites, the period start and
    the settle watermark."""
    calls = (list(sources), start, watermark)
    return (fallback, *calls, *calls, *calls)

class SpendLedger(LedgerBase):
    """Spend admission: the day's budget meters and the per-claim spend hold."""

    def budget(self, meters: dict[str, Any], now: datetime) -> dict[str, Any]:
        """Freeze each model's first valid daily usage under a row lock and record every stop."""
        from praxis.budget import evaluate

        day = self.calendar.day(now)
        start, _ = self.calendar.bounds(day)
        with self._cursor() as cur:
            cur.execute("""INSERT INTO praxis.sweep_day(day,day_start,status,written_at)
                VALUES (%s,%s,'open',now()) ON CONFLICT(day) DO NOTHING""", (day, start))
            cur.execute("SELECT budget_metrics FROM praxis.sweep_day WHERE day=%s FOR UPDATE", (day,))
            fetched = cur.fetchone()
            previous: dict[str, Any] = fetched["budget_metrics"] if fetched is not None else {}
            results = {name: evaluate(meter, previous.get(name, {}), now) for name, meter in meters.items()}
            cur.execute("UPDATE praxis.sweep_day SET budget_metrics=%s WHERE day=%s",
                        (Json({**previous, **results}), day))
        return {"allowed": bool(results) and all(r["allowed"] for r in results.values()), "models": results}

    def spend(self, meter: dict[str, Any], *, source: str, daily_usd: float | None, now: datetime,
              hold: tuple[str, float | None] | None = None, share: int = 1,
              line_sources: tuple[str, ...] = (), uncapped_until: datetime | None = None) -> dict[str, Any]:
        """A dollar-line model's admission: the operator's reading plus this engine's own recorded
        calls in the period and in the sweep day (an unpriced call counts at the bound), plus every
        live hold. The period line counts every source in `line_sources` (every row on the same
        meter; `source` always among them), so rows sharing one line can never each spend all of
        it; the daily line counts `source` alone. With `hold` (a claim token and the most its step
        may need, None for all), the admitted headroom up to that is held on the live claim in the
        same transaction, under one lock per line, so concurrent worker slots and the line's other
        rows never spend one headroom twice. A hold for all (a draft) takes `share`, the source's
        own draft slots, an equal part of what the source's slots may spend: min(left, (left + the
        source's live holds) / share), so a draft never holds what the drafts started beside it need
        to make their first call; but never less than the meter's `max_call_usd` (one worst-case
        request) while that is left, so a share too small for any request still lets one draft send
        and the others wait. On the source's daily line that is an exact split; on a shared
        period line it can only under-allocate, since every hold is capped at `left` under the line's
        lock. Before the row's `uncapped_until` the headroom is
        unbounded (budget.spend_allowed), so a hold records nothing: there is no line to share,
        and the step's calls are still counted from their trace rows once the lines return."""
        from praxis.budget import own_calls_since, spend_allowed, unpriced_call_usd

        if type(share) is not int or share < 1:
            raise ValueError("share must be a positive slot count")
        try:
            # The period line adds every own call its reading may not count yet.
            start, bound = datetime.fromisoformat(meter["period_start"]), unpriced_call_usd(meter)
            watermark = own_calls_since(meter)
            day_start, _ = self.calendar.bounds(self.calendar.day(now))
        except (KeyError, TypeError, ValueError):
            return spend_allowed(meter, None, now, own_today=None, daily_usd=daily_usd,
                                 uncapped_until=uncapped_until)
        if start.tzinfo is None or bound is None:
            return spend_allowed(meter, None, now, own_today=None, daily_usd=daily_usd,
                                 uncapped_until=uncapped_until)
        line = sorted({source, *line_sources})
        try:
            with self._cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (",".join(line),))
                own: list[float] = []
                holds = 0.0  # The last query's: `source`'s own live holds.
                unbounded = 0
                for since, settled, sources in ((start, watermark, line), (day_start, day_start, [source])):
                    # A receipt with neither cost nor recorded bound counts at `bound`.
                    cur.execute("""SELECT """ + OWN_CALLS + """,
                        (SELECT coalesce(sum(hold_usd),0) FROM praxis.issue_ledger
                          WHERE hold_source=ANY(%s) AND lease_until>now())
                        + (SELECT coalesce(sum(hold_usd),0) FROM praxis.review_requests
                          WHERE hold_source=ANY(%s) AND lease_until>now()) AS holds""",
                                (*own_calls_params(bound, sources, since, settled), sources, sources))
                    row = cur.fetchone()
                    holds = float(row["holds"]) if row is not None else 0.0
                    own.append(float(row["calls"]) + holds if row is not None else 0.0)
                    unbounded = max(unbounded, int(row["unbounded"]) if row is not None else 0)
                if meter.get("own_receipts") is True and unbounded:
                    # The line's only reading is these receipts: one that cannot say what it cost at
                    # most leaves the line's spend unknown, never headroom.
                    return {"allowed": False, "reason": UNBOUNDED_RECEIPT}
                verdict = spend_allowed(meter, own[0], now, own_today=own[1], daily_usd=daily_usd,
                                        uncapped_until=uncapped_until)
                if hold is not None and verdict["allowed"] is True:
                    left, most = verdict["left_usd"], meter.get("max_call_usd")
                    # A draft's share is never below one worst-case request: else no slot could ever send.
                    floor = most if type(most) in (int, float) else 0.0
                    held = min(left, max((left + holds) / share, floor) if hold[1] is None else hold[1])
                    amount = 0.0 if verdict["uncapped"] else held
                    cur.execute("""UPDATE praxis.issue_ledger SET hold_source=%s,hold_usd=%s
                        WHERE claim_token=%s AND holder=%s AND lease_until>now() RETURNING issue""",
                                (source, amount, hold[0], ENGINE))
                    found = cur.fetchall()
                    # A review request's claim holds on its own row (`claim_request`).
                    cur.execute("""UPDATE praxis.review_requests SET hold_source=%s,hold_usd=%s
                        WHERE claim_token=%s AND stage='claimed' AND lease_until>now() RETURNING pull""",
                                (source, amount, hold[0]))
                    verdict["held_usd"] = held if found or cur.fetchall() else 0.0
        except psycopg2.Error:
            # The trace table (or its lock) unreadable: the row's own spend is unknown, never headroom.
            return spend_allowed(meter, None, now, own_today=None, daily_usd=daily_usd,
                                 uncapped_until=uncapped_until)
        return verdict

    def payment_refused(self, sources: list[str], since: datetime) -> dict[str, str]:
        """Each call source in `sources` whose newest call since `since` its provider refused for
        payment (`credit.PaymentRefused`, the receipt's error), with when: the one record admission
        passes a closed model over by (`run.Runner.refusals`), whichever step's call it was. A
        newer call of the source, answered or not, reopens it."""
        rows = self._execute("""SELECT DISTINCT ON (callsite) callsite, started_at, error_type
            FROM nousergon.llm_trace_v1 WHERE callsite=ANY(%s) AND started_at>=%s
            ORDER BY callsite, started_at DESC""", (sources, since))
        return {str(row["callsite"]): row["started_at"].isoformat() for row in rows
                if row["error_type"] == "PaymentRefused"}

    def release(self, token: str) -> None:
        """Drop a claim's spend hold once its step's receipts are recorded, or the step failed."""
        with self._cursor() as cur:
            cur.execute("UPDATE praxis.issue_ledger SET hold_usd=0 WHERE claim_token=%s", (token,))
            cur.execute("UPDATE praxis.review_requests SET hold_usd=0 WHERE claim_token=%s", (token,))
