"""Build budget meters from the operator's published readings and evaluate spend and pacing admission.

The operator's configuration (`records.BudgetInputs`) names each reading and line.
"""
import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, TypeGuard, cast

from praxis.records import BudgetInputs, CreditLine, SpendLine
from praxis.store import Store, read_json


def _nonneg_number(value: object) -> TypeGuard[int | float]:
    return (isinstance(value, (int, float)) and type(value) in (int, float)
            and math.isfinite(value) and value >= 0)


Record = Mapping[str, object]
Meter = dict[str, object]


def meters(codex: Record, credit: Record, credit_start: str | None, pacing: Record) -> dict[str, Meter]:
    """Build the draft and review pacing meters. An unknown credit window has no review meter."""
    if credit_start is not None and datetime.fromisoformat(credit_start).tzinfo is None:
        raise ValueError("credit window start requires a timezone")
    common = {key: pacing.get(key) for key in ("pace_cap_percent", "pace_hours", "daily_allowance_points")}
    week = cast(Record, codex.get("weekly") or {})
    meter = cast(Record, codex.get("meter") or {})
    # Republishing a sample does not make the observation newer.
    measured = meter.get("confidence") == "measured" and meter.get("stale") is False
    draft: Meter = {}
    if week and measured:
        draft = {**common, "max_age_seconds": 7200, "usage_percent": week.get("used_percent"),
                 "observed_at": meter.get("observed_at"), "window_start": week.get("week_start"),
                 "window_end": week.get("resets_at")}
    review: Meter = {}
    ceiling = credit.get("ceiling_microusd")
    spent, reserved = credit.get("spent_microusd"), credit.get("reserved_microusd")
    if (credit_start is not None and credit.get("route") == "api" and type(ceiling) is int and ceiling > 0
            and type(spent) is int and type(reserved) is int and min(spent, reserved) >= 0):
        review = {**common, "max_age_seconds": 900, "usage_percent": 100 * (spent + reserved) / ceiling,
                  "observed_at": credit.get("generated_at"), "window_start": credit_start,
                  "window_end": credit.get("expires_at")}
    return {"draft": draft, "review": review}


def _month_bounds(year: int, month: int, day: int = 1) -> tuple[datetime, datetime]:
    return (datetime(year, month, day, tzinfo=UTC),
            datetime(year + (month == 12), month % 12 + 1, day, tzinfo=UTC))


def spend_meter(line: SpendLine, spent_usd: object, observed_at: object, start: datetime,
                end: datetime) -> Meter:
    """Build a dollar meter. Missing or invalid figures leave the meter unknown."""
    if (not _nonneg_number(spent_usd) or not isinstance(observed_at, str)
            or start.tzinfo is None or not start < end):
        return {}
    return {"line_usd": float(line["monthly_line_usd"]), "reserve_usd": float(line["reserve_usd"]),
            "spent_usd": float(spent_usd), "max_age_seconds": int(line["max_age_hours"] * 3600),
            "period_start": start.isoformat(), "period_end": end.isoformat(), "observed_at": observed_at}


def unpriced_call_usd(meter: Mapping[str, Any]) -> float | None:
    """What an own call whose receipt has neither cost nor bound counts at (`ledger_spend.OWN_CALLS`'s
    fallback): the meter's next-call bound, the smallest call its route can make, which the budget
    adapter sets (`adapters.GitAdapters.budget`). Admission (`Ledger.spend`) and the measurement pass
    (`metrics.budget_used`, from the figure admission recorded) both read it here. None when the
    meter carries none: such a call's spend is then unknown."""
    value: object = meter.get("next_call_usd")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def own_calls_since(meter: Mapping[str, Any]) -> datetime:
    """The settle watermark of a dollar meter's own calls: every own call in the period that had not
    settled by it adds to the reading (`ledger_spend.OWN_CALLS`). A provider's reading (a bill or a rollup)
    counts calls settled before it was observed, so its `observed_at` (2026-12-23: adding the
    month's calls to a bill that held them read the line near double); a call running across the
    poll may then count twice, erring high. An own-receipts line reads zero, so its period start. A
    reading time that is not an aware instant gives the period start: overcounting is never
    headroom. Admission (`Ledger.spend`) and the measurement pass (`metrics.budget_used`) read it."""
    start = datetime.fromisoformat(str(meter["period_start"]))
    try:
        observed = datetime.fromisoformat(str(meter.get("observed_at")))
    except ValueError:
        return start
    if meter.get("own_receipts") is True or observed.tzinfo is None:
        return start
    return max(start, observed)


def dollar_meter_current(meter: Mapping[str, Any], now: datetime) -> bool:
    """Whether a dollar meter's reading may be used at `now`: its line, spend and max age known, its
    period an aware span holding `now`, and its reading no older than its max age. The one freshness
    rule of admission (`spend_allowed`) and the measurement pass (`metrics.budget_used`): a stale or
    malformed reading is unknown, never a spend figure (Codex on PR 200: a retained bill read as
    current on the page after its collector stopped)."""
    try:
        if not all(_nonneg_number(meter.get(k)) for k in ("line_usd", "spent_usd", "max_age_seconds")):
            return False
        start, end, observed = (datetime.fromisoformat(str(meter[k])) for k in (
            "period_start", "period_end", "observed_at"))
    except (KeyError, ValueError):
        return False
    if any(t.tzinfo is None for t in (start, end, observed, now)) or end <= start:
        return False
    return start <= now < end and 0 <= (now - observed).total_seconds() <= meter["max_age_seconds"]


def billing_meter(line: SpendLine, reading: Record, now: datetime) -> Meter:
    """Build a meter from the provider's billed cents for the current UTC calendar month."""
    cents = reading.get("total_cents")
    if "error" in reading or reading.get("period") != now.strftime("%Y.%m") or type(cents) is not int:
        return {}
    return spend_meter(line, cents / 100, reading.get("fetched_at"), *_month_bounds(now.year, now.month))


def rollup_meter(line: SpendLine, rollup: object, now: datetime) -> Meter:
    """Build a meter from the month's cost rollup: its row for the line's provider, when that row is
    a clean month-to-date reading of the current UTC calendar month."""
    period = now.astimezone(UTC).strftime("%Y-%m")
    doc: Record = cast(Record, rollup) if isinstance(rollup, dict) else {}
    rows = doc.get("providers")
    row = next((cast(Record, r) for r in cast(list[object], rows if isinstance(rows, list) else [])
                if isinstance(r, dict) and cast(Record, r).get("key") == line.get("provider")), None)
    if doc.get("period") != period or row is None or row.get("status") != "ok":
        return {}
    return spend_meter(line, row.get("mtd_cost_usd"), doc.get("as_of"), *_month_bounds(now.year, now.month))


def own_receipts_meter(line: SpendLine, now: datetime) -> Meter:
    """A line on Praxis's exclusive credential (`records._own_receipts`): no other consumer spends on
    it, so its reading of others' spend is zero, observed now. The row's own spend is its receipts'
    `cost_usd_estimate` in the period, which admission adds from the trace table (`Ledger.spend`),
    an unpriced call at the bound its receipt recorded; a receipt with neither, or an unreadable
    trace table, leaves the row stopped there (`own_receipts` marks the meter for that refusal)."""
    meter = spend_meter(line, 0.0, now.isoformat(), *_month_bounds(now.year, now.month))
    return {**meter, "own_receipts": True} if meter else meter


def credit_start(snapshot: Record, line: CreditLine) -> str | None:
    """The start of the credit line's period the ledger snapshot names (`<name>-YYYY-MM`), when the
    snapshot carries the line's ceiling and that period's end; else None (no review meter)."""
    named = re.fullmatch(r".+-([0-9]{4})-(0[1-9]|1[0-2])", str(snapshot.get("tranche")))
    try:
        expires = datetime.fromisoformat(str(snapshot.get("expires_at")))
    except ValueError:
        return None
    if named is None or snapshot.get("ceiling_microusd") != line["ceiling_microusd"]:
        return None
    start, end = _month_bounds(int(named[1]), int(named[2]), line["period_start_day"])
    return start.isoformat() if expires == end else None


def host_meters(inputs: BudgetInputs, store: Store, now: datetime) -> dict[str, Meter]:
    """Every meter the budget step reports, by model row: the plan's draft window and the credit
    line's review window (`meters`), and each dollar line. One unreadable reading leaves only its
    own meter unknown; nothing unread is headroom."""
    def read(url: str) -> Record:
        try:
            doc = read_json(store, url)
        except Exception:  # noqa: BLE001 - an unreadable reading is an unknown meter, never headroom.
            return {}
        return cast(Record, doc) if isinstance(doc, dict) else {}

    prepaid = inputs.get("credit")
    credit: Record = read(prepaid["snapshot"]) if prepaid else {}
    start = credit_start(credit, prepaid) if prepaid else None
    result = meters(read(inputs["plan_usage"]), credit, start, inputs["pacing"])
    if prepaid is None:
        del result["review"]
    for name, line in inputs["lines"].items():
        match line["source"]:
            case "provider_billing":
                result[name] = billing_meter(line, read(line.get("reading", "")), now)
            case "expense_rollup":
                result[name] = rollup_meter(line, read(f"{line.get('reading', '')}{now:%Y-%m}.json"), now)
            case "own_receipts":
                result[name] = own_receipts_meter(line, now)
    return result


def evaluate(meter: dict[str, Any], previous: dict[str, Any], now: datetime) -> dict[str, Any]:
    result = {"allowed": False, "reason": "unknown or invalid usage",
              "start_usage": previous.get("start_usage"), "window_start": previous.get("window_start")}
    try:
        usage, allowance, age_limit, pace_cap, pace_hours = (meter[k] for k in (
            "usage_percent", "daily_allowance_points", "max_age_seconds", "pace_cap_percent", "pace_hours"))
        # A new meter window (a weekly reset inside the sweep day) makes the frozen start a
        # reading of a window that no longer exists. Everything the new window has used was used
        # since it began, inside this day, so its start is 0: the strictest true value, never
        # the forgiving current reading. Refusing until the day rolled stranded the model for
        # up to a whole sweep day after every reset.
        moved = previous.get("window_start") not in (None, meter["window_start"])
        start = 0 if moved else usage if previous.get("start_usage") is None else previous["start_usage"]
        for value in (usage, allowance, age_limit, start, pace_cap, pace_hours):
            if type(value) not in (int, float) or not math.isfinite(value):
                return result
        if not (0 <= usage <= 100 and 0 <= start <= 100 and 0 <= allowance <= 100 and age_limit > 0
                and 0 <= pace_cap <= 100 and pace_hours > 0):
            return result
        observed, window_start, window_end = (datetime.fromisoformat(meter[k]) for k in (
            "observed_at", "window_start", "window_end"))
        if any(t.tzinfo is None for t in (observed, window_start, window_end, now)):
            return result
        if not (0 <= (now-observed).total_seconds() <= age_limit and window_start <= now < window_end):
            return result
        pace = min(pace_cap, pace_cap * ((now-window_start).total_seconds() / 3600) / pace_hours)
        daily = start + allowance
        stop = max(pace, daily)
        return {"allowed": usage < stop, "reason": "within stop" if usage < stop else "daily stop reached",
                "start_usage": start, "usage_percent": usage, "pace": pace, "stop": stop,
                "rule": "pace" if pace >= daily else "daily_allowance",
                "pace_cap_percent": pace_cap, "pace_hours": pace_hours,
                "window_start": meter["window_start"], "observed_at": meter["observed_at"],
                **({"window_reset_from": previous["window_start"]} if moved else {})}
    except (KeyError, ValueError, TypeError, OverflowError):
        return result


def spend_allowed(meter: dict[str, Any], own_spent: float | None, now: datetime, *,
                  own_today: float | None = None, daily_usd: float | None = None,
                  uncapped_until: datetime | None = None) -> dict[str, Any]:
    """A dollar line per period and a daily line: the period line less every known spend and the
    next call's bound must still cover the reserve, and today's own spend plus that bound must fit
    the daily line. Any missing, stale or malformed field stops it. With no `daily_usd` the daily
    line is the period line spread evenly over the period's days, so the line has one home.

    `spent_usd` is the operator's reading of other consumers of the same line; `own_spent` and
    `own_today` are this model's own recorded spend in the period and in the sweep day (an
    unpriced call counts at its bound).

    Before an operator's dated `uncapped_until`, neither line stops the model and the headroom is
    unbounded, but every figure must still be known: an unknown, stale or malformed meter stops it
    exactly as with the lines. At `uncapped_until` the lines apply again with no edit.
    """
    result: dict[str, Any] = {"allowed": False, "reason": "unknown or invalid spend meter"}
    try:
        line, reserve, spent, nxt, age = (meter[k] for k in (
            "line_usd", "reserve_usd", "spent_usd", "next_call_usd", "max_age_seconds"))
        if not (_nonneg_number(line) and _nonneg_number(reserve) and _nonneg_number(spent)
                and _nonneg_number(nxt) and _nonneg_number(age)
                and _nonneg_number(own_spent) and _nonneg_number(own_today)
                and (daily_usd is None or _nonneg_number(daily_usd))):
            return result
        start, end, observed = (datetime.fromisoformat(meter[k]) for k in (
            "period_start", "period_end", "observed_at"))
        if any(t.tzinfo is None for t in (start, end, observed, now)) or end <= start:
            return result
        if daily_usd is None:
            daily_usd = line / ((end - start).total_seconds() / 86400)
        if not (dollar_meter_current(meter, now) and nxt > 0):
            return result
        if uncapped_until is not None and uncapped_until.tzinfo is None:
            return result
        period = line - spent - own_spent - nxt >= reserve
        today = own_today + nxt <= daily_usd
        reason = ("within line" if period and today else "daily stop reached" if period
                  else "period line reached")
        left = min(daily_usd - own_today, line - spent - own_spent - reserve)
        uncapped = uncapped_until is not None and now < uncapped_until
        if uncapped and uncapped_until is not None:
            period, today, left = True, True, math.inf
            reason = f"uncapped until {uncapped_until.isoformat()}"
        return {"allowed": period and today, "reason": reason, "left_usd": max(left, 0.0),
                "line_usd": line, "spent_usd": spent, "own_spent_usd": own_spent,
                "own_today_usd": own_today, "daily_usd": daily_usd,
                "next_call_usd": nxt, "reserve_usd": reserve, "uncapped": uncapped,
                "period_start": meter["period_start"],
                "period_end": meter["period_end"], "observed_at": meter["observed_at"]}
    except (KeyError, TypeError, ValueError, OverflowError):
        return result
