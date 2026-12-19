"""Build budget meters from supplied records and evaluate spend and pacing admission."""
import math
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, time
from typing import Any, TypeGuard, cast


def _nonneg_number(value: object) -> TypeGuard[int | float]:
    return (isinstance(value, (int, float)) and type(value) in (int, float)
            and math.isfinite(value) and value >= 0)


Record = Mapping[str, object]
Meter = dict[str, object]
Outside = Callable[[str, str], float | None]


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


def credit_period_start(credit: Record, *, period_start_day: int, ceiling_microusd: int,
                        period_prefix: str) -> str | None:
    """Return the start of the configured monthly period named by a matching credit snapshot."""
    identity = credit.get("tranche")
    if (type(period_start_day) is not int or not 1 <= period_start_day <= 28
            or type(ceiling_microusd) is not int or ceiling_microusd <= 0
            or credit.get("ceiling_microusd") != ceiling_microusd
            or not isinstance(identity, str) or not identity.startswith(period_prefix)):
        return None
    try:
        month = datetime.strptime(identity.removeprefix(period_prefix), "%Y-%m")
        start, end = _month_bounds(month.year, month.month, period_start_day)
        expiry = datetime.fromisoformat(str(credit.get("expires_at")).replace("Z", "+00:00"))
    except ValueError:
        return None
    return start.isoformat() if identity == f"{period_prefix}{start:%Y-%m}" and expiry == end else None


def spend_meter(pool: Record, spent_usd: object, observed_at: object, start: datetime, end: datetime,
                max_age_seconds: int) -> Meter:
    """Build a dollar meter. Missing or invalid figures leave the meter unknown."""
    sweep = pool.get("sweep")
    reserve = cast(Record, sweep).get("reserve_usd", 0.0) if isinstance(sweep, dict) else 0.0
    line = pool.get("monthly_line_usd")
    if (not (_nonneg_number(line) and _nonneg_number(reserve) and _nonneg_number(spent_usd))
            or not isinstance(observed_at, str) or start.tzinfo is None or not start < end):
        return {}
    return {"line_usd": float(line), "reserve_usd": float(reserve), "spent_usd": float(spent_usd),
            "max_age_seconds": max_age_seconds, "period_start": start.isoformat(),
            "period_end": end.isoformat(), "observed_at": observed_at}


def deepinfra_meter(pool: Record, reading: Record, now: datetime) -> Meter:
    """Build a meter from the provider's billed cents for the current UTC calendar month."""
    cents = reading.get("total_cents")
    if "error" in reading or reading.get("period") != now.strftime("%Y.%m") or type(cents) is not int:
        return {}
    start, end = _month_bounds(now.year, now.month)
    return spend_meter(pool, cents / 100, reading.get("fetched_at"), start, end, 7200)


def deepseek_meter(pool: Record, rollup: object, now: datetime, *,
                   normalize_rollup: Callable[[object, str], Record]) -> Meter:
    """Build a meter using the operator's rollup normalizer for the current UTC calendar month."""
    reading = normalize_rollup(rollup, now.astimezone(UTC).strftime("%Y-%m"))
    hours = pool.get("meter_max_age_hours")
    if "refused" in reading or type(hours) not in (int, float) or not 0 < cast(float, hours) <= 48:
        return {}
    start, end = _month_bounds(now.year, now.month)
    return spend_meter(pool, reading.get("meter_mtd_usd"), reading.get("meter_as_of"), start, end,
                       int(cast(float, hours) * 3600))


def period_line(pool: Record, now: datetime) -> object:
    """Use the dated line up to the prepaid balance, then revert to the standing line at expiry."""
    window = pool.get("line_until")
    if window is None:
        return pool.get("monthly_line_usd")
    try:
        dated = cast(Record, window)
        until = datetime.fromisoformat(str(dated["until"]))
        line, balance = dated["monthly_line_usd"], cast(Record, pool["adhoc"])["balance_usd"]
    except (KeyError, TypeError, ValueError):
        return None
    if (set(dated) != {"monthly_line_usd", "until"} or until.tzinfo is None
            or not (_nonneg_number(line) and line > 0 and _nonneg_number(balance) and balance > 0)):
        return None
    return min(line, balance) if now < until else pool.get("monthly_line_usd")


def no_outside(start: str, end: str) -> float | None:
    """An unavailable outside-spend reading is unknown."""
    return None


def gemini_meter(pool: Record, period: tuple[date, date] | None, spent: object,
                 now: datetime, *, outside: Outside) -> Meter:
    """Combine same-period ledger and outside spend against the dated or standing line."""
    if period is None:
        return {}
    start, end = (datetime.combine(day, time(), UTC) for day in period)
    line = period_line(pool, now)
    others = outside(start.isoformat(), end.isoformat())
    if line is None or others is None or type(spent) not in (int, float):
        return {}
    return spend_meter({**pool, "monthly_line_usd": line}, cast(float, spent) + others, now.isoformat(),
                       start, end, 900)


def gemini_line(now: datetime, *,
                read: Callable[[], tuple[Record, tuple[date, date] | None, object]],
                outside: Outside) -> Meter:
    """Build the Gemini meter from supplied pool and ledger data. Read failures leave it unknown."""
    try:
        pool, period, spent = read()
        return gemini_meter(pool, period, spent, now, outside=outside)
    except Exception:  # noqa: BLE001 - a failed reading leaves the meter unknown.
        return {}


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
        if not (start <= now < end and 0 <= (now - observed).total_seconds() <= age and nxt > 0):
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
