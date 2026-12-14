"""Deterministic percentage pacing from fresh meter records and a frozen daily start."""
import math
from datetime import datetime
from typing import Any, TypeGuard


def _nonneg_number(value: object) -> TypeGuard[int | float]:
    return (isinstance(value, (int, float)) and type(value) in (int, float)
            and math.isfinite(value) and value >= 0)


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
