"""Deterministic percentage pacing from fresh meter records and a frozen daily start."""
import math
from datetime import UTC, datetime
from typing import Any


def credit_allowed(state: dict[str, Any], *, reserve: int, bound: int) -> bool:
    """A fresh custodial snapshot must cover this request and the operator's reserve.

    The proxy still atomically reserves the call: this check never replaces its ceiling.
    No subscription or paid-route fallback is an admissible credit state.
    """
    try:
        ceiling, spent, pending, available = (state[k] for k in (
            "ceiling_microusd", "spent_microusd", "reserved_microusd", "available_microusd"))
        if any(type(v) is not int or v < 0 for v in (ceiling, spent, pending, available, reserve, bound)):
            return False
        expiry = datetime.fromisoformat(state["expires_at"])
        return (state["route"] == "api" and ceiling > 0 and bound > 0 and expiry.tzinfo is not None
                and datetime.now(UTC) < expiry and available == ceiling - spent - pending
                and available > reserve and bound <= available - reserve)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def evaluate(meter: dict[str, Any], previous: dict[str, Any], now: datetime) -> dict[str, Any]:
    result = {"allowed": False, "reason": "unknown or invalid usage",
              "start_usage": previous.get("start_usage"), "window_start": previous.get("window_start")}
    try:
        usage = meter["usage_percent"]
        allowance = meter["daily_allowance_points"]
        age_limit = meter["max_age_seconds"]
        pace_cap = meter["pace_cap_percent"]
        pace_hours = meter["pace_hours"]
        start = previous.get("start_usage")
        if start is None:
            start = usage
        for value in (usage, allowance, age_limit, start, pace_cap, pace_hours):
            if type(value) not in (int, float) or not math.isfinite(value):
                return result
        if not (0 <= usage <= 100 and 0 <= start <= 100 and 0 <= allowance <= 100 and age_limit > 0):
            return result
        if not (0 <= pace_cap <= 100 and pace_hours > 0):
            return result
        observed = datetime.fromisoformat(meter["observed_at"])
        window_start = datetime.fromisoformat(meter["window_start"])
        window_end = datetime.fromisoformat(meter["window_end"])
        if any(t.tzinfo is None for t in (observed, window_start, window_end, now)):
            return result
        if not (0 <= (now-observed).total_seconds() <= age_limit and window_start <= now < window_end):
            return result
        if previous.get("window_start") not in (None, meter["window_start"]):
            return {**result, "reason": "meter window changed; reconcile daily start"}
        pace = min(pace_cap, pace_cap * ((now-window_start).total_seconds() / 3600) / pace_hours)
        daily = start + allowance
        stop = max(pace, daily)
        return {"allowed": usage < stop, "reason": "within stop" if usage < stop else "daily stop reached",
                "start_usage": start, "usage_percent": usage, "pace": pace, "stop": stop,
                "rule": "pace" if pace >= daily else "daily_allowance",
                "pace_cap_percent": pace_cap, "pace_hours": pace_hours,
                "window_start": meter["window_start"], "observed_at": meter["observed_at"]}
    except (KeyError, ValueError, TypeError, OverflowError):
        return result


def spend_allowed(meter: dict[str, Any], own_spent: float | None, now: datetime, *,
                  own_today: float | None = None, daily_usd: float | None = None) -> dict[str, Any]:
    """A dollar line per period and a daily line: the period line less every known spend and the
    next call's bound must still cover the reserve, and today's own spend plus that bound must fit
    the daily line. Any missing, stale or malformed field, a missing daily line included, stops it.

    `spent_usd` is the operator's reading of other consumers of the same line; `own_spent` and
    `own_today` are this model's own recorded spend in the period and in the sweep day (an
    unpriced call counts at its bound).
    """
    result: dict[str, Any] = {"allowed": False, "reason": "unknown or invalid spend meter"}
    try:
        line, reserve, spent, nxt, age = (meter[k] for k in (
            "line_usd", "reserve_usd", "spent_usd", "next_call_usd", "max_age_seconds"))
        values = (line, reserve, spent, nxt, age, own_spent, own_today, daily_usd)
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
            return result
        start, end, observed = (datetime.fromisoformat(meter[k]) for k in (
            "period_start", "period_end", "observed_at"))
        if any(t.tzinfo is None for t in (start, end, observed, now)):
            return result
        if not (start <= now < end and 0 <= (now - observed).total_seconds() <= age and nxt > 0):
            return result
        period = line - spent - own_spent - nxt >= reserve
        today = own_today + nxt <= daily_usd
        reason = ("within line" if period and today else "daily stop reached" if period
                  else "period line reached")
        left = min(daily_usd - own_today, line - spent - own_spent - reserve)
        return {"allowed": period and today, "reason": reason, "left_usd": max(left, 0.0),
                "line_usd": line, "spent_usd": spent, "own_spent_usd": own_spent,
                "own_today_usd": own_today, "daily_usd": daily_usd,
                "next_call_usd": nxt, "reserve_usd": reserve, "period_start": meter["period_start"],
                "period_end": meter["period_end"], "observed_at": meter["observed_at"]}
    except (KeyError, TypeError, ValueError, OverflowError):
        return result
