from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from test_runner_ledger import ledger as ledger

from praxis.budget import evaluate
from praxis.ledger import Ledger

NOW = datetime(2026, 1, 4, tzinfo=UTC)


def meter(usage: int = 20, elapsed: int = 12) -> dict[str, Any]:
    return {"usage_percent": usage, "observed_at": NOW.isoformat(),
            "window_start": (NOW - timedelta(hours=elapsed)).isoformat(),
            "window_end": (NOW + timedelta(hours=168-elapsed)).isoformat(),
            "daily_allowance_points": 7, "max_age_seconds": 600,
            "pace_cap_percent": 80, "pace_hours": 120}


@pytest.mark.parametrize("elapsed,start,usage,stop,rule,allowed", [
    (60, 20, 39, 40, "pace", True),
    (12, 20, 26, 27, "daily_allowance", True),
    (12, 20, 27, 27, "daily_allowance", False),
    (60, 20, 40, 40, "pace", False),
    (150, 20, 80, 80, "pace", False),
    (150, 90, 96, 97, "daily_allowance", True),
    (150, 98, 100, 105, "daily_allowance", True),
])
def test_higher_stop_and_equality_boundary(
    elapsed: int, start: int, usage: int, stop: int, rule: str, allowed: bool
) -> None:
    row = meter(usage, elapsed)
    result = evaluate(row, {"start_usage": start, "window_start": row["window_start"]}, NOW)
    assert result["stop"] == stop
    assert result["rule"] == rule
    assert result["allowed"] is allowed
    assert result["pace_cap_percent"] == 80
    assert result["pace_hours"] == 120


def test_window_end_does_not_change_pace_slope() -> None:
    row = meter(39, 60)
    previous = {"start_usage": 20, "window_start": row["window_start"]}
    row["window_end"] = (NOW + timedelta(hours=400)).isoformat()
    assert evaluate(row, previous, NOW)["pace"] == 40


@pytest.mark.parametrize("change", [
    {"usage_percent": None}, {"usage_percent": float("nan")}, {"usage_percent": -1},
    {"observed_at": (NOW-timedelta(hours=1)).isoformat()},
    {"observed_at": (NOW+timedelta(hours=1)).isoformat()},
    {"window_end": NOW.isoformat()}, {"daily_allowance_points": None},
    {"pace_cap_percent": None}, {"pace_cap_percent": float("nan")}, {"pace_cap_percent": 101},
    {"pace_cap_percent": -1}, {"pace_cap_percent": True}, {"pace_hours": 0},
    {"pace_hours": -2}, {"pace_hours": float("inf")}, {"pace_hours": None},
])
def test_unknown_stale_or_invalid_usage_stops(change: dict[str, object]) -> None:
    row: dict[str, Any] = {**meter(), **change}
    assert evaluate(row, {"start_usage": 20, "window_start": row["window_start"]}, NOW)["allowed"] is False


@pytest.mark.parametrize("key", ["pace_cap_percent", "pace_hours"])
def test_missing_pace_config_stops(key: str) -> None:
    row = meter()
    del row[key]
    assert evaluate(row, {}, NOW)["allowed"] is False


def test_daily_start_does_not_rise_with_each_pass(ledger: Ledger) -> None:
    first = ledger.budget({"draft": meter()}, NOW)
    assert first["models"]["draft"]["start_usage"] == 20
    second = ledger.budget({"draft": meter(27)}, NOW)
    assert second["allowed"] is False
    assert second["models"]["draft"]["start_usage"] == 20
    stored = ledger.execute("SELECT budget_metrics FROM praxis.sweep_day")[0]["budget_metrics"]
    assert stored["draft"]["stop"] == 27
    assert stored["draft"]["rule"] == "daily_allowance"


def test_missing_model_records_stop(ledger: Ledger) -> None:
    assert ledger.budget({}, NOW)["allowed"] is False


def test_meter_window_changed_reconcile_daily_start_restarts_from_zero_not_a_day_long_stop() -> None:
    """Regression for the reason "meter window changed; reconcile daily start" (2026-12-11: a
    weekly reset inside the sweep day stranded a pace model until the day rolled). The frozen
    start belongs to a window that is gone, so the new window's start is 0: everything it has
    used was used today. That is the strictest true value, never the current reading."""
    row = meter(usage=3, elapsed=2)
    old = {"start_usage": 90, "window_start": (NOW - timedelta(days=7)).isoformat()}
    result = evaluate(row, old, NOW)
    assert result["allowed"] is True and result["start_usage"] == 0
    assert result["window_start"] == row["window_start"]
    assert result["window_reset_from"] == old["window_start"]
    over = evaluate(meter(usage=8, elapsed=2), old, NOW)
    assert over["allowed"] is False and over["stop"] == 7 and over["reason"] == "daily stop reached"
    again = evaluate(meter(usage=5, elapsed=2), {k: result[k] for k in ("start_usage", "window_start")}, NOW)
    assert again["start_usage"] == 0 and "window_reset_from" not in again
