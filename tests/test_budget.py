from datetime import UTC, datetime, timedelta

import pytest
from test_runner_ledger import ledger  # noqa: F401

from praxis.budget import evaluate

NOW = datetime(2026, 1, 4, tzinfo=UTC)


def meter(usage=20, elapsed=12):
    return {"usage_percent": usage, "observed_at": NOW.isoformat(),
            "window_start": (NOW - timedelta(hours=elapsed)).isoformat(),
            "window_end": (NOW + timedelta(hours=168-elapsed)).isoformat(),
            "daily_allowance_points": 7, "max_age_seconds": 600}


@pytest.mark.parametrize("elapsed,start,usage,stop,rule,allowed", [
    (84, 20, 49, 50, "pace", True),
    (12, 20, 26, 27, "daily_allowance", True),
    (12, 20, 27, 27, "daily_allowance", False),
    (84, 20, 50, 50, "pace", False),
])
def test_higher_stop_and_equality_boundary(elapsed, start, usage, stop, rule, allowed):
    row = meter(usage, elapsed)
    result = evaluate(row, {"start_usage": start, "window_start": row["window_start"]}, NOW)
    assert result["stop"] == stop
    assert result["rule"] == rule
    assert result["allowed"] is allowed


@pytest.mark.parametrize("change", [
    {"usage_percent": None}, {"usage_percent": float("nan")}, {"usage_percent": -1},
    {"observed_at": (NOW-timedelta(hours=1)).isoformat()},
    {"observed_at": (NOW+timedelta(hours=1)).isoformat()},
    {"window_end": NOW.isoformat()}, {"daily_allowance_points": None},
])
def test_unknown_stale_or_invalid_usage_stops(change):
    row = {**meter(), **change}
    assert evaluate(row, {"start_usage": 20, "window_start": row["window_start"]}, NOW)["allowed"] is False


def test_daily_start_does_not_rise_with_each_pass(ledger):  # noqa: F811
    first = ledger.budget({"draft": meter()}, NOW)
    assert first["models"]["draft"]["start_usage"] == 20
    second = ledger.budget({"draft": meter(27)}, NOW)
    assert second["allowed"] is False
    assert second["models"]["draft"]["start_usage"] == 20
    stored = ledger._execute("SELECT budget_metrics FROM praxis.sweep_day")[0]["budget_metrics"]
    assert stored["draft"]["stop"] == 27
    assert stored["draft"]["rule"] == "daily_allowance"


def test_missing_model_records_stop(ledger):  # noqa: F811
    assert ledger.budget({}, NOW)["allowed"] is False
