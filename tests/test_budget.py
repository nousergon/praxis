from datetime import UTC, datetime, timedelta

import pytest
from test_runner_ledger import ledger  # noqa: F401

from praxis.budget import evaluate

NOW = datetime(2026, 1, 4, tzinfo=UTC)


def meter(usage=20, elapsed=12):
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
def test_higher_stop_and_equality_boundary(elapsed, start, usage, stop, rule, allowed):
    row = meter(usage, elapsed)
    result = evaluate(row, {"start_usage": start, "window_start": row["window_start"]}, NOW)
    assert result["stop"] == stop
    assert result["rule"] == rule
    assert result["allowed"] is allowed
    assert result["pace_cap_percent"] == 80
    assert result["pace_hours"] == 120


def test_window_end_does_not_change_pace_slope():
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
def test_unknown_stale_or_invalid_usage_stops(change):
    row = {**meter(), **change}
    assert evaluate(row, {"start_usage": 20, "window_start": row["window_start"]}, NOW)["allowed"] is False


@pytest.mark.parametrize("key", ["pace_cap_percent", "pace_hours"])
def test_missing_pace_config_stops(key):
    row = meter()
    del row[key]
    assert evaluate(row, {}, NOW)["allowed"] is False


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
