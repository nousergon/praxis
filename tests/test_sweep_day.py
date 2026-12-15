from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from test_runner_ledger import ledger as ledger
from test_runner_ledger import set_history

from praxis.ledger import Issue, Ledger
from praxis.sweep_day import SweepCalendar


@pytest.mark.parametrize("day,hours,start,end", [
    (date(2026, 3, 7), 23, "2026-03-08T03:00:00+00:00", "2026-03-09T02:00:00+00:00"),
    (date(2026, 10, 31), 25, "2026-11-01T02:00:00+00:00", "2026-11-02T03:00:00+00:00"),
])
def test_local_evening_boundary_survives_dst(day: date, hours: int, start: str, end: str) -> None:
    calendar = SweepCalendar("America/Los_Angeles", 19)
    first, last = calendar.bounds(day)
    assert first == datetime.fromisoformat(start)
    assert last == datetime.fromisoformat(end)
    assert (last-first).total_seconds() == hours * 3600
    assert calendar.day(first - timedelta(microseconds=1)) == day - timedelta(days=1)
    assert calendar.day(first) == day
    assert calendar.day(last - timedelta(microseconds=1)) == day
    assert calendar.day(last) == day + timedelta(days=1)


@pytest.mark.parametrize("day", [date(2026, 3, 7), date(2026, 10, 31)])
def test_budget_start_frozen_across_dst_until_next_local_boundary(ledger: Ledger, day: date) -> None:
    ledger.calendar = SweepCalendar("America/Los_Angeles", 19)
    start, end = ledger.calendar.bounds(day)
    window_start = start - timedelta(days=2)

    def check(now: datetime, usage: int) -> dict[str, Any]:
        meter: dict[str, Any] = {
            "usage_percent": usage, "observed_at": now.isoformat(),
            "window_start": window_start.isoformat(), "window_end": (end+timedelta(days=4)).isoformat(),
            "daily_allowance_points": 7, "max_age_seconds": 600,
            "pace_cap_percent": 80, "pace_hours": 120,
        }
        result: dict[str, Any] = ledger.budget({"draft": meter}, now)["models"]["draft"]
        return result

    assert check(start + timedelta(minutes=20), 20)["start_usage"] == 20
    assert check(start + timedelta(hours=10), 30)["start_usage"] == 20
    assert check(end - timedelta(seconds=1), 40)["start_usage"] == 20
    assert check(end + timedelta(minutes=20), 40)["start_usage"] == 40
    rows = ledger.execute("SELECT day,day_start,budget_metrics FROM praxis.sweep_day ORDER BY day")
    assert [(r["day"], r["day_start"]) for r in rows] == [(day, start), (day+timedelta(days=1), end)]
    assert [r["budget_metrics"]["draft"]["start_usage"] for r in rows] == [20, 40]


def test_calendar_requires_aware_time_and_valid_hour() -> None:
    with pytest.raises(ValueError):
        SweepCalendar("UTC", 24)
    with pytest.raises(ValueError):
        SweepCalendar("UTC", True)
    with pytest.raises(ValueError):
        SweepCalendar("UTC", 0).day(datetime(2026, 1, 1))
    assert SweepCalendar("UTC", 0).day(datetime(2026, 1, 1, tzinfo=UTC)) == date(2026, 1, 1)


@pytest.mark.parametrize("day", [date(2026, 3, 7), date(2026, 10, 31)])
def test_daily_metrics_use_same_half_open_dst_window(ledger: Ledger, day: date) -> None:
    ledger.calendar = SweepCalendar("America/Los_Angeles", 19)
    start, end = ledger.calendar.bounds(day)
    for number, at in enumerate((start-timedelta(seconds=1), start, end-timedelta(seconds=1), end), 1):
        ledger.admit(Issue(
            repo="example/project", issue=number, files=["src/example.py"],
            checks=["python -m pytest"], acceptance=["Returns the expected result"],
            visibility="public", complexity="low",
        ))
        ledger.execute("UPDATE praxis.issue_ledger SET stage='landed' WHERE issue=%s", (number,))
        set_history(ledger, "example/project", number,
                    [{"stage": "claimed", "at": at.isoformat()}])
    report = ledger.publish_daily(day, old_engine_lines=1, package_lines=1, agent_lanes=())
    assert report["landed"] == 2
    assert report["claimed"] == 2
    row = ledger.execute("SELECT day,day_start FROM praxis.sweep_day")[0]
    assert row == {"day": day, "day_start": start}
