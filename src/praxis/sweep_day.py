"""Configured local calendar days and dated config windows, as UTC instants."""
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class SweepCalendar:
    timezone_name: str = "UTC"
    start_hour: int = 0

    def __post_init__(self) -> None:
        ZoneInfo(self.timezone_name)
        if type(self.start_hour) is not int or not 0 <= self.start_hour < 24:
            raise ValueError("sweep start hour must be an integer from 0 through 23")

    def day(self, now: datetime) -> date:
        if now.tzinfo is None:
            raise ValueError("sweep clock requires an aware timestamp")
        local = now.astimezone(ZoneInfo(self.timezone_name))
        return local.date() - timedelta(days=local.hour < self.start_hour)

    def bounds(self, day: date) -> tuple[datetime, datetime]:
        zone = ZoneInfo(self.timezone_name)
        # Construct each local boundary separately: elapsed time can be 23 or 25 hours.
        return (datetime.combine(day, time(self.start_hour), zone).astimezone(UTC),
                datetime.combine(day + timedelta(days=1), time(self.start_hour), zone).astimezone(UTC))



def dated(standing: dict, window: dict | None, keys: set[str], now: datetime) -> dict:
    """`standing` with a dated window's `keys` applied while its aware `until` has not passed, so
    a one-day setting reverts with no edit. A malformed window is a configuration error."""
    if window is None:
        return standing
    until = datetime.fromisoformat(window["until"])
    if until.tzinfo is None or not set(window) - {"until"} <= keys:
        raise ValueError(f"a dated window needs an aware until and may change only {sorted(keys)}")
    return {**standing, **{k: v for k, v in window.items() if k != "until"}} if now < until else standing
