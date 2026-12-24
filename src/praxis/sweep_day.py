"""Sweep-day calendar boundaries and run summaries."""
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal, NotRequired, TypedDict, cast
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


class SweepDayHeadline(TypedDict):
    status: Literal["ok", "attention", "error"]
    summary: str
    findings: list[dict[str, str]]
    metrics: NotRequired[dict[str, object]]


def run_headline(
    metrics: Mapping[str, object] | None, *, failed: bool, intake: Mapping[str, object] | None = None,
    extra_counts: Mapping[str, str] | None = None,
) -> SweepDayHeadline:
    """Summarize a measured sweep day, with optional required counts and their display labels."""
    extras = extra_counts or {}
    report: SweepDayHeadline = {
        "status": "error", "summary": "Praxis daily metrics unmeasured", "findings": [],
    }
    if isinstance(metrics, Mapping) and all(
        type(metrics.get(key)) is int for key in ("landed", "needs_fix", *extras)
    ):
        summary = [f"{metrics['landed']} items landed today"]
        if type(metrics.get("found_done")) is int:
            summary.append(f"{metrics['found_done']} found done")
        summary.append(f"{metrics['needs_fix']} need fixes")
        summary.extend(f"{metrics[key]} {label}" for key, label in extras.items())
        report["status"] = "error" if failed else "ok" if metrics["landed"] else "attention"
        report["summary"] = "; ".join(summary)
        report["metrics"] = {key: value for key, value in metrics.items() if key != "drafted_by"}

        drafted_by = metrics.get("drafted_by")
        landings = cast(dict[str, str], drafted_by) if isinstance(drafted_by, dict) else {}
        report["findings"] = [
            {"key": "landed", "detail": f"{item} drafted by {model or 'unknown'}"}
            for item, model in sorted(landings.items())
        ]
        if len(landings) != metrics["landed"] or any(model in ("", "unknown") for model in landings.values()):
            report["status"] = "error"
            report["summary"] += "; a landing names no drafter"

    if intake is not None:
        # The tick's intake report (`host.tick`): its outcome beside its counts, each a whole number.
        counts = {key: n for key, n in intake.items() if type(n) is int}
        details = (
            sorted(f"{reason}={count}" for reason, count in counts.items())
            if intake.get("outcome") == "ok" else [str(intake.get("error", "unknown"))]
        )
        report["findings"].append({
            "key": "intake", "detail": f"{intake.get('outcome', 'unknown')}: " + "; ".join(details),
        })
        if intake.get("outcome") != "ok":
            report["status"] = "error"
            report["summary"] += "; intake failed"
    return report

