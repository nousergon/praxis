"""Contract tests for the input records consumed by budget meter builders."""
import ast
import re
import sys
import tomllib
from datetime import UTC, date, datetime
from importlib.metadata import packages_distributions
from pathlib import Path
from typing import cast

import pytest

from praxis import budget

NOW = datetime(2031, 12, 14, 15, tzinfo=UTC)
PACING = {"pace_cap_percent": 80, "pace_hours": 120, "daily_allowance_points": 7}
POOL = {"monthly_line_usd": 37.0, "sweep": {"reserve_usd": 0.75}}
CREDIT = {
    "route": "api", "tranche": "example-2031-12", "ceiling_microusd": 120,
    "spent_microusd": 36, "reserved_microusd": 12, "generated_at": NOW.isoformat(),
    "expires_at": "2032-01-09T00:00:00Z",
}
WEEK = {"used_percent": 31, "week_start": "2031-12-08T00:00:00Z", "resets_at": "2031-12-15T00:00:00Z"}
OBSERVATION = {"confidence": "measured", "stale": False, "observed_at": "2031-12-14T12:00:00Z"}
PERIOD = date(2031, 12, 9), date(2032, 1, 9)


def test_budget_imports_only_public_dependencies() -> None:
    path = Path(budget.__file__)
    module = ast.parse(path.read_text())
    project = path.parents[2] / "pyproject.toml"
    dependencies = cast(list[str], tomllib.loads(project.read_text())["project"]["dependencies"])
    declared = {re.split(r"[^\w.-]", requirement, maxsplit=1)[0].replace("_", "-")
                for requirement in dependencies}
    allowed = sys.stdlib_module_names | {"praxis"} | {
        package for package, distributions in packages_distributions().items()
        if any(distribution.replace("_", "-") in declared for distribution in distributions)
    }
    imported: set[str] = set()
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            imported.update(alias.name.partition(".")[0] for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.level <= 1
            imported.add("praxis" if node.level else (node.module or "").partition(".")[0])
    assert imported <= allowed, imported - allowed


def test_pacing_meters_keep_the_original_observation_and_the_reserved_credit() -> None:
    result = budget.meters(
        {"weekly": WEEK, "meter": OBSERVATION, "utc": NOW.isoformat()},
        CREDIT, "2031-12-09T00:00:00Z", PACING,
    )
    assert result == {
        "draft": {**PACING, "max_age_seconds": 7200, "usage_percent": 31,
                  "observed_at": OBSERVATION["observed_at"], "window_start": WEEK["week_start"],
                  "window_end": WEEK["resets_at"]},
        "review": {**PACING, "max_age_seconds": 900, "usage_percent": 40,
                   "observed_at": NOW.isoformat(), "window_start": "2031-12-09T00:00:00Z",
                   "window_end": CREDIT["expires_at"]},
    }
    assert budget.evaluate(result["draft"], {}, NOW)["reason"] == "unknown or invalid usage"


@pytest.mark.parametrize("reading", [None, {}, {"confidence": "unknown"}, {**OBSERVATION, "stale": True}])
def test_missing_unmeasured_or_stale_weekly_observation_leaves_no_meter(reading: object) -> None:
    assert budget.meters({"weekly": WEEK, "meter": reading}, {}, None, PACING) == {"draft": {}, "review": {}}


@pytest.mark.parametrize(("credit", "start"), [
    (CREDIT, None),
    ({**CREDIT, "route": "hold"}, "2031-12-09T00:00:00Z"),
    ({**CREDIT, "ceiling_microusd": 0}, "2031-12-09T00:00:00Z"),
    ({**CREDIT, "spent_microusd": True}, "2031-12-09T00:00:00Z"),
    ({**CREDIT, "reserved_microusd": -1}, "2031-12-09T00:00:00Z"),
])
def test_unknown_or_held_credit_leaves_no_review_meter(credit: budget.Record, start: str | None) -> None:
    assert budget.meters({}, credit, start, PACING)["review"] == {}


@pytest.mark.parametrize("start", ["", "2031-12-09T00:00:00"])
def test_credit_window_requires_an_explicit_aware_start(start: str) -> None:
    with pytest.raises(ValueError):
        budget.meters({}, CREDIT, start, PACING)


def test_named_credit_period_rolls_over_the_year() -> None:
    assert budget.credit_period_start(
        CREDIT, period_start_day=9, ceiling_microusd=120, period_prefix="example-",
    ) == "2031-12-09T00:00:00+00:00"
    january = {**CREDIT, "tranche": "example-2032-01", "expires_at": "2032-02-08T19:00:00-05:00"}
    assert budget.credit_period_start(
        january, period_start_day=9, ceiling_microusd=120, period_prefix="example-",
    ) == "2032-01-09T00:00:00+00:00"


@pytest.mark.parametrize("change", [
    {"tranche": "example-tranche-1"}, {"tranche": "other-2031-12"}, {"tranche": "example-2031-2"},
    {"ceiling_microusd": 121}, {"expires_at": "2032-01-09T00:00:00"}, {"expires_at": "2032-01-10T00:00:00Z"},
])
def test_unmatched_credit_snapshot_has_no_period(change: budget.Record) -> None:
    assert budget.credit_period_start(
        {**CREDIT, **change}, period_start_day=9, ceiling_microusd=120, period_prefix="example-",
    ) is None


@pytest.mark.parametrize(("pool", "spent", "observed", "start", "end"), [
    ({"monthly_line_usd": -1}, 0.0, "example", NOW, NOW.replace(year=2032)),
    (POOL, float("nan"), "example", NOW, NOW.replace(year=2032)),
    (POOL, True, "example", NOW, NOW.replace(year=2032)),
    ({**POOL, "sweep": {"reserve_usd": float("inf")}}, 0, "example", NOW, NOW.replace(year=2032)),
    (POOL, 0, None, NOW, NOW.replace(year=2032)),
    (POOL, 0, "example", NOW.replace(tzinfo=None), NOW.replace(year=2032)),
    (POOL, 0, "example", NOW, NOW),
])
def test_spend_meter_leaves_bad_evidence_unknown(
    pool: budget.Record, spent: object, observed: object, start: datetime, end: datetime,
) -> None:
    assert budget.spend_meter(pool, spent, observed, start, end, 900) == {}


def test_deepinfra_meter_converts_cents_and_rolls_over_the_year() -> None:
    reading = {"period": "2031.12", "total_cents": 283, "fetched_at": NOW.isoformat()}
    assert budget.deepinfra_meter({"monthly_line_usd": 37}, reading, NOW) == {
        "line_usd": 37.0, "reserve_usd": 0.0, "spent_usd": 2.83, "max_age_seconds": 7200,
        "observed_at": NOW.isoformat(), "period_start": "2031-12-01T00:00:00+00:00",
        "period_end": "2032-01-01T00:00:00+00:00",
    }


@pytest.mark.parametrize("change", [
    {"error": "reading unavailable"}, {"period": "2031.11"}, {"total_cents": "283"}, {"fetched_at": None},
])
def test_deepinfra_meter_refuses_an_unusable_reading(change: budget.Record) -> None:
    reading = {"period": "2031.12", "total_cents": 283, "fetched_at": NOW.isoformat(), **change}
    assert budget.deepinfra_meter(POOL, reading, NOW) == {}


def test_deepseek_meter_uses_the_configured_age_and_normalized_rollup() -> None:
    rollup = {"period": "2031-12"}

    def normalize(doc: object, month: str) -> budget.Record:
        assert doc is rollup and month == rollup["period"]
        return {"meter_mtd_usd": 2.4, "meter_as_of": NOW.isoformat()}

    assert budget.deepseek_meter(
        {**POOL, "meter_max_age_hours": 2.5}, rollup, NOW, normalize_rollup=normalize,
    ) == {
        "line_usd": 37.0, "reserve_usd": 0.75, "spent_usd": 2.4, "max_age_seconds": 9000,
        "observed_at": NOW.isoformat(), "period_start": "2031-12-01T00:00:00+00:00",
        "period_end": "2032-01-01T00:00:00+00:00",
    }


@pytest.mark.parametrize(("age", "change"), [
    (None, {}), (0, {}), (49, {}), (True, {}), (3, {"refused": "reading unavailable"}),
    (3, {"meter_mtd_usd": None}), (3, {"meter_as_of": None}),
])
def test_deepseek_meter_refuses_an_unusable_rollup_or_age(age: object, change: budget.Record) -> None:
    reading = {"meter_mtd_usd": 2.4, "meter_as_of": NOW.isoformat(), **change}
    assert budget.deepseek_meter(
        {**POOL, "meter_max_age_hours": age}, None, NOW, normalize_rollup=lambda _doc, _month: reading,
    ) == {}


def test_gemini_meter_combines_ledger_and_outside_spend_for_the_exact_period() -> None:
    asked: list[tuple[str, str]] = []

    def outside(start: str, end: str) -> float:
        asked.append((start, end))
        return 1.25

    got = budget.gemini_line(NOW, read=lambda: (POOL, PERIOD, 0.5), outside=outside)
    assert got == {
        "line_usd": 37.0, "reserve_usd": 0.75, "spent_usd": 1.75, "max_age_seconds": 900,
        "observed_at": NOW.isoformat(), "period_start": "2031-12-09T00:00:00+00:00",
        "period_end": "2032-01-09T00:00:00+00:00",
    }
    assert asked == [("2031-12-09T00:00:00+00:00", "2032-01-09T00:00:00+00:00")]


def test_gemini_line_uses_zero_for_a_new_period_when_the_ledger_reports_zero() -> None:
    assert budget.gemini_meter(POOL, PERIOD, 0.0, NOW, outside=lambda _start, _end: 0.0)["spent_usd"] == 0


def test_gemini_line_refuses_a_missing_initialized_ledger() -> None:
    def unreadable() -> tuple[budget.Record, tuple[date, date] | None, object]:
        raise OSError("ledger unavailable")

    assert budget.gemini_line(NOW, read=unreadable, outside=lambda _start, _end: 0.0) == {}


def test_gemini_meter_refuses_unknown_outside_spend_period_or_ledger() -> None:
    assert budget.gemini_meter(POOL, PERIOD, 0.5, NOW, outside=budget.no_outside) == {}
    assert budget.gemini_meter(POOL, None, 0.5, NOW, outside=lambda _start, _end: 0.0) == {}
    assert budget.gemini_meter(POOL, PERIOD, None, NOW, outside=lambda _start, _end: 0.0) == {}


def test_dated_period_line_reverts_at_expiry_and_cannot_exceed_prepaid_balance() -> None:
    until = datetime(2032, 1, 9, tzinfo=UTC)
    dated = {"monthly_line_usd": 58.0, "until": until.isoformat()}
    pool = {**POOL, "line_until": dated, "adhoc": {"balance_usd": 53.0}}
    assert budget.period_line(pool, NOW) == 53.0
    assert budget.period_line({**pool, "adhoc": {"balance_usd": 59.0}}, NOW) == 58.0
    assert budget.period_line(pool, until) == 37.0


@pytest.mark.parametrize("change", [
    {"adhoc": {}}, {"adhoc": {"balance_usd": "53"}},
    {"line_until": {"monthly_line_usd": 58, "until": "2032-01-09T00:00:00"}},
    {"line_until": {"monthly_line_usd": 58}},
    {"line_until": {"monthly_line_usd": 58, "until": "2032-01-09T00:00:00Z", "extra": 1}},
    {"line_until": {"monthly_line_usd": -1, "until": "2032-01-09T00:00:00Z"}},
])
def test_malformed_dated_line_or_balance_is_no_gemini_meter(change: budget.Record) -> None:
    pool = {**POOL, "line_until": {"monthly_line_usd": 58, "until": "2032-01-09T00:00:00Z"},
            "adhoc": {"balance_usd": 53}, **change}
    assert budget.gemini_meter(pool, PERIOD, 0.0, NOW, outside=lambda _start, _end: 0.0) == {}
