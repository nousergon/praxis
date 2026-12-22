"""Contract tests for the input records consumed by budget meter builders."""
import ast
import json
import re
import secrets
import sys
import tomllib
from datetime import UTC, datetime
from importlib.metadata import packages_distributions
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from praxis import budget
from praxis.records import SIGNALS, BudgetInputs, CreditLine, Pacing, Signals, SpendLine

#: Deployment-shaped values are generated per run, so no fixture reads as a real bucket.
BUCKET = secrets.token_hex(4)

NOW = datetime(2031, 12, 14, 15, tzinfo=UTC)
PACING: Pacing = {"pace_cap_percent": 80, "pace_hours": 120, "daily_allowance_points": 7}
LINE: SpendLine = {"source": "provider_billing", "reading": f"s3://{BUCKET}/billing.json",
                   "monthly_line_usd": 37.0, "reserve_usd": 0.75, "max_age_hours": 2}
ROLLUP: SpendLine = {**LINE, "source": "expense_rollup", "reading": f"s3://{BUCKET}/rollup/",
                     "provider": "example", "max_age_hours": 2.5}
CREDIT_LINE: CreditLine = {"snapshot": f"s3://{BUCKET}/credit.json", "ceiling_microusd": 120,
                           "period_start_day": 9}
CREDIT = {
    "route": "api", "ceiling_microusd": 120,
    "spent_microusd": 36, "reserved_microusd": 12, "generated_at": NOW.isoformat(),
    "expires_at": "2032-01-09T00:00:00Z", "tranche": "line-2031-12",
}
WEEK = {"used_percent": 31, "week_start": "2031-12-08T00:00:00Z", "resets_at": "2031-12-15T00:00:00Z"}
OBSERVATION = {"confidence": "measured", "stale": False, "observed_at": "2031-12-14T12:00:00Z"}


def test_budget_imports_only_public_dependencies() -> None:
    path = Path(budget.__file__)
    module = ast.parse(path.read_text())
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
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


@pytest.mark.parametrize(("spent", "observed", "start", "end"), [
    (float("nan"), "example", NOW, NOW.replace(year=2032)),
    (True, "example", NOW, NOW.replace(year=2032)),
    (-1, "example", NOW, NOW.replace(year=2032)),
    (0, None, NOW, NOW.replace(year=2032)),
    (0, "example", NOW.replace(tzinfo=None), NOW.replace(year=2032)),
    (0, "example", NOW, NOW),
])
def test_spend_meter_leaves_bad_evidence_unknown(
    spent: object, observed: object, start: datetime, end: datetime,
) -> None:
    assert budget.spend_meter(LINE, spent, observed, start, end) == {}


def test_billing_meter_converts_cents_and_rolls_over_the_year() -> None:
    reading = {"period": "2031.12", "total_cents": 283, "fetched_at": NOW.isoformat()}
    assert budget.billing_meter(LINE, reading, NOW) == {
        "line_usd": 37.0, "reserve_usd": 0.75, "spent_usd": 2.83, "max_age_seconds": 7200,
        "observed_at": NOW.isoformat(), "period_start": "2031-12-01T00:00:00+00:00",
        "period_end": "2032-01-01T00:00:00+00:00",
    }


@pytest.mark.parametrize("change", [
    {"error": "reading unavailable"}, {"period": "2031.11"}, {"total_cents": "283"}, {"fetched_at": None},
])
def test_billing_meter_refuses_an_unusable_reading(change: budget.Record) -> None:
    reading = {"period": "2031.12", "total_cents": 283, "fetched_at": NOW.isoformat(), **change}
    assert budget.billing_meter(LINE, reading, NOW) == {}


def rollup(**row: object) -> dict[str, object]:
    return {"period": "2031-12", "as_of": NOW.isoformat(), "providers": [
        {"key": "other", "status": "ok", "mtd_cost_usd": 99.0},
        {"key": "example", "status": "ok", "mtd_cost_usd": 2.4, **row}]}


def test_rollup_meter_reads_only_the_lines_provider_row_at_the_configured_age() -> None:
    assert budget.rollup_meter(ROLLUP, rollup(), NOW) == {
        "line_usd": 37.0, "reserve_usd": 0.75, "spent_usd": 2.4, "max_age_seconds": 9000,
        "observed_at": NOW.isoformat(), "period_start": "2031-12-01T00:00:00+00:00",
        "period_end": "2032-01-01T00:00:00+00:00",
    }


@pytest.mark.parametrize("doc", [
    None, {**rollup(), "period": "2031-11"}, {**rollup(), "as_of": None}, {**rollup(), "providers": []},
    rollup(status="error"), rollup(mtd_cost_usd=None), rollup(mtd_cost_usd=float("inf")),
])
def test_rollup_meter_refuses_another_month_a_missing_row_or_an_unclean_reading(doc: object) -> None:
    assert budget.rollup_meter(ROLLUP, doc, NOW) == {}


def test_credit_start_is_the_named_period_only_with_the_lines_ceiling_and_end() -> None:
    assert budget.credit_start(CREDIT, CREDIT_LINE) == "2031-12-09T00:00:00+00:00"
    for change in ({"tranche": "line-2031-11"}, {"tranche": None}, {"ceiling_microusd": 121},
                   {"expires_at": "2032-01-10T00:00:00Z"}, {"expires_at": "soon"}):
        assert budget.credit_start({**CREDIT, **change}, CREDIT_LINE) is None


BUDGET: BudgetInputs = {"pacing": PACING, "plan_usage": f"s3://{BUCKET}/plan.json", "credit": CREDIT_LINE,
                        "lines": {"billed": LINE, "rolled": ROLLUP}}
SIGNALS_SPEC: Signals = {
    "budget": BUDGET,
    "alerts": {"log": f"s3://{BUCKET}/alerts/", "registry": f"s3://{BUCKET}/registry/",
               "label": "area:alerts", "author": "example[bot]", "ready_labels": ["ready"],
               "person_label": "triage", "priority_label": "P0", "exceptions": [], "apply": False},
}


class Store:
    def __init__(self, objects: dict[str, object]) -> None:
        self.objects = objects

    def read(self, url: str) -> bytes:
        return json.dumps(self.objects[url]).encode()

    def keys(self, prefix: str) -> list[str]:
        return sorted(k for k in self.objects if k.startswith(prefix))


def test_host_meters_read_each_configured_reading_and_an_unreadable_one_is_unknown() -> None:
    inputs: BudgetInputs = {"pacing": PACING, "plan_usage": f"s3://{BUCKET}/plan.json",
                            "credit": CREDIT_LINE, "lines": {"billed": LINE, "rolled": ROLLUP}}
    store = Store({f"s3://{BUCKET}/credit.json": CREDIT,
                   f"s3://{BUCKET}/billing.json": {"period": "2031.12", "total_cents": 100,
                                                        "fetched_at": NOW.isoformat()},
                   f"s3://{BUCKET}/rollup/2031-12.json": rollup()})
    got = budget.host_meters(inputs, store, NOW)
    assert got["draft"] == {} and got["review"]["window_start"] == "2031-12-09T00:00:00+00:00"
    assert got["billed"]["spent_usd"] == 1.0 and got["rolled"]["spent_usd"] == 2.4
    del store.objects[f"s3://{BUCKET}/rollup/2031-12.json"]
    assert budget.host_meters(inputs, store, NOW)["rolled"] == {}


@pytest.mark.parametrize("line", [
    {**LINE, "source": "own_receipts"},
    {k: v for k, v in LINE.items() if k != "reading"},
    {**LINE, "provider": "example"},
    {k: v for k, v in ROLLUP.items() if k != "provider"},
    {**ROLLUP, "reading": f"s3://{BUCKET}/rollup.json"},
])
def test_a_line_whose_reading_cannot_name_its_row_is_refused(line: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SIGNALS.validate_python({**SIGNALS_SPEC,
                                 "budget": {**BUDGET, "lines": {"example": line}}})


def test_the_signal_inputs_accept_each_line_source() -> None:
    assert SIGNALS.validate_python(SIGNALS_SPEC) == SIGNALS_SPEC
