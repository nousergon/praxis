from collections.abc import Mapping

import pytest

from praxis.sweep_day import run_headline


def test_measured_headline_names_drafters_and_projects_counts() -> None:
    metrics = {
        "landed": 2, "found_done": 1, "needs_fix": 3, "pending": 4,
        "drafted_by": {"example/project#2": "beta", "example/project#1": "alpha"},
    }
    assert run_headline(metrics, failed=False, extra_counts={"pending": "pending items"}) == {
        "status": "ok",
        "summary": "2 items landed today; 1 found done; 3 need fixes; 4 pending items",
        "metrics": {"landed": 2, "found_done": 1, "needs_fix": 3, "pending": 4},
        "findings": [
            {"key": "landed", "detail": "example/project#1 drafted by alpha"},
            {"key": "landed", "detail": "example/project#2 drafted by beta"},
        ],
    }


@pytest.mark.parametrize("metrics", [
    None, {}, {"landed": 0, "needs_fix": 0}, {"landed": True, "needs_fix": 0, "pending": 0},
    {"landed": 0, "needs_fix": None, "pending": 0}, {"landed": 0, "needs_fix": 0, "pending": "0"},
])
def test_unmeasured_counts_stay_unmeasured(metrics: Mapping[str, object] | None) -> None:
    assert run_headline(metrics, failed=False, extra_counts={"pending": "pending items"}) == {
        "status": "error", "summary": "Praxis daily metrics unmeasured", "findings": [],
    }


def test_quiet_day_omits_absent_optional_counts_and_preserves_result_failure() -> None:
    metrics = {"landed": 0, "needs_fix": 0}
    assert run_headline(metrics, failed=False) == {
        "status": "attention", "summary": "0 items landed today; 0 need fixes", "findings": [],
        "metrics": metrics,
    }
    assert run_headline(metrics, failed=True)["status"] == "error"
    assert run_headline({**metrics, "found_done": True}, failed=False)["summary"] == (
        "0 items landed today; 0 need fixes"
    )


@pytest.mark.parametrize(("landed", "drafted_by"), [
    (1, None), (1, [1]), (1, {"example/project#1": ""}), (1, {"example/project#1": "unknown"}),
    (2, {"example/project#1": "alpha"}),
])
def test_incomplete_landing_attribution_marks_a_measured_day_red(landed: int, drafted_by: object) -> None:
    report = run_headline({"landed": landed, "needs_fix": 0, "drafted_by": drafted_by}, failed=False)
    assert report["status"] == "error"
    assert report["summary"].endswith("; a landing names no drafter")


def test_the_intake_finding_reads_the_tick_reports_own_counts() -> None:
    """2026-12-23: the page read intake "ok: unknown" while every intake outcome was ok, because it
    looked for a nested `counts` map the tick's intake report (`host.tick`) never carries: its counts
    sit beside its outcome. The finding lists them, sorted, and an error fails closed."""
    metrics = {"landed": 1, "needs_fix": 0, "drafted_by": {"example/project#1": "alpha"}}
    healthy = run_headline(
        metrics, failed=False, intake={"outcome": "ok", "ready": 3, "admitted": 1, "woken": ["a"],
                                       "stopped": {}},
    )
    assert healthy["status"] == "ok"
    assert healthy["findings"][-1] == {"key": "intake", "detail": "ok: admitted=1; ready=3"}
    failed = run_headline(metrics, failed=False, intake={"outcome": "error", "error": "ValueError"})
    assert failed["status"] == "error"
    assert failed["summary"].endswith("; intake failed")
    assert failed["findings"][-1] == {"key": "intake", "detail": "error: ValueError"}
    assert run_headline(None, failed=False, intake={}) == {
        "status": "error", "summary": "Praxis daily metrics unmeasured; intake failed",
        "findings": [{"key": "intake", "detail": "unknown: unknown"}],
    }
