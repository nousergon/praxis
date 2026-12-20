"""Run and report one alert reconciliation pass over operator-supplied inputs."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Protocol, TypedDict, TypeVar

_Window = TypeVar("_Window")


class ReconcileResult(TypedDict):
    """The reconciler's outcome before issue lists are reduced to report counts."""

    window: Mapping[str, object]
    window_rows: int
    conditions: int
    filed: list[int]
    updated: list[int]
    reopened: list[int]
    closed: list[int]
    unrouted: list[str]
    capped: int
    counted: int
    refused: Mapping[str, int]
    refused_senders: list[str]
    open_per_key_max: int
    legacy_open: int
    close_capped: int
    severity_unstated: int
    errors: list[str]


class Emit(Protocol):
    def __call__(self, run_id: str, step: str, outcome: str, /, **fields: object) -> None: ...


def run_alert_intake(
    *,
    read_window: Callable[[datetime], _Window],
    reconcile: Callable[[_Window, datetime, bool], ReconcileResult],
    failure_fields: Callable[[Exception], Mapping[str, object]],
    emit: Emit,
    apply: bool = False,
    now: datetime | None = None,
) -> dict[str, object]:
    """Read the alert window, reconcile it, and emit one run record.

    The reconciler receives the observation time and apply flag. It owns the rules for
    issue changes, including dry-run behavior and whether coverage is sufficient to close
    issues. Exceptions from reading or reconciling are recorded through the failure formatter.
    """
    now = now or datetime.now(UTC)
    observed_at = now.isoformat()
    run_id = f"praxis-alert-intake:{observed_at}"
    report: dict[str, object] = {
        "run_id": run_id, "observed_at": observed_at, "apply": apply, "status": "error",
    }
    try:
        rows = read_window(now)
        out = reconcile(rows, now, apply)
        errors = out["errors"]
        window = out["window"]
        report.update(
            status="error" if errors else "ok" if window["complete"] else "incomplete",
            window=window,
            window_rows=out["window_rows"],
            conditions=out["conditions"],
            filed=len(out["filed"]),
            updated=len(out["updated"]),
            reopened=len(out["reopened"]),
            closed=len(out["closed"]),
            unrouted=len(out["unrouted"]),
            capped=out["capped"],
            counted=out["counted"],
            refused=out["refused"],
            refused_senders=out["refused_senders"],
            open_per_key_max=out["open_per_key_max"],
            legacy_open=out["legacy_open"],
            close_capped=out["close_capped"],
            severity_unstated=out["severity_unstated"],
            issues={"filed": out["filed"], "reopened": out["reopened"], "closed": out["closed"]},
            unrouted_keys=sorted(set(out["unrouted"])),
            errors=errors[:10],
        )
    except Exception as exc:  # noqa: BLE001 - the run record turns red and the caller can retry.
        report.update(failure_fields(exc))
    emit(run_id, "alert_intake", str(report["status"]),
         **{k: v for k, v in report.items() if k not in ("run_id", "issues", "status")})
    return report
