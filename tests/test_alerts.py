"""The alert pass's public report and its boundary with operator-supplied logic."""
import ast
import re
import sys
import tomllib
from datetime import UTC, datetime
from importlib.metadata import packages_distributions
from pathlib import Path
from typing import Never

from praxis.alerts import ReconcileResult, run_alert_intake

NOW = datetime(2026, 1, 2, 3, tzinfo=UTC)


def result(*, complete: bool = True, errors: list[str] | None = None) -> ReconcileResult:
    return {
        "window": {"complete": complete},
        "window_rows": 8,
        "conditions": 3,
        "filed": [1],
        "updated": [2],
        "reopened": [3],
        "closed": [4] if complete else [],
        "unrouted": ["worker/b", "worker/a", "worker/b"],
        "capped": 1,
        "counted": 2,
        "refused": {"unregistered": 1},
        "refused_senders": ["unregistered: example"],
        "open_per_key_max": 1,
        "legacy_open": 0,
        "close_capped": 0,
        "severity_unstated": 1,
        "errors": [] if errors is None else errors,
    }


def failure_fields(exc: Exception) -> dict[str, object]:
    return {"error": type(exc).__name__, "reason": "log source unavailable"}


def test_pass_is_report_only_until_apply_and_emits_the_run_record() -> None:
    events: list[tuple[str, str, str, dict[str, object]]] = []
    writes: list[str] = []
    order: list[str] = []

    def read_window(now: datetime) -> list[str]:
        order.append("read")
        assert now == NOW
        return ["example event"]

    def reconcile(rows: list[str], now: datetime, apply: bool) -> ReconcileResult:
        order.append("reconcile")
        assert rows == ["example event"] and now == NOW
        if apply:
            writes.append(rows[0])
        return result(complete=not apply)

    def emit(run_id: str, step: str, outcome: str, **fields: object) -> None:
        order.append("emit")
        events.append((run_id, step, outcome, fields))

    dry = run_alert_intake(read_window=read_window, reconcile=reconcile, failure_fields=failure_fields,
                           emit=emit, now=NOW)
    assert dry == {
        "run_id": f"praxis-alert-intake:{NOW.isoformat()}",
        "observed_at": NOW.isoformat(),
        "apply": False,
        "status": "ok",
        "window": {"complete": True},
        "window_rows": 8,
        "conditions": 3,
        "filed": 1,
        "updated": 1,
        "reopened": 1,
        "closed": 1,
        "unrouted": 3,
        "capped": 1,
        "counted": 2,
        "refused": {"unregistered": 1},
        "refused_senders": ["unregistered: example"],
        "open_per_key_max": 1,
        "legacy_open": 0,
        "close_capped": 0,
        "severity_unstated": 1,
        "issues": {"filed": [1], "reopened": [3], "closed": [4]},
        "unrouted_keys": ["worker/a", "worker/b"],
        "errors": [],
    }
    assert writes == []
    assert events == [(
        dry["run_id"], "alert_intake", "ok",
        {key: value for key, value in dry.items() if key not in {"run_id", "status", "issues"}},
    )]
    applied = run_alert_intake(read_window=read_window, reconcile=reconcile, failure_fields=failure_fields,
                               emit=emit, now=NOW, apply=True)
    assert applied["apply"] is True and applied["status"] == "incomplete" and applied["closed"] == 0
    assert writes == ["example event"]
    assert events[-1][2] == "incomplete"
    assert order == ["read", "reconcile", "emit"] * 2


def test_an_unreadable_window_records_the_safe_reason_without_reconciling() -> None:
    outcomes: list[str] = []

    def unreadable(_: datetime) -> Never:
        raise OSError("provider detail")

    def reconcile(_rows: object, _now: datetime, _apply: bool) -> Never:
        raise AssertionError("an unreadable window must not reach the reconciler")

    def emit(_run: str, _step: str, outcome: str, **fields: object) -> None:
        outcomes.append(outcome)
        assert fields["reason"] == "log source unavailable"

    report = run_alert_intake(read_window=unreadable, reconcile=reconcile, failure_fields=failure_fields,
                              emit=emit, now=NOW)
    assert report == {
        "run_id": f"praxis-alert-intake:{NOW.isoformat()}",
        "observed_at": NOW.isoformat(),
        "apply": False,
        "status": "error",
        "error": "OSError",
        "reason": "log source unavailable",
    }
    assert outcomes == ["error"]


def test_reconcile_errors_take_precedence_over_coverage_and_are_bounded() -> None:
    errors = [f"listing: error {i}" for i in range(12)]
    def emit(_run: str, _step: str, outcome: str, **fields: object) -> None:
        assert outcome == "error" and fields["errors"] == errors[:10]

    report = run_alert_intake(
        read_window=lambda _: (),
        reconcile=lambda _rows, _now, _apply: result(complete=False, errors=errors),
        failure_fields=failure_fields,
        emit=emit,
        now=NOW,
    )
    assert report["status"] == "error" and report["errors"] == errors[:10]


def test_alert_and_tracker_modules_import_only_declared_dependencies() -> None:
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    requirements: list[str] = project["project"]["dependencies"]

    def normalized(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower()

    declared = {normalized(re.split(r"[^a-zA-Z0-9_.-]", entry, maxsplit=1)[0]) for entry in requirements}
    allowed = sys.stdlib_module_names | {"praxis"} | {
        module for module, distributions in packages_distributions().items()
        if declared.intersection(map(normalized, distributions))
    }
    for name in ("alerts.py", "github.py"):
        imports: set[str] = set()
        for node in ast.walk(ast.parse((root / "src" / "praxis" / name).read_text())):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imports.add(node.module.split(".")[0])
        assert imports <= allowed, f"{name} imports undeclared modules: {sorted(imports - allowed)}"
