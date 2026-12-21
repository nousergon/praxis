"""Route probes, spend-figure freshness, model registry validation and the draft setup check.

Whether an installation can run at all is `host.qualify`."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Protocol, cast
from uuid import uuid4

import yaml

from praxis.process import CommandFailed
from praxis.records import ProbeReport
from praxis.run import ReportRefused, refusal_counts

Json = dict[str, Any]

PROBE_FIGURE_WAIT_SECONDS = 300
PROBE_FIGURE_POLL_SECONDS = 15


def _failure_fields(exc: BaseException) -> Json:
    fields: Json = {"error": type(exc).__name__}
    if type(exc) is CommandFailed:
        fields.update(program=exc.program[:64], returncode=exc.returncode, detail=exc.detail[:600])
    return fields


def probe_envelope(reports: Sequence[Json], ran_at: datetime) -> Json:
    """Summarize each model route's probe, including reports that could not prove an outcome."""
    ok = sum(report.get("ok") is True for report in reports)
    return {
        "schema_version": 1, "check_id": "praxis_probe",
        "label": "Praxis model routes (probe, no model call)",
        "ran_at": ran_at.isoformat(), "cadence_minutes": None,
        "status": "ok" if reports and ok == len(reports) else "attention",
        "summary": f"{ok} of {len(reports)} models resolve a route and may run now",
        "refusals": refusal_counts(reports),
        "findings": [
            {"key": str(row.get("model")), "detail": json.dumps(row, sort_keys=True)} for row in reports
        ],
    }


def figure_fresh(doc: object, now: datetime, *, max_age_seconds: float) -> bool:
    """Check the spend observation against the same age bound used for admission."""
    if not isinstance(doc, dict):
        return False
    try:
        at = datetime.fromisoformat(str(cast(dict[str, object], doc).get("observed_at")))
    except ValueError:
        return False
    return at.tzinfo is not None and 0 <= (now - at).total_seconds() <= max_age_seconds


def await_spend_figure(
    models: Mapping[str, Json], read_figure: Callable[[], str | bytes], *,
    provider: str, max_age_seconds: float, clock: Callable[[], float] = monotonic,
    pause: Callable[[float], object] = sleep,
) -> bool:
    """Wait for the first fresh spend figure when a model uses that meter."""
    if not any(row.get("meter") == "spend" and row.get("provider") == provider for row in models.values()):
        return True
    deadline = clock() + PROBE_FIGURE_WAIT_SECONDS
    while True:
        try:
            if figure_fresh(json.loads(read_figure()), datetime.now(UTC), max_age_seconds=max_age_seconds):
                return True
        except Exception:  # noqa: BLE001 - The subsequent probes record their own observations.
            pass
        if clock() >= deadline:
            return False
        pause(PROBE_FIGURE_POLL_SECONDS)


def probe_routes(
    models: Mapping[str, Json], *,
    await_figure: Callable[[], bool], probe: Callable[[str], ProbeReport], publish: Callable[[Json], object],
) -> Json:
    """Probe each model and publish the envelope through the operator's sink."""
    await_figure()
    reports: list[Json] = []
    for name in models:
        try:
            reports.append(probe(name).model_dump(exclude={"kind"}))
        except ReportRefused as exc:
            reports.append({"model": name, "ok": False, "refusal": exc.reason, "detail": str(exc)[:600]})
        except Exception as exc:  # noqa: BLE001 - Report failures per model and continue probing.
            reports.append({"model": name, "ok": False, **_failure_fields(exc)})
    envelope = probe_envelope(reports, datetime.now(UTC))
    publish(envelope)
    return envelope


def registry_text(text: str) -> str:
    """Accept a YAML registry with at least one model and a string id per row."""
    data: object = yaml.safe_load(text)
    rows = cast(dict[str, object], data).get("models") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows or not all(
        isinstance(row, dict) and isinstance(cast(dict[str, object], row).get("id"), str)
        for row in cast(list[object], rows)
    ):
        raise ValueError("not a model registry")
    return text


class SetupGit(Protocol):
    def fetched(self, repo: Path, branch: str) -> str: ...
    def git(self, repo: Path, *args: str) -> str: ...


def setup_check(
    repositories: Mapping[str, str | Path], worktrees: Path, *,
    base_for: Callable[[str], str], git: SetupGit, publish: Callable[[Json], object],
) -> Json:
    """Check each repository's draft setup with a detached worktree."""
    rows: list[Json] = []
    for name, path in sorted(repositories.items()):
        repo, step = Path(path).resolve(), "fetch"
        try:
            base = git.fetched(repo, base_for(name))
            step = "worktree"
            tree = worktrees.resolve() / f"setup-check-{uuid4().hex[:12]}"
            git.git(repo, "worktree", "add", "--detach", str(tree), base)
            git.git(repo, "worktree", "remove", "--force", str(tree))
            rows.append({"repo": name, "ok": True})
        except Exception as exc:  # noqa: BLE001 - Report failures per repository and continue.
            rows.append({"repo": name, "ok": False, "step": step, **_failure_fields(exc)})
    ok = sum(row["ok"] for row in rows)
    envelope: Json = {
        "schema_version": 1, "check_id": "praxis_setup",
        "label": "Praxis draft setup (fetch and worktree) in the worker sandbox",
        "ran_at": datetime.now(UTC).isoformat(), "cadence_minutes": None,
        "status": "ok" if ok == len(rows) else "attention",
        "summary": f"{ok} of {len(rows)} repositories set up a draft worktree",
        "findings": [{"key": row["repo"], "detail": json.dumps(row, sort_keys=True)} for row in rows],
    }
    publish(envelope)
    return envelope
