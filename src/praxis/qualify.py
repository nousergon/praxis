"""Qualify an installation using the operator's configuration and I/O bindings."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Protocol, cast, get_args
from uuid import uuid4

import yaml

from praxis.process import CommandFailed
from praxis.records import GateRefusal, Issue, ProbeReport

Json = dict[str, Any]

PROBE_FIGURE_WAIT_SECONDS = 300
PROBE_FIGURE_POLL_SECONDS = 15


class SafeReason(RuntimeError):
    """A refusal whose reason can be recorded in the qualification log."""


class ReportRefused(ValueError):
    """A probe's report did not prove an outcome."""

    def __init__(self, reason: GateRefusal, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def _failure_fields(exc: BaseException) -> Json:
    fields: Json = {"error": type(exc).__name__}
    if isinstance(exc, SafeReason):
        fields["reason"] = str(exc)[:300]
    if type(exc) is CommandFailed:
        fields.update(program=exc.program[:64], returncode=exc.returncode, detail=exc.detail[:600])
    return fields


def probe_envelope(reports: Sequence[Json], ran_at: datetime) -> Json:
    """Summarize each model route's probe, including reports that could not prove an outcome."""
    ok = sum(report.get("ok") is True for report in reports)
    refusals: dict[str, int] = dict.fromkeys(get_args(GateRefusal), 0)
    for report in reports:
        if (reason := report.get("refusal")) in refusals:
            refusals[reason] += 1
    return {
        "schema_version": 1, "check_id": "praxis_probe",
        "label": "Praxis model routes (probe, no model call)",
        "ran_at": ran_at.isoformat(), "cadence_minutes": None,
        "status": "ok" if reports and ok == len(reports) else "attention",
        "summary": f"{ok} of {len(reports)} models resolve a route and may run now",
        "refusals": refusals,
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


def validate_authority(
    *, check_imports: Callable[[], object], hold_reason: Callable[[], str | None],
    check_red_lines: Callable[[], object], load_holds: Callable[[], object],
) -> None:
    """Exercise the operator's authority runtime and its data before qualification."""
    try:
        check_imports()
    except ImportError as exc:
        name_from: object = getattr(exc, "name_from", None)
        missing = ".".join(part for part in (exc.name, name_from) if isinstance(part, str) and part)
        raise SafeReason(f"authority import failed: {missing or 'unknown module'}") from None
    if held := hold_reason():
        raise SafeReason(f"authority runtime unavailable or held: {held[:120]}")
    check_red_lines()
    load_holds()


@contextmanager
def qualification_step(step: str, run_id: str, *, target: str) -> Generator[None, None, None]:
    """Log the step's bounded outcome and re-raise any failure."""
    started, outcome = monotonic(), "error"
    failure: Json = {}
    try:
        yield
        outcome = "ok"
    except BaseException as exc:
        failure = _failure_fields(exc)
        raise
    finally:
        print(json.dumps({
            "component": "praxis_qualification", "step": step, "run_id": run_id,
            "target": target, "outcome": outcome,
            "seconds": round(monotonic() - started, 3), **failure,
        }), flush=True)


def listed_models(draft: Sequence[str], dated_draft: Sequence[str], review: Sequence[str]) -> list[str]:
    """List every model in the three orders once in first-seen order."""
    return list(dict.fromkeys([*draft, *dated_draft, *review]))


class QualificationLedger(Protocol):
    def admit(self, issue: Issue, *, adopt_ready: bool) -> object: ...
    def get(self, repo: str, issue: int) -> Json: ...
    def preview(self, limit: int) -> Sequence[object]: ...
    def record_evidence(self, repo: str, issue: int, report: Json) -> None: ...


@dataclass(frozen=True)
class QualificationConfig:
    target: str
    pin_file: Path
    install_id_file: Path
    receipt_file: Path
    bootstrap_issues: Sequence[int]
    ready_label: str
    models: Mapping[str, Json]
    draft: Sequence[str]
    dated_draft: Sequence[str]
    review: Sequence[str]


class GitCommand(Protocol):
    def __call__(self, *args: str) -> str: ...


@dataclass(frozen=True)
class QualificationIO:
    """Bindings for the installed worker, tracker, ledger and proof repository."""

    check_authority: Callable[[], None]
    read_issue: Callable[[int], Json]
    issue_spec: Callable[[str, int, str], Issue]
    open_ledger: Callable[[], QualificationLedger]
    dry_run: Callable[[int], int]
    preflight: Callable[[], str]
    budget: Callable[[list[str]], Json]
    base: Callable[[], str]
    git: GitCommand


def _previous_receipt(receipt: Path) -> Json:
    if not receipt.exists():
        return {}
    previous: Json = json.loads(receipt.read_text())
    evidence = previous.get("issues")
    if not isinstance(evidence, list):
        raise ValueError("initial qualification receipt is invalid")  # noqa: TRY004 - Invalid receipt data.
    issues = cast(list[object], evidence)
    for issue in issues:
        if not isinstance(issue, dict):
            raise ValueError("initial qualification issue is invalid")  # noqa: TRY004 - Invalid receipt data.
        row = cast(dict[str, object], issue)
        if not isinstance(row.get("repo"), str) or type(row.get("issue")) is not int:
            raise ValueError("initial qualification issue is invalid")
    if (
        len(issues) != 3
        or not re.fullmatch("[0-9a-f]{40}", str(previous.get("pin", "")))
        or not re.fullmatch("[0-9a-f]{40}", str(previous.get("credential_push", {}).get("head", "")))
    ):
        raise ValueError("initial qualification receipt is invalid")
    return previous


def _bootstrap(
    config: QualificationConfig, io: QualificationIO, ledger: QualificationLedger,
) -> list[Json]:
    evidence: list[Json] = []
    for number in config.bootstrap_issues:
        issue = io.read_issue(number)
        labels: set[str] = {row["name"] for row in issue["labels"]}
        if (
            issue["state"].upper() != "OPEN" or config.ready_label not in labels
            or any(label.startswith("gate:") for label in labels)
        ):
            raise ValueError("bootstrap issue is no longer ready")
        complexities = [label.split(":", 1)[1] for label in labels if label.startswith("complexity:")]
        if len(complexities) != 1:
            raise ValueError("bootstrap complexity is unknown")
        item = io.issue_spec(issue["body"], number, complexities[0])
        ledger.admit(item, adopt_ready=True)
        stored = ledger.get(item.repo, number)
        if stored["stage"] != "ready" or stored["engine"] != "praxis-run":
            raise ValueError("bootstrap issue is held or terminal")
        evidence.append({"repo": item.repo, "issue": number, "stage": stored["stage"]})
    if len(evidence) != 3 or len(ledger.preview(3)) != 3:
        raise ValueError("three real ready issues required")
    return evidence


def qualify(config: QualificationConfig, io: QualificationIO) -> Json:
    """Prove three ready issues, a dry run, runtime admission and a verified credential push."""
    run_id = uuid4().hex
    step = partial(qualification_step, run_id=run_id, target=config.target)

    with step("authority"):
        io.check_authority()
    with step("issues"):
        pin = config.pin_file.read_text().strip()
        install_id = config.install_id_file.read_text().strip()
        if not re.fullmatch("[0-9a-f]{64}", install_id):
            raise ValueError("installation identity unavailable")
        previous = _previous_receipt(config.receipt_file)
        ledger = io.open_ledger()
        evidence: list[Json] = previous["issues"] if previous else _bootstrap(config, io, ledger)
        if len({(row["repo"], row["issue"]) for row in evidence}) != 3:
            raise ValueError("three distinct qualification issues required")
    with step("dry_run"):
        if io.dry_run(3) != 0:
            raise ValueError("runner dry run failed")
    with step("runtime_preflight"):
        if json.loads(io.preflight()).get("checked") is not True:
            raise ValueError("scrubbed policy runtime unavailable")
    with step("budget"):
        names = listed_models(config.draft, config.dated_draft, config.review)
        admission = io.budget(names)
        if not {"draft", "review"} <= set(admission.get("models", {})):
            raise ValueError("scrubbed budget runtime unavailable")
        credit: Json = admission.get("credit") or {}
        for name in names:
            if config.models[name]["meter"] == "credit":
                row: object = credit.get(name)
                if not isinstance(row, dict) or cast(Json, row).get("allowed") is not True:
                    raise ValueError("credit review route unavailable")
    base = io.base()
    with step("fetch"):
        io.git("fetch", "origin", base)
    with step("head"):
        head = io.git("rev-parse", f"origin/{base}")
    branch = "praxis/credential-proof-" + pin[:12]
    with step("credential_push"):
        io.git("push", "origin", f"{head}:refs/heads/{branch}")
    with step("verify_push"):
        remote = io.git("ls-remote", "origin", f"refs/heads/{branch}").split()
        if not remote or remote[0] != head:
            raise ValueError("credential push could not be verified")
    report: Json = {
        "run_id": run_id, "pin": pin, "install_id": install_id, "issues": evidence,
        "initial_pin": previous.get("initial_pin", previous.get("pin", pin)),
        "credential_push": {"branch": branch, "head": head},
    }
    with step("receipt"):
        for issue in evidence:
            ledger.record_evidence(issue["repo"], issue["issue"], report)
        pending = config.receipt_file.with_suffix(".next")
        pending.write_text(json.dumps(report))
        pending.replace(config.receipt_file)
    return report
