"""A single bounded claim -> draft -> review -> checks -> stage loop."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from praxis.ledger import SHA, Ledger, LostLease
from praxis.process import CommandFailed, child_environment, failure_summary


class Adapters(Protocol):
    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]: ...


class CommandAdapters:
    """JSON stdin/stdout commands supplied by trusted operator configuration.

    Only draft and review may invoke models. Others are deterministic probes/actions.
    Subprocess groups are killed on timeout so a child cannot continue landing.
    """
    def __init__(self, commands: dict[str, list[str]], timeout_seconds: int,
                 review_key_env: str | None = None) -> None:
        required = {"budget", "draft", "review", "check", "land"}
        if set(commands) != required or any(
            not isinstance(argv, list) or not argv
            or any(not isinstance(arg, str) or not arg for arg in argv)
            for argv in commands.values()
        ):
            raise ValueError("exactly five nonempty argv command lists are required")
        if not 1 <= timeout_seconds <= 3600:
            raise ValueError("invalid command timeout")
        self.commands = commands
        self.timeout_seconds = timeout_seconds
        self.review_key_env = review_key_env

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        # Temporary files bound Python memory; only structural stderr summaries are published.
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
            with subprocess.Popen(self.commands[step], stdin=subprocess.PIPE, stdout=output,
                                  stderr=errors, start_new_session=True,
                                  env=child_environment((self.review_key_env,) if
                                      step == "review" and self.review_key_env else ())) as proc:
                try:
                    proc.communicate(json.dumps(payload).encode(), timeout=self.timeout_seconds)
                except BaseException:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    raise
                # Reap any descendant left behind even when the command exits successfully.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                if proc.returncode:
                    errors.seek(max(0, errors.tell() - 65536))
                    summary = failure_summary(errors.read(65536).decode("utf-8", errors="replace"))
                    raise CommandFailed(Path(self.commands[step][0]).name, proc.returncode, summary)
            if output.tell() > 1024 * 1024:
                raise ValueError("adapter response too large")
            output.seek(0)
            result = json.load(output)
        if not isinstance(result, dict):
            raise ValueError("adapter must return a JSON object")
        return result


class Runner:
    def __init__(self, ledger: Ledger, adapters: Adapters, *, lease_seconds: int, lane: str = "codex",
                 trace_spool: Path | None = None) -> None:
        if lane not in ("codex", "claude-api"):
            raise ValueError("unknown drafting lane")
        self.ledger = ledger
        self.adapters = adapters
        self.lease_seconds = lease_seconds
        self.lane = lane
        self.trace_spool = trace_spool
        self.draft_family, self.review_family = (
            ("anthropic", "openai") if lane == "claude-api" else ("openai", "anthropic"))

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        from praxis.telemetry import drain, log
        outcome = "error"
        try:
            result = self.adapters.invoke(step, payload)
            outcome = "ok"
            return result
        finally:
            if self.trace_spool is not None:
                drain(self.ledger, self.trace_spool, payload.get("run_id"))
            log(payload.get("run_id", "admission"), step, outcome, "praxis-" + self.lane)

    def dry_run(self, limit: int = 3) -> list[dict[str, Any]]:
        """Inspect ready issues only; no claims, schema changes or external effects."""
        return self.ledger.preview(limit)

    def once(self) -> str:
        if self.trace_spool is not None:
            from praxis.telemetry import drain
            drain(self.ledger, self.trace_spool)
        self.ledger.recover()
        budget = self.adapters.invoke("budget", {"lane": self.lane})
        meters = budget.get("models", {})
        if not isinstance(meters, dict) or set(meters) != {"draft", "review"}:
            return "budget_stop"
        if self.lane == "claude-api":
            if budget.get("credit", {}).get("allowed") is not True:
                return "budget_stop"
            # Reuse the OpenAI meter and frozen start for both of its roles.
            # API credit is bounded by the custodial ledger, not subscription pacing.
            meters = {"draft": meters["draft"]}
        if self.ledger.budget(meters, datetime.now(UTC))["allowed"] is not True:
            return "budget_stop"
        complexities = ("low", "mid") if self.lane == "claude-api" else ("low", "mid", "high")
        claim = self.ledger.claim(self.lease_seconds, complexities=complexities, lane=self.lane)
        if claim is None:
            return "idle"
        payload: dict[str, Any] = {"repo": claim.specification.get("target_repo") or claim.repo,
                                   "tracker_repo": claim.repo, "tracker_issue": claim.issue,
                                   "issue": claim.issue, "claim": claim.token,
                                   "specification": claim.specification, "lane": self.lane,
                                   "run_id": claim.token, "draft_family": self.draft_family}
        step = "draft"
        outcome, reason = "needs_fix", ""
        try:
            self.ledger.record_run(claim, lane=self.lane, step=step)
            self.ledger.assert_owned(claim)
            started = time.monotonic()
            draft = self.invoke(step, payload)
            draft["seconds"] = time.monotonic() - started
            head = draft.get("head", "")
            if (not isinstance(head, str) or not SHA.fullmatch(head)
                    or draft.get("family") != self.draft_family):
                raise ValueError("draft requires an exact head from the configured drafting family")
            branch = draft.get("branch")
            if not isinstance(branch, str) or not branch or branch in ("main", "stage"):
                raise ValueError("draft requires an isolated branch")
            payload.update(head=head, branch=branch, base=draft.get("base", ""))
            self.ledger.advance(claim, "drafted", head=head, evidence=draft)
            step = "review"
            self.ledger.record_run(claim, lane=self.lane, step=step)
            self.ledger.assert_owned(claim)
            started = time.monotonic()
            review = self.invoke(step, payload)
            review["seconds"] = time.monotonic() - started
            if (review.get("head") != head or review.get("family") != self.review_family
                    or review.get("verdict") != "pass"):
                reason = "review did not pass at the exact head"
                self.ledger.advance(claim, "needs_fix", reason=reason,
                                    evidence=review)
                return "needs_fix"
            self.ledger.advance(claim, "reviewed", head=head, evidence=review)
            step = "check"
            self.ledger.record_run(claim, lane=self.lane, step=step)
            self.ledger.assert_owned(claim)
            check = self.invoke(step, payload)
            if check.get("head") != head or check.get("passed") is not True:
                reason = "checks did not pass at the exact head"
                if isinstance(check.get("detail"), str) and check["detail"]:
                    reason += ": " + check["detail"]
                self.ledger.advance(claim, "needs_fix", reason=reason, evidence=check)
                return "needs_fix"
            step = "land"
            self.ledger.record_run(claim, lane=self.lane, step=step)
            self.ledger.assert_owned(claim)
            receipt = self.invoke(step, payload)
            commit = receipt.get("commit", "")
            if (receipt.get("head") != head or receipt.get("landed") is not True
                    or receipt.get("target") != "stage"
                    or not isinstance(commit, str) or not SHA.fullmatch(commit)):
                raise ValueError("stage landing receipt is missing or inconsistent")
            self.ledger.advance(claim, "landed", head=head, receipt=receipt,
                                evidence={"check": check, "receipt": receipt})
            outcome = "landed"
            return "landed"
        except LostLease:
            # Never write through a superseded token or claim that an uncertain merge failed.
            self.ledger.recover()
            outcome, reason = "lease_lost", "claim lost; inspect external effects"
            return "lease_lost"
        except Exception as exc:
            reason = f"{step}: {exc}" if isinstance(exc, CommandFailed) else f"{step}: {type(exc).__name__}"
            if step == "land":
                reason += "; landing uncertain; reconcile remote before retry"
            try:
                self.ledger.advance(claim, "needs_fix", reason=reason, chain_error=True)
            except LostLease:
                self.ledger.recover()
                outcome = "lease_lost"
                return "lease_lost"
            return "needs_fix"
        finally:
            self.ledger.record_run(claim, lane=self.lane, step=outcome, reason=reason, terminal=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--lane", choices=("codex", "claude-api"))
    parser.add_argument("--install-schema", action="store_true")
    parser.add_argument("--admit", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    from praxis.sweep_day import SweepCalendar
    ledger = Ledger(os.environ[config["dsn_env"]], calendar=SweepCalendar(**config["sweep_day"]))
    timeout = int(config["command_timeout_seconds"])
    lease = int(config["lease_seconds"])
    # All four effectful commands must finish before this fixed lease expires.
    if lease < 4 * timeout + 60:
        raise ValueError("lease must cover all four command timeouts plus 60 seconds")
    commands = config.get("commands")
    if "native" in config:
        commands = {step: [sys.executable, "-m", "praxis.adapters", "--config",
                           str(args.config.resolve()), step]
                    for step in ("budget", "draft", "review", "check", "land")}
    native = config.get("native", {})
    spool = Path(native["trace_spool"]) if native.get("trace_spool") else None
    adapters = CommandAdapters(commands, timeout)
    enabled = config.get("draft_lanes", ["codex"])
    if (not isinstance(enabled, list) or not enabled or len(enabled) != len(set(enabled))
            or not set(enabled) <= {"codex", "claude-api"}):
        raise ValueError("invalid drafting lanes")
    if args.lane and args.lane not in enabled:
        raise ValueError("drafting lane is not enabled")
    lanes = [args.lane] if args.lane else enabled
    runner = Runner(ledger, adapters, lease_seconds=lease, lane=lanes[0], trace_spool=spool)
    if args.dry_run:
        if args.install_schema or args.admit:
            raise ValueError("dry-run cannot install or admit")
        print(json.dumps(runner.dry_run(args.limit)))
        return 0
    if args.install_schema:
        ledger.install()
    if args.admit:
        from praxis.ledger import Issue
        for row in json.loads(args.admit.read_text()):
            ledger.admit(Issue(**row))
        return 0
    if args.install_schema:
        return 0
    if "native" in config and spool is None:
        raise ValueError("native execution requires a durable trace_spool")
    results = {lane: Runner(ledger, adapters, lease_seconds=lease, lane=lane, trace_spool=spool).once()
               for lane in lanes}
    paths = [Path(p) for p in config["old_engine_files"]]
    if any(not p.parent.is_dir() for p in paths):
        raise ValueError("old-engine source directory unavailable")
    old_lines = sum(len(p.read_text().splitlines()) for p in paths if p.is_file())
    package_lines = sum(len(p.read_text().splitlines()) for p in Path(__file__).parent.glob("*.py"))
    metrics = ledger.publish_daily(ledger.calendar.day(datetime.now(UTC)), old_engine_lines=old_lines,
                                   package_lines=package_lines)
    result = next(iter(results.values())) if len(results) == 1 else "complete"
    print(json.dumps({"result": result, "results": results, "metrics": metrics}))
    return int(any(result in ("needs_fix", "lease_lost") for result in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
