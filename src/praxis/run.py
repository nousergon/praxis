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
from praxis.process import child_environment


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
        # Temporary files bound Python memory; stderr never enters the ledger or console.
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
                    raise RuntimeError(f"{step} command failed")
            if output.tell() > 1024 * 1024:
                raise ValueError("adapter response too large")
            output.seek(0)
            result = json.load(output)
        if not isinstance(result, dict):
            raise ValueError("adapter must return a JSON object")
        return result


class Runner:
    def __init__(self, ledger: Ledger, adapters: Adapters, *, lease_seconds: int) -> None:
        self.ledger = ledger
        self.adapters = adapters
        self.lease_seconds = lease_seconds

    def dry_run(self, limit: int = 3) -> list[dict[str, Any]]:
        """Inspect ready issues only; no claims, schema changes or external effects."""
        return self.ledger.preview(limit)

    def once(self) -> str:
        self.ledger.recover()
        budget = self.adapters.invoke("budget", {})
        meters = budget.get("models", {})
        if not isinstance(meters, dict) or set(meters) != {"draft", "review"}:
            return "budget_stop"
        if self.ledger.budget(meters, datetime.now(UTC))["allowed"] is not True:
            return "budget_stop"
        claim = self.ledger.claim(self.lease_seconds)
        if claim is None:
            return "idle"
        payload: dict[str, Any] = {"repo": claim.specification.get("target_repo") or claim.repo,
                                   "tracker_repo": claim.repo, "tracker_issue": claim.issue,
                                   "issue": claim.issue, "claim": claim.token,
                                   "specification": claim.specification}
        step = "draft"
        try:
            self.ledger.assert_owned(claim)
            started = time.monotonic()
            draft = self.adapters.invoke(step, payload)
            draft["seconds"] = time.monotonic() - started
            head = draft.get("head", "")
            if not isinstance(head, str) or not SHA.fullmatch(head) or draft.get("family") != "openai":
                raise ValueError("draft requires an exact head from the configured drafting family")
            branch = draft.get("branch")
            if not isinstance(branch, str) or not branch or branch in ("main", "stage"):
                raise ValueError("draft requires an isolated branch")
            payload.update(head=head, branch=branch, base=draft.get("base", ""))
            self.ledger.advance(claim, "drafted", head=head, evidence=draft)
            step = "review"
            self.ledger.assert_owned(claim)
            started = time.monotonic()
            review = self.adapters.invoke(step, payload)
            review["seconds"] = time.monotonic() - started
            if (review.get("head") != head or review.get("family") != "anthropic"
                    or review.get("verdict") != "pass"):
                self.ledger.advance(claim, "needs_fix", reason="review did not pass at the exact head",
                                    evidence=review)
                return "needs_fix"
            self.ledger.advance(claim, "reviewed", head=head, evidence=review)
            step = "check"
            self.ledger.assert_owned(claim)
            check = self.adapters.invoke(step, payload)
            if check.get("head") != head or check.get("passed") is not True:
                self.ledger.advance(claim, "needs_fix", reason="checks did not pass at the exact head")
                return "needs_fix"
            step = "land"
            self.ledger.assert_owned(claim)
            receipt = self.adapters.invoke(step, payload)
            commit = receipt.get("commit", "")
            if (receipt.get("head") != head or receipt.get("landed") is not True
                    or receipt.get("target") != "stage"
                    or not isinstance(commit, str) or not SHA.fullmatch(commit)):
                raise ValueError("stage landing receipt is missing or inconsistent")
            self.ledger.advance(claim, "landed", head=head, receipt=receipt,
                                evidence={"check": check, "receipt": receipt})
            return "landed"
        except LostLease:
            # Never write through a superseded token or claim that an uncertain merge failed.
            self.ledger.recover()
            return "lease_lost"
        except Exception as exc:
            reason = f"{step}: {type(exc).__name__}"
            if step == "land":
                reason += "; landing uncertain; reconcile remote before retry"
            try:
                self.ledger.advance(claim, "needs_fix", reason=reason, chain_error=True)
            except LostLease:
                self.ledger.recover()
                return "lease_lost"
            return "needs_fix"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=3)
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
    review_key_env = config.get("native", {}).get("review", {}).get("key_env")
    runner = Runner(ledger, CommandAdapters(commands, timeout, review_key_env), lease_seconds=lease)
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
    result = runner.once()
    paths = [Path(p) for p in config["old_engine_files"]]
    if any(not p.parent.is_dir() for p in paths):
        raise ValueError("old-engine source directory unavailable")
    old_lines = sum(len(p.read_text().splitlines()) for p in paths if p.is_file())
    package_lines = sum(len(p.read_text().splitlines()) for p in Path(__file__).parent.glob("*.py"))
    metrics = ledger.publish_daily(ledger.calendar.day(datetime.now(UTC)), old_engine_lines=old_lines,
                                   package_lines=package_lines)
    print(json.dumps({"result": result, "metrics": metrics}))
    return 1 if result in ("needs_fix", "lease_lost") else 0


if __name__ == "__main__":
    raise SystemExit(main())
