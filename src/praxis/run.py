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

from praxis.ledger import SHA, Claim, Ledger, LostLease
from praxis.process import CommandFailed, child_environment, failure_summary


def source_lines(paths: list[Path]) -> int:
    """Non-blank, non-comment lines: the one counter for package_lines and the size budget."""
    return sum(1 for p in paths if p.is_file() for line in p.read_text().splitlines()
               if line.strip() and not line.lstrip().startswith("#"))


class ReviewUnavailable(RuntimeError):
    """Every allowed reviewer failed; the item waits with each reviewer's reason."""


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


# Each model's family; the reviewer of an item is never the drafter's family.
FAMILIES = {"codex": "openai", "claude-api": "anthropic", "gemini": "google"}
# Models with a drafting adapter, and the complexities each may claim.
DRAFT_COMPLEXITIES = {"codex": ("low", "mid", "high"), "claude-api": ("low", "mid")}
# The host's original role keys for the subscription meter; the frozen daily start keeps its key.
CODEX_METER = "draft"


def validate_order(names: object, kind: str) -> list[str]:
    if (not isinstance(names, list) or not names or len(names) != len(set(names))
            or not set(names) <= set(FAMILIES)):
        raise ValueError(f"invalid {kind} order")
    return list(names)


def draft_order(config: dict[str, Any], now: datetime) -> list[str]:
    """The drafting order: a dated override until its `until`, then the standing `draft` list.

    `draft_until` is {"order": [...], "until": an aware ISO time}, so a one-night order reverts
    on its own. A malformed override is a configuration error, never a silent standing list.
    """
    standing = validate_order(config.get("draft", config.get("draft_lanes", ["codex"])), "drafting")
    override = config.get("draft_until")
    if override is None:
        return standing
    until = datetime.fromisoformat(override["until"])
    if until.tzinfo is None:
        raise ValueError("draft_until requires an aware until")
    return validate_order(override["order"], "drafting") if now < until else standing


def drafted(draft: dict[str, Any], family: str) -> tuple[str, str]:
    """A pushed draft's exact head and isolated branch, from the configured drafting family."""
    head, branch = draft.get("head", ""), draft.get("branch")
    if not isinstance(head, str) or not SHA.fullmatch(head) or draft.get("family") != family:
        raise ValueError("draft requires an exact head from the configured drafting family")
    if not isinstance(branch, str) or not branch or branch in ("main", "stage"):
        raise ValueError("draft requires an isolated branch")
    return head, branch


def select(drafters: list[str], reviewers: list[str],
           refusals: dict[str, str | None]) -> list[tuple[str, list[str]]]:
    """Each allowed drafter, in order, with its allowed opposite-family reviewers, in order."""
    pairs = []
    for drafter in drafters:
        if refusals.get(drafter, "not evaluated") is not None or drafter not in DRAFT_COMPLEXITIES:
            continue
        allowed = [r for r in reviewers if FAMILIES[r] != FAMILIES[drafter]
                   and refusals.get(r, "not evaluated") is None]
        if allowed:
            pairs.append((drafter, allowed))
    return pairs


class Runner:
    def __init__(self, ledger: Ledger, adapters: Adapters, *, lease_seconds: int, lane: str = "codex",
                 trace_spool: Path | None = None, drafters: list[str] | None = None,
                 reviewers: list[str] | None = None,
                 reviewer_visibility: dict[str, list[str]] | None = None,
                 review_waiver: dict[str, Any] | None = None) -> None:
        self.drafters = validate_order(drafters or [lane], "drafting")
        self.reviewers = validate_order(reviewers or ["codex", "claude-api"], "review")
        self.review_waiver = review_waiver or {}
        # Unlisted models may review public and private items; a listed one only what it names.
        self.reviewer_visibility = reviewer_visibility or {}
        self.ledger = ledger
        self.adapters = adapters
        self.lease_seconds = lease_seconds
        self.trace_spool = trace_spool
        self.lane = self.drafters[0]
        self.draft_family = FAMILIES[self.lane]
        self.review_family = ""

    def waived(self, now: datetime) -> str | None:
        """The operator's review waiver while it is switched on and before its hard stop.

        Anything malformed is no waiver: review-first is the default and the fallback.
        """
        waiver = self.review_waiver
        try:
            until = datetime.fromisoformat(waiver["until"])
            if waiver.get("active") is True and until.tzinfo is not None and now < until:
                return waiver["until"]
        except (KeyError, TypeError, ValueError):
            pass
        return None

    def visible(self, reviewer: str) -> tuple[str, ...]:
        return tuple(self.reviewer_visibility.get(reviewer, ("public", "private")))

    def refusals(self, budget: dict[str, Any], now: datetime,
                 names: list[str]) -> dict[str, str | None]:
        """Why each listed model may not run now, or None. Unknown is always a refusal."""
        models = budget.get("models")
        models = models if isinstance(models, dict) else {}
        unavailable = budget.get("unavailable")
        unavailable = unavailable if isinstance(unavailable, dict) else {}
        result: dict[str, str | None] = {}
        for name in names:
            if name in unavailable:
                result[name] = f"unavailable: {unavailable[name]}"
            elif name == "codex":
                meter = models.get("codex", models.get(CODEX_METER))
                if not isinstance(meter, dict) or not meter:
                    result[name] = "no usage meter"
                else:
                    verdict = self.ledger.budget({CODEX_METER: meter}, now)["models"][CODEX_METER]
                    result[name] = None if verdict["allowed"] is True else verdict["reason"]
            elif name == "claude-api":
                credit = budget.get("credit")
                allowed = isinstance(credit, dict) and credit.get("allowed") is True
                result[name] = None if allowed else "credit admission not confirmed"
            else:
                meter = models.get(name)
                if not isinstance(meter, dict) or not meter:
                    result[name] = "no spend meter"
                else:
                    verdict = self.ledger.spend(meter, family=FAMILIES[name], now=now)
                    result[name] = None if verdict["allowed"] is True else verdict["reason"]
        return result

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

    def review(self, claim: Claim, payload: dict[str, Any], reviewers: list[str]) -> dict[str, Any]:
        """The first listed reviewer that answers. A failed call (a usage refusal, an outage)
        moves to the next allowed opposite-family reviewer; a verdict is never re-asked."""
        failures: list[str] = []
        for reviewer in reviewers:
            self.review_family = FAMILIES[reviewer]
            self.ledger.record_run(claim, lane=self.lane, step="review", reviewer=reviewer)
            self.ledger.assert_owned(claim)
            started = time.monotonic()
            try:
                review = self.invoke("review", {**payload, "reviewer": reviewer})
            except CommandFailed as exc:
                failures.append(f"{reviewer}: {exc}")
                continue
            except (RuntimeError, ValueError, OSError) as exc:
                if isinstance(exc, LostLease):
                    raise
                failures.append(f"{reviewer}: {type(exc).__name__}")
                continue
            review.update(seconds=time.monotonic() - started, reviewer=reviewer,
                          failed_reviewers=failures)
            return review
        raise ReviewUnavailable("; ".join(failures) or "no allowed reviewer for this item")

    def refused(self, claim: Claim, step: str, result: dict[str, Any]) -> str:
        """A step that refused before pushing anything is a certain needs_fix, not a chain error:
        a draft the drafting rules turned down, or a landing that stage moved under. Its reason."""
        why = result.get("reason") or None
        done = {"draft": "drafted", "land": "landed"}[step]
        if result.get("pushed") is not False or result.get(done) is not False or not isinstance(why, str):
            return ""
        reason = f"{step} refused before push: {why}"
        self.ledger.advance(claim, "needs_fix", reason=reason, evidence=result)
        return reason

    def dry_run(self, limit: int = 3) -> list[dict[str, Any]]:
        """Inspect ready issues only; no claims, schema changes or external effects."""
        return self.ledger.preview(limit)

    def once(self) -> str:
        if self.trace_spool is not None:
            from praxis.telemetry import drain
            drain(self.ledger, self.trace_spool)
        self.ledger.recover()
        waiver = self.waived(datetime.now(UTC))
        names = list(dict.fromkeys(self.drafters + ([] if waiver else self.reviewers)))
        budget = self.adapters.invoke("budget", {"lane": self.lane, "models": names})
        now = datetime.now(UTC)
        refusals = self.refusals(budget if isinstance(budget, dict) else {}, now, names)
        selection: dict[str, Any] = {"at": now.isoformat(), "drafters": self.drafters,
                                     "reviewers": self.reviewers, "refusals": refusals,
                                     "review_waived_until": waiver,
                                     "no_draft_adapter": [d for d in self.drafters
                                                          if d not in DRAFT_COMPLEXITIES]}
        claim = None
        pairs = ([(d, []) for d in self.drafters if d in DRAFT_COMPLEXITIES and refusals.get(d) is None]
                 if waiver else select(self.drafters, self.reviewers, refusals))
        for drafter, reviewers in pairs:
            visibilities = ("public", "private") if waiver else tuple(
                v for v in ("public", "private") if any(v in self.visible(r) for r in reviewers))
            claim = self.ledger.claim(self.lease_seconds, complexities=DRAFT_COMPLEXITIES[drafter],
                                      lane=drafter, visibilities=visibilities)
            if claim is not None:
                break
        else:
            selection["result"] = "idle" if pairs else "wait: no allowed drafter with an allowed reviewer"
            self.ledger.record_selection(now, selection)
            return "idle" if pairs else "budget_stop"
        visibility = claim.specification.get("visibility")
        reviewers = [r for r in reviewers if visibility in self.visible(r)]
        self.lane, self.draft_family = drafter, FAMILIES[drafter]
        selection.update(result="claimed", drafter=drafter, reviewers_for_item=reviewers,
                         item=f"{claim.repo}#{claim.issue}")
        self.ledger.record_selection(now, selection)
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
            if reason := self.refused(claim, step, draft):
                return "needs_fix"
            head, branch = drafted(draft, self.draft_family)
            payload.update(head=head, branch=branch, base=draft.get("base", ""), target=draft.get("target"))
            self.ledger.advance(claim, "drafted", head=head, evidence=draft)
            step = "review"
            if waiver:
                # Operator waiver: land on checks alone; the authority check still holds red lines.
                self.ledger.record_run(claim, lane=self.lane, step=step, reviewer="waived")
                review = {"head": head, "review": "waived", "waived_until": waiver,
                          "family": "", "verdict": "pass"}
                self.review_family = ""
            else:
                review = self.review(claim, payload, reviewers)
            if (review.get("head") != head or review.get("family") != self.review_family
                    or (not waiver and review.get("family") == self.draft_family)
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
            if reason := self.refused(claim, step, receipt):
                return "needs_fix"
            commit = receipt.get("commit", "")
            if (receipt.get("head") != head or receipt.get("landed") is not True
                    or not receipt.get("target") or receipt.get("target") != payload["target"]
                    or not isinstance(commit, str) or not SHA.fullmatch(commit)):
                raise ValueError("landing receipt is missing or inconsistent")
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
            reason = (f"{step}: {exc}" if isinstance(exc, (CommandFailed, ReviewUnavailable))
                      else f"{step}: {type(exc).__name__}")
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
    # Ordered fallback lists: the first allowed drafter with an allowed opposite-family reviewer runs.
    drafters = draft_order(config, datetime.now(UTC))
    reviewers = validate_order(config.get("review", ["codex", "claude-api"]), "review")
    if args.lane and args.lane not in drafters:
        raise ValueError("drafting lane is not enabled")
    visibility = config.get("reviewer_visibility", {})
    if not isinstance(visibility, dict) or any(
            name not in FAMILIES or not isinstance(v, list) or not set(v) <= {"public", "private"}
            for name, v in visibility.items()):
        raise ValueError("invalid reviewer visibility")
    runner = Runner(ledger, adapters, lease_seconds=lease, trace_spool=spool,
                    drafters=[args.lane] if args.lane else drafters, reviewers=reviewers,
                    reviewer_visibility=visibility, review_waiver=config.get("review_waiver"))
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
    outcome = runner.once()
    results = {runner.lane: outcome}
    paths = [Path(p) for p in config["old_engine_files"]]
    if any(not p.parent.is_dir() for p in paths):
        raise ValueError("old-engine source directory unavailable")
    old_lines = source_lines(paths)
    package_lines = source_lines(sorted(Path(__file__).parent.glob("*.py")))
    metrics = ledger.publish_daily(ledger.calendar.day(datetime.now(UTC)), old_engine_lines=old_lines,
                                   package_lines=package_lines)
    result = outcome
    print(json.dumps({"result": result, "results": results, "metrics": metrics}))
    return int(any(result in ("needs_fix", "lease_lost") for result in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
