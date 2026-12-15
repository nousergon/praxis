"""One durable issue state machine; no deployment facts or model calls."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal, TypeGuard, assert_never
from uuid import uuid4

from praxis.models import marks, words
from praxis.records import COMPLEXITIES, SHA, VISIBILITIES, Issue
from praxis.store import DEFAULT_DSN, Store, open_store
from praxis.sweep_day import SweepCalendar

ReasonCode = Literal[
    "adopt_stopped", "agent_job_failed", "reconcile", "setup_failed", "gate_could_not_run", "token_limit",
    "issue_unclear", "found_done_refused", "claimed_done_gate_red", "spec_blocked",
    "out_of_scope_files", "no_cross_family_reviewer", "checks_red", "review_findings",
    "adopt_refreshed", "adopt_conflicted", "merge_closed", "merge_ejected", "merge_unknown", "draft_failed",
]
ActionKind = Literal[
    "retry_other_model", "uncounted", "park",
    "to_agent: split", "to_agent: rewrite", "to_agent: close", "to_agent: fix",
]
ActiveStage = Literal["claimed", "drafted", "reviewed"]
TerminalStage = Literal["landed", "found_done", "refiled", "needs_fix"]
AdvanceStage = Literal["drafted", "reviewed", "landed", "found_done", "refiled", "needs_fix"]
RequeueBucket = Literal["requeue", "stop", "park"]


def _is_dict(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def _is_advance_stage(value: str) -> TypeGuard[AdvanceStage]:
    return value in (*NEXT.values(), FOUND_DONE, REFILED, "needs_fix")


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())

ENGINE = "praxis-run"
#: A needs_fix reason from Praxis's own draft setup, before any model call: the setup hold's reason,
#: or the chain error a runner before the hold wrote for a Git or OS failure at the draft step
#: (2026-12-08: a full disk). Matched in SQL; such a failure never spends the item's one retry.
SETUP_FAILURE = (r"^(setup failed before a model call|draft: adapter command failed: python exited 1: "
                 r"(CommandFailed: git exited [0-9]{1,3}|OSError)$)")
#: A needs_fix whose landing gate never judged the draft: it could not run (GateCouldNotRun: a
#: timeout, a host permit wait that expired, a crashed checker), it ran out of the step's time or
#: never started, or the draft step itself timed out. Like a setup failure it says nothing about the
#: item, so it never spends the one retry (2026-12-11: gates sharing one memory-capped service
#: failed this way on 31 of 229 ready needs_fix rows, 14 of which had already spent their retry).
GATE_NEVER_JUDGED = (r"(GateCouldNotRun: |the landing gate did not (finish before|start)"
                     r"|^draft: adapter command failed: python exited 1: TimeoutExpired$)")
#: A landing refusal whose reason carries this is a pull request held open for a person's merge (a
#: red line): its needs_fix row is never requeued, so intake never opens a second one for the issue.
WAITING_ON_MERGE = "waiting on merge"
#: How many counted drafts an item gets (Brian 12-11 16:18Z question; Adviser proposal).
ATTEMPTS = 2
#: What happens after a needs_fix, by its reason code. `RETRY`: one more draft, by a model other than
#: the last drafter (`LAST_DRAFTER`), led by the code and its evidence. `UNCOUNTED`: the failure says
#: nothing about the item and never counts toward ATTEMPTS. `PARK`: a person reconciles external
#: effects first. A `TO_AGENT` action stops the item for an agent with what it should do.
RETRY: Literal["retry_other_model"] = "retry_other_model"
UNCOUNTED: Literal["uncounted"] = "uncounted"
PARK: Literal["park"] = "park"
TO_AGENT = "to_agent"
#: Leads the needs_fix reason of a claimed `TO_AGENT` item (an agent job, `Claim.job`) that ended
#: without its action done: a person looks next, so an agent job never loops between lanes.
AGENT_JOB_FAILED = "agent job failed: "
#: Leads the needs_fix reason of an adopted pull request (`Issue.adopt`) whose action would stop it
#: for an agent. An agent job briefs a drafter to split, rewrite or close a tracker issue in a fresh
#: worktree at the base (`adapters.AGENT_JOB`), while an adopted item's draft step only pins the
#: operator's existing head and the operator owns its landing route: no agent action reaches that
#: pull request, so a person decides, with the stop it would have had after this prefix.
ADOPT_STOPPED = "adopt_stopped: "
PROPOSAL_REFUSED = "proposal refused by review"
#: The prefix of a review refusal of a proposal that met the contract. A proposal only reaches a
#: reviewer after `proposal_issue` accepted it, so every such refusal is a reviewer's second opinion:
#: it stops the item for a person (`AGENT_JOB_FAILED`), and this prefix makes it countable apart
#: from a refusal of a proposal that broke the contract (2026-12-14: 12 of 63 needs_fix in 24 hours).
PROPOSAL_REFUSED_VALID = PROPOSAL_REFUSED + " of a contract-valid proposal: "
#: The one table: each needs_fix reason's code (first match; else `OTHER`), its pattern, which
#: Postgres and Python both read, and its action. No model call classifies a failure.
REASONS: dict[ReasonCode, tuple[str, ActionKind]] = {
    "adopt_stopped": ("^" + ADOPT_STOPPED, PARK),
    "adopt_refreshed": (r"^adopt_refreshed$", UNCOUNTED),
    "adopt_conflicted": (r"^adopt_conflicted: ", PARK),
    "agent_job_failed": ("^" + AGENT_JOB_FAILED, PARK),
    "reconcile": (r"^lease expired|landing uncertain|closing uncertain|filing uncertain|" + WAITING_ON_MERGE,
                  PARK),
    "setup_failed": (SETUP_FAILURE, UNCOUNTED),
    "gate_could_not_run": (GATE_NEVER_JUDGED, UNCOUNTED),
    "token_limit": (r"hit the output token limit", "to_agent: split"),
    "issue_unclear": (r"the (drafter|reviewer) says unclear", "to_agent: rewrite"),
    "found_done_refused": (r"^found done refused by review", "to_agent: close"),
    #: A drafter's evidenced done claim whose landing gate is red at the unchanged base: nothing was
    #: drafted, so no second draft is spent; a person fixes the base or the claim.
    "claimed_done_gate_red": (r"^claimed_done_gate_red\b", PARK),
    #: The drafter says the work needs a file outside the issue's Files or an exception to a frozen
    #: area: the issue's specification needs changing, so an agent rewrites it for the refile path.
    "spec_blocked": (r"^spec_blocked\b", "to_agent: rewrite"),
    #: A draft changed files outside the issue's Files: the specification needs the full edit surface,
    #: so an agent rewrites it for the refile path with the changed files named.
    "out_of_scope_files": (r"^out_of_scope_files\b", "to_agent: rewrite"),
    #: The item has no reviewer of another family: drafting it could only spend calls on a review that
    #: cannot pass, so the claim refuses before any draft. A person configures the reviewer.
    "no_cross_family_reviewer": (r"^no_cross_family_reviewer\b", PARK),
    "checks_red": (r"draft checks red|^checks did not pass at the exact head", RETRY),
    "review_findings": (r"^review did not pass at the exact head", RETRY),
    "merge_closed": (r"^pull request closed unmerged", PARK),
    "merge_ejected": (r"^merge queue ejected the pull request", RETRY),
    "merge_unknown": (r"^pull request state unknown", PARK),
}
OTHER: ReasonCode = "draft_failed"
#: A failure code whose requeue backs off: the gate never judged the draft, so the next claim fails the
#: same way until its cause clears (2026-12-11: three items whose box gate exited 2 in its image build
#: were re-claimed every 3.5 minutes, each claim spending calls and holding a lane slot). The item
#: waits BACKOFF doubled per consecutive such failure, up to BACKOFF_CAP, or until the operator's
#: environment (its pin and route configuration, `requeue_outcomes(environment=)`) differs from the one it
#: failed under. The hold is recorded on the row (`hold`).
BACKOFF_CODE: ReasonCode = "gate_could_not_run"
BACKOFF, BACKOFF_CAP = timedelta(minutes=15), timedelta(hours=4)
#: A target repository is known not to run its gate while this many of its items are held for
#: BACKOFF_CODE: its other ready items are not claimed, so no draft is spent on a gate that cannot run.
ROUTE_HELD = 2
#: The needs_fix reasons that never count toward an item's attempts, matched in SQL.
NO_RETRY_SPENT = "|".join(f"({pattern})" for pattern, action in REASONS.values() if action == UNCOUNTED)


def code(reason: str) -> ReasonCode:
    """Pure. A needs_fix reason's code: the first `REASONS` row it matches, else `OTHER`."""
    for reason_code, (pattern, _) in REASONS.items():
        if re.search(pattern, reason):
            return reason_code
    return OTHER


def legacy_proposal_refusal(row: dict[str, Any]) -> bool:
    """A pre-contract review refusal had no contract check in its evidence and never reached filing."""
    reason = row["reason"]
    history = row["history"]
    if not reason.startswith(AGENT_JOB_FAILED + PROPOSAL_REFUSED) or not history:
        return False
    entry = history[-1]
    evidence: object = entry.get("evidence")
    checked = _is_dict(evidence) and evidence.get("proposal_checked") is True
    return entry.get("stage") == "needs_fix" and entry.get("reason") == reason and not checked


def backoff(history: list[dict[str, Any]], now: datetime, environment: str,
            hold: dict[str, Any]) -> dict[str, Any] | None:
    """Pure. The hold on an item whose last failure is BACKOFF_CODE, or None to release it: its
    consecutive such failures n wait BACKOFF * 2**(n-1), capped at BACKOFF_CAP, from the last one,
    unless the environment it was held under has changed since."""
    failures = [h for h in history if h.get("stage") == "needs_fix"]
    streak = 0
    for entry in reversed(failures):
        if code(str(entry.get("reason") or "")) != BACKOFF_CODE:
            break
        streak += 1
    if not streak:
        return None
    held = hold.get("environment", environment) if hold.get("code") == BACKOFF_CODE else environment
    if environment and held != environment:
        return None
    until = datetime.fromisoformat(str(failures[-1]["at"])) + min(BACKOFF * 2 ** (streak - 1), BACKOFF_CAP)
    if now >= until:
        return None
    return {"code": BACKOFF_CODE, "streak": streak, "until": until.isoformat(), "environment": held}


def action(reason: str, failures: list[str] | tuple[str, ...]) -> tuple[ActionKind, ReasonCode]:
    """Pure. What a needs_fix row calls for, with the code it acts on: its reason's own action, and
    for a counted failure (`failures`: the item's counted reasons, oldest first) a `TO_AGENT` fix at
    the ATTEMPTS-th."""
    acted = code(reason)
    then: ActionKind = REASONS[acted][1] if acted in REASONS else RETRY
    if then == RETRY and len(failures) >= ATTEMPTS:
        return "to_agent: fix", acted
    return then, acted


def requeue_bucket(then: ActionKind) -> RequeueBucket:
    """Pure. How `Ledger.requeue` disposes of a classified needs_fix action."""
    match then:
        case "retry_other_model" | "uncounted":
            return "requeue"
        case "to_agent: split" | "to_agent: rewrite" | "to_agent: close" | "to_agent: fix":
            return "stop"
        case "park":
            return "park"
        case _:
            assert_never(then)


def stopped(then: ActionKind, reason_code: ReasonCode, reason: str, *, adopted: bool = False) -> str:
    """Pure. The reason an item stops for an agent with: its action and code, then the evidence.
    A reason that already leads with its own code is not repeated. An adopted pull request is never
    agent work (`ADOPT_STOPPED`), so its stop leads with that code and parks for a person."""
    stop = f"{then} ({reason_code}): {reason.removeprefix(f'{reason_code}: ')}"
    return ADOPT_STOPPED + stop if adopted else stop


ACTIVE: tuple[ActiveStage, ...] = ("claimed", "drafted", "reviewed")
NEXT: dict[ActiveStage, AdvanceStage] = {"claimed": "drafted", "drafted": "reviewed", "reviewed": "landed"}
#: The terminal stage of an item whose base already met its acceptance: a drafter's evidenced claim
#: that an opposite-family reviewer passed at that exact base, the issue closed with both (Brian
#: 2026-12-11 02:26Z). Reached from `claimed`: nothing was drafted.
FOUND_DONE: Literal["found_done"] = "found_done"
#: The terminal stage of an agent job whose split or rewrite an opposite-family reviewer passed at the
#: exact base and the operator's file command filed as new issues, which intake admits. Reached from
#: `claimed`: nothing was drafted.
REFILED: Literal["refiled"] = "refiled"
#: Each sweep day's terminal outcomes.
TERMINAL: tuple[TerminalStage, ...] = ("landed", FOUND_DONE, REFILED, "needs_fix")


def previous_stages(stage: AdvanceStage) -> list[ActiveStage]:
    """Pure. The active stage(s) a claim may legally advance from into `stage`."""
    match stage:
        case "needs_fix":
            return list(ACTIVE)
        case "found_done" | "refiled" | "drafted":
            return ["claimed"]
        case "reviewed":
            return ["drafted"]
        case "landed":
            return ["reviewed"]
        case _:
            assert_never(stage)
#: The resting stage of an item intake no longer admits (`Ledger.withdraw`): never claimed, never a
#: failure, and returned to ready by `admit` when intake admits the issue again.
WITHDRAWN = "withdrawn"


class LostLease(RuntimeError):
    """The caller no longer owns this issue; no more external effects are permitted."""


@dataclass(frozen=True)
class Claim:
    repo: str
    issue: int
    token: str
    specification: dict[str, Any]
    #: The visibility the item was claimed at, which its reviewers must be cleared for.
    visibility: str
    #: The item's earlier counted failures, oldest first: its next draft's brief.
    failures: tuple[str, ...] = ()
    #: An agent job: the `TO_AGENT` reason the item stopped with (its action, code and evidence),
    #: which is the job's brief; "" for an ordinary draft.
    job: str = ""


@dataclass(frozen=True)
class RequeueOutcome:
    ready: int = 0
    agent_jobs: int = 0


class Ledger:
    def __init__(self, dsn: str | None = None, *, calendar: SweepCalendar | None = None,
                 store: Store | None = None) -> None:
        self.dsn = dsn or DEFAULT_DSN
        self.store = store or open_store(self.dsn)
        self.calendar = calendar or SweepCalendar()

    def execute(self, sql: str, params: tuple[object, ...] = ()) -> list[dict[str, Any]]:
        return self.store.execute(sql, params)

    def install(self) -> None:
        """Add columns only; preserve existing stages, rows, leases and callers."""
        self.store.install()

    def record_run(self, claim: Claim, *, lane: str, step: str, reason: str = "",
                   terminal: bool = False, reviewer: str = "", family: str = "",
                   policy_rule: str | None = None, policy_sha: str | None = None) -> None:
        """The run row with its call totals from the trace rows: every call's count and cost, and the
        draft step's turns, output tokens and largest single turn, and the largest request."""
        self.store.record_run(token=claim.token, repo=claim.repo, issue=claim.issue, lane=lane,
                              step=step, reason=reason, terminal=terminal, reviewer=reviewer,
                              family=family, policy_rule=policy_rule, policy_sha=policy_sha)

    def record_policy(self, policy_sha: str, rows: list[dict[str, Any]]) -> None:
        """Archive a policy atomically; repeated reads never rewrite its original copy."""
        self.store.record_policy(policy_sha, rows)

    def admit(self, issue: Issue, *, adopt_ready: bool = False) -> str:
        """Insert new work, explicitly adopt an unleased legacy ready issue, refresh the
        specification of this engine's own unleased ready row when intake reads it differently (its
        Files, Checks or marks changed), or return this engine's withdrawn row to the stage it was
        withdrawn from now that intake admits it again: ready, or needs_fix with its own failure
        reason, so `requeue` applies the retry rules to it as before. Returns "admitted", "adopted",
        "refreshed", "readmitted", or "" when nothing was written."""
        specification = issue.specification()
        return self.store.admit(issue, specification, adopt_ready=adopt_ready)

    def withdraw(self, refused: dict[tuple[str, int], str], *, environment: str,
                 now: datetime, before: datetime | None = None) -> int:
        """Rest this engine's unleased rows whose issues intake no longer admits, each with intake's
        own reason, so no lane claims what its push or gate must refuse (2026-12-09: three
        subscription-CLI drafts of issues declaring workflow files, admitted before intake refused such
        files, ended in pushes the remote rejected). A ready row moves, and so does a needs_fix row
        that `requeue` would send back to ready (`_classified`, the one eligibility decision, with
        requeue's `before`, `now` and `environment`; `environment` has no default, so a caller passes the
        same gate-environment digest it passes `requeue_outcomes` and a gate failure held under an
        older environment is released here too): requeue only acts on issues intake admits, so such a
        row otherwise sat needs_fix as if a requeue had stalled (2026-12-15: 31 rows). An agent job, a
        parked row, a row in its backoff, a legacy proposal refusal (requeue makes it an agent job)
        and a failure from the current sweep day stay needs_fix. Each needs_fix row moves only while
        it is still the failure that was read (`_rewrite`: its reason, claim token and age), so a
        newer failure written in between is never withdrawn. Withdrawn is not a failure and spends no
        retry: `admit` returns the row to the stage it left once intake admits the issue again, a
        needs_fix row with its failure reason. Returns rows moved."""
        if not refused:
            return 0
        if any(not _nonempty_str(why) for why in refused.values()):
            raise ValueError("withdraw requires a reason for each item")
        keys = list(refused)
        before = before or self.calendar.bounds(self.calendar.day(now))[0]
        ready = self.store.withdraw_ready(keys, refused)
        failed = self.store.rewrite_withdraw_failed(
            [(r, refused[(r["repo"], r["issue"])]) for r, then, _, hold in
             self._classified(keys, before, environment, now)
             if not hold and requeue_bucket(then) == "requeue"],
            before, ENGINE)
        return ready + len(failed)

    def adopt_frozen(self, issue: Issue, *, note: str) -> str | None:
        """Adopt an old-engine row frozen at any non-terminal stage into ``ready``.

        The old engine is off, so its rows outside ``ready`` can never move again. The caller
        decides the issue is admissible (open, prepared, unblocked); this moves only a row no
        engine of this package owns, that no live lease holds and that is not ``done``. The
        history records ``note`` and the stage the row left. Returns that stage, or None.
        """
        specification = issue.specification()
        if not note.strip():
            raise ValueError("adoption requires a note")
        return self.store.adopt_frozen(issue, specification, note)

    def preview(self, limit: int = 3) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        return self.store.preview(limit)

    def publish(self, decide: Callable[[dict[str, Any]], tuple[str, str]], limit: int = 500) -> int:
        """Decide the visibility of each unleased ready row whose current specification has no
        verdict yet, and record it with its reason and the digest of the exact specification decided.
        A verdict is written only while the row still holds that specification, so a text changed
        after the decision never carries it (fail closed). Returns rows decided."""
        if not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000")
        rows = self.store.publish_candidates(ENGINE, limit)
        written = 0
        for row in rows:
            try:
                visibility, why = decide(row["specification"])
            except Exception as exc:  # noqa: BLE001 - a check that cannot run is private, never public.
                visibility, why = "private", f"private: publication check could not run: {type(exc).__name__}"
            if visibility not in ("public", "private") or not _nonempty_str(why):
                visibility, why = "private", "private: publication check returned no verdict"
            written += self.store.publish_verdict(row["repo"], row["issue"], visibility, why,
                                                  row["digest"], ENGINE)
        return written

    def get(self, repo: str, issue: int) -> dict[str, Any]:
        row = self.store.get(repo, issue)
        if row is None:
            raise KeyError((repo, issue))
        return row

    def claim(self, lease_seconds: int, *,
              complexities: tuple[str, ...] = ("low", "mid", "high"), lane: str = "codex",
              visibilities: tuple[str, ...] = ("public", "private"), item: str | None = None,
              declined: tuple[str, ...] = (), jobs: tuple[str, ...] = (),
              adopt_reviewers: dict[str, list[str]] | None = None,
              author_families: tuple[str, ...] = (),
              alternates: tuple[dict[str, Any], ...] | None = None) -> Claim | None:
        """Lease the first ready item this lane may draft. A lane that declines marks claims only an
        item whose specification lists its marks and names none of them: an item admitted before
        marking says nothing about itself, so it waits for intake to refresh it (fail closed).

        A ready item whose last counted failure this lane drafted (`LAST_DRAFTER`) is left for
        another model. With `alternates`, the static rows (`draft`, `visibility`, `decline`) of
        every other drafter the configuration names, this lane also takes such an item when none of
        them may ever draft it (its complexity, visibility and marks), so an item only this lane may
        draft is retried here, once (`ATTEMPTS`), instead of waiting for a model that does not
        exist. An alternate that is only gated or busy now still may draft it, so the item waits.

        A lane given `jobs` (an agent lane) first takes an item stopped for an agent (a needs_fix whose
        reason leads with `TO_AGENT`) at one of those complexities, under the same visibility, mark and
        hold filters, as an agent job whose brief is that reason (`Claim.job`). `complexities` bounds
        only the ready items it drafts: an agent job pushes no draft, so it is not one.

        `Claim.job` is the branch the pick matched, never a reading of the reason text: the only
        needs_fix rows the pick admits are `agent_job` rows, so a ready row is never a job, whatever
        reason a requeue left on it."""
        if type(lease_seconds) is not int or not 1 <= lease_seconds <= 86400:
            raise ValueError("invalid lease duration")
        if not (complexities or jobs) or not {*complexities, *jobs} <= {"low", "mid", "high"}:
            raise ValueError("invalid complexity filter")
        if not visibilities or not set(visibilities) <= {"public", "private"}:
            raise ValueError("invalid visibility filter")
        if not marks(declined):
            raise ValueError("invalid declined marks")
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,63}", lane):
            raise ValueError("invalid lane name")
        if alternates is not None and not all(
                set(a) == {"draft", "visibility", "decline"} and words(a["draft"], COMPLEXITIES)
                and words(a["visibility"], VISIBILITIES) and marks(a["decline"])
                for a in alternates):
            raise ValueError("invalid alternate drafters")
        token = str(uuid4())
        row = self.store.claim(
            engine=ENGINE, token=token, lease_seconds=lease_seconds, complexities=complexities,
            visibilities=visibilities, lane=lane, item=item, declined=declined, jobs=jobs,
            adopt_reviewers=adopt_reviewers, author_families=author_families,
            alternates=alternates, no_retry_spent=NO_RETRY_SPENT)
        return Claim(row["repo"], row["issue"], token, row["specification"],
                     row["visibility"], tuple(str(r) for r in row["failures"]),
                     row["job"]) if row else None

    def assert_owned(self, claim: Claim) -> None:
        if not self.store.assert_owned(claim, engine=ENGINE, active=ACTIVE):
            raise LostLease("claim lost or expired")

    def advance(self, claim: Claim, stage: str, *, head: str = "", reason: str = "",
                receipt: dict[str, Any] | None = None, chain_error: bool = False,
                evidence: dict[str, Any] | None = None, job_failure: bool = True) -> None:
        if not _is_advance_stage(stage):
            raise ValueError("invalid transition")
        if stage != "needs_fix" and not SHA.fullmatch(head):
            raise ValueError("exact head SHA required")
        if stage == "needs_fix" and not reason.strip():
            raise ValueError("needs_fix requires a reason")
        if stage == "needs_fix" and claim.job and job_failure:
            reason = AGENT_JOB_FAILED + reason
        previous = previous_stages(stage)
        terminal = stage in TERMINAL
        if not self.store.advance(
                claim, engine=ENGINE, stage=stage, head=head, reason=reason,
                receipt=receipt or {}, evidence=evidence or {}, chain_error=chain_error,
                previous=previous, terminal=terminal):
            raise LostLease("claim lost, expired, or transition/head mismatch")

    def unclaim(self, claim: Claim, *, reason: str) -> None:
        """Return a claim that drafted nothing back where it was claimed from: the budget closed
        before any call was sent. Not a failure, so it never counts toward the requeue-once rule. An
        agent job goes back to needs_fix with its `TO_AGENT` reason, for the next agent lane."""
        if not reason.strip():
            raise ValueError("unclaim requires a reason")
        stage, why = ("needs_fix", claim.job) if claim.job else ("ready", reason)
        if not self.store.unclaim(claim, engine=ENGINE, stage=stage, why=why, reason=reason):
            raise LostLease("claim lost, expired, or already past drafting")

    def pending_merge(self, claim: Claim, *, head: str, pull: int, receipt: dict[str, Any],
                      evidence: dict[str, Any] | None = None) -> None:
        """Record the pull request a reviewed draft opened and release its claim: the item waits at
        `pending_merge` until GitHub reports the pull request merged (or its refusal). Nothing was
        pushed to a target branch; the repository's own merge queue performs the landing."""
        if not SHA.fullmatch(head):
            raise ValueError("exact head SHA required")
        if type(pull) is not int or pull < 1:
            raise ValueError("pending_merge requires a pull number")
        if not self.store.pending_merge(claim, engine=ENGINE, head=head, pull=pull,
                                        receipt=receipt, evidence=evidence or {}):
            raise LostLease("claim lost, expired, or not a reviewed draft")

    def pending(self, limit: int = 100) -> list[dict[str, Any]]:
        """Each item waiting at `pending_merge`, oldest first: its repo, issue, pull number and the
        receipt that names the repository the pull request lives in."""
        if not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000")
        return self.store.pending(ENGINE, limit)

    def settle_merges(self, read: Callable[[str, int], str], limit: int = 100, *,
                      inspect: Callable[[dict[str, Any]], dict[str, Any]] | None = None) -> dict[str, int]:
        """Act on each pending pull request from GitHub's own state (`read(repo, pull)`): merged is
        landed; closed unmerged is needs_fix; a queue ejection is needs_fix; still open waits; an
        unknown state, a missing pull number or a read that cannot answer is a refusal with its
        reason, never landed. Returns the count of each state acted on (open included)."""
        counts = {"merged": 0, "closed": 0, "ejected": 0, "unknown": 0, "open": 0}
        for row in self.pending(limit):
            receipt = row["receipt"] if _is_dict(row["receipt"]) else {}
            repo = str(receipt.get("repo") or row["repo"])
            url = str(receipt.get("url") or "")
            pull = row["pull"]
            if type(pull) is not int or pull < 1:
                state, why = "unknown", "no pull number recorded"
            else:
                adoption = row.get("specification", {}).get("adopt")
                status: dict[str, Any] = {}
                try:
                    status = (inspect({**receipt, "repo": repo, "pull": pull, "adopt": adoption})
                              if inspect is not None else {"state": read(repo, pull)})
                    state, why = str(status.get("state", "")), ""
                    if adoption and state == "merged" and status.get("head") != adoption["head"]:
                        state, why = "unknown", "merge did not verify the adopted head"
                except Exception as exc:  # noqa: BLE001 - an unanswered read is unknown, never landed.
                    state, why = ("retry" if adoption else "unknown"), type(exc).__name__
                    if adoption and re.fullmatch(r"HTTP [1-5][0-9]{2}", str(exc)):
                        why = str(exc)
                if adoption and state == "adopt_refreshed":
                    head = status.get("head")
                    if isinstance(head, str) and SHA.fullmatch(head) and head != adoption["head"]:
                        counts.setdefault("adopt_refreshed", 0)
                        counts["adopt_refreshed"] += self.refresh_adopted(
                            row["repo"], row["issue"], adoption["head"], head,
                            pending_token=row["claim_token"])
                        continue
                    state, why = "retry", "invalid refreshed head"
                if adoption and state == "adopt_conflicted":
                    counts.setdefault(state, 0)
                    why = "adopt_conflicted: GitHub could not merge the base into the head"
                    counts[state] += self._settle_merge(row, "needs_fix", why, state)
                    continue
                if adoption and state in ("open", "retry"):
                    if state == "retry":
                        detail = why or str(status.get("reason") or "")
                        if not re.fullmatch(
                                r"(?:HTTP [1-5][0-9]{2}|[A-Za-z][A-Za-z0-9_]*|invalid refreshed head)",
                                detail):
                            detail = "GitHub state check failed"
                        why = f"adoption reconcile retry: {detail}"
                    else:
                        why = str(status.get("reason") or receipt.get("reason") or WAITING_ON_MERGE)
                    self._record_merge_wait(row, why)
                    state = "open"
            if state == "open":
                counts["open"] += 1
            elif state == "merged":
                counts["merged"] += self._settle_merge(row, "landed", "merged", "merged")
            elif state == "closed":
                why = f"pull request closed unmerged: {url}"
                counts["closed"] += self._settle_merge(row, "needs_fix", why, "closed")
            elif state == "ejected":
                why = f"merge queue ejected the pull request: {url}"
                counts["ejected"] += self._settle_merge(row, "needs_fix", why, "ejected")
            else:
                why = f"pull request state unknown: {why or state}"
                counts["unknown"] += self._settle_merge(row, "needs_fix", why, "unknown")
        return counts

    def _record_merge_wait(self, row: dict[str, Any], reason: str) -> None:
        """Keep a transient reconciliation problem visible without resetting the wait's age."""
        self.store.record_merge_wait(row["repo"], row["issue"], engine=ENGINE,
                                     claim_token=row["claim_token"], reason=reason)

    def refresh_adopted(self, repo: str, pull: int, previous: str, head: str, *,
                        pending_token: str | None = None) -> int:
        """Requeue a changed head and invalidate every exact-head receipt from the old attempt."""
        if not SHA.fullmatch(head) or not SHA.fullmatch(previous) or head == previous:
            raise ValueError("adopted refresh requires a new exact head")
        return self.store.refresh_adopted(repo, pull, previous, head,
                                          pending_token=pending_token, engine=ENGINE)

    def _settle_merge(self, row: dict[str, Any], stage: str, why: str, state: str) -> int:
        """Move one pending row to its settled stage and record the reason and its run outcome."""
        return self.store.settle_merge(row, stage, why, state, engine=ENGINE)

    def recover(self) -> int:
        """Expired runs require reconciliation, never blind retries of external effects."""
        reason = "lease expired; inspect external effects before retry"
        return self.store.recover(ENGINE, ACTIVE, reason)

    def daily(self, day: date) -> dict[str, Any]:
        """Sweep-day outcomes for claims made by this engine, never draft counts as output."""
        start, end = self.calendar.bounds(day)
        rows = self.store.daily_rows(ENGINE, start, end)
        result: dict[str, Any] = {name: sum(r["stage"] == name for r in rows) for name in TERMINAL}
        result["claimed"] = len(rows)
        result["adopted"] = sum(bool(r["author_family"]) for r in rows)
        result["drafted_by"] = {r["item"]: r["author_family"] or r["drafter"]
                                for r in rows if r["stage"] == "landed"}
        result["unresolved"] = sum(r["stage"] not in TERMINAL for r in rows)
        result["chain_errors"] = sum(bool(r["chain_error"]) for r in rows)
        result["expired_leases"] = sum(any(
            str(h.get("reason", "")).startswith("lease expired") for h in r["history"]) for r in rows)
        result["ready"] = self.store.ready_count(ENGINE)
        result["complete_day"] = end <= datetime.now(UTC)
        day_row = self.store.sweep_day_row(day)
        budget_metrics = day_row.get("budget_metrics") if day_row else None
        result["no_reviewer_waits"] = (
            budget_metrics.get("no_reviewer_waits", {}) if _is_dict(budget_metrics) else {})
        result["clean"] = bool(result["complete_day"] and result["landed"] >= 1 and not any(
            result[k] for k in ("unresolved", "chain_errors", "expired_leases")))
        return result

    def unclaimable_agent_jobs(self, lanes: tuple[dict[str, list[str]], ...]) -> int:
        """Agent jobs (needs_fix rows whose reason leads with `TO_AGENT`) that no agent-job filter
        may ever claim: `lanes` is every (`jobs` complexities, `visibility`, `decline`) filter an
        agent lane passes `claim` for agent jobs (`Runner.agent_lanes`: the reviewer routing `pick`
        applies), and a job counts when `agent_job`, the predicate `claim` itself applies, admits it
        under none (an adopted pull request stopped `TO_AGENT` before `ADOPT_STOPPED` always
        counts). A hold or backoff is transient, so it is not counted. With
        no filter every agent job is stranded."""
        if not all(set(lane) == {"jobs", "visibility", "decline"} and words(lane["jobs"], COMPLEXITIES)
                   and words(lane["visibility"], VISIBILITIES) and marks(lane["decline"]) for lane in lanes):
            raise ValueError("invalid agent lanes")
        return self.store.unclaimable_agent_jobs(ENGINE, lanes, TO_AGENT)

    def publish_daily(self, day: date, *, old_engine_lines: int, package_lines: int,
                      agent_lanes: tuple[dict[str, list[str]], ...]) -> dict[str, Any]:
        """Write to the shared nightly table without replacing another producer's columns.
        `agent_lanes` (`Runner.agent_lanes`: every agent-job filter the routing allows) has no
        default: the stranded agent-job count (`unclaimable_agent_jobs`) is only true against them."""
        if old_engine_lines < 0 or package_lines < 0:
            raise ValueError("line counts must be measured nonnegative integers")
        report = {**self.daily(day), "old_engine_lines": old_engine_lines, "package_lines": package_lines,
                  "unclaimable_agent_jobs": self.unclaimable_agent_jobs(agent_lanes)}
        start, _ = self.calendar.bounds(day)
        self.store.upsert_runner_metrics(day, start, report)
        return report

    def budget(self, meters: dict[str, Any], now: datetime) -> dict[str, Any]:
        """Freeze each model's first valid daily usage under a row lock and record every stop."""
        day = self.calendar.day(now)
        start, _ = self.calendar.bounds(day)
        return self.store.budget(day, start, meters, now)

    def spend(self, meter: dict[str, Any], *, source: str, daily_usd: float | None, now: datetime,
              hold: tuple[str, float | None] | None = None,
              line_sources: tuple[str, ...] = (), uncapped_until: datetime | None = None) -> dict[str, Any]:
        """A dollar-line model's admission: the operator's reading plus this engine's own recorded
        calls in the period and in the sweep day (an unpriced call counts at the bound), plus every
        live hold. The period line counts every source in `line_sources` (every row on the same
        meter; `source` always among them), so rows sharing one line can never each spend all of
        it; the daily line counts `source` alone. With `hold` (a claim token and the most its step
        may need, None for all), the admitted headroom up to that is held on the live claim in the
        same transaction, under one lock per line, so concurrent worker slots and the line's other
        rows never spend one headroom twice. Before the row's `uncapped_until` the headroom is
        unbounded (budget.spend_allowed), so a hold records nothing: there is no line to share,
        and the step's calls are still counted from their trace rows once the lines return."""
        from praxis.budget import spend_allowed

        try:
            start, bound = datetime.fromisoformat(meter["period_start"]), meter["next_call_usd"]
            day_start, _ = self.calendar.bounds(self.calendar.day(now))
        except (KeyError, TypeError, ValueError):
            return spend_allowed(meter, None, now, own_today=None, daily_usd=daily_usd,
                                 uncapped_until=uncapped_until)
        if start.tzinfo is None or type(bound) not in (int, float):
            return spend_allowed(meter, None, now, own_today=None, daily_usd=daily_usd,
                                 uncapped_until=uncapped_until)
        line = sorted({source, *line_sources})
        return self.store.spend(meter, source=source, daily_usd=daily_usd, now=now, hold=hold,
                                line=line, start=start, day_start=day_start, bound=float(bound),
                                uncapped_until=uncapped_until, engine=ENGINE)

    def release(self, token: str) -> None:
        """Drop a claim's spend hold once its step's receipts are recorded, or the step failed."""
        self.store.release(token)

    def record_selection(self, now: datetime, selection: dict[str, Any]) -> None:
        """The latest pairing decision and every refusal reason, beside the day's meters."""
        day = self.calendar.day(now)
        start, _ = self.calendar.bounds(day)
        lanes: list[str] = []
        if selection.get("result") == "wait: no allowed drafter with an allowed reviewer":
            refusals: dict[str, Any] = selection.get("refusals") or {}
            for lane in dict.fromkeys(selection["drafters"]):
                if (lane not in refusals or refusals[lane] is not None
                        or lane in (selection.get("no_draft_adapter") or [])):
                    continue
                lanes.append(lane)
        self.store.record_selection(day, start, selection, tuple(lanes))

    def requeue_outcomes(self, keys: list[tuple[str, int]], *, reason: str, now: datetime, environment: str,
                         before: datetime | None = None) -> RequeueOutcome:
        """Act on each needs_fix row of a still-ready issue by its reason code (`action`): a retry or
        an uncounted failure goes back to the shared ready queue, its next claim led by the code and
        evidence (`Claim.failures`) and drafted by another model (`LAST_DRAFTER`); a `TO_AGENT` row
        stays needs_fix with its action and code leading its reason, the state an agent and the
        console read, except on an adopted pull request, which no agent action reaches: it stays
        needs_fix led by `ADOPT_STOPPED` for a person; a `PARK` row (an expired lease, an uncertain
        landing or close, a pull request held for a person's merge) waits for a person. A
        BACKOFF_CODE failure waits out its `backoff`, recorded on the row, unless `environment` (the
        operator's digest of its pin and route configuration) changed since it was held. Report the
        rows requeued and new agent jobs separately so an operator that idles workers can wake the
        lanes that may claim them.

        Only a failure from before ``before`` (default: the start of the current sweep day) is
        acted on, so every item claimed in a day ends that day landed or needs_fix with its
        reason; a same-day requeue left it in ready, counted unresolved (2026-12-07: 14 of 34).
        """
        if not keys:
            return RequeueOutcome()
        if not reason.strip():
            raise ValueError("requeue requires a reason")
        before = before or self.calendar.bounds(self.calendar.day(now))[0]
        classified = self._classified(keys, before, environment, now)
        self.store.rewrite_hold([(r, hold) for r, _, _, hold in classified if hold], before, ENGINE)
        acted: list[tuple[dict[str, Any], ActionKind, ReasonCode]] = [
            (r, then, c) for r, then, c, hold in classified if not hold]
        stop = [(r, stopped(then, c, r["reason"], adopted=r["adopted"]))
                for r, then, c in acted if requeue_bucket(then) == "stop"]
        self.store.rewrite_reason([s for s in stop if s[0]["adopted"]], before, ENGINE)
        agent_jobs = self.store.rewrite_reason([s for s in stop if not s[0]["adopted"]], before, ENGINE)
        ready = self.store.rewrite_requeue_ready(
            [(r, reason) for r, then, _ in acted if requeue_bucket(then) == "requeue"],
            before, ENGINE)
        return RequeueOutcome(ready=len(ready), agent_jobs=len(agent_jobs))

    def stale_needs_fix(self, *, before: datetime, environment: str, now: datetime) -> int:
        """This engine's unleased needs_fix rows failed before `before` that `requeue` would send
        back to ready now: `_classified`, the one eligibility decision `requeue_outcomes` and
        `withdraw` use, over every row, with no active hold, in the requeue bucket. `environment` has
        no default: the caller passes the gate-environment digest it passes those two, so a gate
        failure held under an older environment counts as the requeue it now is. Requeue acts at once
        on an admitted issue and `withdraw` moves a refused one, so a row here outlived the intake
        passes after `before` without either acting (2026-12-15: 31 refused rows sat needs_fix until
        `withdraw` took them). The operator, which knows its environment and its intake interval,
        chooses `before` and reports the count.

        `now` has no default either: it is the instant the same intake pass gave `requeue_outcomes`
        and `withdraw`, so eligibility is judged at one instant. With a fresh clock, a row whose
        backoff expired between requeue (held) and this scan counted as skipped though no pass had
        seen it eligible (PR 3057 review)."""
        return sum(not hold and requeue_bucket(then) == "requeue"
                   for _, then, _, hold in self._classified(None, before, environment, now))

    def _classified(self, keys: list[tuple[str, int]] | None, before: datetime, environment: str,
                    now: datetime,
                    ) -> list[tuple[dict[str, Any], ActionKind, ReasonCode, dict[str, Any] | None]]:
        """The one retry-eligibility decision, shared by `requeue_outcomes`, `withdraw` and
        `stale_needs_fix`: each unleased needs_fix row of `keys` (None: every row) failed before
        `before`, other than an agent job, with what it calls for (`action`, or one repair through
        the checked proposal path for a legacy review refusal) and its active backoff hold, if any
        (`backoff`) at `now`."""
        rows = self.store.needs_fix_rows(ENGINE, keys, before, NO_RETRY_SPENT, TO_AGENT)
        # Give legacy review refusals one repair through the checked proposal path. A review
        # refusal on that path records its contract check, so subsequent requeues leave it parked.
        acted: list[tuple[dict[str, Any], ActionKind, ReasonCode]] = [
            (r, "to_agent: fix", "agent_job_failed") if legacy_proposal_refusal(r)
            else (r, *action(r["reason"], r["failures"])) for r in rows
        ]
        return [(r, then, c,
                 backoff(r["history"], now, environment, r["hold"]) if c == BACKOFF_CODE else None)
                for r, then, c in acted]
