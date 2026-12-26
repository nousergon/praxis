"""The ledger's failure reason codes and their actions, and its stage vocabulary; no SQL."""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any, Literal, assert_never, cast, get_args

from praxis.github import UNAPPROVED_MERGE, HoldUnconfirmed
from praxis.guards import is_dict
from praxis.issue_spec import ClaimRefusal
from praxis.process import REMOTE_REJECTED
from praxis.records import (
    RUBRIC_INCOMPLETE,
)

AdmissionReason = Literal[
    "issue_required_field", "issue_file_missing_at_base", "issue_checks_missing", "issue_size_exceeded",
    "base_fetch_failed", "no_drafter", "no_reviewer", "issue_foreign_repository",
    "issue_acceptance_outside_pull_request", "issue_base_inputs_missing", "issue_acceptance_without_lines",
]
ADMISSION_REASONS: tuple[AdmissionReason, ...] = get_args(AdmissionReason)
ReasonCode = Literal[
    AdmissionReason, ClaimRefusal,
    "adopt_stopped", "agent_job_failed", "reconcile", "setup_failed", "gate_could_not_run", "token_limit",
    "issue_unclear", "found_done_refused", "claimed_done_gate_red", "done_unproven", "spec_blocked",
    "out_of_scope_files", "untouched_files", "rubric_incomplete", "no_cross_family_reviewer", "checks_red",
    "review_rounds_exhausted", "review_findings", "review_unavailable",
    "adopt_refreshed", "adopt_conflicted", "merge_closed", "merge_ejected", "merge_unknown", "draft_failed",
    "credential_refused", "credential_mint_failed", "spend_line_stopped", "merge_conflicted",
    "unapproved_merge", "tracker_closed", "base_checks_red", "refile_stopped",
]
ActionKind = Literal[
    "retry_other_model", "uncounted", "park",
    "to_agent: split", "to_agent: rewrite", "to_agent: close", "to_agent: fix",
]
ActiveStage = Literal["claimed", "drafted", "reviewed"]
TerminalStage = Literal["landed", "found_done", "refiled", "needs_fix"]
AdvanceStage = Literal["drafted", "reviewed", "landed", "found_done", "refiled", "needs_fix"]
RequeueBucket = Literal["requeue", "stop", "park"]

ENGINE = "praxis-run"
#: Leads the setup-hold reason of a draft the runner itself failed after its setup
#: (`adapters.GitAdapters.draft`), then its stage and failure: `runner failed at the draft: push: ...`.
RUNNER_FAILED = "runner failed at the draft: "
#: Leads the setup-hold reason of a drafter's spec_blocked answer to an item whose only earlier
#: failures were the runner's (`run.Runner.carry`): requeued uncounted, once per item.
RUNNER_SPEC_BLOCKED = RUNNER_FAILED + "spec_blocked: "
#: Runner faults (`process.runner_fault`), including legacy Git/OS draft errors except remote
#: content refusals. SQL and Python exclude them from retries and drafter feedback.
SETUP_FAILURE = (r"^(setup failed |" + RUNNER_FAILED + r"|draft: adapter command failed: python exited 1: "
                 r"(CommandFailed: git exited [0-9]{1,3}(: (?!.*" + re.escape(REMOTE_REJECTED) + r").*)?"
                 r"|(OSError|FileNotFoundError|PermissionError)(: .*)?)$)")
#: A draft step deadline (`credit_tools.DEADLINE`) reached while the service cgroup was CPU-throttled
#: for `adapters.THROTTLED_SHARE` of the step: the runner's, a SETUP_FAILURE that spends no attempt,
#: but only the first on an item (`throttle_uncounted`). Stable, with no figures, so the setup-hold
#: alarm (`metrics.setup_holds_1h`) groups every one under one key; the draft_step line has the figures.
THROTTLED_DEADLINE = "setup failed at the draft: draft step deadline reached under CPU throttling"


def throttle_uncounted(runner_faults: Sequence[str]) -> bool:
    """Pure. Whether a throttled draft deadline stays an uncounted setup hold for an item whose
    recorded runner failures since admission are `runner_faults` (`Claim.runner_faults`): only when
    none of them is one. The throttle is read for the whole service cgroup, which the draft's own gate
    runs and every other slot share, so a draft that burns CPU itself can throttle it. A second one
    counts as an ordinary deadline, so no item loops through uncounted holds that each spend calls."""
    return THROTTLED_DEADLINE not in runner_faults


#: A gate that never judged the draft spends no retry. Drafter timeouts differ:
#: `credit_tools.DEADLINE` is a counted `draft_failed`, but for the first THROTTLED_DEADLINE.
GATE_NEVER_JUDGED = r"(GateCouldNotRun: |the landing gate did not (finish before|start))"
#: A landing refusal whose reason carries this is a pull request held open for a person's merge (a
#: red line): its needs_fix row is never requeued, so intake never opens a second one for the issue.
WAITING_ON_MERGE = "waiting on merge"
#: How many counted drafts an item gets before it stops for an agent.
ATTEMPTS = 2
#: needs_fix actions: retry with another drafter (`LAST_DRAFTER`); exclude from ATTEMPTS;
#: park for a person to reconcile external effects; or stop for an agent's named action.
RETRY: Literal["retry_other_model"] = "retry_other_model"
UNCOUNTED: Literal["uncounted"] = "uncounted"
PARK: Literal["park"] = "park"
TO_AGENT = "to_agent"
#: Leads the needs_fix reason of a claimed `TO_AGENT` item (an agent job, `Claim.job`) that ended
#: without its action done: a person looks next, so an agent job never loops between lanes.
AGENT_JOB_FAILED = "agent job failed: "
#: Adopted pulls pin an operator-owned head, so tracker agent jobs (`brief.AGENT_JOB`)
#: cannot act on them. Prefix their stop reason for a person to decide.
ADOPT_STOPPED = "adopt_stopped: "
PROPOSAL_REFUSED = "proposal refused by review"
#: Leads a pending pull request's wait reason when its state read raised instead of answering: the
#: item keeps waiting and the next pass reads GitHub again (`Ledger.settle_merges`).
RECONCILE_RETRY = "reconcile retry: "
#: A pending row's reason after a state pass whose hold GitHub did not confirm (`github.HoldUnconfirmed`).
HOLD_UNCONFIRMED = RECONCILE_RETRY + HoldUnconfirmed.__name__
#: Review's refusal after `proposal_issue` accepted the contract: stops for a person
#: (`AGENT_JOB_FAILED`), counted separately from contract refusals.
PROPOSAL_REFUSED_VALID = PROPOSAL_REFUSED + " of a contract-valid proposal: "
#: How the runner's reason leads when review or the landing gate refuses a pushed draft: the only two
#: refusals that write a refused draft's record (`run.Runner.refuse`, REJECTED).
REVIEW_REFUSED = "review did not pass at the exact head"
CHECKS_REFUSED = "checks did not pass at the exact head"
REVIEW_EXHAUSTED: Literal["review_rounds_exhausted"] = "review_rounds_exhausted"
#: Prefix for a done claim whose evidence the gate could not prove.
DONE_UNPROVEN = "done_unproven"
#: After a call, the next bound exceeds the held share (`credit_tools.draft`). The first stop
#: per relabel epoch is uncounted; repeats become `OTHER` and eventually exhaust ATTEMPTS.
SPEND_LINE_STOP = "draft stopped at the admitted spend line"
SPEND_LINE_STOPPED: Literal["spend_line_stopped"] = "spend_line_stopped"
#: The unclaim reason of a draft whose held share cannot fit its first request (`credit_tools.draft`):
#: no call was sent, so the item goes back to ready and the slot waits for the line to free.
SPEND_SHARE_WAIT = "spend share closed before the first call"
MERGE_CONFLICTED: Literal["merge_conflicted"] = "merge_conflicted"
#: Leads a pending pull request's needs_fix reason when every red required check failed outside the
#: change (`github.outside_change`): red on its base commit too, or before running the change's code.
BASE_CHECKS_RED: Literal["base_checks_red"] = "base_checks_red"
#: A pending pull request whose tracker issue closed (`run.CommandAdapters.landing_step`): its row is
#: withdrawn with this code, out of flight so it frees its files, its receipt and pull kept. Never a
#: needs_fix reason, so not in `REASONS`, and never counted against the item or its drafter. Its pull
#: request is left open for a person, commented once (`Ledger.follow_ups`).
TRACKER_CLOSED: Literal["tracker_closed"] = "tracker_closed"
TRACKER_CLOSED_REASON = f"withdrawn: {TRACKER_CLOSED}: "
#: Leads the reason of an agent's refile (a ledger row with a `replacement` key) that would stop for an
#: agent again (`RequeueLedger.requeue_outcomes`): one agent refile per item, then a person decides,
#: so a split or rewrite never chains (2026-12-26: one item refiled five times on one runner fault).
REFILE_STOPPED: Literal["refile_stopped"] = "refile_stopped"
#: The one table: each needs_fix reason's code (first match; else `OTHER`), its pattern, which
#: Postgres and Python both read, and its action. No model call classifies a failure.
REASONS: dict[ReasonCode, tuple[str, ActionKind]] = {
    #: First: its reason carries the agent stop it replaced, whose evidence other patterns match.
    REFILE_STOPPED: (r"^" + REFILE_STOPPED + r": ", PARK),
    #: A drafter out of the draft step's time (`credit_tools.DEADLINE`): counted, another model
    #: retries. First, so the red gate text and step times its reason carries never reclassify it.
    "draft_failed": (r"^draft refused before push: draft step deadline reached\b", RETRY),
    #: The GitHub App credential helper refused the token (`run.chain_error`): the grants or the
    #: route configuration are wrong, so every claim would fail the same way until a person fixes them.
    "credential_refused": (r"^[a-z_]+: credential_refused: ", PARK),
    #: The token could not be minted (the provider or the key store failed): nothing about the item.
    "credential_mint_failed": (r"^[a-z_]+: credential_mint_failed: ", UNCOUNTED),
    "adopt_stopped": ("^" + ADOPT_STOPPED, PARK),
    "adopt_refreshed": (r"^adopt_refreshed$", UNCOUNTED),
    "adopt_conflicted": (r"^adopt_conflicted: ", PARK),
    "agent_job_failed": ("^" + AGENT_JOB_FAILED, PARK),
    "reconcile": (r"^lease expired|landing uncertain|closing uncertain|filing uncertain|" + WAITING_ON_MERGE,
                  PARK),
    "setup_failed": (SETUP_FAILURE, UNCOUNTED),
    SPEND_LINE_STOPPED: (SPEND_LINE_STOP + "$", UNCOUNTED),
    "gate_could_not_run": (GATE_NEVER_JUDGED, UNCOUNTED),
    "token_limit": (r"hit the output token limit", "to_agent: split"),
    "issue_unclear": (r"the (drafter|reviewer) says unclear", "to_agent: rewrite"),
    "found_done_refused": (r"^found done refused by review", "to_agent: close"),
    #: A drafter's evidenced done claim whose landing gate is red at the unchanged base: nothing was
    #: drafted, so no second draft is spent; a person fixes the base or the claim.
    "claimed_done_gate_red": (r"^claimed_done_gate_red\b", PARK),
    #: A done claim whose evidence proves nothing the gate ran (no cited test, an empty range, no
    #: report, no test selected, a cited test that did not pass): the item may not be done, so another
    #: model drafts it, told why.
    "done_unproven": (rf"^{DONE_UNPROVEN}\b", RETRY),
    #: The drafter says the work needs a file outside the issue's Files or an exception to a frozen
    #: area: the issue's specification needs changing, so an agent rewrites it for the refile path.
    "spec_blocked": (r"^spec_blocked\b", "to_agent: rewrite"),
    #: A draft changed files outside the issue's Files: the specification needs the full edit surface,
    #: so an agent rewrites it for the refile path with the changed files named.
    "out_of_scope_files": (r"^out_of_scope_files\b", "to_agent: rewrite"),
    #: A drafter that changed files without answering every review rubric line with a passing status
    #: and evidence (`records.ChangeAnswer`), or a landing whose body would fail the rubric check
    #: (`records.pull_body`): no pull request is opened without the block, so another model drafts it.
    RUBRIC_INCOMPLETE: (r"^" + RUBRIC_INCOMPLETE + r": ", RETRY),
    #: A draft left a file the issue lists unchanged and gave no reason for it (`brief.untouched`):
    #: the issue is sound, the draft unfinished, so another model drafts it, told to finish every
    #: listed file or say why it is untouched (2026-12-24: a draft that deleted none of four listed
    #: files landed and closed its issue).
    "untouched_files": (r"^untouched_files\b", RETRY),
    #: The item has no reviewer of another family: drafting it could only spend calls on a review that
    #: cannot pass, so the claim refuses before any draft. A person configures the reviewer.
    "no_cross_family_reviewer": (r"^no_cross_family_reviewer\b", PARK),
    #: The base's or the runner's fault, not the item's: redrafted on the current base. First per
    #: relabel epoch is free; a repeat counts (`COUNTED_ON_REPEAT`), so a base that stays red stops
    #: the item at ATTEMPTS rather than looping. Paged by `metrics` `base_checks_red_24h`.
    BASE_CHECKS_RED: (r"^" + BASE_CHECKS_RED + r": ", UNCOUNTED),
    "checks_red": (r"draft checks red|^" + CHECKS_REFUSED, RETRY),
    REVIEW_EXHAUSTED: (r"^" + REVIEW_EXHAUSTED + r"\b", PARK),
    "review_findings": (r"^" + REVIEW_REFUSED, RETRY),
    #: REVIEW_FAULT_LIMIT review steps in a row gave no valid verdict at one head (`run.ReviewUnavailable`;
    #: each before it went back to ready uncounted, to retry the review only): parked for a person to
    #: fix the reviewers, never counted against the item or its drafter (NEVER_COUNTED).
    "review_unavailable": (r"^review could not produce a verdict", PARK),
    "merge_closed": (r"^pull request closed unmerged", PARK),
    "merge_ejected": (r"^merge queue ejected the pull request", RETRY),
    #: Superseded (`github.SUPERSEDED`, auto-merge off) and redrafted on the current base.
    #: First conflict per relabel epoch is free; repeats count (`COUNTED_ON_REPEAT`).
    MERGE_CONFLICTED: (r"^" + MERGE_CONFLICTED + r": ", UNCOUNTED),
    "merge_unknown": (r"^pull request state unknown", PARK),
    #: A pull request Praxis held for a person (a red line, or a range it could not classify) that
    #: GitHub merged on its own while held, or after a hold it never confirmed: parked for a person,
    #: and paged while parked (`metrics` `unapproved_merges`).
    UNAPPROVED_MERGE: (r"^" + UNAPPROVED_MERGE + r": ", PARK),
}
OTHER: ReasonCode = "draft_failed"
#: Issue-text refusals and exhausted attempts: comment once (`intake.notify_stops`). Other parks wait
#: on external effects or configuration; they are announced and re-armed the same way (`PERSON_PARKS`).
ISSUE_STOPS: tuple[ReasonCode, ...] = (
    "issue_required_field", "issue_file_missing_at_base", "issue_checks_missing", "issue_size_exceeded",
    "issue_foreign_repository", "issue_acceptance_outside_pull_request", "issue_base_inputs_missing",
    "issue_acceptance_without_lines", "agent_job_failed", REVIEW_EXHAUSTED,
)
#: A stop older than this is not announced: it predates the notice, or its notice kept failing for a
#: day.
STOP_NOTICE_WINDOW = timedelta(days=1)
#: Uncounted codes whose cause lies outside the item the first time (a spend line, a base that moved)
#: but in the item when it recurs: a repeat is recorded as `OTHER` (`repeat_code`), so it is counted.
COUNTED_ON_REPEAT: tuple[ReasonCode, ...] = (SPEND_LINE_STOPPED, MERGE_CONFLICTED, BASE_CHECKS_RED)
#: Gates that never judged back off: BACKOFF doubles per consecutive failure up to BACKOFF_CAP.
#: A changed pin/route (`requeue_outcomes(environment=)`) releases the row's recorded `hold`.
BACKOFF_CODE: ReasonCode = "gate_could_not_run"
BACKOFF, BACKOFF_CAP = timedelta(minutes=15), timedelta(hours=4)
BACKOFF_DOUBLINGS = math.ceil(math.log2(BACKOFF_CAP / BACKOFF))
#: A target repository is known not to run its gate while this many of its items are held for
#: BACKOFF_CODE: its other ready items are not claimed, so no draft is spent on a gate that cannot run.
ROUTE_HELD = 2
#: Parked codes that say nothing about the item or its drafter, so they never count either. A
#: `REFILE_STOPPED` entry restates the failure already recorded before it, which counted once.
NEVER_COUNTED: tuple[ReasonCode, ...] = ("review_unavailable", REFILE_STOPPED)
#: The needs_fix reasons that never count toward an item's attempts, matched in SQL.
NO_RETRY_SPENT = "|".join(f"({pattern})" for name, (pattern, action) in REASONS.items()
                          if action == UNCOUNTED or name in NEVER_COUNTED)
UNCOUNTED_CODES = [name for name, (_, then) in REASONS.items() if then == UNCOUNTED or name in NEVER_COUNTED]


#: The mark the runner adds when its own land step failed: the step returned, so what it opened, if
#: anything, is already on GitHub. Only these landings are resolved by branch; a lease that expired
#: mid-landing may still be opening one, so it stays parked for a person.
LANDING_UNCERTAIN = "; landing uncertain; reconcile remote before retry"
#: The hold code of a ready item waiting behind an item in flight over its files (`Ledger.hold_busy`).
FILES_BUSY = "files_busy"


def relabel_epoch(entries: list[object]) -> int:
    """Pure Python face of `RELABEL_EPOCH`: last relabelled ready index, else -1."""
    return max((n for n, h in enumerate(entries) if is_dict(h) and h.get("stage") == "ready"
                and "relabelled" in h), default=-1)


def retry_spent(history: object) -> bool:
    """Apply the attempt rule to both current and legacy failure records."""
    if not isinstance(history, list):
        return False
    entries = cast(list[object], history)
    epoch = relabel_epoch(entries)
    return sum(
        1 for row in entries[epoch + 1:]
        if is_dict(row) and row.get("stage") == "needs_fix"
        and not (is_dict(row.get("evidence")) and "review_failure" in row["evidence"])
        and not ("reason_code" not in row and str(row.get("reason") or "").startswith(REVIEW_REFUSED))
        and not re.search(SETUP_FAILURE, str(row.get("reason") or ""))
        and (("reason_code" in row and row["reason_code"] not in UNCOUNTED_CODES)
             or ("reason_code" not in row and not re.search(NO_RETRY_SPENT, str(row.get("reason") or ""))))
    ) >= ATTEMPTS


def code(reason: str) -> ReasonCode:
    """Pure. A needs_fix reason's code: the first `REASONS` row it matches, else `OTHER`."""
    for reason_code, (pattern, _) in REASONS.items():
        if re.search(pattern, reason):
            return reason_code
    return OTHER


def repeat_code(reason_code: ReasonCode, history: object) -> ReasonCode:
    """Pure. Scan after the last relabel for a needs_fix matching a `COUNTED_ON_REPEAT`
    code's pattern (regardless of its recorded code): repeats become `OTHER`."""
    if reason_code not in COUNTED_ON_REPEAT or not isinstance(history, list):
        return reason_code
    entries = cast(list[object], history)
    earlier = any(is_dict(h) and h.get("stage") == "needs_fix"
                  and re.search(REASONS[reason_code][0], str(h.get("reason") or ""))
                  for h in entries[relabel_epoch(entries) + 1:])
    return OTHER if earlier else reason_code


def legacy_proposal_refusal(row: dict[str, Any]) -> bool:
    """A pre-contract review refusal had no contract check in its evidence and never reached filing."""
    reason = row["reason"]
    history = row["history"]
    if not reason.startswith(AGENT_JOB_FAILED + PROPOSAL_REFUSED) or not history:
        return False
    entry = history[-1]
    evidence: object = entry.get("evidence")
    checked = is_dict(evidence) and evidence.get("proposal_checked") is True
    return entry.get("stage") == "needs_fix" and entry.get("reason") == reason and not checked


def backoff(history: list[dict[str, Any]], now: datetime, environment: str,
            hold: dict[str, Any]) -> dict[str, Any] | None:
    """Pure. The hold on an item whose last failure is BACKOFF_CODE, or None to release it: its
    consecutive such failures n wait BACKOFF * 2**(n-1), capped at BACKOFF_CAP, from the last one,
    unless the environment it was held under has changed since. Bounding the exponent prevents
    overflow for arbitrarily long streaks while preserving the cap."""
    failures = [h for h in history if h.get("stage") == "needs_fix"]
    streak = 0
    for entry in reversed(failures):
        if (entry.get("reason_code") or code(str(entry.get("reason") or ""))) != BACKOFF_CODE:
            break
        streak += 1
    if not streak:
        return None
    held = hold.get("environment", environment) if hold.get("code") == BACKOFF_CODE else environment
    if environment and held != environment:
        return None
    until = datetime.fromisoformat(str(failures[-1]["at"])) + min(
        BACKOFF * 2 ** min(streak - 1, BACKOFF_DOUBLINGS), BACKOFF_CAP)
    if now >= until:
        return None
    return {"code": BACKOFF_CODE, "streak": streak, "until": until.isoformat(), "environment": held}


def action(reason: str, attempts: int, *,
           reason_code: ReasonCode | None = None) -> tuple[ActionKind, ReasonCode]:
    """Pure. What a needs_fix row calls for, with the code it acts on: its reason's own action, and
    for a counted draft failure a `TO_AGENT` fix at the ATTEMPTS-th."""
    acted = reason_code or code(reason)
    then: ActionKind = REASONS[acted][1] if acted in REASONS else RETRY
    if then == RETRY and acted not in ("review_findings", "review_unavailable") and attempts >= ATTEMPTS:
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


#: Parks about a pull request already opened whose state is unknown, or already merged: a readmit
#: clears the recorded pull request, so a fresh attempt could open a second one. They keep their
#: label, page alone (`praxis-unannounced-stop`; a merge, `unapproved_merges`) and are never
#: re-armed by a relabel.
MERGE_STATE_PARKS: tuple[ReasonCode, ...] = ("merge_unknown", UNAPPROVED_MERGE)
#: Every code `REASONS` parks for a person (`requeue_bucket` "park"), derived from that one table,
#: but `MERGE_STATE_PARKS`. Each ends as an issue stop does (`intake.notify_stops`): one comment naming
#: the code, the reason and the one action, the ready label taken off, and a relabel that readmits it
#: for a fresh attempt. Two kinds of row are never announced, whatever their code (`ANNOUNCED_ROW`):
#: an adopted pull request, which has no tracker issue, and an unsettled landing (`UNSETTLED_LANDING`).
PERSON_PARKS: tuple[ReasonCode, ...] = tuple(
    name for name, (_, then) in REASONS.items()
    if requeue_bucket(then) == "park" and name not in MERGE_STATE_PARKS)
#: The stops a relabel re-arms once Praxis has taken the label off (`Ledger.noticed`): an intake
#: refusal is re-read on every pass, so only needs_fix stops and parks wait for a relabel.
RELABEL_STOPS: tuple[ReasonCode, ...] = tuple(dict.fromkeys(
    code for code in (*ISSUE_STOPS, *PERSON_PARKS) if code not in ADMISSION_REASONS))
#: Every code `Ledger.stops` announces on its tracker issue.
ANNOUNCED: tuple[ReasonCode, ...] = tuple(dict.fromkeys((*ISSUE_STOPS, *RELABEL_STOPS)))


def stopped(then: ActionKind, reason_code: ReasonCode, reason: str, *, adopted: bool = False) -> str:
    """Pure. The reason an item stops for an agent with: its action and code, then the evidence.
    A reason that already leads with its own code is not repeated. An adopted pull request is never
    agent work (`ADOPT_STOPPED`), so its stop leads with that code and parks for a person."""
    stop = f"{then} ({reason_code}): {reason.removeprefix(f'{reason_code}: ')}"
    return ADOPT_STOPPED + stop if adopted else stop


ACTIVE: tuple[ActiveStage, ...] = ("claimed", "drafted", "reviewed")
NEXT: dict[ActiveStage, AdvanceStage] = {"claimed": "drafted", "drafted": "reviewed", "reviewed": "landed"}
#: The terminal stage of an item whose base already met its acceptance: a drafter's evidenced claim
#: that an opposite-family reviewer passed at that exact base, and the issue is closed with both.
#: Reached from `claimed`: nothing was drafted.
FOUND_DONE: Literal["found_done"] = "found_done"
#: The terminal stage of an agent job whose split or rewrite an opposite-family reviewer passed at the
#: exact base and whose filed issues were admitted from their stored records. Reached from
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
