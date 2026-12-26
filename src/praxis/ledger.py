"""One durable issue state machine; no deployment facts or model calls."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal, TypeGuard, assert_never, cast, get_args
from uuid import uuid4

import psycopg2
from psycopg2.extras import Json, RealDictCursor
from pydantic import ValidationError

from praxis.github import UNAPPROVED_MERGE, HoldUnconfirmed
from praxis.issue_spec import ClaimRefusal
from praxis.models import marks, words
from praxis.process import REMOTE_REJECTED, failure_tail, identity_alive, masked, process_identity
from praxis.records import (
    COMPLEXITIES,
    DONE_REFUSAL,
    GATE_REASON_CODE,
    GATE_REFUSAL,
    INVALID_VERDICTS,
    KEY,
    REJECTED_DRAFT,
    REPLACEMENT_REFUSAL,
    RUBRIC_INCOMPLETE,
    SHA,
    TEST_NAME,
    VISIBILITIES,
    Issue,
    Replacement,
    ReplacementRefusal,
    ReplacementRefused,
    is_test_module,
    validated,
)
from praxis.sweep_day import SweepCalendar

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
    "unapproved_merge", "tracker_closed", "base_checks_red",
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
#: Adopted pulls pin an operator-owned head, so tracker agent jobs (`adapters.AGENT_JOB`)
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
#: An own-receipts line's refusal: a receipt in its period carries neither its cost nor the bound
#: it was admitted at, so the line's spend is unknown (`Ledger.spend`).
UNBOUNDED_RECEIPT = "an own-receipts line has a receipt with neither its cost nor its admitted bound"
#: SQL: the own calls of callsites `sources` (a text[]) started at or after a period start that had
#: not settled by a watermark (`budget.own_calls_since`): finished at or after it, or of unknown
#: duration (its step killed mid-call, so its receipt never recorded an end). No reading says it is
#: complete through a time, so an unended call is never taken as billed: it counts, at its bound or
#: the fallback, until its period rolls past it. A call that ran across a provider's billing poll may
#: sit in the bill and here too: counted twice, which errs high, never low. Counting only calls
#: started after the poll would drop one that started before it and settled after.
_OWN_CALL = """callsite=ANY(%s) AND started_at>=%s AND (duration_ms IS NULL
      OR started_at + duration_ms * interval '1 millisecond'>=%s)"""
#: SQL select items: those calls each at its measured cost, else at the bound its receipt recorded
#: before the call went out, else at the fallback (NULL: left out) (`calls`); and how many carry
#: neither (`unbounded`, which the fallback counts in `calls` when given), and the earliest of
#: those's start (`unbounded_since`). Parameters:
#: `own_calls_params`. The one home of what an own call costs, for admission (`Ledger.spend`) and
#: the measurement pass's budget reading (`metrics.budget_used`).
OWN_CALLS = """(SELECT coalesce(sum(coalesce(cost_usd_estimate,
      (record #>> '{krepis,cost,bound_usd}')::float8, %s::float8)),0)
    FROM nousergon.llm_trace_v1 WHERE """ + _OWN_CALL + """) AS calls,
  (SELECT count(*) FROM nousergon.llm_trace_v1 WHERE """ + _OWN_CALL + """
    AND cost_usd_estimate IS NULL AND record #>> '{krepis,cost,bound_usd}' IS NULL) AS unbounded,
  (SELECT min(started_at) FROM nousergon.llm_trace_v1 WHERE """ + _OWN_CALL + """
    AND cost_usd_estimate IS NULL AND record #>> '{krepis,cost,bound_usd}' IS NULL) AS unbounded_since"""


def own_calls_params(fallback: float | None, sources: Sequence[str], start: datetime,
                     watermark: datetime) -> tuple[object, ...]:
    """Pure. `OWN_CALLS`'s parameters: the unpriced fallback, the callsites, the period start and
    the settle watermark."""
    calls = (list(sources), start, watermark)
    return (fallback, *calls, *calls, *calls)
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
#: The one table: each needs_fix reason's code (first match; else `OTHER`), its pattern, which
#: Postgres and Python both read, and its action. No model call classifies a failure.
REASONS: dict[ReasonCode, tuple[str, ActionKind]] = {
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
    #: A draft left a file the issue lists unchanged and gave no reason for it (`adapters.untouched`):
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
#: A target repository is known not to run its gate while this many of its items are held for
#: BACKOFF_CODE: its other ready items are not claimed, so no draft is spent on a gate that cannot run.
ROUTE_HELD = 2
#: Parked codes that say nothing about the item or its drafter, so they never count either.
NEVER_COUNTED: tuple[ReasonCode, ...] = ("review_unavailable",)
#: The needs_fix reasons that never count toward an item's attempts, matched in SQL.
NO_RETRY_SPENT = "|".join(f"({pattern})" for name, (pattern, action) in REASONS.items()
                          if action == UNCOUNTED or name in NEVER_COUNTED)
#: A relabel starts both budgets. A ready entry carrying `redesign_issue` (older history, from when an
#: exhausted review budget opened a redesign issue) started only the review budget; it is still read.
RELABEL_EPOCH = ("coalesce((SELECT max(n) FROM jsonb_array_elements(history) WITH ORDINALITY e(h,n)"
                 " WHERE h->>'stage'='ready' AND h ? 'relabelled'),0)")
REVIEW_EPOCH = ("greatest(" + RELABEL_EPOCH + ",coalesce((SELECT max(n) FROM "
                "jsonb_array_elements(history) WITH ORDINALITY e(h,n)"
                " WHERE h->>'stage'='ready' AND h ? 'redesign_issue'),0))")
REVIEW_FAILURE = ("(coalesce(h->'evidence','{}') ? 'review_failure' OR (NOT h ? 'reason_code' AND "
                  f"starts_with(h->>'reason','{REVIEW_REFUSED}')))")
REVIEW_FAILURES = ("(SELECT coalesce(jsonb_agg(h->'evidence'->'review_failure' ORDER BY n),'[]'::jsonb)"
                   " FROM jsonb_array_elements(history) WITH ORDINALITY e(h,n)"
                   " WHERE h->>'stage'='needs_fix' AND " + REVIEW_FAILURE + " AND n>" + REVIEW_EPOCH + ")")
#: The refused pushed drafts and their structured locations, oldest first.
REJECTED = ("(SELECT coalesce(jsonb_agg(h->'evidence'->'rejected' ORDER BY n),'[]'::jsonb) FROM "
            "jsonb_array_elements(history) WITH ORDINALITY e(h,n) WHERE h->>'stage'='needs_fix' "
            "AND (" + REVIEW_FAILURE + " OR h->>'reason_code' IN ('checks_red','gate_could_not_run')"
            f" OR (NOT h ? 'reason_code' AND starts_with(h->>'reason','{CHECKS_REFUSED}')))"
            " AND h->'evidence' ? 'rejected')")
#: Shared retry eligibility for structured history and older failures with only a display reason.
#: A runner's failure is never counted, whatever code an earlier runner recorded for it (SETUP_FAILURE).
COUNTED_FAILURE = ("h->>'stage'='needs_fix' AND coalesce(h->>'reason','') !~ %s "
                   "AND CASE WHEN h ? 'reason_code' THEN NOT h->>'reason_code'=ANY(%s) "
                   "ELSE coalesce(h->>'reason','') !~ %s END")
UNCOUNTED_CODES = [name for name, (_, then) in REASONS.items() if then == UNCOUNTED or name in NEVER_COUNTED]
#: COUNTED_FAILURE's parameters, in order.
COUNTED = (SETUP_FAILURE, UNCOUNTED_CODES, NO_RETRY_SPENT)
#: The item's runner failures, oldest first: setup holds (`ready`) and needs_fix rows alike.
RUNNER_FAULTS = ("(SELECT coalesce(jsonb_agg(h->>'reason' ORDER BY n),'[]'::jsonb) FROM "
                 "jsonb_array_elements(history) WITH ORDINALITY e(h,n)"
                 " WHERE h->>'stage' IN ('ready','needs_fix') AND coalesce(h->>'reason','') ~ %s)")
#: The review retry the item's last outcome left (`Ledger.unclaim`'s `review_retry`), or NULL: any
#: later entry but the claim itself ends it.
REVIEW_RETRY = ("(SELECT h->'review_retry' FROM jsonb_array_elements(history) WITH ORDINALITY e(h,n)"
                " WHERE h->>'stage'<>'claimed' ORDER BY n DESC LIMIT 1)")
FAILURES = ("(SELECT coalesce(jsonb_agg(h->>'reason' ORDER BY n),'[]'::jsonb) FROM "
            "jsonb_array_elements(history) WITH ORDINALITY e(h,n) WHERE " + COUNTED_FAILURE + ")")
DRAFT_ATTEMPTS = ("(SELECT count(*) FROM jsonb_array_elements(history) WITH ORDINALITY e(h,n) WHERE "
                  + COUNTED_FAILURE + " AND NOT " + REVIEW_FAILURE + " AND n>" + RELABEL_EPOCH + ")")
LAST_FAILURE_CODE = ("(SELECT h->>'reason_code' FROM jsonb_array_elements(history) WITH ORDINALITY e(h,n)"
                     " WHERE h->>'stage'='needs_fix' AND h->>'reason'=reason ORDER BY n DESC LIMIT 1)")
#: The lane that drafted an item's last counted failure, or NULL: the retry goes to another model.
LAST_DRAFTER = ("(SELECT r.lane FROM praxis.runs r WHERE r.run_id=(SELECT h->>'run' FROM "
                "jsonb_array_elements(history) WITH ORDINALITY e(h,n) WHERE "
                + COUNTED_FAILURE + " ORDER BY n DESC LIMIT 1))")


#: The mark the runner adds when its own land step failed: the step returned, so what it opened, if
#: anything, is already on GitHub. Only these landings are resolved by branch; a lease that expired
#: mid-landing may still be opening one, so it stays parked for a person.
LANDING_UNCERTAIN = "; landing uncertain; reconcile remote before retry"
#: Whether row `o` is in flight: claimed, drafted, reviewed or waiting at pending_merge, or parked
#: with an uncertain landing (a pull request may be open). The one in-flight predicate: the busy-file
#: rule (`IN_FLIGHT_OVER`), serve's wake count (`Ledger.in_flight`) and the measurement pass's queue.
IN_FLIGHT = """({o}.stage IN ('claimed','drafted','reviewed','pending_merge')
           OR {o}.stage='needs_fix' AND strpos({o}.reason,'""" + LANDING_UNCERTAIN + """')>0)"""
#: Whether a row is free of any claim: no holder and no lease. A claim picks only such a row, and a
#: row that fails it is held by a live claim, whose worktree the host's retention never removes
#: (`Ledger.leased_tokens`).
UNLEASED = "holder='' AND lease_until IS NULL"
#: SQL with two `%s` parameters, both the configured tracker's key (`issue_spec.tracker_key`) or
#: None: the row is that tracker's, or an adopted pull request (keyed by its own repository). A row
#: admitted under a former tracker stays as history: no claim takes it and no count reads it.
OF_TRACKER = "(%s::text IS NULL OR specification ? 'adopt' OR repo=%s)"
#: Whether row `o` is in flight over files row `c` declares, in the same target repository: `o` is
#: claimed, drafted, reviewed or waiting at pending_merge, or parked with an uncertain landing (a
#: pull request may be open), and the two declare a common path. An item that declares no Files
#: bounds no edit surface, so it overlaps every item of its repository: items that each create one
#: test file would otherwise be drafted at once and two of their pull requests could never merge.
#: Only the files an item may write count (`files`): its read-only base files (`inputs`, the
#: issue's Required base files) never make it busy nor block another.
#: `claim` skips a ready item with such a blocker; `Ledger.hold_busy` records it on the item. Two
#: items of different trackers never overlap: a former tracker's row (`OF_TRACKER`) is history, and
#: one left at pending_merge by an old pull request would hold its files for good. An adopted pull
#: request is keyed by its own repository, so it is compared with every tracker's items.
IN_FLIGHT_OVER = """({o}.engine={c}.engine AND ({o}.repo,{o}.issue)<>({c}.repo,{c}.issue)
      AND ({o}.repo={c}.repo OR {o}.specification ? 'adopt' OR {c}.specification ? 'adopt')
      AND """ + IN_FLIGHT + """
      AND coalesce(nullif({o}.specification->>'target_repo',''),{o}.repo)
        =coalesce(nullif({c}.specification->>'target_repo',''),{c}.repo)
      AND (jsonb_array_length(coalesce({o}.specification->'files','[]'::jsonb))=0
           OR jsonb_array_length(coalesce({c}.specification->'files','[]'::jsonb))=0
           OR coalesce({o}.specification->'files','[]'::jsonb) ?| ARRAY(
             SELECT jsonb_array_elements_text(coalesce({c}.specification->'files','[]'::jsonb)))))"""
#: The advisory lock every claim takes in its own statement before it reads the queue, in the same
#: transaction: under READ COMMITTED the claim statement then takes its snapshot after the previous
#: claim committed, so two claims never both see the other's overlapping item as not in flight.
CLAIM_LOCK = "SELECT pg_advisory_xact_lock(hashtext(%s))"
#: The hold code of a ready item waiting behind an item in flight over its files (`Ledger.hold_busy`).
FILES_BUSY = "files_busy"
CLAIM_LOCK_KEY = "praxis.claim:" + ENGINE


#: The attempt's run record follows its issue to `pending_merge`: every path that moves an issue
#: there (`pending_merge`, `resolve_landings`) writes both in one statement, after an `advanced`
#: step that returns the claim token.
RUN_WAITS_FOR_MERGE = """observed AS (
              UPDATE praxis.runs SET doing='pending_merge',last_seen=now(),updated_at=now(),
                outcome='pending_merge',ended_at=now(),reason=''
              WHERE run_id IN (SELECT claim_token FROM advanced) RETURNING run_id)"""


#: A claim the ledger takes back without a terminal stage (`unclaim`, `retire`) ends its run in the
#: same statement, after a `retired` step, so the run owes its ending record (`publish_ends`) even
#: when the runner's own terminal step never follows; that step, when it does, overwrites the outcome.
RUN_ENDS = """observed AS (
              UPDATE praxis.runs SET outcome={outcome},reason=%s,updated_at=now(),last_seen=now(),
                ended_at=coalesce(ended_at,now())
              WHERE run_id=%s AND EXISTS (SELECT 1 FROM retired) RETURNING run_id)"""


#: SQL: the `reason_code` a withdrawal's history entry records, from intake's reason `{why}`, which
#: leads with its code when it has one (`intake.ContractRefused.reason`): each withdrawal records it,
#: so a count, an alarm or a notice reads the code rather than parsing the reason.
CODED = ("(CASE WHEN split_part({why},': ',1)=ANY(ARRAY[" + ",".join(f"'{r}'" for r in ADMISSION_REASONS)
         + "]) THEN jsonb_build_object('reason_code',split_part({why},': ',1)) ELSE '{{}}'::jsonb END)")


#: The longest review text a stop notice or the console's run row carries (`review_text`): past it,
#: whole findings are dropped, newest round kept first, and the text says how many.
REVIEW_TEXT_CHARS = 4000


def finding_text(finding: object) -> str:
    """Pure. One review finding in its structured form, masked (`process.masked`): each located line
    as `file:line`, its message, then what triggers it and the wrong result; "" for no finding."""
    if not _is_dict(finding):
        return ""
    located = finding.get("locations")
    lines = [loc for loc in (cast(list[object], located) if isinstance(located, list) else [])
             if _is_dict(loc) and _nonempty_str(loc.get("path"))
             and type(loc.get("startLine")) is int and loc["startLine"] >= 1]
    where = ", ".join(f"`{loc['path']}:{loc['startLine']}`" for loc in lines) or "`no line given`"
    parts = [f"- {where}" + (f": {finding['message']}" if _nonempty_str(finding.get("message")) else "")]
    parts += [f"  - {label}: {finding[key]}" for key, label in (("trigger", "trigger"),
                                                               ("wrong_result", "wrong result"))
              if _nonempty_str(finding.get(key))]
    return masked("\n".join(parts))


def round_units(failure: object) -> list[str]:
    """Pure. A failed review round's evidence (`review_failure`, written by `run.Runner.refuse_review`)
    as whole units an operator reads: each finding (`finding_text`), else the reviewer's reason (an
    unclear issue), else that no reviewer gave a verdict."""
    if not _is_dict(failure):
        return []
    findings = failure.get("findings")
    units = [text for f in (cast(list[object], findings) if isinstance(findings, list) else [])
             if (text := finding_text(f))]
    if units:
        return units
    if _nonempty_str(failure.get("reviewer_reason")):
        return [masked(f"- {failure['reviewer_reason']}")]
    failed = failure.get("failed_reviewers")
    if not failed:
        return []
    # Each reviewer's own reason, as the runner recorded it (`<reviewer>: <code>: <detail>`), masked
    # and bounded: "no reviewer gave a verdict" alone sent a person to the ledger to learn why.
    reasons = [failure_tail(str(r)) for r in (cast(list[object], failed) if isinstance(failed, list) else [])]
    return ["- no reviewer gave a verdict" + "".join(f"\n  - {r}" for r in reasons if r)]


def bounded_rounds(rounds: list[tuple[str, list[str]]], limit: int = REVIEW_TEXT_CHARS) -> str:
    """Pure. Review rounds as text of at most `limit` characters: whole units only, never one cut,
    filled from the newest round back, and how many units were left out, its note counted within the
    limit. Each round is `(heading, units)`. A unit costs its length and a separator, a heading its
    length and two: never less than the joined text takes."""
    total = sum(len(units) for _, units in rounds)
    cost = sum(len(unit) + 1 for _, units in rounds for unit in units) + sum(
        len(heading) + 2 for heading, units in rounds if heading and units)
    # Room for the note only when something must be left out; its count is at most `total`.
    budget = limit if cost <= limit else limit - len(f"\n\n({total} more findings omitted)")
    kept: list[tuple[str, list[str]]] = []
    size = omitted = 0
    for heading, units in reversed(rounds):
        taken: list[str] = []
        for unit in units:
            step = len(unit) + 1 + (0 if taken or not heading else len(heading) + 2)
            if size + step > budget:
                omitted += 1
                continue
            taken.append(unit)
            size += step
        if taken:
            kept.append((heading, taken))
    text = "\n\n".join("\n".join(([heading] if heading else []) + units) for heading, units in reversed(kept))
    note = f"({omitted} more finding{'s' if omitted != 1 else ''} omitted)" if omitted else ""
    return "\n\n".join(part for part in (text, note) if part)


def review_text(failure: object) -> str:
    """Pure. One failed review round's findings (`round_units`, `bounded_rounds`): the console's run
    row; "" for no evidence."""
    return bounded_rounds([("", round_units(failure))])


def review_rounds(history: object) -> list[dict[str, Any]]:
    """Pure. The evidence of every failed review round of an item's current budget (since its last
    relabel, or a recorded redesign in older history, as `REVIEW_EPOCH` counts them), oldest first:
    each `needs_fix` entry's evidence that carries a `review_failure`."""
    entries = cast(list[object], history) if isinstance(history, list) else []
    epoch = max((n for n, h in enumerate(entries) if _is_dict(h) and h.get("stage") == "ready"
                 and ("redesign_issue" in h or "relabelled" in h)), default=-1)
    return [h["evidence"] for h in entries[epoch + 1:]
            if _is_dict(h) and h.get("stage") == "needs_fix" and _is_dict(h.get("evidence"))
            and _is_dict(h["evidence"].get("review_failure"))]


def reviews_text(history: object) -> str:
    """Pure. Every failed review round of an item's current budget (`review_rounds`) with its whole
    findings (`bounded_rounds`): the tracker's stop notice; "" for none."""
    rounds: list[tuple[str, list[str]]] = []
    for evidence in review_rounds(history):
        if units := round_units(evidence["review_failure"]):
            by = f", {evidence['reviewer']}" if _nonempty_str(evidence.get("reviewer")) else ""
            rounds.append((f"Round {len(rounds) + 1}{by}:", units))
    return bounded_rounds(rounds)


def finding_test(finding: object, issue: object) -> str | None:
    """Pure. The regression test a review finding of item `issue` requires of the next draft: the
    name the reviewer gave (`records.Finding.test`), else one derived from its reporting identifier
    (`ruleId`), the item and a short hash of the finding itself (rule, locations, message, wrong
    result), as `test_review_<id>_<issue>_<hash>`; None when it has neither. A `ruleId` is a rule,
    not a defect: 2026-12-25 (PR #254 review), a name from it alone was shared by two findings of one
    rule, and the second redraft passed on the first's test. Read from the stored finding, so it is
    the same name in every later round."""
    if not _is_dict(finding):
        return None
    if isinstance(given := finding.get("test"), str) and TEST_NAME.fullmatch(given):
        return given
    slug = re.sub(r"[^a-z0-9]+", "_", str(finding.get("ruleId") or "").lower()).strip("_")
    if not slug:
        return None
    instance = json.dumps([finding.get(key) for key in ("ruleId", "locations", "message", "wrong_result")],
                          sort_keys=True, default=str)
    number = re.sub(r"[^0-9]", "", str(issue)) or "0"
    return f"test_review_{slug}_{number}_{hashlib.sha256(instance.encode()).hexdigest()[:8]}"


def finding_tests(failures: object, issue: object) -> tuple[list[str], int]:
    """Pure. The tests item `issue`'s failed review rounds (`Claim.review_failures`, oldest first)
    require of its next draft, in order and distinct (`finding_test`), and how many findings name
    none: those fail open, one finding at a time, and the drafter logs their count."""
    names: list[str] = []
    unnamed = 0
    for failure in cast(list[object], failures) if isinstance(failures, list) else []:
        found = failure.get("findings") if _is_dict(failure) else None
        for finding in cast(list[object], found) if isinstance(found, list) else []:
            if (name := finding_test(finding, issue)) is None:
                unnamed += 1
            elif name not in names:
                names.append(name)
    return names, unnamed


def editable(path: str, files: Sequence[str], tests: bool) -> bool:
    """Pure. Whether a draft may change `path`: the one edit surface the draft prompt states, the
    credit write tool enforces and the surface check refuses outside of. No declared files: any path
    (the route's gate is the bound); else each declared file, and, when the item's review findings
    require regression tests (`tests`, `finding_tests`), any test module (`records.is_test_module`),
    never shared test setup such as a `conftest.py` or a fixture. 2026-12-25 (PR #254 review): an
    issue listing only source files left a redraft no file in which to add the test its finding
    required."""
    return not files or path in files or (tests and is_test_module(path))


def repeated_finding(failures: object, issue: object) -> bool:
    """Pure. Whether a later review round of item `issue` failed on a finding whose test an earlier
    round had already named (`finding_test`): the redraft carried that test, and review still found
    the defect."""
    seen: set[str] = set()
    for failure in cast(list[object], failures) if isinstance(failures, list) else []:
        names = set(finding_tests([failure], issue)[0])
        if names & seen:
            return True
        seen |= names
    return False


def relabel_epoch(entries: list[object]) -> int:
    """Pure Python face of `RELABEL_EPOCH`: last relabelled ready index, else -1."""
    return max((n for n, h in enumerate(entries) if _is_dict(h) and h.get("stage") == "ready"
                and "relabelled" in h), default=-1)


def retry_spent(history: object) -> bool:
    """Apply the attempt rule to both current and legacy failure records."""
    if not isinstance(history, list):
        return False
    entries = cast(list[object], history)
    epoch = relabel_epoch(entries)
    return sum(
        1 for row in entries[epoch + 1:]
        if _is_dict(row) and row.get("stage") == "needs_fix"
        and not (_is_dict(row.get("evidence")) and "review_failure" in row["evidence"])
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
    earlier = any(_is_dict(h) and h.get("stage") == "needs_fix"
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
        if (entry.get("reason_code") or code(str(entry.get("reason") or ""))) != BACKOFF_CODE:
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
#: A landing that may have opened a pull request nothing records: its reason says the land step's
#: answer was lost (`LANDING_UNCERTAIN`), or its receipt is still this attempt's landing intent
#: (`Ledger.intend_landing`; a lease that expired mid-landing). `resolve_landings` settles these by
#: branch, so a relabel must never readmit one: a fresh attempt could open a second pull request.
UNSETTLED_LANDING = ("(strpos(reason,'" + LANDING_UNCERTAIN + "')>0 OR receipt ? 'branch'"
                     " AND NOT receipt ? 'pull' AND receipt->>'run'=claim_token)")
#: A row `Ledger.stops` may announce: a tracker issue (never an adopted pull request) with no
#: unsettled landing.
ANNOUNCED_ROW = "(NOT specification ? 'adopt' AND NOT " + UNSETTLED_LANDING + ")"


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
#: Whether a row is held by a worker that is working on it now: claimed, drafted or reviewed
#: (`ACTIVE`). Serve's `working` count (`Ledger.in_flight`).
WORKING = "stage IN (" + ",".join(f"'{s}'" for s in ACTIVE) + ")"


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


def rejected(head: str, branch: str) -> str:
    """Pure. The display of a pushed draft that review or checks refused, in its needs_fix reason:
    its exact head on its pushed branch. The record itself is the refusal's history evidence
    (`records.RejectedDraft`, read back as `Claim.rejected`); this text is never parsed. The findings
    cite that draft's lines, and the next drafter or agent job starts at the base, so a reason
    without it asks for a fix to code no one can see."""
    return f" {head} on {branch}"


#: The resting stage of an item intake no longer admits (`Ledger.withdraw`): never claimed, never a
#: failure, and returned to ready by `admit` when intake admits the issue again.
WITHDRAWN = "withdrawn"
#: A publication verdict applies to one exact specification. A stale verdict requires a fresh
#: check before a public lane can use text that the old verdict never considered.
_PUBLICATION_DIGEST = "publication->>'digest'"
_PUBLICATION_CURRENT = _PUBLICATION_DIGEST + "=md5(specification::text)"
VISIBILITY = ("(CASE WHEN " + _PUBLICATION_CURRENT + " THEN publication->>'visibility' "
              "WHEN " + _PUBLICATION_DIGEST + " IS NOT NULL THEN 'private' "
              "ELSE specification->>'visibility' END)")
VISIBILITY_REASON = ("(CASE WHEN " + _PUBLICATION_CURRENT + " THEN publication->>'reason' "
                     "WHEN " + _PUBLICATION_DIGEST + " IS NOT NULL "
                     "THEN 'private: publication verdict is stale' "
                     "ELSE 'intake: the specification visibility' END)")
_AGENT_JOB = ("stage='needs_fix' AND starts_with(reason,'" + TO_AGENT + "') AND NOT specification ? 'adopt'")
_PUBLICATION_CANDIDATE = "(stage='ready' OR (" + _AGENT_JOB + "))"
def agent_job(complexities: str, visibilities: str, declined: str) -> str:
    """SQL: this row is an agent job a lane whose job filters are the text[] expressions
    `complexities`, `visibilities` and `declined` may claim: a needs_fix stopped `TO_AGENT`, not an
    adopted pull request (`ADOPT_STOPPED`: no agent action reaches one, so no lane ever claims it),
    that `lane_takes` admits. The one claimability predicate: `claim` takes agent jobs by it and
    `unclaimable_agent_jobs` counts the rows it admits under no lane, so a row claim can never take
    is always counted."""
    return "(" + _AGENT_JOB + " AND " + lane_takes(complexities, visibilities, declined) + ")"


def lane_takes(complexities: str, visibilities: str, declined: str, visibility: str = VISIBILITY) -> str:
    """SQL: a lane whose filters are the text[] expressions `complexities`, `visibilities` and
    `declined` may take this row: its complexity and `visibility` (the row's `VISIBILITY`, unless a
    caller judges a visibility the row may yet be given) are listed and its marks name none of the
    declined ones (a lane that declines marks takes only an item that lists its marks). The one
    routing filter `claim` applies (its own filters, each other drafter's through `no_drafter`, and
    through `agent_job` its agent-job filters, which `unclaimable_agent_jobs` counts against)."""
    return ("specification->>'complexity'=ANY(" + complexities + ") AND " + visibility + "=ANY("
            + visibilities + ") AND (cardinality(" + declined + ")=0 OR jsonb_typeof(specification->'marks')"
            "='array' AND NOT (specification->'marks') ?| " + declined + ")")


def lane_field(name: str) -> str:
    """SQL: field `name` of a lane row `o` (a JSON object of string lists) as text[]."""
    return "ARRAY(SELECT jsonb_array_elements_text(o->'" + name + "'))"


#: The static drafting row of a configured drafter (`run.drafting_rows`): its lane name, the
#: complexities it drafts, the visibilities it reads, the marks it declines.
DRAFTING_ROW = frozenset({"name", "draft", "visibility", "decline"})


def drafting_rows(rows: object) -> bool:
    """Whether `rows` is a sequence of valid static drafting rows (`DRAFTING_ROW`)."""
    return isinstance(rows, (list, tuple)) and all(
        isinstance(r, Mapping) and frozenset(cast(Mapping[str, object], r)) == DRAFTING_ROW
        and isinstance(cast(Mapping[str, Any], r)["name"], str)
        and words(list(cast(Mapping[str, Any], r)["draft"]), COMPLEXITIES)
        and words(list(cast(Mapping[str, Any], r)["visibility"]), VISIBILITIES)
        and marks(cast(Mapping[str, Any], r)["decline"]) for r in cast(list[object], rows))


def no_drafter(rows: str, *, visibility: str = VISIBILITY, unless: str = "false") -> str:
    """SQL: no drafting row in the JSON array `rows` (`DRAFTING_ROW`) may ever take this row by
    `lane_takes`, counting none for which the SQL condition `unless` (over row `o`) holds. The one
    rule for "only this lane may draft it" and "an earlier lane may draft it": `claim` lets a lane
    retry its own failure only when no other drafter takes the item, and take an item only when no
    lane before it in the drafting chain takes it (`claim`'s `before`); and the one rule for
    "nothing may draft it": intake refuses an item no row takes (`Ledger.undraftable`). Static rows
    only: a gated, busy or spent drafter still takes the item, unless the caller passed it over."""
    return ("NOT EXISTS (SELECT 1 FROM jsonb_array_elements(" + rows + ") o WHERE "
            + lane_takes(lane_field("draft"), lane_field("visibility"), lane_field("decline"), visibility)
            + " AND NOT (" + unless + "))")


#: The claim's ready-row rules, each one fragment over the candidate row `c`, so `claim` and the idle
#: pass's account of why it took nothing (`Ledger.unclaimable_reasons`) apply the same SQL and can
#: never drift. Each names its parameters, in order.
#: The retry rule: an adoption claim, or this lane did not draft the last counted failure, or (with
#: `retry_own`) no other drafter may ever take it. Parameters: adopting, *COUNTED, lane, retry_own, others.
MAY_RETRY = ("(%s OR " + LAST_DRAFTER + " IS DISTINCT FROM %s OR %s AND " + no_drafter("%s::jsonb") + ")")
#: The drafting chain: no lane ahead may take it, unless that lane drafted its last counted failure.
#: Parameters: ahead, *COUNTED.
NONE_AHEAD = no_drafter("%s::jsonb", unless="o->>'name' IS NOT DISTINCT FROM " + LAST_DRAFTER)
#: A kept draft waits for a reviewer of another family that may take it, when the caller names the
#: open reviewers. Parameters: open reviewers, open reviewers.
REVIEWER_OPEN = ("(%s::jsonb IS NULL OR stage<>'ready' OR " + REVIEW_RETRY + "->>'branch' IS NULL"
                 " OR NOT " + no_drafter("%s::jsonb", unless="o->>'name'=" + REVIEW_RETRY + "->>'family'")
                 + ")")
#: Fewer than ROUTE_HELD items of its target repository wait out a gate backoff hold.
#: Parameters: BACKOFF_CODE, ROUTE_HELD.
REPO_OPEN = ("(SELECT count(*) FROM praxis.issue_ledger h WHERE h.engine=c.engine"
             " AND h.stage='needs_fix' AND h.hold->>'code'=%s AND (h.hold->>'until')::timestamptz>now()"
             " AND coalesce(h.specification->>'target_repo',h.repo)"
             "=coalesce(c.specification->>'target_repo',c.repo))<%s")
#: A canary's one pinned item, or any. Parameters: item, item.
PINNED = "(%s::text IS NULL OR repo||'#'||issue=%s)"
#: No item in flight writes its files (`IN_FLIGHT_OVER`). No parameters.
FILES_FREE = ("NOT (stage='ready' AND EXISTS (SELECT 1 FROM praxis.issue_ledger f WHERE "
              + IN_FLIGHT_OVER.format(o="f", c="c") + "))")
#: Why a lane's pass cannot claim an unleased ready row, by the first claim rule above it fails, in
#: this order; `claimable` means none, so a claim would take it (a race, or a drift to look into).
UNCLAIMABLE = (
    ("other_tracker", "NOT " + OF_TRACKER),
    ("other_item", "NOT " + PINNED),
    ("adopted_pull_request", "specification ? 'adopt'"),
    ("lane_declines", no_drafter("%s::jsonb")),
    ("waits_for_other_drafter", "NOT " + MAY_RETRY),
    ("lane_ahead_may_draft", "NOT " + NONE_AHEAD),
    ("repo_hold", "NOT " + REPO_OPEN),
    ("files_in_flight", "NOT " + FILES_FREE),
    ("review_retry_waiting", "NOT " + REVIEWER_OPEN),
)


#: A review request's stages (`praxis.review_requests`): waiting to be claimed, held by a slot, and
#: the terminal ones, a posted verdict, a cancellation (its pull request closed or its head moved),
#: a later round that replaced it, or a refusal with its reason (`review_request.RequestReason`).
REQUEST_STAGES = ("pending", "claimed", "posted", "cancelled", "superseded", "refused")
#: The stages in which a review request still waits for a verdict or a cancellation.
REQUEST_WAITING = "stage IN ('pending','claimed')"

SCHEMA = """
CREATE SCHEMA IF NOT EXISTS praxis;
CREATE TABLE IF NOT EXISTS praxis.issue_ledger (
 repo text NOT NULL, issue integer NOT NULL, stage text NOT NULL,
 lane text NOT NULL DEFAULT '', owner text NOT NULL DEFAULT '',
 reason text NOT NULL DEFAULT '', since timestamptz NOT NULL DEFAULT now(),
 updated_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY(repo,issue));
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS holder text NOT NULL DEFAULT '';
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS lease_until timestamptz;
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS engine text NOT NULL DEFAULT '';
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS claim_token text NOT NULL DEFAULT '';
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS specification jsonb NOT NULL DEFAULT '{}';
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS priority integer NOT NULL DEFAULT 99;
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS head_sha text NOT NULL DEFAULT '';
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS reviewed_sha text NOT NULL DEFAULT '';
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS receipt jsonb NOT NULL DEFAULT '{}';
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS history jsonb NOT NULL DEFAULT '[]';
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS done_at timestamptz;
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS chain_error boolean NOT NULL DEFAULT false;
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS hold_source text NOT NULL DEFAULT '';
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS hold_usd double precision NOT NULL DEFAULT 0;
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS publication jsonb NOT NULL DEFAULT '{}';
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS hold jsonb NOT NULL DEFAULT '{}';
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS pull integer;
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS replacement text;
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS stop_notice text;
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS stop_unlabelled text;
ALTER TABLE praxis.issue_ledger ADD COLUMN IF NOT EXISTS claimed_by text NOT NULL DEFAULT '';
CREATE TABLE IF NOT EXISTS praxis.sweep_day (
 day date PRIMARY KEY, day_start timestamptz NOT NULL, status text NOT NULL, written_at timestamptz NOT NULL);
ALTER TABLE praxis.sweep_day ADD COLUMN IF NOT EXISTS runner_metrics jsonb;
ALTER TABLE praxis.sweep_day ADD COLUMN IF NOT EXISTS budget_metrics jsonb NOT NULL DEFAULT '{}';
ALTER TABLE praxis.sweep_day ADD COLUMN IF NOT EXISTS intake_replacement_refusals jsonb NOT NULL DEFAULT '{}';
ALTER TABLE praxis.sweep_day ADD COLUMN IF NOT EXISTS intake_contract_refusals jsonb NOT NULL DEFAULT '{}';
CREATE TABLE IF NOT EXISTS praxis.replacement (
 key text PRIMARY KEY, record jsonb NOT NULL, recorded_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS praxis.review_requests (
 repo text NOT NULL, pull integer NOT NULL, round integer NOT NULL, head text NOT NULL,
 comment bigint NOT NULL, prompt text NOT NULL, requested_at timestamptz NOT NULL,
 stage text NOT NULL DEFAULT 'pending' CHECK (stage IN """ + str(REQUEST_STAGES).replace('"', "'") + """),
 reason text NOT NULL DEFAULT '', claim_token text NOT NULL DEFAULT '', lease_until timestamptz,
 hold_source text NOT NULL DEFAULT '', hold_usd double precision NOT NULL DEFAULT 0,
 verdict jsonb NOT NULL DEFAULT '{}', created_at timestamptz NOT NULL DEFAULT now(),
 updated_at timestamptz NOT NULL DEFAULT now(), done_at timestamptz,
 PRIMARY KEY (repo, pull, round, head));
"""
#: Views an earlier release made, dropped on install with any view over them (a console alias).
RETIRED_VIEWS = "DROP VIEW IF EXISTS praxis.working_now, praxis.recently_finished CASCADE;"


class LostLease(RuntimeError):
    """The caller no longer owns this issue; no more external effects are permitted."""


@dataclass(frozen=True)
class Claim:
    repo: str
    issue: int
    token: str
    specification: dict[str, Any]
    #: The visibility the item was claimed at (`VISIBILITY`), which its reviewers must be cleared for.
    visibility: str
    #: The item's earlier counted failures, oldest first (`FAILURES`): its next draft's brief.
    failures: tuple[str, ...] = ()
    #: An agent job: the `TO_AGENT` reason the item stopped with (its action, code and evidence),
    #: which is the job's brief; "" for an ordinary draft.
    job: str = ""
    #: Each refused pushed draft in the item's history, oldest first (`REJECTED`): the record the
    #: runner wrote with that refusal (`records.RejectedDraft`), unvalidated until the adapter reads it.
    rejected: tuple[object, ...] = ()
    review_failures: tuple[object, ...] = ()
    #: The runner's own failures in the item's history, oldest first (`RUNNER_FAULTS`): never in
    #: `failures`, read only to tell a drafter's spec_blocked answer to them (`run.Runner.carry`).
    runner_faults: tuple[str, ...] = ()
    #: The review retry the item's last outcome left (`REVIEW_RETRY`): its pushed draft and how many
    #: review steps in a row gave no valid verdict, or None.
    review_retry: dict[str, Any] | None = None


@dataclass(frozen=True)
class RequeueOutcome:
    ready: int = 0
    agent_jobs: int = 0


def refused_drafts(evidence: list[object]) -> dict[str, Any]:
    """Pure. How the refused drafts' records (`records.RejectedDraft`) among one day's history
    `evidence` were located: `located` with at least one structured location, `unlocated` with none
    (their brief keeps patch order, `adapters.patch_brief`), and the given locations not recorded,
    by reason (`adapters.locate`); reviewer contract refusals (`invalid_verdicts`); and done claims
    refused closure (`done_refusals`); and filed proposals whose issues were not admitted from their
    typed records (`replacement_refusals`). A rise in `unlocated` or `dropped` points to a gate or
    reviewer that gave missing or wrong locations. A rise in `invalid_verdicts` points to a reviewer
    emitter. The `done_refusals` codes name the missing or unreadable closure evidence; the
    `replacement_refusals` codes name a failed receipt, key or record."""
    entries = [e for e in evidence if _is_dict(e)]
    records = [validated(REJECTED_DRAFT, e["rejected"]) for e in entries if "rejected" in e]
    dropped: dict[str, int] = {}
    for record in records:
        for reason, n in record["dropped"].items():
            dropped[reason] = dropped.get(reason, 0) + n
    invalid: dict[str, int] = {}
    for entry in entries:
        for code, n in validated(INVALID_VERDICTS, entry.get("invalid_verdicts", {})).items():
            invalid[code] = invalid.get(code, 0) + n
    done: dict[str, int] = {}
    for entry in entries:
        if "done_refusal" in entry:
            refused = validated(DONE_REFUSAL, entry["done_refusal"])
            done[refused] = done.get(refused, 0) + 1
    replacements: dict[str, int] = {}
    for entry in entries:
        if "replacement_refusal" in entry:
            why = validated(REPLACEMENT_REFUSAL, entry["replacement_refusal"])
            replacements[why] = replacements.get(why, 0) + 1
    located = sum(bool(record["locations"]) for record in records)
    return {"located": located, "unlocated": len(records) - located, "dropped": dropped,
            "invalid_verdicts": invalid, "done_refusals": done, "replacement_refusals": replacements}


class Ledger:
    def __init__(self, dsn: str, *, calendar: SweepCalendar | None = None) -> None:
        self.dsn = dsn
        self.calendar = calendar or SweepCalendar()

    @contextmanager
    def _cursor(self) -> Generator[RealDictCursor, None, None]:
        """One transaction, committed on a clean exit."""
        with (closing(psycopg2.connect(self.dsn, connect_timeout=10)) as conn,
              conn, conn.cursor(cursor_factory=RealDictCursor) as cur):
            cur.execute("SET statement_timeout='30s'")
            yield cur

    def transaction(self) -> AbstractContextManager[RealDictCursor]:
        """One transaction for a caller that must hold a row lock across work outside the database:
        committed on a clean exit, rolled back on any exception, a process exit included."""
        return self._cursor()

    def execute(self, sql: str, params: tuple[object, ...] = ()) -> list[dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()] if cur.description else []

    _execute = execute

    def install(self) -> None:
        """Add columns only; preserve existing stages, rows, leases and callers."""
        self._execute(SCHEMA)
        from praxis.telemetry import SCHEMA as telemetry_schema
        self._execute(telemetry_schema)
        self._execute(RETIRED_VIEWS)

    def record_run(self, claim: Claim, *, lane: str, step: str, reason: str = "",
                   terminal: bool = False, reviewer: str = "", family: str = "",
                   policy_rule: str | None = None, policy_sha: str | None = None) -> None:
        """The run row with its call totals from the trace rows: every call's count and cost, and the
        draft step's turns, output tokens (and of them, thinking) and largest single turn, and the
        largest request."""
        source = "praxis-" + lane
        self._execute("""WITH t AS (SELECT *,record->'krepis' k,record->'krepis'->>'step'='draft' d
              FROM nousergon.llm_trace_v1 WHERE run_id=%s), c AS (SELECT count(*) n,
              CASE WHEN count(cost_usd_estimate)=count(*) THEN sum(cost_usd_estimate) END usd,
              sum(coalesce((k->>'turns')::int,1)) FILTER (WHERE d) turns,
              sum(tokens_out) FILTER (WHERE d) tokens_out,
              sum((record->'gen_ai'->>'usage.reasoning.output_tokens')::bigint) FILTER (WHERE d) reasoning,
              max(coalesce((k->>'max_turn_output_tokens')::bigint,tokens_out)) FILTER (WHERE d) max_turn,
              max(tokens_in+CASE WHEN family='anthropic' THEN coalesce(tokens_cached,0) ELSE 0 END)
                FILTER (WHERE k->>'granularity'<>'cli-session') max_request FROM t)
            INSERT INTO praxis.runs
            (run_id,key,kind,name,lane,repo,issue,doing,started_at,last_seen,state_changed_at,ended_at,
             outcome,reason,source,updated_at,call_count,cost_usd,reviewer,family,turns,tokens_out,
             reasoning_tokens_out,max_turn_tokens_out,max_request_tokens,policy_rule,policy_sha)
            SELECT %s,%s,'issue',%s,%s,%s,%s,%s,now(),now(),now(),CASE WHEN %s THEN now() END,
                   %s,%s,%s,now(),c.n,c.usd,%s,%s,c.turns,c.tokens_out,c.reasoning,c.max_turn,
                   c.max_request,%s,%s FROM c
            ON CONFLICT(run_id) DO UPDATE SET doing=EXCLUDED.doing,last_seen=now(),state_changed_at=now(),
             ended_at=EXCLUDED.ended_at,outcome=EXCLUDED.outcome,reason=EXCLUDED.reason,
             updated_at=now(),call_count=EXCLUDED.call_count,cost_usd=EXCLUDED.cost_usd,
             reviewer=CASE WHEN EXCLUDED.reviewer='' THEN praxis.runs.reviewer ELSE EXCLUDED.reviewer END,
             family=CASE WHEN EXCLUDED.family='' THEN praxis.runs.family ELSE EXCLUDED.family END,
             policy_rule=CASE WHEN EXCLUDED.doing='review' THEN EXCLUDED.policy_rule
               ELSE praxis.runs.policy_rule END,
             policy_sha=CASE WHEN EXCLUDED.doing='review' THEN EXCLUDED.policy_sha
               ELSE praxis.runs.policy_sha END,
             turns=EXCLUDED.turns,tokens_out=EXCLUDED.tokens_out,reasoning_tokens_out=EXCLUDED.reasoning_tokens_out,
             max_turn_tokens_out=EXCLUDED.max_turn_tokens_out,max_request_tokens=EXCLUDED.max_request_tokens""",
            (claim.token, claim.token, f"{claim.repo}#{claim.issue}", f"Issue #{claim.issue}", lane,
             claim.repo, claim.issue, step, terminal, step if terminal else None, reason, source,
             reviewer, family, policy_rule, policy_sha))

    def record_policy(self, policy_sha: str, rows: list[dict[str, Any]]) -> None:
        """Archive a policy atomically; repeated reads never rewrite its original copy."""
        with self._cursor() as cur:
            for row in rows:
                cur.execute("""INSERT INTO praxis.model_policy
                    (policy_sha,model,complexity,visibility,may_draft,review,reviewers,ruling,ruled_at,validator_flag)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                    (policy_sha, row["model"], row["complexity"], row["visibility"],
                     row["may_draft"], row["review"], row["reviewers"], row.get("ruling"),
                     row.get("ruled_at"), row.get("validator_flag")))

    def record_replacements(self, records: list[Replacement]) -> list[str]:
        """Store each reviewed replacement under its key before the operator files it, and return
        the keys in order. A stored key is never rewritten: the key is the record's own digest."""
        keys = [record.key() for record in records]
        with self._cursor() as cur:
            for key, record in zip(keys, records, strict=True):
                cur.execute("INSERT INTO praxis.replacement (key,record) VALUES (%s,%s) "
                            "ON CONFLICT DO NOTHING", (key, record.model_dump_json()))
        return keys

    def replacements(self, keys: list[str]) -> dict[str, Replacement | ReplacementRefusal]:
        """Each key's stored replacement, read with `model_validate_json`, or why its filed issue is
        not admitted: no record, a record that is not one, or one whose digest is not its key."""
        stored = {row["key"]: row["record"] for row in self._execute(
            "SELECT key,record::text AS record FROM praxis.replacement WHERE key=ANY(%s)", (list(keys),))}
        found: dict[str, Replacement | ReplacementRefusal] = {}
        for key in keys:
            if (document := stored.get(key)) is None:
                found[key] = "record_missing"
                continue
            try:
                record = Replacement.model_validate_json(document)
            except ValidationError:
                found[key] = "record_invalid"
                continue
            found[key] = record if record.key() == key else "record_mismatch"
        return found

    def _admission_item(self, issue: Issue) -> tuple[Issue, Json]:
        key = issue.replacement
        if key is None:
            return issue, Json(issue.specification())
        if not KEY.fullmatch(key):
            raise ReplacementRefused("key_dropped")
        record = self.replacements([key])[key]
        if isinstance(record, str):
            raise ReplacementRefused(record)
        resolved = record.ledger_item(issue.repo, issue.issue)
        try:
            return resolved, Json(resolved.specification())
        except ValueError as exc:
            raise ReplacementRefused("record_invalid") from exc

    def _count_intake_refusal(self, reason: ReplacementRefusal) -> None:
        # Intake can refuse before there is an issue row. Keep those counts in the existing day row.
        day = self.calendar.day(datetime.now(UTC))
        start, _ = self.calendar.bounds(day)
        self._execute("""
            INSERT INTO praxis.sweep_day(day,day_start,status,written_at,intake_replacement_refusals)
            VALUES (%s,%s,'open',now(),jsonb_build_object(%s::text,1))
            ON CONFLICT(day) DO UPDATE SET intake_replacement_refusals=
              praxis.sweep_day.intake_replacement_refusals || jsonb_build_object(%s::text,
                coalesce((praxis.sweep_day.intake_replacement_refusals->>%s)::int,0)+1)
            """, (day, start, reason, reason, reason))

    def admit(self, issue: Issue, *, adopt_ready: bool = False) -> str:
        """Admit, adopt, refresh, or readmit work. Keyed work resolves its stored record first."""
        try:
            with self._cursor() as cur:
                return self._admit(cur, issue, adopt_ready=adopt_ready)
        except ReplacementRefused as refused:
            self._count_intake_refusal(refused.reason)
            raise

    def count_contract_refusals(self, counts: Mapping[AdmissionReason, int], *, now: datetime) -> None:
        """Count refusals in the sweep-day ledger, including issues that never had a ready row."""
        if not counts:
            return
        day = self.calendar.day(now)
        start, _ = self.calendar.bounds(day)
        self._execute("""
            INSERT INTO praxis.sweep_day(day,day_start,status,written_at,intake_contract_refusals)
            VALUES (%s,%s,'open',now(),%s)
            ON CONFLICT(day) DO UPDATE SET intake_contract_refusals=(
                SELECT jsonb_object_agg(reason, total) FROM (
                    SELECT reason, sum(n::int) AS total FROM (
                        SELECT * FROM jsonb_each_text(praxis.sweep_day.intake_contract_refusals)
                        UNION ALL SELECT * FROM jsonb_each_text(EXCLUDED.intake_contract_refusals)
                    ) AS counts(reason,n) GROUP BY reason
                ) AS totals
            )
            """, (day, start, Json(dict(counts))))

    def _admit(self, cur: RealDictCursor, issue: Issue, *, adopt_ready: bool = False) -> str:
        replacement = issue.replacement
        issue, specification = self._admission_item(issue)
        cur.execute("""
            INSERT INTO praxis.issue_ledger AS l
              (repo,issue,stage,lane,owner,reason,since,updated_at,engine,specification,priority,history,
               replacement)
            VALUES (%s,%s,'ready',%s,%s,'admitted',now(),now(),%s,%s,%s,
                    jsonb_build_array(jsonb_build_object('stage','ready','at',now())),%s)
            ON CONFLICT (repo,issue) DO UPDATE SET
              engine=EXCLUDED.engine, owner=EXCLUDED.owner, lane=EXCLUDED.lane,
              replacement=EXCLUDED.replacement,
              stage=CASE WHEN l.history->-1->>'from'='needs_fix'
                AND l.stage=%s THEN 'needs_fix' ELSE 'ready' END,
              specification=CASE WHEN l.replacement IS NULL
                THEN EXCLUDED.specification ELSE l.specification END,
              priority=CASE WHEN l.replacement IS NULL
                THEN EXCLUDED.priority ELSE l.priority END, updated_at=now(),
              reason=CASE WHEN l.stage='needs_fix' THEN 'readmitted after relabel'
                WHEN l.stage<>%s THEN l.reason
                ELSE coalesce(l.history->-1->>'held_reason','admitted again') END,
              since=CASE WHEN l.stage IN (%s,'needs_fix') THEN now() ELSE l.since END,
              head_sha=CASE WHEN l.stage='needs_fix' THEN '' ELSE l.head_sha END,
              reviewed_sha=CASE WHEN l.stage='needs_fix' THEN '' ELSE l.reviewed_sha END,
              receipt=CASE WHEN l.stage='needs_fix' THEN '{}'::jsonb ELSE l.receipt END,
              pull=CASE WHEN l.stage='needs_fix' THEN NULL ELSE l.pull END,
              chain_error=CASE WHEN l.stage='needs_fix' THEN false ELSE l.chain_error END,
              history=l.history || jsonb_build_array(jsonb_build_object(
                'stage',CASE WHEN l.history->-1->>'from'='needs_fix'
                  AND l.stage=%s THEN 'readmitted' ELSE 'ready' END,
                'at',now(),'reason',CASE WHEN l.stage='needs_fix' THEN 'readmitted after relabel'
                  WHEN l.engine='' THEN 'adopted legacy ready issue' WHEN l.stage=%s
                  THEN 'admitted again' ELSE 'specification refreshed' END)
                || CASE WHEN l.stage='needs_fix' THEN '{"relabelled":true}'::jsonb ELSE '{}'::jsonb END)
            WHERE l.holder='' AND l.lease_until IS NULL
              AND (l.replacement IS NULL OR l.replacement=EXCLUDED.replacement)
              AND (
                l.stage='ready' AND l.replacement IS NULL AND (
                  %s AND l.engine='' AND l.owner='sweep'
                  OR l.engine=%s
                     AND (l.specification IS DISTINCT FROM EXCLUDED.specification
                          OR EXCLUDED.replacement IS NOT NULL))
                OR l.stage=%s AND l.engine=%s
                OR l.stage='needs_fix' AND l.engine=%s AND l.history->-1->>'reason_code'=ANY(%s)
                  AND l.stop_unlabelled=l.history->-1->>'at')
            RETURNING (xmax=0) AS inserted, history->-1->>'reason' AS reason
            """, (issue.repo, issue.issue, ENGINE, ENGINE, ENGINE, specification,
                  issue.priority, replacement, WITHDRAWN, WITHDRAWN, WITHDRAWN, WITHDRAWN, WITHDRAWN,
                  adopt_ready, ENGINE, WITHDRAWN, ENGINE, ENGINE, list(RELABEL_STOPS)))
        row = cur.fetchone()
        if row is None:
            if replacement is not None:
                cur.execute("SELECT replacement FROM praxis.issue_ledger WHERE repo=%s AND issue=%s",
                            (issue.repo, issue.issue))
                existing = cur.fetchone()
                if existing is None or existing["replacement"] != replacement:
                    raise ReplacementRefused("record_mismatch")
            return ""
        if row["inserted"]:
            return "admitted"
        return {"specification refreshed": "refreshed", "admitted again": "readmitted",
                "readmitted after relabel": "readmitted"}.get(row["reason"], "adopted")

    def withdraw(self, refused: dict[tuple[str, int], str], *, environment: str,
                 now: datetime, before: datetime | None = None) -> int:
        """Withdraw refused ready/retryable rows; return the count. `_classified` uses requeue's
        clock and eligibility; `_rewrite` guards newer failures. No retry spent; admission restores
        the prior stage and held reason. Parked/jobs/backoff/current-day failures stay needs_fix."""
        if not refused:
            return 0
        if any(not _nonempty_str(why) for why in refused.values()):
            raise ValueError("withdraw requires a reason for each item")
        keys = list(refused)
        before = before or self.calendar.bounds(self.calendar.day(now))[0]
        rows = ([k[0] for k in keys], [k[1] for k in keys], [refused[k] for k in keys])
        ready = self._execute("""
            UPDATE praxis.issue_ledger AS l SET stage=%s,reason='withdrawn: '||r.why,updated_at=now(),
              since=now(),history=l.history || jsonb_build_array(jsonb_build_object(
                'stage',%s,'at',now(),'reason','withdrawn: '||r.why,'from','ready') || """ + CODED.format(
                why="r.why") + """)
            FROM unnest(%s::text[], %s::int[], %s::text[]) AS r(repo,issue,why)
            WHERE l.repo=r.repo AND l.issue=r.issue AND l.engine=%s AND l.stage='ready'
              AND l.holder='' AND l.lease_until IS NULL
            RETURNING l.issue""", (WITHDRAWN, WITHDRAWN, *rows, ENGINE))
        failed = self._rewrite("""SET stage='""" + WITHDRAWN + """',reason='withdrawn: '||s.why,
              updated_at=now(),since=now(),history=l.history || jsonb_build_array(jsonb_build_object(
                'stage','""" + WITHDRAWN + """','at',now(),'reason','withdrawn: '||s.why,'from','needs_fix',
                'held_reason',s.was) || """ + CODED.format(why="s.why") + """)""",
            [(r, refused[(r["repo"], r["issue"])]) for r, then, _, hold in
             self._classified(keys, before, environment, now)
             if not hold and requeue_bucket(then) == "requeue"],
            before)
        # A withdrawn row refused again for another reason records it: its notice is about the issue
        # as it now reads. The stage it left and the failure it held are kept for `admit`.
        again = self._execute("""
            UPDATE praxis.issue_ledger AS l SET reason='withdrawn: '||r.why,updated_at=now(),
              history=l.history || jsonb_build_array((l.history->-1) - 'reason_code' || jsonb_build_object(
                'at',now(),'reason','withdrawn: '||r.why) || """ + CODED.format(why="r.why") + """)
            FROM unnest(%s::text[], %s::int[], %s::text[]) AS r(repo,issue,why)
            WHERE l.repo=r.repo AND l.issue=r.issue AND l.engine=%s AND l.stage=%s
              AND l.reason<>'withdrawn: '||r.why AND l.holder='' AND l.lease_until IS NULL
            RETURNING l.issue""", (*rows, ENGINE, WITHDRAWN))
        # A ready issue intake never admitted rests withdrawn too, so every ready issue it does not
        # claim has its reason on the ledger. Else an issue with no checks is refused every pass,
        # counted and never named, so nothing says why it sits unclaimed.
        new = self._execute("""
            INSERT INTO praxis.issue_ledger
              (repo,issue,stage,lane,owner,reason,since,updated_at,engine,history)
            SELECT r.repo,r.issue,%s,%s,%s,'withdrawn: '||r.why,now(),now(),%s,jsonb_build_array(
              jsonb_build_object('stage',%s,'at',now(),'reason','withdrawn: '||r.why,'from','intake') || """
            + CODED.format(why="r.why") + """)
            FROM unnest(%s::text[], %s::int[], %s::text[]) AS r(repo,issue,why)
            ON CONFLICT (repo,issue) DO NOTHING RETURNING issue""",
            (WITHDRAWN, ENGINE, ENGINE, ENGINE, WITHDRAWN, *rows))
        return len(ready) + len(failed) + len(again) + len(new)

    def stops(self, tracker_key: str) -> list[dict[str, Any]]:
        """Recent, unleased stops (`ANNOUNCED`, on an `ANNOUNCED_ROW`) whose comment is still due for
        the latest marker. A park written before parks were announced has no notice, so the first
        pass after a deploy announces it too while it is inside STOP_NOTICE_WINDOW."""
        return self._execute("""
            SELECT repo,issue,stage,reason,history->-1->>'reason_code' AS code,
              history->-1->>'at' AS marker,history FROM praxis.issue_ledger
            WHERE engine=%s AND repo=%s AND stage IN ('needs_fix',%s) AND holder='' AND lease_until IS NULL
              AND history->-1->>'stage'=stage AND history->-1->>'reason_code'=ANY(%s)
              AND """ + ANNOUNCED_ROW + """
              AND updated_at>=now()-%s AND stop_notice IS DISTINCT FROM history->-1->>'at'
            ORDER BY repo,issue""", (ENGINE, tracker_key, WITHDRAWN, list(ANNOUNCED), STOP_NOTICE_WINDOW))

    def follow_ups(self, limit: int = 100) -> list[dict[str, Any]]:
        """Recent, unleased settled pull requests whose GitHub follow-up (`run.follow_up`) is still
        due for their latest entry: a landed item's earlier open drafts to close, or a `tracker_closed`
        row's open pull request to comment on. `noticed` marks one done, so a failed one is retried
        by the next pass, within STOP_NOTICE_WINDOW."""
        return self._execute("""
            SELECT repo,issue,stage,reason,pull,receipt,history->-1->>'at' AS marker
            FROM praxis.issue_ledger
            WHERE engine=%s AND holder='' AND lease_until IS NULL AND pull IS NOT NULL
              AND history->-1->>'stage'=stage
              AND (stage='landed' OR stage=%s AND history->-1->>'reason_code'=%s)
              AND updated_at>=now()-%s AND stop_notice IS DISTINCT FROM history->-1->>'at'
            ORDER BY updated_at LIMIT %s""", (ENGINE, WITHDRAWN, TRACKER_CLOSED, STOP_NOTICE_WINDOW, limit))

    def noticed(self, repo: str, issue: int, marker: str, *, unlabelled: bool = False) -> None:
        """Acknowledge this stop's comment and label removal, or a settled pull request's follow-up
        (`follow_ups`), unless a newer entry replaced it."""
        columns = {"stop_notice": marker}
        if unlabelled:
            columns.update(stop_unlabelled=marker)
        self._execute("UPDATE praxis.issue_ledger SET " + ",".join(c + "=%s" for c in columns) + """
            WHERE repo=%s AND issue=%s AND engine=%s AND history->-1->>'at'=%s""",
                      (*columns.values(), repo, issue, ENGINE, marker))

    def adopt_frozen(self, issue: Issue, *, note: str) -> str | None:
        """Adopt an old-engine row frozen at any non-terminal stage into ``ready``.

        The old engine is off, so its rows outside ``ready`` can never move again. The caller
        decides the issue is admissible (open, prepared, unblocked); this moves only a row no
        engine of this package owns, that no live lease holds and that is not ``done``. The
        history records ``note`` and the stage the row left. Returns that stage, or None.
        """
        if not note.strip():
            raise ValueError("adoption requires a note")
        replacement = issue.replacement
        try:
            issue, specification = self._admission_item(issue)
        except ReplacementRefused as refused:
            self._count_intake_refusal(refused.reason)
            raise
        rows = self._execute("""
            UPDATE praxis.issue_ledger AS l SET
              stage='ready',engine=%s,owner=%s,lane=%s,specification=%s,priority=%s,replacement=%s,reason=%s,
              since=now(),updated_at=now(),holder='',lease_until=NULL,claim_token='',
              chain_error=false,done_at=NULL,head_sha='',reviewed_sha='',receipt='{}'::jsonb,
              history=l.history || jsonb_build_array(jsonb_build_object(
                'stage','ready','at',now(),'reason',%s,'previous_stage',old.stage))
            FROM (SELECT repo,issue,stage FROM praxis.issue_ledger
                  WHERE repo=%s AND issue=%s FOR UPDATE) AS old
            WHERE l.repo=old.repo AND l.issue=old.issue
              AND l.engine='' AND l.stage NOT IN ('ready','done') AND l.holder<>%s
              AND l.replacement IS NULL
              AND (l.lease_until IS NULL OR l.lease_until<=now())
            RETURNING old.stage
            """, (ENGINE, ENGINE, ENGINE, specification, issue.priority, replacement, note, note,
                  issue.repo, issue.issue, ENGINE))
        return str(rows[0]["stage"]) if rows else None

    def preview(self, limit: int = 3) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        return self._execute("""
            SELECT repo,issue,specification FROM praxis.issue_ledger
            WHERE engine=%s AND stage='ready' AND holder='' AND lease_until IS NULL
            ORDER BY priority,since,repo,issue LIMIT %s""", (ENGINE, limit))

    def canary_candidates(self, tracker_key: str, *, complexities: list[object], visibilities: list[object],
                          declined: list[str], limit: int) -> list[dict[str, object]]:
        """List ready, unleased items with files that match the canary lane's filters."""
        return self._execute(f"""SELECT repo, issue FROM praxis.issue_ledger
          WHERE engine=%s AND stage='ready' AND holder='' AND lease_until IS NULL AND repo=%s
            AND jsonb_array_length(coalesce(specification->'files','[]'::jsonb))>0
            AND {lane_takes('%s', '%s', '%s::text[]')}
          ORDER BY priority,since,repo,issue LIMIT %s""",
                             (ENGINE, tracker_key, complexities, visibilities, declined, declined, limit))

    def undraftable(self, issue: Issue, drafters: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
        """The specification `issue` would be admitted with, when no configured drafter may ever draft
        it (`no_drafter` over `drafters`, the rows `run.drafting_rows` gives), else None. Its
        visibility is the row's current publication verdict for this exact
        specification; with none yet, the item counts as undraftable only when no drafter may take it
        at either visibility, since the verdict still to come may be either. Fail closed: with no
        drafter configured, nothing may draft it. A keyed replacement is judged as its stored record."""
        if not drafting_rows(drafters):
            raise ValueError("invalid drafters")
        try:
            issue, specification = self._admission_item(issue)
        except ReplacementRefused as refused:
            self._count_intake_refusal(refused.reason)
            raise
        rows = self._execute("""
            SELECT bool_and(""" + no_drafter("%s::jsonb", visibility="v.visibility") + """)
              AS stranded
            FROM (SELECT %s::jsonb AS specification, (SELECT publication FROM praxis.issue_ledger
                  WHERE repo=%s AND issue=%s) AS publication) c,
              unnest(CASE WHEN """ + _PUBLICATION_CURRENT + """ THEN ARRAY[""" + VISIBILITY + """]
                ELSE ARRAY['public','private'] END) AS v(visibility)""",
            (json.dumps([{k: list(v) for k, v in row.items()} for row in drafters]), specification,
             issue.repo, issue.issue))
        return cast(dict[str, Any], specification.adapted) if rows[0]["stranded"] else None

    def publish(self, decide: Callable[[dict[str, Any]], tuple[str, str]], limit: int = 500) -> int:
        """Decide visibility for unleased ready items and agent jobs whose current specification
        has no verdict, recording it with its reason and the digest of the exact specification decided.
        A verdict is written only while the row still holds that specification, so a text changed
        after the decision never carries it (fail closed). Returns rows decided."""
        if not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000")
        rows = self._execute("""
            SELECT repo,issue,specification,md5(specification::text) AS digest FROM praxis.issue_ledger
            WHERE engine=%s AND """ + _PUBLICATION_CANDIDATE + """ AND holder='' AND lease_until IS NULL
              AND """ + _PUBLICATION_DIGEST + """ IS DISTINCT FROM md5(specification::text)
            ORDER BY priority,since,repo,issue LIMIT %s""", (ENGINE, limit))
        written = 0
        for row in rows:
            try:
                visibility, why = decide(row["specification"])
            except Exception as exc:  # noqa: BLE001 - a check that cannot run is private, never public.
                visibility, why = "private", f"private: publication check could not run: {type(exc).__name__}"
            if visibility not in ("public", "private") or not _nonempty_str(why):
                visibility, why = "private", "private: publication check returned no verdict"
            written += len(self._execute("""
                UPDATE praxis.issue_ledger SET publication=jsonb_build_object(
                  'visibility',%s,'reason',%s,'digest',%s,'at',now())
                WHERE repo=%s AND issue=%s AND engine=%s AND """ + _PUBLICATION_CANDIDATE + """ AND holder=''
                  AND lease_until IS NULL AND md5(specification::text)=%s RETURNING issue""",
                (visibility, why, row["digest"], row["repo"], row["issue"], ENGINE, row["digest"])))
        return written

    def get(self, repo: str, issue: int) -> dict[str, Any]:
        rows = self._execute("SELECT * FROM praxis.issue_ledger WHERE repo=%s AND issue=%s", (repo, issue))
        if not rows:
            raise KeyError((repo, issue))
        return rows[0]

    def recorded_reason(self, repo: str, issue: int) -> str | None:
        """Read the item's current reason, if the item exists."""
        rows = self._execute("SELECT reason FROM praxis.issue_ledger WHERE repo=%s AND issue=%s",
                             (repo, issue))
        return str(rows[0]["reason"]) if rows else None

    def record_evidence(self, repo: str, issue: int, report: Mapping[str, object]) -> None:
        """Append a host qualification report to the item's history, independent of metric refreshes."""
        self._execute("""UPDATE praxis.issue_ledger SET history=history||jsonb_build_array(
            jsonb_build_object('event','host_qualification','at',now(),'reason','host qualification',
                               'evidence',%s::jsonb))
            WHERE repo=%s AND issue=%s AND engine=%s""",
                      (Json(dict(report)), repo, issue, ENGINE))

    def claim(self, lease_seconds: int, *,
              complexities: tuple[str, ...] = ("low", "mid", "high"), lane: str = "codex",
              visibilities: tuple[str, ...] = ("public", "private"), item: str | None = None,
              declined: tuple[str, ...] = (), jobs: tuple[str, ...] = (),
              adopt_reviewers: dict[str, list[str]] | None = None,
              adopt_review_free: tuple[str, ...] = (),
              author_families: tuple[str, ...] = (),
              others: tuple[Mapping[str, Any], ...] = (), retry_own: bool = False,
              before: tuple[Mapping[str, Any], ...] = (),
              passed: Mapping[str, str] | None = None, tracker_key: str | None = None,
              worker: str | None = None,
              open_reviewers: tuple[Mapping[str, Any], ...] | None = None) -> Claim | None:
        """Lease the first ready item this lane may draft. A lane that declines marks claims only an
        item whose specification lists its marks and names none of them: an item admitted before
        marking says nothing about itself, so it waits for intake to refresh it (fail closed).

        A ready item whose last counted failure this lane drafted (`LAST_DRAFTER`) is left for
        another model. `others` are the static drafting rows (`DRAFTING_ROW`) of every other drafter
        the configuration names. With `retry_own`, this lane also takes such an item when none of
        them may ever draft it (`no_drafter`: its complexity, visibility and marks), so an item only
        this lane may draft is retried here, once (`ATTEMPTS`), instead of waiting for a model that
        does not exist. An alternate that is only gated or busy now still may draft it, so the item
        waits.

        The drafting chain: `before` are the static rows of the lanes ahead of this one in the
        configured drafting order that may take work now. The lane takes a ready item only when none
        of them may draft it (`no_drafter`) or the one that may drafted its last counted failure, so
        each item goes to the first lane in the order that can take it, and on to the next when that
        one declines it (its complexity, visibility or marks: 2026-12-22, a red-line mid item and an
        over-the-cap one sat ready for 100 minutes), failed it, or cannot run (the caller leaves such
        a lane out of `before` and names why in `passed`, recorded on the claim's history entry).

        A lane given `jobs` (an agent lane) first takes an item stopped for an agent (a needs_fix whose
        reason leads with `TO_AGENT`) at one of those complexities, under the same visibility, mark and
        hold filters, as an agent job whose brief is that reason (`Claim.job`). `complexities` bounds
        only the ready items it drafts: an agent job pushes no draft, so it is not one.

        `Claim.job` is the branch the pick matched, never a reading of the reason text: the only
        needs_fix rows the pick admits are `agent_job` rows, so a ready row is never a job, whatever
        reason a requeue left on it.

        With `tracker_key` (`issue_spec.tracker_key` of the configured tracker), only that tracker's
        rows are claimed, ready and agent job alike: a row admitted under a former tracker stays as
        history and is never drafted. An adopted pull request is keyed by its own repository, so it
        is not filtered.

        `open_reviewers` are the rows (`run.reviewing_rows`, named by family) of the reviewers that may
        run now. A ready item that keeps a pushed draft for its review (`Claim.review_retry`) is claimed
        only when one of another family than the draft takes the item (`no_drafter`, the same rule on
        visibility and marks): with none there is nothing to do for it, so it waits unclaimed and the
        lane takes the next item.

        The claim records the process holding it (`claimed_by`: `worker`, by default this process's
        `process.process_identity`), so a claim whose process is gone is released at once
        (`release_orphans`), never left holding its files until its lease expires."""
        if type(lease_seconds) is not int or not 1 <= lease_seconds <= 86400:
            raise ValueError("invalid lease duration")
        if not (complexities or jobs) or not {*complexities, *jobs} <= set(COMPLEXITIES):
            raise ValueError("invalid complexity filter")
        if not visibilities or not set(visibilities) <= {"public", "private"}:
            raise ValueError("invalid visibility filter")
        if not marks(declined):
            raise ValueError("invalid declined marks")
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,63}", lane):
            raise ValueError("invalid lane name")
        if not all(drafting_rows(found) for found in (others, before, open_reviewers or ())):
            raise ValueError("invalid alternate drafters or reviewers")
        rows, ahead = (json.dumps([dict(a) for a in found]) for found in (others, before))
        token = str(uuid4())
        adopting = adopt_reviewers is not None

        def own(listed: tuple[str, ...]) -> tuple[list[str], ...]:
            """This lane's `lane_takes` parameters with `listed` complexities."""
            return list(listed), list(visibilities), list(declined), list(declined)

        sql = ("""
            WITH claimed AS (UPDATE praxis.issue_ledger SET stage='claimed',holder=%s,claim_token=%s,
              claimed_by=%s,lease_until=now()+%s*interval '1 second',updated_at=now(),done_at=NULL,
              history=history || jsonb_build_array(jsonb_build_object('stage','claimed','at',now(),
                'visibility',""" + VISIBILITY + """,'visibility_reason',""" + VISIBILITY_REASON + """)
                || CASE WHEN %s::jsonb IS NULL THEN '{}'::jsonb
                   ELSE jsonb_build_object('passed',%s::jsonb) END)
            FROM (SELECT repo AS pick_repo,issue AS pick_issue,
                CASE WHEN stage='needs_fix' THEN reason ELSE '' END AS pick_job FROM praxis.issue_ledger c
              WHERE engine=%s AND """ + UNLEASED + """
                AND (stage='ready' AND """ + MAY_RETRY + """
                       AND """ + lane_takes("%s::text[]", "%s::text[]", "%s::text[]") + """
                       AND """ + NONE_AHEAD + """
                     OR """ + agent_job("%s::text[]", "%s::text[]", "%s::text[]") + """)
                AND CASE WHEN %s THEN specification->'adopt'->>'author_family'=ANY(%s)
                  AND (specification->>'complexity'=ANY(%s)
                  OR specification->'adopt'->>'author_family' <> ANY(
                  ARRAY(SELECT jsonb_array_elements_text(coalesce(
                    %s::jsonb->(""" + VISIBILITY + """), '[]'::jsonb)))))
                  ELSE NOT specification ? 'adopt' END
                AND """ + REVIEWER_OPEN + """
                AND """ + REPO_OPEN + """
                AND """ + PINNED + """
                AND """ + OF_TRACKER + """
                AND """ + FILES_FREE + """
              ORDER BY stage='needs_fix' DESC,priority,since,repo,issue FOR UPDATE SKIP LOCKED LIMIT 1) p
            WHERE (repo,issue)=(pick_repo,pick_issue)
            RETURNING repo,issue,specification,""" + VISIBILITY + """ AS visibility,
              """ + FAILURES + """ AS failures,pick_job AS job,""" + REJECTED + """ AS rejected,
              """ + REVIEW_FAILURES + """ AS review_failures,""" + RUNNER_FAULTS + """ AS runner_faults,
              """ + REVIEW_RETRY + """ AS review_retry),
            recorded AS (
              INSERT INTO praxis.runs
                (run_id,key,kind,name,lane,repo,issue,doing,started_at,last_seen,source,updated_at)
              SELECT %s,repo||'#'||issue,'issue','Issue #'||issue,%s,repo,issue,'claimed',now(),now(),%s,now()
              FROM claimed RETURNING run_id)
            SELECT claimed.* FROM claimed CROSS JOIN recorded""")
        recorded = Json(dict(passed)) if passed else None
        reviewing = None if open_reviewers is None else json.dumps([dict(r) for r in open_reviewers])
        holding = process_identity() if worker is None else worker
        params = (ENGINE, token, holding, lease_seconds, recorded, recorded, ENGINE, adopting, *COUNTED,
             lane, retry_own, rows,
             *own(complexities), ahead, *COUNTED, *own(jobs), adopting, list(author_families),
             list(adopt_review_free), Json(adopt_reviewers), reviewing, reviewing,
             BACKOFF_CODE, ROUTE_HELD, item, item, tracker_key, tracker_key,
             *COUNTED, SETUP_FAILURE, token, lane, "praxis-" + lane)
        with self._cursor() as cur:
            cur.execute(CLAIM_LOCK, (CLAIM_LOCK_KEY,))
            cur.execute(sql, params)
            rows = [dict(r) for r in cur.fetchall()]
        return Claim(rows[0]["repo"], rows[0]["issue"], token, rows[0]["specification"],
                     rows[0]["visibility"], tuple(str(r) for r in rows[0]["failures"]),
                     rows[0]["job"], tuple(rows[0]["rejected"]),
                     tuple(rows[0]["review_failures"]),
                     tuple(str(r) for r in rows[0]["runner_faults"]),
                     rows[0]["review_retry"] if _is_dict(rows[0]["review_retry"]) else None) if rows else None

    def unclaimable_reasons(self, *, lane: str, rows: tuple[Mapping[str, Any], ...],
                            others: tuple[Mapping[str, Any], ...] = (), retry_own: bool = False,
                            before: tuple[Mapping[str, Any], ...] = (), item: str | None = None,
                            tracker_key: str | None = None,
                            open_reviewers: tuple[Mapping[str, Any], ...] | None = None) -> dict[str, int]:
        """Read only: every unleased ready row counted by the first claim rule (`UNCLAIMABLE`) that
        keeps lane `lane` from claiming it, with `rows` the drafting rows it claims ready items with
        (`run.drafting_rows`: each one `claim`'s `lane_takes` filter) and the other arguments as
        `claim`'s. One statement over the claim's own fragments, so the account cannot drift from it."""
        if not all(drafting_rows(found) for found in (rows, others, before, open_reviewers or ())):
            raise ValueError("invalid drafting or reviewing rows")
        own, alternates, ahead = (json.dumps([dict(r) for r in found]) for found in (rows, others, before))
        reviewing = None if open_reviewers is None else json.dumps([dict(r) for r in open_reviewers])
        values: dict[str, tuple[object, ...]] = {
            "other_tracker": (tracker_key, tracker_key), "other_item": (item, item),
            "adopted_pull_request": (), "lane_declines": (own,),
            "waits_for_other_drafter": (False, *COUNTED, lane, retry_own, alternates),
            "lane_ahead_may_draft": (ahead, *COUNTED), "repo_hold": (BACKOFF_CODE, ROUTE_HELD),
            "files_in_flight": (), "review_retry_waiting": (reviewing, reviewing)}
        sql = ("SELECT CASE " + " ".join(f"WHEN {rule} THEN '{why}'" for why, rule in UNCLAIMABLE)
               + " ELSE 'claimable' END AS why, count(*) AS n FROM praxis.issue_ledger c"
               " WHERE engine=%s AND stage='ready' AND " + UNLEASED + " GROUP BY 1 ORDER BY 1")
        params = (*(p for why, _ in UNCLAIMABLE for p in values[why]), ENGINE)
        with self._cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute(sql, params)
            return {str(r["why"]): int(r["n"]) for r in cur.fetchall()}

    def record_unclaimable(self, now: datetime, lane: str,
                           reasons: Mapping[str, Mapping[str, int]] | None) -> bool:
        """Keep lane `lane`'s latest idle-pass account (`unclaimable_reasons` by drafter) beside the day's
        selection, or drop it after a pass that claimed (`reasons` None); whether the counts differ
        from the ones kept, so a pass logs its account only when it changed."""
        day = self.calendar.day(now)
        start, _ = self.calendar.bounds(day)
        entry = None if reasons is None else Json({"at": now.isoformat(),
                                                    "reasons": {k: dict(v) for k, v in reasons.items()}})
        with self._cursor() as cur:
            cur.execute("""INSERT INTO praxis.sweep_day(day,day_start,status,written_at,budget_metrics)
                VALUES (%s,%s,'open',now(),'{}'::jsonb) ON CONFLICT(day) DO NOTHING""", (day, start))
            cur.execute("""SELECT budget_metrics->'unclaimable'->%s->'reasons' AS kept
                FROM praxis.sweep_day WHERE day=%s FOR UPDATE""", (lane, day))
            row = cur.fetchone()
            kept: object = row["kept"] if row else None
            cur.execute("""UPDATE praxis.sweep_day SET budget_metrics=jsonb_set(
                budget_metrics,'{unclaimable}',
                CASE WHEN %s::jsonb IS NULL THEN coalesce(budget_metrics->'unclaimable','{}'::jsonb) - %s
                ELSE coalesce(budget_metrics->'unclaimable','{}'::jsonb)
                  || jsonb_build_object(%s::text,%s::jsonb) END) WHERE day=%s""",
                        (entry, lane, lane, entry, day))
        return reasons is not None and kept != {k: dict(v) for k, v in reasons.items()}

    def retire(self, claim: Claim, reason_code: ClaimRefusal, why: str) -> None:
        """Rest a claimed item no lane may draft now (`run.Admission`) as withdrawn, with its reason
        code: never drafted and never a failure, like `withdraw`. `admit` returns it to where it was
        claimed from once intake admits the issue again, an agent job (`Claim.job`) to needs_fix with
        its `TO_AGENT` reason."""
        if not why.strip():
            raise ValueError("retire requires a reason")
        reason = f"withdrawn: {reason_code}: {why}"
        left = "needs_fix" if claim.job else "ready"
        rows = self._execute("""
            WITH retired AS (UPDATE praxis.issue_ledger SET stage=%s,reason=%s,holder='',claim_token='',
              lease_until=NULL,updated_at=now(),since=now(),history=history || jsonb_build_array(
                jsonb_build_object('stage',%s,'at',now(),'reason',%s,'reason_code',%s,'from',%s,
                  'run',claim_token)
                || CASE WHEN %s THEN jsonb_build_object('held_reason',%s::text) ELSE '{}'::jsonb END)
            WHERE repo=%s AND issue=%s AND engine=%s AND claim_token=%s AND holder=%s
              AND lease_until>now() AND stage='claimed'
            RETURNING issue), """ + RUN_ENDS.format(outcome="%s") + """
            SELECT issue FROM retired""", (WITHDRAWN, reason, WITHDRAWN, reason, reason_code, left,
                                           bool(claim.job), claim.job, claim.repo, claim.issue, ENGINE,
                                           claim.token, ENGINE, WITHDRAWN, reason, claim.token))
        if not rows:
            raise LostLease("claim lost, expired, or already past drafting")

    def orphaned_claims(self, alive: Callable[[str], bool | None] = identity_alive) -> list[dict[str, Any]]:
        """Read only: each live claim whose holding process (`claimed_by`) `alive` finds gone. A
        claim recorded with no holder, or one on another machine, is never judged gone."""
        rows = self._execute("""
            SELECT repo,issue,stage,claim_token,claimed_by FROM praxis.issue_ledger
            WHERE engine=%s AND holder=%s AND claim_token<>'' AND claimed_by<>'' AND stage=ANY(%s)
              AND lease_until>now() ORDER BY repo,issue""", (ENGINE, ENGINE, list(ACTIVE)))
        return [row for row in rows if alive(str(row["claimed_by"])) is False]

    def release_orphans(self, alive: Callable[[str], bool | None] = identity_alive) -> list[str]:
        """Release every claim whose holding process is gone (`orphaned_claims`: a worker stopped
        or killed mid-item, as a restart that did not drain left seven on 2026-12-24), at once
        rather than at lease expiry, when it would park for a person and meanwhile hold its files.
        Each goes back where it was claimed from, as a runner fault (`RUNNER_FAILED`, never counted
        against the item or its drafter), its history naming why and which process held it; an
        agent job to needs_fix with its own instruction. A reviewed draft whose landing had already
        recorded its intent may have opened a pull request: it parks as an uncertain landing
        (`reconcile`) keeping its claim token, as lease expiry (`recover`) does, because
        `resolve_landings` settles by branch only a receipt whose run is that token. The spend hold
        is dropped.
        Returns each released item as `<repo>#<issue> <stage>`."""
        released: list[str] = []
        for row in self.orphaned_claims(alive):
            stage = str(row["stage"])
            gone = (f"{RUNNER_FAILED}{stage}: worker gone: the process holding the claim stopped "
                    "before the item finished; released uncounted")
            landing = f"worker gone mid-landing{LANDING_UNCERTAIN}"
            rows = self._execute("""
                WITH released AS (UPDATE praxis.issue_ledger l SET
                  stage=CASE WHEN o.landing OR o.job THEN 'needs_fix' ELSE 'ready' END,
                  reason=CASE WHEN o.landing THEN %s WHEN o.job THEN l.reason ELSE %s END,
                  holder='',claim_token=CASE WHEN o.landing THEN l.claim_token ELSE '' END,
                  lease_until=NULL,hold_usd=0,updated_at=now(),since=now(),
                  done_at=CASE WHEN o.landing OR o.job THEN now() END,
                  history=l.history || jsonb_build_array(jsonb_build_object(
                    'stage',CASE WHEN o.landing OR o.job THEN 'needs_fix' ELSE 'ready' END,
                    'at',now(),'reason',CASE WHEN o.landing THEN %s ELSE %s END,'run',l.claim_token,
                    'worker',l.claimed_by,'from',l.stage)
                    || CASE WHEN o.landing THEN jsonb_build_object('reason_code','reconcile')
                       ELSE '{}'::jsonb END)
                FROM (SELECT repo,issue,claim_token AS token,
                    stage='reviewed' AND receipt ? 'branch' AND NOT receipt ? 'pull'
                      AND receipt->>'run'=claim_token AS landing,
                    starts_with(reason,%s) AS job
                  FROM praxis.issue_ledger WHERE repo=%s AND issue=%s) o
                WHERE l.repo=o.repo AND l.issue=o.issue AND l.engine=%s AND l.holder=%s
                  AND l.claim_token=%s AND l.claimed_by=%s AND l.stage=%s AND l.lease_until>now()
                RETURNING o.token,l.stage), observed AS (
                  UPDATE praxis.runs SET outcome='released',reason=%s,updated_at=now(),
                    ended_at=coalesce(ended_at,now())
                  WHERE run_id IN (SELECT token FROM released) RETURNING run_id)
                SELECT stage FROM released""",
                (landing, gone, landing, gone, TO_AGENT, row["repo"], row["issue"], ENGINE, ENGINE,
                 row["claim_token"], row["claimed_by"], stage, gone))
            if rows:
                released.append(f"{row['repo']}#{row['issue']} {stage}")
        return released

    def leased_tokens(self) -> frozenset[str]:
        """Live worktree tokens across engines: the claim pick's `UNLEASED` test, negated."""
        return frozenset(str(row["claim_token"]) for row in self._execute(
            "SELECT claim_token FROM praxis.issue_ledger WHERE claim_token<>'' AND NOT (" + UNLEASED + ")"))

    def claimable_rows(self, tracker_key: str | None) -> list[dict[str, Any]]:
        """Read-only listing of unleased ready/needs_fix rows for `host.unclaimable`, each with whether
        it is another tracker's (`OF_TRACKER`, the claim's own rule)."""
        with self._cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute("""
                SELECT repo,issue,stage,coalesce(nullif(specification->>'target_repo',''),repo) AS target,
                  specification ? 'adopt' AS adopted,NOT """ + OF_TRACKER + """ AS other_tracker
                FROM praxis.issue_ledger WHERE engine=%s AND stage IN ('ready','needs_fix')
                  AND """ + UNLEASED + " ORDER BY repo,issue", (tracker_key, tracker_key, ENGINE))
            return [dict(row) for row in cur.fetchall()]

    def stopped_rows(self) -> list[dict[str, Any]]:
        """Read-only listing of unleased stopped and withdrawn rows with their recorded code."""
        with self._cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute("""
                SELECT repo,issue,stage,reason,history->-1->>'reason_code' AS code,
                  coalesce(nullif(specification->>'target_repo',''),repo) AS target
                FROM praxis.issue_ledger WHERE engine=%s AND stage IN ('needs_fix',%s)
                  AND holder='' AND lease_until IS NULL ORDER BY repo,issue""", (ENGINE, WITHDRAWN))
            return [dict(row) for row in cur.fetchall()]

    def assert_owned(self, claim: Claim) -> None:
        rows = self._execute("""
            SELECT issue FROM praxis.issue_ledger WHERE repo=%s AND issue=%s AND engine=%s
            AND claim_token=%s AND holder=%s AND lease_until>now() AND stage=ANY(%s)
            """, (claim.repo, claim.issue, ENGINE, claim.token, ENGINE, list(ACTIVE)))
        if not rows:
            raise LostLease("claim lost or expired")

    def advance(self, claim: Claim, stage: str, *, head: str = "", reason: str = "",
                receipt: dict[str, Any] | None = None, chain_error: bool = False,
                evidence: dict[str, Any] | None = None, job_failure: bool = True,
                reason_code: ReasonCode | None = None) -> None:
        if not _is_advance_stage(stage):
            raise ValueError("invalid transition")
        if stage != "needs_fix" and not SHA.fullmatch(head):
            raise ValueError("exact head SHA required")
        if stage == "needs_fix":
            if not reason.strip():
                raise ValueError("needs_fix requires a reason")
            if claim.job and job_failure:
                reason = AGENT_JOB_FAILED + reason
            reason_code = reason_code or code(reason)
            if reason_code in COUNTED_ON_REPEAT:
                reason_code = repeat_code(reason_code, self._history(claim.repo, claim.issue, claim.token))
        if evidence and "gate_refusal" in evidence:
            # Typed at the write, so the daily count (`gate_refusals`) reads only a valid code.
            validated(GATE_REFUSAL, evidence["gate_refusal"])
        if evidence and "gate_reason_code" in evidence:
            validated(GATE_REASON_CODE, evidence["gate_reason_code"])
        previous = previous_stages(stage)
        terminal = stage in TERMINAL
        rows = self._execute("""
            WITH advanced AS (UPDATE praxis.issue_ledger SET
              stage=%s,reason=%s,chain_error=%s,updated_at=now(),
              head_sha=CASE WHEN %s='drafted' THEN %s ELSE head_sha END,
              reviewed_sha=CASE WHEN %s IN ('reviewed','found_done','refiled') THEN %s ELSE reviewed_sha END,
              receipt=CASE WHEN %s IN ('landed','found_done','refiled') THEN %s ELSE receipt END,
              holder=CASE WHEN %s THEN '' ELSE holder END,
              lease_until=CASE WHEN %s THEN NULL ELSE lease_until END,
              done_at=CASE WHEN %s THEN now() ELSE done_at END,
              history=history || jsonb_build_array(jsonb_build_object(
                'stage',%s,'at',now(),'reason',%s,'evidence',%s::jsonb,'run',claim_token)
                || CASE WHEN %s::text IS NULL THEN '{}'::jsonb
                        ELSE jsonb_build_object('reason_code',%s::text) END)
            WHERE repo=%s AND issue=%s AND engine=%s AND claim_token=%s AND holder=%s
              AND lease_until>now() AND stage=ANY(%s)
              AND (%s=ANY(ARRAY['drafted','needs_fix','found_done','refiled']) OR head_sha=%s)
              AND (%s<>'landed' OR reviewed_sha=%s)
            RETURNING claim_token), observed AS (
              UPDATE praxis.runs SET doing=%s,last_seen=now(),updated_at=now(),
                outcome=CASE WHEN %s THEN %s ELSE outcome END,
                ended_at=CASE WHEN %s THEN now() ELSE ended_at END,reason=%s
              WHERE run_id IN (SELECT claim_token FROM advanced) RETURNING run_id)
            SELECT claim_token FROM advanced
            """, (stage, reason, chain_error, stage, head, stage, head, stage, Json(receipt or {}),
                  terminal, terminal, terminal, stage, reason, Json(evidence or {}), reason_code, reason_code,
                  claim.repo, claim.issue, ENGINE,
                  claim.token, ENGINE, previous, stage, head, stage, head,
                  stage, terminal, stage, terminal, reason))
        if not rows:
            raise LostLease("claim lost, expired, or transition/head mismatch")

    def unclaim(self, claim: Claim, *, reason: str, evidence: dict[str, Any] | None = None,
                review_retry: dict[str, Any] | None = None) -> None:
        """Return a claim back where it was claimed from, from any active stage: the budget closed
        before any call was sent, or the runner itself failed (`process.runner_fault`, `reason` a
        `SETUP_FAILURE`, which history keeps for the runner-fault count, with its `evidence` if any,
        and the `review_retry` its next claim reads, `Claim.review_retry`). Not a failure, so it never
        counts toward the requeue-once rule. An agent job goes back to
        needs_fix with its `TO_AGENT` reason, for the next agent lane."""
        if not reason.strip():
            raise ValueError("unclaim requires a reason")
        stage, why = ("needs_fix", claim.job) if claim.job else ("ready", reason)
        entry = {"stage": stage, "reason": reason, **({"evidence": evidence} if evidence else {}),
                 **({"review_retry": review_retry} if review_retry else {})}
        rows = self._execute("""
            WITH retired AS (UPDATE praxis.issue_ledger SET stage=%s,reason=%s,holder='',claim_token='',
              lease_until=NULL,updated_at=now(),since=now(),done_at=CASE WHEN %s THEN now() END,
              history=history || jsonb_build_array(
                %s::jsonb || jsonb_build_object('at',now(),'run',claim_token))
            WHERE repo=%s AND issue=%s AND engine=%s AND claim_token=%s AND holder=%s
              AND lease_until>now() AND stage=ANY(%s)
            RETURNING issue), """ + RUN_ENDS.format(outcome="'released'") + """
            SELECT issue FROM retired""", (stage, why, bool(claim.job), json.dumps(entry), claim.repo,
                                           claim.issue, ENGINE, claim.token, ENGINE, list(ACTIVE),
                                           reason, claim.token))
        if not rows:
            raise LostLease("claim lost, expired, or already settled")

    def pending_merge(self, claim: Claim, *, head: str, pull: int, receipt: dict[str, Any],
                      evidence: dict[str, Any] | None = None) -> None:
        """Record the pull request a reviewed draft opened and release its claim: the item waits at
        `pending_merge` until GitHub reports the pull request merged (or its refusal). Nothing was
        pushed to a target branch; the repository's own merge queue performs the landing."""
        if not SHA.fullmatch(head):
            raise ValueError("exact head SHA required")
        if type(pull) is not int or pull < 1:
            raise ValueError("pending_merge requires a pull number")
        rows = self._execute("""
            WITH advanced AS (UPDATE praxis.issue_ledger SET
              stage='pending_merge',reason='',chain_error=false,updated_at=now(),
              receipt=%s,pull=%s,holder='',lease_until=NULL,
              history=history || jsonb_build_array(jsonb_build_object(
                'stage','pending_merge','at',now(),'reason','','evidence',%s::jsonb,'run',claim_token))
            WHERE repo=%s AND issue=%s AND engine=%s AND claim_token=%s AND holder=%s
              AND lease_until>now() AND stage='reviewed' AND head_sha=%s
            RETURNING claim_token), """ + RUN_WAITS_FOR_MERGE + """
            SELECT claim_token FROM advanced
            """, (Json(receipt), pull, Json(evidence or {}), claim.repo, claim.issue, ENGINE,
                  claim.token, ENGINE, head))
        if not rows:
            raise LostLease("claim lost, expired, or not a reviewed draft")

    def intend_landing(self, claim: Claim, *, head: str, intent: dict[str, Any]) -> None:
        """Record, before the landing opens anything, what it is about to open (repository, branch,
        target) as this attempt's receipt; it records no red lines, so a landing recovered from it is
        never handed to GitHub's merge (`policy.landing_red_lines`). A landing that then fails or
        loses its answer is found again by branch (`resolve_landings`), never left open with no
        receipt."""
        if not SHA.fullmatch(head):
            raise ValueError("exact head SHA required")
        if not all(isinstance(intent.get(key), str) and intent[key] for key in ("repo", "branch", "target")):
            raise ValueError("a landing intent names its repository, branch and target")
        rows = self._execute("""
            UPDATE praxis.issue_ledger SET receipt=%s,updated_at=now()
            WHERE repo=%s AND issue=%s AND engine=%s AND claim_token=%s AND holder=%s
              AND lease_until>now() AND stage='reviewed' AND head_sha=%s
            RETURNING issue""", (Json({**intent, "head": head, "run": claim.token}), claim.repo,
                                 claim.issue, ENGINE, claim.token, ENGINE, head))
        if not rows:
            raise LostLease("claim lost, expired, or not a reviewed draft")

    def resolve_landings(self, find: Callable[[dict[str, Any]], dict[str, Any]],
                         limit: int = 100) -> dict[str, int]:
        """Settle each landing parked as uncertain (`reconcile`) whose receipt is still its own
        attempt's intent, from GitHub's answer to `find(intent)`: `opened` moves it to
        `pending_merge` with that pull request, where the merge handoff and the pending-merge age
        alarm see it (its wait's age kept from the failed landing). Any other answer leaves it
        parked for a person, its reconcile alarm still counting it, and it is asked about again on
        a later pass. An empty lookup is never proof that nothing was opened: GitHub may still be
        creating a pull request whose answer timed out, or the request may have gone elsewhere, so
        no landing is requeued from a lookup and none is left open with no record."""
        counts = {"opened": 0, "unresolved": 0}
        rows = self._execute("""
            SELECT repo,issue,receipt,claim_token,reason FROM praxis.issue_ledger
            WHERE engine=%s AND stage='needs_fix' AND holder='' AND lease_until IS NULL
              AND receipt ? 'branch' AND NOT receipt ? 'pull'
              AND NOT specification ? 'adopt' AND receipt->>'run'=claim_token
              AND history->-1->>'reason_code'='reconcile' AND strpos(reason,%s)>0
            ORDER BY (receipt->>'looked_up')::timestamptz NULLS FIRST,updated_at,repo,issue
            LIMIT %s""", (ENGINE, LANDING_UNCERTAIN, limit))
        for row in rows:
            intent = row["receipt"]
            try:
                answer = find(dict(intent))
            except Exception:  # noqa: BLE001 - an unanswered lookup leaves the row parked and alarmed.
                self._looked_up(row)
                counts["unresolved"] += 1
                continue
            pull, url = answer.get("pull"), answer.get("url")
            if answer.get("state") == "opened" and type(pull) is int and pull > 0:
                why = "landing reconciled: its pull request was found by branch"
                counts["opened"] += len(self._execute("""
                    WITH advanced AS (UPDATE praxis.issue_ledger SET stage='pending_merge',
                      reason='',chain_error=false,done_at=NULL,pull=%s,
                      receipt=receipt || jsonb_build_object(
                        'pull',%s::int,'url',%s::text,'pending_merge',true),
                      history=history || jsonb_build_array(jsonb_build_object(
                        'stage','pending_merge','at',now(),'reason',%s,'pull',%s::int,'run',claim_token))
                    WHERE repo=%s AND issue=%s AND engine=%s AND stage='needs_fix' AND holder=''
                      AND claim_token=%s AND reason=%s AND NOT receipt ? 'pull'
                    RETURNING claim_token), """ + RUN_WAITS_FOR_MERGE + """
                    SELECT claim_token FROM advanced""", (
                        pull, pull, url if isinstance(url, str) else "", why, pull, row["repo"],
                        row["issue"], ENGINE, row["claim_token"], row["reason"])))
            else:
                self._looked_up(row)
                counts["unresolved"] += 1
        return counts

    def _looked_up(self, row: dict[str, Any]) -> None:
        """Stamp an unresolved landing lookup, so the next pass asks about the landings asked about
        least recently first and a page of unresolvable ones never starves a newer one."""
        self._execute("""
            UPDATE praxis.issue_ledger SET receipt=receipt || jsonb_build_object('looked_up',now())
            WHERE repo=%s AND issue=%s AND engine=%s AND stage='needs_fix' AND holder=''
              AND claim_token=%s AND NOT receipt ? 'pull'
            RETURNING issue""", (row["repo"], row["issue"], ENGINE, row["claim_token"]))

    def in_flight(self, tracker_key: str | None = None) -> dict[str, Any]:
        """This engine's items of the configured tracker (`tracker_key`, `OF_TRACKER`) whose
        next step serve must look for soon (`host.pass_seconds`):
        `working`, claimed, drafted or reviewed, whose failure waits at needs_fix for an intake pass
        to requeue it; `awaiting_github`, a pull request at `pending_merge` or a landing parked as
        uncertain, which only a GitHub read moves on (`Runner.reconcile`); and `pulls`, each pull
        request at `pending_merge` as `[issue repo, issue, repo, pull, head, answered]` (`answered`:
        the newest settle request, `request_settle`, that a pass whose read began under it got
        GitHub's answer for, `_answered`), which serve watches on GitHub alone while nothing else is
        in flight (`host.Watch`); and `endings`, runs ended with their ending record unpublished
        (`publish_ends`, by its partial index), read in the same statement so a quiet tick makes no
        extra query."""
        row = self._execute("""
            SELECT count(*) FILTER (WHERE """ + WORKING + """) working,
              count(*) FILTER (WHERE stage IN ('pending_merge','needs_fix')) awaiting_github,
              (SELECT count(*) FROM praxis.runs WHERE ended_at IS NOT NULL AND end_published_at IS NULL
                 AND kind='issue') endings,
              coalesce(jsonb_agg(jsonb_build_array(repo,issue,coalesce(nullif(receipt->>'repo',''),repo),
                  pull,coalesce(nullif(receipt->>'head',''),nullif(head_sha,'')),
                  coalesce((receipt->>'answered_wake')::bigint,0))
                ORDER BY repo,issue) FILTER (WHERE stage='pending_merge'),'[]'::jsonb) pulls
            FROM praxis.issue_ledger o WHERE engine=%s AND """ + IN_FLIGHT.format(o="o") + " AND "
            + OF_TRACKER, (ENGINE, tracker_key, tracker_key))[0]
        return {"working": int(row["working"]), "awaiting_github": int(row["awaiting_github"]),
                "endings": int(row["endings"]), "pulls": row["pulls"]}

    def request_settle(self) -> dict[tuple[str, int], int]:
        """Ask the next pass to read every pull request at `pending_merge` again, and return each
        row's new settle request number (`receipt.wake`) by its (repo, issue). The number only grows,
        like a Kubernetes object's `generation`: a pass records the number its read began under
        (`_inspected`), the read deduplication never skips a row whose request is newer than its last
        read, and an answer counts for a request only when its read began under it (`_answered`), so
        a pass that read GitHub before serve saw a change never answers for that change."""
        return {(str(row["repo"]), int(row["issue"])): int(row["wake"]) for row in self._execute("""
            UPDATE praxis.issue_ledger
            SET receipt=receipt || jsonb_build_object('wake',coalesce((receipt->>'wake')::bigint,0)+1)
            WHERE engine=%s AND stage='pending_merge'
            RETURNING repo,issue,(receipt->>'wake')::bigint wake""", (ENGINE,))}

    def hold_busy(self) -> int:
        """Record on each ready item that `claim` skips for an item in flight over its files
        (`IN_FLIGHT_OVER`) why it waits, as its `hold`: code `files_busy`, the blocking item, its
        stage, its pull request, the paths both write (none when either declares no Files) and since
        when it has waited behind that blocker. Clear the hold of every other row. The one home of a
        busy item's wait, which the console reads: else a skipped item says nothing about why it
        waits. Returns the items held."""
        with self._cursor() as cur:
            cur.execute("""
                WITH busy AS (
                  SELECT DISTINCT ON (c.repo,c.issue) c.repo,c.issue,f.repo||'#'||f.issue AS blocker,
                    f.stage,coalesce(f.pull,(f.receipt->>'pull')::int) AS pull,
                    to_jsonb(ARRAY(SELECT p FROM jsonb_array_elements_text(
                      coalesce(c.specification->'files','[]'::jsonb)) p
                      WHERE coalesce(f.specification->'files','[]'::jsonb) ? p)) AS paths
                  FROM praxis.issue_ledger c JOIN praxis.issue_ledger f ON """
                + IN_FLIGHT_OVER.format(o="f", c="c") + """
                  WHERE c.engine=%s AND c.stage='ready' AND c.holder='' AND c.lease_until IS NULL
                  ORDER BY c.repo,c.issue,f.repo,f.issue)
                UPDATE praxis.issue_ledger l SET hold=jsonb_build_object('code',%s,'blocker',b.blocker,
                  'stage',b.stage,'pull',b.pull,'paths',b.paths,'since',CASE
                    WHEN l.hold->>'code'=%s AND l.hold->>'blocker'=b.blocker THEN l.hold->'since'
                    ELSE to_jsonb(now()) END)
                FROM busy b WHERE (l.repo,l.issue)=(b.repo,b.issue) RETURNING l.repo,l.issue""",
                        (ENGINE, FILES_BUSY, FILES_BUSY))
            held = [(r["repo"], r["issue"]) for r in cur.fetchall()]
            cur.execute("""UPDATE praxis.issue_ledger SET hold='{}'::jsonb
                WHERE engine=%s AND hold->>'code'=%s AND (repo,issue) NOT IN (
                  SELECT * FROM unnest(%s::text[], %s::int[]))""",
                        (ENGINE, FILES_BUSY, [k[0] for k in held], [k[1] for k in held]))
            return len(held)

    def pending(self, limit: int = 100) -> list[dict[str, Any]]:
        """Each item waiting at `pending_merge`, least recently read first: its repo, issue, pull
        number and the receipt that names the repository the pull request lives in."""
        if not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000")
        return self._execute("""
            SELECT repo,issue,pull,receipt,claim_token,specification,reason FROM praxis.issue_ledger
            WHERE engine=%s AND stage='pending_merge' AND holder='' AND lease_until IS NULL
            ORDER BY (receipt->>'inspected')::timestamptz NULLS FIRST,updated_at,repo,issue
            LIMIT %s""", (ENGINE, limit))

    def settle_merges(self, inspect: Callable[[dict[str, Any]], dict[str, Any]],
                      limit: int = 100, *, read_again_seconds: float = 0) -> dict[str, int]:
        """Act on each pending pull request from GitHub's own state (`inspect(receipt)`, given the
        row's receipt with its repository, pull number and any adoption): merged is
        landed (a held one a person merged, with their login); a held one Praxis's own identity
        merged (`unapproved_merge`) is needs_fix and pages; a held one a person armed or queued
        waits with their login (`github.HANDED_OFF`); closed unmerged, a queue ejection, a required
        check red or a conflict with the base
        (marked superseded by the state step, `merge_conflicted`) is needs_fix; still open
        waits; an answered unknown state or a missing pull number is a refusal with its reason, never
        landed. A read that raised gave no answer, so the item keeps waiting with `RECONCILE_RETRY` and its
        error class, and the next pass reads GitHub again: an outcome is only ever read, never
        inferred from a failed read. A merged pull request is never parked `merge_unknown` because
        the operator's tracker close raised after GitHub reported it merged. A read that
        never answers keeps the row at `pending_merge`, where the operator's stuck-merge alarm
        sees it. A row another pass read within `read_again_seconds` (or that left `pending_merge`
        since the listing) is skipped, so passes running together read each pull request once,
        unless serve asked for a read after that one began (`request_settle`).
        An open pull request whose tracker issue closed (`tracker_closed`) is withdrawn with that
        code: out of flight, so it frees its files, its receipt and pull kept and the pull request
        left open for a person (`follow_ups`).
        Returns the count of each state acted on (open included)."""
        counts = {"merged": 0, "closed": 0, "ejected": 0, "checks_red": 0, "unknown": 0, "open": 0}
        for row in self.pending(limit):
            if (wake := self._inspected(row, read_again_seconds)) is None:
                continue
            receipt = row["receipt"] if _is_dict(row["receipt"]) else {}
            repo = str(receipt.get("repo") or row["repo"])
            url = str(receipt.get("url") or "")
            pull = row["pull"]
            status: dict[str, Any] = {}
            if type(pull) is not int or pull < 1:
                state, why = "unknown", "no pull number recorded"
            else:
                adoption = row.get("specification", {}).get("adopt")
                try:
                    # The row being settled, whole: its receipt and the tracker item it implements,
                    # so the operator's state step never re-reads the ledger for it.
                    status = inspect({**receipt, "repo": repo, "pull": pull, "adopt": adoption,
                                      "item": {"repo": row["repo"], "issue": row["issue"]}})
                    state, why = str(status.get("state", "")), str(status.get("reason") or "")
                    self._answered(row, wake)
                    if adoption and state == "merged" and status.get("head") != adoption["head"]:
                        state, why = "unknown", "merge did not verify the adopted head"
                except Exception as exc:  # noqa: BLE001 - an unanswered read waits, never landed or parked.
                    state, why = "retry", type(exc).__name__
                    if re.fullmatch(r"HTTP [1-5][0-9]{2}", str(exc)):
                        why = str(exc)
                followed = status.get("head")
                if (not adoption and state not in ("unknown", "retry") and isinstance(followed, str)
                        and SHA.fullmatch(followed) and followed != receipt.get("head")):
                    self._follow_head(row, str(receipt.get("head")), followed)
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
                if state == "retry" or (adoption and state == "open"):
                    if state == "retry":
                        detail = why
                        if not re.fullmatch(
                                r"(?:HTTP [1-5][0-9]{2}|[A-Za-z][A-Za-z0-9_]*|invalid refreshed head)",
                                detail):
                            detail = "GitHub state check failed"
                        why = RECONCILE_RETRY + detail
                    else:
                        why = why or str(receipt.get("reason") or WAITING_ON_MERGE)
                    self._record_merge_wait(row, why)
                    state = "open"
                elif state == "open" and isinstance(status.get("handoff"), str):
                    # A person armed or queued a held pull request: their handoff, recorded with
                    # their login (`github.HANDED_OFF`), never paged.
                    self._record_merge_wait(row, why)
                elif state == "open":
                    self._answered_retry(row)
            if state == "open":
                counts["open"] += 1
            elif state == UNAPPROVED_MERGE:
                why = (f"{UNAPPROVED_MERGE}: Praxis's own identity merged a held pull request with no"
                       f" person's approval: {url}")
                counts.setdefault(state, 0)
                counts[state] += self._settle_merge(row, "needs_fix", why, state)
            elif state == TRACKER_CLOSED:
                counts.setdefault(state, 0)
                counts[state] += self._settle_merge(row, WITHDRAWN, TRACKER_CLOSED_REASON + why, state,
                                                    withdrawn=TRACKER_CLOSED)
            elif state == "merged":
                # A held pull request a person merged is landed with their login (`held_merged`).
                by = status.get("merged_by")
                why = f"merged by {by}" if isinstance(by, str) and by else "merged"
                counts["merged"] += self._settle_merge(row, "landed", why, "merged")
            elif state == "closed":
                why = f"pull request closed unmerged: {url}"
                counts["closed"] += self._settle_merge(row, "needs_fix", why, "closed")
            elif state == "ejected":
                why = f"merge queue ejected the pull request: {url}"
                counts["ejected"] += self._settle_merge(row, "needs_fix", why, "ejected")
            elif state == "conflicted":
                why = (f"{MERGE_CONFLICTED}: GitHub could not merge the base into the head;"
                       f" marked superseded: {url}")
                counts.setdefault(state, 0)
                counts[state] += self._settle_merge(row, "needs_fix", why, state)
            elif state == "checks_red":
                why = f"{CHECKS_REFUSED}: {why}: {url}"
                counts["checks_red"] += self._settle_merge(row, "needs_fix", why, "checks_red")
            elif state == "base_red":
                why = f"{BASE_CHECKS_RED}: {why}: {url}"
                counts.setdefault(state, 0)
                counts[state] += self._settle_merge(row, "needs_fix", why, state)
            else:
                why = f"pull request state unknown: {why or state}"
                counts["unknown"] += self._settle_merge(row, "needs_fix", why, "unknown")
        return counts

    def _follow_head(self, row: dict[str, Any], previous: str, head: str) -> None:
        """Record the head GitHub's update-branch made (`github.updated_head`) as the pull request's
        head, with the move in the receipt's `followed` list. The item keeps waiting, and the
        wait's age, its history and its run are left alone. A receipt whose head is no longer
        `previous` was changed by another pass and is left as it is."""
        self._execute("""
            UPDATE praxis.issue_ledger SET receipt=receipt || jsonb_build_object('head',%s::text,
              'followed',coalesce(receipt->'followed','[]'::jsonb) || jsonb_build_array(
                jsonb_build_object('from',%s::text,'to',%s::text,'at',now())))
            WHERE repo=%s AND issue=%s AND engine=%s AND stage='pending_merge' AND claim_token=%s
              AND receipt->>'head'=%s
            RETURNING issue""", (head, previous, head, row["repo"], row["issue"], ENGINE,
                                 row["claim_token"], previous))

    def _inspected(self, row: dict[str, Any], read_again_seconds: float) -> int | None:
        """Stamp a waiting pull request as read this pass, so the next pass reads the least recently
        read first and a page of long waits (red lines, slow checks) never starves a newer one of
        its merge handoff, with the settle request this read begins under (`read_wake`), which it
        returns. The wait's age (`updated_at`) is left alone. None, stamping nothing, when it is no
        longer waiting under this claim, or a pass read it within `read_again_seconds` and serve
        asked for no read since that one began (`request_settle`): the row lock makes the check and
        the stamp one step, so concurrent passes cannot both read it."""
        found = self._execute("""
            UPDATE praxis.issue_ledger SET receipt=receipt || jsonb_build_object('inspected',now(),
              'read_wake',coalesce((receipt->>'wake')::bigint,0))
            WHERE repo=%s AND issue=%s AND engine=%s AND stage='pending_merge' AND claim_token=%s
              AND (receipt->>'inspected' IS NULL
                   OR (receipt->>'inspected')::timestamptz <= now() - make_interval(secs => %s)
                   OR coalesce((receipt->>'wake')::bigint,0) > coalesce((receipt->>'read_wake')::bigint,0))
            RETURNING (receipt->>'read_wake')::bigint wake""",
                              (row["repo"], row["issue"], ENGINE, row["claim_token"], read_again_seconds))
        return int(found[0]["wake"]) if found else None

    def _answered(self, row: dict[str, Any], wake: int) -> None:
        """Stamp a waiting pull request as answered by GitHub (`receipt.answered`), and as answering
        settle request `wake`, the one its read began under (`answered_wake`, never lowered by a
        slower pass that began earlier). `inspected` is the attempt, stamped before the call to
        limit concurrent reads; only this one says its state was read, so a failed read (a 503, a
        rate limit, a timeout) never reads as a fresh one in the reaction latency (`metrics`
        `pending_unread_seconds`) nor answers serve's request (`host.Watch`)."""
        self._execute("""
            UPDATE praxis.issue_ledger SET receipt=receipt || jsonb_build_object('answered',now(),
              'answered_wake',greatest(coalesce((receipt->>'answered_wake')::bigint,0),%s::bigint))
            WHERE repo=%s AND issue=%s AND engine=%s AND stage='pending_merge' AND claim_token=%s
            RETURNING issue""", (wake, row["repo"], row["issue"], ENGINE, row["claim_token"]))

    def _answered_retry(self, row: dict[str, Any]) -> None:
        """Clear a reconciliation retry GitHub has since answered: the item waits on its merge again,
        so a retry's alarm (`metrics` `merge_hold_unconfirmed`) stops naming it."""
        self._execute("""
            UPDATE praxis.issue_ledger SET reason='',updated_at=now()
            WHERE repo=%s AND issue=%s AND engine=%s AND stage='pending_merge' AND claim_token=%s
              AND starts_with(reason,%s)
            """, (row["repo"], row["issue"], ENGINE, row["claim_token"], RECONCILE_RETRY))

    def _record_merge_wait(self, row: dict[str, Any], reason: str) -> None:
        """Keep a transient reconciliation problem visible without resetting the wait's age."""
        self._execute("""
            UPDATE praxis.issue_ledger SET reason=%s,updated_at=now()
            WHERE repo=%s AND issue=%s AND engine=%s AND stage='pending_merge' AND claim_token=%s
              AND reason IS DISTINCT FROM %s
            """, (reason, row["repo"], row["issue"], ENGINE, row["claim_token"], reason))

    def refresh_adopted(self, repo: str, pull: int, previous: str, head: str, *,
                        pending_token: str | None = None) -> int:
        """Requeue a changed head. An item whose review rounds are exhausted stays parked for a
        person: a new head starts no fresh review budget."""
        if not SHA.fullmatch(head) or not SHA.fullmatch(previous) or head == previous:
            raise ValueError("adopted refresh requires a new exact head")
        rows = self._execute("""
            WITH refreshed AS (
              UPDATE praxis.issue_ledger SET stage='ready',reason='adopt_refreshed',
                specification=jsonb_set(specification,'{adopt,head}',to_jsonb(%s::text)),
                head_sha='',reviewed_sha='',receipt='{}',pull=NULL,done_at=NULL,chain_error=false,
                updated_at=now(),since=now(),history=history || jsonb_build_array(jsonb_build_object(
                   'stage','ready','at',now(),'reason','adopt_refreshed','reason_code','adopt_refreshed',
                   'head',%s::text,'run',claim_token))
              WHERE repo=%s AND issue=%s AND engine=%s AND holder='' AND lease_until IS NULL
                AND specification->'adopt'->>'head'=%s
                AND (stage='needs_fix' AND %s::text IS NULL OR stage='pending_merge' AND claim_token=%s)
                AND history->-1->>'reason_code' IS DISTINCT FROM %s
              RETURNING claim_token),
            recorded AS (
              UPDATE praxis.runs SET outcome='adopt_refreshed',reason='adopt_refreshed',updated_at=now(),
                ended_at=coalesce(ended_at,now()) WHERE run_id IN (SELECT claim_token FROM refreshed))
            SELECT claim_token FROM refreshed
            """, (head, head, repo, pull, ENGINE, previous, pending_token, pending_token,
                  REVIEW_EXHAUSTED))
        return len(rows)

    def _history(self, repo: str, issue: int, token: str) -> object:
        """The history of the row this claim token still holds, or None."""
        found = self._execute("""SELECT history FROM praxis.issue_ledger WHERE repo=%s AND issue=%s
            AND engine=%s AND claim_token=%s""", (repo, issue, ENGINE, token))
        return found[0]["history"] if found else None

    def _settle_merge(self, row: dict[str, Any], stage: str, why: str, state: str, *,
                      withdrawn: ReasonCode | None = None) -> int:
        """Move one pending row to its settled stage and record the reason and its run outcome: a
        needs_fix reason's code (`code`), or the `withdrawn` code its caller withdrew it with."""
        reason_code = code(why) if stage == "needs_fix" else withdrawn if stage == WITHDRAWN else None
        if reason_code in COUNTED_ON_REPEAT:
            history = self._history(row["repo"], row["issue"], row["claim_token"])
            reason_code = repeat_code(reason_code, history)
        rows = self._execute("""
            UPDATE praxis.issue_ledger SET stage=%s,reason=%s,updated_at=now(),since=now(),
              done_at=CASE WHEN %s='landed' THEN now() ELSE done_at END,holder='',lease_until=NULL,
              history=history || jsonb_build_array(jsonb_build_object(
                'stage',%s,'at',now(),'reason',%s,'state',%s,'pull',pull,'run',claim_token)
                || jsonb_strip_nulls(jsonb_build_object('reason_code',%s::text)))
            WHERE repo=%s AND issue=%s AND engine=%s AND stage='pending_merge' AND claim_token=%s
            RETURNING claim_token""", (stage, why, stage, stage, why, state, reason_code,
                                       row["repo"], row["issue"], ENGINE, row["claim_token"]))
        if not rows:
            return 0
        token = rows[0]["claim_token"]
        if isinstance(token, str) and token:
            self._execute("""UPDATE praxis.runs SET outcome=%s,reason=%s,updated_at=now(),
                ended_at=coalesce(ended_at,now()) WHERE run_id=%s""", (stage, why, token))
        return 1

    def recover(self) -> int:
        """Expired runs require reconciliation, never blind retries of external effects."""
        reason = "lease expired; inspect external effects before retry"
        return len(self._execute("""
            WITH expired AS (UPDATE praxis.issue_ledger SET stage='needs_fix',holder='',lease_until=NULL,
              reason=%s,updated_at=now(),done_at=now(),history=history || jsonb_build_array(
                jsonb_build_object('stage','needs_fix','at',now(),'reason',%s,'reason_code',%s::text))
            WHERE engine=%s AND stage=ANY(%s) AND lease_until<=now() RETURNING claim_token)
            , observed AS (UPDATE praxis.runs SET outcome='needs_fix',ended_at=now(),
              last_seen=now(),updated_at=now(),reason=%s
            WHERE run_id IN (SELECT claim_token FROM expired) RETURNING run_id)
            SELECT claim_token FROM expired
            """, (reason, reason, code(reason), ENGINE, list(ACTIVE), reason)))

    def publish_ends(self, send: Callable[[dict[str, Any]], bool], limit: int = 100) -> int:
        """Give each run the ledger ended (`ended_at` set, by whatever path: a terminal step, lease
        expiry, an orphan's release, a settled merge, an unclaim) and whose ending is unpublished its
        ending record: `send` writes it and says whether it was written, and only those are marked
        (`end_published_at`), under row locks that concurrent writers skip, so each is sent once and a
        failed write is retried by the next pass or tick. A later write that changes the outcome of
        an ended run clears the mark (`telemetry.SCHEMA`'s `run_end_republish` trigger), so its new
        outcome is published too. Returns how many were published.
        2026-12-24: three runs parked by lease expiry still read 'working' a day later, because only
        the runner's own terminal step wrote an ending record."""
        with self._cursor() as cur:
            cur.execute("""SELECT run_id,lane,repo,issue,outcome,started_at FROM praxis.runs
                WHERE ended_at IS NOT NULL AND end_published_at IS NULL AND kind='issue'
                ORDER BY ended_at LIMIT %s FOR UPDATE SKIP LOCKED""", (limit,))
            sent = [row["run_id"] for row in cur.fetchall() if send(dict(row))]
            cur.execute("UPDATE praxis.runs SET end_published_at=now() WHERE run_id=ANY(%s)", (sent,))
        return len(sent)

    def daily(self, day: date) -> dict[str, Any]:
        """Sweep-day outcomes for claims made by this engine, never draft counts as output."""
        start, end = self.calendar.bounds(day)
        rows = self._execute("""
            SELECT l.repo||'#'||l.issue item,l.issue,coalesce(r.lane,'unknown') drafter,stage,chain_error,
                   history, specification->'adopt'->>'author_family' author_family
            FROM praxis.issue_ledger l LEFT JOIN praxis.runs r ON r.run_id=l.claim_token
            WHERE engine=%s AND EXISTS (
              SELECT 1 FROM jsonb_array_elements(history) h
              WHERE h->>'stage'='claimed'
                AND (h->>'at')::timestamptz >= %s
                AND (h->>'at')::timestamptz < %s)
            """, (ENGINE, start, end))
        result: dict[str, Any] = {name: sum(r["stage"] == name for r in rows) for name in TERMINAL}
        result["claimed"] = len(rows)
        result["adopted"] = sum(bool(r["author_family"]) for r in rows)
        result["drafted_by"] = {r["item"]: r["author_family"] or r["drafter"]
                                for r in rows if r["stage"] == "landed"}
        result["unresolved"] = sum(r["stage"] not in TERMINAL for r in rows)
        result["chain_errors"] = sum(bool(r["chain_error"]) for r in rows)
        result["expired_leases"] = sum(any(
            str(h.get("reason", "")).startswith("lease expired") for h in r["history"]) for r in rows)
        # Each refusal once, on the day its entry was written, whatever day its item was claimed.
        result["refused_drafts"] = refused_drafts([row["evidence"] for row in self._execute("""
            SELECT h->'evidence' evidence FROM praxis.issue_ledger, jsonb_array_elements(history) h
            WHERE engine=%s AND (h->>'at')::timestamptz >= %s AND (h->>'at')::timestamptz < %s
              AND (h->'evidence' ?| array['rejected','invalid_verdicts','done_refusal','replacement_refusal'])
            """, (ENGINE, start, end))])
        # Each landing gate whose document proved nothing, by its typed reason code
        # (`evidence.gate_refusal`, `records.GateRefusal`), on the day its entry was written.
        refusals = self._execute("""
            SELECT h->'evidence'->'gate_refusal' code
            FROM praxis.issue_ledger, jsonb_array_elements(history) h
            WHERE engine=%s AND (h->>'at')::timestamptz >= %s AND (h->>'at')::timestamptz < %s
              AND h->>'stage'='needs_fix' AND h->'evidence' ? 'gate_refusal'""", (ENGINE, start, end))
        result["gate_refusals"] = dict(Counter(validated(GATE_REFUSAL, row["code"]) for row in refusals))
        # Items whose later review round failed on a finding an earlier round had named a test for.
        result["repeated_review_findings"] = sum(repeated_finding(
            [e["review_failure"] for e in review_rounds(r["history"])], r["issue"]) for r in rows)
        result[REVIEW_EXHAUSTED] = self._execute("""
            SELECT count(*) AS n FROM praxis.issue_ledger, jsonb_array_elements(history) h
            WHERE engine=%s AND (h->>'at')::timestamptz >= %s AND (h->>'at')::timestamptz < %s
              AND h->>'stage'='needs_fix' AND h->>'reason_code'=%s""",
                                         (ENGINE, start, end, REVIEW_EXHAUSTED))[0]["n"]
        result["ready"] = self._execute("SELECT count(*) AS n FROM praxis.issue_ledger WHERE engine=%s AND "
                                        "stage='ready'", (ENGINE,))[0]["n"]
        result["complete_day"] = end <= datetime.now(UTC)
        metrics = self._execute(
            "SELECT budget_metrics,intake_replacement_refusals,intake_contract_refusals "
            "FROM praxis.sweep_day WHERE day=%s", (day,))
        result["intake_contract_refusals"] = metrics[0]["intake_contract_refusals"] if metrics else {}
        if metrics:
            counts: Counter[str] = Counter(result["refused_drafts"]["replacement_refusals"])
            counts.update(metrics[0]["intake_replacement_refusals"])
            result["refused_drafts"]["replacement_refusals"] = dict(counts)
        result["no_reviewer_waits"] = (metrics[0]["budget_metrics"].get("no_reviewer_waits", {})
                                       if metrics else {})
        result["clean"] = bool(result["complete_day"] and result["landed"] >= 1 and not any(
            result[k] for k in ("unresolved", "chain_errors", "expired_leases")))
        return result

    def unclaimable_agent_jobs(self, lanes: tuple[dict[str, list[str]], ...], *,
                               tracker_key: str | None) -> int:
        """Agent jobs of the configured tracker (`OF_TRACKER`) that no agent-job filter may ever
        claim: `lanes` is every (`jobs` complexities, `visibility`, `decline`) filter an agent lane
        passes `claim` for agent jobs (`Runner.agent_lanes`: the reviewer routing `pick` applies), and
        a job counts when `agent_job`, the predicate `claim` itself applies, admits it under none.
        Only a row some lane could be configured to claim counts: a former tracker's row or an adopted
        pull request (`ADOPT_STOPPED`) is never claimed whatever the lanes, so counting it kept the
        count red for good (2026-12-23: about 92, never clearing). A hold or backoff is transient, so
        it is not counted. With no filter every agent job is stranded."""
        if not all(set(lane) == {"jobs", "visibility", "decline"} and words(lane["jobs"], COMPLEXITIES)
                   and words(lane["visibility"], VISIBILITIES) and marks(lane["decline"]) for lane in lanes):
            raise ValueError("invalid agent lanes")
        return self._execute("""
            SELECT count(*) AS n FROM praxis.issue_ledger
            WHERE engine=%s AND """ + _AGENT_JOB + " AND " + OF_TRACKER + """ AND NOT EXISTS (
              SELECT 1 FROM jsonb_array_elements(%s::jsonb) o
              WHERE """ + agent_job(lane_field("jobs"), lane_field("visibility"),
                                    lane_field("decline")) + """)
            """, (ENGINE, tracker_key, tracker_key, json.dumps([dict(lane) for lane in lanes])))[0]["n"]

    def publish_daily(self, day: date, *, package_lines: int, agent_lanes: tuple[dict[str, list[str]], ...],
                      tracker_key: str | None) -> dict[str, Any]:
        """Write to the shared nightly table without replacing another producer's columns.
        `agent_lanes` (`Runner.agent_lanes`: every agent-job filter the routing allows) and
        `tracker_key` (`Runner.tracker_key`) have no default: the stranded agent-job count
        (`unclaimable_agent_jobs`) is only true against the lanes and tracker the claim uses."""
        if package_lines < 0:
            raise ValueError("line counts must be measured nonnegative integers")
        report = {**self.daily(day), "package_lines": package_lines,
                  "unclaimable_agent_jobs": self.unclaimable_agent_jobs(agent_lanes, tracker_key=tracker_key)}
        start, _ = self.calendar.bounds(day)
        self._execute("""
            INSERT INTO praxis.sweep_day (day,day_start,status,written_at,runner_metrics)
            VALUES (%s,%s,'open',now(),%s)
            ON CONFLICT (day) DO UPDATE SET runner_metrics=EXCLUDED.runner_metrics
            """, (day, start, Json(report)))
        return report

    def budget(self, meters: dict[str, Any], now: datetime) -> dict[str, Any]:
        """Freeze each model's first valid daily usage under a row lock and record every stop."""
        from praxis.budget import evaluate

        day = self.calendar.day(now)
        start, _ = self.calendar.bounds(day)
        with self._cursor() as cur:
            cur.execute("""INSERT INTO praxis.sweep_day(day,day_start,status,written_at)
                VALUES (%s,%s,'open',now()) ON CONFLICT(day) DO NOTHING""", (day, start))
            cur.execute("SELECT budget_metrics FROM praxis.sweep_day WHERE day=%s FOR UPDATE", (day,))
            fetched = cur.fetchone()
            previous: dict[str, Any] = fetched["budget_metrics"] if fetched is not None else {}
            results = {name: evaluate(meter, previous.get(name, {}), now) for name, meter in meters.items()}
            cur.execute("UPDATE praxis.sweep_day SET budget_metrics=%s WHERE day=%s",
                        (Json({**previous, **results}), day))
        return {"allowed": bool(results) and all(r["allowed"] for r in results.values()), "models": results}

    def spend(self, meter: dict[str, Any], *, source: str, daily_usd: float | None, now: datetime,
              hold: tuple[str, float | None] | None = None, share: int = 1,
              line_sources: tuple[str, ...] = (), uncapped_until: datetime | None = None) -> dict[str, Any]:
        """A dollar-line model's admission: the operator's reading plus this engine's own recorded
        calls in the period and in the sweep day (an unpriced call counts at the bound), plus every
        live hold. The period line counts every source in `line_sources` (every row on the same
        meter; `source` always among them), so rows sharing one line can never each spend all of
        it; the daily line counts `source` alone. With `hold` (a claim token and the most its step
        may need, None for all), the admitted headroom up to that is held on the live claim in the
        same transaction, under one lock per line, so concurrent worker slots and the line's other
        rows never spend one headroom twice. A hold for all (a draft) takes `share`, the source's
        own draft slots, an equal part of what the source's slots may spend: min(left, (left + the
        source's live holds) / share), so a draft never holds what the drafts started beside it need
        to make their first call; but never less than the meter's `max_call_usd` (one worst-case
        request) while that is left, so a share too small for any request still lets one draft send
        and the others wait. On the source's daily line that is an exact split; on a shared
        period line it can only under-allocate, since every hold is capped at `left` under the line's
        lock. Before the row's `uncapped_until` the headroom is
        unbounded (budget.spend_allowed), so a hold records nothing: there is no line to share,
        and the step's calls are still counted from their trace rows once the lines return."""
        from praxis.budget import own_calls_since, spend_allowed, unpriced_call_usd

        if type(share) is not int or share < 1:
            raise ValueError("share must be a positive slot count")
        try:
            # The period line adds every own call its reading may not count yet.
            start, bound = datetime.fromisoformat(meter["period_start"]), unpriced_call_usd(meter)
            watermark = own_calls_since(meter)
            day_start, _ = self.calendar.bounds(self.calendar.day(now))
        except (KeyError, TypeError, ValueError):
            return spend_allowed(meter, None, now, own_today=None, daily_usd=daily_usd,
                                 uncapped_until=uncapped_until)
        if start.tzinfo is None or bound is None:
            return spend_allowed(meter, None, now, own_today=None, daily_usd=daily_usd,
                                 uncapped_until=uncapped_until)
        line = sorted({source, *line_sources})
        try:
            with self._cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (",".join(line),))
                own: list[float] = []
                holds = 0.0  # The last query's: `source`'s own live holds.
                unbounded = 0
                for since, settled, sources in ((start, watermark, line), (day_start, day_start, [source])):
                    # A receipt with neither cost nor recorded bound counts at `bound`.
                    cur.execute("""SELECT """ + OWN_CALLS + """,
                        (SELECT coalesce(sum(hold_usd),0) FROM praxis.issue_ledger
                          WHERE hold_source=ANY(%s) AND lease_until>now())
                        + (SELECT coalesce(sum(hold_usd),0) FROM praxis.review_requests
                          WHERE hold_source=ANY(%s) AND lease_until>now()) AS holds""",
                                (*own_calls_params(bound, sources, since, settled), sources, sources))
                    row = cur.fetchone()
                    holds = float(row["holds"]) if row is not None else 0.0
                    own.append(float(row["calls"]) + holds if row is not None else 0.0)
                    unbounded = max(unbounded, int(row["unbounded"]) if row is not None else 0)
                if meter.get("own_receipts") is True and unbounded:
                    # The line's only reading is these receipts: one that cannot say what it cost at
                    # most leaves the line's spend unknown, never headroom.
                    return {"allowed": False, "reason": UNBOUNDED_RECEIPT}
                verdict = spend_allowed(meter, own[0], now, own_today=own[1], daily_usd=daily_usd,
                                        uncapped_until=uncapped_until)
                if hold is not None and verdict["allowed"] is True:
                    left, most = verdict["left_usd"], meter.get("max_call_usd")
                    # A draft's share is never below one worst-case request: else no slot could ever send.
                    floor = most if type(most) in (int, float) else 0.0
                    held = min(left, max((left + holds) / share, floor) if hold[1] is None else hold[1])
                    amount = 0.0 if verdict["uncapped"] else held
                    cur.execute("""UPDATE praxis.issue_ledger SET hold_source=%s,hold_usd=%s
                        WHERE claim_token=%s AND holder=%s AND lease_until>now() RETURNING issue""",
                                (source, amount, hold[0], ENGINE))
                    found = cur.fetchall()
                    # A review request's claim holds on its own row (`claim_request`).
                    cur.execute("""UPDATE praxis.review_requests SET hold_source=%s,hold_usd=%s
                        WHERE claim_token=%s AND stage='claimed' AND lease_until>now() RETURNING pull""",
                                (source, amount, hold[0]))
                    verdict["held_usd"] = held if found or cur.fetchall() else 0.0
        except psycopg2.Error:
            # The trace table (or its lock) unreadable: the row's own spend is unknown, never headroom.
            return spend_allowed(meter, None, now, own_today=None, daily_usd=daily_usd,
                                 uncapped_until=uncapped_until)
        return verdict

    def payment_refused(self, sources: list[str], since: datetime) -> dict[str, str]:
        """Each call source in `sources` whose newest call since `since` its provider refused for
        payment (`credit.PaymentRefused`, the receipt's error), with when: the one record admission
        passes a closed model over by (`run.Runner.refusals`), whichever step's call it was. A
        newer call of the source, answered or not, reopens it."""
        rows = self._execute("""SELECT DISTINCT ON (callsite) callsite, started_at, error_type
            FROM nousergon.llm_trace_v1 WHERE callsite=ANY(%s) AND started_at>=%s
            ORDER BY callsite, started_at DESC""", (sources, since))
        return {str(row["callsite"]): row["started_at"].isoformat() for row in rows
                if row["error_type"] == "PaymentRefused"}

    def release(self, token: str) -> None:
        """Drop a claim's spend hold once its step's receipts are recorded, or the step failed."""
        with self._cursor() as cur:
            cur.execute("UPDATE praxis.issue_ledger SET hold_usd=0 WHERE claim_token=%s", (token,))
            cur.execute("UPDATE praxis.review_requests SET hold_usd=0 WHERE claim_token=%s", (token,))

    def admit_requests(self, rows: Sequence[Mapping[str, Any]]) -> int:
        """Record each review request read from the review list (`review_request.intake`), a row
        already recorded left as it is, and how many new ones wait for review. In the same
        transaction, every waiting request that a later round of the same pull request replaces
        (a higher round, or the same round asked later) rests `superseded`, a claimed one too: its
        slot's verdict then finds the row moved and posts nothing (`settle_request`)."""
        admitted: set[tuple[object, ...]] = set()
        with self._cursor() as cur:
            for row in rows:
                cur.execute("""INSERT INTO praxis.review_requests
                    (repo,pull,round,head,comment,prompt,requested_at,stage,reason,done_at)
                    VALUES (%(repo)s,%(pull)s,%(round)s,%(head)s,%(comment)s,%(prompt)s,%(requested_at)s,
                            %(stage)s,%(reason)s,CASE WHEN %(stage)s='pending' THEN NULL ELSE now() END)
                    ON CONFLICT DO NOTHING RETURNING repo,pull,round,head,stage""", dict(row))
                admitted |= {(f["repo"], f["pull"], f["round"], f["head"]) for f in cur.fetchall()
                             if f["stage"] == "pending"}
            cur.execute("""UPDATE praxis.review_requests r SET stage='superseded',
                  reason='superseded: a later round of the pull request replaced it',
                  done_at=now(),updated_at=now()
                WHERE r.""" + REQUEST_WAITING + """ AND EXISTS (SELECT 1 FROM praxis.review_requests n
                  WHERE n.repo=r.repo AND n.pull=r.pull
                    AND (n.round,n.requested_at,n.comment) > (r.round,r.requested_at,r.comment))
                RETURNING r.repo,r.pull,r.round,r.head""")
            admitted -= {(f["repo"], f["pull"], f["round"], f["head"]) for f in cur.fetchall()}
        return len(admitted)

    def claim_request(self, lease_seconds: int) -> dict[str, Any] | None:
        """Claim the oldest waiting review request (a pending one, or one whose claim's lease ran
        out: its slot is gone, and a review posts nothing it has not decided) under a new token and
        lease, or None. Concurrent slots never take the same request (SKIP LOCKED)."""
        rows = self._execute("""UPDATE praxis.review_requests r SET stage='claimed',claim_token=%s,
              lease_until=now()+make_interval(secs=>%s),updated_at=now()
            FROM (SELECT repo,pull,round,head FROM praxis.review_requests
                  WHERE stage='pending' OR (stage='claimed' AND lease_until<now())
                  ORDER BY requested_at,comment LIMIT 1 FOR UPDATE SKIP LOCKED) w
            WHERE (r.repo,r.pull,r.round,r.head)=(w.repo,w.pull,w.round,w.head)
            RETURNING r.repo,r.pull,r.round,r.head,r.prompt,r.claim_token""", (str(uuid4()), lease_seconds))
        return rows[0] if rows else None

    def request_held(self, token: str) -> bool:
        """Whether this claim still holds its review request: claimed under `token`, its lease live."""
        return bool(self._execute("""SELECT 1 FROM praxis.review_requests WHERE claim_token=%s
            AND stage='claimed' AND lease_until>now()""", (token,)))

    def settle_request(self, token: str, stage: str, reason: str = "",
                       verdict: Mapping[str, Any] | None = None) -> bool:
        """Move a held review request to a terminal `stage` with its reason and verdict, only while
        this claim still holds it; whether it moved. A request a later round superseded meanwhile,
        or whose lease ran out, stays as it is, so its verdict is never posted."""
        if stage not in REQUEST_STAGES[2:]:
            raise ValueError("a review request settles in a terminal stage")
        return bool(self._execute("""UPDATE praxis.review_requests SET stage=%s,reason=%s,verdict=%s,
              lease_until=NULL,done_at=now(),updated_at=now()
            WHERE claim_token=%s AND stage='claimed' AND lease_until>now() RETURNING pull""",
            (stage, reason, Json(dict(verdict or {})), token)))

    def unclaim_request(self, token: str, reason: str, *, stage: str = "claimed") -> None:
        """Put this claim's review request back to wait, with why: no reviewer could run now, the
        runner failed, or a verdict marked `posted` (`stage`) whose comment GitHub did not take."""
        self._execute("""UPDATE praxis.review_requests SET stage='pending',reason=%s,lease_until=NULL,
              done_at=NULL,updated_at=now() WHERE claim_token=%s AND stage=%s""", (reason, token, stage))

    def waiting_requests(self) -> int:
        """How many review requests wait for a verdict or a cancellation."""
        return int(self._execute("SELECT count(*) n FROM praxis.review_requests WHERE "
                                 + REQUEST_WAITING)[0]["n"])

    def record_selection(self, now: datetime, selection: dict[str, Any],
                         unpriced: Mapping[str, float] | None = None,
                         sources: Mapping[str, Sequence[str]] | None = None) -> None:
        """The latest pairing decision and every refusal reason, beside the day's meters; and, merged
        by meter, what admission counted each dollar line from: the figure it counted unpriced own
        calls at (`budget.unpriced_call_usd`) and the call sources that spend the line
        (`Runner.line_sources`), which the measurement pass counts them from too."""
        day = self.calendar.day(now)
        start, _ = self.calendar.bounds(day)
        figures = Json(dict(unpriced or {}))
        lines = Json({key: list(found) for key, found in (sources or {}).items()})
        with self._cursor() as cur:
            cur.execute("""INSERT INTO praxis.sweep_day(day,day_start,status,written_at,budget_metrics)
                VALUES (%s,%s,'open',now(),
                        jsonb_build_object('selection',%s::jsonb,'unpriced_call_usd',%s::jsonb,
                                           'line_sources',%s::jsonb))
                ON CONFLICT(day) DO UPDATE SET budget_metrics=praxis.sweep_day.budget_metrics
                  || jsonb_build_object('selection',%s::jsonb,'unpriced_call_usd',
                       coalesce(praxis.sweep_day.budget_metrics->'unpriced_call_usd','{}'::jsonb)
                       || %s::jsonb,'line_sources',
                       coalesce(praxis.sweep_day.budget_metrics->'line_sources','{}'::jsonb)
                       || %s::jsonb)""",
                (day, start, Json(selection), figures, lines, Json(selection), figures, lines))
            if selection.get("result") == "wait: no allowed drafter with an allowed reviewer":
                refusals: dict[str, Any] = selection.get("refusals") or {}
                for lane in dict.fromkeys(selection["drafters"]):
                    if (lane not in refusals or refusals[lane] is not None
                            or lane in (selection.get("no_draft_adapter") or [])):
                        continue
                    cur.execute("""UPDATE praxis.sweep_day SET budget_metrics=jsonb_set(
                        budget_metrics,'{no_reviewer_waits}',
                        coalesce(budget_metrics->'no_reviewer_waits','{}'::jsonb) ||
                        jsonb_build_object(%s::text,
                          coalesce((budget_metrics->'no_reviewer_waits'->>%s)::int,0)+1))
                        WHERE day=%s""", (lane, lane, day))

    def refresh_specifications(
        self, fresh: Mapping[tuple[str, int], dict[str, Any]], *,
        retry_reasons: Collection[ReasonCode], context_prefix: str,
    ) -> tuple[int, int]:
        """Refresh unleased needs_fix issue specifications and return (refreshed, released).

        The caller provides its context marker in the acceptance list and the subset of
        issue-rewrite reasons eligible for immediate retry when that context first appears.
        Releasing a corrected specification preserves the previous failure and its retry count.
        Adopted pull requests belong to the adoption path. Spec-only updates preserve the failure
        age and history. When a row is requeued, both changes commit together.
        """
        if not context_prefix.strip():
            raise ValueError("specification refresh requires a context prefix")
        rewrite_codes = {reason for reason, (_, then) in REASONS.items() if then == "to_agent: rewrite"}
        if unsupported := set(retry_reasons) - rewrite_codes:
            raise ValueError("not issue rewrite reasons: " + ", ".join(sorted(unsupported)))
        if any("adopt" in spec for spec in fresh.values()):
            raise ValueError("specification refresh cannot adopt a pull request")
        if not fresh:
            return 0, 0

        def has_context(specification: dict[str, Any]) -> bool:
            acceptance: object = specification.get("acceptance")
            return isinstance(acceptance, list) and any(
                isinstance(entry, str) and entry.startswith(context_prefix)
                for entry in cast(list[object], acceptance)
            )

        def held_code(reason: str) -> ReasonCode:
            if not reason.startswith(TO_AGENT + ": "):
                return code(reason)
            # A historical stop already carries its code, even if its action has changed.
            recorded, separator, _ = reason.partition(" (")[2].partition("): ")
            return recorded if separator and recorded in REASONS else OTHER

        keys = list(fresh)
        with self._cursor() as cur:
            cur.execute("""
                WITH candidates AS (
                  SELECT l.repo,l.issue,l.specification AS previous,f.spec
                  FROM praxis.issue_ledger l
                  JOIN unnest(%s::text[],%s::int[],%s::jsonb[]) AS f(repo,issue,spec) USING (repo,issue)
                  WHERE l.engine=%s AND l.stage='needs_fix' AND l.holder='' AND l.lease_until IS NULL
                    AND l.replacement IS NULL
                    AND NOT l.specification ? 'adopt' AND l.specification IS DISTINCT FROM f.spec
                  ORDER BY l.repo,l.issue FOR UPDATE OF l
                )
                UPDATE praxis.issue_ledger l SET specification=f.spec
                FROM candidates f WHERE l.repo=f.repo AND l.issue=f.issue
                RETURNING l.repo,l.issue,l.reason,l.claim_token,l.specification,f.previous""",
                ([repo for repo, _ in keys], [issue for _, issue in keys],
                 [Json(fresh[key]) for key in keys], ENGINE))
            rows = [dict(row) for row in cur.fetchall()]
            eligible = [row for row in rows if held_code(row["reason"]) in retry_reasons
                        and has_context(row["specification"]) and not has_context(row["previous"])]
            released = self._requeue_ready(eligible, reason="specification refreshed", cursor=cur)
            return len(rows), released

    def requeue_outcomes(self, keys: list[tuple[str, int]], *, reason: str, now: datetime, environment: str,
                         before: datetime) -> RequeueOutcome:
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

        Only a failure written before ``before`` is acted on, so a failure written while this pass
        runs is left for the next one (`_rewrite` guards the rest). ``before`` has no default: each
        caller passes its own pass instant, so a retry is requeued by the next intake pass, never
        held to the next sweep day. The former default (the sweep day's start) held a same-day
        failure for up to a day; intake and the canary already passed their instant, and the day's
        figures count each attempt by its own run row, so it was a second, unused rule.
        """
        if not keys:
            return RequeueOutcome()
        if not reason.strip():
            raise ValueError("requeue requires a reason")
        classified = self._classified(keys, before, environment, now)
        self._rewrite("SET hold=s.why::jsonb",
                      [(r, json.dumps(hold)) for r, _, _, hold in classified if hold], before)
        acted: list[tuple[dict[str, Any], ActionKind, ReasonCode]] = [
            (r, then, c) for r, then, c, hold in classified if not hold]
        stop = [(r, stopped(then, c, r["reason"], adopted=r["adopted"]))
                for r, then, c in acted if requeue_bucket(then) == "stop"]
        stop_reason = "SET reason=s.why,updated_at=now()"
        self._rewrite(stop_reason + """,history=l.history || jsonb_build_array(jsonb_build_object(
                          'stage','adopt_stopped','at',now(),'reason',s.why,'reason_code','adopt_stopped'))""",
                      [s for s in stop if s[0]["adopted"]], before)
        agent_jobs = self._rewrite(stop_reason, [s for s in stop if not s[0]["adopted"]], before)
        ready = self._requeue_ready(
            [r for r, then, _ in acted if requeue_bucket(then) == "requeue"], reason=reason, before=before)
        return RequeueOutcome(ready=ready, agent_jobs=len(agent_jobs))

    def recover_needs_fix(
        self, keys: Collection[tuple[str, int]], *, reason: str, eligible: Callable[[dict[str, Any]], bool],
    ) -> set[tuple[str, int]]:
        """Release eligible ordinary rows once per audit reason, under the ledger's row locks."""
        if not reason.strip():
            raise ValueError("recovery requires an audit reason")
        if not keys:
            return set()
        ordered = sorted(set(keys))
        with self._cursor() as cur:
            cur.execute("""
                SELECT l.* FROM praxis.issue_ledger l
                JOIN unnest(%s::text[], %s::int[]) AS k(repo, issue) USING (repo, issue)
                WHERE l.engine=%s AND l.stage='needs_fix' AND l.holder='' AND l.lease_until IS NULL
                  AND l.replacement IS NULL AND NOT l.specification ? 'adopt'
                  AND NOT l.history @> jsonb_build_array(jsonb_build_object('reason', %s::text))
                ORDER BY l.repo,l.issue FOR UPDATE OF l
                """, ([repo for repo, _ in ordered], [issue for _, issue in ordered], ENGINE, reason))
            chosen = [dict(row) for row in cur.fetchall() if eligible(dict(row))]
            self._requeue_ready(chosen, reason=reason, cursor=cur)
            return {(row["repo"], row["issue"]) for row in chosen}

    def _requeue_ready(self, rows: list[dict[str, Any]], *, reason: str,
                       before: datetime | None = None, cursor: RealDictCursor | None = None) -> int:
        return len(self._rewrite("""SET stage='ready',reason=s.why,updated_at=now(),since=now(),
              chain_error=false,done_at=NULL,claim_token='',hold='{}'::jsonb,history=l.history
              || jsonb_build_array(jsonb_build_object('stage','ready','at',now(),'reason',s.why,
                                                    'from','needs_fix','held_reason',s.was))""",
                                 [(row, reason) for row in rows], before, cursor=cursor))

    def stale_needs_fix(self, *, before: datetime, environment: str, now: datetime,
                        tracker_key: str | None = None) -> int:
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
        seen it eligible (PR 3057 review).

        With `tracker_key`, only that tracker's rows count: a former tracker's row is never requeued
        (intake requeues only its own tracker's keys), so it is history, never a stalled requeue."""
        return sum(not hold and requeue_bucket(then) == "requeue"
                   for row, then, _, hold in self._classified(None, before, environment, now)
                   if tracker_key is None or row["repo"] == tracker_key or row["adopted"])

    def _classified(self, keys: list[tuple[str, int]] | None, before: datetime, environment: str,
                    now: datetime,
                    ) -> list[tuple[dict[str, Any], ActionKind, ReasonCode, dict[str, Any] | None]]:
        """The one retry-eligibility decision, shared by `requeue_outcomes`, `withdraw` and
        `stale_needs_fix`: each unleased needs_fix row of `keys` (None: every row) failed before
        `before`, other than an agent job, with what it calls for (`action`, or one repair through
        the checked proposal path for a legacy review refusal) and its active backoff hold, if any
        (`backoff`) at `now`."""
        scope = "" if keys is None else "AND (repo,issue) IN (SELECT * FROM unnest(%s::text[], %s::int[]))"
        rows = self._execute("SELECT repo,issue,reason,history,hold,claim_token,"
                             + LAST_FAILURE_CODE + " AS reason_code,"
                             "specification ? 'adopt' AS adopted," + DRAFT_ATTEMPTS + """ AS attempts
            FROM praxis.issue_ledger
            WHERE engine=%s AND stage='needs_fix' AND holder='' AND lease_until IS NULL
              """ + scope + """ AND updated_at < %s AND reason NOT LIKE %s""",
            (*COUNTED, ENGINE,
             *(() if keys is None else ([k[0] for k in keys], [k[1] for k in keys])),
             before, TO_AGENT + "%"))
        # Give legacy review refusals one repair through the checked proposal path. A review
        # refusal on that path records its contract check, so subsequent requeues leave it parked.
        acted: list[tuple[dict[str, Any], ActionKind, ReasonCode]] = [
            (r, "to_agent: fix", "agent_job_failed") if legacy_proposal_refusal(r)
            else (r, *action(r["reason"], r["attempts"], reason_code=r["reason_code"])) for r in rows
        ]
        return [(r, then, c,
                 backoff(r["history"], now, environment, r["hold"]) if c == BACKOFF_CODE else None)
                for r, then, c in acted]

    def _rewrite(self, assignments: str, rows: list[tuple[dict[str, Any], str]],
                 before: datetime | None, *, cursor: RealDictCursor | None = None) -> list[dict[str, Any]]:
        """Guard against a newer failure with the reason, claim token and read cutoff.

        Refresh supplies the cursor holding its row locks, so it needs no cutoff. Each
        transition locks rows in key order, including when it overlaps a refresh.
        """
        if before is None and cursor is None:
            raise ValueError("an unlocked ledger rewrite requires a cutoff")
        if not rows:
            return []
        cutoff = "AND l.updated_at < %s" if before is not None else ""
        sql = """
            WITH targets AS (
              SELECT l.repo,l.issue,s.why,s.was FROM praxis.issue_ledger l
              JOIN unnest(%s::text[], %s::int[], %s::text[], %s::text[], %s::text[])
                AS s(repo,issue,was,token,why) USING (repo,issue)
              WHERE l.reason=s.was AND l.claim_token=s.token AND l.engine=%s
                AND l.stage='needs_fix' AND l.holder='' AND l.lease_until IS NULL
            """ + cutoff + """
              ORDER BY l.repo,l.issue FOR UPDATE OF l
            )
            UPDATE praxis.issue_ledger AS l """ + assignments + """
            FROM targets s WHERE l.repo=s.repo AND l.issue=s.issue RETURNING l.issue"""
        params = ([r["repo"] for r, _ in rows], [r["issue"] for r, _ in rows], [r["reason"] for r, _ in rows],
                  [r["claim_token"] for r, _ in rows], [why for _, why in rows], ENGINE,
                  *((before,) if before is not None else ()))
        if cursor is None:
            return self._execute(sql, params)
        cursor.execute(sql, params)
        return [dict(row) for row in cursor.fetchall()]
