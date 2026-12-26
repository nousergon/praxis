"""The ledger's schema and the shared SQL fragments its queries are built from."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from praxis.models import marks, words
from praxis.reasons import (
    ACTIVE,
    ADMISSION_REASONS,
    CHECKS_REFUSED,
    ENGINE,
    LANDING_UNCERTAIN,
    NO_RETRY_SPENT,
    REVIEW_REFUSED,
    SETUP_FAILURE,
    TO_AGENT,
    UNCOUNTED_CODES,
)
from praxis.records import (
    COMPLEXITIES,
    VISIBILITIES,
)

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
CLAIM_LOCK_KEY = "praxis.claim:" + ENGINE


#: The one statement part that ends a run, whichever path ends it: a CTE over the claim tokens that
#: the statement's step `{tokens}` returns (as `claim_token`), with two parameters, the run's outcome
#: and reason. Every path that ends a claim writes it in the claim's own statement (a terminal
#: `advance`, `pending_merge`, `unclaim`, `retire`, lease expiry, an orphan's release, a settled or
#: refreshed pull request), so the claim and its run never disagree and the run owes its ending record
#: (`Ledger.publish_ends`). A run keeps the time it first ended; a later ending changes only its
#: outcome, which `run_end_republish` publishes again. A run no path ended is ended by
#: `Ledger.end_unheld_runs` as `RUN_UNENDED` and counted (`runs_unended`).
RUN_ENDS = """ended AS (
              UPDATE praxis.runs r SET doing=e.outcome,outcome=e.outcome,reason=e.reason,last_seen=now(),
                updated_at=now(),ended_at=coalesce(r.ended_at,now())
              FROM (SELECT %s::text AS outcome,%s::text AS reason) e
              WHERE r.run_id IN (SELECT claim_token FROM {tokens}) RETURNING r.run_id)"""
#: A step that does not end its run (a non-terminal `advance`): its run row names the step and reason.
RUN_STEP = """stepped AS (
              UPDATE praxis.runs SET doing=%s,reason=%s,last_seen=now(),updated_at=now()
              WHERE run_id IN (SELECT claim_token FROM advanced) RETURNING run_id)"""
#: The reason code of a run no ending path ended, which `Ledger.end_unheld_runs` ends once the ledger
#: holds no claim for it, and the measurement pass counts (`runs_unended`).
RUN_UNENDED = "run_unended"
#: SQL: an issue run `r` with no ending whose claim no ledger row holds (no row holds its token with a
#: holder: released, settled or claimed again) and so no ending path will end: the one test
#: `Ledger.end_unheld_runs` and the `runs_unended` count both read. A claim whose lease expired still
#: has its holder until lease expiry (`Ledger.recover`) ends it, counted by `claims_past_lease`.
RUN_UNHELD = """(r.kind='issue' AND r.source LIKE 'praxis-%%' AND r.ended_at IS NULL
      AND NOT EXISTS (SELECT 1 FROM praxis.issue_ledger h WHERE h.claim_token=r.run_id AND h.holder<>''))"""


#: SQL: the `reason_code` a withdrawal's history entry records, from intake's reason `{why}`, which
#: leads with its code when it has one (`intake.ContractRefused.reason`): each withdrawal records it,
#: so a count, an alarm or a notice reads the code rather than parsing the reason.
CODED = ("(CASE WHEN split_part({why},': ',1)=ANY(ARRAY[" + ",".join(f"'{r}'" for r in ADMISSION_REASONS)
         + "]) THEN jsonb_build_object('reason_code',split_part({why},': ',1)) ELSE '{{}}'::jsonb END)")
#: A landing that may have opened a pull request nothing records: its reason says the land step's
#: answer was lost (`LANDING_UNCERTAIN`), or its receipt is still this attempt's landing intent
#: (`Ledger.intend_landing`; a lease that expired mid-landing). `resolve_landings` settles these by
#: branch, so a relabel must never readmit one: a fresh attempt could open a second pull request.
UNSETTLED_LANDING = ("(strpos(reason,'" + LANDING_UNCERTAIN + "')>0 OR receipt ? 'branch'"
                     " AND NOT receipt ? 'pull' AND receipt->>'run'=claim_token)")
#: A row `Ledger.stops` may announce: a tracker issue (never an adopted pull request) with no
#: unsettled landing.
ANNOUNCED_ROW = "(NOT specification ? 'adopt' AND NOT " + UNSETTLED_LANDING + ")"
#: The history entry a stop notice is for: the newest entry, or the needs_fix before it when requeue
#: has since sent the row back to ready (`RequeueLedger._requeue_ready`). `Ledger.stops` lists by it
#: and `Ledger.noticed` acknowledges by its time, so a requeue between the two loses no notice.
STOP_ENTRY = ("(CASE WHEN history->-1->>'stage'='ready' AND history->-1->>'from'='needs_fix'"
              " THEN history->-2 ELSE history->-1 END)")
#: Whether a row is held by a worker that is working on it now: claimed, drafted or reviewed
#: (`ACTIVE`). Serve's `working` count (`Ledger.in_flight`).
WORKING = "stage IN (" + ",".join(f"'{s}'" for s in ACTIVE) + ")"
#: A publication verdict applies to one exact specification. A stale verdict requires a fresh
#: check before a public lane can use text that the old verdict never considered.
PUBLICATION_DIGEST = "publication->>'digest'"
PUBLICATION_CURRENT = PUBLICATION_DIGEST + "=md5(specification::text)"
VISIBILITY = ("(CASE WHEN " + PUBLICATION_CURRENT + " THEN publication->>'visibility' "
              "WHEN " + PUBLICATION_DIGEST + " IS NOT NULL THEN 'private' "
              "ELSE specification->>'visibility' END)")
VISIBILITY_REASON = ("(CASE WHEN " + PUBLICATION_CURRENT + " THEN publication->>'reason' "
                     "WHEN " + PUBLICATION_DIGEST + " IS NOT NULL "
                     "THEN 'private: publication verdict is stale' "
                     "ELSE 'intake: the specification visibility' END)")
AGENT_JOBS = ("stage='needs_fix' AND starts_with(reason,'" + TO_AGENT + "') AND NOT specification ? 'adopt'")
PUBLICATION_CANDIDATE = "(stage='ready' OR (" + AGENT_JOBS + "))"
def agent_job(complexities: str, visibilities: str, declined: str) -> str:
    """SQL: this row is an agent job a lane whose job filters are the text[] expressions
    `complexities`, `visibilities` and `declined` may claim: a needs_fix stopped `TO_AGENT`, not an
    adopted pull request (`ADOPT_STOPPED`: no agent action reaches one, so no lane ever claims it),
    that `lane_takes` admits. The one claimability predicate: `claim` takes agent jobs by it and
    `unclaimable_agent_jobs` counts the rows it admits under no lane, so a row claim can never take
    is always counted."""
    return "(" + AGENT_JOBS + " AND " + lane_takes(complexities, visibilities, declined) + ")"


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


#: An agent lane's agent-job filter (`run.agent_lanes`): the complexities it takes jobs at, the
#: visibilities it reads, the marks it declines.
AGENT_FILTER = frozenset({"jobs", "visibility", "decline"})


def agent_filters(lanes: object) -> bool:
    """Whether `lanes` is a sequence of valid agent-job filters (`AGENT_FILTER`)."""
    return isinstance(lanes, (list, tuple)) and all(
        isinstance(lane, Mapping) and frozenset(cast(Mapping[str, object], lane)) == AGENT_FILTER
        and words(list(cast(Mapping[str, Any], lane)["jobs"]), COMPLEXITIES)
        and words(list(cast(Mapping[str, Any], lane)["visibility"]), VISIBILITIES)
        and marks(cast(Mapping[str, Any], lane)["decline"]) for lane in cast(list[object], lanes))


def no_agent_lane(lanes: str) -> str:
    """SQL: no agent-job filter in the JSON array `lanes` (`AGENT_FILTER`) may claim this row as an
    agent job (`agent_job`, the predicate `claim` applies). The one rule for a stranded agent job:
    the daily count (`Ledger.unclaimable_agent_jobs`) and a stop notice's next step (`Ledger.stops`)."""
    return ("NOT EXISTS (SELECT 1 FROM jsonb_array_elements(" + lanes + ") o WHERE "
            + agent_job(lane_field("jobs"), lane_field("visibility"), lane_field("decline")) + ")")


def no_drafter(rows: str, *, visibility: str = VISIBILITY, unless: str = "false") -> str:
    """SQL: no drafting row in the JSON array `rows` (`DRAFTING_ROW`) may ever take this row by
    `lane_takes`, counting none for which the SQL condition `unless` (over row `o`) holds. The one
    rule for "only this lane may draft it" and "an earlier lane may draft it": `claim` lets a lane
    retry its own failure only when no other drafter with a free slot takes the item (`MAY_RETRY`,
    its `unless` the `SLOTS_FULL` lanes), and take an item only when no
    lane before it in the drafting chain takes it (`claim`'s `before`); and the one rule for
    "nothing may draft it": intake refuses an item no row takes (`Ledger.undraftable`). Static rows
    only: a gated, busy or spent drafter still takes the item, unless the caller passed it over
    or `unless` holds for it."""
    return ("NOT EXISTS (SELECT 1 FROM jsonb_array_elements(" + rows + ") o WHERE "
            + lane_takes(lane_field("draft"), lane_field("visibility"), lane_field("decline"), visibility)
            + " AND NOT (" + unless + "))")


#: The claim's ready-row rules, each one fragment over the candidate row `c`, so `claim` and the idle
#: pass's account of why it took nothing (`Ledger.unclaimable_reasons`) apply the same SQL and can
#: never drift. Each names its parameters, in order.
#: Whether drafting row `o`'s lane has no free worker slot now: the live claims it drafts (a row of
#: this engine in a working stage, `ACTIVE`, under a live lease, whose run records the lane) are as
#: many as its configured slots, the JSON object `slots` (`runner.slots`: lane to count). A lane the
#: object does not name has none. With no object (NULL: the slots are unknown) every lane counts as
#: free, so an item waits for it as before. Parameters: slots, slots.
SLOTS_FULL = ("(%s::jsonb IS NOT NULL AND (SELECT count(*) FROM praxis.issue_ledger w"
              " JOIN praxis.runs r ON r.run_id=w.claim_token WHERE w.engine=c.engine"
              " AND w.stage IN (" + ",".join(f"'{s}'" for s in ACTIVE) + ") AND w.lease_until>now()"
              " AND r.lane=o->>'name')>=coalesce((%s::jsonb->>(o->>'name'))::int,0))")
#: The retry rule: an adoption claim, or this lane did not draft the last counted failure, or (with
#: `retry_own`) no other drafter in `others` (the lanes in tonight's drafting order) that may take it
#: has a free slot now (`SLOTS_FULL`): the last drafter retries its own failure rather than leave it
#: queued behind a busy lane while its own slots idle (2026-12-26: five retries waited on one busy
#: slot while three idled). The attempt budget is the requeue's (`ATTEMPTS`), never the claim's.
#: Parameters: adopting, *COUNTED, lane, retry_own, others, slots, slots.
MAY_RETRY = ("(%s OR " + LAST_DRAFTER + " IS DISTINCT FROM %s OR %s AND "
             + no_drafter("%s::jsonb", unless=SLOTS_FULL) + ")")
#: Whether this lane drafted the last counted failure: a claim that passes `MAY_RETRY` so is a
#: last-drafter retry, recorded on its history entry (`last_drafter_retry`). Parameters: *COUNTED, lane.
LAST_DRAFTER_RETRY = "(" + LAST_DRAFTER + "=%s) IS TRUE"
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
