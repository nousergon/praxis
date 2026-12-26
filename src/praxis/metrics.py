"""The tick's measurement pass: the sweep day's measured columns, the declared alert conditions
and their one evaluator, and the console page record.

Each tick (`host.tick`) reads the ledger, the run and trace tables and the budget meters into one
flat map of facts (`facts`); the names a condition may compare, and their shapes, are the metric
registry (`records.METRICS`). The alert conditions are data: praxis's packaged defaults and the
host file's own (`records.declared_conditions`, validated as the file loads), and `evaluate` is the
only code that decides whether one fires. Missing data is unknown: a registered fact the pass could
not read, or read in another shape, pages its condition's `<name>-unmeasured`. A paged key stays
open in `praxis.alerts_open` until a pass measures its condition and finds it not firing; that pass
sends its clear once. Every page, on any path, is sent by `raise_alerts`, which records its key there
first (`hold`), so no page is ever sent that recovery cannot clear. No model call is made.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as clock_time
from itertools import takewhile
from typing import Any, Protocol, cast

from nousergon_lib import fleet_check_result

from praxis import history
from praxis.budget import Meter, dollar_meter_current, own_calls_since, unpriced_call_usd
from praxis.github import UNAPPROVED_MERGE
from praxis.ledger import Ledger
from praxis.ledger_spend import OWN_CALLS, own_calls_params
from praxis.ledger_sql import ANNOUNCED_ROW, IN_FLIGHT, OF_TRACKER, REQUEST_WAITING, RUN_UNENDED, RUN_UNHELD
from praxis.process import exception_name
from praxis.reasons import (
    AGENT_JOB_FAILED,
    ANNOUNCED,
    BASE_CHECKS_RED,
    ENGINE,
    FILES_BUSY,
    HOLD_UNCONFIRMED,
    ISSUE_STOPS,
    MERGE_STATE_PARKS,
    PERSON_PARKS,
    PROPOSAL_REFUSED,
    REASONS,
    SPEND_LINE_STOPPED,
    SPEND_SHARE_WAIT,
    STOP_NOTICE_WINDOW,
    WITHDRAWN,
    code,
)
from praxis.records import COMPARISONS, METRICS, AlertCondition, MetricsSpec
from praxis.review_findings import review_text
from praxis.sweep_day import run_headline

Row = dict[str, Any]
#: The page is rewritten each tick; the console reads it stale after 1.5 cadences.
CADENCE_MINUTES = 30
SEVERITY = "critical"
#: Needs_fix codes that mean the issue's specification failed, not the draft.
SPECIFICATION_FAILURES = ("spec_blocked", "issue_unclear")
PROPOSAL_REVIEW_REFUSED = "proposal-review-refused"
#: How many of the newest finished items the success rates cover.
SUCCESS_WINDOW = 20
#: Every code an item stops or parks with for a person: a stop only a rewrite resolves, a park that
#: waits on a person and a park about a pull request already opened or merged.
STOP_CODES = tuple(dict.fromkeys((*ISSUE_STOPS, *PERSON_PARKS, *MERGE_STATE_PARKS)))
#: The stops and parks that may have no notice home (`Ledger.stops` announces only `ANNOUNCED` codes
#: on an `ANNOUNCED_ROW`): all of `STOP_CODES` but an unapproved merge, which pages through its own
#: `unapproved_merges` condition.
UNANNOUNCED_CODES = tuple(c for c in STOP_CODES if c != UNAPPROVED_MERGE)
#: How many of the newest landings, stops and parks `same_reason_stop_run` reads; it bounds the read,
#: never the alarm, which pages from a run of a few.
STOP_RUN_SCAN = 50

#: The sweep day's columns this pass owns (`praxis_<name>`); `record` alone writes them. The page's
#: day rows show each but the structured ones (`UNPAGED`).
BIG, FLOAT, JSONB = "bigint", "double precision", "jsonb"
COLUMNS = {
    "claims": BIG, "landed": BIG, "needs_fix": BIG, "chain_errors": BIG, "ledger_items": BIG,
    "turns_total": BIG, "turns_max": BIG, "tokens_out_total": BIG, "tokens_out_max_draft": BIG,
    "max_turn_tokens_out": BIG,
    "max_request_tokens": BIG, "cost_usd": FLOAT, "usd_per_landed": FLOAT, "credit_max_request_bytes": BIG,
    "credit_formerly_refused": BIG, "credit_former_refusals": JSONB, "red_line_drafts": BIG,
    "red_line_outcomes": JSONB, "lint_violations": BIG, "typing_violations": BIG, "cost_gate_findings": BIG,
    "intake_defaults": JSONB, "claim_to_landing_p50_s": FLOAT, "output_limit_hits": JSONB,
    "stale_needs_fix": BIG, "pending_unread_max_s": BIG, "last20_finished": BIG, "last20_landed": BIG,
    "last20_first_attempt": BIG, "last20_final_pct": FLOAT, "last20_first_attempt_pct": FLOAT,
    "waiting_for_person": BIG, "waiting_for_person_oldest_h": FLOAT,
    "state_bytes": BIG, "disk_used_pct": FLOAT, "disk_freed_bytes": BIG, "disk_roots": JSONB,
    "family": JSONB, "alert_intake": JSONB,
    "gate_busy": BIG, "landed_per_claim": FLOAT, "gate_busy_share": FLOAT, "gate_wait_p50_s": FLOAT,
    "gate_wait_max_s": FLOAT, "gate_runs_per_claim": FLOAT,
}
#: The structured columns the page's day rows leave out: the family map, the alert intake step's
#: report and each measured root's size and largest entries (the page's `disk` rows show the newest
#: pass's).
UNPAGED = frozenset({"disk_roots", "family", "alert_intake"})
#: The alert keys paged and not yet cleared: current state, not a day's measure, so one table not keyed
#: by day. `source` is the page's own (`<spec source>:<condition>`); `opened_at` is when it was first
#: paged. Written only by `hold` (before a page) and `clear` (after the transport accepted the clear).
#: It starts empty on install: no released version stored open alerts anywhere else (praxis#213
#: introduces the first storage), so there is nothing to carry over.
OPEN_TABLE = """CREATE TABLE IF NOT EXISTS praxis.alerts_open (
    key text PRIMARY KEY, source text NOT NULL, opened_at timestamptz NOT NULL);
"""
#: The name an unmeasured fact pages its condition under.
UNMEASURED = "-unmeasured"
#: Columns that keep the day's largest reading rather than the last pass's.
DAY_MAX = frozenset({"pending_unread_max_s", "disk_used_pct"})
#: Columns that add each pass's reading to the day's (the retention pass's bytes freed).
DAY_SUM = frozenset({"disk_freed_bytes"})
#: Stamped by `record`, or copied from the engine's daily record (`runner_metrics`).
DERIVED = {"metrics_at": "timestamptz", "package_lines": BIG}
SCHEMA = "".join(f"ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS {name} {kind};\n" for name, kind in (
    ("red_line", "text"), ("lint_violations", "integer"), ("typing_violations", "integer"),
    ("cost_gate_findings", "integer"))) + "ALTER TABLE praxis.sweep_day " + ", ".join(
    f"ADD COLUMN IF NOT EXISTS praxis_{name} {kind}" for name, kind in {**DERIVED, **COLUMNS}.items()) \
    + ";\n" + OPEN_TABLE
PAGE_COLUMNS = ", ".join(f"praxis_{name}" for name in [*DERIVED, *(c for c in COLUMNS if c not in UNPAGED)])

#: Whether an item at stage `{o}.stage` whose ledger row is `{r}` is held for a person: Praxis's own
#: pull request at pending_merge (never an adopted one) that `policy.hands_merge` would not hand to
#: GitHub's merge (its receipt does not both ask to merge and record an empty red-line list; none
#: recorded is red line 3), so only a person moves it. The one home of the hold in this pass's reads:
#: the count of pull requests waiting for a person (`pending_person`) and the stall's queue, which
#: leaves them out.
HELD_FOR_PERSON = """({o}.stage='pending_merge' AND NOT {r}.specification ? 'adopt'
      AND NOT ({r}.receipt->>'auto_merge' IS NOT DISTINCT FROM 'true'
        AND {r}.receipt->'red_lines' IS NOT DISTINCT FROM '[]'::jsonb))"""
#: When a row at pending_merge last entered that stage: its newest such history entry, else its update.
PENDING_ENTERED = """coalesce((SELECT max((h->>'at')::timestamptz)
          FROM jsonb_array_elements(history) h WHERE h->>'stage'='pending_merge'), updated_at) entered"""
#: Every engine issue run started in [start, end).
RUNS = "FROM praxis.runs WHERE kind='issue' AND source LIKE 'praxis-%%' AND started_at>=%s AND started_at<%s"
QUERIES = {
    "day": f"""SELECT count(*) claims, count(*) FILTER (WHERE outcome='landed') landed,
        count(*) FILTER (WHERE outcome='needs_fix') needs_fix,
        count(*) FILTER (WHERE outcome='gate_busy') gate_busy, sum(turns) turns_total,
        max(turns) turns_max, sum(tokens_out) tokens_out_total, max(tokens_out) tokens_out_max_draft,
        max(max_turn_tokens_out) max_turn_tokens_out, max(max_request_tokens) max_request_tokens,
        sum(cost_usd) cost_usd, count(*) FILTER (WHERE coalesce(red_line,'')<>'') red_line_drafts,
        sum(lint_violations) FILTER (WHERE outcome='landed') lint_violations,
        sum(typing_violations) FILTER (WHERE outcome='landed') typing_violations,
        sum(cost_gate_findings) FILTER (WHERE outcome='landed') cost_gate_findings,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM ended_at-started_at))
          FILTER (WHERE outcome='landed') claim_to_landing_p50_s {RUNS}""",
    "families": f"""SELECT coalesce(family,'unknown') name, count(*) drafts,
        count(*) FILTER (WHERE outcome='landed') landed, sum(cost_usd) cost_usd {RUNS} GROUP BY 1""",
    "red_lines": f"""SELECT coalesce(outcome,'open') name, count(*) n {RUNS}
        AND coalesce(red_line,'')<>'' GROUP BY 1""",
    "output_limit_hits": f"""SELECT coalesce(family,'unknown') name, count(*) n {RUNS}
        AND reason LIKE '%%hit the output token limit%%' GROUP BY 1""",
    "drafts": f"""SELECT reason, turns IS NOT NULL traced, count(*) n {RUNS}
        AND (turns IS NOT NULL OR outcome='needs_fix') GROUP BY 1, 2""",
    "lanes": f"""SELECT lane name, sum(cost_usd) usd, count(*) FILTER (WHERE outcome='landed') landed {RUNS}
        GROUP BY 1""",
    "setup_holds": f"SELECT reason {RUNS} AND outcome='setup_hold' ORDER BY ended_at DESC",
    #: Claims a budget stopped, by `<lane>:<stop>`: unclaimed before the first call because the
    #: draft's share of its line could not fit it (`spend_share_wait`) or for any other budget or
    #: credit refusal (`budget_stop`), or a draft stopped at its line after calls (`spend_line_stopped`).
    "spend_stops": """SELECT lane||':'||CASE WHEN outcome='needs_fix' THEN %s
          WHEN reason=%s THEN 'spend_share_wait' ELSE outcome END name,
        count(*) n FROM praxis.runs WHERE kind='issue' AND source LIKE 'praxis-%%'
        AND ended_at>=%s AND ended_at<%s
        AND (outcome='budget_stop' OR (outcome='needs_fix' AND reason ~ %s)) GROUP BY 1""",
    #: Pull requests settled `reasons.BASE_CHECKS_RED` in the window, by target repository (the code
    #: repository whose base is red, not the tracker key `runs.repo` holds), with the newest reason,
    #: which names the red checks: each failed outside the change, so the item went back uncounted (its
    #: repeat counted). Read from the runs, since the item leaves needs_fix at once and `needs_fix_24h`
    #: never sees it.
    "base_checks_red": """SELECT coalesce(nullif(l.specification->>'target_repo',''),r.repo) name,
        count(*) n, (array_agg(r.reason ORDER BY r.ended_at DESC))[1] newest
        FROM praxis.runs r LEFT JOIN praxis.issue_ledger l ON l.repo=r.repo AND l.issue=r.issue
          AND l.engine=%s
        WHERE r.kind='issue' AND r.source LIKE 'praxis-%%' AND r.ended_at>=%s AND r.ended_at<%s
          AND r.outcome='needs_fix' AND r.reason ~ %s GROUP BY 1 ORDER BY 1""",
    "intake_defaults": """SELECT d name, count(*) n FROM praxis.issue_ledger,
        jsonb_array_elements_text(coalesce(specification->'defaults','[]'::jsonb)) d
        WHERE engine=%s AND (history->0->>'at')::timestamptz>=%s AND (history->0->>'at')::timestamptz<%s
        GROUP BY 1""",
    "chain_errors": """SELECT count(*) n FROM praxis.issue_ledger WHERE engine=%s AND chain_error
        AND done_at>=%s AND done_at<%s""",
    "unbalanced": """SELECT repo||'#'||issue item, stage, latest.history_stage
        FROM praxis.issue_ledger
        LEFT JOIN LATERAL (
            SELECT CASE WHEN h->>'stage' IN ('readmitted', 'adopt_stopped') THEN 'needs_fix'
                ELSE h->>'stage' END AS history_stage
            FROM jsonb_array_elements(history) WITH ORDINALITY AS entry(h, position)
            WHERE h ? 'stage' ORDER BY position DESC LIMIT 1
        ) latest ON true
        WHERE engine=%s AND stage IS DISTINCT FROM latest.history_stage ORDER BY repo, issue""",
    "items": """SELECT count(*) AS current_count,
        (SELECT praxis_ledger_items FROM praxis.sweep_day
         WHERE day<%s AND praxis_ledger_items IS NOT NULL ORDER BY day DESC LIMIT 1) AS previous_count
        FROM praxis.issue_ledger WHERE engine=%s""",
    #: The items at needs_fix now that reached it in the window: one per item, as the conditions on
    #: `needs_fix_24h` name them (counting each failed run counted an item retried twice three times).
    "needs_fix": """SELECT reason FROM praxis.issue_ledger WHERE engine=%s AND stage='needs_fix'
        AND done_at>=%s AND done_at<%s""",
    #: Items the chain broke on, or whose gate answered with a structured code, by that code; a
    #: refused or failed credential by `credential_<outcome>:<helper reason>` (`run.chain_error`).
    #: The landing gate's newest stored run record (`test_gate_runs`, environment `praxis`, the
    #: operator's table: absent there, its freshness is unknown).
    "gate_runs": """SELECT max(observed_at::timestamptz) newest FROM test_gate_runs
        WHERE environment='praxis'""",
    #: The sweep day's landing gate runs (`test_gate_runs`, environment `praxis`), a permit expiry
    #: included (`gate.judge`): how many, the seconds they held a permit (each run's time less its
    #: queue), and their queue's median and longest wait.
    "gate_day": """SELECT count(*) runs, coalesce(sum(seconds - coalesce(queue_seconds, 0)), 0) held_s,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY queue_seconds) wait_p50_s, max(queue_seconds) wait_max_s
        FROM test_gate_runs WHERE environment='praxis' AND observed_at::timestamptz>=%s
        AND observed_at::timestamptz<%s""",
    "chain": """SELECT reason, coalesce(history->-1->'evidence'->>'gate_reason_code',
          history->-1->'evidence'->>'gate_refusal',
          'credential_' || (history->-1->'evidence'->'credential_failure'->>'outcome') || ':'
            || (history->-1->'evidence'->'credential_failure'->>'reason')) code FROM praxis.issue_ledger
        WHERE engine=%s AND done_at>=%s AND done_at<%s
          AND (chain_error OR history->-1->'evidence' ?| array['gate_reason_code', 'gate_refusal'])""",
    #: The ledger's own settlement: the newest landing and live claims past their lease.
    "waits": """SELECT
        (SELECT max(done_at) FROM praxis.issue_ledger WHERE engine=%s AND stage='landed') landed,
        (SELECT count(*) FROM praxis.issue_ledger WHERE engine=%s AND lease_until<now()) past_lease""",
    #: Runs the ledger ended over an hour ago whose ending record is still unpublished
    #: (`Ledger.publish_ends`, every pass): their last record may still read 'working'.
    "run_ends_unpublished": """SELECT key item, outcome FROM praxis.runs WHERE kind='issue'
        AND ended_at<now()-interval '1 hour' AND end_published_at IS NULL ORDER BY ended_at""",
    #: Runs no ending path ended: ended in 24 hours by the pass's backstop (`Ledger.end_unheld_runs`,
    #: reason `RUN_UNENDED`), or still open over an hour after the ledger took back their claim,
    #: which only a pass that never ran leaves. Their last record read 'working' until then.
    "runs_unended": """SELECT r.key item,
        CASE WHEN r.ended_at IS NULL THEN 'open' ELSE 'ended by the pass' END state
        FROM praxis.runs r WHERE """ + RUN_UNHELD + """ AND r.last_seen<now()-interval '1 hour'
        OR r.kind='issue' AND starts_with(r.reason,%s) AND r.ended_at>now()-interval '24 hours'
        ORDER BY r.last_seen""",
    #: The configured tracker's queue now: items ready to claim (intake admits only an item some
    #: lane may draft; a busy-file hold or a route backoff is transient, so not subtracted), items
    #: in flight (`ledger_sql.IN_FLIGHT`) Praxis can still move, and those held for a person
    #: (`HELD_FOR_PERSON`), counted apart. One waiting on GitHub's merge queue is in flight.
    "queue": """SELECT count(*) FILTER (WHERE stage='ready' AND holder='' AND lease_until IS NULL) ready,
        count(*) FILTER (WHERE """ + IN_FLIGHT.format(o="o") + """
          AND NOT """ + HELD_FOR_PERSON.format(o="o", r="o") + """) in_flight,
        count(*) FILTER (WHERE """ + HELD_FOR_PERSON.format(o="o", r="o") + """) held
        FROM praxis.issue_ledger o WHERE engine=%s AND """ + OF_TRACKER,
    #: The count of waiting work (ready, or in flight and not held for a person, as `queue` counts
    #: it) after each moment any item changed stage, oldest first, rebuilt from the items' history
    #: (the one record of every stage change), so how long work has waited is read from the ledger,
    #: never from state the pass carries between ticks. History records no receipt, so a
    #: pending_merge entry is held by its row's receipt, the latest landing's.
    "queue_timeline": """SELECT at, sum(dw) OVER t waiting FROM (
          SELECT at, sum(w - coalesce(pw, 0)) dw FROM (
            SELECT at, w, lag(w) OVER p pw FROM (
              SELECT l.repo, l.issue, x.i, (x.h->>'at')::timestamptz at,
                ((o.stage='ready' OR """ + IN_FLIGHT.format(o="o") + """)
                  AND NOT """ + HELD_FOR_PERSON.format(o="o", r="l") + """)::int w
              FROM praxis.issue_ledger l, jsonb_array_elements(l.history) WITH ORDINALITY x(h, i),
                LATERAL (SELECT x.h->>'stage' stage, x.h->>'reason' reason) o
              WHERE l.engine=%s AND x.h ? 'stage' AND """ + OF_TRACKER + """) e
            WINDOW p AS (PARTITION BY repo, issue ORDER BY i)) d GROUP BY at) g
        WINDOW t AS (ORDER BY at) ORDER BY at""",
    #: Each current stop or park no tracker notice reaches, by `<item> <code>`: an adopted pull
    #: request, an unsettled landing or a code `Ledger.stops` never announces (`merge_unknown`).
    "unannounced": """SELECT repo||'#'||issue||' '||(history->-1->>'reason_code') name, 1 n
        FROM praxis.issue_ledger WHERE engine=%s AND stage='needs_fix' AND holder='' AND lease_until IS NULL
          AND history->-1->>'stage'=stage AND history->-1->>'reason_code'=ANY(%s)
          AND NOT (history->-1->>'reason_code'=ANY(%s) AND """ + ANNOUNCED_ROW + """)
          AND updated_at>=now()-%s""",
    #: The newest landings, stops and parks (`STOP_CODES`), newest first, each at the moment it
    #: reached that stage: a stop or park by its notice key, the code `Ledger.stops` announces.
    "stop_run": """SELECT repo||'#'||issue item,
          CASE WHEN stage IN ('landed','found_done') THEN 'landed' ELSE history->-1->>'reason_code' END code,
          CASE WHEN stage IN ('landed','found_done') THEN done_at
            ELSE (history->-1->>'at')::timestamptz END at
        FROM praxis.issue_ledger WHERE engine=%s AND (stage IN ('landed','found_done')
          OR stage IN ('needs_fix',%s) AND history->-1->>'stage'=stage
            AND history->-1->>'reason_code'=ANY(%s))
        ORDER BY at DESC NULLS LAST, item LIMIT %s""",
    #: The newest finished items (landed, found done, refiled, or stopped with no retry left
    #: (`reasons.ISSUE_STOPS`)): how many landed, and how many landed at the first attempt (one claim,
    #: one draft, never at needs_fix).
    "success": """SELECT count(*) finished, count(*) FILTER (WHERE stage IN ('landed','found_done')) landed,
        count(*) FILTER (WHERE stage IN ('landed','found_done') AND claims=1 AND drafts<=1 AND fixes=0)
          first_attempt
        FROM (SELECT stage,
            (SELECT count(*) FROM jsonb_array_elements(history) h WHERE h->>'stage'='claimed') claims,
            (SELECT count(*) FROM jsonb_array_elements(history) h WHERE h->>'stage'='drafted') drafts,
            (SELECT count(*) FROM jsonb_array_elements(history) h WHERE h->>'stage'='needs_fix') fixes
          FROM praxis.issue_ledger WHERE engine=%s AND (stage IN ('landed','found_done','refiled')
            OR stage='needs_fix' AND history->-1->>'stage'='needs_fix'
              AND history->-1->>'reason_code'=ANY(%s))
          ORDER BY done_at DESC NULLS LAST, updated_at DESC LIMIT %s) f""",
    #: Items that reached `landed` or `found_done` within a window (the previous sweep day): a
    #: failed attempt or a stop is not a completion.
    "completed": """SELECT count(DISTINCT (l.repo, l.issue)) n
        FROM praxis.issue_ledger l, jsonb_array_elements(l.history) h
        WHERE l.engine=%s AND h->>'stage' IN ('landed','found_done')
          AND (h->>'at')::timestamptz>=%s AND (h->>'at')::timestamptz<%s""",
    #: Items admissible within a window: ready at some moment of it (a ready entry before its end
    #: whose stretch reached its start, since no later stage entry came before the start).
    "supply": """SELECT count(*) n FROM praxis.issue_ledger l WHERE l.engine=%s AND EXISTS (
        SELECT 1 FROM jsonb_array_elements(l.history) WITH ORDINALITY x(h, i)
        WHERE h->>'stage'='ready' AND (h->>'at')::timestamptz<%s AND NOT EXISTS (
          SELECT 1 FROM jsonb_array_elements(l.history) WITH ORDINALITY y(g, j)
          WHERE y.j>x.i AND g ? 'stage' AND (g->>'at')::timestamptz<%s))""",
    #: Every needs_fix entry within a window, by its reason, an item's every failed attempt counted.
    "failures": """SELECT h->>'reason' reason FROM praxis.issue_ledger l, jsonb_array_elements(l.history) h
        WHERE l.engine=%s AND h->>'stage'='needs_fix'
          AND (h->>'at')::timestamptz>=%s AND (h->>'at')::timestamptz<%s""",
    #: The oldest item at pending_merge, since its newest entry into that stage.
    "pending": """SELECT repo||'#'||issue item, """ + PENDING_ENTERED + """
        FROM praxis.issue_ledger WHERE engine=%s AND stage='pending_merge' ORDER BY 2 LIMIT 1""",
    #: Reaction latency: the longest any pull request at pending_merge has gone without GitHub
    #: answering a claim pass's read (`Ledger.settle_merges` stamps `answered`; a failed read stamps
    #: only its attempt), since it last entered the stage if never answered. A red check or a merge
    #: is acted on no later than this after GitHub reports it.
    "unread": """SELECT coalesce(max(extract(epoch FROM %s - coalesce((receipt->>'answered')::timestamptz,
          (SELECT max((h->>'at')::timestamptz) FROM jsonb_array_elements(history) h
            WHERE h->>'stage'='pending_merge'), updated_at))), 0) seconds
        FROM praxis.issue_ledger WHERE engine=%s AND stage='pending_merge'""",
    #: The same, among Praxis's own pull requests handed to GitHub's auto-merge (no red line, no
    #: adoption): these merge with no person, so a long wait is a stuck merge, not a review.
    #: The review request that has waited longest for a verdict or a cancellation (`review_request`).
    "review_waiting": """SELECT repo||'#'||pull||' r'||round item, requested_at entered
        FROM praxis.review_requests WHERE """ + REQUEST_WAITING + """ ORDER BY requested_at LIMIT 1""",
    "pending_armed": """SELECT repo||'#'||issue item, """ + PENDING_ENTERED + """
        FROM praxis.issue_ledger WHERE engine=%s AND stage='pending_merge'
          AND receipt->>'auto_merge'='true' AND receipt->'red_lines'='[]'::jsonb
          AND NOT specification ? 'adopt' ORDER BY 2 LIMIT 1""",
    #: Praxis's own pull requests at pending_merge held for a person (`HELD_FOR_PERSON`: a red line,
    #: or a landing that did not ask to merge), oldest first. 2026-12-24: such pull requests waited
    #: with nothing telling anyone.
    "pending_person": """SELECT repo||'#'||issue item, """ + PENDING_ENTERED + """
        FROM praxis.issue_ledger o WHERE engine=%s AND """ + HELD_FOR_PERSON.format(o="o", r="o") + """
        ORDER BY 2, 1""",
    #: Pull requests waiting at pending_merge whose last state pass could not get GitHub to confirm
    #: the hold (`github.HoldUnconfirmed`): a red line GitHub may still merge on its own.
    "hold_unconfirmed": """SELECT repo||'#'||issue item FROM praxis.issue_ledger
        WHERE engine=%s AND stage='pending_merge' AND reason=%s ORDER BY repo,issue""",
    #: Items parked because GitHub merged a pull request Praxis held for a person (`github.hold`).
    "unapproved_merges": """SELECT repo||'#'||issue item FROM praxis.issue_ledger
        WHERE engine=%s AND stage='needs_fix' AND starts_with(reason,%s) ORDER BY repo,issue""",
    #: Each ready item `Ledger.claim` skips because an item in flight writes one of its Files (or
    #: either declares none), as `Ledger.hold_busy` recorded it on the item: its one home.
    "files_busy": """SELECT repo||'#'||issue item, hold->>'blocker' blocker, hold->>'stage' stage,
          hold->>'pull' pull, hold->'paths' paths, hold->>'since' since
        FROM praxis.issue_ledger WHERE engine=%s AND stage='ready' AND hold->>'code'=%s
        ORDER BY since,item""",
    "runner": """SELECT day, runner_metrics FROM praxis.sweep_day WHERE day<=%s
        AND runner_metrics IS NOT NULL ORDER BY day DESC LIMIT 1""",
    "line_spend": "SELECT " + OWN_CALLS,
    #: Each spend meter's unpriced-call figure and call sources, as admission last counted them
    #: (`Ledger.record_selection`).
    #: Each lane's latest idle-pass account of why it claimed no ready row, by drafter and first
    #: claim rule failed (`Runner.explain_idle`), if written within the window.
    "unclaimable": """SELECT lane name, entry->'reasons' reasons FROM praxis.sweep_day,
          jsonb_each(budget_metrics->'unclaimable') u(lane, entry)
        WHERE day=(SELECT max(day) FROM praxis.sweep_day WHERE budget_metrics ? 'unclaimable')
          AND (entry->>'at')::timestamptz>=%s ORDER BY lane""",
    "unpriced": """SELECT budget_metrics->'unpriced_call_usd' figures, budget_metrics->'line_sources' sources
        FROM praxis.sweep_day WHERE budget_metrics ? 'unpriced_call_usd' ORDER BY day DESC LIMIT 1""",
    "credit": """SELECT max((evidence->>'request_bytes')::bigint) max_bytes,
        count(*) FILTER (WHERE jsonb_array_length(coalesce(evidence->'former_refusals','[]'::jsonb))>0)
          refused FROM claude_api_credit_calls WHERE started_at>=%s AND started_at<%s""",
    "credit_reasons": """SELECT reason name, count(*) n FROM claude_api_credit_calls,
        jsonb_array_elements_text(coalesce(evidence->'former_refusals','[]'::jsonb)) reason
        WHERE started_at>=%s AND started_at<%s GROUP BY 1""",
}
PAGE_QUERIES = {
    "day": f"""SELECT day, {PAGE_COLUMNS} FROM praxis.sweep_day WHERE praxis_metrics_at IS NOT NULL
        ORDER BY day DESC LIMIT 14""",
    "run": """SELECT run_id, repo||'#'||issue AS item, lane, family, outcome, reason, turns, tokens_out,
        reasoning_tokens_out, max_turn_tokens_out, max_request_tokens, cost_usd, call_count, red_line,
        lint_violations, typing_violations, cost_gate_findings, started_at, ended_at,
        (SELECT h->'evidence'->'review_failure' FROM praxis.issue_ledger l, jsonb_array_elements(l.history) h
          WHERE l.repo=r.repo AND l.issue=r.issue AND h->>'run'=r.run_id
            AND h->'evidence' ? 'review_failure' LIMIT 1) review_failure
        FROM praxis.runs r WHERE kind='issue' AND source LIKE 'praxis-%%'
        ORDER BY started_at DESC LIMIT 60""",
    "policy": """SELECT * FROM praxis.model_policy WHERE policy_sha=(SELECT policy_sha
        FROM praxis.model_policy GROUP BY policy_sha ORDER BY max(written_at) DESC, policy_sha DESC LIMIT 1)
        ORDER BY model, visibility, complexity""",
    "policy-review": """SELECT run_id, repo||'#'||issue AS item, lane AS drafter, reviewer, family,
        policy_rule, policy_sha, updated_at FROM praxis.runs WHERE reviewer<>''
        ORDER BY updated_at DESC, run_id DESC LIMIT 50""",
    "policy-wait": """SELECT budget_metrics->'no_reviewer_waits' waits, budget_metrics->'selection' selection
        FROM praxis.sweep_day ORDER BY day DESC LIMIT 1""",
}
#: Each runs row's report-only measures, from the newest check evidence that names the run.
RUN_MEASURES = """UPDATE praxis.runs r SET red_line=m.v->>'red_line', lint_violations=(m.v->>'lint')::int,
    typing_violations=(m.v->>'typing')::int, cost_gate_findings=(m.v->>'cost_gate')::int
  FROM (SELECT DISTINCT ON (h->>'run') h->>'run' run,
          coalesce(h->'evidence'->'measures', h->'evidence'->'check'->'measures') v
        FROM praxis.issue_ledger l, jsonb_array_elements(l.history) h
        WHERE l.engine=%s AND l.updated_at > now() - interval '3 days' AND h ? 'run'
          AND coalesce(h->'evidence'->'measures', h->'evidence'->'check'->'measures') IS NOT NULL
        ORDER BY h->>'run', (h->>'at')::timestamptz DESC) m
  WHERE r.run_id=m.run AND (r.red_line, r.lint_violations, r.typing_violations, r.cost_gate_findings)
    IS DISTINCT FROM (m.v->>'red_line', (m.v->>'lint')::int, (m.v->>'typing')::int,
      (m.v->>'cost_gate')::int)"""


class Publish(Protocol):
    """`krepis.alerts`: a page per dedup key and window (`publish`), and the terminator of a page
    whose condition recovered (`publish_clear`, paired to the page by its dedup key as identity)."""

    def publish(self, message: str, *, severity: str, source: str, alert_class: str, dedup_key: str,
                dedup_window_min: int) -> object: ...

    def publish_clear(self, message: str, *, identity_key: str, source: str, alert_class: str) -> object: ...


def needs_fix_key(reason: str) -> str:
    """Pure. A needs_fix reason's fact key: the engine's code, or for a parked agent job
    `agent_job_failed:<inner code>`, so a condition can page the inner failure with its own action."""
    if not reason.startswith(AGENT_JOB_FAILED):
        return code(reason)
    inner = reason.removeprefix(AGENT_JOB_FAILED)
    return "agent_job_failed:" + (PROPOSAL_REVIEW_REFUSED if inner.startswith(PROPOSAL_REFUSED)
                                  else code(inner))


def number(value: object) -> bool:
    return type(value) in (int, float)


def plain(value: object) -> object:
    """A Postgres numeric as a JSON number, a time as ISO text, anything else as is."""
    if type(value).__name__ == "Decimal":
        value = float(cast(float, value))
        return int(value) if value.is_integer() else value
    return value.isoformat() if isinstance(value, (date, clock_time)) else value


def cell(value: object) -> object:
    """A page cell: a count map as `name=n; ...` text, a time as ISO text, a number as is."""
    if isinstance(value, dict):
        return "; ".join(f"{k}={v}" for k, v in sorted(cast(dict[str, object], value).items())) or "none"
    return plain(value)


def flatten(prefix: str, value: object, into: dict[str, object]) -> None:
    """Every nested field of a report under its dotted path; a mapping is kept whole too."""
    into[prefix] = value
    if isinstance(value, Mapping):
        for key, inner in cast(Mapping[str, object], value).items():
            flatten(f"{prefix}.{key}", inner, into)


def minutes(now: datetime, since: object) -> int:
    return int((now - datetime.fromisoformat(str(since))).total_seconds() // 60)


def held_since(timeline: list[Row], holds: Callable[[Row], bool]) -> object:
    """Pure. The first moment of the trailing run of `timeline` moments (oldest first) for which
    `holds` is true; the newest moment if that run is empty (the change left no stage entry); None
    for an empty timeline."""
    start = timeline[-1]["at"] if timeline else None
    for moment in reversed(timeline):
        if not holds(moment):
            break
        start = moment["at"]
    return start


def facts(ledger: Ledger, now: datetime, meters: Mapping[str, Meter],
          reports: Mapping[str, Mapping[str, object]], *, tracker_key: str | None = None,
          expected_meters: Collection[str] = (), daily_floor: float | None = None,
          ) -> tuple[dict[str, object], dict[str, str]]:
    """The pass's facts by name, and a detail sentence for some of them. `tracker_key` is the
    configured tracker's (`issue_spec.tracker_key`; None reads every row): a former tracker's rows
    are history, never queue. `daily_floor` is the daily completion floor in force
    (`daily_floor`): the completion fact's detail names supply as the cause when fewer items than it
    were admissible, else the failures."""
    def rows(name: str, *params: object) -> list[Row]:
        return [{k: plain(v) for k, v in row.items()} for row in ledger.execute(QUERIES[name], params)]

    def counts(name: str, *params: object) -> dict[str, object]:
        return {str(r["name"]): r["n"] for r in rows(name, *params)}
    day = ledger.calendar.day(now)
    start, end = ledger.calendar.bounds(day)
    last = (now - timedelta(hours=24), now + timedelta(seconds=1))
    out: dict[str, object] = {}
    detail: dict[str, str] = {}
    for name, report in reports.items():
        flatten(name, report, out)
    out["day"] = rows("day", start, end)[0]
    out["families"] = {str(r.pop("name")): r for r in rows("families", start, end)}
    out["red_lines"] = counts("red_lines", start, end)
    out["output_limit_hits"] = counts("output_limit_hits", start, end)
    out["intake_defaults"] = counts("intake_defaults", ENGINE, start, end)
    out["chain_errors"] = rows("chain_errors", ENGINE, start, end)[0]["n"]
    unbalanced = rows("unbalanced", ENGINE)
    out["ledger_unbalanced"] = len(unbalanced)
    if unbalanced:
        detail["ledger_unbalanced"] = "; ".join(
            f"{r['item']}: row {r['stage']}, "
            + (f"history {r['history_stage']}" if r["history_stage"] is not None else "no history stage")
            for r in unbalanced[:5]) + "."
    items = rows("items", day, ENGINE)[0]
    current, previous = cast(int, items["current_count"]), cast(int | None, items["previous_count"])
    out["ledger_items"] = current
    out["ledger_items_lost"] = max(0, previous - current) if previous is not None else 0
    needs_fix = Counter(needs_fix_key(str(r["reason"])) for r in rows("needs_fix", ENGINE, *last))
    out["needs_fix_24h"] = dict(needs_fix)
    out["chain_24h"] = dict(Counter(str(r["code"] or r["reason"]) for r in rows("chain", ENGINE, *last)))
    # A tick step whose GitHub token was refused or not minted (`host.tick`), by step and reason.
    out["credential_tick"] = {f"{step}:{report['credential']}": 1 for step, report in reports.items()
                              if isinstance(report.get("credential"), str)}
    drafted = Counter[bool]()
    for r in rows("drafts", start, end):
        key = needs_fix_key(str(r["reason"])) if r["reason"] is not None else ""
        spec = key.split(":")[-1] in SPECIFICATION_FAILURES
        drafted[spec] += int(r["n"]) if spec or r["traced"] else 0
    out["specification_failure_pct"] = 100 * drafted[True] / drafted.total() if drafted.total() else 0.0
    out["lane_unlanded_usd"] = {str(r["name"]): r["usd"] for r in rows("lanes", *last)
                                if number(r["usd"]) and not r["landed"]}
    base_red = rows("base_checks_red", ENGINE, *last, REASONS[BASE_CHECKS_RED][0])
    out["base_checks_red_24h"] = {str(r["name"]): r["n"] for r in base_red}
    if base_red:
        detail["base_checks_red_24h"] = "; ".join(f"{r['name']}: {str(r['newest'])[:300]}"
                                                  for r in base_red[:5])
    out["lane_spend_stops_24h"] = counts("spend_stops", SPEND_LINE_STOPPED, SPEND_SHARE_WAIT, *last,
                                         REASONS[SPEND_LINE_STOPPED][0])
    # The newest run of stops and parks sharing one code, unbroken by a landing or another code: one
    # item stopping pages no one (its tracker issue carries the notice); a run is a class failure.
    # Keyed by its code and its first item, so the same run pages once as it grows.
    # A stop or park with no notice home pages alone, as its only notice.
    out["unannounced_stops"] = counts("unannounced", ENGINE, list(UNANNOUNCED_CODES), list(ANNOUNCED),
                                      STOP_NOTICE_WINDOW)
    events = rows("stop_run", ENGINE, WITHDRAWN, list(STOP_CODES), STOP_RUN_SCAN)
    head = events[0]["code"] if events else "landed"
    run = [] if head == "landed" else list(takewhile(lambda e: e["code"] == head, events))
    out["same_reason_stop_run"] = {f"{head} since {run[-1]['item']}": len(run)} if run else {}
    if run:
        detail["same_reason_stop_run"] = (f"{len(run)} items stopped in a row with {head}, newest first: "
                                          + ", ".join(str(e["item"]) for e in run[:10]) + ".")
    holds = [str(r["reason"]) for r in rows("setup_holds", now - timedelta(hours=1), last[1])]
    out["setup_holds_1h"] = dict(Counter(h.split(": ", 2)[1] if ": " in h else "unknown" for h in holds))
    if holds:
        detail["setup_holds_1h"] = f"Newest: {holds[0][:400]}."
    waits = rows("waits", ENGINE, ENGINE)[0]
    out["claims_past_lease"] = waits["past_lease"]
    # Working items whose holding process is gone (`Ledger.orphaned_claims`): serve and every slot
    # release them at once, so any left here means that release is not running.
    orphans = ledger.orphaned_claims()
    out["claims_without_worker"] = len(orphans)
    if orphans:
        detail["claims_without_worker"] = ", ".join(
            f"{r['repo']}#{r['issue']} ({r['stage']})" for r in orphans[:5]) + "."
    # Runs ended in the ledger with no ending record: the console still shows them working.
    unpublished = rows("run_ends_unpublished")
    out["run_ends_unpublished"] = len(unpublished)
    if unpublished:
        detail["run_ends_unpublished"] = ", ".join(
            f"{r['item']} ({r['outcome']})" for r in unpublished[:5]) + "."
    # Runs whose claim ended with no ending written: the path that ended it skipped `RUN_ENDS`.
    unended = rows("runs_unended", RUN_UNENDED + ":")
    out["runs_unended"] = len(unended)
    if unended:
        detail["runs_unended"] = ", ".join(f"{r['item']} ({r['state']})" for r in unended[:5]) + "."
    queue = rows("queue", ENGINE, tracker_key, tracker_key)[0]
    timeline = rows("queue_timeline", ENGINE, tracker_key, tracker_key)
    ready, flying = int(cast(int, queue["ready"])), int(cast(int, queue["in_flight"]))
    held = int(cast(int, queue["held"]))
    # Stalled: work waits (ready, or in flight and not held for a person) and nothing landed since
    # the later of the newest landing and the start of this stretch of waiting work. An empty or
    # short queue is idle, not a fault: Praxis spins down without work, so nothing pages for it. An
    # item held for a person is theirs to move (`waiting_for_person`), so it is named, never a stall.
    busy = held_since(timeline, lambda m: m["waiting"]) if ready + flying else None
    out["stall_minutes"] = min(minutes(now, busy), minutes(now, waits["landed"] or busy)) if busy else 0
    queue_note = (f"{ready} ready, {flying} in flight" + (f", {held} held for a person" if held else "")
                  + f"; newest landing {waits['landed'] or 'never'}.")
    notes = [queue_note]
    if needs_fix:
        top = min(needs_fix, key=lambda k: (-needs_fix[k], k))
        notes.append(f"Top needs_fix reason in 24 hours: {top} ({needs_fix[top]}).")
    if ready and (why := unclaimable_note(rows("unclaimable", now - UNCLAIMABLE_WINDOW))):
        notes.append(why)
    detail["stall_minutes"] = " ".join(notes)
    # The previous complete sweep day's completions, and the cause a page names: too few admissible
    # items (supply), else the day's failed attempts and their largest reason class.
    prev = ledger.calendar.bounds(day - timedelta(days=1))
    out["completed_prev_day"] = rows("completed", ENGINE, *prev)[0]["n"]
    supply = cast(int, rows("supply", ENGINE, prev[1], prev[0])[0]["n"])
    failed = Counter(needs_fix_key(str(r["reason"])) for r in rows("failures", ENGINE, *prev))
    if daily_floor is not None and supply < daily_floor:
        detail["completed_prev_day"] = f"supply: only {supply} admissible issues that day."
    else:
        top = min(failed, key=lambda k: (-failed[k], k)) if failed else None
        detail["completed_prev_day"] = (f"failures: {failed.total()} needs_fix, largest reason "
                                        + (f"{top} ({failed[top]})" if top else "none")
                                        + f"; {supply} admissible issues that day.")
    for name, query in (("pending_merge_oldest_minutes", "pending"),
                        ("pending_merge_armed_oldest_minutes", "pending_armed")):
        out[name] = 0
        if pending := rows(query, ENGINE):
            out[name] = minutes(now, pending[0]["entered"])
            detail[name] = f"Oldest {pending[0]['item']}, since {pending[0]['entered']}."
    out["review_request_oldest_minutes"] = 0
    if waiting := rows("review_waiting"):
        out["review_request_oldest_minutes"] = minutes(now, waiting[0]["entered"])
        detail["review_request_oldest_minutes"] = (f"Oldest {waiting[0]['item']}, requested "
                                                   f"{waiting[0]['entered']}.")
    person = rows("pending_person", ENGINE)
    out["waiting_for_person"] = len(person)
    out["waiting_for_person_oldest_hours"] = (
        round((now - datetime.fromisoformat(str(person[0]["entered"]))).total_seconds() / 3600, 1)
        if person else 0.0)
    if person:
        detail["waiting_for_person"] = detail["waiting_for_person_oldest_hours"] = (
            "Red-line pull requests held for a person: " + ", ".join(r["item"] for r in person[:5])
            + f"; oldest {person[0]['item']}, since {person[0]['entered']}.")
    unconfirmed = rows("hold_unconfirmed", ENGINE, HOLD_UNCONFIRMED)
    out["merge_hold_unconfirmed"] = len(unconfirmed)
    if unconfirmed:
        detail["merge_hold_unconfirmed"] = ", ".join(r["item"] for r in unconfirmed[:5]) + "."
    merged = rows("unapproved_merges", ENGINE, UNAPPROVED_MERGE + ": ")
    out["unapproved_merges"] = len(merged)
    if merged:
        detail["unapproved_merges"] = ", ".join(r["item"] for r in merged[:5]) + "."
    # A read stamped after this pass's instant is no wait at all.
    out["pending_unread_seconds"] = max(0, round(cast(float, rows("unread", now, ENGINE)[0]["seconds"])))
    busy = rows("files_busy", ENGINE, FILES_BUSY)
    out["files_busy"] = len(busy)
    # How long the longest wait behind a busy file has lasted, so a wait no merge ends pages.
    out["files_busy_oldest_minutes"] = minutes(now, busy[0]["since"]) if busy else 0
    if busy:
        detail["files_busy"] = detail["files_busy_oldest_minutes"] = "; ".join(
            f"{r['item']} waits on {r['blocker']} ({r['stage']}"
            + (f", pull request #{r['pull']}" if r["pull"] else "")
            + f", {', '.join(cast(list[str], r['paths'])) or 'no Files declared'}) for "
            f"{minutes(now, r['since'])} min" for r in busy[:5]) + "."
    runner = rows("runner", day)
    # Yesterday's daily record stands in only over the rollover, before a pass writes today's.
    rollover = now - start < timedelta(minutes=CADENCE_MINUTES * 3 // 2)
    if runner and (runner[0]["day"] == day.isoformat() or rollover):
        flatten("runner", runner[0]["runner_metrics"], out)
    # Each meter as admission read it: with the unpriced-call figure it counted (`budget.unpriced_call_usd`)
    # and every call source that spends its line (`Runner.line_sources`), so both sum one set of receipts.
    admitted = (rows("unpriced") or [{}])[0]
    figures = cast(Row, admitted.get("figures") or {})
    sources = cast(dict[str, list[str]], admitted.get("sources") or {})
    used, unknown = budget_used(
        {name: {**meter, "next_call_usd": figures[name]} if name in figures and meter else meter
         for name, meter in meters.items()},
        lambda name, start, settled, unpriced: rows("line_spend", *own_calls_params(
            unpriced, sources.get(name) or [f"praxis-{name}"], start, settled))[0], now)
    out["budget_used_pct"] = used
    # Every lane spent: the least-used meter is at its line. A meter with any unknown leaves it
    # unknown, since that meter may still have room; with no meter at all nothing is admitted.
    lanes = {*expected_meters, *meters}
    out["budget_least_used_pct"] = (min(used[name] for name in lanes)
                                    if lanes and lanes <= used.keys() else None)
    # An unmeasured page names each unknown meter and why, so it says what to restore.
    unknown |= {name: "no reading" for name in lanes - used.keys() - unknown.keys()}
    if unknown:
        detail["budget_used_pct"] = detail["budget_least_used_pct"] = "Unknown meters: " + "; ".join(
            f"{name}: {why}" for name, why in sorted(unknown.items())) + "."
    finished = rows("success", ENGINE, list(ISSUE_STOPS), SUCCESS_WINDOW)[0]
    done = cast(int, finished["finished"])
    # The success rates over the newest finished items, as the sweep day's `last20_*` columns.
    out["success"] = {**finished, **{f"{pct}_pct": round(100 * cast(int, finished[name]) / done, 1)
                                     if done else None
                                     for pct, name in (("final", "landed"), ("first_attempt",) * 2)}}
    try:
        newest = rows("gate_runs")[0]["newest"]
        out["gate_runs_age_minutes"] = minutes(now, newest) if newest else None
        out["gate_day"] = rows("gate_day", start, end)[0]
    except Exception:  # noqa: BLE001 - the operator's table: its freshness is unknown if absent.
        pass
    try:
        out["credit"] = rows("credit", start, end)[0]
        out["credit_former_refusals"] = counts("credit_reasons", start, end)
    except Exception:  # noqa: BLE001 - another producer's table: its figures are unknown if absent.
        pass
    return out, detail


def budget_used(meters: Mapping[str, Meter], own: Callable[[str, datetime, datetime, float | None], Row],
                now: datetime) -> tuple[dict[str, float], dict[str, str]]:
    """Percent of each known meter used: a pace meter's reading, or a dollar line's reading plus this
    engine's own calls its reading does not yet count (`budget.own_calls_since`), each at its cost
    or the bound its receipt recorded (`own`, `ledger_spend.OWN_CALLS`), as admission counts them. A call
    with neither counts at the meter's unpriced-call figure (`budget.unpriced_call_usd`, passed to
    `own`), as admission counts it, so a receipt whose step was killed before it recorded an end or
    bound never blinds its meter for the month (2026-12-24: `praxis-all-lanes-spent` read unmeasured
    on such receipts). With no figure, or on a line whose only reading is its receipts (admission
    refuses it), it leaves its meter out. A
    dollar meter admission would refuse as stale or malformed (`budget.dollar_meter_current`) is
    left out too: unknown, never spent. Returns the readings and, for each meter left out, why."""
    used: dict[str, float] = {}
    unknown: dict[str, str] = {}
    for name, meter in meters.items():
        line, spent = meter.get("line_usd"), meter.get("spent_usd")
        if number(meter.get("usage_percent")):
            used[name] = float(cast(float, meter["usage_percent"]))
        elif not meter:
            unknown[name] = "no reading"
        elif not (number(line) and line):
            unknown[name] = "no usage percent or dollar line in its reading"
        elif not dollar_meter_current(meter, now):
            unknown[name] = f"reading stale or malformed (observed {meter.get('observed_at')})"
        else:
            unpriced = unpriced_call_usd(meter)
            start = datetime.fromisoformat(str(meter["period_start"]))
            row = own(name, start, own_calls_since(meter), unpriced)
            counted = unpriced is not None and meter.get("own_receipts") is not True
            if row["unbounded"] == 0 or counted:
                spent_usd = float(cast(float, spent)) + float(row["calls"])
                used[name] = 100 * spent_usd / float(cast(float, line))
            else:
                unknown[name] = (f"{row['unbounded']} own call(s) with neither cost nor bound since "
                                 f"{plain(row.get('unbounded_since'))}, and no unpriced-call figure "
                                 "from admission")
    return used, unknown


@dataclass(frozen=True)
class Verdict:
    """One judgement of the declared conditions: what pages (`rows`), every key that meets or is
    unmeasured, silenced ones included (`held`), and what was left unmeasured (`unknown`: a condition
    by name, a configured budget meter by `<condition>:<meter>`)."""

    rows: list[Row]
    held: frozenset[str]
    unknown: frozenset[str]


def evaluate(conditions: Mapping[str, AlertCondition], found: Mapping[str, object],
             detail: Mapping[str, str], link: str, *,
             expected_meters: Collection[str] | None = None) -> list[Row]:
    """Pure. Every declared condition the facts meet, and every one whose fact is unmeasured, as
    `{key, condition, subject, window, message}`, one per condition and subject; a firing condition
    silences the ones it `supersedes` for the same subject."""
    return judge(conditions, found, detail, link, expected_meters=expected_meters).rows


def judge(conditions: Mapping[str, AlertCondition], found: Mapping[str, object],
          detail: Mapping[str, str], link: str, *,
          expected_meters: Collection[str] | None = None) -> Verdict:
    """Pure. `evaluate`'s rows, with what holds and what is unknown for `recovered`."""
    if expected_meters is not None:
        readings = found.get("budget_used_pct")
        budget: Mapping[str, object] = (
            cast(Mapping[str, object], readings) if isinstance(readings, Mapping) else {})
        found = {**found, "budget_used_pct": {name: budget.get(name) for name in expected_meters}}
    claimed: dict[str, set[str]] = {}
    for rule in conditions.values():
        value = found.get(rule["metric"])
        if isinstance(value, Mapping) and not rule.get("rest"):
            claimed.setdefault(rule["metric"], set()).update(
                k for k in cast(Mapping[str, object], value) if re.search(rule.get("match", ""), k))
    fired: dict[tuple[str, str], Row] = {}
    unmeasured: dict[tuple[str, str], Row] = {}
    unknown: set[str] = set()
    for name, rule in sorted(conditions.items()):
        metric, value = rule["metric"], found.get(rule["metric"])
        action = rule.get("unmeasured_action", f"Restore what measures {metric}.")
        configured_budget = metric == "budget_used_pct" and expected_meters is not None
        if not configured_budget and not measured(metric, value):
            unknown.add(name)
            text = f" {detail[metric]}" if metric in detail else ""
            fired[name + UNMEASURED, ""] = page(name + UNMEASURED, "", rule, link,
                                                f"{metric} is unmeasured.{text}", action)
            continue
        subjects: list[tuple[str, object, str]] = [("", value, "")]
        if isinstance(value, Mapping):
            matching = {k: n for k, n in cast(Mapping[str, object], value).items()
                        if re.search(rule.get("match", ""), k)
                        and not (rule.get("rest") and k in claimed.get(metric, set()))}
            if configured_budget:
                for subject, reading in matching.items():
                    if not number(reading):
                        unknown.add(f"{name}:{subject}")
                        text = f" {detail[metric]}" if metric in detail else ""
                        unmeasured[name, subject] = page(name + UNMEASURED, subject, rule, link,
                                                         f"{metric} is unmeasured.{text}", action)
            entries = {k: cast(float, n) for k, n in matching.items() if number(n)}
            listed = " (" + ", ".join(f"{k} {n}" for k, n in sorted(entries.items())) + ")"
            subjects = ([(k, n, "") for k, n in entries.items()] if rule.get("each")
                        else [("", sum(entries.values()), listed)])
        for subject, reading, listed in subjects:
            if meets(rule, reading):
                bound = next(f"{k.replace('_', ' ')} {v}" for k, v in rule.items()
                             if k in COMPARISONS)
                text = f" {detail[metric]}" if metric in detail else ""
                what = f"{metric} is {reading}{listed} ({bound}).{text}"
                fired[name, subject] = page(name, subject, rule, link, what, rule["action"])
    silenced = {(old, subject) for name, subject in fired if name in conditions
                for old in conditions[name].get("supersedes", [])}
    missing_silenced = {(old, subject) for name, subject in unmeasured
                        for old in conditions[name].get("supersedes", [])}
    rows = [row for key, row in sorted(fired.items()) if key not in silenced] + [
        row for key, row in sorted(unmeasured.items()) if key not in missing_silenced]
    held = frozenset(str(row["key"]) for row in [*fired.values(), *unmeasured.values()])
    return Verdict(rows, held, frozenset(unknown))


def recovered(conditions: Mapping[str, AlertCondition], verdict: Verdict, opened: list[Row]) -> list[Row]:
    """Pure. The open keys (`opened`) this pass measured and found not firing. A key whose
    condition's fact is unmeasured now, or whose condition is no longer declared, is unknown and
    stays open: unknown is never recovered. An `-unmeasured` key recovers once its fact is measured."""
    out: list[Row] = []
    for row in opened:
        name, subject = str(row["condition"]), str(row["subject"])
        key = f"{name}:{subject}" if subject else name
        if key in verdict.held:
            continue
        if name in conditions:
            if name in verdict.unknown or key in verdict.unknown:
                continue
        elif not (name.endswith(UNMEASURED) and name.removesuffix(UNMEASURED) in conditions):
            continue
        out.append(row)
    return out


def measured(metric: str, value: object) -> bool:
    """Whether `value` is a measurement of the registered `metric` (`records.METRICS`) in its shape;
    an unregistered name is never measured."""
    shape = METRICS[metric].shape if metric in METRICS else None
    if shape == "numbers":
        entries = cast(Mapping[str, object], value).values() if isinstance(value, Mapping) else None
        return entries is not None and all(number(n) for n in entries)
    kinds = {"number": number(value), "text": type(value) is str, "flag": type(value) is bool}
    return kinds.get(str(shape), False)


def meets(rule: AlertCondition, value: object) -> bool:
    if "equals" in rule:
        return type(value) is type(rule["equals"]) and value == rule["equals"]
    if not number(value):
        return False
    measured = float(cast(float, value))
    if "above" in rule:
        return measured > rule["above"]
    if "below" in rule:
        return measured < rule["below"]
    return measured >= rule.get("at_least", float("inf"))


def page(name: str, subject: str, rule: AlertCondition, link: str, what: str, action: str) -> Row:
    return {"key": f"{name}:{subject}" if subject else name, "condition": name, "subject": subject,
            "window": rule["dedup_minutes"],
            "message": f"Praxis: {name}{' ' + subject if subject else ''}: {what} {action} See {link}"}


_INSTALLED: list[bool] = []


#: How old a lane's idle-pass account (`Runner.explain_idle`) may be and still explain a stall: every
#: idle tick wakes each slot, so a running lane's account is never older than a few ticks.
UNCLAIMABLE_WINDOW = timedelta(hours=1)


def unclaimable_note(found: list[Row]) -> str:
    """Pure. Each lane's (and drafter's) top reason its last idle pass could not claim a ready row,
    with its count, or "" with none: the stall page then names why the ready rows wait."""
    tops: list[str] = []
    for row in found:
        # Each drafter a pass tried counts every ready row, so a lane's drafters are named apart.
        for drafter, reasons in sorted(cast(Mapping[str, Mapping[str, int]], row["reasons"] or {}).items()):
            if reasons:
                top = min(reasons, key=lambda k: (-int(reasons[k]), k))
                name = row["name"] if drafter == row["name"] else f"{row['name']}/{drafter}"
                tops.append(f"{name}: {top} ({reasons[top]})")
    return ("Top unclaimable reason by lane's last idle pass: " + "; ".join(tops) + ".") if tops else ""


def install(ledger: Ledger) -> None:
    if not _INSTALLED:
        ledger.execute(SCHEMA)  # ALTER takes a lock: once per process, never each tick
        _INSTALLED.append(True)


def tick(spec: MetricsSpec, conditions: Mapping[str, AlertCondition], ledger: Ledger,
         write: Callable[[str, bytes], None], publish: Publish, *, meters: Mapping[str, Meter],
         reports: Mapping[str, Mapping[str, object]], now: datetime,
         expected_meters: Collection[str] | None = None, tracker_key: str | None = None) -> Row:
    """One measurement pass: page every declared condition the facts meet, clear once each open key
    measured and found not firing (`recovered`), write the sweep day's columns, and rewrite the console
    page record (`write`). A clear that fails stays open, so the next pass sends it again, and the
    failure is raised once the pass is written. Returns the summary for the tick's log line."""
    install(ledger)
    ledger.execute(RUN_MEASURES, (ENGINE,))
    found, detail = facts(ledger, now, meters, reports, tracker_key=tracker_key,
                          expected_meters=expected_meters or (), daily_floor=daily_floor(conditions))
    verdict = judge(conditions, found, detail, spec["link"], expected_meters=expected_meters)
    fired = [{**row, "key": f"{spec['source']}:{row['key']}"} for row in verdict.rows]
    cleared, failure = clear(ledger, spec, recovered(conditions, verdict, opened(ledger, spec)), publish)
    record(ledger, now, found)
    refused = raise_alerts(ledger, spec, now, fired, publish)
    # The page names a history that could not be written: this step's log is on the host alone.
    unwritten: Exception | None = None
    try:
        if "history" in spec:
            history.publish(ledger, spec["history"], write, now)
    except Exception as exc:  # noqa: BLE001 - named on the page, then raised.
        unwritten = exc
    shown = page_record(ledger, spec, now, found, fired)
    if unwritten is not None:
        shown["findings"].append({"key": "history", "condition": "history",
                                  "detail": f"the history file was not written: {exception_name(unwritten)}"})
    write(spec["page"], json.dumps(shown, default=str).encode())
    if unwritten is not None:
        raise unwritten
    if refused:
        raise undelivered(refused, len(fired))
    if failure is not None:
        raise failure
    return {"conditions": len(fired), "alerts": [row["key"] for row in fired], "cleared": sorted(cleared)}


def daily_floor(conditions: Mapping[str, AlertCondition]) -> float | None:
    """Pure. The highest daily completion floor in force (a `below` condition on
    `completed_prev_day`), or None: the threshold lives only in the conditions."""
    return max((rule["below"] for rule in conditions.values()
                if rule["metric"] == "completed_prev_day" and "below" in rule), default=None)


def undelivered(refused: Mapping[str, str], fired: int) -> RuntimeError:
    """The measurement pass's failure when the transport refused pages: how many, of how many, by
    which exception class, and which conditions, so the step's log names the real error."""
    classes = ", ".join(sorted(set(refused.values())))
    return RuntimeError(f"alert transport refused {len(refused)} of {fired} pages ({classes}): "
                        + ", ".join(sorted(refused)))


def opened(ledger: Ledger, spec: MetricsSpec) -> list[Row]:
    """The open alert keys, each with its source and the condition and subject its key names."""
    rows: list[Row] = []
    for row in ledger.execute("SELECT key, source FROM praxis.alerts_open ORDER BY key"):
        key, source = str(row["key"]), str(row["source"])
        subject = key[len(source) + 1:] if key.startswith(source + ":") else ""
        rows.append({"key": key, "source": source, "subject": subject,
                     "condition": source.removeprefix(f"{spec['source']}:")})
    return rows


def clear(ledger: Ledger, spec: MetricsSpec, rows: list[Row],
          publish: Publish) -> tuple[set[str], Exception | None]:
    """Send each recovered key's clear under the page's own source, class and key (as identity), and
    return the keys cleared with the first failure. Each key is claimed with its row locked
    (`FOR UPDATE SKIP LOCKED`, so a concurrent pass skips it and never clears it twice), its clear is
    sent while the lock is held, and the row is deleted only once the transport accepted it: a clear
    refused, or a process killed before it is sent, rolls back and leaves the key for the next pass."""
    cleared: set[str] = set()
    failure: Exception | None = None
    for row in rows:
        key = str(row["key"])
        subject = f" {row['subject']}" if row["subject"] else ""
        try:
            with ledger.transaction() as cur:
                cur.execute("SELECT key FROM praxis.alerts_open WHERE key=%s FOR UPDATE SKIP LOCKED", (key,))
                if cur.fetchone() is None:
                    continue
                publish.publish_clear(f"Praxis: {row['condition']}{subject}: measured and no longer firing. "
                                      f"See {spec['link']}", identity_key=key, source=str(row["source"]),
                                      alert_class=str(row["condition"]))
                cur.execute("DELETE FROM praxis.alerts_open WHERE key=%s", (key,))
        except Exception as exc:  # noqa: BLE001 - kept open and retried; raised after the pass is written.
            failure = failure or exc
            continue
        cleared.add(key)
    return cleared, failure


def hold(ledger: Ledger, now: datetime, paged: list[Row]) -> None:
    """Record each key about to be paged open (`OPEN_TABLE`); a key already open keeps its first time."""
    if not paged:
        return
    install(ledger)
    ledger.execute("""INSERT INTO praxis.alerts_open (key, source, opened_at)
        SELECT k, s, %s FROM unnest(%s::text[], %s::text[]) AS t(k, s) ON CONFLICT (key) DO NOTHING""",
                   (now, [str(row["key"]) for row in paged], [str(row["source"]) for row in paged]))



def raise_alerts(ledger: Ledger, spec: MetricsSpec, now: datetime, fired: list[Row],
                 publish: Publish) -> dict[str, str]:
    """The one path a page is sent on: each fired row's key is recorded open (`hold`) before its page
    goes out, so recovery can clear every page sent; a key recorded whose page then failed is only
    cleared once more than needed. Each row pages under its own condition, as the alert class (the
    name a registry's alert entry and its `send` decision are looked up by) and in the source,
    `<spec source>:<condition>`.
    2026-12-24: with no class, the sender classified every Praxis page into one generic class, so
    neither the alert sorter nor the send gate could tell one condition from another.
    Every row is attempted: one the transport refuses (it raises, as `krepis.alerts.publish` does
    when every delivery surface failed) never stops the rest, nor the page record after them.
    Returns each refused condition with its exception class (`exception_name`); the caller raises.
    2026-12-24: one refused page raised out of the pass, unsent pages and an unwritten console page
    after it, and the step logged only "unclassified child failure" on every tick.
    2026-12-24: a stop paged outside the measurement pass was never recorded open, so its alert was
    never cleared once the stop resolved."""
    hold(ledger, now, [{"key": row["key"], "source": f"{spec['source']}:{row['condition']}"}
                       for row in fired])
    refused: dict[str, str] = {}
    for row in fired:
        try:
            publish.publish(str(row["message"]), severity=SEVERITY,
                            source=f"{spec['source']}:{row['condition']}", alert_class=str(row["condition"]),
                            dedup_key=str(row["key"]), dedup_window_min=int(row["window"]))
        except Exception as exc:  # noqa: BLE001 - recorded by class and raised after every row.
            refused[str(row["key"])] = exception_name(exc)
    return refused


def whole(value: object) -> int | None:
    return value if type(value) is int else None


def disk_roots(found: Mapping[str, object]) -> list[Row]:
    """The retention pass's measured roots (`retention.measure`), each with its bytes and its
    largest top-level entries; empty when the pass did not run or measured none."""
    roots = found.get("retention.roots")
    if not isinstance(roots, list):
        return []
    return [cast(Row, r) for r in cast(list[object], roots) if isinstance(r, dict)]


def merged(column: str) -> str:
    """How a pass's reading of `column` joins the day's: the day's largest (`DAY_MAX`), their sum
    (`DAY_SUM`), else the newest."""
    name, old = column.removeprefix("praxis_"), f"praxis.sweep_day.{column}"
    if name in DAY_MAX:
        return f"{column}=GREATEST({old},EXCLUDED.{column})"
    if name in DAY_SUM:
        return f"{column}=coalesce({old},0)+coalesce(EXCLUDED.{column},0)"
    return f"{column}=EXCLUDED.{column}"


def record(ledger: Ledger, now: datetime, found: Mapping[str, object]) -> None:
    """Write the sweep day's measured columns (`COLUMNS`)."""
    day = ledger.calendar.day(now)
    totals, credit = cast(Row, found["day"]), cast(Row, found.get("credit") or {})
    landed, spent, stale = totals["landed"], totals["cost_usd"], found.get("intake.stale needs_fix")
    claims, gates = totals["claims"], cast(Row, found.get("gate_day") or {})
    # The gate's share of the day it held a permit (all its permits, `gate_concurrency`, together).
    held = gates.get("held_s")
    elapsed = (now - ledger.calendar.bounds(day)[0]).total_seconds()
    values: Row = {
        "landed_per_claim": landed / claims if claims else None,
        "gate_busy_share": float(cast(float, held)) / elapsed if held is not None and elapsed > 0 else None,
        "gate_wait_p50_s": gates.get("wait_p50_s"), "gate_wait_max_s": gates.get("wait_max_s"),
        "gate_runs_per_claim": int(cast(int, gates["runs"])) / claims if gates and claims else None,
        **totals, "usd_per_landed": spent / landed if landed and number(spent) else None,
        "chain_errors": found["chain_errors"], "credit_max_request_bytes": credit.get("max_bytes"),
        "credit_formerly_refused": credit.get("refused"),
        "credit_former_refusals": found.get("credit_former_refusals"),
        "red_line_outcomes": found["red_lines"],
        "output_limit_hits": found["output_limit_hits"], "intake_defaults": found["intake_defaults"],
        "stale_needs_fix": stale if type(stale) is int else None,
        "pending_unread_max_s": found["pending_unread_seconds"],
        "waiting_for_person": found["waiting_for_person"],
        "waiting_for_person_oldest_h": found["waiting_for_person_oldest_hours"],
        # The retention pass's (`retention`): the state root's size now, the day's fullest reading of
        # its filesystem, the bytes it freed, and each measured root's size with its largest
        # top-level entries.
        "state_bytes": whole(found.get("retention.state_bytes")),
        "disk_used_pct": used if number(used := found.get("retention.disk_used_percent")) else None,
        "disk_freed_bytes": whole(found.get("retention.freed_bytes")),
        "disk_roots": disk_roots(found) or None,
        **{f"last20_{name}": n for name, n in cast(Row, found["success"]).items()},
        "ledger_items": found["ledger_items"],
        "family": {"families": found["families"], "budget_used_pct": found["budget_used_pct"]},
        "alert_intake": found.get("alert_intake")}
    columns = [f"praxis_{name}" for name in COLUMNS]
    ledger.execute(
        f"""INSERT INTO praxis.sweep_day (day,day_start,status,written_at,praxis_metrics_at,
              {",".join(columns)})
            VALUES (%s,%s,'open',now(),now(),{",".join(["%s"] * len(columns))})
            ON CONFLICT (day) DO UPDATE SET praxis_metrics_at=now(),
              praxis_package_lines=(praxis.sweep_day.runner_metrics->>'package_lines')::bigint,
              {",".join(merged(c) for c in columns)}""",
        (day, ledger.calendar.bounds(day)[0], *(
            None if values.get(name) is None else json.dumps(values[name], default=str) if kind == JSONB
            else values[name] for name, kind in COLUMNS.items())))


def page_record(ledger: Ledger, spec: MetricsSpec, now: datetime, found: Mapping[str, object],
                fired: list[Row]) -> Row:
    """The console page record: a fleet check envelope whose status follows the day's run headline,
    with rows for the last 14 sweep days, each meter and family, the newest runs, the firing
    conditions and the model policy."""
    def rows(name: str) -> list[Row]:
        return [{k: cell(v) for k, v in row.items()} for row in ledger.execute(PAGE_QUERIES[name])]
    runner = cast(Row | None, found.get("runner"))
    intake = cast(Mapping[str, object], found["intake"]) if isinstance(found.get("intake"), Mapping) else None
    failed = bool(runner and (runner.get("chain_errors") or runner.get("expired_leases")))
    headline = run_headline(runner, failed=failed,
                            intake=intake)
    status = "attention" if fired and headline["status"] != "error" else headline["status"]
    envelope = cast(Callable[..., Row], fleet_check_result.build)  # pyright: ignore[reportUnknownMemberType]
    body = envelope(check_id=f"{spec['component']}-metrics", label="Praxis metrics", status=status,
                    summary=f"{headline['summary']}; {len(fired)} alert condition(s)",
                    cadence_minutes=CADENCE_MINUTES, deep_link=spec["link"], now=now)
    used = cast(dict[str, float], found["budget_used_pct"])
    out = [{"key": f"day:{r['day']}", "table": "day", **{k.removeprefix("praxis_"): v for k, v in r.items()}}
           for r in rows("day")]
    out += [{"key": f"meter:{name}", "table": "family", "family": name, "used_pct": round(pct, 1),
             "basis": "budget meter"} for name, pct in sorted(used.items())]
    out += [{"key": f"family:{name}", "table": "family", "family": name, **r}
            for name, r in sorted(cast(dict[str, Row], found["families"]).items())]
    # A refused review's findings ride its run row (`review_findings.review_text`), so the reason a review
    # stopped an item is on the console, not only its refused head.
    out += [{"key": f"run:{r['run_id']}", "table": "run",
             **{k: cell(v) for k, v in r.items() if k != "review_failure"},
             "review_findings": review_text(r["review_failure"])}
            for r in ledger.execute(PAGE_QUERIES["run"])]
    out += [{"key": f"alert:{c['key']}", "table": "alert", "alert": c["key"], "message": c["message"]}
            for c in fired]
    out += [{"key": f"disk:{r['root']}", "table": "disk", "root": r["root"], "bytes": r["bytes"],
             "largest": "; ".join(f"{e['name']}={e['bytes']}" for e in r["largest"]) or "none"}
            for r in disk_roots(found)]
    out += policy_rows(lambda name: ledger.execute(PAGE_QUERIES[name]), now)
    at = now.isoformat()
    return {**body, "generated_utc": at, "facets": {"pane": body["check_id"]},
            # Each fired condition's finding names it, so an alert sorter raises one alert per
            # condition rather than folding every finding into one failed check. The headline's report
            # lines (what landed, the intake outcome) name none: 2026-12-24, each carried its key as
            # a condition, so the alert catalog listed plain report lines as open faults.
            "findings": [*headline["findings"],
                         *({"key": c["key"], "condition": c["condition"], "detail": c["message"]}
                           for c in fired)],
            "rows": [{**row, "generated_utc": at} for row in out],
            "fields": {"last_updated": {"value": at, "render": "text"}}}


def policy_rows(rows: Callable[[str], list[Row]], now: datetime) -> list[Row]:
    """The model policy matrix (one row per model and visibility), the newest reviews and the day's
    no-reviewer waits. A validator flag is red; a drafter whose required reviewers the current
    selection all refused is amber; a selection older than 1.5 ticks leaves availability unknown.
    An unread or empty policy is a visible status row, never an empty matrix."""
    try:
        latest = (rows("policy-wait") or [{}])[0]
        selection = cast(Row, latest.get("selection") or {})
        at = selection.get("at")
        age = now - datetime.fromisoformat(str(at)) if at else None
        current = age is not None and timedelta(0) <= age <= timedelta(minutes=CADENCE_MINUTES * 3 // 2)
        refused = cast(Row, selection.get("refusals") or {})
        matrix: dict[str, Row] = {}
        for p in rows("policy"):
            row = matrix.setdefault(f"policy:{p['model']}:{p['visibility']}", {
                "table": "policy", "model": p["model"], "visibility": p["visibility"],
                "policy_sha": p["policy_sha"]})
            reviewers, required = cast(list[str], p.get("reviewers") or []), p["review"] == "required"
            blocked = (current and required and p["may_draft"] and bool(reviewers)
                       and all(r in refused for r in reviewers))
            flag = p.get("validator_flag") or ("all reviewers refused" if blocked else "")
            badge = "🔴 " if p.get("validator_flag") else "🟠 " if blocked else ""
            basis = (f"{p.get('ruling') or 'ruling unknown'}; {cell(p.get('ruled_at')) or 'date unknown'}"
                     + (f"; {flag}" if flag else ""))
            unknown = "; availability unknown" if required and not current else ""
            row[f"{p['complexity']}_draft"] = f"{badge}{'yes' if p['may_draft'] else 'no'}; {basis}"
            named = ", ".join(reviewers) or "no reviewers"
            row[f"{p['complexity']}_review"] = f"{badge}{p['review']}; {named}; {basis}{unknown}"
        out = [{"key": key, **row} for key, row in matrix.items()]
        out += [{"key": f"policy-review:{r['run_id']}", "table": "policy-review",
                 **{k: cell(v) for k, v in r.items()}} for r in rows("policy-review")]
        out += [{"key": f"policy-wait:{lane}", "table": "policy-wait", "model": lane, "no_reviewer_waits": n}
                for lane, n in sorted(cast(Row, latest.get("waits") or {}).items())]
    except Exception as exc:  # noqa: BLE001 - unread policy is unknown, never an empty healthy matrix.
        return [{"key": "policy-status", "table": "policy-status",
                 "basis": f"Policy data unread: {type(exc).__name__}"}]
    unknown = [] if matrix else [{"key": "policy-status", "table": "policy-status",
                                  "basis": "Policy snapshot unknown"}]
    return out + unknown
