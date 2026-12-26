"""One durable issue state machine; no deployment facts or model calls."""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, TypeGuard, cast
from uuid import uuid4

from psycopg2.extras import Json, RealDictCursor
from pydantic import ValidationError

from praxis.guards import is_dict, nonempty_str
from praxis.issue_spec import ClaimRefusal
from praxis.ledger_base import Claim, LostLease
from praxis.ledger_daily import DailyLedger
from praxis.ledger_merges import MergeLedger
from praxis.ledger_requests import ReviewRequestLedger
from praxis.ledger_requeue import RequeueLedger
from praxis.ledger_spend import SpendLedger
from praxis.ledger_sql import (
    ANNOUNCED_ROW,
    CLAIM_LOCK,
    CLAIM_LOCK_KEY,
    CODED,
    COUNTED,
    COUNTED_FAILURE,
    FAILURES,
    FILES_FREE,
    IN_FLIGHT,
    IN_FLIGHT_OVER,
    LAST_DRAFTER_RETRY,
    MAY_RETRY,
    NONE_AHEAD,
    OF_TRACKER,
    PINNED,
    PUBLICATION_CANDIDATE,
    PUBLICATION_CURRENT,
    PUBLICATION_DIGEST,
    REJECTED,
    REPO_OPEN,
    RETIRED_VIEWS,
    REVIEW_FAILURES,
    REVIEW_RETRY,
    REVIEWER_OPEN,
    RUN_ENDS,
    RUN_STEP,
    RUN_UNENDED,
    RUN_UNHELD,
    RUNNER_FAULTS,
    SCHEMA,
    STOP_ENTRY,
    UNCLAIMABLE,
    UNLEASED,
    VISIBILITY,
    VISIBILITY_REASON,
    WORKING,
    agent_filters,
    agent_job,
    drafting_rows,
    lane_takes,
    no_agent_lane,
    no_drafter,
)
from praxis.models import marks
from praxis.process import identity_alive, process_identity
from praxis.reasons import (
    ACTIVE,
    AGENT_JOB_FAILED,
    ANNOUNCED,
    BACKOFF_CODE,
    COUNTED_ON_REPEAT,
    ENGINE,
    FILES_BUSY,
    FOUND_DONE,
    LANDING_UNCERTAIN,
    MERGE_STATE_PARKS,
    NEXT,
    REFILED,
    RELABEL_STOPS,
    ROUTE_HELD,
    RUNNER_FAILED,
    SETUP_FAILURE,
    STOP_NOTICE_WINDOW,
    TERMINAL,
    TO_AGENT,
    TRACKER_CLOSED,
    WITHDRAWN,
    AdmissionReason,
    AdvanceStage,
    ReasonCode,
    code,
    previous_stages,
    repeat_code,
    requeue_bucket,
)
from praxis.records import (
    COMPLEXITIES,
    GATE_REASON_CODE,
    GATE_REFUSAL,
    KEY,
    SHA,
    Issue,
    Replacement,
    ReplacementRefusal,
    ReplacementRefused,
    validated,
)


def slot_counts(slots: Mapping[str, int] | None) -> str | None:
    """`slots` (each lane's configured worker slots, `runner.slots`) as the JSON object `SLOTS_FULL`
    reads, or None when unknown. A count must be a whole number from 0."""
    if slots is None:
        return None
    if not all(type(v) is int and v >= 0 for v in slots.values()):
        raise ValueError("invalid lane slots")
    return json.dumps(dict(slots))


def _is_advance_stage(value: str) -> TypeGuard[AdvanceStage]:
    return value in (*NEXT.values(), FOUND_DONE, REFILED, "needs_fix")


class Ledger(MergeLedger, RequeueLedger, SpendLedger, DailyLedger, ReviewRequestLedger):

    def install(self) -> None:
        """Add columns only; preserve existing stages, rows, leases and callers."""
        self._execute(SCHEMA)
        from praxis.telemetry import SCHEMA as telemetry_schema
        self._execute(telemetry_schema)
        self._execute(RETIRED_VIEWS)

    def record_run(self, claim: Claim, *, lane: str, step: str, reason: str = "",
                   terminal: bool = False, reviewer: str = "", family: str = "",
                   policy_rule: str | None = None, policy_sha: str | None = None) -> bool:
        """The run row with its call totals from the trace rows: every call's count and cost, and the
        draft step's turns, output tokens (and of them, thinking) and largest single turn, and the
        largest request; whether it was written. A run already ended takes no step that is not
        terminal: a worker whose claim was taken back (its lease expired, its item released) never
        reopens the run it lost, so its last record stays its ending, never 'working' again."""
        source = "praxis-" + lane
        return bool(self._execute("""
            WITH t AS (SELECT *,record->'krepis' k,record->'krepis'->>'step'='draft' d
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
             max_turn_tokens_out=EXCLUDED.max_turn_tokens_out,max_request_tokens=EXCLUDED.max_request_tokens
            WHERE EXCLUDED.ended_at IS NOT NULL OR praxis.runs.ended_at IS NULL RETURNING run_id""",
            (claim.token, claim.token, f"{claim.repo}#{claim.issue}", f"Issue #{claim.issue}", lane,
             claim.repo, claim.issue, step, terminal, step if terminal else None, reason, source,
             reviewer, family, policy_rule, policy_sha)))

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
        if any(not nonempty_str(why) for why in refused.values()):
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

    def stops(self, tracker_key: str, *, claimable: Sequence[Mapping[str, Sequence[str]]],
              agent_lanes: Sequence[Mapping[str, Sequence[str]]]) -> list[dict[str, Any]]:
        """Recent, unleased stops on an `ANNOUNCED_ROW` whose comment is still due for their marker
        (`STOP_ENTRY`): a stop or park by its code (`ANNOUNCED`), and every other counted needs_fix
        (`COUNTED_FAILURE`) once requeue has decided its next step, so no draft stops without its
        issue saying why. A merge-state park (`MERGE_STATE_PARKS`) pages alone instead. Each row
        carries the stop entry's reason (`stop_reason`), the drafter lane whose run stopped
        (`lane`), and for a counted failure its next step (`next`): `retry` when requeue sent it
        back to ready and a drafter row in `claimable` (`run.drafting_rows`) may take it, `agent`
        when it stopped `TO_AGENT` and an agent-job filter in `agent_lanes` (`run.agent_lanes`) may
        take it, else `person`. A park written before parks were announced has no notice, so the
        first pass after a deploy announces it too while it is inside STOP_NOTICE_WINDOW."""
        if not drafting_rows(claimable) or not agent_filters(agent_lanes):
            raise ValueError("invalid drafting rows or agent lanes")
        rows, lanes = (json.dumps([{k: list(v) for k, v in row.items()} for row in found])
                       for found in (claimable, agent_lanes))
        return self._execute("""
            SELECT repo,issue,stage,reason,history,s.h->>'reason_code' AS code,s.h->>'at' AS marker,
              s.h->>'reason' AS stop_reason,
              (SELECT r.lane FROM praxis.runs r WHERE r.run_id=s.h->>'run') AS lane,
              CASE WHEN stage='ready' THEN CASE WHEN """ + no_drafter("%s::jsonb") + """
                THEN 'person' ELSE 'retry' END
                WHEN starts_with(reason,%s) THEN CASE WHEN """ + no_agent_lane("%s::jsonb") + """
                THEN 'person' ELSE 'agent' END END AS next
            FROM praxis.issue_ledger, LATERAL (SELECT """ + STOP_ENTRY + """ AS h) s
            WHERE engine=%s AND repo=%s AND holder='' AND lease_until IS NULL AND """ + ANNOUNCED_ROW + """
              AND updated_at>=now()-%s AND stop_notice IS DISTINCT FROM s.h->>'at'
              AND (stage IN ('needs_fix',%s) AND history->-1->>'stage'=stage AND s.h->>'reason_code'=ANY(%s)
                OR s.h->>'stage'='needs_fix' AND NOT s.h->>'reason_code'=ANY(%s)
                  AND """ + COUNTED_FAILURE + """
                  AND (stage='ready' AND history->-1->>'stage'='ready'
                    OR stage='needs_fix' AND history->-1->>'stage'='needs_fix' AND starts_with(reason,%s)))
            ORDER BY repo,issue""",
            (rows, TO_AGENT, lanes, ENGINE, tracker_key, STOP_NOTICE_WINDOW, WITHDRAWN, list(ANNOUNCED),
             [*ANNOUNCED, *MERGE_STATE_PARKS], *COUNTED, TO_AGENT))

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
        (`follow_ups`), unless a newer entry replaced it: the entry it is for (`STOP_ENTRY`) is
        still the row's newest, or the needs_fix requeue has since sent back to ready."""
        columns = {"stop_notice": marker}
        if unlabelled:
            columns.update(stop_unlabelled=marker)
        self._execute("UPDATE praxis.issue_ledger SET " + ",".join(c + "=%s" for c in columns) + """
            WHERE repo=%s AND issue=%s AND engine=%s AND """ + STOP_ENTRY + """->>'at'=%s""",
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
              unnest(CASE WHEN """ + PUBLICATION_CURRENT + """ THEN ARRAY[""" + VISIBILITY + """]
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
            WHERE engine=%s AND """ + PUBLICATION_CANDIDATE + """ AND holder='' AND lease_until IS NULL
              AND """ + PUBLICATION_DIGEST + """ IS DISTINCT FROM md5(specification::text)
            ORDER BY priority,since,repo,issue LIMIT %s""", (ENGINE, limit))
        written = 0
        for row in rows:
            try:
                visibility, why = decide(row["specification"])
            except Exception as exc:  # noqa: BLE001 - a check that cannot run is private, never public.
                visibility, why = "private", f"private: publication check could not run: {type(exc).__name__}"
            if visibility not in ("public", "private") or not nonempty_str(why):
                visibility, why = "private", "private: publication check returned no verdict"
            written += len(self._execute("""
                UPDATE praxis.issue_ledger SET publication=jsonb_build_object(
                  'visibility',%s,'reason',%s,'digest',%s,'at',now())
                WHERE repo=%s AND issue=%s AND engine=%s AND """ + PUBLICATION_CANDIDATE + """ AND holder=''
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
              slots: Mapping[str, int] | None = None,
              before: tuple[Mapping[str, Any], ...] = (),
              passed: Mapping[str, str] | None = None, tracker_key: str | None = None,
              worker: str | None = None,
              open_reviewers: tuple[Mapping[str, Any], ...] | None = None) -> Claim | None:
        """Lease the first ready item this lane may draft. A lane that declines marks claims only an
        item whose specification lists its marks and names none of them: an item admitted before
        marking says nothing about itself, so it waits for intake to refresh it (fail closed).

        A ready item whose last counted failure this lane drafted (`LAST_DRAFTER`) is left for
        another model. `others` are the static drafting rows (`DRAFTING_ROW`) of every other drafter
        in tonight's drafting order, and `slots` each lane's configured worker slots (`runner.slots`;
        None when unknown). With `retry_own`, this lane also takes such an item when none of them that
        may draft it (`no_drafter`: its complexity, visibility and marks) has a free slot now: every
        slot of each is held by a live claim it drafts (`SLOTS_FULL`), or it has none. So the item is
        retried here (the requeue's `ATTEMPTS` still bounds its drafts) instead of queueing behind one
        busy lane while this lane's slots idle (2026-12-26: five retries waited on the single slot of
        a lane drafting for 34 minutes while three slots idled). An alternate with a free slot may
        draft it now, so the item waits; with `slots` unknown every alternate counts as free. The
        claim's history entry records a last-drafter retry (`last_drafter_retry`), and so does
        `Claim.last_drafter_retry`.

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
        free = slot_counts(slots)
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
                   ELSE jsonb_build_object('passed',%s::jsonb) END
                || CASE WHEN pick_own THEN jsonb_build_object('last_drafter_retry',true)
                   ELSE '{}'::jsonb END)
            FROM (SELECT repo AS pick_repo,issue AS pick_issue,
                CASE WHEN stage='needs_fix' THEN reason ELSE '' END AS pick_job,
                stage='ready' AND """ + LAST_DRAFTER_RETRY + """ AS pick_own FROM praxis.issue_ledger c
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
              """ + REVIEW_RETRY + """ AS review_retry,pick_own AS last_drafter_retry),
            recorded AS (
              INSERT INTO praxis.runs
                (run_id,key,kind,name,lane,repo,issue,doing,started_at,last_seen,source,updated_at)
              SELECT %s,repo||'#'||issue,'issue','Issue #'||issue,%s,repo,issue,'claimed',now(),now(),%s,now()
              FROM claimed RETURNING run_id)
            SELECT claimed.* FROM claimed CROSS JOIN recorded""")
        recorded = Json(dict(passed)) if passed else None
        reviewing = None if open_reviewers is None else json.dumps([dict(r) for r in open_reviewers])
        holding = process_identity() if worker is None else worker
        params = (ENGINE, token, holding, lease_seconds, recorded, recorded, *COUNTED, lane, ENGINE,
             adopting, *COUNTED, lane, retry_own, rows, free, free,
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
                     rows[0]["review_retry"] if is_dict(rows[0]["review_retry"]) else None,
                     rows[0]["last_drafter_retry"] is True) if rows else None

    def unclaimable_reasons(self, *, lane: str, rows: tuple[Mapping[str, Any], ...],
                            others: tuple[Mapping[str, Any], ...] = (), retry_own: bool = False,
                            slots: Mapping[str, int] | None = None,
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
        free = slot_counts(slots)
        reviewing = None if open_reviewers is None else json.dumps([dict(r) for r in open_reviewers])
        values: dict[str, tuple[object, ...]] = {
            "other_tracker": (tracker_key, tracker_key), "other_item": (item, item),
            "adopted_pull_request": (), "lane_declines": (own,),
            "waits_for_other_drafter": (False, *COUNTED, lane, retry_own, alternates, free, free),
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
            RETURNING issue,%s::text AS claim_token), """ + RUN_ENDS.format(tokens="retired") + """
            SELECT issue FROM retired""", (WITHDRAWN, reason, WITHDRAWN, reason, reason_code, left,
                                           bool(claim.job), claim.job, claim.repo, claim.issue, ENGINE,
                                           claim.token, ENGINE, claim.token, WITHDRAWN, reason))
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
                RETURNING o.token AS claim_token,l.stage), """ + RUN_ENDS.format(tokens="released") + """
                SELECT stage FROM released""",
                (landing, gone, landing, gone, TO_AGENT, row["repo"], row["issue"], ENGINE, ENGINE,
                 row["claim_token"], row["claimed_by"], stage, "released", gone))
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
            RETURNING claim_token), """ + (RUN_ENDS.format(tokens="advanced") if terminal else RUN_STEP) + """
            SELECT claim_token FROM advanced
            """, (stage, reason, chain_error, stage, head, stage, head, stage, Json(receipt or {}),
                  terminal, terminal, terminal, stage, reason, Json(evidence or {}), reason_code, reason_code,
                  claim.repo, claim.issue, ENGINE,
                  claim.token, ENGINE, previous, stage, head, stage, head, stage, reason))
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
            RETURNING issue,%s::text AS claim_token), """ + RUN_ENDS.format(tokens="retired") + """
            SELECT issue FROM retired""", (stage, why, bool(claim.job), json.dumps(entry), claim.repo,
                                           claim.issue, ENGINE, claim.token, ENGINE, list(ACTIVE),
                                           claim.token, "released", reason))
        if not rows:
            raise LostLease("claim lost, expired, or already settled")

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

    def recover(self) -> int:
        """Expired runs require reconciliation, never blind retries of external effects."""
        reason = "lease expired; inspect external effects before retry"
        return len(self._execute("""
            WITH expired AS (UPDATE praxis.issue_ledger SET stage='needs_fix',holder='',lease_until=NULL,
              reason=%s,updated_at=now(),done_at=now(),history=history || jsonb_build_array(
                jsonb_build_object('stage','needs_fix','at',now(),'reason',%s,'reason_code',%s::text))
            WHERE engine=%s AND stage=ANY(%s) AND lease_until<=now() RETURNING claim_token),
            """ + RUN_ENDS.format(tokens="expired") + """
            SELECT claim_token FROM expired
            """, (reason, reason, code(reason), ENGINE, list(ACTIVE), "needs_fix", reason)))

    def end_unheld_runs(self) -> list[str]:
        """End every issue run that no ending path ended although the ledger no longer holds its
        claim (`RUN_UNHELD`), as released with the reason `RUN_UNENDED`, so it owes its ending
        record (`publish_ends`) like any other: run each pass after lease expiry (`recover`) and the
        orphans' release, which end their own. Each one is a path that ended a claim without
        `RUN_ENDS`: the measurement pass counts them (`runs_unended`) and pages. Returns each as
        `<repo>#<issue>`."""
        return [str(row["key"]) for row in self._execute("""UPDATE praxis.runs r SET outcome='released',
              doing='released',reason=%s,updated_at=now(),ended_at=now()
            WHERE """ + RUN_UNHELD + " RETURNING r.key", (
                f"{RUN_UNENDED}: no ending was recorded when the ledger took back its claim",))]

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
