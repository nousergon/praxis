"""Postgres ledger store: the original SQL, with psycopg2 imported on first use."""
from __future__ import annotations

import json
from collections.abc import Generator, Sequence
from contextlib import closing, contextmanager
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

from praxis.budget import evaluate, spend_allowed
from praxis.ledger import BACKOFF_CODE, ROUTE_HELD, TO_AGENT, WITHDRAWN

if TYPE_CHECKING:
    from praxis.ledger import Claim
    from praxis.records import Issue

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
CREATE TABLE IF NOT EXISTS praxis.sweep_day (
 day date PRIMARY KEY, day_start timestamptz NOT NULL, status text NOT NULL, written_at timestamptz NOT NULL);
ALTER TABLE praxis.sweep_day ADD COLUMN IF NOT EXISTS runner_metrics jsonb;
ALTER TABLE praxis.sweep_day ADD COLUMN IF NOT EXISTS budget_metrics jsonb NOT NULL DEFAULT '{}';
CREATE SCHEMA IF NOT EXISTS nousergon;
CREATE TABLE IF NOT EXISTS nousergon.llm_trace_v1 (
 call_id text PRIMARY KEY, trace_id text NOT NULL, span_id text NOT NULL, started_at timestamptz NOT NULL,
 duration_ms double precision, callsite text, lane text, family text, provider text,
 request_model text, response_model text, status text, error_type text, tokens_in bigint, tokens_out bigint,
 tokens_cached bigint, cost_usd_estimate double precision, input_sha256 text, output_sha256 text,
 run_id text, record jsonb NOT NULL, inserted_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS praxis.runs (
 run_id text PRIMARY KEY, key text NOT NULL, kind text NOT NULL, name text NOT NULL,
 lane text NOT NULL DEFAULT '', repo text NOT NULL DEFAULT '', issue integer,
 doing text NOT NULL DEFAULT '', started_at timestamptz, last_seen timestamptz NOT NULL,
 state_changed_at timestamptz, ended_at timestamptz, outcome text, reason text NOT NULL DEFAULT '',
 turns integer, cost_usd double precision, call_count integer, source text NOT NULL,
 updated_at timestamptz NOT NULL);
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS reviewer text NOT NULL DEFAULT '';
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS family text NOT NULL DEFAULT '';
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS tokens_out bigint;
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS max_turn_tokens_out bigint;
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS max_request_tokens bigint;
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS policy_rule text;
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS policy_sha text;
CREATE TABLE IF NOT EXISTS praxis.model_policy (
 policy_sha text NOT NULL, model text NOT NULL, complexity text NOT NULL, visibility text NOT NULL,
 may_draft boolean NOT NULL, review text NOT NULL CHECK (review IN ('required','tests_alone')),
 reviewers text[] NOT NULL, ruling text, ruled_at timestamptz, validator_flag text,
 written_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY(policy_sha,model,complexity,visibility));
"""

VISIBILITY = ("(CASE WHEN publication->>'digest'=md5(specification::text) THEN publication->>'visibility' "
              "ELSE specification->>'visibility' END)")
VISIBILITY_REASON = ("(CASE WHEN publication->>'digest'=md5(specification::text) THEN publication->>'reason' "
                     "ELSE 'intake: the specification visibility' END)")
FAILURES = ("(SELECT coalesce(jsonb_agg(h->>'reason'),'[]'::jsonb) FROM jsonb_array_elements(history) h "
            "WHERE h->>'stage'='needs_fix' AND coalesce(h->>'reason','') !~ %s)")
LAST_DRAFTER = ("(SELECT r.lane FROM praxis.runs r WHERE r.run_id=(SELECT e.h->>'run' FROM "
                "jsonb_array_elements(history) WITH ORDINALITY e(h,n) WHERE e.h->>'stage'='needs_fix' "
                "AND coalesce(e.h->>'reason','') !~ %s ORDER BY e.n DESC LIMIT 1))")


def agent_job(complexities: str, visibilities: str, declined: str) -> str:
    return ("(stage='needs_fix' AND starts_with(reason,'" + TO_AGENT + "') AND NOT specification ? 'adopt'"
            " AND " + lane_takes(complexities, visibilities, declined) + ")")


def lane_takes(complexities: str, visibilities: str, declined: str) -> str:
    return ("specification->>'complexity'=ANY(" + complexities + ") AND " + VISIBILITY + "=ANY("
            + visibilities + ") AND (cardinality(" + declined + ")=0 OR jsonb_typeof(specification->'marks')"
            "='array' AND NOT (specification->'marks') ?| " + declined + ")")


def lane_field(name: str) -> str:
    return "ARRAY(SELECT jsonb_array_elements_text(o->'" + name + "'))"


class PostgresStore:
    backend = "postgres"

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    @contextmanager
    def _cursor(self) -> Generator[Any, None, None]:
        import psycopg2
        from psycopg2.extras import RealDictCursor

        with (closing(psycopg2.connect(self.dsn, connect_timeout=10)) as raw, raw,
              raw.cursor(cursor_factory=RealDictCursor) as cur):
            cur.execute("SET statement_timeout='30s'")
            yield cur

    def execute(self, sql: str, params: tuple[object, ...] = ()) -> list[dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()] if cur.description else []

    def install(self) -> None:
        self.execute(SCHEMA)

    def record_run(self, *, token: str, repo: str, issue: int, lane: str, step: str,
                   reason: str, terminal: bool, reviewer: str, family: str,
                   policy_rule: str | None, policy_sha: str | None) -> None:
        source = "praxis-" + lane
        self.execute("""WITH t AS (SELECT *,record->'krepis' k,record->'krepis'->>'step'='draft' d
              FROM nousergon.llm_trace_v1 WHERE run_id=%s), c AS (SELECT count(*) n,
              CASE WHEN count(cost_usd_estimate)=count(*) THEN sum(cost_usd_estimate) END usd,
              sum(coalesce((k->>'turns')::int,1)) FILTER (WHERE d) turns,
              sum(tokens_out) FILTER (WHERE d) tokens_out,
              max(coalesce((k->>'max_turn_output_tokens')::bigint,tokens_out)) FILTER (WHERE d) max_turn,
              max(tokens_in+CASE WHEN family='anthropic' THEN coalesce(tokens_cached,0) ELSE 0 END)
                FILTER (WHERE k->>'granularity'<>'cli-session') max_request FROM t)
            INSERT INTO praxis.runs
            (run_id,key,kind,name,lane,repo,issue,doing,started_at,last_seen,state_changed_at,ended_at,
             outcome,reason,source,updated_at,call_count,cost_usd,reviewer,family,turns,tokens_out,
             max_turn_tokens_out,max_request_tokens,policy_rule,policy_sha)
            SELECT %s,%s,'issue',%s,%s,%s,%s,%s,now(),now(),now(),CASE WHEN %s THEN now() END,
                   %s,%s,%s,now(),c.n,c.usd,%s,%s,c.turns,c.tokens_out,c.max_turn,c.max_request,%s,%s FROM c
            ON CONFLICT(run_id) DO UPDATE SET doing=EXCLUDED.doing,last_seen=now(),state_changed_at=now(),
             ended_at=EXCLUDED.ended_at,outcome=EXCLUDED.outcome,reason=EXCLUDED.reason,
             updated_at=now(),call_count=EXCLUDED.call_count,cost_usd=EXCLUDED.cost_usd,
             reviewer=CASE WHEN EXCLUDED.reviewer='' THEN praxis.runs.reviewer ELSE EXCLUDED.reviewer END,
             family=CASE WHEN EXCLUDED.family='' THEN praxis.runs.family ELSE EXCLUDED.family END,
             policy_rule=CASE WHEN EXCLUDED.doing='review' THEN EXCLUDED.policy_rule
               ELSE praxis.runs.policy_rule END,
             policy_sha=CASE WHEN EXCLUDED.doing='review' THEN EXCLUDED.policy_sha
               ELSE praxis.runs.policy_sha END,
             turns=EXCLUDED.turns,tokens_out=EXCLUDED.tokens_out,
             max_turn_tokens_out=EXCLUDED.max_turn_tokens_out,max_request_tokens=EXCLUDED.max_request_tokens""",
            (token, token, f"{repo}#{issue}", f"Issue #{issue}", lane, repo, issue, step, terminal,
             step if terminal else None, reason, source, reviewer, family, policy_rule, policy_sha))

    def record_policy(self, policy_sha: str, rows: list[dict[str, Any]]) -> None:
        with self._cursor() as cur:
            for row in rows:
                cur.execute("""INSERT INTO praxis.model_policy
                    (policy_sha,model,complexity,visibility,may_draft,review,reviewers,ruling,ruled_at,validator_flag)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                    (policy_sha, row["model"], row["complexity"], row["visibility"],
                     row["may_draft"], row["review"], row["reviewers"], row.get("ruling"),
                     row.get("ruled_at"), row.get("validator_flag")))

    def record_trace(self, values: dict[str, Any]) -> None:
        from psycopg2.extras import Json
        self.execute("""INSERT INTO nousergon.llm_trace_v1
            (call_id,trace_id,span_id,started_at,duration_ms,callsite,lane,family,provider,request_model,
             response_model,status,error_type,tokens_in,tokens_out,tokens_cached,cost_usd_estimate,run_id,record)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT(call_id) DO UPDATE SET duration_ms=EXCLUDED.duration_ms,
             response_model=EXCLUDED.response_model,status=EXCLUDED.status,error_type=EXCLUDED.error_type,
             tokens_in=EXCLUDED.tokens_in,tokens_out=EXCLUDED.tokens_out,tokens_cached=EXCLUDED.tokens_cached,
             cost_usd_estimate=EXCLUDED.cost_usd_estimate,record=EXCLUDED.record
            WHERE nousergon.llm_trace_v1.status='started'""",
            (values["call_id"], values["trace_id"], values["span_id"], values["started_at"],
             values.get("duration_ms"), values["callsite"], values["lane"], values["family"],
             values["provider"], values["request_model"], values["response_model"], values["status"],
             values["error_type"], values["tokens_in"], values["tokens_out"], values["tokens_cached"],
             values["cost_usd_estimate"], values["run_id"], Json(values["record"])))

    def admit(self, issue: Issue, specification: dict[str, Any], *, adopt_ready: bool) -> str:
        from psycopg2.extras import Json
        engine = "praxis-run"
        rows = self.execute("""
            INSERT INTO praxis.issue_ledger
              (repo,issue,stage,lane,owner,reason,since,updated_at,engine,specification,priority,history)
            VALUES (%s,%s,'ready',%s,%s,'admitted',now(),now(),%s,%s,%s,
                    jsonb_build_array(jsonb_build_object('stage','ready','at',now())))
            ON CONFLICT (repo,issue) DO UPDATE SET
              engine=EXCLUDED.engine, owner=EXCLUDED.owner, lane=EXCLUDED.lane,
              stage=CASE WHEN praxis.issue_ledger.history->-1->>'from'='needs_fix'
                AND praxis.issue_ledger.stage=%s THEN 'needs_fix' ELSE 'ready' END,
              specification=EXCLUDED.specification, priority=EXCLUDED.priority, updated_at=now(),
              reason=CASE WHEN praxis.issue_ledger.stage<>%s THEN praxis.issue_ledger.reason
                ELSE coalesce(praxis.issue_ledger.history->-1->>'held_reason','admitted again') END,
              since=CASE WHEN praxis.issue_ledger.stage=%s THEN now() ELSE praxis.issue_ledger.since END,
              history=praxis.issue_ledger.history || jsonb_build_array(jsonb_build_object(
                'stage',CASE WHEN praxis.issue_ledger.history->-1->>'from'='needs_fix'
                  AND praxis.issue_ledger.stage=%s THEN 'readmitted' ELSE 'ready' END,
                'at',now(),'reason',CASE WHEN praxis.issue_ledger.engine=''
                  THEN 'adopted legacy ready issue' WHEN praxis.issue_ledger.stage=%s
                  THEN 'admitted again' ELSE 'specification refreshed' END))
            WHERE praxis.issue_ledger.holder='' AND praxis.issue_ledger.lease_until IS NULL AND (
                praxis.issue_ledger.stage='ready' AND (
                  %s AND praxis.issue_ledger.engine='' AND praxis.issue_ledger.owner='sweep'
                  OR praxis.issue_ledger.engine=%s
                     AND praxis.issue_ledger.specification IS DISTINCT FROM EXCLUDED.specification)
                OR praxis.issue_ledger.stage=%s AND praxis.issue_ledger.engine=%s)
            RETURNING (xmax=0) AS inserted, history->-1->>'reason' AS reason
            """, (issue.repo, issue.issue, engine, engine, engine, Json(specification),
                  issue.priority, WITHDRAWN, WITHDRAWN, WITHDRAWN, WITHDRAWN, WITHDRAWN, adopt_ready, engine,
                  WITHDRAWN, engine))
        if not rows:
            return ""
        if rows[0]["inserted"]:
            return "admitted"
        return {"specification refreshed": "refreshed", "admitted again": "readmitted"}.get(
            rows[0]["reason"], "adopted")

    def withdraw_ready(self, keys: list[tuple[str, int]], refused: dict[tuple[str, int], str]) -> int:
        engine = "praxis-run"
        rows = self.execute("""
            UPDATE praxis.issue_ledger AS l SET stage=%s,reason='withdrawn: '||r.why,updated_at=now(),
              since=now(),history=l.history || jsonb_build_array(jsonb_build_object(
                'stage',%s,'at',now(),'reason','withdrawn: '||r.why,'from','ready'))
            FROM unnest(%s::text[], %s::int[], %s::text[]) AS r(repo,issue,why)
            WHERE l.repo=r.repo AND l.issue=r.issue AND l.engine=%s AND l.stage='ready'
              AND l.holder='' AND l.lease_until IS NULL
            RETURNING l.issue""", (WITHDRAWN, WITHDRAWN, [k[0] for k in keys], [k[1] for k in keys],
                                   [refused[k] for k in keys], engine))
        return len(rows)

    def adopt_frozen(self, issue: Issue, specification: dict[str, Any], note: str) -> str | None:
        from psycopg2.extras import Json
        engine = "praxis-run"
        rows = self.execute("""
            UPDATE praxis.issue_ledger AS l SET
              stage='ready',engine=%s,owner=%s,lane=%s,specification=%s,priority=%s,reason=%s,
              since=now(),updated_at=now(),holder='',lease_until=NULL,claim_token='',
              chain_error=false,done_at=NULL,head_sha='',reviewed_sha='',receipt='{}'::jsonb,
              history=l.history || jsonb_build_array(jsonb_build_object(
                'stage','ready','at',now(),'reason',%s,'previous_stage',old.stage))
            FROM (SELECT repo,issue,stage FROM praxis.issue_ledger
                  WHERE repo=%s AND issue=%s FOR UPDATE) AS old
            WHERE l.repo=old.repo AND l.issue=old.issue
              AND l.engine='' AND l.stage NOT IN ('ready','done') AND l.holder<>%s
              AND (l.lease_until IS NULL OR l.lease_until<=now())
            RETURNING old.stage
            """, (engine, engine, engine, Json(specification), issue.priority, note, note,
                  issue.repo, issue.issue, engine))
        return str(rows[0]["stage"]) if rows else None

    def preview(self, limit: int) -> list[dict[str, Any]]:
        return self.execute("""
            SELECT repo,issue,specification FROM praxis.issue_ledger
            WHERE engine=%s AND stage='ready' AND holder='' AND lease_until IS NULL
            ORDER BY priority,since,repo,issue LIMIT %s""", ("praxis-run", limit))

    def publish_candidates(self, engine: str, limit: int) -> list[dict[str, Any]]:
        return self.execute("""
            SELECT repo,issue,specification,md5(specification::text) AS digest FROM praxis.issue_ledger
            WHERE engine=%s AND stage='ready' AND holder='' AND lease_until IS NULL
              AND publication->>'digest' IS DISTINCT FROM md5(specification::text)
            ORDER BY priority,since,repo,issue LIMIT %s""", (engine, limit))

    def publish_verdict(self, repo: str, issue: int, visibility: str, why: str, digest: str,
                        engine: str) -> int:
        return len(self.execute("""
                UPDATE praxis.issue_ledger SET publication=jsonb_build_object(
                  'visibility',%s,'reason',%s,'digest',%s,'at',now())
                WHERE repo=%s AND issue=%s AND engine=%s AND stage='ready' AND holder=''
                  AND lease_until IS NULL AND md5(specification::text)=%s RETURNING issue""",
                (visibility, why, digest, repo, issue, engine, digest)))

    def get(self, repo: str, issue: int) -> dict[str, Any] | None:
        rows = self.execute("SELECT * FROM praxis.issue_ledger WHERE repo=%s AND issue=%s", (repo, issue))
        return rows[0] if rows else None

    def claim(self, *, engine: str, token: str, lease_seconds: int,
              complexities: tuple[str, ...], visibilities: tuple[str, ...], lane: str,
              item: str | None, declined: tuple[str, ...], jobs: tuple[str, ...],
              adopt_reviewers: dict[str, list[str]] | None,
              author_families: tuple[str, ...],
              alternates: tuple[dict[str, Any], ...] | None,
              no_retry_spent: str) -> dict[str, Any] | None:
        from psycopg2.extras import Json
        others = None if alternates is None else json.dumps([{k: list(v) for k, v in a.items()}
                                                             for a in alternates])
        adopting = adopt_reviewers is not None

        def own(listed: tuple[str, ...]) -> tuple[list[str], ...]:
            return list(listed), list(visibilities), list(declined), list(declined)

        rows = self.execute("""
            WITH claimed AS (UPDATE praxis.issue_ledger SET stage='claimed',holder=%s,claim_token=%s,
              lease_until=now()+%s*interval '1 second',updated_at=now(),done_at=NULL,
              history=history || jsonb_build_array(jsonb_build_object('stage','claimed','at',now(),
                'visibility',""" + VISIBILITY + """,'visibility_reason',""" + VISIBILITY_REASON + """))
            FROM (SELECT repo AS pick_repo,issue AS pick_issue,
                CASE WHEN stage='needs_fix' THEN reason ELSE '' END AS pick_job FROM praxis.issue_ledger c
              WHERE engine=%s AND holder='' AND lease_until IS NULL
                AND (stage='ready' AND (%s OR """ + LAST_DRAFTER + """ IS DISTINCT FROM %s
                       OR %s::jsonb IS NOT NULL AND NOT EXISTS (
                         SELECT 1 FROM jsonb_array_elements(%s::jsonb) o
                         WHERE """ + lane_takes(lane_field("draft"), lane_field("visibility"),
                                                lane_field("decline")) + """))
                       AND """ + lane_takes("%s::text[]", "%s::text[]", "%s::text[]") + """
                     OR """ + agent_job("%s::text[]", "%s::text[]", "%s::text[]") + """)
                AND CASE WHEN %s THEN specification->'adopt'->>'author_family'=ANY(%s)
                  AND specification->'adopt'->>'author_family' <> ANY(
                  ARRAY(SELECT jsonb_array_elements_text(coalesce(
                    %s::jsonb->(""" + VISIBILITY + """), '[]'::jsonb))))
                  ELSE NOT specification ? 'adopt' END
                AND (SELECT count(*) FROM praxis.issue_ledger h WHERE h.engine=c.engine
                     AND h.stage='needs_fix' AND h.hold->>'code'=%s AND (h.hold->>'until')::timestamptz>now()
                     AND coalesce(h.specification->>'target_repo',h.repo)
                       =coalesce(c.specification->>'target_repo',c.repo))<%s
                AND (%s::text IS NULL OR repo||'#'||issue=%s)
              ORDER BY stage='needs_fix' DESC,priority,since,repo,issue FOR UPDATE SKIP LOCKED LIMIT 1) p
            WHERE (repo,issue)=(pick_repo,pick_issue)
            RETURNING repo,issue,specification,""" + VISIBILITY + """ AS visibility,
              """ + FAILURES + """ AS failures,pick_job AS job),
            recorded AS (
              INSERT INTO praxis.runs
                (run_id,key,kind,name,lane,repo,issue,doing,started_at,last_seen,source,updated_at)
              SELECT %s,repo||'#'||issue,'issue','Issue #'||issue,%s,repo,issue,'claimed',now(),now(),%s,now()
              FROM claimed RETURNING run_id)
            SELECT claimed.* FROM claimed CROSS JOIN recorded""",
            (engine, token, lease_seconds, engine, adopting, no_retry_spent, lane, others, others,
             *own(complexities), *own(jobs), adopting, list(author_families),
             Json(adopt_reviewers), BACKOFF_CODE, ROUTE_HELD, item, item,
             no_retry_spent, token, lane, "praxis-" + lane))
        return rows[0] if rows else None

    def assert_owned(self, claim: Claim, *, engine: str, active: tuple[str, ...]) -> bool:
        return bool(self.execute("""
            SELECT issue FROM praxis.issue_ledger WHERE repo=%s AND issue=%s AND engine=%s
            AND claim_token=%s AND holder=%s AND lease_until>now() AND stage=ANY(%s)
            """, (claim.repo, claim.issue, engine, claim.token, engine, list(active))))

    def advance(self, claim: Claim, *, engine: str, stage: str, head: str, reason: str,
                receipt: dict[str, Any], evidence: dict[str, Any], chain_error: bool,
                previous: Sequence[str], terminal: bool) -> bool:
        from psycopg2.extras import Json
        rows = self.execute("""
            WITH advanced AS (UPDATE praxis.issue_ledger SET
              stage=%s,reason=%s,chain_error=%s,updated_at=now(),
              head_sha=CASE WHEN %s='drafted' THEN %s ELSE head_sha END,
              reviewed_sha=CASE WHEN %s IN ('reviewed','found_done','refiled') THEN %s ELSE reviewed_sha END,
              receipt=CASE WHEN %s IN ('landed','found_done','refiled') THEN %s ELSE receipt END,
              holder=CASE WHEN %s THEN '' ELSE holder END,
              lease_until=CASE WHEN %s THEN NULL ELSE lease_until END,
              done_at=CASE WHEN %s THEN now() ELSE done_at END,
              history=history || jsonb_build_array(jsonb_build_object(
                'stage',%s,'at',now(),'reason',%s,'evidence',%s::jsonb,'run',claim_token))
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
            """, (stage, reason, chain_error, stage, head, stage, head, stage, Json(receipt),
                  terminal, terminal, terminal, stage, reason, Json(evidence),
                  claim.repo, claim.issue, engine, claim.token, engine, previous, stage, head, stage, head,
                  stage, terminal, stage, terminal, reason))
        return bool(rows)

    def unclaim(self, claim: Claim, *, engine: str, stage: str, why: str, reason: str) -> bool:
        return bool(self.execute("""
            UPDATE praxis.issue_ledger SET stage=%s,reason=%s,holder='',claim_token='',
              lease_until=NULL,updated_at=now(),since=now(),done_at=CASE WHEN %s THEN now() END,
              history=history || jsonb_build_array(jsonb_build_object(
                'stage',%s,'at',now(),'reason',%s,'run',claim_token))
            WHERE repo=%s AND issue=%s AND engine=%s AND claim_token=%s AND holder=%s
              AND lease_until>now() AND stage='claimed'
            RETURNING issue""", (stage, why, bool(claim.job), stage, reason, claim.repo, claim.issue, engine,
                                 claim.token, engine)))

    def pending_merge(self, claim: Claim, *, engine: str, head: str, pull: int,
                      receipt: dict[str, Any], evidence: dict[str, Any]) -> bool:
        from psycopg2.extras import Json
        rows = self.execute("""
            WITH advanced AS (UPDATE praxis.issue_ledger SET
              stage='pending_merge',reason='',chain_error=false,updated_at=now(),
              receipt=%s,pull=%s,holder='',lease_until=NULL,
              history=history || jsonb_build_array(jsonb_build_object(
                'stage','pending_merge','at',now(),'reason','','evidence',%s::jsonb,'run',claim_token))
            WHERE repo=%s AND issue=%s AND engine=%s AND claim_token=%s AND holder=%s
              AND lease_until>now() AND stage='reviewed' AND head_sha=%s
            RETURNING claim_token), observed AS (
              UPDATE praxis.runs SET doing='pending_merge',last_seen=now(),updated_at=now(),
                outcome='pending_merge',ended_at=now(),reason=''
              WHERE run_id IN (SELECT claim_token FROM advanced) RETURNING run_id)
            SELECT claim_token FROM advanced
            """, (Json(receipt), pull, Json(evidence), claim.repo, claim.issue, engine,
                  claim.token, engine, head))
        return bool(rows)

    def pending(self, engine: str, limit: int) -> list[dict[str, Any]]:
        return self.execute("""
            SELECT repo,issue,pull,receipt,claim_token,specification FROM praxis.issue_ledger
            WHERE engine=%s AND stage='pending_merge' AND holder='' AND lease_until IS NULL
            ORDER BY updated_at,repo,issue LIMIT %s""", (engine, limit))

    def record_merge_wait(self, repo: str, issue: int, *, engine: str, claim_token: str,
                          reason: str) -> None:
        self.execute("""
            UPDATE praxis.issue_ledger SET reason=%s,updated_at=now()
            WHERE repo=%s AND issue=%s AND engine=%s AND stage='pending_merge' AND claim_token=%s
              AND reason IS DISTINCT FROM %s
            """, (reason, repo, issue, engine, claim_token, reason))

    def refresh_adopted(self, repo: str, pull: int, previous: str, head: str, *,
                        pending_token: str | None, engine: str) -> int:
        rows = self.execute("""
            WITH refreshed AS (
              UPDATE praxis.issue_ledger SET stage='ready',reason='adopt_refreshed',
                specification=jsonb_set(specification,'{adopt,head}',to_jsonb(%s::text)),
                head_sha='',reviewed_sha='',receipt='{}',pull=NULL,done_at=NULL,chain_error=false,
                updated_at=now(),since=now(),history=history || jsonb_build_array(jsonb_build_object(
                  'stage','ready','at',now(),'reason','adopt_refreshed','head',%s::text,'run',claim_token))
              WHERE repo=%s AND issue=%s AND engine=%s AND holder='' AND lease_until IS NULL
                AND specification->'adopt'->>'head'=%s
                AND (stage='needs_fix' AND %s::text IS NULL OR stage='pending_merge' AND claim_token=%s)
              RETURNING claim_token),
            recorded AS (
              UPDATE praxis.runs SET outcome='adopt_refreshed',reason='adopt_refreshed',updated_at=now(),
                ended_at=coalesce(ended_at,now()) WHERE run_id IN (SELECT claim_token FROM refreshed))
            SELECT claim_token FROM refreshed
            """, (head, head, repo, pull, engine, previous, pending_token, pending_token))
        return len(rows)

    def settle_merge(self, row: dict[str, Any], stage: str, why: str, state: str, *,
                     engine: str) -> int:
        rows = self.execute("""
            UPDATE praxis.issue_ledger SET stage=%s,reason=%s,updated_at=now(),since=now(),
              done_at=CASE WHEN %s='landed' THEN now() ELSE done_at END,holder='',lease_until=NULL,
              history=history || jsonb_build_array(jsonb_build_object(
                'stage',%s,'at',now(),'reason',%s,'state',%s,'pull',pull,'run',claim_token))
            WHERE repo=%s AND issue=%s AND engine=%s AND stage='pending_merge' AND claim_token=%s
            RETURNING claim_token""", (stage, why, stage, stage, why, state,
                                       row["repo"], row["issue"], engine, row["claim_token"]))
        if not rows:
            return 0
        token = rows[0]["claim_token"]
        if isinstance(token, str) and token:
            self.execute("""UPDATE praxis.runs SET outcome=%s,reason=%s,updated_at=now(),
                ended_at=coalesce(ended_at,now()) WHERE run_id=%s""", (stage, why, token))
        return 1

    def recover(self, engine: str, active: tuple[str, ...], reason: str) -> int:
        return len(self.execute("""
            WITH expired AS (UPDATE praxis.issue_ledger SET stage='needs_fix',holder='',lease_until=NULL,
              reason=%s,updated_at=now(),done_at=now(),history=history || jsonb_build_array(
                jsonb_build_object('stage','needs_fix','at',now(),'reason',%s))
            WHERE engine=%s AND stage=ANY(%s) AND lease_until<=now() RETURNING claim_token)
            , observed AS (UPDATE praxis.runs SET outcome='needs_fix',ended_at=now(),
              last_seen=now(),updated_at=now(),reason=%s
            WHERE run_id IN (SELECT claim_token FROM expired) RETURNING run_id)
            SELECT claim_token FROM expired
            """, (reason, reason, engine, list(active), reason)))

    def daily_rows(self, engine: str, start: datetime, end: datetime) -> list[dict[str, Any]]:
        return self.execute("""
            SELECT l.repo||'#'||l.issue item,coalesce(r.lane,'unknown') drafter,stage,chain_error,history,
                   specification->'adopt'->>'author_family' author_family
            FROM praxis.issue_ledger l LEFT JOIN praxis.runs r ON r.run_id=l.claim_token
            WHERE engine=%s AND EXISTS (
              SELECT 1 FROM jsonb_array_elements(history) h
              WHERE h->>'stage'='claimed'
                AND (h->>'at')::timestamptz >= %s
                AND (h->>'at')::timestamptz < %s)
            """, (engine, start, end))

    def ready_count(self, engine: str) -> int:
        rows = self.execute("SELECT count(*) AS n FROM praxis.issue_ledger WHERE engine=%s AND "
                            "stage='ready'", (engine,))
        return int(rows[0]["n"])

    def sweep_day_row(self, day: date) -> dict[str, Any] | None:
        rows = self.execute("SELECT * FROM praxis.sweep_day WHERE day=%s", (day,))
        return rows[0] if rows else None

    def unclaimable_agent_jobs(self, engine: str, lanes: tuple[dict[str, list[str]], ...],
                               to_agent: str) -> int:
        rows = self.execute("""
            SELECT count(*) AS n FROM praxis.issue_ledger
            WHERE engine=%s AND stage='needs_fix' AND starts_with(reason,%s) AND NOT EXISTS (
              SELECT 1 FROM jsonb_array_elements(%s::jsonb) o
              WHERE """ + agent_job(lane_field("jobs"), lane_field("visibility"),
                                    lane_field("decline")) + """)
            """, (engine, to_agent, json.dumps([dict(lane) for lane in lanes])))
        return int(rows[0]["n"])

    def upsert_runner_metrics(self, day: date, start: datetime, report: dict[str, Any]) -> None:
        from psycopg2.extras import Json
        self.execute("""
            INSERT INTO praxis.sweep_day (day,day_start,status,written_at,runner_metrics)
            VALUES (%s,%s,'open',now(),%s)
            ON CONFLICT (day) DO UPDATE SET runner_metrics=EXCLUDED.runner_metrics
            """, (day, start, Json(report)))

    def budget(self, day: date, start: datetime, meters: dict[str, Any],
               now: datetime) -> dict[str, Any]:
        from psycopg2.extras import Json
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

    def spend(self, meter: dict[str, Any], *, source: str, daily_usd: float | None,
              now: datetime, hold: tuple[str, float | None] | None, line: list[str],
              start: datetime, day_start: datetime, bound: float,
              uncapped_until: datetime | None, engine: str) -> dict[str, Any]:
        with self._cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (",".join(line),))
            own: list[float] = []
            for since, sources in ((start, line), (day_start, [source])):
                cur.execute("""SELECT (SELECT coalesce(sum(coalesce(cost_usd_estimate,%s)),0)
                      FROM nousergon.llm_trace_v1 WHERE callsite=ANY(%s) AND started_at>=%s)
                    + (SELECT coalesce(sum(hold_usd),0) FROM praxis.issue_ledger
                      WHERE hold_source=ANY(%s) AND lease_until>now()) AS usd""",
                            (bound, sources, since, sources))
                row = cur.fetchone()
                own.append(float(row["usd"]) if row is not None else 0.0)
            verdict = spend_allowed(meter, own[0], now, own_today=own[1], daily_usd=daily_usd,
                                    uncapped_until=uncapped_until)
            if hold is not None and verdict["allowed"] is True:
                held = verdict["left_usd"] if hold[1] is None else min(verdict["left_usd"], hold[1])
                cur.execute("""UPDATE praxis.issue_ledger SET hold_source=%s,hold_usd=%s
                    WHERE claim_token=%s AND holder=%s AND lease_until>now() RETURNING issue""",
                            (source, 0.0 if verdict["uncapped"] else held, hold[0], engine))
                verdict["held_usd"] = held if cur.fetchall() else 0.0
        return verdict

    def release(self, token: str) -> None:
        self.execute("UPDATE praxis.issue_ledger SET hold_usd=0 WHERE claim_token=%s", (token,))

    def record_selection(self, day: date, start: datetime, selection: dict[str, Any],
                         lanes: tuple[str, ...]) -> None:
        from psycopg2.extras import Json
        with self._cursor() as cur:
            cur.execute("""INSERT INTO praxis.sweep_day(day,day_start,status,written_at,budget_metrics)
                VALUES (%s,%s,'open',now(),jsonb_build_object('selection',%s::jsonb))
                ON CONFLICT(day) DO UPDATE SET budget_metrics=praxis.sweep_day.budget_metrics
                  || jsonb_build_object('selection',%s::jsonb)""",
                (day, start, Json(selection), Json(selection)))
            for lane in lanes:
                cur.execute("""UPDATE praxis.sweep_day SET budget_metrics=jsonb_set(
                    budget_metrics,'{no_reviewer_waits}',
                    coalesce(budget_metrics->'no_reviewer_waits','{}'::jsonb) ||
                    jsonb_build_object(%s::text,
                      coalesce((budget_metrics->'no_reviewer_waits'->>%s)::int,0)+1))
                    WHERE day=%s""", (lane, lane, day))

    def needs_fix_rows(self, engine: str, keys: list[tuple[str, int]] | None,
                       before: datetime, no_retry_spent: str,
                       to_agent: str) -> list[dict[str, Any]]:
        scope = "" if keys is None else "AND (repo,issue) IN (SELECT * FROM unnest(%s::text[], %s::int[]))"
        params: tuple[object, ...] = (no_retry_spent, engine,
                                      *(() if keys is None else ([k[0] for k in keys], [k[1] for k in keys])),
                                      before, to_agent + "%")
        return self.execute("SELECT repo,issue,reason,history,hold,claim_token,"
                            "specification ? 'adopt' AS adopted," + FAILURES + """ AS failures
            FROM praxis.issue_ledger
            WHERE engine=%s AND stage='needs_fix' AND holder='' AND lease_until IS NULL
              """ + scope + """ AND updated_at < %s AND reason NOT LIKE %s""", params)

    def _rewrite(self, assignments: str, rows: list[tuple[dict[str, Any], str]],
                 before: datetime, engine: str) -> list[dict[str, Any]]:
        if not rows:
            return []
        return self.execute("UPDATE praxis.issue_ledger AS l " + assignments + """
            FROM unnest(%s::text[], %s::int[], %s::text[], %s::text[], %s::text[])
              AS s(repo,issue,was,token,why)
            WHERE l.repo=s.repo AND l.issue=s.issue AND l.reason=s.was AND l.claim_token=s.token
              AND l.engine=%s AND l.stage='needs_fix' AND l.holder='' AND l.lease_until IS NULL
              AND l.updated_at < %s
            RETURNING l.issue""",
            ([r["repo"] for r, _ in rows], [r["issue"] for r, _ in rows], [r["reason"] for r, _ in rows],
             [r["claim_token"] for r, _ in rows], [why for _, why in rows], engine, before))

    def rewrite_hold(self, rows: list[tuple[dict[str, Any], dict[str, Any]]],
                     before: datetime, engine: str) -> None:
        self._rewrite("SET hold=s.why::jsonb",
                      [(r, json.dumps(hold)) for r, hold in rows], before, engine)

    def rewrite_reason(self, rows: list[tuple[dict[str, Any], str]], before: datetime,
                       engine: str) -> list[dict[str, Any]]:
        return self._rewrite("SET reason=s.why,updated_at=now()", rows, before, engine)

    def rewrite_requeue_ready(self, rows: list[tuple[dict[str, Any], str]],
                              before: datetime, engine: str) -> list[dict[str, Any]]:
        return self._rewrite("""SET stage='ready',reason=s.why,updated_at=now(),since=now(),
              chain_error=false,done_at=NULL,claim_token='',hold='{}'::jsonb,history=l.history
              || jsonb_build_array(jsonb_build_object('stage','ready','at',now(),'reason',s.why))""",
                             rows, before, engine)

    def rewrite_withdraw_failed(self, rows: list[tuple[dict[str, Any], str]],
                                before: datetime, engine: str) -> list[dict[str, Any]]:
        return self._rewrite("""SET stage='""" + WITHDRAWN + """',reason='withdrawn: '||s.why,
              updated_at=now(),since=now(),history=l.history || jsonb_build_array(jsonb_build_object(
                'stage','""" + WITHDRAWN + """','at',now(),'reason','withdrawn: '||s.why,'from','needs_fix',
                'held_reason',s.was))""", rows, before, engine)
