"""One durable issue state machine; no deployment facts or model calls."""
from __future__ import annotations

import re
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from typing import Any
from uuid import uuid4

import psycopg2
from psycopg2.extras import Json, RealDictCursor

from praxis.sweep_day import SweepCalendar

ENGINE = "praxis-run"
ACTIVE = ("claimed", "drafted", "reviewed")
NEXT = {"claimed": "drafted", "drafted": "reviewed", "reviewed": "landed"}
SHA = re.compile(r"[0-9a-f]{40}")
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
CREATE TABLE IF NOT EXISTS praxis.sweep_day (
 day date PRIMARY KEY, day_start timestamptz NOT NULL, status text NOT NULL, written_at timestamptz NOT NULL);
ALTER TABLE praxis.sweep_day ADD COLUMN IF NOT EXISTS runner_metrics jsonb;
ALTER TABLE praxis.sweep_day ADD COLUMN IF NOT EXISTS budget_metrics jsonb NOT NULL DEFAULT '{}';
"""


class LostLease(RuntimeError):
    """The caller no longer owns this issue; no more external effects are permitted."""


@dataclass(frozen=True)
class Issue:
    repo: str
    issue: int
    files: list[str]
    checks: list[str]
    acceptance: list[str]
    visibility: str
    complexity: str
    priority: int = 99
    target_repo: str = ""

    def validate(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?", self.repo):
            raise ValueError("invalid tracker repository key")
        if "/" not in self.repo and not self.target_repo:
            raise ValueError("short tracker keys require target_repo")
        if self.target_repo and not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", self.target_repo):
            raise ValueError("target_repo must be owner/name")
        if type(self.issue) is not int or self.issue < 1:
            raise ValueError("issue must be a positive integer")
        for name in ("files", "checks", "acceptance"):
            values = getattr(self, name)
            if not isinstance(values, list) or not values or any(
                not isinstance(v, str) or not v.strip() for v in values
            ):
                raise ValueError(f"{name} must contain nonempty strings")
        if any(p.startswith("/") or ".." in p.split("/") for p in self.files):
            raise ValueError("files must be repository-relative")
        if self.visibility not in ("public", "private") or self.complexity not in ("low", "mid", "high"):
            raise ValueError("unknown visibility or complexity")
        if type(self.priority) is not int:
            raise ValueError("priority must be an integer")


@dataclass(frozen=True)
class Claim:
    repo: str
    issue: int
    token: str
    specification: dict[str, Any]


class Ledger:
    def __init__(self, dsn: str, *, calendar: SweepCalendar | None = None) -> None:
        self.dsn = dsn
        self.calendar = calendar or SweepCalendar()

    def _execute(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with closing(psycopg2.connect(self.dsn, connect_timeout=10)) as conn:
            with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SET statement_timeout=\'30s\'")
                cur.execute(sql, params)
                return [dict(r) for r in cur.fetchall()] if cur.description else []

    def install(self) -> None:
        """Add columns only; preserve existing stages, rows, leases and callers."""
        self._execute(SCHEMA)
        from praxis.telemetry import SCHEMA as telemetry_schema
        self._execute(telemetry_schema)

    def record_run(self, claim: Claim, *, lane: str, step: str, reason: str = "",
                   terminal: bool = False, reviewer: str = "") -> None:
        source = "praxis-" + lane
        self._execute("""INSERT INTO praxis.runs
            (run_id,key,kind,name,lane,repo,issue,doing,started_at,last_seen,state_changed_at,
             ended_at,outcome,reason,source,updated_at,call_count,cost_usd,reviewer)
            VALUES (%s,%s,'issue',%s,%s,%s,%s,%s,now(),now(),now(),
                    CASE WHEN %s THEN now() ELSE NULL END,%s,%s,%s,now(),
                    (SELECT count(*) FROM nousergon.llm_trace_v1 WHERE run_id=%s),
                    (SELECT CASE WHEN count(cost_usd_estimate)=count(*) THEN sum(cost_usd_estimate) END
                     FROM nousergon.llm_trace_v1 WHERE run_id=%s),%s)
            ON CONFLICT(run_id) DO UPDATE SET doing=EXCLUDED.doing,last_seen=now(),state_changed_at=now(),
             ended_at=EXCLUDED.ended_at,outcome=EXCLUDED.outcome,reason=EXCLUDED.reason,
             updated_at=now(),call_count=EXCLUDED.call_count,cost_usd=EXCLUDED.cost_usd,
             reviewer=CASE WHEN EXCLUDED.reviewer='' THEN praxis.runs.reviewer ELSE EXCLUDED.reviewer END""",
            (claim.token, f"{claim.repo}#{claim.issue}", f"Issue #{claim.issue}", lane, claim.repo,
             claim.issue, step, terminal, step if terminal else None, reason, source,
             claim.token, claim.token, reviewer))

    def admit(self, issue: Issue, *, adopt_ready: bool = False) -> bool:
        """Insert new work or explicitly adopt an unleased legacy ready issue."""
        issue.validate()
        return bool(self._execute("""
            INSERT INTO praxis.issue_ledger
              (repo,issue,stage,lane,owner,reason,since,updated_at,engine,specification,priority,history)
            VALUES (%s,%s,'ready',%s,%s,'admitted',now(),now(),%s,%s,%s,
                    jsonb_build_array(jsonb_build_object('stage','ready','at',now())))
            ON CONFLICT (repo,issue) DO UPDATE SET
              engine=EXCLUDED.engine, owner=EXCLUDED.owner, lane=EXCLUDED.lane,
              specification=EXCLUDED.specification, priority=EXCLUDED.priority, updated_at=now(),
              history=praxis.issue_ledger.history || jsonb_build_array(jsonb_build_object(
                'stage','ready','at',now(),'reason','adopted legacy ready issue'))
            WHERE %s AND praxis.issue_ledger.engine='' AND praxis.issue_ledger.stage='ready'
              AND praxis.issue_ledger.owner='sweep' AND praxis.issue_ledger.holder=''
              AND praxis.issue_ledger.lease_until IS NULL
            RETURNING issue
            """, (issue.repo, issue.issue, ENGINE, ENGINE, ENGINE, Json(asdict(issue)),
                  issue.priority, adopt_ready)))

    def adopt_frozen(self, issue: Issue, *, note: str) -> str | None:
        """Adopt an old-engine row frozen at any non-terminal stage into ``ready``.

        The old engine is off, so its rows outside ``ready`` can never move again. The caller
        decides the issue is admissible (open, prepared, unblocked); this moves only a row no
        engine of this package owns, that no live lease holds and that is not ``done``. The
        history records ``note`` and the stage the row left. Returns that stage, or None.
        """
        issue.validate()
        if not note.strip():
            raise ValueError("adoption requires a note")
        rows = self._execute("""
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
            """, (ENGINE, ENGINE, ENGINE, Json(asdict(issue)), issue.priority, note, note,
                  issue.repo, issue.issue, ENGINE))
        return str(rows[0]["stage"]) if rows else None

    def preview(self, limit: int = 3) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        return self._execute("""
            SELECT repo,issue,specification FROM praxis.issue_ledger
            WHERE engine=%s AND stage='ready' AND holder='' AND lease_until IS NULL
            ORDER BY priority,since,repo,issue LIMIT %s""", (ENGINE, limit))

    def get(self, repo: str, issue: int) -> dict[str, Any]:
        rows = self._execute("SELECT * FROM praxis.issue_ledger WHERE repo=%s AND issue=%s", (repo, issue))
        if not rows:
            raise KeyError((repo, issue))
        return rows[0]

    def claim(self, lease_seconds: int, *,
              complexities: tuple[str, ...] = ("low", "mid", "high"), lane: str = "codex",
              visibilities: tuple[str, ...] = ("public", "private"), item: str | None = None) -> Claim | None:
        if type(lease_seconds) is not int or not 1 <= lease_seconds <= 86400:
            raise ValueError("invalid lease duration")
        if not complexities or not set(complexities) <= {"low", "mid", "high"}:
            raise ValueError("invalid complexity filter")
        if not visibilities or not set(visibilities) <= {"public", "private"}:
            raise ValueError("invalid visibility filter")
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,63}", lane):
            raise ValueError("invalid lane name")
        token = str(uuid4())
        rows = self._execute("""
            WITH claimed AS (UPDATE praxis.issue_ledger SET stage='claimed',holder=%s,claim_token=%s,
              lease_until=now()+%s*interval '1 second',updated_at=now(),
              history=history || jsonb_build_array(jsonb_build_object('stage','claimed','at',now()))
            WHERE (repo,issue)=(SELECT repo,issue FROM praxis.issue_ledger
              WHERE engine=%s AND stage='ready' AND holder='' AND lease_until IS NULL
                AND specification->>'complexity'=ANY(%s) AND specification->>'visibility'=ANY(%s)
                AND (%s::text IS NULL OR repo||'#'||issue=%s)
              ORDER BY priority,since,repo,issue FOR UPDATE SKIP LOCKED LIMIT 1)
            RETURNING repo,issue,specification), recorded AS (
              INSERT INTO praxis.runs
                (run_id,key,kind,name,lane,repo,issue,doing,started_at,last_seen,source,updated_at)
              SELECT %s,repo||'#'||issue,'issue','Issue #'||issue,%s,repo,issue,'claimed',now(),now(),%s,now()
              FROM claimed RETURNING run_id)
            SELECT claimed.* FROM claimed CROSS JOIN recorded""",
            (ENGINE, token, lease_seconds, ENGINE, list(complexities), list(visibilities), item, item,
             token, lane, "praxis-" + lane))
        return Claim(rows[0]["repo"], rows[0]["issue"], token, rows[0]["specification"]) if rows else None

    def assert_owned(self, claim: Claim) -> None:
        rows = self._execute("""
            SELECT issue FROM praxis.issue_ledger WHERE repo=%s AND issue=%s AND engine=%s
            AND claim_token=%s AND holder=%s AND lease_until>now() AND stage=ANY(%s)
            """, (claim.repo, claim.issue, ENGINE, claim.token, ENGINE, list(ACTIVE)))
        if not rows:
            raise LostLease("claim lost or expired")

    def advance(self, claim: Claim, stage: str, *, head: str = "", reason: str = "",
                receipt: dict[str, Any] | None = None, chain_error: bool = False,
                evidence: dict[str, Any] | None = None) -> None:
        if stage not in (*NEXT.values(), "needs_fix"):
            raise ValueError("invalid transition")
        if stage != "needs_fix" and not SHA.fullmatch(head):
            raise ValueError("exact head SHA required")
        if stage == "needs_fix" and not reason.strip():
            raise ValueError("needs_fix requires a reason")
        previous = list(ACTIVE) if stage == "needs_fix" else [next(k for k, v in NEXT.items() if v == stage)]
        terminal = stage in ("landed", "needs_fix")
        rows = self._execute("""
            WITH advanced AS (UPDATE praxis.issue_ledger SET
              stage=%s,reason=%s,chain_error=%s,updated_at=now(),
              head_sha=CASE WHEN %s='drafted' THEN %s ELSE head_sha END,
              reviewed_sha=CASE WHEN %s='reviewed' THEN %s ELSE reviewed_sha END,
              receipt=CASE WHEN %s='landed' THEN %s ELSE receipt END,
              holder=CASE WHEN %s THEN '' ELSE holder END,
              lease_until=CASE WHEN %s THEN NULL ELSE lease_until END,
              done_at=CASE WHEN %s THEN now() ELSE done_at END,
              history=history || jsonb_build_array(jsonb_build_object(
                'stage',%s,'at',now(),'reason',%s,'evidence',%s::jsonb))
            WHERE repo=%s AND issue=%s AND engine=%s AND claim_token=%s AND holder=%s
              AND lease_until>now() AND stage=ANY(%s)
              AND (%s=ANY(ARRAY['drafted','needs_fix']) OR head_sha=%s)
              AND (%s<>'landed' OR reviewed_sha=%s)
            RETURNING claim_token), observed AS (
              UPDATE praxis.runs SET doing=%s,last_seen=now(),updated_at=now(),
                outcome=CASE WHEN %s THEN %s ELSE outcome END,
                ended_at=CASE WHEN %s THEN now() ELSE ended_at END,reason=%s
              WHERE run_id IN (SELECT claim_token FROM advanced) RETURNING run_id)
            SELECT claim_token FROM advanced
            """, (stage, reason, chain_error, stage, head, stage, head, stage, Json(receipt or {}),
                  terminal, terminal, terminal, stage, reason, Json(evidence or {}),
                  claim.repo, claim.issue, ENGINE,
                  claim.token, ENGINE, previous, stage, head, stage, head,
                  stage, terminal, stage, terminal, reason))
        if not rows:
            raise LostLease("claim lost, expired, or transition/head mismatch")

    def recover(self) -> int:
        """Expired runs require reconciliation, never blind retries of external effects."""
        return len(self._execute("""
            WITH expired AS (UPDATE praxis.issue_ledger SET stage='needs_fix',holder='',lease_until=NULL,
              reason='lease expired; inspect external effects before retry',updated_at=now(),done_at=now(),
              history=history || jsonb_build_array(jsonb_build_object(
                'stage','needs_fix','at',now(),
                'reason','lease expired; inspect external effects before retry'))
            WHERE engine=%s AND stage=ANY(%s) AND lease_until<=now() RETURNING claim_token)
            , observed AS (UPDATE praxis.runs SET outcome='needs_fix',ended_at=now(),
              last_seen=now(),updated_at=now(),
              reason='lease expired; inspect external effects before retry'
            WHERE run_id IN (SELECT claim_token FROM expired) RETURNING run_id)
            SELECT claim_token FROM expired
            """, (ENGINE, list(ACTIVE))))

    def daily(self, day: date) -> dict[str, Any]:
        """Sweep-day outcomes for claims made by this engine, never draft counts as output."""
        start, end = self.calendar.bounds(day)
        rows = self._execute("""
            SELECT l.repo||'#'||l.issue item,coalesce(r.lane,'unknown') drafter,stage,chain_error,history
            FROM praxis.issue_ledger l LEFT JOIN praxis.runs r ON r.run_id=l.claim_token
            WHERE engine=%s AND EXISTS (
              SELECT 1 FROM jsonb_array_elements(history) h
              WHERE h->>'stage'='claimed'
                AND (h->>'at')::timestamptz >= %s
                AND (h->>'at')::timestamptz < %s)
            """, (ENGINE, start, end))
        result = {name: sum(r["stage"] == name for r in rows) for name in ("landed", "needs_fix")}
        result["claimed"] = len(rows)
        # Each landing names its drafter: the run's lane is the model that drafted the claimed item.
        result["drafted_by"] = {r["item"]: r["drafter"] for r in rows if r["stage"] == "landed"}
        result["unresolved"] = sum(r["stage"] not in ("landed", "needs_fix") for r in rows)
        result["chain_errors"] = sum(bool(r["chain_error"]) for r in rows)
        result["expired_leases"] = sum(any(
            str(h.get("reason", "")).startswith("lease expired") for h in r["history"]) for r in rows)
        result["ready"] = self._execute("SELECT count(*) AS n FROM praxis.issue_ledger WHERE engine=%s AND "
                                        "stage='ready'", (ENGINE,))[0]["n"]
        result["complete_day"] = end <= datetime.now(UTC)
        result["clean"] = bool(result["complete_day"] and result["landed"] >= 1 and not any(
            result[k] for k in ("unresolved", "chain_errors", "expired_leases")))
        return result

    def publish_daily(self, day: date, *, old_engine_lines: int, package_lines: int) -> dict[str, Any]:
        """Write to the shared nightly table without replacing another producer's columns."""
        if old_engine_lines < 0 or package_lines < 0:
            raise ValueError("line counts must be measured nonnegative integers")
        report = {**self.daily(day), "old_engine_lines": old_engine_lines, "package_lines": package_lines}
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
        with closing(psycopg2.connect(self.dsn, connect_timeout=10)) as conn:
            with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SET statement_timeout='30s'")
                cur.execute("""INSERT INTO praxis.sweep_day(day,day_start,status,written_at)
                    VALUES (%s,%s,'open',now())
                    ON CONFLICT(day) DO NOTHING""", (day, start))
                cur.execute("SELECT budget_metrics FROM praxis.sweep_day WHERE day=%s FOR UPDATE", (day,))
                previous = cur.fetchone()["budget_metrics"]
                results = {model: evaluate(meter, previous.get(model, {}), now)
                           for model, meter in meters.items()}
                cur.execute("UPDATE praxis.sweep_day SET budget_metrics=%s WHERE day=%s",
                            (Json({**previous, **results}), day))
        return {"allowed": bool(results) and all(r["allowed"] for r in results.values()), "models": results}

    def spend(self, meter: dict[str, Any], *, source: str, daily_usd: float,
              now: datetime) -> dict[str, Any]:
        """A dollar-line model's admission: the operator's reading plus this engine's own recorded
        calls of that model in the period and in the sweep day. An unpriced call counts at the bound."""
        from praxis.budget import spend_allowed

        own: list[float] | None = None
        try:
            start = datetime.fromisoformat(meter["period_start"])
            bound = meter["next_call_usd"]
            day_start, _ = self.calendar.bounds(self.calendar.day(now))
            if start.tzinfo is not None and type(bound) in (int, float):
                rows = [self._execute("""
                    SELECT coalesce(sum(cost_usd_estimate),0) AS priced,
                           count(*) FILTER (WHERE cost_usd_estimate IS NULL) AS unpriced
                    FROM nousergon.llm_trace_v1 WHERE callsite=%s AND started_at>=%s""", (source, since))[0]
                    for since in (start, day_start)]
                own = [float(row["priced"]) + int(row["unpriced"]) * float(bound) for row in rows]
        except (KeyError, TypeError, ValueError):
            own = None
        return spend_allowed(meter, own[0] if own else None, now,
                             own_today=own[1] if own else None, daily_usd=daily_usd)

    def record_selection(self, now: datetime, selection: dict[str, Any]) -> None:
        """The latest pairing decision and every refusal reason, beside the day's meters."""
        day = self.calendar.day(now)
        start, _ = self.calendar.bounds(day)
        self._execute("""INSERT INTO praxis.sweep_day(day,day_start,status,written_at,budget_metrics)
            VALUES (%s,%s,'open',now(),jsonb_build_object('selection',%s::jsonb))
            ON CONFLICT(day) DO UPDATE SET budget_metrics=praxis.sweep_day.budget_metrics
              || jsonb_build_object('selection',%s::jsonb)""",
            (day, start, Json(selection), Json(selection)))

    def requeue(self, keys: list[tuple[str, int]], *, reason: str, before: datetime | None = None) -> int:
        """Return a first-failure needs_fix row of a still-ready issue to ready, once.

        Only a failure from before ``before`` (default: the start of the current sweep day) is
        requeued, so every item claimed in a day ends that day landed or needs_fix with its
        reason; a same-day requeue left it in ready, counted unresolved (2026-12-07: 14 of 34).
        A second needs_fix stays needs_fix. An expired lease or an uncertain landing is never
        requeued: its external effects need reconciling by a person first.
        """
        if not keys:
            return 0
        if not reason.strip():
            raise ValueError("requeue requires a reason")
        before = before or self.calendar.bounds(self.calendar.day(datetime.now(UTC)))[0]
        return len(self._execute("""
            UPDATE praxis.issue_ledger SET stage='ready',reason=%s,updated_at=now(),since=now(),
              chain_error=false,done_at=NULL,claim_token='',
              history=history || jsonb_build_array(jsonb_build_object('stage','ready','at',now(),'reason',%s))
            WHERE engine=%s AND stage='needs_fix' AND holder='' AND lease_until IS NULL
              AND (repo,issue) IN (SELECT * FROM unnest(%s::text[], %s::int[]))
              AND reason NOT LIKE 'lease expired%%' AND reason NOT LIKE '%%landing uncertain%%'
              AND updated_at < %s
              AND (SELECT count(*) FROM jsonb_array_elements(history) h
                   WHERE h->>'stage'='needs_fix') < 2
            RETURNING issue""", (reason, reason, ENGINE, [k[0] for k in keys], [k[1] for k in keys], before)))
