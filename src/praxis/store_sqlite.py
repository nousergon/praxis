"""SQLite ledger store: stdlib sqlite3, one file, JSON text and ISO timestamps."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from praxis.budget import evaluate, spend_allowed
from praxis.ledger import BACKOFF_CODE, ROUTE_HELD, TO_AGENT, WITHDRAWN

if TYPE_CHECKING:
    from praxis.ledger import Claim
    from praxis.records import Issue

_JSON_COLUMNS = {"specification", "receipt", "history", "publication", "hold",
                 "budget_metrics", "runner_metrics", "record"}
_LIST_COLUMNS = {"reviewers"}
_DATETIME_COLUMNS = {"since", "updated_at", "lease_until", "done_at", "started_at",
                     "last_seen", "state_changed_at", "ended_at", "written_at",
                     "ruled_at", "inserted_at", "day_start"}
_BOOL_COLUMNS = {"chain_error", "may_draft"}
_TABLE_NAMES = re.compile(
    r"\b(?:praxis|nousergon)\.(issue_ledger|runs|model_policy|sweep_day|llm_trace_v1)\b")

SCHEMA = """
CREATE TABLE IF NOT EXISTS issue_ledger (
 repo TEXT NOT NULL, issue INTEGER NOT NULL, stage TEXT NOT NULL,
 lane TEXT NOT NULL DEFAULT '', owner TEXT NOT NULL DEFAULT '',
 reason TEXT NOT NULL DEFAULT '',
 since TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
 updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
 holder TEXT NOT NULL DEFAULT '', lease_until TEXT, engine TEXT NOT NULL DEFAULT '',
 claim_token TEXT NOT NULL DEFAULT '', specification TEXT NOT NULL DEFAULT '{}',
 priority INTEGER NOT NULL DEFAULT 99, head_sha TEXT NOT NULL DEFAULT '',
 reviewed_sha TEXT NOT NULL DEFAULT '', receipt TEXT NOT NULL DEFAULT '{}',
 history TEXT NOT NULL DEFAULT '[]', done_at TEXT,
 chain_error INTEGER NOT NULL DEFAULT 0, hold_source TEXT NOT NULL DEFAULT '',
 hold_usd REAL NOT NULL DEFAULT 0, publication TEXT NOT NULL DEFAULT '{}',
 hold TEXT NOT NULL DEFAULT '{}', pull INTEGER,
 PRIMARY KEY(repo,issue));
CREATE TABLE IF NOT EXISTS runs (
 run_id TEXT PRIMARY KEY, key TEXT NOT NULL, kind TEXT NOT NULL, name TEXT NOT NULL,
 lane TEXT NOT NULL DEFAULT '', repo TEXT NOT NULL DEFAULT '', issue INTEGER,
 doing TEXT NOT NULL DEFAULT '', started_at TEXT, last_seen TEXT NOT NULL,
 state_changed_at TEXT, ended_at TEXT, outcome TEXT, reason TEXT NOT NULL DEFAULT '',
 turns INTEGER, cost_usd REAL, call_count INTEGER, source TEXT NOT NULL,
 updated_at TEXT NOT NULL, reviewer TEXT NOT NULL DEFAULT '',
 family TEXT NOT NULL DEFAULT '', tokens_out INTEGER, max_turn_tokens_out INTEGER,
 max_request_tokens INTEGER, policy_rule TEXT, policy_sha TEXT);
CREATE TABLE IF NOT EXISTS model_policy (
 policy_sha TEXT NOT NULL, model TEXT NOT NULL, complexity TEXT NOT NULL, visibility TEXT NOT NULL,
 may_draft INTEGER NOT NULL, review TEXT NOT NULL CHECK (review IN ('required','tests_alone')),
 reviewers TEXT NOT NULL, ruling TEXT, ruled_at TEXT, validator_flag TEXT,
 written_at TEXT NOT NULL, PRIMARY KEY(policy_sha,model,complexity,visibility));
CREATE TABLE IF NOT EXISTS sweep_day (
 day TEXT PRIMARY KEY, day_start TEXT NOT NULL, status TEXT NOT NULL, written_at TEXT NOT NULL,
 runner_metrics TEXT, budget_metrics TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS llm_trace_v1 (
 call_id TEXT PRIMARY KEY, trace_id TEXT NOT NULL, span_id TEXT NOT NULL, started_at TEXT NOT NULL,
 duration_ms REAL, callsite TEXT, lane TEXT, family TEXT, provider TEXT,
 request_model TEXT, response_model TEXT, status TEXT, error_type TEXT,
 tokens_in INTEGER, tokens_out INTEGER, tokens_cached INTEGER, cost_usd_estimate REAL,
 input_sha256 TEXT, output_sha256 TEXT, run_id TEXT, record TEXT NOT NULL,
 inserted_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')));
"""

_ADD_COLUMNS = {
    "issue_ledger": [
        ("holder", "TEXT NOT NULL DEFAULT ''"), ("lease_until", "TEXT"),
        ("engine", "TEXT NOT NULL DEFAULT ''"), ("claim_token", "TEXT NOT NULL DEFAULT ''"),
        ("specification", "TEXT NOT NULL DEFAULT '{}'"), ("priority", "INTEGER NOT NULL DEFAULT 99"),
        ("head_sha", "TEXT NOT NULL DEFAULT ''"), ("reviewed_sha", "TEXT NOT NULL DEFAULT ''"),
        ("receipt", "TEXT NOT NULL DEFAULT '{}'"), ("history", "TEXT NOT NULL DEFAULT '[]'"),
        ("done_at", "TEXT"), ("chain_error", "INTEGER NOT NULL DEFAULT 0"),
        ("hold_source", "TEXT NOT NULL DEFAULT ''"), ("hold_usd", "REAL NOT NULL DEFAULT 0"),
        ("publication", "TEXT NOT NULL DEFAULT '{}'"), ("hold", "TEXT NOT NULL DEFAULT '{}'"),
        ("pull", "INTEGER"),
    ],
    "runs": [
        ("reviewer", "TEXT NOT NULL DEFAULT ''"), ("family", "TEXT NOT NULL DEFAULT ''"),
        ("tokens_out", "INTEGER"), ("max_turn_tokens_out", "INTEGER"),
        ("max_request_tokens", "INTEGER"), ("policy_rule", "TEXT"), ("policy_sha", "TEXT"),
    ],
    "sweep_day": [
        ("runner_metrics", "TEXT"), ("budget_metrics", "TEXT NOT NULL DEFAULT '{}'"),
    ],
}


def _now() -> datetime:
    return datetime.now(UTC)


def _ts(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _parse_ts(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    parsed = datetime.fromisoformat(str(value))
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


sqlite3.register_adapter(datetime, _ts)
sqlite3.register_adapter(date, lambda value: value.isoformat())


def _as_dict(value: object) -> dict[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def _as_history(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [cast(dict[str, Any], item) for item in cast(list[object], value)
            if isinstance(item, dict)]


def _digest(specification: dict[str, Any]) -> str:
    return hashlib.md5(_json(specification).encode()).hexdigest()


def _visibility(specification: dict[str, Any], publication: dict[str, Any]) -> str:
    if publication.get("digest") == _digest(specification):
        value = publication.get("visibility")
        return str(value) if isinstance(value, str) else str(specification.get("visibility", ""))
    return str(specification.get("visibility", ""))


def _visibility_reason(specification: dict[str, Any], publication: dict[str, Any]) -> str:
    if publication.get("digest") == _digest(specification):
        value = publication.get("reason")
        return str(value) if isinstance(value, str) else "intake: the specification visibility"
    return "intake: the specification visibility"


def _lane_takes(specification: dict[str, Any], publication: dict[str, Any],
                complexities: list[str] | tuple[str, ...],
                visibilities: list[str] | tuple[str, ...],
                declined: list[str] | tuple[str, ...]) -> bool:
    if specification.get("complexity") not in complexities:
        return False
    if _visibility(specification, publication) not in visibilities:
        return False
    if not declined:
        return True
    marks = specification.get("marks")
    if not isinstance(marks, list):
        return False
    return not any(mark in declined for mark in cast(list[object], marks))


def _agent_job(row: dict[str, Any], specification: dict[str, Any], publication: dict[str, Any],
               jobs: tuple[str, ...], visibilities: tuple[str, ...],
               declined: tuple[str, ...], to_agent: str) -> bool:
    return (row["stage"] == "needs_fix" and str(row["reason"]).startswith(to_agent)
            and "adopt" not in specification
            and _lane_takes(specification, publication, jobs, visibilities, declined))


def _normalize(mapping: sqlite3.Row | Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    keys = list(mapping.keys())
    for key in keys:
        value: object = mapping[key]
        if (key in _JSON_COLUMNS or key in _LIST_COLUMNS) and isinstance(value, str):
            with suppress(ValueError):
                value = json.loads(value)
        elif key in _DATETIME_COLUMNS and value is not None:
            value = _parse_ts(value)
        elif key == "day" and isinstance(value, str):
            value = date.fromisoformat(value)
        elif key in _BOOL_COLUMNS and value is not None:
            value = bool(value)
        out[key] = value
    return out


def _bind(value: object) -> object:
    if isinstance(value, datetime):
        return _ts(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return _json(cast(dict[str, Any], value))
    if isinstance(value, list):
        return _json(cast(list[Any], value))
    return value


def _sqlite_md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


class SQLiteStore:
    backend = "sqlite"

    def __init__(self, dsn: str, path: str) -> None:
        self.dsn = dsn
        self._shared_memory = path == ":memory:"
        if self._shared_memory:
            self.path = f"file:praxis-{id(self)}?mode=memory&cache=shared"
            self._keeper: sqlite3.Connection | None = sqlite3.connect(
                self.path, uri=True, check_same_thread=False)
        else:
            self.path = path
            self._keeper = None

    @contextmanager
    def _connect(self, *, immediate: bool = False) -> Generator[sqlite3.Connection, None, None]:
        if not self._shared_memory:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None,
                               uri=self._shared_memory)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.create_function("now", 0, lambda: _ts(_now()))
        conn.create_function("md5", 1, _sqlite_md5)
        try:
            if immediate:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if immediate:
                conn.execute("COMMIT")
        except BaseException:
            if immediate:
                with suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _translate(self, sql: str) -> str:
        return _TABLE_NAMES.sub(lambda m: m.group(1), sql).replace("%s", "?")

    def execute(self, sql: str, params: tuple[object, ...] = ()) -> list[dict[str, Any]]:
        translated = self._translate(sql)
        bound = tuple(_bind(p) for p in params)
        with self._connect() as conn:
            cur = conn.execute(translated, bound)
            if cur.description is not None:
                return [_normalize(row) for row in cur.fetchall()]
            return []

    def install(self) -> None:
        with self._connect() as conn:
            if not self._shared_memory:
                conn.execute("PRAGMA journal_mode=WAL")
            for statement in SCHEMA.split(";"):
                if statement.strip():
                    conn.execute(statement)
            for table, columns in _ADD_COLUMNS.items():
                existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
                for name, definition in columns:
                    if name not in existing:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")

    def record_run(self, *, token: str, repo: str, issue: int, lane: str, step: str,
                   reason: str, terminal: bool, reviewer: str, family: str,
                   policy_rule: str | None, policy_sha: str | None) -> None:
        now = _now()
        now_s = _ts(now)
        with self._connect(immediate=True) as conn:
            traces: list[dict[str, Any]] = [_normalize(r) for r in conn.execute(
                "SELECT * FROM llm_trace_v1 WHERE run_id=?", (token,)).fetchall()]
            n = len(traces)
            costs: list[float | None] = [cast(float | None, t.get("cost_usd_estimate"))
                                         for t in traces]
            usd: float | None = (float(sum(c for c in costs if c is not None))
                                 if n and all(c is not None for c in costs) else None)
            draft: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for t in traces:
                record = _as_dict(t.get("record"))
                krepis = _as_dict(record.get("krepis"))
                if krepis.get("step") == "draft":
                    draft.append((t, krepis))
            turns: int | None = None
            if draft:
                turns = 0
                for _, k in draft:
                    raw_turns = k.get("turns")
                    turns += int(cast(int, raw_turns)) if raw_turns is not None else 1
            outs: list[int] = [int(cast(int, t.get("tokens_out"))) for t, _ in draft
                               if t.get("tokens_out") is not None]
            tokens_out: int | None = sum(outs) if outs else None
            max_turns: list[int] = []
            for t, k in draft:
                turn_value = k.get("max_turn_output_tokens")
                if turn_value is not None:
                    max_turns.append(int(cast(int, turn_value)))
                elif t.get("tokens_out") is not None:
                    max_turns.append(int(cast(int, t.get("tokens_out"))))
            max_turn: int | None = max(max_turns) if max_turns else None
            requests: list[int] = []
            for t in traces:
                record = _as_dict(t.get("record"))
                krepis = _as_dict(record.get("krepis"))
                granularity = krepis.get("granularity")
                if granularity is None or granularity == "cli-session":
                    continue
                tokens_in = t.get("tokens_in")
                if tokens_in is None:
                    continue
                cached = t.get("tokens_cached") if t.get("family") == "anthropic" else 0
                requests.append(int(cast(int, tokens_in)) + int(cast(int, cached or 0)))
            max_request: int | None = max(requests) if requests else None
            existing = conn.execute("SELECT * FROM runs WHERE run_id=?", (token,)).fetchone()
            if existing is None:
                conn.execute("""INSERT INTO runs
                    (run_id,key,kind,name,lane,repo,issue,doing,started_at,last_seen,state_changed_at,
                     ended_at,outcome,reason,source,updated_at,call_count,cost_usd,reviewer,family,
                     turns,tokens_out,max_turn_tokens_out,max_request_tokens,policy_rule,policy_sha)
                    VALUES (?,?, 'issue',?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (token, f"{repo}#{issue}", f"Issue #{issue}", lane, repo, issue, step,
                     now_s, now_s, now_s, now_s if terminal else None,
                     step if terminal else None, reason, "praxis-" + lane, now_s,
                     n, usd, reviewer, family, turns, tokens_out, max_turn, max_request,
                     policy_rule, policy_sha))
            else:
                old = _normalize(existing)
                conn.execute("""UPDATE runs SET doing=?,last_seen=?,state_changed_at=?,
                    ended_at=?,outcome=?,reason=?,updated_at=?,call_count=?,cost_usd=?,
                    reviewer=?,family=?,policy_rule=?,policy_sha=?,turns=?,tokens_out=?,
                    max_turn_tokens_out=?,max_request_tokens=? WHERE run_id=?""",
                    (step, now_s, now_s, now_s if terminal else None,
                     step if terminal else None, reason, now_s, n, usd,
                     old["reviewer"] if reviewer == "" else reviewer,
                     old["family"] if family == "" else family,
                     policy_rule if step == "review" else old["policy_rule"],
                     policy_sha if step == "review" else old["policy_sha"],
                     turns, tokens_out, max_turn, max_request, token))

    def record_policy(self, policy_sha: str, rows: list[dict[str, Any]]) -> None:
        now_s = _ts(_now())
        with self._connect(immediate=True) as conn:
            for row in rows:
                ruled = row.get("ruled_at")
                parsed = _parse_ts(ruled) if ruled is not None else None
                ruled_s = _ts(parsed) if parsed is not None else None
                conn.execute("""INSERT OR IGNORE INTO model_policy
                    (policy_sha,model,complexity,visibility,may_draft,review,reviewers,ruling,ruled_at,
                     validator_flag,written_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (policy_sha, row["model"], row["complexity"], row["visibility"],
                     1 if row["may_draft"] else 0, row["review"], _json(list(row["reviewers"])),
                     row.get("ruling"), ruled_s, row.get("validator_flag"), now_s))

    def record_trace(self, values: dict[str, Any]) -> None:
        now_s = _ts(_now())
        started = _parse_ts(values["started_at"])
        started_s = _ts(started) if started is not None else str(values["started_at"])
        with self._connect(immediate=True) as conn:
            conn.execute("""INSERT INTO llm_trace_v1
                (call_id,trace_id,span_id,started_at,duration_ms,callsite,lane,family,provider,
                 request_model,response_model,status,error_type,tokens_in,tokens_out,tokens_cached,
                 cost_usd_estimate,run_id,record,inserted_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(call_id) DO UPDATE SET duration_ms=excluded.duration_ms,
                 response_model=excluded.response_model,status=excluded.status,
                 error_type=excluded.error_type,tokens_in=excluded.tokens_in,
                 tokens_out=excluded.tokens_out,tokens_cached=excluded.tokens_cached,
                 cost_usd_estimate=excluded.cost_usd_estimate,record=excluded.record
                WHERE llm_trace_v1.status='started'""",
                (values["call_id"], values["trace_id"], values["span_id"], started_s,
                 values.get("duration_ms"), values["callsite"], values["lane"], values["family"],
                 values["provider"], values["request_model"], values["response_model"],
                 values["status"], values["error_type"], values["tokens_in"], values["tokens_out"],
                 values["tokens_cached"], values["cost_usd_estimate"], values["run_id"],
                 _json(values["record"]), now_s))

    def admit(self, issue: Issue, specification: dict[str, Any], *, adopt_ready: bool) -> str:
        engine = "praxis-run"
        now_s = _ts(_now())
        with self._connect(immediate=True) as conn:
            existing = conn.execute(
                "SELECT * FROM issue_ledger WHERE repo=? AND issue=?",
                (issue.repo, issue.issue)).fetchone()
            if existing is None:
                conn.execute("""INSERT INTO issue_ledger
                    (repo,issue,stage,lane,owner,reason,since,updated_at,engine,specification,
                     priority,history)
                    VALUES (?,?,'ready',?,?,'admitted',?,?,?,?,?,?)""",
                    (issue.repo, issue.issue, engine, engine, now_s, now_s, engine,
                     _json(specification), issue.priority,
                     _json([{"stage": "ready", "at": now_s}])))
                return "admitted"
            old = _normalize(existing)
            old_spec = _as_dict(old.get("specification"))
            allowed = (old.get("holder") == "" and old.get("lease_until") is None and (
                (old.get("stage") == "ready" and (
                    (adopt_ready and old.get("engine") == "" and old.get("owner") == "sweep")
                    or (old.get("engine") == engine and old_spec != specification)))
                or (old.get("stage") == WITHDRAWN and old.get("engine") == engine)))
            if not allowed:
                return ""
            history = _as_history(old.get("history"))
            last = history[-1] if history else {}
            last_from = last.get("from")
            new_stage = ("needs_fix" if last_from == "needs_fix"
                         and old.get("stage") == WITHDRAWN else "ready")
            if old.get("stage") == WITHDRAWN:
                held = last.get("held_reason")
                new_reason = held if held is not None else "admitted again"
            else:
                new_reason = old.get("reason")
            new_since = now_s if old.get("stage") == WITHDRAWN else old.get("since")
            history_stage = ("readmitted" if last_from == "needs_fix"
                             and old.get("stage") == WITHDRAWN else "ready")
            if old.get("engine") == "":
                history_reason = "adopted legacy ready issue"
            elif old.get("stage") == WITHDRAWN:
                history_reason = "admitted again"
            else:
                history_reason = "specification refreshed"
            new_history = [*history, {"stage": history_stage, "at": now_s, "reason": history_reason}]
            conn.execute("""UPDATE issue_ledger SET engine=?,owner=?,lane=?,stage=?,
                specification=?,priority=?,updated_at=?,reason=?,since=?,history=?
                WHERE repo=? AND issue=?""",
                (engine, engine, engine, new_stage, _json(specification), issue.priority,
                 now_s, new_reason, new_since, _json(new_history), issue.repo, issue.issue))
            return {"specification refreshed": "refreshed",
                    "admitted again": "readmitted"}.get(history_reason, "adopted")

    def withdraw_ready(self, keys: list[tuple[str, int]],
                       refused: dict[tuple[str, int], str]) -> int:
        engine = "praxis-run"
        now_s = _ts(_now())
        moved = 0
        with self._connect(immediate=True) as conn:
            for repo, issue in keys:
                row = conn.execute("SELECT * FROM issue_ledger WHERE repo=? AND issue=?",
                                   (repo, issue)).fetchone()
                if row is None:
                    continue
                old = _normalize(row)
                if not (old.get("engine") == engine and old.get("stage") == "ready"
                        and old.get("holder") == "" and old.get("lease_until") is None):
                    continue
                why = refused[(repo, issue)]
                history = _as_history(old.get("history"))
                history = [*history, {"stage": WITHDRAWN, "at": now_s,
                                      "reason": "withdrawn: " + why, "from": "ready"}]
                conn.execute("""UPDATE issue_ledger SET stage=?,reason=?,updated_at=?,since=?,history=?
                    WHERE repo=? AND issue=?""",
                    (WITHDRAWN, "withdrawn: " + why, now_s, now_s, _json(history), repo, issue))
                moved += 1
        return moved

    def adopt_frozen(self, issue: Issue, specification: dict[str, Any], note: str) -> str | None:
        engine = "praxis-run"
        now_s = _ts(_now())
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT * FROM issue_ledger WHERE repo=? AND issue=?",
                               (issue.repo, issue.issue)).fetchone()
            if row is None:
                return None
            old = _normalize(row)
            lease = old.get("lease_until")
            if not (old.get("engine") == "" and old.get("stage") not in ("ready", "done")
                    and old.get("holder") != engine
                    and (lease is None or lease <= _parse_ts(now_s))):
                return None
            history = _as_history(old.get("history"))
            history = [*history, {"stage": "ready", "at": now_s, "reason": note,
                                  "previous_stage": old.get("stage")}]
            conn.execute("""UPDATE issue_ledger SET stage='ready',engine=?,owner=?,lane=?,
                specification=?,priority=?,reason=?,since=?,updated_at=?,holder='',lease_until=NULL,
                claim_token='',chain_error=0,done_at=NULL,head_sha='',reviewed_sha='',receipt='{}',
                history=? WHERE repo=? AND issue=?""",
                (engine, engine, engine, _json(specification), issue.priority, note, now_s, now_s,
                 _json(history), issue.repo, issue.issue))
            return str(old.get("stage"))

    def preview(self, limit: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return [_normalize(r) for r in conn.execute("""
                SELECT repo,issue,specification FROM issue_ledger
                WHERE engine=? AND stage='ready' AND holder='' AND lease_until IS NULL
                ORDER BY priority,since,repo,issue LIMIT ?""", ("praxis-run", limit)).fetchall()]

    def publish_candidates(self, engine: str, limit: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = [_normalize(r) for r in conn.execute("""
                SELECT repo,issue,specification,publication FROM issue_ledger
                WHERE engine=? AND stage='ready' AND holder='' AND lease_until IS NULL
                ORDER BY priority,since,repo,issue""", (engine,)).fetchall()]
        candidates: list[dict[str, Any]] = []
        for row in rows:
            spec = _as_dict(row.get("specification"))
            publication = _as_dict(row.get("publication"))
            digest = _digest(spec)
            if publication.get("digest") == digest:
                continue
            candidates.append({"repo": row["repo"], "issue": row["issue"],
                               "specification": spec, "digest": digest})
            if len(candidates) >= limit:
                break
        return candidates

    def publish_verdict(self, repo: str, issue: int, visibility: str, why: str, digest: str,
                        engine: str) -> int:
        now_s = _ts(_now())
        with self._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM issue_ledger WHERE repo=? AND issue=?", (repo, issue)).fetchone()
            if row is None:
                return 0
            old = _normalize(row)
            spec = _as_dict(old.get("specification"))
            if not (old.get("engine") == engine and old.get("stage") == "ready"
                    and old.get("holder") == "" and old.get("lease_until") is None
                    and _digest(spec) == digest):
                return 0
            publication = {"visibility": visibility, "reason": why, "digest": digest, "at": now_s}
            conn.execute("UPDATE issue_ledger SET publication=? WHERE repo=? AND issue=?",
                         (_json(publication), repo, issue))
            return 1

    def get(self, repo: str, issue: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM issue_ledger WHERE repo=? AND issue=?",
                               (repo, issue)).fetchone()
            return _normalize(row) if row is not None else None

    def claim(self, *, engine: str, token: str, lease_seconds: int,
              complexities: tuple[str, ...], visibilities: tuple[str, ...], lane: str,
              item: str | None, declined: tuple[str, ...], jobs: tuple[str, ...],
              adopt_reviewers: dict[str, list[str]] | None,
              author_families: tuple[str, ...],
              alternates: tuple[dict[str, Any], ...] | None,
              no_retry_spent: str) -> dict[str, Any] | None:
        now = _now()
        now_s = _ts(now)
        lease_s = _ts(now + timedelta(seconds=lease_seconds))
        pattern = re.compile(no_retry_spent)
        adopting = adopt_reviewers is not None
        with self._connect(immediate=True) as conn:
            all_rows = [_normalize(r) for r in conn.execute("SELECT * FROM issue_ledger").fetchall()]
            held_counts: dict[str, int] = {}
            for row in all_rows:
                if row.get("engine") != engine or row.get("stage") != "needs_fix":
                    continue
                hold = _as_dict(row.get("hold"))
                if hold.get("code") != BACKOFF_CODE:
                    continue
                until = hold.get("until")
                if not isinstance(until, str):
                    continue
                try:
                    parsed_until = _parse_ts(until)
                    if parsed_until is None or parsed_until <= now:
                        continue
                except ValueError:
                    continue
                spec = _as_dict(row.get("specification"))
                target = spec.get("target_repo")
                key = row["repo"] if target is None else target
                held_counts[key] = held_counts.get(key, 0) + 1

            def last_drafter(row: dict[str, Any]) -> str | None:
                history = _as_history(row.get("history"))
                for entry in reversed(history):
                    if entry.get("stage") != "needs_fix":
                        continue
                    if pattern.search(str(entry.get("reason") or "")):
                        continue
                    run_id = entry.get("run")
                    if not isinstance(run_id, str):
                        return None
                    run = conn.execute("SELECT lane FROM runs WHERE run_id=?", (run_id,)).fetchone()
                    return str(run["lane"]) if run is not None else None
                return None

            def failures(row: dict[str, Any]) -> list[str]:
                history = _as_history(row.get("history"))
                found: list[str] = []
                for entry in history:
                    if entry.get("stage") == "needs_fix":
                        reason_value = str(entry.get("reason") or "")
                        if not pattern.search(reason_value):
                            found.append(reason_value)
                return found

            candidates: list[tuple[tuple[int, int, datetime, str, int], dict[str, Any], str]] = []
            for row in all_rows:
                if (row.get("engine") != engine or row.get("holder") != ""
                        or row.get("lease_until") is not None):
                    continue
                spec = _as_dict(row.get("specification"))
                publication = _as_dict(row.get("publication"))
                visibility = _visibility(spec, publication)
                ready_ok = False
                if row["stage"] == "ready":
                    retry_ok = bool(adopting) or last_drafter(row) != lane
                    if not retry_ok and alternates is not None:
                        retry_ok = not any(
                            _lane_takes(spec, publication, alt["draft"], alt["visibility"],
                                        alt["decline"]) for alt in alternates)
                    ready_ok = retry_ok and _lane_takes(
                        spec, publication, complexities, visibilities, declined)
                job_ok = _agent_job(row, spec, publication, jobs, visibilities, declined, TO_AGENT)
                if not (ready_ok or job_ok):
                    continue
                allowed_adopt = True
                if adopting:
                    adopt = _as_dict(spec.get("adopt"))
                    author = adopt.get("author_family")
                    families = (adopt_reviewers or {}).get(visibility) or []
                    allowed_adopt = (isinstance(author, str) and author in author_families
                                     and any(family != author for family in families))
                else:
                    allowed_adopt = "adopt" not in spec
                if not allowed_adopt:
                    continue
                target = spec.get("target_repo")
                key = row["repo"] if target is None else target
                if held_counts.get(key, 0) >= ROUTE_HELD:
                    continue
                if item is not None and f"{row['repo']}#{row['issue']}" != item:
                    continue
                since = row.get("since")
                since_dt = since if isinstance(since, datetime) else now
                candidates.append(((0 if row["stage"] == "needs_fix" else 1,
                                    int(row.get("priority", 99)), since_dt,
                                    str(row["repo"]), int(row["issue"])), row, visibility))
            if not candidates:
                return None
            _, picked, visibility = min(candidates, key=lambda c: c[0])
            spec = _as_dict(picked.get("specification"))
            publication = _as_dict(picked.get("publication"))
            reason_value = _visibility_reason(spec, publication)
            claim_failures = failures(picked)
            job = str(picked["reason"]) if picked["stage"] == "needs_fix" else ""
            history = _as_history(picked.get("history"))
            history = [*history, {"stage": "claimed", "at": now_s, "visibility": visibility,
                                  "visibility_reason": reason_value}]
            conn.execute("""UPDATE issue_ledger SET stage='claimed',holder=?,claim_token=?,
                lease_until=?,updated_at=?,done_at=NULL,history=?
                WHERE repo=? AND issue=?""",
                (engine, token, lease_s, now_s, _json(history), picked["repo"], picked["issue"]))
            conn.execute("""INSERT INTO runs
                (run_id,key,kind,name,lane,repo,issue,doing,started_at,last_seen,source,updated_at)
                VALUES (?,?, 'issue', ?,?,?,?, 'claimed', ?,?,?,?)""",
                (token, f"{picked['repo']}#{picked['issue']}", f"Issue #{picked['issue']}",
                 lane, picked["repo"], picked["issue"], now_s, now_s, "praxis-" + lane, now_s))
            return {"repo": picked["repo"], "issue": picked["issue"], "specification": spec,
                    "visibility": visibility, "failures": claim_failures, "job": job}

    def assert_owned(self, claim: Claim, *, engine: str, active: tuple[str, ...]) -> bool:
        now_s = _ts(_now())
        with self._connect() as conn:
            row = conn.execute("""SELECT issue FROM issue_ledger
                WHERE repo=? AND issue=? AND engine=? AND claim_token=? AND holder=?
                  AND lease_until>? AND stage IN (""" + ",".join("?" for _ in active) + ")",
                (claim.repo, claim.issue, engine, claim.token, engine, now_s, *active)).fetchone()
            return row is not None

    def advance(self, claim: Claim, *, engine: str, stage: str, head: str, reason: str,
                receipt: dict[str, Any], evidence: dict[str, Any], chain_error: bool,
                previous: Sequence[str], terminal: bool) -> bool:
        now = _now()
        now_s = _ts(now)
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT * FROM issue_ledger WHERE repo=? AND issue=?",
                               (claim.repo, claim.issue)).fetchone()
            if row is None:
                return False
            old = _normalize(row)
            lease = old.get("lease_until")
            if not (old.get("engine") == engine and old.get("claim_token") == claim.token
                    and old.get("holder") == engine and lease is not None and lease > now
                    and old.get("stage") in previous
                    and (stage in ("drafted", "needs_fix", "found_done", "refiled")
                         or old.get("head_sha") == head)
                    and (stage != "landed" or old.get("reviewed_sha") == head)):
                return False
            new_head = head if stage == "drafted" else old.get("head_sha")
            new_reviewed = (head if stage in ("reviewed", "found_done", "refiled")
                            else old.get("reviewed_sha"))
            new_receipt = (receipt if stage in ("landed", "found_done", "refiled")
                           else old.get("receipt", {}))
            history = _as_history(old.get("history"))
            history = [*history, {"stage": stage, "at": now_s, "reason": reason,
                                  "evidence": evidence, "run": claim.token}]
            conn.execute("""UPDATE issue_ledger SET stage=?,reason=?,chain_error=?,updated_at=?,
                head_sha=?,reviewed_sha=?,receipt=?,holder=?,lease_until=?,done_at=?,history=?
                WHERE repo=? AND issue=?""",
                (stage, reason, 1 if chain_error else 0, now_s, new_head, new_reviewed,
                 _json(_as_dict(new_receipt)),
                 "" if terminal else old.get("holder"),
                 None if terminal else old.get("lease_until"),
                 now_s if terminal else old.get("done_at"),
                 _json(history), claim.repo, claim.issue))
            run = conn.execute("SELECT * FROM runs WHERE run_id=?", (claim.token,)).fetchone()
            if run is not None:
                old_run = _normalize(run)
                conn.execute("""UPDATE runs SET doing=?,last_seen=?,updated_at=?,outcome=?,ended_at=?,
                    reason=? WHERE run_id=?""",
                    (stage, now_s, now_s,
                     stage if terminal else old_run.get("outcome"),
                     now_s if terminal else old_run.get("ended_at"),
                     reason, claim.token))
            return True

    def unclaim(self, claim: Claim, *, engine: str, stage: str, why: str, reason: str) -> bool:
        now = _now()
        now_s = _ts(now)
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT * FROM issue_ledger WHERE repo=? AND issue=?",
                               (claim.repo, claim.issue)).fetchone()
            if row is None:
                return False
            old = _normalize(row)
            lease = old.get("lease_until")
            if not (old.get("engine") == engine and old.get("claim_token") == claim.token
                    and old.get("holder") == engine and lease is not None and lease > now
                    and old.get("stage") == "claimed"):
                return False
            history = _as_history(old.get("history"))
            history = [*history, {"stage": stage, "at": now_s, "reason": reason,
                                  "run": claim.token}]
            conn.execute("""UPDATE issue_ledger SET stage=?,reason=?,holder='',claim_token='',
                lease_until=NULL,updated_at=?,since=?,done_at=?,history=?
                WHERE repo=? AND issue=?""",
                (stage, why, now_s, now_s, now_s if claim.job else None, _json(history),
                 claim.repo, claim.issue))
            return True

    def pending_merge(self, claim: Claim, *, engine: str, head: str, pull: int,
                      receipt: dict[str, Any], evidence: dict[str, Any]) -> bool:
        now = _now()
        now_s = _ts(now)
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT * FROM issue_ledger WHERE repo=? AND issue=?",
                               (claim.repo, claim.issue)).fetchone()
            if row is None:
                return False
            old = _normalize(row)
            lease = old.get("lease_until")
            if not (old.get("engine") == engine and old.get("claim_token") == claim.token
                    and old.get("holder") == engine and lease is not None and lease > now
                    and old.get("stage") == "reviewed" and old.get("head_sha") == head):
                return False
            history = _as_history(old.get("history"))
            history = [*history, {"stage": "pending_merge", "at": now_s, "reason": "",
                                  "evidence": evidence, "run": claim.token}]
            conn.execute("""UPDATE issue_ledger SET stage='pending_merge',reason='',chain_error=0,
                updated_at=?,receipt=?,pull=?,holder='',lease_until=NULL,history=?
                WHERE repo=? AND issue=?""",
                (now_s, _json(receipt), pull, _json(history), claim.repo, claim.issue))
            conn.execute("""UPDATE runs SET doing='pending_merge',last_seen=?,updated_at=?,
                outcome='pending_merge',ended_at=?,reason='' WHERE run_id=?""",
                (now_s, now_s, now_s, claim.token))
            return True

    def pending(self, engine: str, limit: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return [_normalize(r) for r in conn.execute("""
                SELECT repo,issue,pull,receipt,claim_token,specification FROM issue_ledger
                WHERE engine=? AND stage='pending_merge' AND holder='' AND lease_until IS NULL
                ORDER BY updated_at,repo,issue LIMIT ?""", (engine, limit)).fetchall()]

    def record_merge_wait(self, repo: str, issue: int, *, engine: str, claim_token: str,
                          reason: str) -> None:
        now_s = _ts(_now())
        with self._connect(immediate=True) as conn:
            row = conn.execute("""SELECT reason FROM issue_ledger
                WHERE repo=? AND issue=? AND engine=? AND stage='pending_merge' AND claim_token=?""",
                (repo, issue, engine, claim_token)).fetchone()
            if row is not None and row["reason"] != reason:
                conn.execute("""UPDATE issue_ledger SET reason=?,updated_at=?
                    WHERE repo=? AND issue=? AND engine=? AND stage='pending_merge' AND claim_token=?""",
                    (reason, now_s, repo, issue, engine, claim_token))

    def refresh_adopted(self, repo: str, pull: int, previous: str, head: str, *,
                        pending_token: str | None, engine: str) -> int:
        now_s = _ts(_now())
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT * FROM issue_ledger WHERE repo=? AND issue=?",
                               (repo, pull)).fetchone()
            if row is None:
                return 0
            old = _normalize(row)
            spec = _as_dict(old.get("specification"))
            adopt = _as_dict(spec.get("adopt"))
            if not (old.get("engine") == engine and old.get("holder") == ""
                    and old.get("lease_until") is None and adopt.get("head") == previous
                    and ((old.get("stage") == "needs_fix" and pending_token is None)
                         or (old.get("stage") == "pending_merge"
                             and old.get("claim_token") == pending_token))):
                return 0
            adopt = {**adopt, "head": head}
            spec = {**spec, "adopt": adopt}
            history = _as_history(old.get("history"))
            history = [*history, {"stage": "ready", "at": now_s, "reason": "adopt_refreshed",
                                  "head": head, "run": old.get("claim_token")}]
            conn.execute("""UPDATE issue_ledger SET stage='ready',reason='adopt_refreshed',
                specification=?,head_sha='',reviewed_sha='',receipt='{}',pull=NULL,done_at=NULL,
                chain_error=0,updated_at=?,since=?,history=? WHERE repo=? AND issue=?""",
                (_json(spec), now_s, now_s, _json(history), repo, pull))
            token = old.get("claim_token")
            if isinstance(token, str) and token:
                conn.execute("""UPDATE runs SET outcome='adopt_refreshed',reason='adopt_refreshed',
                    updated_at=?,ended_at=coalesce(ended_at,?) WHERE run_id=?""",
                    (now_s, now_s, token))
            return 1

    def settle_merge(self, row: dict[str, Any], stage: str, why: str, state: str, *,
                     engine: str) -> int:
        now_s = _ts(_now())
        with self._connect(immediate=True) as conn:
            found = conn.execute("SELECT * FROM issue_ledger WHERE repo=? AND issue=?",
                                 (row["repo"], row["issue"])).fetchone()
            if found is None:
                return 0
            old = _normalize(found)
            if not (old.get("engine") == engine and old.get("stage") == "pending_merge"
                    and old.get("claim_token") == row["claim_token"]):
                return 0
            history = _as_history(old.get("history"))
            history = [*history, {"stage": stage, "at": now_s, "reason": why, "state": state,
                                  "pull": old.get("pull"), "run": old.get("claim_token")}]
            conn.execute("""UPDATE issue_ledger SET stage=?,reason=?,updated_at=?,since=?,
                done_at=?,holder='',lease_until=NULL,history=? WHERE repo=? AND issue=?""",
                (stage, why, now_s, now_s,
                 now_s if stage == "landed" else old.get("done_at"),
                 _json(history), row["repo"], row["issue"]))
            token = old.get("claim_token")
            if isinstance(token, str) and token:
                conn.execute("""UPDATE runs SET outcome=?,reason=?,updated_at=?,
                    ended_at=coalesce(ended_at,?) WHERE run_id=?""",
                    (stage, why, now_s, now_s, token))
            return 1

    def recover(self, engine: str, active: tuple[str, ...], reason: str) -> int:
        now = _now()
        now_s = _ts(now)
        moved = 0
        with self._connect(immediate=True) as conn:
            placeholders = ",".join("?" for _ in active)
            rows = [_normalize(r) for r in conn.execute(
                f"SELECT * FROM issue_ledger WHERE engine=? AND stage IN ({placeholders})",
                (engine, *active)).fetchall()]
            for old in rows:
                lease = old.get("lease_until")
                if lease is None or lease > now:
                    continue
                history = _as_history(old.get("history"))
                history = [*history, {"stage": "needs_fix", "at": now_s, "reason": reason}]
                conn.execute("""UPDATE issue_ledger SET stage='needs_fix',holder='',lease_until=NULL,
                    reason=?,updated_at=?,done_at=?,history=? WHERE repo=? AND issue=?""",
                    (reason, now_s, now_s, _json(history), old["repo"], old["issue"]))
                token = old.get("claim_token")
                if isinstance(token, str) and token:
                    conn.execute("""UPDATE runs SET outcome='needs_fix',ended_at=?,last_seen=?,
                        updated_at=?,reason=? WHERE run_id=?""",
                        (now_s, now_s, now_s, reason, token))
                moved += 1
        return moved

    def daily_rows(self, engine: str, start: datetime, end: datetime) -> list[dict[str, Any]]:
        start_dt = start.astimezone(UTC)
        end_dt = end.astimezone(UTC)
        with self._connect() as conn:
            rows = [_normalize(r) for r in conn.execute("""
                SELECT l.repo,l.issue,l.stage,l.chain_error,l.history,l.specification,
                       r.lane AS run_lane
                FROM issue_ledger l LEFT JOIN runs r ON r.run_id=l.claim_token
                WHERE l.engine=?""", (engine,)).fetchall()]
        out: list[dict[str, Any]] = []
        for row in rows:
            history = _as_history(row.get("history"))
            claimed_entries = [h for h in history if h.get("stage") == "claimed"]
            matched = False
            for entry in claimed_entries:
                at = entry.get("at")
                if not isinstance(at, str):
                    continue
                try:
                    when = _parse_ts(at)
                except ValueError:
                    continue
                if when is not None and start_dt <= when < end_dt:
                    matched = True
                    break
            if not matched:
                continue
            spec = _as_dict(row.get("specification"))
            adopt = _as_dict(spec.get("adopt"))
            out.append({"item": f"{row['repo']}#{row['issue']}",
                        "drafter": row.get("run_lane") or "unknown",
                        "stage": row["stage"], "chain_error": row["chain_error"],
                        "history": history,
                        "author_family": adopt.get("author_family")})
        return out

    def ready_count(self, engine: str) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT count(*) AS n FROM issue_ledger WHERE engine=? AND stage='ready'",
                               (engine,)).fetchone()
            return int(row["n"]) if row is not None else 0

    def sweep_day_row(self, day: date) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sweep_day WHERE day=?", (day.isoformat(),)).fetchone()
            return _normalize(row) if row is not None else None

    def unclaimable_agent_jobs(self, engine: str, lanes: tuple[dict[str, list[str]], ...],
                               to_agent: str) -> int:
        with self._connect() as conn:
            rows = [_normalize(r) for r in conn.execute(
                "SELECT * FROM issue_ledger WHERE engine=? AND stage='needs_fix'",
                (engine,)).fetchall()]
        count = 0
        for row in rows:
            if not str(row.get("reason", "")).startswith(to_agent):
                continue
            spec = _as_dict(row.get("specification"))
            publication = _as_dict(row.get("publication"))
            claimable = ("adopt" not in spec and any(
                _lane_takes(spec, publication, lane["jobs"], lane["visibility"], lane["decline"])
                for lane in lanes))
            if not claimable:
                count += 1
        return count

    def upsert_runner_metrics(self, day: date, start: datetime, report: dict[str, Any]) -> None:
        now_s = _ts(_now())
        with self._connect(immediate=True) as conn:
            conn.execute("""INSERT INTO sweep_day (day,day_start,status,written_at,runner_metrics)
                VALUES (?,?, 'open', ?, ?)
                ON CONFLICT(day) DO UPDATE SET runner_metrics=excluded.runner_metrics""",
                (day.isoformat(), _ts(start), now_s, _json(report)))

    def budget(self, day: date, start: datetime, meters: dict[str, Any],
               now: datetime) -> dict[str, Any]:
        now_s = _ts(_now())
        with self._connect(immediate=True) as conn:
            conn.execute("""INSERT INTO sweep_day(day,day_start,status,written_at)
                VALUES (?,?, 'open', ?) ON CONFLICT(day) DO NOTHING""",
                (day.isoformat(), _ts(start), now_s))
            row = conn.execute("SELECT budget_metrics FROM sweep_day WHERE day=?",
                               (day.isoformat(),)).fetchone()
            previous = (_as_dict(_normalize(row).get("budget_metrics"))
                        if row is not None else {})
            results = {name: evaluate(meter, previous.get(name, {}), now)
                       for name, meter in meters.items()}
            conn.execute("UPDATE sweep_day SET budget_metrics=? WHERE day=?",
                         (_json({**previous, **results}), day.isoformat()))
        return {"allowed": bool(results) and all(r["allowed"] for r in results.values()),
                "models": results}

    def spend(self, meter: dict[str, Any], *, source: str, daily_usd: float | None,
              now: datetime, hold: tuple[str, float | None] | None, line: list[str],
              start: datetime, day_start: datetime, bound: float,
              uncapped_until: datetime | None, engine: str) -> dict[str, Any]:
        now_s = _ts(now)
        with self._connect(immediate=True) as conn:
            own: list[float] = []
            for since, sources in ((start, line), (day_start, [source])):
                since_s = _ts(since)
                placeholders = ",".join("?" for _ in sources)
                trace_rows = conn.execute(
                    f"SELECT cost_usd_estimate FROM llm_trace_v1 WHERE callsite IN ({placeholders}) "
                    "AND started_at>=?", (*sources, since_s)).fetchall()
                trace_sum = sum(float(r["cost_usd_estimate"]) if r["cost_usd_estimate"] is not None
                                else float(bound) for r in trace_rows)
                hold_rows = conn.execute(
                    f"SELECT hold_usd FROM issue_ledger WHERE hold_source IN ({placeholders}) "
                    "AND lease_until IS NOT NULL AND lease_until>?",
                    (*sources, now_s)).fetchall()
                hold_sum = sum(float(r["hold_usd"] or 0.0) for r in hold_rows)
                own.append(float(trace_sum + hold_sum))
            verdict = spend_allowed(meter, own[0], now, own_today=own[1], daily_usd=daily_usd,
                                    uncapped_until=uncapped_until)
            if hold is not None and verdict["allowed"] is True:
                held = verdict["left_usd"] if hold[1] is None else min(verdict["left_usd"], hold[1])
                cur = conn.execute("""UPDATE issue_ledger SET hold_source=?,hold_usd=?
                    WHERE claim_token=? AND holder=? AND lease_until IS NOT NULL AND lease_until>?""",
                    (source, 0.0 if verdict["uncapped"] else held, hold[0], engine, now_s))
                verdict["held_usd"] = held if cur.rowcount > 0 else 0.0
        return verdict

    def release(self, token: str) -> None:
        with self._connect(immediate=True) as conn:
            conn.execute("UPDATE issue_ledger SET hold_usd=0 WHERE claim_token=?", (token,))

    def record_selection(self, day: date, start: datetime, selection: dict[str, Any],
                         lanes: tuple[str, ...]) -> None:
        now_s = _ts(_now())
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT * FROM sweep_day WHERE day=?", (day.isoformat(),)).fetchone()
            if row is None:
                metrics: dict[str, Any] = {"selection": selection}
                conn.execute("""INSERT INTO sweep_day(day,day_start,status,written_at,budget_metrics)
                    VALUES (?,?, 'open', ?, ?)""",
                    (day.isoformat(), _ts(start), now_s, _json(metrics)))
            else:
                old = _normalize(row)
                metrics = _as_dict(old.get("budget_metrics"))
                metrics = {**metrics, "selection": selection}
                conn.execute("UPDATE sweep_day SET budget_metrics=? WHERE day=?",
                             (_json(metrics), day.isoformat()))
            if lanes:
                row = conn.execute("SELECT budget_metrics FROM sweep_day WHERE day=?",
                                   (day.isoformat(),)).fetchone()
                metrics = _normalize(row)["budget_metrics"] if row is not None else {}
                waits = dict(_as_dict(metrics.get("no_reviewer_waits")))
                for lane in lanes:
                    raw = waits.get(lane)
                    waits[lane] = (int(raw) if raw is not None else 0) + 1
                metrics = {**metrics, "no_reviewer_waits": waits}
                conn.execute("UPDATE sweep_day SET budget_metrics=? WHERE day=?",
                             (_json(metrics), day.isoformat()))

    def needs_fix_rows(self, engine: str, keys: list[tuple[str, int]] | None,
                       before: datetime, no_retry_spent: str,
                       to_agent: str) -> list[dict[str, Any]]:
        before_s = _ts(before)
        pattern = re.compile(no_retry_spent)
        key_set = None if keys is None else set(keys)
        with self._connect() as conn:
            rows = [_normalize(r) for r in conn.execute("""
                SELECT * FROM issue_ledger WHERE engine=? AND stage='needs_fix' AND holder=''
                  AND lease_until IS NULL AND updated_at<? ORDER BY repo,issue""",
                (engine, before_s)).fetchall()]
        out: list[dict[str, Any]] = []
        for row in rows:
            if str(row.get("reason", "")).startswith(to_agent):
                continue
            if key_set is not None and (row["repo"], row["issue"]) not in key_set:
                continue
            spec = _as_dict(row.get("specification"))
            history = _as_history(row.get("history"))
            failures = [str(h.get("reason") or "") for h in history
                        if h.get("stage") == "needs_fix"
                        and not pattern.search(str(h.get("reason") or ""))]
            out.append({"repo": row["repo"], "issue": row["issue"], "reason": row["reason"],
                        "history": history, "hold": row.get("hold", {}),
                        "claim_token": row["claim_token"], "adopted": "adopt" in spec,
                        "failures": failures})
        return out

    def _rewrite(self, rows: list[tuple[dict[str, Any], str]], before: datetime, engine: str,
                 kind: str) -> list[dict[str, Any]]:
        if not rows:
            return []
        before_s = _ts(before)
        now_s = _ts(_now())
        moved: list[dict[str, Any]] = []
        with self._connect(immediate=True) as conn:
            for old_row, why in rows:
                row = conn.execute("SELECT * FROM issue_ledger WHERE repo=? AND issue=?",
                                   (old_row["repo"], old_row["issue"])).fetchone()
                if row is None:
                    continue
                current = _normalize(row)
                lease = current.get("lease_until")
                updated = current.get("updated_at")
                updated_s = _ts(updated) if isinstance(updated, datetime) else str(updated)
                if not (current.get("reason") == old_row["reason"]
                        and current.get("claim_token") == old_row["claim_token"]
                        and current.get("engine") == engine
                        and current.get("stage") == "needs_fix"
                        and current.get("holder") == ""
                        and lease is None and updated_s < before_s):
                    continue
                history = _as_history(current.get("history"))
                if kind == "hold":
                    hold = json.loads(why)
                    conn.execute("UPDATE issue_ledger SET hold=? WHERE repo=? AND issue=?",
                                 (_json(hold), old_row["repo"], old_row["issue"]))
                elif kind == "reason":
                    conn.execute("""UPDATE issue_ledger SET reason=?,updated_at=?
                        WHERE repo=? AND issue=?""",
                        (why, now_s, old_row["repo"], old_row["issue"]))
                elif kind == "requeue":
                    history = [*history, {"stage": "ready", "at": now_s, "reason": why}]
                    conn.execute("""UPDATE issue_ledger SET stage='ready',reason=?,updated_at=?,
                        since=?,chain_error=0,done_at=NULL,claim_token='',hold='{}',history=?
                        WHERE repo=? AND issue=?""",
                        (why, now_s, now_s, _json(history), old_row["repo"], old_row["issue"]))
                else:
                    history = [*history, {"stage": WITHDRAWN, "at": now_s,
                                          "reason": "withdrawn: " + why, "from": "needs_fix",
                                          "held_reason": old_row["reason"]}]
                    conn.execute("""UPDATE issue_ledger SET stage=?,reason=?,updated_at=?,since=?,
                        history=? WHERE repo=? AND issue=?""",
                        (WITHDRAWN, "withdrawn: " + why, now_s, now_s, _json(history),
                         old_row["repo"], old_row["issue"]))
                moved.append({"issue": old_row["issue"]})
        return moved

    def rewrite_hold(self, rows: list[tuple[dict[str, Any], dict[str, Any]]],
                     before: datetime, engine: str) -> None:
        self._rewrite([(r, json.dumps(hold)) for r, hold in rows], before, engine, "hold")

    def rewrite_reason(self, rows: list[tuple[dict[str, Any], str]], before: datetime,
                       engine: str) -> list[dict[str, Any]]:
        return self._rewrite(rows, before, engine, "reason")

    def rewrite_requeue_ready(self, rows: list[tuple[dict[str, Any], str]],
                              before: datetime, engine: str) -> list[dict[str, Any]]:
        return self._rewrite(rows, before, engine, "requeue")

    def rewrite_withdraw_failed(self, rows: list[tuple[dict[str, Any], str]],
                                before: datetime, engine: str) -> list[dict[str, Any]]:
        return self._rewrite(rows, before, engine, "withdraw")
