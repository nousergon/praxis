"""The ledger's connection and the values its methods return or raise."""
from __future__ import annotations

from collections.abc import Generator
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import dataclass
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor

from praxis.reasons import ENGINE
from praxis.sweep_day import SweepCalendar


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
    #: Whether this lane drafted the item's last counted failure (`ledger_sql.LAST_DRAFTER_RETRY`):
    #: a retry by its last drafter, as the claim's history entry records it.
    last_drafter_retry: bool = False


@dataclass(frozen=True)
class RequeueOutcome:
    ready: int = 0
    agent_jobs: int = 0

class LedgerBase:
    """The ledger's connection: its DSN and sweep calendar, one transaction per cursor, and the
    history a claim token still holds; every `Ledger` part reads it."""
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

    def _history(self, repo: str, issue: int, token: str) -> object:
        """The history of the row this claim token still holds, or None."""
        found = self._execute("""SELECT history FROM praxis.issue_ledger WHERE repo=%s AND issue=%s
            AND engine=%s AND claim_token=%s""", (repo, issue, ENGINE, token))
        return found[0]["history"] if found else None
