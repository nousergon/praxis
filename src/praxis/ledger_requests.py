"""The review requests' ledger rows."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import uuid4

from psycopg2.extras import Json

from praxis.ledger_base import LedgerBase
from praxis.ledger_sql import REQUEST_STAGES, REQUEST_WAITING


class ReviewRequestLedger(LedgerBase):
    """The review requests' rows (`praxis.review_requests`)."""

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
