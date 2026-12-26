"""Requeue of needs_fix items over the ledger."""
from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping
from datetime import datetime
from typing import Any, cast

from psycopg2.extras import Json, RealDictCursor

from praxis.ledger_base import LedgerBase, RequeueOutcome
from praxis.ledger_sql import COUNTED, DRAFT_ATTEMPTS, LAST_FAILURE_CODE
from praxis.reasons import (
    BACKOFF_CODE,
    ENGINE,
    OTHER,
    REASONS,
    REFILE_STOPPED,
    TO_AGENT,
    ActionKind,
    ReasonCode,
    action,
    backoff,
    code,
    legacy_proposal_refusal,
    requeue_bucket,
    stopped,
)


class RequeueLedger(LedgerBase):
    """Requeue: needs_fix outcomes classified by `REASONS` and rewritten to ready, an agent job
    or a stop, and held specifications refreshed before requeue."""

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
        needs_fix led by `ADOPT_STOPPED` for a person, and on an agent's refile (a `replacement`
        row), which an agent already rewrote once: it parks `REFILE_STOPPED` for a person with its
        `refile_chain`; a `PARK` row (an expired lease, an uncertain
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
        # An agent's refile that would stop for an agent again stops for a person instead, its
        # history naming each earlier round (`refile_chain`), so no split or rewrite chains.
        self._rewrite(f"""SET reason=s.why::jsonb->>'reason',updated_at=now(),history=l.history
                          || jsonb_build_array(jsonb_build_object('stage','needs_fix','at',now(),
                            'reason',s.why::jsonb->>'reason','reason_code','{REFILE_STOPPED}',
                            'evidence',jsonb_build_object('refile_chain',s.why::jsonb->'chain')))""",
                      [(r, self._refile_stop(r, why)) for r, why in stop
                       if not r["adopted"] and r["replacement"] is not None], before)
        agent_jobs = self._rewrite(stop_reason, [s for s in stop if not s[0]["adopted"]
                                                 and s[0]["replacement"] is None], before)
        ready = self._requeue_ready(
            [r for r, then, _ in acted if requeue_bucket(then) == "requeue"], reason=reason, before=before)
        return RequeueOutcome(ready=ready, agent_jobs=len(agent_jobs))

    def refile_chain(self, repo: str, key: str) -> list[dict[str, Any]]:
        """The agent refiles behind the row filed under replacement `key`, oldest first: each earlier
        item whose filing receipt (`records.FileReceipt`) names the key, with the code and reason of
        the failure that made it an agent job. Its length is how many refiles stand behind the row;
        the receipts are the one home of that lineage, so nothing is stored twice."""
        chain: list[dict[str, Any]] = []
        seen: set[str] = set()
        current: str | None = key
        while current is not None and current not in seen:
            seen.add(current)
            rows = self._execute("""
                SELECT issue,replacement,(SELECT h FROM jsonb_array_elements(history) WITH ORDINALITY
                  e(h,n) WHERE h->>'stage'='needs_fix' ORDER BY n DESC LIMIT 1) AS failure
                FROM praxis.issue_ledger WHERE repo=%s AND engine=%s
                  AND receipt->'issues' @> jsonb_build_array(jsonb_build_object('key',%s::text))
                ORDER BY issue LIMIT 1""", (repo, ENGINE, current))
            if not rows:
                break
            failure = cast(dict[str, Any], rows[0]["failure"] or {})
            chain.insert(0, {"issue": rows[0]["issue"], "code": failure.get("reason_code") or OTHER,
                             "reason": str(failure.get("reason") or "")})
            current = rows[0]["replacement"]
        return chain

    def _refile_stop(self, row: dict[str, Any], stop: str) -> str:
        """`REFILE_STOPPED`'s reason and chain for a refiled row that would stop for an agent with
        `stop`, as the JSON `_rewrite` carries for it."""
        chain = self.refile_chain(row["repo"], row["replacement"])
        behind = ", ".join(f"#{round_['issue']}" for round_ in chain) or "an earlier item"
        return json.dumps({"chain": chain, "reason": f"{REFILE_STOPPED}: refile of {behind}, so no agent "
                                                    f"refiles it again: {stop}"})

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
        return len(self.stale_rows(before=before, environment=environment, now=now, tracker_key=tracker_key))

    def stale_rows(self, *, before: datetime, environment: str, now: datetime,
                   tracker_key: str | None = None) -> list[dict[str, Any]]:
        """The rows `stale_needs_fix` counts, each with `repo`, `issue` and `adopted`. Intake reads
        the tracker issue of each one its pass did not list and withdraws it when the issue is no
        longer ready (`intake.withdraw_unready`)."""
        return [row for row, then, _, hold in self._classified(None, before, environment, now)
                if not hold and requeue_bucket(then) == "requeue"
                and (tracker_key is None or row["repo"] == tracker_key or row["adopted"])]

    def _classified(self, keys: list[tuple[str, int]] | None, before: datetime, environment: str,
                    now: datetime,
                    ) -> list[tuple[dict[str, Any], ActionKind, ReasonCode, dict[str, Any] | None]]:
        """The one retry-eligibility decision, shared by `requeue_outcomes`, `withdraw` and
        `stale_needs_fix`: each unleased needs_fix row of `keys` (None: every row) failed before
        `before`, other than an agent job, with what it calls for (`action`, or one repair through
        the checked proposal path for a legacy review refusal) and its active backoff hold, if any
        (`backoff`) at `now`."""
        scope = "" if keys is None else "AND (repo,issue) IN (SELECT * FROM unnest(%s::text[], %s::int[]))"
        rows = self._execute("SELECT repo,issue,reason,history,hold,claim_token,replacement,"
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
