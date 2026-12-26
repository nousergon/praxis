"""The pending-merge wait over the ledger, settled by GitHub's reported pull request state."""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from psycopg2.extras import Json

from praxis.github import UNAPPROVED_MERGE
from praxis.guards import is_dict
from praxis.ledger_base import Claim, LedgerBase, LostLease
from praxis.ledger_sql import RUN_WAITS_FOR_MERGE
from praxis.reasons import (
    BASE_CHECKS_RED,
    CHECKS_REFUSED,
    COUNTED_ON_REPEAT,
    ENGINE,
    LANDING_UNCERTAIN,
    MERGE_CONFLICTED,
    RECONCILE_RETRY,
    REVIEW_EXHAUSTED,
    TRACKER_CLOSED,
    TRACKER_CLOSED_REASON,
    WAITING_ON_MERGE,
    WITHDRAWN,
    ReasonCode,
    code,
    repeat_code,
)
from praxis.records import (
    SHA,
)


class MergeLedger(LedgerBase):
    """The pending-merge wait: landing intents and their resolution by branch, and each
    pull request settled by GitHub's reported state, read once per window."""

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
            receipt = row["receipt"] if is_dict(row["receipt"]) else {}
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
