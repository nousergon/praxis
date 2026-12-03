"""Claims by lease on the issue ledger.

Every lane works from one table, ``praxis.issue_ledger``: one row per issue. A lane claims a row,
renews its lease while it works, and releases it with an outcome and a reason. The lease length is
the stage limit (``STUCK_AFTER``), so a lane that dies, hangs or overruns stops renewing and the
next claim takes the row with reason ``lease-expired``. No lane keeps a claim record of its own.

    claim(cur, lane, stages, into, ...)     the first free row in ``stages`` (in the caller's order
                                            when ``among`` names the rows), now held by ``lane`` in
                                            stage ``into``; None when nothing is free
    renew(cur, lane, repo, issue, stage)    a further stage limit from now, or None: the lease is lost
    release(cur, lane, repo, issue, ...)    the row moves to ``into`` with "<outcome>: <reason>", free

A row is free when no lane holds it, or when its lease has expired and the claimant is not the lane
that let it expire. Only rows the sweep owns (``owner = 'sweep'``) are ever claimed; a row a person
owns is theirs. The claim is one ``UPDATE ... WHERE (repo, issue) = (SELECT ... FOR UPDATE SKIP
LOCKED LIMIT 1)``, so two lanes never hold one row. Every statement is fenced to ``TABLE`` and passes
its values as parameters. Deterministic: no model call.

A writer lane claims ``ready`` rows and, given a ``rung`` (the lanes whose earlier attempts it may
take over), ``needs_fix`` rows that only that rung tried before and whose failed attempts the ledger
itself counted, or a ``needs_fix`` row landing sent back (``RETURNED_BY``), up to ``max_attempt``.

A review item (a pull request, or a branch pinned at one head) is keyed to its ledger row by
``issue_key`` under a deployment's ``Grammar``; an item with no key is handed back to its author
with reason ``NO_ISSUE``.

Deployment facts (the database address, the organisation and tracker names, which reviewers are
required) are passed in by the caller. This module names none.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Protocol, cast

#: The ledger table every statement is fenced to.
TABLE = "praxis.issue_ledger"

#: Every stage a ledger row can be in.
STAGES = ("reviewing", "landing", "building", "needs_fix", "ready", "intake", "unknown", "parked", "done")
#: How long an issue may sit in a stage before the ledger calls it stuck. For a held stage this is
#: also the lease length.
STUCK_AFTER: dict[str, timedelta] = {"building": timedelta(hours=12), "reviewing": timedelta(hours=12),
                                     "landing": timedelta(hours=4),
                                     "needs_fix": timedelta(hours=24), "ready": timedelta(hours=72)}
#: The stages a lane holds an item in, under a lease (``claim`` moves a row into one).
HELD = ("building", "reviewing", "landing")

LEASE_EXPIRED = "lease-expired"
#: The reason a review item with no issue key is handed back to its author.
NO_ISSUE = "no-issue"
CLAIMED = "claimed"
#: How a release may end a hold.
OUTCOMES = ("done", "handed_on", "needs_fix", "timeout", "failed", "declined", "blocked", "landed")
#: The stages a writer claims from: never-tried rows, and rows only writers tried before.
WRITER_STAGES = ("ready", "needs_fix")
#: The lane whose ``needs_fix`` rows any writer rung may claim: landing sent the change back for a
#: rebuild, so the fix is the writers', whoever drafted it.
RETURNED_BY = "landing"

#: Every claim starts the stage clock (``since``), a landing re-claim of a row already in landing too:
#: a hand-on decided from an earlier read of the row must see that the row moved.
CLAIM = f"""UPDATE {TABLE} AS l SET
    stage = %(into)s, holder = %(lane)s, lane = %(lane)s, owner = 'sweep',
    reason = CASE WHEN l.holder = '' THEN %(claimed)s ELSE %(expired)s END,
    attempt = l.attempt + CASE WHEN l.holder = '' THEN 0 ELSE 1 END,
    since = %(now)s,
    lease_until = %(now)s + %(limit)s, updated_at = %(now)s
WHERE (l.repo, l.issue) = (
    SELECT repo, issue FROM {TABLE}
    WHERE stage = ANY(%(stages)s) AND holder <> %(lane)s AND owner = 'sweep'
      AND (holder = '' OR lease_until <= %(now)s)
      AND (%(among)s::text[] IS NULL OR repo || '#' || issue = ANY(%(among)s::text[]))
      AND (%(max_attempt)s::integer IS NULL OR attempt <= %(max_attempt)s::integer)
      AND (%(rung)s::text[] IS NULL OR (
           (holder = '' OR holder = ANY(%(rung)s::text[]))
           AND (stage <> 'needs_fix' OR lane = 'landing' OR (lane <> '' AND attempt >= 2
                                         AND string_to_array(lane, ',') <@ %(rung)s::text[]))))
    ORDER BY array_position(%(among)s::text[], repo || '#' || issue), since, repo, issue
    LIMIT 1 FOR UPDATE SKIP LOCKED)
RETURNING l.repo, l.issue, l.stage, l.holder, l.lease_until, l.attempt, l.reason"""
RENEW = f"""UPDATE {TABLE} SET lease_until = %(now)s + %(limit)s, updated_at = %(now)s
WHERE repo = %(repo)s AND issue = %(issue)s AND holder = %(lane)s AND lease_until > %(now)s
RETURNING lease_until"""
RELEASE = f"""UPDATE {TABLE} SET stage = %(into)s, holder = '', lease_until = NULL,
    reason = %(reason)s, since = %(now)s, updated_at = %(now)s,
    attempt = attempt + CASE WHEN %(tried)s THEN 1 ELSE 0 END
WHERE repo = %(repo)s AND issue = %(issue)s AND holder = %(lane)s
RETURNING repo"""
ROWS = f"""SELECT repo, issue, stage, lane, owner, holder, lease_until, attempt, reason
FROM {TABLE} WHERE repo || '#' || issue = ANY(%(keys)s::text[])"""
HELD_BY = f"""SELECT repo, issue, stage, lane, owner, holder, lease_until, attempt, reason
FROM {TABLE} WHERE holder = %(lane)s AND lease_until > %(now)s"""


class Cursor(Protocol):
    def execute(self, query: str, params: dict[str, object] = ..., /) -> object: ...

    def fetchone(self) -> tuple[object, ...] | None: ...


class ReadCursor(Cursor, Protocol):
    def fetchall(self) -> list[tuple[object, ...]]: ...


@dataclass(frozen=True)
class Lease:
    repo: str
    issue: int
    stage: str
    holder: str
    lease_until: datetime
    attempt: int
    reason: str


@dataclass(frozen=True)
class State:
    """One ledger row as a lane reads it before it claims."""
    repo: str
    issue: int
    stage: str
    lane: str
    owner: str
    holder: str
    lease_until: datetime | None
    attempt: int
    reason: str


Key = tuple[str, int]


def ref(key: Key) -> str:
    return f"{key[0]}#{key[1]}"


def limit_for(stage: str) -> timedelta:
    """The lease length for a held stage: its stage limit. A stage with no limit cannot be held."""
    limit = STUCK_AFTER.get(stage)
    if stage not in HELD or limit is None:
        raise ValueError(f"stage {stage!r} is not one a lane holds under a lease")
    return limit


def utc(now: datetime | None = None) -> datetime:
    """``now`` in UTC, or the current time."""
    return (now or datetime.now(UTC)).astimezone(UTC)


def claimable(row: State | None, lane: str, *, stages: Iterable[str], now: datetime,
              rung: Iterable[str] | None = None, max_attempt: int | None = None) -> bool:
    """Pure. Whether ``claim`` would take this row for ``lane`` now: the same test as ``CLAIM``'s
    ``WHERE``, for a reader that decides without claiming. A row the ledger has not written yet is
    not claimable."""
    if row is None or row.stage not in tuple(stages) or row.holder == lane or row.owner != "sweep":
        return False
    if row.holder and (row.lease_until is None or row.lease_until > now):
        return False
    if max_attempt is not None and row.attempt > max_attempt:
        return False
    if rung is not None:
        rungs = set(rung)
        if row.holder and row.holder not in rungs:
            return False
        if row.stage == "needs_fix" and row.lane != RETURNED_BY and (
                not row.lane or row.attempt < 2 or not set(row.lane.split(",")) <= rungs):
            return False
    return True


def live_holder(row: State | None, now: datetime) -> str:
    """Pure. The lane holding ``row`` under a live lease, or ""."""
    if row is None or not row.holder or row.lease_until is None or row.lease_until <= now:
        return ""
    return row.holder


def claim(cur: Cursor, lane: str, stages: Iterable[str], into: str, now: datetime | None = None, *,
          among: Iterable[Key] | None = None, rung: Iterable[str] | None = None,
          max_attempt: int | None = None) -> Lease | None:
    """Hold the first free row in ``stages`` for ``lane``, in stage ``into``, until now plus that
    stage's limit. ``among`` limits the claim to those rows and orders it by their position (the
    lane's own ranking); without it the oldest row goes first. ``rung``: the lanes whose earlier
    attempts this lane may take over (a needs_fix row only they tried, with at least one counted
    attempt; an expired lease one of them held). ``max_attempt`` bounds the row's attempts. A row
    taken from an expired lease records ``lease-expired`` and counts an attempt."""
    stage_list = list(stages)
    if not lane or not stage_list:
        raise ValueError("a claim names its lane and at least one stage")
    keys = None if among is None else [ref(k) for k in among]
    if keys is not None and not keys:
        return None
    cur.execute(CLAIM, {"into": into, "lane": lane, "claimed": CLAIMED, "expired": LEASE_EXPIRED,
                        "now": utc(now), "limit": limit_for(into), "stages": stage_list, "among": keys,
                        "rung": None if rung is None else list(rung), "max_attempt": max_attempt})
    row = cur.fetchone()
    if row is None:
        return None
    repo, issue, stage, holder, until, attempt, reason = row
    return Lease(str(repo), cast(int, issue), str(stage), str(holder), cast(datetime, until),
                 cast(int, attempt), str(reason))


def renew(cur: Cursor, lane: str, repo: str, issue: int, stage: str,
          now: datetime | None = None) -> datetime | None:
    """Extend ``lane``'s live lease by the stage limit from now. None: the lease expired or another
    lane holds the row, and the caller must stop working on it. Renewing never extends the stage
    limit: the ledger hands a row on at its stage limit whatever its lease says."""
    cur.execute(RENEW, {"now": utc(now), "limit": limit_for(stage), "repo": repo, "issue": issue,
                        "lane": lane})
    row = cur.fetchone()
    return cast(datetime, row[0]) if row else None


def release(cur: Cursor, lane: str, repo: str, issue: int, *, outcome: str, reason: str, into: str,
            now: datetime | None = None, tried: bool = False) -> bool:
    """End ``lane``'s hold in the same statement that records why: the row moves to ``into`` with
    reason ``<outcome>: <reason>`` and is free. ``tried``: the lane's attempt ended without a draft,
    and counts toward the row's attempt bound. False: ``lane`` no longer held it (nothing changed)."""
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome {outcome!r} is not one of {', '.join(OUTCOMES)}")
    if not reason.strip():
        raise ValueError("a release records its reason")
    cur.execute(RELEASE, {"into": into, "reason": f"{outcome}: {reason}"[:300], "now": utc(now),
                          "repo": repo, "issue": issue, "lane": lane, "tried": tried})
    return cur.fetchone() is not None


def _state(raw: tuple[object, ...]) -> State:
    repo, issue, stage, lane, owner, holder, until, attempt, reason = raw
    return State(str(repo), cast(int, issue), str(stage), str(lane), str(owner), str(holder),
                 cast("datetime | None", until), cast(int, attempt), str(reason))


def rows(cur: ReadCursor, keys: Iterable[Key]) -> dict[Key, State]:
    """The ledger rows for ``keys`` that exist, by key."""
    wanted = sorted({ref(k) for k in keys})
    if not wanted:
        return {}
    cur.execute(ROWS, {"keys": wanted})
    found = (_state(r) for r in cur.fetchall())
    return {(s.repo, s.issue): s for s in found}


def held_by(cur: ReadCursor, lane: str, now: datetime | None = None) -> dict[Key, State]:
    """Every row ``lane`` holds under a live lease, by key."""
    cur.execute(HELD_BY, {"lane": lane, "now": utc(now)})
    found = (_state(r) for r in cur.fetchall())
    return {(s.repo, s.issue): s for s in found}


def ledger_key(repo: str, issue: int, held: Mapping[Key, object], tracker: str) -> Key | None:
    """The held row a drafted item stands for: its own, or, for an item aimed at a code repository
    from a ``tracker`` issue (numbered ``tracker issue * 100 + 1``), the tracker issue's row. None
    when ``held`` has neither."""
    if (repo, issue) in held:
        return repo, issue
    aimed = (tracker, issue // 100)
    if issue > 100 and issue % 100 == 1 and aimed in held:
        return aimed
    return None


class Unreadable(OSError):
    """The ledger could not be reached. A lane that cannot read the ledger claims nothing."""


@contextmanager
def connect(database_url: str, *, connect_timeout: int = 30) -> Iterator[ReadCursor]:
    """A cursor on the ledger at ``database_url``, each statement its own transaction, so a claim is
    visible to every other lane the moment it returns. Needs ``psycopg2`` (the ``postgres`` extra).
    Raises ``Unreadable`` when the database cannot be reached."""
    try:
        import psycopg2  # pyright: ignore[reportMissingModuleSource]

        conn = psycopg2.connect(database_url, connect_timeout=connect_timeout)
        conn.autocommit = True
    except Exception as exc:
        raise Unreadable(f"issue ledger unreadable: {type(exc).__name__}: {str(exc)[:200]}") from exc
    try:
        with conn.cursor() as cur:
            yield cast(ReadCursor, cur)
    finally:
        conn.close()


class LeaseBook(Protocol):
    """One lane's calls on the ledger: what ``plan_reviews`` and ``release_reviews`` need."""

    def rows(self, keys: Iterable[Key]) -> Mapping[Key, State]: ...

    def held_by(self, lane: str, now: datetime | None = None) -> Mapping[Key, State]: ...

    def claim(self, lane: str, key: Key, *, stages: Iterable[str], rung: Iterable[str] | None = None,
              max_attempt: int | None = None, now: datetime | None = None,
              into: str = "building") -> Lease | None: ...

    def renew(self, lane: str, key: Key, now: datetime | None = None,
              stage: str = "building") -> datetime | None: ...

    def release(self, lane: str, key: Key, *, outcome: str, reason: str, into: str, tried: bool = False,
                now: datetime | None = None) -> bool: ...


class Book:
    """One lane's calls on the ledger over one cursor: the shape every lane takes, so a test stands
    in for the database with one object (``praxis.ledger.memory.MemoryBook``)."""

    def __init__(self, cur: ReadCursor) -> None:
        self.cur = cur

    def rows(self, keys: Iterable[Key]) -> dict[Key, State]:
        return rows(self.cur, keys)

    def held_by(self, lane: str, now: datetime | None = None) -> dict[Key, State]:
        return held_by(self.cur, lane, now)

    def claim(self, lane: str, key: Key, *, stages: Iterable[str], rung: Iterable[str] | None = None,
              max_attempt: int | None = None, now: datetime | None = None,
              into: str = "building") -> Lease | None:
        return claim(self.cur, lane, stages, into, now, among=[key], rung=rung, max_attempt=max_attempt)

    def renew(self, lane: str, key: Key, now: datetime | None = None,
              stage: str = "building") -> datetime | None:
        return renew(self.cur, lane, key[0], key[1], stage, now)

    def release(self, lane: str, key: Key, *, outcome: str, reason: str, into: str, tried: bool = False,
                now: datetime | None = None) -> bool:
        return release(self.cur, lane, key[0], key[1], outcome=outcome, reason=reason, into=into, now=now,
                       tried=tried)


# ---- The issue key ----------------------------------------------------------------------------------
# A change is keyed to the first ref that directly follows a closing anchor (``Closes``/``Fixes``/
# ``Resolves``), else to the first ref after ``Tracker:``. Refs are taken in the order they appear, and
# only a ref that directly follows its anchor counts: ``Closes #12`` keys #12, while prose such as
# ``fix(x): ... #12`` keys nothing.

@dataclass(frozen=True)
class Grammar:
    """A deployment's issue-ref names. ``owner``: the organisation whose ``owner/repo#N`` refs count
    (any other owner's are ignored). ``tracker``: the repository a bare ``I123`` names. ``alias``: an
    optional short name for ``tracker`` accepted as ``<alias>-I12`` or ``<alias>#12``."""
    owner: str
    tracker: str
    alias: str = ""


_CLOSING = ("close", "closes", "closed", "fix", "fixes", "fixed", "resolve", "resolves", "resolved")
_ANCHOR_LINE = re.compile(
    r"^\s*(?:[-*]\s*)?\**(?P<anchor>" + "|".join(re.escape(a) for a in (*_CLOSING, "tracker"))
    + r")\**\b\s*:?\s*(?P<rest>.*)$", re.IGNORECASE)
_TRAILERS = ("co-authored-by", "claude-session", "signed-off-by")


@lru_cache(maxsize=16)
def _ref_pattern(alias: str) -> re.Pattern[str]:
    aliased = rf"|(?<![\w-]){re.escape(alias)}[-#]I?(?P<c_n>\d+)\b" if alias else ""
    return re.compile(
        r"(?P<q_owner>[\w.-]+)/(?P<q_repo>[\w.-]+)#(?P<q_n>\d+)"
        + aliased
        + r"|(?P<f_repo>[a-z0-9][a-z0-9.-]*?)-I(?P<f_n>\d+)\b"
        r"|(?<![\w/-])I(?P<i_n>\d{2,})\b"
        r"|(?<![\w/])#(?P<h_n>\d+)\b")


def _ref(m: re.Match[str], repo: str, grammar: Grammar) -> Key | None:
    g = m.groupdict()
    if g.get("q_n"):
        return (g["q_repo"], int(g["q_n"])) if g["q_owner"].lower() == grammar.owner.lower() else None
    if g.get("c_n"):
        return grammar.tracker, int(g["c_n"])
    if g.get("f_n"):
        aliased = bool(grammar.alias) and g["f_repo"] == grammar.alias
        return (grammar.tracker if aliased else g["f_repo"]), int(g["f_n"])
    if g.get("i_n"):
        return grammar.tracker, int(g["i_n"])
    if g.get("h_n"):
        return repo, int(g["h_n"])
    return None


def issue_key(texts: Iterable[str], repo: str, grammar: Grammar) -> Key | None:
    """Pure. The ledger row a change stands for: its first closing ref, else its first ``Tracker:``
    ref, else None. ``texts`` in order: a pull request's title and body as one text, or a branch's
    commit messages oldest first. The first line of each text is a title or subject and is never
    anchor-parsed; trailer lines are skipped; a ref must directly follow its anchor. ``repo`` is the
    bare name a ``#N`` resolves in."""
    pattern = _ref_pattern(grammar.alias)
    closing: Key | None = None
    tracker: Key | None = None
    for text in texts:
        for line in text.splitlines()[1:]:
            if line.strip().lower().startswith(_TRAILERS):
                continue
            anchor = _ANCHOR_LINE.match(line)
            ref_at = pattern.match(anchor.group("rest")) if anchor else None
            key = _ref(ref_at, repo, grammar) if anchor and ref_at else None
            if anchor is None or key is None:
                continue
            if anchor.group("anchor").lower() in _CLOSING:
                closing = closing or key
            else:
                tracker = tracker or key
            if closing:
                return closing
    return closing or tracker


# ---- The review lanes -------------------------------------------------------------------------------
# A review lane works on an item: a pull request or branch pinned at one head. Which items it owes is
# its own rule. The ledger decides only which owed items this lane may take now: one lease per issue,
# held in ``reviewing``. Each item's issue is ``issue_key`` of the text it carries (``requirements``: a
# pull request's title and body, or a branch's commit messages). An item with no key, or whose key the
# ledger does not list, is handed back to its author with reason ``NO_ISSUE``.

#: The stages a pinned head can be owed a review from: in review; landing, when the change was
#: re-pinned after a pass; and a fix the sweep owns.
REVIEW_FROM = ("reviewing", "landing", "needs_fix")
REVIEW_STAGE = "reviewing"


@dataclass(frozen=True)
class ReviewPlan:
    """What a review lane takes this tick. ``take``: items to review, in the lane's order, each with
    ``ledger_key`` set. ``handed_back``: items with ``hand_back`` set to the ``NO_ISSUE`` reason.
    ``waiting``: (item, why) for items whose row another lane holds or no review stage offers.
    ``release``: the keys whose every owed item is in ``take``; their leases end at publish."""
    take: list[dict[str, object]]
    handed_back: list[dict[str, object]]
    waiting: list[tuple[str, str]]
    release: list[str]


def item_key(item: Mapping[str, object], grammar: Grammar) -> Key | None:
    """Pure. The issue a review item stands for (``issue_key`` of its ``requirements``), or None."""
    repo = str(item.get("repo") or "").rpartition("/")[2]
    return issue_key([str(item.get("requirements") or "")], repo, grammar) if repo else None


def plan_reviews(book: LeaseBook, lane: str, items: Iterable[dict[str, object]], per_tick: int,
                 now: datetime | None = None, *, grammar: Grammar) -> ReviewPlan:
    """Decide, through the ledger, which of ``lane``'s owed ``items`` (in its own order) it reviews this
    tick: at most ``per_tick``. A row the lane already holds is renewed; a free row in ``REVIEW_FROM`` is
    claimed into ``reviewing``; a row another lane holds waits. Several items of one issue go under one
    lease. A lease of this lane on an issue with nothing owed any more is released (``nothing owed``)."""
    at = utc(now)
    owed = list(items)
    keyed = [(item, item_key(item, grammar)) for item in owed]
    found = book.rows([k for _, k in keyed if k is not None])
    held = book.held_by(lane, at)
    take: list[dict[str, object]] = []
    back: list[dict[str, object]] = []
    waiting: list[tuple[str, str]] = []
    mine: set[Key] = set()
    lost: set[Key] = set()
    left: set[Key] = set()
    for item, key in keyed:
        name = str(item.get("item") or "")
        if key is None or key not in found:
            why = "names no issue" if key is None else f"{key[0]}-I{key[1]} is not on the issue ledger"
            back.append({**item, "hand_back": f"{NO_ISSUE}: {why}"})
            continue
        if len(take) >= per_tick:
            left.add(key)
            continue
        if key not in mine and key not in lost:
            if key in held:
                if book.renew(lane, key, at, stage=held[key].stage) is None:
                    lost.add(key)
                else:
                    mine.add(key)
            elif book.claim(lane, key, stages=REVIEW_FROM, now=at, into=REVIEW_STAGE) is not None:
                mine.add(key)
            else:
                lost.add(key)
        if key in mine:
            take.append({**item, "ledger_key": ref(key)})
            continue
        row = found.get(key)
        holder = live_holder(row, at)
        waiting.append((name, f"held by {holder}" if holder else
                        f"ledger row is {row.stage if row else 'gone'}, not a review stage"))
    for key, row in held.items():
        if key not in mine and key not in left and key not in lost and not any(k == key for _, k in keyed):
            book.release(lane, key, outcome="done", reason=f"nothing owed to {lane}", into=row.stage, now=at)
    return ReviewPlan(take, back, waiting, [ref(k) for k in sorted(mine - left)])


def review_terms(verdicts: Iterable[Mapping[str, object]], required: bool = True) -> tuple[str, str, str]:
    """Pure. (outcome, reason, stage the row moves to) for the verdict rows one lease covered: any
    findings send it back to review as needing a fix; else any unavailable verdict is a failed review,
    retried; only every item passing moves it to landing, and only when this lane is ``required``
    (a pass from an optional reviewer leaves the row in review for the lane that decides)."""
    found_rows = list(verdicts)

    def at(row: Mapping[str, object]) -> str:
        return f"{row.get('item')}@{str(row.get('head_sha') or '')[:8]}"

    found = [r for r in found_rows if r.get("verdict") == "findings"]
    if found:
        return "needs_fix", "findings at " + ", ".join(at(r) for r in found), REVIEW_STAGE
    failed = [r for r in found_rows if r.get("verdict") != "pass"]
    if failed or not found_rows:
        why = "; ".join(f"{at(r)}: {str(r.get('reason') or r.get('verdict'))[:120]}" for r in failed)
        return "failed", why or "no verdict this tick", REVIEW_STAGE
    passed = "pass at " + ", ".join(at(r) for r in found_rows)
    if not required:
        return "done", passed + " (optional reviewer; the required lane decides)", REVIEW_STAGE
    return "done", passed, "landing"


#: Whether a lane's pass is required for the given items, or is an optional reviewer's.
Required = Callable[[str, list[Mapping[str, object]]], bool]


def _always_required(lane: str, items: list[Mapping[str, object]]) -> bool:
    return True


def release_reviews(book: LeaseBook, lane: str, release: Iterable[str], items: Iterable[Mapping[str, object]],
                    verdicts: Iterable[Mapping[str, object]], now: datetime | None = None, *,
                    required: Required = _always_required) -> list[str]:
    """End ``lane``'s lease on every key in ``release`` with the outcome its published verdicts give
    (``review_terms``). ``items``: the prepared items, with ``ledger_key``. ``required(lane, items)``:
    whether this lane's pass decides for those items (by default every lane's does). One line per
    release."""
    by_item = {str(r.get("item")): r for r in verdicts}
    covered: dict[str, list[Mapping[str, object]]] = {}
    owed: dict[str, list[Mapping[str, object]]] = {}
    for item in items:
        key = str(item.get("ledger_key") or "")
        if key:
            covered.setdefault(key, []).append(by_item.get(str(item.get("item")), {"item": item.get("item")}))
            owed.setdefault(key, []).append(item)
    notes: list[str] = []
    for key in release:
        repo, _, number = key.rpartition("#")
        outcome, reason, into = review_terms(covered.get(key, []), required(lane, owed.get(key, [])))
        if book.release(lane, (repo, int(number)), outcome=outcome, reason=reason, into=into, now=now):
            notes.append(f"{repo}-I{number} {outcome} -> {into}")
    return notes
