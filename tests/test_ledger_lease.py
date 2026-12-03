"""Claims by lease on the issue ledger.

The SQL runs against a real Postgres when ``PRAXIS_LEDGER_TEST_DSN`` names one (a throwaway database:
the tests drop and recreate ``praxis.issue_ledger``); otherwise those tests skip and the fake-cursor
and in-memory tests still pin every statement's fence and parameters and the claim rule."""
from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest

from praxis.ledger import lease
from praxis.ledger.memory import MemoryBook

NOW = datetime(2026, 12, 2, 16, 0, tzinfo=UTC)
TRK = "tracker"
GRAMMAR = lease.Grammar(owner="acme", tracker=TRK, alias="trk")
WRITERS = ("writer-a", "writer-b", "writer-c")
DSN = os.environ.get("PRAXIS_LEDGER_TEST_DSN", "")
LIVE = NOW + timedelta(hours=12)


class Fake:
    def __init__(self, rows=()):
        self.calls, self.rows = [], list(rows)

    def execute(self, query, params=None):
        self.calls.append((query, params))

    def fetchone(self):
        return self.rows.pop(0) if self.rows else None


def state(issue=1, **kw):
    base = {"stage": "ready", "lane": "", "owner": "sweep", "holder": "", "lease_until": None, "attempt": 1,
            "reason": "prepared"}
    return lease.State(TRK, issue, **{**base, **kw})


def writer_can(row, lane="writer-a"):
    return lease.claimable(row, lane, stages=lease.WRITER_STAGES, rung=WRITERS, max_attempt=2, now=NOW)


# ---- statements ------------------------------------------------------------------------------------------

def test_every_statement_is_fenced_to_the_ledger_and_parameterised():
    for sql in (lease.CLAIM, lease.RENEW, lease.RELEASE, lease.ROWS, lease.HELD_BY):
        assert lease.TABLE in sql and "{" not in sql
    assert "FOR UPDATE SKIP LOCKED" in lease.CLAIM and "LIMIT 1" in lease.CLAIM


def test_claim_passes_the_stage_limit_as_the_lease_and_reads_the_row_back():
    cur = Fake([(TRK, 3, "building", "writer-a", LIVE, 1, "claimed")])
    got = lease.claim(cur, "writer-a", ("ready",), "building", NOW)
    assert got == lease.Lease(TRK, 3, "building", "writer-a", LIVE, 1, "claimed")
    params = cur.calls[0][1]
    assert (params["limit"], params["stages"], params["now"]) == (timedelta(hours=12), ["ready"], NOW)
    assert lease.claim(Fake(), "writer-a", ("ready",), "building", NOW) is None


def test_only_a_held_stage_takes_a_lease_and_a_release_names_its_outcome_and_reason():
    with pytest.raises(ValueError):
        lease.claim(Fake(), "reviewer", ("ready",), "ready", NOW)
    with pytest.raises(ValueError):
        lease.claim(Fake(), "", ("ready",), "building", NOW)
    with pytest.raises(ValueError):
        lease.release(Fake(), "reviewer", TRK, 1, outcome="whatever", reason="x", into="needs_fix")
    with pytest.raises(ValueError):
        lease.release(Fake(), "reviewer", TRK, 1, outcome="timeout", reason=" ", into="needs_fix")
    cur = Fake([(TRK,)])
    assert lease.release(cur, "reviewer", TRK, 1, outcome="timeout", reason="run limit 60 min",
                         into="needs_fix", now=NOW)
    assert cur.calls[0][1]["reason"] == "timeout: run limit 60 min"


def test_the_held_stages_lease_for_their_stage_limits():
    assert lease.limit_for("building") == timedelta(hours=12)
    assert lease.limit_for("reviewing") == timedelta(hours=12)
    assert lease.limit_for("landing") == timedelta(hours=4)
    for stage in ("ready", "needs_fix", "parked", "intake"):
        with pytest.raises(ValueError):
            lease.limit_for(stage)


def test_the_claim_carries_the_rows_order_rung_and_bound_and_the_release_its_count():
    cur = Fake([(TRK, 3, "building", "writer-a", LIVE, 1, "claimed")])
    lease.Book(cur).claim("writer-a", (TRK, 3), stages=lease.WRITER_STAGES, rung=WRITERS, max_attempt=2,
                          now=NOW)
    params = cur.calls[0][1]
    assert (params["among"], params["rung"], params["max_attempt"]) == ([f"{TRK}#3"], list(WRITERS), 2)
    assert "owner = 'sweep'" in lease.CLAIM and "array_position" in lease.CLAIM
    assert lease.claim(Fake(), "writer-a", ("ready",), "building", NOW, among=[]) is None
    cur = Fake([(TRK,)])
    assert lease.Book(cur).release("writer-a", (TRK, 3), outcome="blocked", reason="no finish",
                                   into="needs_fix", tried=True, now=NOW)
    assert cur.calls[0][1]["tried"] is True and cur.calls[0][1]["into"] == "needs_fix"


def test_an_unreachable_database_is_unreadable():
    nowhere = "postgresql://nobody@127.0.0.1:1/none"
    with pytest.raises(lease.Unreadable), lease.connect(nowhere, connect_timeout=1):
        pass


# ---- the claim rule --------------------------------------------------------------------------------------

def test_a_writer_may_claim_a_ready_row_or_a_fix_only_writers_tried_under_the_attempt_bound():
    assert writer_can(state())
    assert not writer_can(None)  # the ledger has not written it
    assert not writer_can(state(owner="person"))
    assert not writer_can(state(stage="building", lane="reviewer"))  # another lane builds it
    assert not writer_can(state(stage="reviewing", lane="writer-a"))
    assert not writer_can(state(holder="writer-b", lease_until=LIVE))  # a live lease
    assert writer_can(state(stage="needs_fix", lane="writer-a,writer-b", attempt=2))
    assert not writer_can(state(stage="needs_fix", lane="writer-a", attempt=3))  # the bound
    assert not writer_can(state(stage="needs_fix", lane="writer-a", attempt=1))  # an uncounted attempt
    # another rung tried it
    assert not writer_can(state(stage="needs_fix", lane="writer-a,reviewer", attempt=2))
    assert not writer_can(state(stage="needs_fix", lane="", attempt=2, reason="label needs-evidence"))
    assert lease.live_holder(state(holder="writer-c", lease_until=LIVE), NOW) == "writer-c"
    assert lease.live_holder(state(holder="writer-c", lease_until=NOW), NOW) == ""


def test_a_row_landing_sent_back_is_claimable_by_any_writer_rung():
    row = state(stage="needs_fix", lane=lease.RETURNED_BY, reason="needs_fix: redo")
    assert lease.claimable(row, "writer-a", stages=lease.WRITER_STAGES, now=NOW, rung=("writer-a",))
    other = state(stage="needs_fix", lane="reviewer", reason="needs_fix: findings")
    assert not lease.claimable(other, "writer-a", stages=lease.WRITER_STAGES, now=NOW, rung=("writer-a",))


def test_an_aimed_item_stands_for_its_tracker_row_only_when_that_row_is_held():
    held = {(TRK, 7): object(), ("lib", 101): object()}
    assert lease.ledger_key("app", 701, held, TRK) == (TRK, 7)
    assert lease.ledger_key("lib", 101, held, TRK) == ("lib", 101)  # its own row first
    assert lease.ledger_key("app", 702, held, TRK) is None
    assert lease.ledger_key("app", 801, held, TRK) is None


# ---- the issue key ---------------------------------------------------------------------------------------

@pytest.mark.parametrize(("texts", "repo", "key"), [
    (["fix(x): title\n\nTracker: tracker-I4321\nCloses #12"], "app", ("app", 12)),
    (["t\n\nTracker: tracker-I7\nTracker: lib-I3"], "app", (TRK, 7)),
    (["first\n\nTracker: lib-I3", "second\n\nCloses acme/web#9"], "x", ("web", 9)),
    (["t\n\nFixes trk-I44 and #2"], "app", (TRK, 44)),
    (["t\n\nFixes trk#45"], "app", (TRK, 45)),
    (["t\n\nTracker: I4321"], "lib", (TRK, 4321)),
    (["Closes #5\n\nnothing anchored here"], "lib", None),  # a title is never anchor-parsed
    (["t\n\nCo-Authored-By: someone closes #4\nRefs: lib-I2"], "lib", None),  # Refs is not a key
    (["t\n\nCloses otherorg/lib#4\nTracker: lib-I8"], "lib", ("lib", 8)),  # another owner's ref is ignored
    ([], "lib", None),
])
def test_the_issue_key_is_the_first_closing_ref_else_the_first_tracker_ref(texts, repo, key):
    assert lease.issue_key(texts, repo, GRAMMAR) == key


def test_without_an_alias_the_short_name_is_an_ordinary_repository():
    plain = lease.Grammar(owner="acme", tracker=TRK)
    assert lease.issue_key(["t\n\nFixes trk-I44"], "app", plain) == ("trk", 44)
    assert lease.issue_key(["t\n\nFixes trk#44"], "app", plain) is None


def test_a_delivered_draft_is_keyed_to_its_tracker_row():
    body = "Some title\n\nDrafted-by: a writer\n\nsummary\n\nTracker: tracker-I4321\n"
    assert lease.issue_key([body], "app", GRAMMAR) == (TRK, 4321)


# ---- the review lanes (in memory) --------------------------------------------------------------------------

A, B = "reviewer-a", "reviewer-b"


def item(name, issue, repo="acme/app", head="a" * 40):
    return {"item": name, "repo": repo, "head_sha": head,
            "requirements": f"title\n\nbody\n\nTracker: tracker-I{issue}" if issue else "title\n\nno ref"}


def reviewing(*numbers):
    return MemoryBook([MemoryBook.ready(TRK, n, stage="reviewing") for n in numbers], auto=False, now=NOW)


def plan(book, lane, items, per_tick=4, now=NOW):
    return lease.plan_reviews(book, lane, items, per_tick, now, grammar=GRAMMAR)


def test_a_review_lane_takes_its_owed_items_in_its_own_order_up_to_its_tick():
    book = reviewing(1, 2, 3)
    got = plan(book, A, [item("p3", 3), item("p1", 1), item("p2", 2)], 2)
    assert [i["item"] for i in got.take] == ["p3", "p1"]
    assert [i["ledger_key"] for i in got.take] == [f"{TRK}#3", f"{TRK}#1"]
    assert book.claims == [(A, (TRK, 3)), (A, (TRK, 1))]  # #2 is past the tick: not claimed
    assert sorted(got.release) == [f"{TRK}#1", f"{TRK}#3"]
    assert book.table[(TRK, 3)].holder == A and book.table[(TRK, 3)].stage == "reviewing"


def test_several_items_of_one_issue_go_under_one_lease_released_only_when_all_are_covered():
    book = reviewing(1)
    got = plan(book, A, [item("a", 1), item("b", 1), item("c", 1)], 2)
    assert [i["item"] for i in got.take] == ["a", "b"] and book.claims == [(A, (TRK, 1))]
    assert got.release == []  # "c" is still owed: the lease stays, and the next tick renews it
    again = plan(book, A, [item("c", 1)], 2, NOW + timedelta(minutes=5))
    assert [i["item"] for i in again.take] == ["c"] and book.renewals == [(A, (TRK, 1))]
    assert again.release == [f"{TRK}#1"]


def test_an_issue_another_lane_holds_waits_and_is_never_taken_twice():
    book = reviewing(1)
    first = plan(book, A, [item("a", 1)])
    second = plan(book, B, [item("x", 1)])
    assert [i["item"] for i in first.take] == ["a"]
    assert second.take == [] and second.waiting == [("x", f"held by {A}")] and second.release == []


def test_an_expired_lease_is_claimed_by_the_next_lane_with_its_reason():
    book = reviewing(1)
    plan(book, A, [item("a", 1)])
    late = NOW + timedelta(hours=13)
    taken = plan(book, B, [item("x", 1)], now=late)
    row = book.table[(TRK, 1)]
    assert [i["item"] for i in taken.take] == ["x"]
    assert (row.holder, row.reason, row.attempt) == (B, lease.LEASE_EXPIRED, 2)
    assert book.renew(A, (TRK, 1), late, stage="reviewing") is None  # the lane that let it lapse lost it


def test_an_item_with_no_issue_on_the_ledger_is_handed_back_to_its_author():
    book = reviewing(1)
    got = plan(book, A, [item("none", 0), item("off", 9), item("ok", 1)])
    assert [i["item"] for i in got.take] == ["ok"]
    assert [(i["item"], i["hand_back"]) for i in got.handed_back] == [
        ("none", f"{lease.NO_ISSUE}: names no issue"),
        ("off", f"{lease.NO_ISSUE}: {TRK}-I9 is not on the issue ledger")]


def test_a_lease_with_nothing_owed_any_more_is_released():
    book = reviewing(1, 2)
    plan(book, A, [item("a", 1), item("b", 2)])
    plan(book, A, [item("b", 2)], now=NOW + timedelta(minutes=5))
    assert (A, (TRK, 1), "done", f"nothing owed to {A}", "reviewing", False) in book.releases
    assert book.table[(TRK, 2)].holder == A


@pytest.mark.parametrize(("verdicts", "expected"), [
    ([{"item": "a", "verdict": "pass", "head_sha": "a" * 40}], ("done", "pass at a@aaaaaaaa", "landing")),
    ([{"item": "a", "verdict": "pass", "head_sha": "a" * 40},
      {"item": "b", "verdict": "findings", "head_sha": "c" * 40}],
     ("needs_fix", "findings at b@cccccccc", "reviewing")),
    ([{"item": "a", "verdict": "unavailable", "reason": "review failed: timeout", "head_sha": "a" * 40}],
     ("failed", "a@aaaaaaaa: review failed: timeout", "reviewing")),
    ([], ("failed", "no verdict this tick", "reviewing")),
])
def test_a_release_records_the_outcome_and_reason_its_verdicts_give(verdicts, expected):
    assert lease.review_terms(verdicts) == expected


def test_release_reviews_ends_each_covered_lease_with_its_reason():
    book = reviewing(1, 2)
    got = plan(book, A, [item("a", 1), item("b", 2)])
    notes = lease.release_reviews(book, A, got.release, got.take, [
        {"item": "a", "verdict": "pass", "head_sha": "a" * 40},
        {"item": "b", "verdict": "findings", "head_sha": "a" * 40}], NOW)
    assert sorted(notes) == [f"{TRK}-I1 done -> landing", f"{TRK}-I2 needs_fix -> reviewing"]
    one, two = book.table[(TRK, 1)], book.table[(TRK, 2)]
    assert (one.stage, one.reason) == ("landing", "done: pass at a@aaaaaaaa")
    assert two.reason == "needs_fix: findings at b@aaaaaaaa" and two.holder == ""


def test_only_a_pass_from_a_required_lane_moves_the_row_to_landing():
    passed = [{"item": "a", "verdict": "pass", "head_sha": "a" * 40}]
    for lane, into in ((B, "reviewing"), (A, "landing")):
        book = reviewing(1)
        got = plan(book, lane, [item("a", 1)])
        notes = lease.release_reviews(book, lane, got.release, got.take, passed, NOW,
                                      required=lambda ln, _items: ln == A)
        assert notes == [f"{TRK}-I1 done -> {into}"]
        assert ("optional reviewer" in book.table[TRK, 1].reason) is (lane == B)


# ---- against a real Postgres -------------------------------------------------------------------------------

needs_pg = pytest.mark.skipif(not DSN, reason="PRAXIS_LEDGER_TEST_DSN names no throwaway Postgres")

#: The columns the lease statements read and write.
DDL = f"""CREATE SCHEMA IF NOT EXISTS praxis;
DROP TABLE IF EXISTS {lease.TABLE};
CREATE TABLE {lease.TABLE} (
    repo text NOT NULL, issue integer NOT NULL, stage text NOT NULL, lane text NOT NULL,
    owner text NOT NULL, reason text NOT NULL, since timestamptz NOT NULL, updated_at timestamptz NOT NULL,
    holder text NOT NULL DEFAULT '', lease_until timestamptz, attempt integer NOT NULL DEFAULT 1,
    PRIMARY KEY (repo, issue))"""


def _seed(conn, stage="ready"):
    with conn, conn.cursor() as cur:
        cur.execute(DDL)
        for n in (1, 2, 3):
            cur.execute(f"INSERT INTO {lease.TABLE} "
                        "(repo, issue, stage, lane, owner, reason, since, updated_at) "
                        "VALUES (%s, %s, %s, '', 'sweep', 'prepared', %s, %s)",
                        (TRK, n, stage, NOW - timedelta(hours=10 - n), NOW))


@pytest.fixture
def pg():
    psycopg2 = pytest.importorskip("psycopg2")
    conns = [psycopg2.connect(DSN), psycopg2.connect(DSN)]
    _seed(conns[0])
    yield conns
    for c in conns:
        c.close()


def _put(cur, issue, **cols):
    sets = ", ".join(f"{k} = %({k})s" for k in cols)
    cur.execute(f"UPDATE {lease.TABLE} SET {sets} WHERE repo = %(repo)s AND issue = %(issue)s",
                {**cols, "repo": TRK, "issue": issue})


def _row(cur, issue):
    cur.execute(f"SELECT stage, holder, lease_until, attempt, reason FROM {lease.TABLE} "
                "WHERE repo = %s AND issue = %s", (TRK, issue))
    return cur.fetchone()


@needs_pg
def test_two_lanes_never_hold_one_row(pg):
    a, b = pg
    with a, a.cursor() as ca:
        first = lease.claim(ca, "writer-a", ("ready",), "building", NOW)
        with b, b.cursor() as cb:  # a's transaction still holds its row lock: b skips it
            second = lease.claim(cb, "writer-b", ("ready",), "building", NOW)
    assert first and second and (first.issue, second.issue) == (1, 2)
    assert first.lease_until == NOW + timedelta(hours=12) and first.reason == "claimed"


@needs_pg
def test_an_expired_lease_goes_to_another_lane_with_its_reason_and_a_renewal_cannot_save_it(pg):
    a, _ = pg
    with a, a.cursor() as cur:
        held = lease.claim(cur, "writer-a", ("ready",), "building", NOW)
        assert held and lease.renew(cur, "writer-a", TRK, held.issue, "building", NOW + timedelta(hours=1))
        late = NOW + timedelta(hours=14)
        assert lease.renew(cur, "writer-a", TRK, held.issue, "building", late) is None
        assert lease.claim(cur, "writer-a", ("building",), "building", late) is None  # not its own lapse
        taken = lease.claim(cur, "reviewer", ("building",), "building", late)
        assert taken and (taken.issue, taken.holder, taken.reason, taken.attempt) == (
            held.issue, "reviewer", lease.LEASE_EXPIRED, 2)
        assert not lease.release(cur, "writer-a", TRK, held.issue, outcome="timeout", reason="late",
                                 into="needs_fix")
        assert lease.release(cur, "reviewer", TRK, held.issue, outcome="needs_fix", reason="no lane left",
                             into="needs_fix", now=late)
        assert _row(cur, held.issue) == ("needs_fix", "", None, 2, "needs_fix: no lane left")


@needs_pg
def test_a_claim_takes_rows_in_the_lanes_own_order_then_oldest_first(pg):
    a, _ = pg
    with a, a.cursor() as cur:
        first = lease.claim(cur, "writer-a", ("ready",), "building", NOW, among=[(TRK, 3), (TRK, 1)])
        second = lease.claim(cur, "writer-a", ("ready",), "building", NOW, among=[(TRK, 3), (TRK, 1)])
        third = lease.claim(cur, "writer-b", ("ready",), "building", NOW)
    assert (first.issue, second.issue, third.issue) == (3, 1, 2)  # #1 is the oldest row, #3 the lane's first


@needs_pg
def test_one_row_is_never_claimed_twice(pg):
    a, b = pg
    with a, a.cursor() as ca:
        got = lease.claim(ca, "writer-a", ("ready",), "building", NOW, among=[(TRK, 2)])
        with b, b.cursor() as cb:  # a's transaction still holds the row lock: b skips it
            assert lease.claim(cb, "writer-b", ("ready",), "building", NOW, among=[(TRK, 2)]) is None
    with b, b.cursor() as cb:  # committed: the row is held, not free
        assert lease.claim(cb, "writer-b", lease.WRITER_STAGES, "building", NOW, among=[(TRK, 2)],
                           rung=WRITERS, max_attempt=2) is None
    assert got and got.holder == "writer-a"


@needs_pg
def test_an_expired_writer_lease_is_reclaimed_in_its_rung_with_its_reason(pg):
    a, _ = pg
    late = NOW + timedelta(hours=13)
    with a, a.cursor() as cur:
        held = lease.claim(cur, "writer-a", ("ready",), "building", NOW, among=[(TRK, 1)])
        assert held and lease.claim(cur, "writer-b", ("building",), "building", NOW, rung=WRITERS) is None
        # A rung names whose expired leases a lane may take; a writer's is not in the reviewer's rung.
        assert lease.claim(cur, "reviewer", ("building",), "building", late, rung=("reviewer",)) is None
        taken = lease.claim(cur, "writer-b", ("building",), "building", late, rung=WRITERS)
        assert taken and (taken.issue, taken.holder, taken.reason, taken.attempt) == (1, "writer-b",
                                                                                      lease.LEASE_EXPIRED, 2)
        assert taken.lease_until == late + timedelta(hours=12)


@needs_pg
def test_a_release_records_its_outcome_reason_and_counted_attempt(pg):
    a, _ = pg
    with a, a.cursor() as cur:
        lease.claim(cur, "writer-a", ("ready",), "building", NOW, among=[(TRK, 1)])
        assert lease.release(cur, "writer-a", TRK, 1, outcome="blocked", reason="no finish within 40 turns",
                             into="needs_fix", now=NOW, tried=True)
        assert _row(cur, 1) == ("needs_fix", "", None, 2, "blocked: no finish within 40 turns")
        # Only writers tried it and the ledger counted one attempt: a writer may retry it once.
        retry = lease.claim(cur, "writer-b", lease.WRITER_STAGES, "building", NOW, among=[(TRK, 1)],
                            rung=WRITERS, max_attempt=2)
        assert retry and retry.attempt == 2
        assert lease.release(cur, "writer-b", TRK, 1, outcome="failed", reason="patch dropped",
                             into="needs_fix", now=NOW, tried=True)
        assert lease.claim(cur, "writer-a", lease.WRITER_STAGES, "building", NOW, among=[(TRK, 1)],
                           rung=WRITERS, max_attempt=2) is None  # spent
        lease.claim(cur, "writer-c", ("ready",), "building", NOW, among=[(TRK, 2)])
        assert lease.release(cur, "writer-c", TRK, 2, outcome="done", reason="drafted, patch 812 bytes",
                             into="reviewing", now=NOW)
        assert _row(cur, 2) == ("reviewing", "", None, 1, "done: drafted, patch 812 bytes")


@needs_pg
def test_the_claim_and_the_pure_test_agree_on_every_case(pg):
    a, _ = pg
    cases = [state(1), state(1, owner="person"),
             state(1, stage="building", lane="reviewer", holder="reviewer", lease_until=LIVE),
             state(1, stage="needs_fix", lane="writer-a", attempt=2),
             state(1, stage="needs_fix", lane="writer-a"),
             state(1, stage="needs_fix", lane="writer-a,reviewer", attempt=2),
             state(1, stage="needs_fix", lane="writer-a", attempt=3),
             state(1, stage="reviewing", lane="writer-a"),
             state(1, stage="needs_fix", lane=lease.RETURNED_BY),
             state(1, holder="writer-b", lease_until=NOW - timedelta(minutes=1), stage="needs_fix",
                   lane="writer-b", attempt=2)]
    with a, a.cursor() as cur:
        for case in cases:
            _put(cur, 1, stage=case.stage, lane=case.lane, owner=case.owner, holder=case.holder,
                 lease_until=case.lease_until, attempt=case.attempt)
            got = lease.claim(cur, "writer-a", lease.WRITER_STAGES, "building", NOW, among=[(TRK, 1)],
                              rung=WRITERS, max_attempt=2)
            assert (got is not None) is writer_can(case), case
        assert lease.rows(cur, [(TRK, 1), (TRK, 9)]).keys() == {(TRK, 1)}
        assert set(lease.held_by(cur, "writer-a", NOW)) == {(TRK, 1)}


@needs_pg
def test_two_review_processes_never_hold_one_issue(pg):
    a, b = pg
    _seed(a, stage="reviewing")
    with a, a.cursor() as ca:  # a's transaction holds its claimed row until it commits
        first = plan(lease.Book(ca), A, [item("a", 1)])
        b.autocommit = True
        with b.cursor() as cb:
            second = plan(lease.Book(cb), B, [item("x", 1), item("y", 2)])
    assert [i["item"] for i in first.take] == ["a"]
    assert [i["item"] for i in second.take] == ["y"] and [w[0] for w in second.waiting] == ["x"]
    with b.cursor() as cb:
        cb.execute(f"SELECT issue, holder, stage FROM {lease.TABLE} WHERE issue < 3 ORDER BY issue")
        assert cb.fetchall() == [(1, A, "reviewing"), (2, B, "reviewing")]


@needs_pg
def test_review_expiry_and_release_against_postgres(pg):
    a, _ = pg
    _seed(a, stage="reviewing")
    a.autocommit = True
    with a.cursor() as cur:
        book = lease.Book(cur)
        first = plan(book, A, [item("a", 1)])
        late = NOW + timedelta(hours=13)
        taken = plan(book, B, [item("x", 1)], now=late)
        assert [i["item"] for i in taken.take] == ["x"]
        assert lease.release_reviews(book, A, first.release, first.take, [], late) == []  # its lease is gone
        assert lease.release_reviews(book, B, taken.release, taken.take,
                                     [{"item": "x", "verdict": "pass", "head_sha": "a" * 40}], late) == [
            f"{TRK}-I1 done -> landing"]
        cur.execute(f"SELECT stage, holder, attempt, reason FROM {lease.TABLE} WHERE issue = 1")
        assert cur.fetchone() == ("landing", "", 2, "done: pass at x@aaaaaaaa")
