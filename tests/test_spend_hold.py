"""Concurrent worker slots on one dollar line: each step holds its headroom in the ledger first."""
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from test_runner import HEAD, MODELS, Adapters, met
from test_runner_ledger import READY, issue
from test_runner_ledger import ledger as ledger

from praxis.budget import host_meters
from praxis.ledger import Ledger
from praxis.ledger_base import Claim
from praxis.records import BudgetInputs, SpendLine
from praxis.run import Runner
from praxis.telemetry import Spool, drain


def meter(**changes: object) -> dict[str, Any]:
    now = datetime.now(UTC)
    return {"line_usd": 100.0, "reserve_usd": 0.0, "spent_usd": 0.0, "next_call_usd": 0.01,
            "max_call_usd": 3.0, "max_age_seconds": 900, "observed_at": now.isoformat(),
            "period_start": (now - timedelta(days=1)).isoformat(),
            "period_end": (now + timedelta(days=1)).isoformat(), **changes}


def spend(
    ledger: Ledger, daily: float = 1.0, *, hold: tuple[str, float | None] | None = None,
) -> dict[str, Any]:
    return ledger.spend(meter(), source="praxis-gemini", daily_usd=daily, now=datetime.now(UTC), hold=hold)


def two_claims(ledger: Ledger) -> tuple[Claim, Claim]:
    ledger.admit(issue(1))
    ledger.admit(issue(2))
    first, second = ledger.claim(60), ledger.claim(60)
    assert first is not None and second is not None
    return first, second


def held(ledger: Ledger) -> list[float]:
    return sorted(float(r["hold_usd"]) for r in ledger.execute("SELECT hold_usd FROM praxis.issue_ledger"))


def test_two_slots_holding_one_daily_line_at_once_never_hold_more_than_it(ledger: Ledger) -> None:
    claims = two_claims(ledger)
    start = threading.Barrier(2)

    def slot(claim: Claim) -> float:
        start.wait()
        return float(spend(ledger, hold=(claim.token, 0.6))["held_usd"])

    with ThreadPoolExecutor(2) as pool:
        grants = sorted(pool.map(slot, claims))
    # Without the hold each slot saw the same 1.00 of headroom and could spend it twice.
    assert grants == pytest.approx([0.4, 0.6])
    assert held(ledger) == pytest.approx([0.4, 0.6])
    third = spend(ledger)
    assert third["allowed"] is False and third["reason"] == "daily stop reached"
    ledger.release(claims[1].token)
    assert spend(ledger)["allowed"] is True


def test_a_hold_on_a_lost_claim_holds_nothing(ledger: Ledger) -> None:
    claim, _ = two_claims(ledger)
    verdict = spend(ledger, hold=("stale-token", None))
    assert verdict["held_usd"] == 0.0 and held(ledger) == [0.0, 0.0]
    spend(ledger, hold=(claim.token, None))
    assert held(ledger) == pytest.approx([0.0, 1.0])


def test_an_expired_lease_releases_its_hold(ledger: Ledger) -> None:
    claim, _ = two_claims(ledger)
    spend(ledger, hold=(claim.token, None))
    ledger.execute("UPDATE praxis.issue_ledger SET lease_until=now()-interval '1 second'")
    assert spend(ledger)["left_usd"] == 1.0


class Gemini(Adapters):
    """Reviews by the dollar-line model; both slots meet inside their reviews."""

    def __init__(self, meet: threading.Barrier | None = None, fail: bool = False) -> None:
        super().__init__()
        self.meet = meet
        self.fail = fail
        self.left: dict[str, float] = {}

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        if step == "budget":
            result = super().invoke(step, payload)
            result["models"]["gemini"] = meter()
            return result
        if step == "review":
            self.left = payload["spend_left_usd"]
            if self.meet:
                self.meet.wait(timeout=30)
            if self.fail:
                raise RuntimeError("provider outage")
            return {"head": HEAD, "verdict": "pass", "family": "google", "reason": "ok", "findings": [],
                    "acceptance": met(payload)}
        return super().invoke(step, payload)


def slot(ledger: Ledger, adapters: Adapters, *, trace_spool: Path | None = None) -> Runner:
    return Runner(ledger, adapters, lease_seconds=60, models=MODELS, drafters=["codex"], reviewers=["gemini"],
                  trace_spool=trace_spool, admission=READY)


def test_two_worker_slots_reviewing_with_one_dollar_line_split_its_headroom(ledger: Ledger) -> None:
    ledger.admit(issue(1, complexity="mid"))
    ledger.admit(issue(2, complexity="mid"))
    meet = threading.Barrier(2)
    adapters = [Gemini(meet), Gemini(meet)]

    def run_slot(adapter: Gemini) -> str:
        return slot(ledger, adapter).once()

    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(run_slot, adapters))
    # Both pull requests wait at pending_merge together, and passes running together read each one
    # once (`settle_merges`): a slot whose row the other pass is reading reports the pending_merge it
    # left, and that pass lands the row and ends its run. The run record is the outcome.
    assert set(outcomes) <= {"landed", "pending_merge"}
    assert [r["stage"] for r in ledger.execute(
        "SELECT stage FROM praxis.issue_ledger ORDER BY issue")] == ["landed", "landed"]
    assert [r["outcome"] for r in ledger.execute(
        "SELECT outcome FROM praxis.runs WHERE kind='issue' ORDER BY issue")] == ["landed", "landed"]
    # The daily line is 5.00 and a review holds its 3.00 request bound: the second slot, reviewing at
    # the same moment, gets the 2.00 that is left, not another 5.00.
    assert sorted(a.left["gemini"] for a in adapters) == pytest.approx([2.0, 3.0])
    assert all(set(a.left) == {"gemini"} for a in adapters)
    assert held(ledger) == [0.0, 0.0]


def test_a_failed_review_releases_its_hold(ledger: Ledger) -> None:
    ledger.admit(issue(1, complexity="mid"))
    adapters = Gemini(fail=True)
    assert slot(ledger, adapters).once() == "setup_hold"  # No verdict: held uncounted.
    assert adapters.left == {"gemini": pytest.approx(3.0)}
    assert held(ledger) == [0.0]
    event = ledger.get("example/project", 1)["history"][-1]
    assert event["evidence"]["failed_reviewers"] == ["gemini: RuntimeError"]


def test_a_settled_hold_is_the_steps_actual_cost(ledger: Ledger, tmp_path: Path) -> None:
    ledger.admit(issue(1, complexity="mid"))
    spool = Spool(tmp_path)

    class Priced(Gemini):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "review":
                spool.emit({"call_id": "c" * 32, "run_id": payload["run_id"], "source": "praxis-gemini",
                            "family": "google", "step": "review", "model": "chat-model", "status": "success",
                            "started_at": datetime.now(UTC).isoformat(), "cost_usd": 0.25})
            return super().invoke(step, payload)

    assert slot(ledger, Priced(), trace_spool=tmp_path).once() == "landed"
    after = spend(ledger, 5.0)
    assert held(ledger) == [0.0] and after["own_today_usd"] == pytest.approx(0.25)
    assert after["left_usd"] == pytest.approx(4.75)


def test_uncapped_until_lifts_both_lines_and_holds_nothing_until_it_ends(ledger: Ledger) -> None:
    """An operator's dated uncapped window (a trial with no cap) admits past the period line and
    the daily line, holds no headroom, and reverts to both lines at its end with no edit."""
    claim, _ = two_claims(ledger)
    over = meter(spent_usd=150.0)  # past the 100.00 period line, and a 0.01 daily line below
    now = datetime.now(UTC)
    later, earlier = now + timedelta(days=1), now - timedelta(seconds=1)
    open_ = ledger.spend(over, source="praxis-gemini", daily_usd=0.01, now=now,
                         hold=(claim.token, None), uncapped_until=later)
    assert open_["allowed"] is True and open_["reason"] == "uncapped until " + later.isoformat()
    assert open_["left_usd"] == float("inf") and open_["held_usd"] == float("inf")
    assert held(ledger) == [0.0, 0.0]
    closed = ledger.spend(over, source="praxis-gemini", daily_usd=0.01, now=now, uncapped_until=earlier)
    assert closed["allowed"] is False and closed["reason"] == "period line reached"


def test_uncapped_until_still_stops_on_an_unknown_meter_or_a_naive_window(ledger: Ledger) -> None:
    now = datetime.now(UTC)
    later = now + timedelta(days=1)
    stale = meter(observed_at=(now - timedelta(hours=1)).isoformat())
    for reading, window in ((stale, later), (meter(spent_usd=None), later),
                            (meter(), later.replace(tzinfo=None))):
        verdict = ledger.spend(reading, source="praxis-gemini", daily_usd=1.0, now=now, uncapped_until=window)
        assert verdict["allowed"] is False and verdict["reason"] == "unknown or invalid spend meter"


def test_an_uncapped_row_reviews_with_unbounded_headroom_and_no_hold(ledger: Ledger) -> None:
    ledger.admit(issue(1, complexity="mid"))
    adapters = Gemini()
    models = {**MODELS, "gemini": {**MODELS["gemini"],
                                   "uncapped_until": (datetime.now(UTC) + timedelta(days=1)).isoformat()}}
    runner = Runner(ledger, adapters, lease_seconds=60, models=models, drafters=["codex"],
                    reviewers=["gemini"], admission=READY)
    assert runner.once() == "landed"
    # The review holds min(unbounded headroom, its 3.00 request bound) in-process; the ledger holds nothing.
    assert adapters.left == {"gemini": pytest.approx(3.0)} and held(ledger) == [0.0]


def drafting_slot(ledger: Ledger, **changes: object) -> Runner:
    """A worker slot of a model configured with three draft slots, admitted on its dollar line."""
    runner = Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, drafters=["codex"],
                    reviewers=["gemini"], draft_slots={"gemini": 3}, admission=READY)
    runner.meters["gemini"] = (meter(**changes), datetime.now(UTC))
    return runner


def test_concurrent_drafts_each_hold_a_share_of_the_line(ledger: Ledger) -> None:
    """Measured: three draft slots on one per-day line; the first draft held the whole line, and
    the drafts started beside it were refused before their first call. Each now holds its share."""
    for number in (1, 2, 3):
        ledger.admit(issue(number))
    claims = [ledger.claim(60) for _ in range(3)]
    start = threading.Barrier(3)

    def slot(claim: Claim | None) -> float:
        assert claim is not None
        runner = drafting_slot(ledger, max_call_usd=1.0)  # one request fits in a share
        start.wait()
        return runner.hold("gemini", "draft", claim.token)

    with ThreadPoolExecutor(3) as pool:
        grants = list(pool.map(slot, claims))
    # The daily line is 5.00: each of the three slots holds a third, whichever locks first.
    assert grants == pytest.approx([5 / 3] * 3)
    assert held(ledger) == pytest.approx([5 / 3] * 3)


def test_a_review_holds_its_call_bound_not_a_share(ledger: Ledger) -> None:
    claim, _ = two_claims(ledger)
    # A review's one request needs its whole 3.00 bound; a third of the 5.00 line could never send it.
    assert drafting_slot(ledger).hold("gemini", "review", claim.token) == pytest.approx(3.0)
    assert held(ledger) == pytest.approx([0.0, 3.0])


def test_a_share_below_one_request_still_lets_one_draft_send(ledger: Ledger) -> None:
    """2.40 left, three slots and a first request bounded at 1.01: an equal share of 0.80 could never
    send it, so every claim would be unclaimed on every tick and every day. A draft holds at least
    one worst-case request; the slots beside it hold what is left, and one that cannot send waits."""
    for number in (1, 2, 3):
        ledger.admit(issue(number))
    claims = [ledger.claim(60) for _ in range(3)]
    grants: list[float] = []
    for claim in claims:
        assert claim is not None
        verdict = ledger.spend(meter(max_call_usd=1.01), source="praxis-gemini", daily_usd=2.4,
                               now=datetime.now(UTC), hold=(claim.token, None), share=3)
        grants.append(float(verdict["held_usd"]))
    assert grants == pytest.approx([1.01, 1.01, 0.38])
    assert sum(held(ledger)) == pytest.approx(2.4)  # never more than the line's headroom


#: A row's own-receipts dollar line (`budget.own_receipts_meter`): 20 dollars this month.
OWN_LINE: SpendLine = {"source": "own_receipts", "monthly_line_usd": 20.0, "reserve_usd": 0.0,
                       "max_age_hours": 1}


class Unpublished:
    """A store holding no published reading: every read is refused."""

    def read(self, url: str) -> bytes:
        raise FileNotFoundError(url)

    def keys(self, prefix: str) -> list[str]:
        return []


def own_meter(now: datetime, next_call_usd: float = 0.5) -> dict[str, Any]:
    """The budget step's meter for the own-receipts line, with nothing published anywhere."""
    inputs: BudgetInputs = {
        "pacing": {"pace_cap_percent": 80, "pace_hours": 120, "daily_allowance_points": 7},
        "plan_usage": "s3://fixture/plan.json",
        "credit": {"snapshot": "s3://fixture/credit.json", "ceiling_microusd": 1, "period_start_day": 1},
        "lines": {"own": OWN_LINE}}
    return {**host_meters(inputs, Unpublished(), now)["own"], "next_call_usd": next_call_usd}


def receipt(spool: Spool, n: int, cost: float) -> None:
    spool.emit({"call_id": f"{n:032x}", "run_id": "r", "source": "praxis-gemini", "family": "google",
                "step": "draft", "model": "chat-model", "status": "success",
                "started_at": datetime.now(UTC).isoformat(), "cost_usd": cost})


def test_an_own_receipts_line_stops_its_row_at_the_line(ledger: Ledger, tmp_path: Path) -> None:
    """With no published reading, the row's own receipts in the period are the whole spend: below the
    line it runs with the rest as headroom, at the line it stops."""
    now = datetime.now(UTC)
    own = own_meter(now)
    assert own["spent_usd"] == 0.0 and own["observed_at"] == now.isoformat()
    spool = Spool(tmp_path)
    receipt(spool, 1, 12.0)
    drain(ledger, tmp_path)
    running = ledger.spend(own, source="praxis-gemini", daily_usd=100.0, now=now)
    assert running["allowed"] is True and running["left_usd"] == pytest.approx(8.0)
    receipt(spool, 2, 7.75)
    drain(ledger, tmp_path)
    stopped = ledger.spend(own, source="praxis-gemini", daily_usd=100.0, now=now)
    assert (stopped["allowed"], stopped["reason"]) == (False, "period line reached")


def test_an_unreadable_trace_table_stops_the_row(ledger: Ledger) -> None:
    """The row's own spend is read from the trace table; unreadable, it is unknown, never headroom."""
    now = datetime.now(UTC)
    own = own_meter(now)
    ledger.execute("ALTER TABLE nousergon.llm_trace_v1 RENAME TO llm_trace_unreadable")
    verdict = ledger.spend(own, source="praxis-gemini", daily_usd=100.0, now=now)
    assert (verdict["allowed"], verdict["reason"]) == (False, "unknown or invalid spend meter")


#: A routed chat route priced so that one request's admitted bound is far above the line's floor.
PRICED_ROUTE: dict[str, Any] = {
    "kind": "api", "provider": "chat-provider", "route": "egress_proxy", "wire": "openai",
    "api_base_url": "http://127.0.0.1:8990", "deployment_id": "chat-model",
    "upstream_host": "provider.invalid",
    "cache_pricing": {"cost_per_1m_input": 10.0, "cost_per_1m_output": 40.0, "cost_per_1m_cache_read": 1.0}}


def test_a_lost_response_counts_at_its_admitted_bound(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-12-22 review: a routed call whose answer was lost charged its whole bound in memory, but its
    receipt carried no cost, so the next admission counted it at the line's smallest call: repeated
    calls could spend past an own-receipts line. The receipt records the admitted bound before the
    call goes out, and an unpriced call counts at it."""
    import urllib.error
    import urllib.request

    from praxis.chat import ChatClient

    class Lost:
        def open(self, request: urllib.request.Request, timeout: float) -> object:
            raise urllib.error.URLError(TimeoutError("answer lost"))

    def opener(*_handlers: object) -> Lost:
        return Lost()

    monkeypatch.setattr("urllib.request.build_opener", opener)
    client = ChatClient(PRICED_ROUTE, provider="chat-provider", source="praxis-gemini", family="google",
                        max_tokens=8192, timeout=5, emit=Spool(tmp_path).emit, left_usd=10.0)
    with pytest.raises(urllib.error.URLError):
        client.send([{"role": "user", "content": "x" * 50_000}], run_id="r", step="draft")
    charged = client.committed_usd
    assert charged > 0.3
    drain(ledger, tmp_path)
    now = datetime.now(UTC)
    verdict = ledger.spend(own_meter(now, next_call_usd=0.01), source="praxis-gemini", daily_usd=100.0,
                           now=now)
    assert verdict["allowed"] is True and verdict["own_spent_usd"] == pytest.approx(charged)


def test_a_receipt_with_neither_cost_nor_bound_stops_an_own_receipts_line(
    ledger: Ledger, tmp_path: Path,
) -> None:
    """An own-receipts line has no other reading: a receipt that can say neither what it cost nor what
    it could have cost leaves the line unknown, so the row is refused by name, never admitted."""
    from praxis.ledger_spend import UNBOUNDED_RECEIPT
    spool = Spool(tmp_path)
    spool.emit({"call_id": "e" * 32, "run_id": "r", "source": "praxis-gemini", "family": "google",
                "step": "draft", "model": "chat-model", "status": "failed",
                "started_at": datetime.now(UTC).isoformat()})
    drain(ledger, tmp_path)
    now = datetime.now(UTC)
    verdict = ledger.spend(own_meter(now), source="praxis-gemini", daily_usd=100.0, now=now)
    assert verdict == {"allowed": False, "reason": UNBOUNDED_RECEIPT}
    # Another dollar line keeps its published reading as the backstop and counts it at the floor.
    published = {k: v for k, v in own_meter(now).items() if k != "own_receipts"}
    assert ledger.spend(published, source="praxis-gemini", daily_usd=100.0, now=now)["allowed"] is True
