"""A retried item goes back to its last drafter when no other lane that may draft it has a free slot
(2026-12-26: with the chain cheap (3 slots), claude (1 slot) and codex off by date, five retries
queued behind claude's one slot, busy for 34 minutes on one draft, while cheap's three slots idled)."""
from __future__ import annotations

from typing import Any

import pytest
from test_drafting_chain import MODELS, ORDER, REVIEWERS
from test_runner import Adapters
from test_runner_ledger import CHECKS_FAILURE, READY, issue, later, requeue
from test_runner_ledger import ledger as ledger

from praxis.ledger import Ledger
from praxis.run import Runner, drafting_rows

#: Tonight's order: codex, in the standing order, is off by date.
TONIGHT = ["cheap", "claude"]
ITEM = ("example/project", 1)


def cheap(ledger: Ledger, slots: dict[str, int] | None) -> Runner:
    """A cheap-lane worker under tonight's order and the given slots."""
    return Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, drafters=["cheap"],
                  reviewers=REVIEWERS, configured=ORDER, drafting=TONIGHT, draft_slots=slots or {},
                  admission=READY)


def failed_on_cheap(ledger: Ledger) -> None:
    """Item 1 drafted by cheap, failed on counted checks once, and requeued to ready."""
    ledger.admit(issue(1))
    claim = ledger.claim(60, lane="cheap")
    assert claim is not None and claim.issue == 1 and not claim.last_drafter_retry
    ledger.advance(claim, "needs_fix", reason=CHECKS_FAILURE)
    assert requeue(ledger, [ITEM], reason="requeued", before=later()) == 1


def claude_busy(ledger: Ledger) -> None:
    """Claude holds a live claim on item 2: one claim it drafts."""
    ledger.admit(issue(2))
    held = ledger.claim(60, lane="claude", item="example/project#2")
    assert held is not None and held.issue == 2


def selection(ledger: Ledger) -> dict[str, Any]:
    rows = ledger.execute(
        "SELECT budget_metrics->'selection' s FROM praxis.sweep_day ORDER BY day DESC LIMIT 1")
    return rows[0]["s"]


def test_a_retried_row_goes_back_to_its_last_drafter_when_no_other_drafter_is_free(ledger: Ledger) -> None:
    failed_on_cheap(ledger)
    claude_busy(ledger)
    picked = cheap(ledger, {"cheap": 3, "claude": 1}).pick()
    assert not isinstance(picked, str)
    claim = picked[0]
    assert (claim.issue, claim.failures, claim.last_drafter_retry) == (1, (CHECKS_FAILURE,), True)
    assert ledger.get(*ITEM)["history"][-1]["last_drafter_retry"] is True
    assert selection(ledger)["last_drafter_retry"] is True
    assert ledger.daily(ledger.calendar.day(later()))["last_drafter_retries"] == 1


@pytest.mark.parametrize("slots", [
    {"cheap": 3, "claude": 1},  # claude holds nothing: its one slot is free
    {"cheap": 3, "claude": 2},  # claude holds one claim of two slots
    None,  # no slots configured: unknown, so claude counts as free
], ids=["other_drafter_idle", "other_drafter_has_a_second_slot", "slots_unknown"])
def test_a_retried_row_waits_while_another_eligible_drafter_has_a_free_slot(
    ledger: Ledger, slots: dict[str, int] | None,
) -> None:
    failed_on_cheap(ledger)
    if slots is not None and slots["claude"] == 2:
        claude_busy(ledger)
    assert cheap(ledger, slots).pick() == "idle"
    assert ledger.get(*ITEM)["stage"] == "ready"


def test_a_lane_off_by_date_does_not_hold_the_retry_but_one_on_tonight_with_a_free_slot_does(
    ledger: Ledger,
) -> None:
    """Codex, in the standing order but off tonight, may draft the item yet takes nothing now."""
    failed_on_cheap(ledger)
    claude_busy(ledger)
    on_tonight = Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, drafters=["cheap"],
                        reviewers=REVIEWERS, configured=ORDER, drafting=ORDER,
                        draft_slots={"cheap": 3, "codex": 1, "claude": 1}, admission=READY)
    assert on_tonight.pick() == "idle"
    picked = cheap(ledger, {"cheap": 3, "codex": 1, "claude": 1}).pick()
    assert not isinstance(picked, str) and picked[0].last_drafter_retry


def test_the_idle_account_names_waits_for_other_drafter_only_while_the_claim_would_wait(
    ledger: Ledger,
) -> None:
    """One fragment (`MAY_RETRY`) drives the claim and the idle account, so they never disagree."""
    failed_on_cheap(ledger)
    run = cheap(ledger, {"cheap": 3, "claude": 1})

    def why() -> dict[str, int]:
        return ledger.unclaimable_reasons(
            lane="cheap", rows=drafting_rows(MODELS, ["cheap"], REVIEWERS), others=run.alternates("cheap"),
            retry_own=True, slots=run.lane_slots())

    assert why() == {"waits_for_other_drafter": 1}
    claude_busy(ledger)
    assert why() == {"claimable": 1}


def test_a_last_drafter_retry_never_exceeds_the_attempt_budget(ledger: Ledger) -> None:
    failed_on_cheap(ledger)
    claude_busy(ledger)
    run = cheap(ledger, {"cheap": 3, "claude": 1})
    picked = run.pick()
    assert not isinstance(picked, str) and picked[0].last_drafter_retry
    ledger.advance(picked[0], "needs_fix", reason=CHECKS_FAILURE)
    assert requeue(ledger, [ITEM], reason="again", before=later()) == 0
    row = ledger.get(*ITEM)
    assert (row["stage"], row["reason"].split(":")[0]) == ("needs_fix", "to_agent")
    assert run.pick() == "idle"
    assert [h.get("last_drafter_retry", False) for h in row["history"] if h.get("stage") == "claimed"] == [
        False, True]


def test_invalid_lane_slots_are_refused(ledger: Ledger) -> None:
    with pytest.raises(ValueError, match="invalid lane slots"):
        ledger.claim(60, lane="cheap", slots={"claude": -1})
