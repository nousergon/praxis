"""An idle pass with ready rows names why it could claim none of them (2026-12-26: 33 rows sat ready
while every lane logged only `idle` for hours, and no one could tell why without the database)."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from test_drafting_chain import lane
from test_runner_ledger import CHECKS_FAILURE, issue, later, requeue
from test_runner_ledger import ledger as ledger

from praxis import issue_spec
from praxis.ledger import Ledger
from praxis.metrics import QUERIES, UNCLAIMABLE_WINDOW, unclaimable_note


def accounts(err: str) -> list[dict[str, Any]]:
    """The idle passes' unclaimable lines on stderr, decoded."""
    lines = [json.loads(line) for line in err.splitlines() if line.startswith("{")]
    return [json.loads(line["outcome"]) for line in lines if line.get("step") == "unclaimable"]


def failed_by(ledger: Ledger, name: str, number: int) -> None:
    """Item `number` drafted by lane `name`, failed on counted checks, and requeued to ready."""
    claim = ledger.claim(60, lane=name)
    assert claim is not None and claim.issue == number
    ledger.advance(claim, "needs_fix", reason=CHECKS_FAILURE)
    assert requeue(ledger, [("example/project", number)], reason="requeued", before=later()) == 1


def test_an_idle_pass_with_ready_rows_names_why_each_is_unclaimable(
    ledger: Ledger, capsys: pytest.CaptureFixture[str],
) -> None:
    """The cheap lane declines a red-line item, and leaves the item it failed itself to another drafter."""
    ledger.admit(issue(1))
    failed_by(ledger, "cheap", 1)
    ledger.admit(issue(2, complexity="mid", marks=(issue_spec.RED_LINE_MARK,)))
    assert lane(ledger, "cheap").pick() == "idle"
    assert accounts(capsys.readouterr().err) == [
        {"cheap": {"lane_declines": 1, "waits_for_other_drafter": 1}}]


def test_an_idle_later_lane_names_the_lane_ahead_that_may_draft(
    ledger: Ledger, capsys: pytest.CaptureFixture[str],
) -> None:
    ledger.admit(issue(1))
    assert lane(ledger, "codex").pick() == "idle"
    assert accounts(capsys.readouterr().err) == [{"codex": {"lane_ahead_may_draft": 1}}]


def test_an_idle_pass_names_a_ready_row_whose_files_are_in_flight(
    ledger: Ledger, capsys: pytest.CaptureFixture[str],
) -> None:
    ledger.admit(issue(1, files=["src/a.py"]))
    ledger.admit(issue(2, files=["src/a.py"]))
    assert ledger.claim(60, lane="cheap") is not None
    assert lane(ledger, "cheap").pick() == "idle"
    assert accounts(capsys.readouterr().err) == [{"cheap": {"files_in_flight": 1}}]


def test_an_unchanged_idle_account_is_logged_once_and_explains_the_stall(
    ledger: Ledger, capsys: pytest.CaptureFixture[str],
) -> None:
    """Every idle tick wakes each slot: the account is logged only when its counts change, and the
    stall page names each lane's top reason from the latest one kept."""
    ledger.admit(issue(1))
    for _ in range(2):
        assert lane(ledger, "codex").pick() == "idle"
    assert accounts(capsys.readouterr().err) == [{"codex": {"lane_ahead_may_draft": 1}}]
    kept = ledger.execute(QUERIES["unclaimable"], (datetime.now(UTC) - UNCLAIMABLE_WINDOW,))
    assert unclaimable_note(kept) == ("Top unclaimable reason by lane's last idle pass: "
                                      "codex: lane_ahead_may_draft (1).")


def test_a_pass_that_claims_logs_no_unclaimable_account_and_drops_the_kept_one(
    ledger: Ledger, capsys: pytest.CaptureFixture[str],
) -> None:
    """The lane that kept an idle account claims on its next pass: no line, and its account is gone."""
    ledger.admit(issue(1, files=["src/a.py"]))
    ledger.admit(issue(2, files=["src/a.py"]))
    first = ledger.claim(60, lane="cheap")
    assert first is not None and first.issue == 1
    assert lane(ledger, "cheap").pick() == "idle"
    assert accounts(capsys.readouterr().err) == [{"cheap": {"files_in_flight": 1}}]
    ledger.advance(first, "needs_fix", reason=CHECKS_FAILURE)
    assert not isinstance(lane(ledger, "cheap").pick(), str)
    assert accounts(capsys.readouterr().err) == []
    kept = ledger.execute(QUERIES["unclaimable"], (datetime.now(UTC) - UNCLAIMABLE_WINDOW,))
    assert [row["name"] for row in kept] == []
