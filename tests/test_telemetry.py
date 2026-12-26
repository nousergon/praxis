from pathlib import Path
from typing import Any

import pytest
from test_runner_ledger import issue
from test_runner_ledger import ledger as ledger

from praxis import telemetry
from praxis.ledger import Ledger

__all__ = ["ledger"]


@pytest.mark.parametrize("granularity", ["physical-request", "cli-session"])
@pytest.mark.parametrize(("status", "usage", "attempts"), [
    ("success", {}, 1),
    ("failed", {"input_tokens": 0}, 1),
    ("failed", {}, 0),
    ("started", {}, 1),
])
def test_unanswered_failed_calls_are_not_counted_as_answered_attempts(
    ledger: Ledger, granularity: str, status: str, usage: dict[str, int], attempts: int,
) -> None:
    event: dict[str, Any] = {
        "call_id": "d" * 32, "run_id": "run", "source": "praxis-claude-api",
        "family": "anthropic", "started_at": "2026-01-01T00:00:00+00:00",
        "status": status, "usage": usage, "granularity": granularity,
    }
    telemetry.record_call(ledger, event)
    row = ledger.execute("SELECT * FROM nousergon.llm_trace_v1")[0]
    assert row["record"]["krepis"]["usage"]["attempts"] == (
        None if granularity == "cli-session" else attempts
    )


def test_spooled_failed_call_and_run_are_queryable_without_content(
    ledger: Ledger, tmp_path: Path,
) -> None:
    ledger.admit(issue())
    claim = ledger.claim(60, lane="claude-api")
    assert claim is not None
    event: dict[str, Any] = {
        "call_id": "a" * 32, "run_id": claim.token, "source": "praxis-claude-api",
        "family": "anthropic", "step": "draft", "model": "test-model",
        "started_at": "2026-01-01T00:00:00+00:00", "status": "started",
    }
    spool = telemetry.Spool(tmp_path)
    spool.emit(event)
    telemetry.drain(ledger, tmp_path, claim.token)
    rows = ledger.execute("SELECT * FROM nousergon.llm_trace_v1")
    assert len(rows) == 1 and rows[0]["status"] == "started"
    assert rows[0]["record"]["error"]["type"] == "IncompleteCall"
    assert rows[0]["record"]["krepis"]["callsite_id"] == "praxis-claude-api"
    ledger.record_run(claim, lane="claude-api", step="draft")
    ledger.record_run(claim, lane="claude-api", step="needs_fix", reason="draft timed out", terminal=True)
    row = ledger.execute("SELECT * FROM praxis.runs")[0]
    assert row["source"] == "praxis-claude-api" and row["call_count"] == 1
    assert row["outcome"] == "needs_fix" and row["ended_at"] is not None


def test_successful_calls_are_deduplicated_and_usage_is_preserved(
    ledger: Ledger, tmp_path: Path,
) -> None:
    from datetime import UTC, datetime
    event: dict[str, Any] = {
        "call_id": "b" * 32, "run_id": "run", "source": "praxis-claude-api",
        "family": "anthropic", "step": "draft", "model": "test-model",
        "started_at": datetime.now(UTC).isoformat(), "status": "success", "cost_usd": 0.003,
        "usage": {"input_tokens": 21, "output_tokens": 7, "cache_read_input_tokens": 2},
    }
    for _ in range(2):
        telemetry.Spool(tmp_path).emit(event)
        telemetry.drain(ledger, tmp_path, "run")
    row = ledger.execute("SELECT * FROM nousergon.llm_trace_v1")[0]
    assert row["tokens_in"] == 21 and row["tokens_out"] == 7 and row["tokens_cached"] == 2
    assert row["record"]["schema_version"] == "llm_trace.v1"
    assert row["record"]["gen_ai"]["response.model"] == "test-model"
    assert ledger.execute("SELECT count(*) AS n FROM nousergon.llm_trace_v1")[0]["n"] == 1


def test_drain_cannot_delete_concurrent_terminal_receipt(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from threading import Event, Thread
    entered, release = Event(), Event()
    event: dict[str, Any] = {
        "call_id": "c" * 32, "run_id": "run", "source": "praxis-claude-api",
        "family": "anthropic", "step": "draft", "model": "test-model",
        "started_at": "2026-01-01T00:00:00+00:00", "status": "started",
    }
    spool = telemetry.Spool(tmp_path)
    spool.emit(event)
    original = telemetry.record_call

    def slow_record(store: Ledger, row: dict[str, Any]) -> None:
        entered.set()
        assert release.wait(5)
        original(store, row)

    monkeypatch.setattr(telemetry, "record_call", slow_record)
    drainer = Thread(target=telemetry.drain, args=(ledger, tmp_path, "run"))
    drainer.start()
    assert entered.wait(5)
    writer = Thread(target=spool.emit, args=({**event, "status": "success"},))
    writer.start()
    writer.join(0.1)
    release.set()
    drainer.join(5)
    writer.join(5)
    telemetry.drain(ledger, tmp_path, "run")
    assert ledger.execute("SELECT status FROM nousergon.llm_trace_v1")[0]["status"] == "success"


def test_a_run_row_measures_its_draft_turns_output_and_thinking_tokens_and_largest_request(
    ledger: Ledger, tmp_path: Path,
) -> None:
    # The turn and output caps were removed, so each draft's turns and tokens are measured instead.
    ledger.admit(issue())
    claim = ledger.claim(60, lane="claude-api")
    assert claim is not None
    # Of the output, a thinking model's reasoning tokens: summed where the provider says, else unknown.
    calls = [("draft", 100, 7, 900, 0.01, None), ("draft", 50, 30, 1000, 0.02, 20),
             ("review", 400, 5, 0, 0.03, 4)]
    for n, (step, tokens_in, tokens_out, cached, usd, thought) in enumerate(calls):
        telemetry.Spool(tmp_path).emit({
            "call_id": f"{n:032x}", "run_id": claim.token, "source": "praxis-claude-api",
            "family": "anthropic", "step": step, "model": "m", "status": "success", "cost_usd": usd,
            "started_at": "2026-01-01T00:00:00+00:00",
            "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out,
                      "cache_read_input_tokens": cached,
                      **({"reasoning_output_tokens": thought} if thought else {})}})
    telemetry.drain(ledger, tmp_path, claim.token)
    ledger.record_run(claim, lane="claude-api", step="draft", family="anthropic")
    row = ledger.execute("SELECT * FROM praxis.runs")[0]
    assert (row["turns"], row["tokens_out"], row["max_turn_tokens_out"]) == (2, 37, 30)
    assert row["reasoning_tokens_out"] == 20
    assert row["max_request_tokens"] == 1050 and row["family"] == "anthropic"
    assert abs(row["cost_usd"] - 0.06) < 1e-9 and row["call_count"] == 3
    ledger.record_run(claim, lane="claude-api", step="landed", terminal=True)
    assert ledger.execute("SELECT family FROM praxis.runs")[0]["family"] == "anthropic"
