from test_runner_ledger import issue, ledger  # noqa: F401

from praxis import telemetry


def test_spooled_failed_call_and_run_are_queryable_without_content(ledger, tmp_path):  # noqa: F811
    ledger.admit(issue())
    claim = ledger.claim(60, lane="claude-api")
    event = {"call_id": "a" * 32, "run_id": claim.token, "source": "praxis-claude-api",
             "family": "anthropic", "step": "draft", "model": "test-model",
             "started_at": "2026-01-01T00:00:00+00:00", "status": "started"}
    spool = telemetry.Spool(tmp_path)
    spool.emit(event)
    telemetry.drain(ledger, tmp_path, claim.token)
    rows = ledger._execute("SELECT * FROM nousergon.llm_trace_v1")
    assert len(rows) == 1 and rows[0]["status"] == "started"
    assert rows[0]["record"]["error"]["type"] == "IncompleteCall"
    assert rows[0]["record"]["krepis"]["callsite_id"] == "praxis-claude-api"
    ledger.record_run(claim, lane="claude-api", step="draft")
    ledger.record_run(claim, lane="claude-api", step="needs_fix", reason="draft timed out", terminal=True)
    row = ledger._execute("SELECT * FROM praxis.runs")[0]
    assert row["source"] == "praxis-claude-api" and row["call_count"] == 1
    assert row["outcome"] == "needs_fix" and row["ended_at"] is not None


def test_successful_calls_are_deduplicated_and_usage_is_preserved(ledger, tmp_path):  # noqa: F811
    from datetime import UTC, datetime
    event = {"call_id": "b" * 32, "run_id": "run", "source": "praxis-claude-api",
             "family": "anthropic", "step": "draft", "model": "test-model",
             "started_at": datetime.now(UTC).isoformat(), "status": "success", "cost_usd": 0.003,
             "usage": {"input_tokens": 21, "output_tokens": 7, "cache_read_input_tokens": 2}}
    for _ in range(2):
        telemetry.Spool(tmp_path).emit(event)
        telemetry.drain(ledger, tmp_path, "run")
    row = ledger._execute("SELECT * FROM nousergon.llm_trace_v1")[0]
    assert row["tokens_in"] == 21 and row["tokens_out"] == 7 and row["tokens_cached"] == 2
    assert row["record"]["schema_version"] == "llm_trace.v1"
    assert row["record"]["gen_ai"]["response.model"] == "test-model"
    assert ledger._execute("SELECT count(*) AS n FROM nousergon.llm_trace_v1")[0]["n"] == 1


def test_drain_cannot_delete_concurrent_terminal_receipt(ledger, tmp_path, monkeypatch):  # noqa: F811
    from threading import Event, Thread
    entered, release = Event(), Event()
    event = {"call_id": "c" * 32, "run_id": "run", "source": "praxis-claude-api",
             "family": "anthropic", "step": "draft", "model": "test-model",
             "started_at": "2026-01-01T00:00:00+00:00", "status": "started"}
    spool = telemetry.Spool(tmp_path)
    spool.emit(event)
    original = telemetry.record_call
    def slow_record(store, row):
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
    assert ledger._execute("SELECT status FROM nousergon.llm_trace_v1")[0]["status"] == "success"
