"""Durable, content-free call receipts using the existing run and trace tables."""
from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from nousergon_lib.agent_heartbeat import log
from psycopg2.extras import Json

from praxis.process import locked

if TYPE_CHECKING:
    from praxis.ledger import Ledger

# Existing table contracts; no new metric store or alternate producer schema. `end_published_at`:
# when the run's ending record was written (`ledger.Ledger.publish_ends`); any write that ends the
# run again or changes its outcome clears it (`run_end_republish`), so the new ending is published.
SCHEMA = """
CREATE SCHEMA IF NOT EXISTS nousergon;
CREATE TABLE IF NOT EXISTS nousergon.llm_trace_v1 (
 call_id text PRIMARY KEY, trace_id text NOT NULL, span_id text NOT NULL, started_at timestamptz NOT NULL,
 duration_ms double precision, callsite text, lane text, family text, provider text,
 request_model text, response_model text, status text, error_type text, tokens_in bigint, tokens_out bigint,
 tokens_cached bigint, cost_usd_estimate double precision, input_sha256 text, output_sha256 text,
 run_id text, record jsonb NOT NULL, inserted_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS praxis.runs (
 run_id text PRIMARY KEY, key text NOT NULL, kind text NOT NULL, name text NOT NULL,
 lane text NOT NULL DEFAULT '', repo text NOT NULL DEFAULT '', issue integer,
 doing text NOT NULL DEFAULT '', started_at timestamptz, last_seen timestamptz NOT NULL,
 state_changed_at timestamptz, ended_at timestamptz, outcome text, reason text NOT NULL DEFAULT '',
 turns integer, cost_usd double precision, call_count integer, source text NOT NULL,
 updated_at timestamptz NOT NULL);
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS reviewer text NOT NULL DEFAULT '';
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS family text NOT NULL DEFAULT '';
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS tokens_out bigint;
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS max_turn_tokens_out bigint;
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS reasoning_tokens_out bigint;
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS max_request_tokens bigint;
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS policy_rule text;
ALTER TABLE praxis.runs ADD COLUMN IF NOT EXISTS policy_sha text;
DO $$ BEGIN
 IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema='praxis'
                AND table_name='runs' AND column_name='end_published_at') THEN
  -- Metadata only, no rewrite: every run already there reads as published at -infinity.
  ALTER TABLE praxis.runs ADD COLUMN end_published_at timestamptz DEFAULT '-infinity';
  ALTER TABLE praxis.runs ALTER COLUMN end_published_at DROP DEFAULT;
 END IF;
END $$;
UPDATE praxis.runs SET end_published_at=NULL
 WHERE end_published_at='-infinity' AND ended_at>now()-interval '2 days';
CREATE INDEX IF NOT EXISTS runs_end_unpublished ON praxis.runs (ended_at)
 WHERE ended_at IS NOT NULL AND end_published_at IS NULL;
CREATE OR REPLACE FUNCTION praxis.run_end_republish() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 IF NEW.outcome IS DISTINCT FROM OLD.outcome OR NEW.ended_at IS DISTINCT FROM OLD.ended_at THEN
  NEW.end_published_at := NULL;
 END IF;
 RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER run_end_republish BEFORE UPDATE ON praxis.runs
 FOR EACH ROW EXECUTE FUNCTION praxis.run_end_republish();
CREATE TABLE IF NOT EXISTS praxis.model_policy (
 policy_sha text NOT NULL, model text NOT NULL, complexity text NOT NULL, visibility text NOT NULL,
 may_draft boolean NOT NULL, review text NOT NULL CHECK (review IN ('required','tests_alone')),
 reviewers text[] NOT NULL, ruling text, ruled_at timestamptz, validator_flag text,
 written_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY(policy_sha,model,complexity,visibility));
"""


@contextmanager
def receipt(emit: Callable[[dict[str, Any]], None],
            **fields: object) -> Generator[dict[str, Any], None, None]:
    """One call's receipt: emitted durably before the call, then again with its outcome and duration.
    The caller marks success and adds usage and cost to the yielded event."""
    event = {"call_id": uuid4().hex, **fields, "started_at": datetime.now(UTC).isoformat(),
             "status": "started"}
    emit(event.copy())
    started = time.monotonic()
    try:
        yield event
    except BaseException as exc:
        event.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        event["duration_ms"] = (time.monotonic() - started) * 1000
        emit(event)


class Spool:
    def __init__(self, root: Path) -> None:
        self.root = root

    def emit(self, event: dict[str, Any]) -> None:
        identity = event["call_id"]
        if not isinstance(identity, str) or not re.fullmatch(r"[a-f0-9]{32}", identity):
            raise ValueError("invalid call identity")
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / (identity + ".json")
        pending = path.with_suffix(".next")
        with locked(self.root / ".lock"):
            with pending.open("w") as stream:
                json.dump(event, stream)
                stream.flush()
                os.fsync(stream.fileno())
            pending.replace(path)
        log(event["run_id"], event["step"], event["status"], event["source"])


def record_call(ledger: Ledger, event: dict[str, Any]) -> None:
    usage = event.get("usage", {})
    error = event.get("error_type") or ("IncompleteCall" if event["status"] == "started" else None)
    model = event.get("model")
    served = model if event["status"] == "success" else None
    row = {"schema_version": "llm_trace.v1", "trace_id": event["run_id"], "span_id": event["call_id"],
           "started_at": event["started_at"], "duration_ms": event.get("duration_ms"),
           "source": event["source"],
           "gen_ai": {"request.model": model, "response.model": served,
                      "usage.input_tokens": usage.get("input_tokens"),
                      "usage.output_tokens": usage.get("output_tokens"),
                      "usage.reasoning.output_tokens": usage.get("reasoning_output_tokens"),
                      "usage.cache_read.input_tokens": usage.get("cache_read_input_tokens")},
           "krepis": {"call_id": event["call_id"], "run_id": event["run_id"],
                      "callsite_id": event["source"], "source": event["source"],
                      "lane": event["source"], "family": event["family"], "status": event["status"],
                      # Answered attempts; an unfinished call remains conservatively counted.
                      "usage": {"attempts": None if event.get("granularity") == "cli-session"
                                else int(event["status"] != "failed" or bool(usage))},
                      "granularity": event.get("granularity", "physical-request"),
                      "step": event.get("step"), "turns": event.get("turns"),
                      "max_turn_output_tokens": event.get("max_turn_output_tokens"),
                      "route": {"fallback_used": False,
                                # Connections the route refused and were retried (`credit.read`).
                                "refused_retries": event.get("route_retries", 0)},
                      "cost": {"usd_estimate": event.get("cost_usd"),
                               "basis": "custodial policy times reported usage",
                               # The request's admitted bound, written before the call: what an
                               # unpriced call costs at most (`Ledger.spend` counts it so).
                               "bound_usd": event.get("bound_usd")}}}
    if error:
        row["error"] = {"type": error}
    ledger.execute("""INSERT INTO nousergon.llm_trace_v1
        (call_id,trace_id,span_id,started_at,duration_ms,callsite,lane,family,provider,request_model,
         response_model,status,error_type,tokens_in,tokens_out,tokens_cached,cost_usd_estimate,run_id,record)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT(call_id) DO UPDATE SET duration_ms=EXCLUDED.duration_ms,
         response_model=EXCLUDED.response_model,status=EXCLUDED.status,error_type=EXCLUDED.error_type,
         tokens_in=EXCLUDED.tokens_in,tokens_out=EXCLUDED.tokens_out,tokens_cached=EXCLUDED.tokens_cached,
         cost_usd_estimate=EXCLUDED.cost_usd_estimate,record=EXCLUDED.record
        WHERE nousergon.llm_trace_v1.status='started'""",
        (event["call_id"], event["run_id"], event["call_id"], event["started_at"], event.get("duration_ms"),
         event["source"], event["source"], event["family"], event.get("provider", event["family"]),
         model, served, event["status"], error,
         usage.get("input_tokens"), usage.get("output_tokens"), usage.get("cache_read_input_tokens"),
         event.get("cost_usd"), event["run_id"], Json(row)))


def drain(ledger: Ledger, root: Path, run_id: str | None = None) -> None:
    """Delete a spool copy only after its database transaction has committed."""
    root.mkdir(parents=True, exist_ok=True)
    with locked(root / ".lock"):
        for path in sorted(root.glob("*.json")):
            event = json.loads(path.read_text())
            if run_id is not None and event["run_id"] != run_id:
                continue
            record_call(ledger, event)
            path.unlink()
