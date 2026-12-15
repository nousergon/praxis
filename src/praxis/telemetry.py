"""Durable, content-free call receipts and structured JSON log lines, using stdlib only."""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from praxis.process import locked

if TYPE_CHECKING:
    from praxis.ledger import Ledger

LOGGER = logging.getLogger("praxis.heartbeat")
_attached_handler: logging.Handler | None = None


def configure_logging(config: Mapping[str, object] | str | None = None) -> None:
    """Attach the one configured handler to the heartbeat logger.

    A dict may name a file handler with `log_file` (or `file`); the older operator
    `heartbeat.destination` file URL is accepted too, writing a JSON-lines file. With no
    target, structured lines go to stderr. The operator can attach any other stdlib handler
    to `praxis.heartbeat` in its own process.
    """
    global _attached_handler
    if _attached_handler is not None:
        LOGGER.removeHandler(_attached_handler)
        _attached_handler.close()
        _attached_handler = None
    target: str | None = None
    if isinstance(config, Mapping):
        raw = config.get("log_file") or config.get("file")
        if isinstance(raw, str) and raw:
            target = raw
        else:
            destination = config.get("destination")
            if isinstance(destination, str) and destination:
                target = destination
    elif isinstance(config, str) and config:
        target = config
    if target and target.startswith("file://"):
        raw_path = target[len("file://"):]
        target = raw_path + ("praxis-heartbeat.jsonl" if raw_path.endswith("/") else "")
    handler: logging.Handler
    if target and not target.startswith(("s3://", "http://", "https://")):
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path)
    else:
        handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    _attached_handler = handler


def log_event(event: str, **fields: object) -> None:
    """One structured JSON log line for a key step; content-free by construction."""
    payload: dict[str, object] = {
        "schema_version": 1,
        "event": event,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        **fields,
    }
    LOGGER.info(json.dumps(payload, sort_keys=True, separators=(",", ":")))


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
        log_event("call", run_id=event["run_id"], step=event["step"],
                  status=event["status"], source=event["source"])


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
                      "usage.cache_read.input_tokens": usage.get("cache_read_input_tokens")},
           "krepis": {"call_id": event["call_id"], "run_id": event["run_id"],
                      "callsite_id": event["source"], "source": event["source"],
                      "lane": event["source"], "family": event["family"], "status": event["status"],
                      "usage": {"attempts": None if event.get("granularity") == "cli-session" else 1},
                      "granularity": event.get("granularity", "physical-request"),
                      "step": event.get("step"), "turns": event.get("turns"),
                      "max_turn_output_tokens": event.get("max_turn_output_tokens"),
                      "route": {"fallback_used": False},
                      "cost": {"usd_estimate": event.get("cost_usd"),
                               "basis": "custodial policy times reported usage"}}}
    if error:
        row["error"] = {"type": error}
    ledger.store.record_trace({
        "call_id": event["call_id"], "trace_id": event["run_id"], "span_id": event["call_id"],
        "started_at": event["started_at"], "duration_ms": event.get("duration_ms"),
        "callsite": event["source"], "lane": event["source"], "family": event["family"],
        "provider": event["family"], "request_model": model, "response_model": served,
        "status": event["status"], "error_type": error,
        "tokens_in": usage.get("input_tokens"), "tokens_out": usage.get("output_tokens"),
        "tokens_cached": usage.get("cache_read_input_tokens"),
        "cost_usd_estimate": event.get("cost_usd"), "run_id": event["run_id"], "record": row,
    })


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
