"""Every decision that Praxis has recorded, one JSON object an issue, for a reader that replays them and has
no way to the database."""
import json
from collections.abc import Callable
from datetime import date, datetime
from typing import Any

from praxis.ledger import Ledger, code

ROWS = "SELECT repo,issue,to_jsonb(since) AS since,pull,history FROM praxis.issue_ledger ORDER BY repo,issue"
#: The codes and answers that a step's evidence may hold.
FOUND = ("verdict", "family", "passed", "gate_reason_code", "gate_refusal")
_WRITTEN: list[date] = []


def decision(step: dict[str, Any]) -> dict[str, object]:
    """Pure. Fields by name, and only codes, times and yes or no: a reason in words can quote a branch, which
    is named after the claim's token, and evidence holds receipts. What is added to a step later stays out."""
    evidence: dict[str, object] = step.get("evidence") or {}
    # An entry is not always a stage: a host's qualification report is an `event`.
    found: dict[str, object] = {key: step.get(key) for key in ("stage", "event", "at", "reason_code")}
    if found["stage"] == "needs_fix" and not found["reason_code"]:
        found["reason_code"] = code(str(step.get("reason") or ""))
    found |= {key: evidence.get(key) for key in FOUND}
    return {key: value for key, value in found.items() if isinstance(value, str | int)}


def publish(ledger: Ledger, url: str, write: Callable[[str, bytes], None], now: datetime) -> None:
    """Replace the file at `url` once a sweep day, and once more after a restart."""
    day = ledger.calendar.day(now)
    if day in _WRITTEN:
        return
    lines = [json.dumps({**row, "history": [decision(step) for step in row["history"]]})
             for row in ledger.execute(ROWS)]
    write(url, "".join(line + "\n" for line in lines).encode())
    _WRITTEN[:] = [day]
