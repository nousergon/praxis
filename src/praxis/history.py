"""The ledger's rows with their whole history, one JSON object a line, for a reader that replays every
decision Praxis has recorded and has no way to the database."""
import json
from collections.abc import Callable
from datetime import date, datetime

from praxis.ledger import Ledger

#: A row without what says nothing about a decision: its call receipts and its lease. A step's `run` is the
#: claim's token too.
ROWS = """SELECT to_jsonb(l) - ARRAY['receipt','claim_token','holder','lease_until'] AS item
    FROM praxis.issue_ledger l ORDER BY repo,issue"""
_WRITTEN: list[date] = []


def publish(ledger: Ledger, url: str, write: Callable[[str, bytes], None], now: datetime) -> None:
    """Replace the file at `url` once a sweep day, and once more after a restart."""
    day = ledger.calendar.day(now)
    if day in _WRITTEN:
        return
    items = [row["item"] for row in ledger.execute(ROWS)]
    for item in items:
        item["history"] = [{key: value for key, value in step.items() if key != "run"} for step in item["history"]]
    lines = [json.dumps(item, ensure_ascii=False) for item in items]
    write(url, "".join(line + "\n" for line in lines).encode())
    _WRITTEN[:] = [day]
