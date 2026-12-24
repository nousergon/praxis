"""The ledger's rows with their whole history, one JSON object a line, for a reader that replays every
decision Praxis has recorded and has no way to the database."""
import json
from collections.abc import Callable
from datetime import date, datetime

from praxis.ledger import Ledger

#: What a decision was and what it was decided from, by name: evidence holds receipts, claim tokens and other
#: things of the machine, and a field added to it later stays out of the file until it is named here.
ROWS = """SELECT jsonb_build_object('repo',repo,'issue',issue,'stage',stage,'lane',lane,'reason',reason,
      'since',since,'done_at',done_at,'chain_error',chain_error,'pull',pull,'history',
      (SELECT coalesce(jsonb_agg(jsonb_strip_nulls(jsonb_build_object('stage',h->'stage','at',h->'at',
        'reason',h->'reason','reason_code',h->'reason_code','verdict',h->'evidence'->'verdict',
        'family',h->'evidence'->'family','passed',h->'evidence'->'passed',
        'gate_reason_code',h->'evidence'->'gate_reason_code','gate_refusal',h->'evidence'->'gate_refusal'))
        ORDER BY n),'[]'::jsonb) FROM jsonb_array_elements(history) WITH ORDINALITY steps(h,n))) AS item
    FROM praxis.issue_ledger ORDER BY repo,issue"""
_WRITTEN: list[date] = []


def publish(ledger: Ledger, url: str, write: Callable[[str, bytes], None], now: datetime) -> None:
    """Replace the file at `url` once a sweep day, and once more after a restart."""
    day = ledger.calendar.day(now)
    if day in _WRITTEN:
        return
    lines = [json.dumps(row["item"], ensure_ascii=False) for row in ledger.execute(ROWS)]
    write(url, "".join(line + "\n" for line in lines).encode())
    _WRITTEN[:] = [day]
