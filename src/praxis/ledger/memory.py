"""An in-memory issue ledger with the lease rule, for tests and dry runs.

``MemoryBook`` has the calls of ``lease.Book``. Its claim decides with ``lease.claimable``, the
predicate the test suite pins against ``lease.CLAIM`` on a real Postgres, so a lane tested against
it exercises the same rule. With ``auto`` every key it has not seen reads as a fresh row the sweep
owns, in ``auto_stage`` (``ready`` by default).
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime

from praxis.ledger import lease
from praxis.ledger.lease import Key, Lease, State


class MemoryBook:
    def __init__(self, rows: Iterable[State] = (), *, auto: bool = True, now: datetime | None = None,
                 auto_stage: str = "ready") -> None:
        self.table: dict[Key, State] = {(r.repo, r.issue): r for r in rows}
        self.auto = auto
        self.auto_stage = auto_stage
        self.now = now
        self.claims: list[tuple[str, Key]] = []
        self.renewals: list[tuple[str, Key]] = []
        self.releases: list[tuple[str, Key, str, str, str, bool]] = []

    def _clock(self, now: datetime | None) -> datetime:
        return now or self.now or datetime.now(UTC)

    @staticmethod
    def ready(repo: str, issue: int, **kw: object) -> State:
        """A free row the sweep owns, ``ready`` at attempt 1, with ``kw`` overriding any column."""
        base: dict[str, object] = {"stage": "ready", "lane": "", "owner": "sweep", "holder": "",
                                   "lease_until": None, "attempt": 1, "reason": "prepared"}
        return State(repo, issue, **{**base, **kw})  # type: ignore[arg-type]

    def _row(self, key: Key) -> State | None:
        if key not in self.table and self.auto:
            self.table[key] = self.ready(*key, stage=self.auto_stage)
        return self.table.get(key)

    def rows(self, keys: Iterable[Key]) -> dict[Key, State]:
        return {k: r for k in set(keys) if (r := self._row(k)) is not None}

    def held_by(self, lane: str, now: datetime | None = None) -> dict[Key, State]:
        at = self._clock(now)
        return {k: r for k, r in self.table.items() if lease.live_holder(r, at) == lane}

    def claim(self, lane: str, key: Key, *, stages: Iterable[str], rung: Iterable[str] | None = None,
              max_attempt: int | None = None, now: datetime | None = None,
              into: str = "building") -> Lease | None:
        at = self._clock(now)
        row = self._row(key)
        if row is None or not lease.claimable(row, lane, stages=stages, rung=rung, max_attempt=max_attempt,
                                              now=at):
            return None
        expired = bool(row.holder)
        until = at + lease.limit_for(into)
        self.table[key] = replace(row, stage=into, holder=lane, lane=lane, lease_until=until,
                                  attempt=row.attempt + (1 if expired else 0),
                                  reason=lease.LEASE_EXPIRED if expired else lease.CLAIMED)
        self.claims.append((lane, key))
        r = self.table[key]
        return Lease(r.repo, r.issue, r.stage, r.holder, until, r.attempt, r.reason)

    def renew(self, lane: str, key: Key, now: datetime | None = None,
              stage: str = "building") -> datetime | None:
        at = self._clock(now)
        row = self.table.get(key)
        if row is None or lease.live_holder(row, at) != lane:
            return None
        self.table[key] = replace(row, lease_until=at + lease.limit_for(stage))
        self.renewals.append((lane, key))
        return self.table[key].lease_until

    def release(self, lane: str, key: Key, *, outcome: str, reason: str, into: str, tried: bool = False,
                now: datetime | None = None) -> bool:
        row = self.table.get(key)
        if row is None or row.holder != lane:
            return False
        self.table[key] = replace(row, stage=into, holder="", lease_until=None,
                                  reason=f"{outcome}: {reason}"[:300],
                                  attempt=row.attempt + (1 if tried else 0))
        self.releases.append((lane, key, outcome, reason, into, tried))
        return True
