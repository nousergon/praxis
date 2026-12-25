"""One record per landing gate run: written to a spool folder, then stored in the ledger's database."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from nousergon_lib.agent_heartbeat import log
from psycopg2.extras import Json
from pydantic import BaseModel, ValidationError

from praxis.process import locked
from praxis.records import CLOSED

if TYPE_CHECKING:
    from praxis.ledger import Ledger

HarnessReason = Literal["missing_result", "invalid_result", "network_attempt"]


class Outcome(BaseModel):
    """The image's result, its identity, and the run's wall time."""

    model_config = CLOSED
    code: int
    result: dict[str, object]
    input_digest: str
    image_id: str
    seconds: float
    engine: str
    harness_reason: HarnessReason | None = None

    @property
    def verdict(self) -> Literal["green", "red", "no-verdict"]:
        if self.code == 0:
            return "green"
        return "red" if self.code == 1 else "no-verdict"


class RunRecord(BaseModel):
    """A run observation, including defaults for fields absent in older spool files."""

    model_config = CLOSED
    run_id: str
    observed_at: str
    repo: str
    commit_sha: str
    base_sha: str
    environment: str
    image_input_digest: str
    image_id: str
    engine: str
    verdict: Literal["green", "red", "no-verdict"]
    seconds: float
    failing: list[str]
    harness: str
    queue_seconds: float | None = None
    placement: str = ""
    tests_collected: int | None = None
    tests_passed: int | None = None
    covered_statements: int | None = None
    statements: int | None = None
    covered_branches: int | None = None
    branches: int | None = None


def row(
    outcome: Outcome,
    *,
    repo: str,
    sha: str,
    base: str,
    environment: str,
    observed_at: str | None = None,
    queue_seconds: float | None = None,
    placement: str = "",
    run_id: str | None = None,
) -> RunRecord:
    """Build the observation. The record destination owns its environment names."""
    result = outcome.result
    return RunRecord(
        run_id=run_id or uuid.uuid4().hex,
        observed_at=observed_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        repo=repo,
        commit_sha=sha,
        base_sha=base,
        environment=environment,
        image_input_digest=outcome.input_digest,
        image_id=outcome.image_id,
        engine=outcome.engine,
        verdict=outcome.verdict,
        seconds=outcome.seconds,
        failing=[str(item) for item in cast(list[object], result.get("failing") or [])],
        harness=str(result.get("harness") or ""),
        queue_seconds=queue_seconds,
        placement=placement,
        tests_collected=_count(result.get("tests_collected")),
        tests_passed=_count(result.get("tests_passed")),
        covered_statements=_count(result.get("covered_statements")),
        statements=_count(result.get("statements")),
        covered_branches=_count(result.get("covered_branches")),
        branches=_count(result.get("branches")),
    )


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def spool(record: RunRecord, directory: Path) -> Path:
    """Atomically publish a complete JSON file to the caller's spool directory, never over one
    already there: the first record of a run id wins, as in the store (`INSERT`), so a step that
    writes a killed gate's row after the gate wrote its own (`adapters.GitAdapters.killed_gate`)
    gets FileExistsError and the gate's row stands. `link(2)` is the no-clobber publish."""
    if re.fullmatch(r"[a-zA-Z0-9_-]+", record.run_id) is None:
        raise ValueError("run_id is not a spool filename")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{record.run_id}.json"
    body = json.dumps(record.model_dump(exclude_unset=True), sort_keys=True) + "\n"
    pending = directory / f".{record.run_id}-{uuid.uuid4().hex}.tmp"
    try:
        with pending.open("x") as stream:
            stream.write(body)
        os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)
    return path


#: The run record's store: the operator's existing `test_gate_runs` table, whose owner keeps its
#: schema. A row already stored (the same run id) is left as it is and counts as no insert.
_COLUMNS = ", ".join(RunRecord.model_fields)
_VALUES = ", ".join(["%s"] * len(RunRecord.model_fields))
INSERT = (f"INSERT INTO test_gate_runs ({_COLUMNS}) VALUES ({_VALUES}) "
          "ON CONFLICT (run_id) DO NOTHING RETURNING run_id")
#: The drain's lock file in the spool: one drainer at a time holds `flock(2)` on it for the whole
#: drain, and the kernel releases it when that process ends, so nothing is left to recover.
DRAIN_LOCK = ".drain.lock"
#: The spool's subdirectory for files that are not run records. The drain never retries one: it
#: would fail the same way and hold back every later record.
QUARANTINE = "quarantine"
#: Why a spooled file was quarantined: it does not decode or validate as a `RunRecord`.
QuarantineReason = Literal["invalid_run_record"]


@dataclass(frozen=True)
class Backlog:
    """What a spool holds after a drain: its run-record files and the oldest one's age (None when
    empty). A file older than a drain interval is stranded telemetry (`host.health`)."""
    files: int
    oldest_seconds: float | None


@dataclass(frozen=True)
class Stored:
    """One drain pass: the rows it inserted, each file it quarantined with its reason, and the
    spool's backlog after it."""
    rows: int
    quarantined: dict[str, QuarantineReason]
    backlog: Backlog


def backlog(directory: Path, now: float) -> Backlog:
    """The spool's run-record files and the oldest one's age from its modification time."""
    ages: list[float] = []
    paths: list[Path] = sorted(directory.glob("*.json")) if directory.is_dir() else []
    for path in paths:
        with suppress(FileNotFoundError):
            ages.append(max(0.0, now - path.stat().st_mtime))
    return Backlog(len(ages), max(ages) if ages else None)


def store(ledger: Ledger, directory: Path, *, source: str) -> Stored:
    """Store every spooled run record under the spool's drain lock: read each file, insert its row
    or quarantine it, then remove it. A file that is not a run record is moved to `QUARANTINE` and
    logged with its reason before the next file is read, so neither it nor a later failure hides
    another record. A storage failure raises and leaves the file in place for the next pass."""
    rows, quarantined = 0, dict[str, QuarantineReason]()
    directory.mkdir(parents=True, exist_ok=True)
    with locked(directory / DRAIN_LOCK):
        for path in sorted(directory.glob("*.json")):
            try:
                record = RunRecord.model_validate_json(path.read_bytes())
            except ValidationError:
                (directory / QUARANTINE).mkdir(exist_ok=True)
                path.rename(directory / QUARANTINE / path.name)
                quarantined[path.name] = "invalid_run_record"
                log(path.stem, "gate_runs_quarantine", "invalid_run_record", source)
                continue
            values = record.model_dump()
            rows += len(ledger.execute(INSERT, tuple(Json(v) if k == "failing" else v
                                                     for k, v in values.items())))
            path.unlink()
    return Stored(rows, quarantined, backlog(directory, time.time()))
