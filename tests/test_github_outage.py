"""GitHub's own failures (a rate limit, a server error) are the runner's, never an item's."""
from __future__ import annotations

import threading
from typing import Any

import pytest
from test_runner import MODELS, Adapters
from test_runner_ledger import READY, issue
from test_runner_ledger import ledger as ledger

from praxis.github import RETRY_CAP_SECONDS, GitHubError, http_error
from praxis.ledger import Ledger
from praxis.process import PAUSES, CommandFailed, github_outage, runner_fault, work
from praxis.reasons import RUNNER_FAILED
from praxis.records import GitHubOutage
from praxis.run import Runner

NOW = 1_800_000_000.0


@pytest.mark.parametrize(("status", "headers", "outage"), [
    (403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(int(NOW) + 600)},
     GitHubOutage(status=403, throttled=True, retry_at=NOW + 600)),
    (403, {"retry-after": "60"}, GitHubOutage(status=403, throttled=True, retry_at=NOW + 60)),
    (429, {}, GitHubOutage(status=429, throttled=True)),
    (429, {"retry-after": "999999"},
     GitHubOutage(status=429, throttled=True, retry_at=NOW + RETRY_CAP_SECONDS)),
    (502, {}, GitHubOutage(status=502, throttled=False)),
    (403, {"x-ratelimit-remaining": "12"}, None),  # a permission refusal: the request's own
    (422, {}, None),  # a validation refusal: the request's own
    (404, {}, None),
])
def test_github_says_which_failures_are_its_own_and_when_to_call_again(
    status: int, headers: dict[str, str], outage: GitHubOutage | None,
) -> None:
    error = http_error(status, headers, NOW)
    assert (error.status, error.outage) == (status, outage)
    assert runner_fault(error) is (outage is not None)
    child = CommandFailed("python", 1, "GitHubError", github=error.outage)
    assert github_outage(child) == outage and runner_fault(child) is (outage is not None)


def outage_runner(ledger: Ledger, failing: str, error: GitHubError) -> Runner:
    class Limited(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == failing:
                raise error
            return super().invoke(step, payload)

    return Runner(ledger, Limited(), lease_seconds=60, models=MODELS, admission=READY)


@pytest.mark.parametrize(("step", "error"), [
    ("land", GitHubError("HTTP 403", 403, throttled=True, retry_at=NOW + 600)),
    ("check", GitHubError("HTTP 503", 503)),
])
def test_a_github_rate_limit_is_a_runner_fault_never_fed_to_a_drafter(
    ledger: Ledger, step: str, error: GitHubError,
) -> None:
    """A rate limit or a server error during an item's steps holds it uncounted, as the runner's own
    failure: the next drafter sees no failure, and the lane rests until GitHub's retry time."""
    ledger.admit(issue())
    run = outage_runner(ledger, step, error)
    assert run.once() == "setup_hold"
    assert run.retry_at == error.retry_at
    row = ledger.get("example/project", 1)
    assert row["reason"].startswith(f"{RUNNER_FAILED}{step}: GitHubError status=") and not row["chain_error"]
    assert row["stage"] == "ready"  # Returned at once (`Ledger.unclaim`), no requeue needed.
    claim = ledger.claim(60, lane="claude-api")
    assert claim is not None and claim.failures == () and claim.runner_faults == (row["reason"],)


def test_a_server_error_while_opening_a_pull_request_stays_an_uncertain_landing(ledger: Ledger) -> None:
    """GitHub may have opened the pull request before it failed, so a redraft could open a second."""
    ledger.admit(issue())
    assert outage_runner(ledger, "land", GitHubError("HTTP 502", 502)).once() == "needs_fix"
    assert "landing uncertain" in ledger.get("example/project", 1)["reason"]


def test_a_slot_rests_until_github_says_to_call_again() -> None:
    waits: list[float | None] = []
    now = [NOW]
    passes = iter([("setup_hold", NOW + 3600.0), ("idle", NOW + 3601.0)])

    def wait(seconds: float | None) -> None:
        waits.append(seconds)
        now[0] += seconds or 0.0

    work(lambda: next(passes), lane="m", stop=lambda: len(waits) == 2, wait=wait,
         clear=lambda: None, log=lambda _outcome, _fields: None, clock=lambda: now[0])
    assert waits == [3600.0, 1.0] and PAUSES["setup_hold"] == 900.0


def test_an_intake_wake_during_a_github_cooldown_does_not_start_a_pass_before_retry_at() -> None:
    """A wake (the tick's SIGUSR1) that lands during the rate-limited pass ends only that wait: the
    slot waits again until GitHub's retry time, and only then passes."""
    wake = threading.Event()
    now = [NOW]
    starts: list[float] = []

    def cycle() -> str | tuple[str, float]:
        starts.append(now[0])
        if len(starts) == 1:
            wake.set()  # intake admitted work while this pass was being rate-limited
            return ("setup_hold", NOW + 3600.0)
        return "idle"

    def wait(seconds: float | None) -> None:
        woken = wake.wait(0.01)  # the slot's real event: set means a wake ended the wait early
        now[0] += 1.0 if woken else (seconds or 0.0)

    work(cycle, lane="m", stop=lambda: len(starts) == 2, wait=wait, clear=wake.clear,
         log=lambda _outcome, _fields: None, clock=lambda: now[0])
    assert starts[0] == NOW and starts[1] >= NOW + 3600.0


def test_a_shutdown_that_lands_just_before_a_clear_never_waits_out_a_github_cooldown() -> None:
    """SIGTERM sets STOP and WAKE between the loop's STOP check and its clear: the clear discards the
    wake, so the slot must read STOP again rather than wait out GitHub's retry time."""
    wake = threading.Event()
    stopped = threading.Event()
    checks = [0]
    waits: list[float | None] = []

    def stop() -> bool:
        checks[0] += 1
        if checks[0] == 2:  # SIGTERM lands just after the cooldown's STOP check
            stopped.set()
            wake.set()
            return False
        return stopped.is_set()

    def wait(seconds: float | None) -> None:
        waits.append(seconds)
        wake.wait(0.01)

    work(lambda: ("setup_hold", NOW + 3600.0), lane="m", stop=stop, wait=wait, clear=wake.clear,
         log=lambda _outcome, _fields: None, clock=lambda: NOW)
    assert waits == [3600.0]
