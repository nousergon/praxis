import signal
from dataclasses import dataclass, field

import pytest

from praxis.process import configured_slots, seconds_until_tick, start_workers, wake_workers


@dataclass
class Child:
    exit_code: int | None = None
    exits_during_signal: bool = False
    signals: list[int] = field(default_factory=list)

    def poll(self) -> int | None:
        return self.exit_code

    def send_signal(self, sig: int, /) -> None:
        if self.exits_during_signal:
            raise ProcessLookupError
        self.signals.append(sig)


def test_slot_counts_preserve_lane_order_and_refuse_unsafe_configuration() -> None:
    counts = {"draft": 2, "idle": 0, "agent": 1}
    assert configured_slots(counts, max_per_lane=2) == ["draft", "draft", "agent"]
    for invalid in ({"draft": 3}, {"draft": -1}, {"draft": True}, "draft"):
        with pytest.raises(ValueError, match="count from 0 to 2"):
            configured_slots(invalid, max_per_lane=2)


def test_idle_rest_ends_on_the_same_tick_grid_even_at_a_boundary() -> None:
    assert seconds_until_tick(now=130, tick_seconds=60) == 50
    assert seconds_until_tick(now=120, tick_seconds=60) == 60


def test_idle_workers_are_woken_only_for_work_their_lanes_can_claim() -> None:
    draft, agent, inactive = (Child() for _ in range(3))
    processes = {0: draft, 1: agent, 2: inactive}
    lanes = {0: "draft", 1: "agent", 2: "inactive"}

    def drafts(lane: str) -> bool:
        return lane != "inactive"

    def wake(*, ready: bool, agent_jobs: bool) -> int:
        return wake_workers(
            processes, lanes, ready=ready, agent_jobs=agent_jobs, agent_lanes={"agent"}, drafts=drafts,
        )

    assert wake(ready=False, agent_jobs=False) == 0
    assert wake(ready=False, agent_jobs=True) == 1
    assert wake(ready=True, agent_jobs=False) == 2
    assert draft.signals == [signal.SIGUSR1]
    assert agent.signals == [signal.SIGUSR1, signal.SIGUSR1]
    assert inactive.signals == []


def test_worker_resolves_unreadable_draft_order_and_signalling_tolerates_an_exiting_slot() -> None:
    available = Child()
    processes = {0: Child(exit_code=1), 1: Child(exits_during_signal=True), 2: available}
    lanes = dict.fromkeys(processes, "draft")

    def drafts(_: str) -> bool:
        raise ValueError("unreadable draft order")

    assert wake_workers(processes, lanes, ready=True, agent_jobs=False, agent_lanes=(), drafts=drafts) == 1
    assert available.signals == [signal.SIGUSR1]


def test_memory_refusal_does_not_start_the_restart_clock() -> None:
    lanes = {0: "draft", 1: "agent"}
    processes: dict[int, Child] = {}
    started: dict[int, float] = {}
    now = 130.0

    def check(room_bytes: int) -> int:
        return start_workers(
            lanes, processes, started, size_mib=1, room_bytes=room_bytes, restart_after_seconds=60,
            spawn=lambda slot, lane: Child(), clock=lambda: now,
        )

    mib = 1024 * 1024
    assert check(mib) == 1
    assert started == {0: 130}
    assert check(mib) == 0
    assert started == {0: 130, 1: 130}
    processes[0].exit_code = 1
    now = 189.0
    assert check(mib) == 0
    assert processes[0].exit_code == 1
    now = 190.0
    assert check(mib) == 0
    assert processes[0].exit_code is None
    assert started == {0: 190, 1: 130}
