"""The retention pass: Praxis bounds its own disk use and never removes what a live claim uses.

2026-12-08: the host's disk filled with claim worktrees and every service on it stopped; on
2026-12-19 the external job that pruned Praxis's state stopped, and nothing else removed the
worktrees a killed slot left, the landing gate's uv cache or the agent CLI's session files.
"""
import argparse
import os
import subprocess
import threading
import time
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from test_host import CONFIG, RUNNER, write
from test_runner_ledger import ledger as ledger

from praxis import gate, host, metrics, records, retention
from praxis.ledger import Ledger
from praxis.records import Issue

DAY = 86400.0


def aged(path: Path, seconds: float) -> Path:
    at = time.time() - seconds
    os.utime(path, (at, at), follow_symlinks=False)
    return path


def git(cwd: Path, *args: str, input_text: str | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          input=input_text).stdout


def served(tmp_path: Path, **extra: Any) -> tuple[Any, Path]:
    """A host whose one gated route has a provisioned checkout with one commit."""
    root = tmp_path / "state"
    tmp_path.mkdir(parents=True, exist_ok=True)
    config = host.load(write(tmp_path, {**CONFIG, "state_root": str(root), **extra}))
    checkout = host.checkout_path(config, "example/app")
    checkout.mkdir(parents=True)
    git(checkout, "init", "-q", "-b", "main")
    git(checkout, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q",
        "--allow-empty", "-m", "base")
    return config, checkout


def claim_tree(checkout: Path, root: Path, token: str, age: float) -> Path:
    """A claim's worktree and local branch as the draft step makes them (`adapters.draft`)."""
    tree = root / "worktrees" / token
    tree.parent.mkdir(parents=True, exist_ok=True)
    git(checkout, "worktree", "add", "-q", "-b", "praxis/" + token, str(tree), "main")
    return aged(tree, age)


def sweep(config: Any, ledger: Ledger) -> dict[str, Any]:
    tick = host.Tick(datetime.now(UTC), ledger, {})
    return host.retention_step(config, argparse.Namespace(tick=tick))


def test_a_leased_claims_worktree_is_never_pruned(tmp_path: Path, ledger: Ledger) -> None:
    """A slot drafting in a tree older than the lease (a renewed lease, a slow clock) would lose its
    work mid-item if age alone decided."""
    config, checkout = served(tmp_path)
    ledger.admit(Issue("example/app", 7, ["a.py"], ["pytest"], ["Works"], "public", "low"))
    claim = ledger.claim(3900, lane="m")
    assert claim is not None and ledger.leased_tokens() == {claim.token}
    tree = claim_tree(checkout, Path(config["state_root"]), claim.token, 30 * DAY)
    report = sweep(config, ledger)
    assert tree.is_dir() and report["leased_kept"] == 1 and "worktrees" not in report["removed"]
    assert "praxis/" + claim.token in git(checkout, "branch")


def test_an_unleased_worktree_older_than_the_lease_is_removed(tmp_path: Path, ledger: Ledger) -> None:
    """A slot killed mid-item never releases its tree; only a younger one, whose claim may just have
    ended, is left to its own release."""
    config, checkout = served(tmp_path)
    root = Path(config["state_root"])
    stale = claim_tree(checkout, root, "a" * 8, RUNNER["lease_seconds"] + 60)  # type: ignore[operator]
    young = claim_tree(checkout, root, "b" * 8, 60)
    report = sweep(config, ledger)
    assert not stale.exists() and young.is_dir()
    assert report["removed"]["worktrees"] == 1 and report["freed_bytes"] > 0 and not report["errors"]
    assert "praxis/" + "a" * 8 not in git(checkout, "branch")
    assert str(stale) not in git(checkout, "worktree", "list")
    assert report["state_bytes"] == retention.disk_bytes(root)
    assert 0 < report["disk_used_percent"] <= 100


def fake_uv(tmp_path: Path) -> Path:
    """A `uv` that records the cache directory each `uv cache prune` is given."""
    uv = tmp_path / "uv"
    uv.write_text(f'#!/bin/sh\necho "$* $UV_CACHE_DIR" >> {tmp_path / "uv.calls"}\n')
    uv.chmod(0o755)
    return uv


def test_the_gate_cache_is_pruned_only_with_no_gate_running(tmp_path: Path) -> None:
    """Removing a Python or a cache entry under a running gate breaks its environment mid-install;
    with every permit free, uv's own prune runs once a sweep day and old fetched Pythons and run
    directories a killed gate left are removed, and the newer ones kept."""
    cache, permits = tmp_path / "gate-cache", tmp_path / "gate-permits"
    (cache / gate.UV_CACHE).mkdir(parents=True)
    old_python = aged(_made(cache / gate.PYTHON_INSTALLS / "cpython-3.12"), 8 * DAY)
    new_python = _made(cache / gate.PYTHON_INSTALLS / "cpython-3.13")
    lock = (cache / gate.PYTHON_INSTALLS / ".lock")
    lock.touch()
    aged(lock, 30 * DAY)
    old_run = aged(_made(cache / (gate.RUN_PREFIX + "x1")), 8 * DAY)
    uv = fake_uv(tmp_path)

    def run(day: str) -> tuple[bool, retention.Sweep]:
        found = retention.Sweep()
        return retention.gate_cache(found, cache, permits, 2, day=day, now=time.time(),
                                    max_age=7 * DAY, max_bytes=retention.GATE_CACHE_MAX_BYTES,
                                    binary=uv), found

    with gate.permit(permits, 2, 0):
        ran, found = run("2026-12-24")
    assert not ran and old_python.is_dir() and old_run.is_dir() and not (tmp_path / "uv.calls").exists()
    ran, found = run("2026-12-24")
    assert ran and not old_python.exists() and not old_run.exists() and new_python.is_dir() and lock.exists()
    assert found.removed == {"pythons": 1, "gate_runs": 1, "uv_cache_prunes": 1}
    assert (tmp_path / "uv.calls").read_text() == f"cache prune --quiet {cache / gate.UV_CACHE}\n"
    run("2026-12-24")  # the same sweep day: uv's prune is not run again
    run("2026-12-25")
    assert len((tmp_path / "uv.calls").read_text().splitlines()) == 2


def bounded(cache: Path, permits: Path, uv: Path, max_bytes: int, *, slots: int = 1,
            drain_seconds: float = 0.0) -> tuple[bool, retention.Sweep]:
    found = retention.Sweep()
    return retention.gate_cache(found, cache, permits, slots, day="2026-12-24", now=time.time(),
                                max_age=7 * DAY, max_bytes=max_bytes, binary=uv,
                                drain_seconds=drain_seconds), found


def big(path: Path, size: int = 256 * 1024) -> Path:
    path.mkdir(parents=True)
    (path / "f").write_bytes(b"x" * size)
    return path


def test_a_gate_cache_over_its_bound_in_run_directories_is_freed(tmp_path: Path) -> None:
    """2026-12-24: the gate cache held 9.6 GB against a 4 GiB bound, and the pass reported it pruned
    and freed 0 bytes: the bound read only uv's directory, so run directories younger than the age
    never counted. The bound is on the whole cache: leftover run directories go first, oldest first
    whatever their age, and only until the cache is under; uv's cache and the Pythons are kept."""
    cache, permits = tmp_path / "gate-cache", tmp_path / "gate-permits"
    _made(cache / gate.UV_CACHE / "wheels")
    python = _made(cache / gate.PYTHON_INSTALLS / "cpython-3.13")
    first = aged(big(cache / (gate.RUN_PREFIX + "b")), 3600)
    second = aged(big(cache / (gate.RUN_PREFIX + "a")), 60)
    (cache / retention.PRUNED_DAY).write_text("2026-12-24")
    uv = fake_uv(tmp_path)
    before = retention.disk_bytes(cache)
    ran, found = bounded(cache, permits, uv, before - retention.disk_bytes(first))
    assert ran and not first.exists() and second.is_dir() and python.is_dir()
    assert found.removed == {"gate_runs": 1} and not found.errors
    assert not (tmp_path / "uv.calls").exists()
    report = found.report(tmp_path)["gate_cache"]
    assert report["outcome"] == "bounded" and report["bytes_before"] == before
    assert report["bytes_after"] <= report["max_bytes"] and report["over_bytes"] == 0
    assert found.freed == before - report["bytes_after"] > 0


def test_a_gate_cache_still_over_its_bound_is_an_error(tmp_path: Path) -> None:
    """A pass that left the cache over its bound read as healthy. In order it removes every
    leftover run directory, resets uv's cache, then removes the fetched Pythons; what stays over
    (here uv's reset removed nothing) is the pass's error and the packaged condition's reading."""
    cache, permits = tmp_path / "gate-cache", tmp_path / "gate-permits"
    _made(cache / gate.UV_CACHE / "wheels")
    lock = cache / gate.PYTHON_INSTALLS / ".lock"
    python = big(cache / gate.PYTHON_INSTALLS / "cpython-3.13")
    lock.touch()
    run = big(cache / (gate.RUN_PREFIX + "a"))
    (cache / retention.PRUNED_DAY).write_text("2026-12-24")
    uv = fake_uv(tmp_path)
    ran, found = bounded(cache, permits, uv, 1)
    assert ran and not run.exists() and not python.exists() and lock.exists()
    assert found.removed == {"gate_runs": 1, "pythons": 1, "uv_cache_cleans": 1}
    assert (tmp_path / "uv.calls").read_text() == f"cache clean --quiet {cache / gate.UV_CACHE}\n"
    report = found.report(tmp_path)["gate_cache"]
    assert report["uv"] == ["clean"] and report["over_bytes"] == report["bytes_after"] - 1 > 0
    assert any(error.startswith("gate_cache_over_bound:") for error in found.errors)
    facts: dict[str, object] = {}
    metrics.flatten("retention", found.report(tmp_path), facts)
    condition = records.default_conditions()["praxis-gate-cache-over-bound"]
    pages = metrics.evaluate({"praxis-gate-cache-over-bound": condition}, facts, {}, "https://example.invalid")
    assert [row["key"] for row in pages] == ["praxis-gate-cache-over-bound"]


def test_busy_gates_do_not_starve_the_cache_bound(tmp_path: Path) -> None:
    """A pass that found any gate running left the bound to the next pass, so gates overlapping on
    every pass kept an over-bound cache growing. Over its bound the pass drains: it holds each
    permit as it frees, so no new gate starts, and bounds the cache once the running gates end;
    a gate that never ends within the drain leaves the cache over its bound, an error."""
    cache, permits = tmp_path / "gate-cache", tmp_path / "gate-permits"
    run = big(cache / (gate.RUN_PREFIX + "a"))
    uv = fake_uv(tmp_path)
    running, refused = threading.Event(), list[str]()

    def busy() -> None:
        with gate.permit(permits, 2, 0):
            running.set()
            time.sleep(0.5)

    def late() -> None:  # a gate that asks for a permit while the pass drains
        time.sleep(0.2)
        try:
            with gate.permit(permits, 2, 0):
                pass
        except gate.PermitWaitExpired:
            refused.append("refused")

    gates = [threading.Thread(target=busy), threading.Thread(target=late)]
    gates[0].start()
    running.wait()
    gates[1].start()
    started = time.monotonic()
    ran, found = bounded(cache, permits, uv, 1, slots=2, drain_seconds=30)
    for thread in gates:
        thread.join()
    assert ran and not run.exists() and time.monotonic() - started >= 0.2
    assert refused == ["refused"] and found.gate_cache["outcome"] == "bounded"
    with gate.permit(permits, 1, 0):
        run = big(cache / (gate.RUN_PREFIX + "b"))
        ran, found = bounded(cache, permits, uv, 1, drain_seconds=0.2)
    assert not ran and run.is_dir() and found.gate_cache["outcome"] == "gates busy"
    assert any("gates stayed busy" in error for error in found.errors)


def test_a_cli_home_behind_a_symlink_is_never_swept(tmp_path: Path) -> None:
    """A configured home that is, or sits under, a symlink would sweep its target's real session
    files; it is skipped and named, and a symlinked session file inside a real home is unlinked,
    never its target."""
    real = tmp_path / "real" / "home"
    target = real / "sessions" / "old.jsonl"
    target.parent.mkdir(parents=True)
    target.write_text("{}\n")
    aged(target, 30 * DAY)
    (tmp_path / "link").symlink_to(tmp_path / "real")
    found = retention.Sweep()
    retention.cli_logs(found, [tmp_path / "link" / "home"], now=time.time(), max_age=7 * DAY)
    assert target.exists() and found.removed == {} and "behind a symlink" in found.errors[0]
    outside = tmp_path / "outside.jsonl"
    outside.write_text("{}\n")
    aged(outside, 30 * DAY)
    home = tmp_path / "home"
    (home / "sessions").mkdir(parents=True)
    (home / "sessions" / "linked").symlink_to(outside)
    aged(home / "sessions" / "linked", 30 * DAY)
    (home / "log").symlink_to(tmp_path / "real" / "home" / "sessions")
    retention.cli_logs(found, [home], now=time.time(), max_age=7 * DAY)
    assert outside.exists() and target.exists() and not (home / "sessions" / "linked").is_symlink()


def test_the_permit_hold_only_renames_never_walks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A size walk or a tree deletion under the permits has no deadline, so a large aged virtualenv
    could outlast a waiting gate's permit wait; under the hold an entry is only renamed into the
    trash, and the trash a crashed pass left is emptied first, outside it."""
    cache, permits = tmp_path / "gate-cache", tmp_path / "gate-permits"
    old_run = aged(_made(cache / (gate.RUN_PREFIX + "x1")), 8 * DAY)
    old_python = aged(_made(cache / gate.PYTHON_INSTALLS / "cpython-3.12"), 8 * DAY)
    left = _made(cache / retention.TRASH / "gate_runs-crashed")
    holding: list[bool] = []
    hold, size, rmtree = retention.idle, retention.disk_bytes, retention.shutil.rmtree

    @contextmanager
    def spy(*args: Any) -> Generator[bool]:
        with hold(*args) as free:
            holding.append(True)
            try:
                yield free
            finally:
                holding.clear()

    def sized(path: Path, *args: Any) -> int:
        assert not holding, "a size walk under the permits"
        return size(path, *args)

    def removed(path: Any, *args: Any, **kwargs: Any) -> None:
        assert not holding, "a tree deletion under the permits"
        rmtree(path, *args, **kwargs)
    monkeypatch.setattr(retention, "idle", spy)
    monkeypatch.setattr(retention, "disk_bytes", sized)
    monkeypatch.setattr(retention.shutil, "rmtree", removed)
    found = retention.Sweep()
    assert retention.gate_cache(found, cache, permits, 1, day="2026-12-24", now=time.time(), max_age=7 * DAY,
                                max_bytes=retention.GATE_CACHE_MAX_BYTES, binary=fake_uv(tmp_path))
    assert not (old_run.exists() or old_python.exists() or left.exists())
    assert found.removed == {"gate_runs": 1, "pythons": 1, "trash": 1} and found.freed > 0
    assert not (cache / retention.TRASH).exists() and not found.errors


def _made(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "f").write_bytes(b"x" * 4096)
    return path


def test_a_gate_started_under_a_wider_configuration_still_counts_as_running(tmp_path: Path) -> None:
    """A gate holding a slot beyond today's permit count is still running."""
    with (gate.permit(tmp_path, 3, 0), gate.permit(tmp_path, 3, 0), gate.permit(tmp_path, 3, 0),
          gate.idle(tmp_path, 1) as free):
        assert not free
    with gate.idle(tmp_path, 1) as free:
        assert free


def test_codex_auth_files_are_never_deleted(tmp_path: Path) -> None:
    """An agent CLI home holds its credentials and configuration beside its session files; only
    the session and log directories are aged out, and a session newer than the age is kept."""
    home = tmp_path / "cli-home"
    session = home / "sessions" / "2026" / "12" / "01" / "rollout-1.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text("{}\n")
    fresh = home / "sessions" / "2026" / "12" / "24" / "rollout-2.jsonl"
    fresh.parent.mkdir(parents=True)
    fresh.write_text("{}\n")
    log = home / "log" / "cli.log"
    log.parent.mkdir()
    log.write_text("x\n")
    kept = [home / "auth.json", home / "config.toml"]
    for path in kept:
        path.write_text("secret-shaped\n")
    for path in (session, log, *kept):
        aged(path, 30 * DAY)
    found = retention.Sweep()
    retention.cli_logs(found, [home], now=time.time(), max_age=7 * DAY)
    assert all(path.exists() for path in kept) and fresh.exists()
    assert not session.exists() and not session.parent.exists() and not log.exists()
    assert found.removed == {"cli_logs": 2}


def test_no_cli_home_configured_prunes_nothing_outside_the_state_root(
        tmp_path: Path, ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no `retention.cli_homes` the pass never reads a home, and the configured age is used."""
    config, _checkout = served(tmp_path)
    seen: list[tuple[list[Path], float]] = []

    def read(_sweep: retention.Sweep, homes: Iterable[Path], *, now: float, max_age: float) -> None:
        seen.append((list(homes), max_age))
    monkeypatch.setattr(retention, "cli_logs", read)
    sweep(config, ledger)
    kept = {"cli_homes": [str(tmp_path / "h")], "max_age_days": 3}
    configured, _ = served(tmp_path / "other", retention=kept)
    sweep(configured, ledger)
    assert seen == [([], 7 * DAY), ([tmp_path / "h"], 3 * DAY)]


def _sized(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def test_state_report_names_the_largest_entries(tmp_path: Path, ledger: Ledger) -> None:
    """2026-12-24: the state root stayed at 8.41 GB after a pass freed 436 MB, and its one total
    named no directory: each pass now names every measured root's largest top-level entries, the
    state root first, with each total; the worker's home (a configured measured root) reuses the
    state root's walk, a top-level symlink is skipped, and a measured root is never pruned."""
    home = tmp_path / "home"
    config, _checkout = served(home, retention={"measured_roots": [str(home)]})
    root = Path(config["state_root"])
    for index, size in enumerate((1, 9, 2, 8, 3, 7)):
        _sized(root / f"entry{index}" / "blob", size << 20)
    outside = _sized(tmp_path / "outside" / "huge", 64 * 4096)
    (root / "linked").symlink_to(outside.parent)
    old = aged(_sized(home / "old.log", 4096), 30 * DAY)
    report = sweep(config, ledger)
    state, worker_home = report["roots"]
    assert state["root"] == str(root) and worker_home["root"] == str(home)
    assert [e["name"] for e in state["largest"]] == ["entry1", "entry3", "entry5", "entry4", "entry2"]
    assert len(state["largest"]) == retention.LARGEST and "linked" not in str(report["roots"])
    link = (root / "linked").lstat().st_blocks * 512
    assert report["state_bytes"] == state["bytes"] == retention.disk_bytes(root) - link
    assert {"name": root.name, "bytes": state["bytes"]} in worker_home["largest"]
    assert old.exists() and not report["errors"]
    (root.parent / "state-link").symlink_to(root)
    missing = served(tmp_path / "other", retention={"measured_roots": [str(root.parent / "state-link")]})[0]
    found = sweep(missing, ledger)
    assert len(found["roots"]) == 1 and "measured root skipped" in found["errors"][0]


def test_a_measured_root_must_be_an_absolute_path(tmp_path: Path) -> None:
    """A relative root would be measured from whatever directory serve started in."""
    with pytest.raises(ValueError, match="measured_roots"):
        host.load(write(tmp_path, {**CONFIG, "retention": {"measured_roots": ["home"]}}))


def _loose(checkout: Path, text: str, age: float) -> str:
    sha = git(checkout, "hash-object", "-w", "--stdin", input_text=text).strip()
    aged(checkout / ".git" / "objects" / sha[:2] / sha[2:], age)
    return sha


def _exists(checkout: Path, sha: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", sha], cwd=checkout, check=False).returncode == 0


def test_checkout_git_objects_are_compacted(tmp_path: Path, ledger: Ledger) -> None:
    """A routed checkout keeps every object each draft, fetch and merge-tree wrote, and nothing
    removed them: once a sweep day Git's own `git gc` packs it and prunes the unreachable objects
    older than the configured age, keeping a leased claim's commits and every younger object."""
    config, checkout = served(tmp_path)
    ledger.admit(Issue("example/app", 7, ["a.py"], ["pytest"], ["Works"], "public", "low"))
    claim = ledger.claim(3900, lane="m")
    assert claim is not None
    tree = claim_tree(checkout, Path(config["state_root"]), claim.token, 60)
    git(tree, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "--allow-empty",
        "-m", "draft")
    drafted = git(tree, "rev-parse", "HEAD").strip()
    stale, fresh = _loose(checkout, "unreachable\n", 30 * DAY), _loose(checkout, "in flight\n", 60)
    report = sweep(config, ledger)
    assert report["removed"]["checkout_gcs"] == 1 and not report["errors"]
    assert not _exists(checkout, stale) and _exists(checkout, fresh) and _exists(checkout, drafted)
    assert "count: 0" in git(checkout, "count-objects", "-v").splitlines()  # no loose object left
    assert (checkout / ".git" / retention.COMPACTED_DAY).read_text() == ledger.calendar.day(
        datetime.now(UTC)).isoformat()
    again = sweep(config, ledger)  # the same sweep day: Git is not run again
    assert "checkout_gcs" not in again["removed"] and tree.is_dir()


def _fake_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str) -> Path:
    """A real checkout, then a fake `git` first on `PATH` for the compaction that follows."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    git(checkout, "init", "-q")
    fakes = tmp_path / "bin"
    fakes.mkdir()
    (fakes / "git").write_text("#!/bin/sh\n" + script)
    (fakes / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fakes}{os.pathsep}{os.environ['PATH']}")
    return checkout


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a killed orphan that an init which does not reap leaves behind is a zombie, not running
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def test_a_timed_out_git_gc_leaves_no_child_process_running(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A timeout that killed only `git` left the `git repack` it spawned running after the checkout
    lock was released, so a worker fetch could write a pack under it: the whole group is killed."""
    pidfile = tmp_path / "child.pid"
    checkout = _fake_git(tmp_path, monkeypatch, f"sleep 60 &\necho $! > {pidfile}\nsleep 60\n")
    passed = retention.Sweep()
    retention.compact(passed, [checkout], day="2026-12-01", max_age_days=7, timeout=1)
    assert any("TimeoutExpired" in error for error in passed.errors), passed.errors
    pid = int(pidfile.read_text())
    deadline = time.monotonic() + 5
    while _running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _running(pid)


def test_a_failed_git_gc_is_not_run_again_the_same_sweep_day(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed gc wrote no day stamp, so every idle tick ran it again and held the checkout lock
    the worker slots wait on: it is attempted once a sweep day, whatever its outcome."""
    calls = tmp_path / "git.calls"
    checkout = _fake_git(tmp_path, monkeypatch, f"echo \"$*\" >> {calls}\nexit 1\n")
    sweeps = [retention.Sweep() for _ in range(3)]
    for passed, day in zip(sweeps, ("2026-12-01", "2026-12-01", "2026-12-02"), strict=True):
        retention.compact(passed, [checkout], day=day, max_age_days=7)
    assert len(calls.read_text().splitlines()) == 2
    assert any("exit 1" in error for error in sweeps[0].errors), sweeps[0].errors
    assert all("checkout_gcs" not in passed.removed for passed in sweeps)


def test_a_killed_clones_staging_and_old_cycle_reports_are_removed(tmp_path: Path, ledger: Ledger) -> None:
    """A clone killed before its rename leaves its staging directory beside the checkouts, and each
    worker process leaves its cycle report; both are removed past the configured age, while a
    routed checkout whose name looks like staging, a young clone and a live report are kept."""
    config, checkout = served(tmp_path)
    root = Path(config["state_root"])
    killed = aged(_made(root / "repos" / ".app-k1ll3d0x"), 8 * DAY)
    cloning = _made(root / "repos" / ".app-y0ung123")
    old_report = aged(_sized(root / host.REPORTS / "m-4242.json", 10), 8 * DAY)
    live_report = _sized(root / host.REPORTS / "m-4243.json", 10)
    aged(checkout, 30 * DAY)
    report = sweep(config, ledger)
    assert not killed.exists() and not old_report.exists()
    assert cloning.is_dir() and live_report.exists() and checkout.is_dir()
    assert report["removed"]["clone_staging"] == 1 and report["removed"]["cycle_reports"] == 1
    found = retention.Sweep()
    named = aged(_made(tmp_path / "repos" / ".github-abcdefgh"), 30 * DAY)
    retention.stale(found, "clone_staging", tmp_path / "repos", retention.CLONE_STAGING, now=time.time(),
                    max_age=7 * DAY, keep={".github-abcdefgh"})
    assert named.is_dir() and not found.removed
