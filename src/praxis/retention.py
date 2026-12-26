"""Bounding Praxis's own disk use on its host, every idle tick (`host.retention_step`).

These grow without bound unless something removes them (2026-12-08: the host's disk filled and
every service on it stopped). A claim's worktree is released when its claim ends
(`adapters.GitAdapters.release`), but a slot killed mid-item leaves its tree behind. The landing
gate's cache keeps every package and Python uv ever fetched, and a gate killed mid-run leaves its
run directory. An agent CLI writes a session file for every call. A routed checkout keeps every
object each draft, fetch and merge-tree wrote; a killed clone leaves its staging directory; and each
worker process leaves its cycle report. Each pass removes, by fixed rules and never by a model:

- a claim worktree whose claim the ledger does not hold (`Ledger.leased_tokens`) and that is older
  than the runner's lease, through the release step a finished claim takes;
- with every gate permit held (`gate.idle`), so no gate is running: uv's own `uv cache prune` once a
  sweep day and fetched Pythons and run directories older than the configured age; and while the
  whole gate cache is over its bound, in a fixed order until it is under, every leftover run
  directory, uv's full reset (`uv cache clean`), then the fetched Pythons, each oldest first;
- each configured CLI home's session and log files (`CLI_LOGS`) older than that age;
- once a sweep day, each routed checkout's unreachable Git objects older than that age, by Git's own
  `git gc --prune`, holding the checkout's lock the worker slots take for its Git commands; a failed
  or timed-out compaction is not retried until the next sweep day;
- clone staging directories (`CLONE_STAGING`) and cycle reports (`CYCLE_REPORT`) older than that age.

What it removed, the bytes freed, the trees kept because a claim holds them, and each measured
root's size with its largest top-level entries (`measure`; the state root first) are the pass's
report, which the tick logs and the measurement pass records. A measured root is only measured:
nothing outside the directories named above is ever removed. The report also carries how full the
filesystem holding the state root is (`disk_used_percent`), the reading by which a new draft is
refused once it reaches `retention.stop_drafts_at_percent` (`disk_full`).

Each uv and Git child runs in its own session (`bounded`), and its whole process group is killed
however the call ends, so no child it spawned outlives its timeout.
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from praxis.gate import PYTHON_INSTALLS, RUN_PREFIX, UV_CACHE, idle
from praxis.process import child_environment, failure_summary, kill_group, locked

#: The default `retention.max_age_days`: a fetched Python, a leftover gate run directory and a CLI
#: session file older than this are removed.
MAX_AGE_DAYS = 7
#: The default `retention.gate_cache_max_bytes`: the bound on the whole gate cache (`gate_cache`).
GATE_CACHE_MAX_BYTES = 4 * 1024**3
#: The directories of an agent CLI home that hold its per-call session and log files. Nothing else in
#: a home is read, so its credentials and configuration are never removed.
CLI_LOGS = ("sessions", "log")
#: The default `retention.stop_drafts_at_percent`: at or above this share of the state root's
#: filesystem used, no new draft starts (`disk_full`), so drafts never fill the host's disk.
STOP_DRAFTS_AT_PERCENT = 95
#: A claim worktree is named by its claim token (`adapter_process.AdapterProcess.context`); any other entry is
#: not one, and is left.
TOKEN = re.compile(r"[a-zA-Z0-9-]{1,64}")
#: The file in the gate cache naming the sweep day uv's cache was last pruned.
PRUNED_DAY = ".uv-pruned-day"
#: The gate cache's trash: an entry chosen for removal is renamed here while the gate permits are
#: held, then sized and deleted once they are released.
TRASH = ".trash"
#: `uv cache prune` runs with every gate permit held, so it ends well before a waiting gate's permit
#: wait (`GateHost.permit_wait_seconds`, 420 by default) would refuse it as never started.
UV_PRUNE_SECONDS = 300
DAY_SECONDS = 86400
#: How many of a measured root's top-level entries the report names, largest first.
LARGEST = 5
#: The file in a checkout's Git directory naming the sweep day its objects were last compacted.
COMPACTED_DAY = "praxis-gc-day"
#: The lock the worker slots take for a checkout's own Git commands (`process.locked`), held while
#: Git compacts it, so no fetch writes a pack under the repack.
CHECKOUT_LOCK = "praxis.lock"
#: `git gc` on one checkout ends well within one idle tick.
GIT_GC_SECONDS = 900
#: A killed clone's staging directory beside the checkouts (`checkout.checkout`: `tempfile`'s
#: `.<name>-<8 random characters>`). A routed checkout's own name is never one (`stale`'s `keep`).
CLONE_STAGING = re.compile(r"\.[^/]+-[a-z0-9_]{8}")
#: A worker process's cycle report (`host.cycle`: `<lane>-<pid>.json`), read once right after the
#: pass that wrote it; a restarted worker writes a new one.
CYCLE_REPORT = re.compile(r".+-[0-9]+\.json")


def disk_bytes(path: Path, seen: set[tuple[int, int]] | None = None, device: int | None = None) -> int:
    """The bytes `path` holds on disk: every file's allocated blocks under it, each inode once (uv
    hard-links its cache into environments; `seen` carries the inodes already counted across
    calls; a directory already counted was already walked, so it is not entered again), never
    following a symlink. With `device`, nothing on another filesystem is counted or entered
    (`du -x`). Missing is 0."""
    seen = set() if seen is None else seen
    total = 0
    stack = [path]
    while stack:
        at = stack.pop()
        try:
            info = at.lstat()
        except OSError:
            continue
        if device is not None and info.st_dev != device:
            continue
        if (info.st_dev, info.st_ino) in seen:
            continue
        seen.add((info.st_dev, info.st_ino))
        total += info.st_blocks * 512
        if stat.S_ISDIR(info.st_mode):
            try:
                stack.extend(Path(entry.path) for entry in os.scandir(at))
            except OSError:
                continue
    return total


def disk_used_percent(path: Path) -> float:
    """The share of the filesystem holding `path` in use, as df(1) reports it: used over used plus
    what an unprivileged writer may still take. Raises `OSError` when it cannot be read."""
    usage = shutil.disk_usage(path)
    usable = usage.used + usage.free
    if usable <= 0:
        raise OSError(f"filesystem reports no capacity: {path}")
    return round(100 * usage.used / usable, 1)


def disk_full(path: Path, at_percent: float) -> str:
    """Why a new draft may not start on the filesystem holding `path`, or "" when it may: used at or
    above `at_percent`, or unreadable (fail closed: an unknown is never headroom)."""
    try:
        used = disk_used_percent(path)
    except OSError as exc:
        return f"disk usage unreadable: {type(exc).__name__}: {exc}"
    return f"disk {used:g}% used, at or above {at_percent:g}%" if used >= at_percent else ""


def older(path: Path, now: float, seconds: float) -> bool:
    """Whether `path` itself (never a symlink's target) was last modified more than `seconds` ago."""
    try:
        return now - path.lstat().st_mtime > seconds
    except OSError:
        return False


def remove(path: Path) -> int:
    """Remove `path` (a tree, a file or a symlink, never its target); returns the bytes freed."""
    freed = disk_bytes(path)
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)
    return freed


class Sweep:
    """One pass's tally: items removed by kind, bytes freed, worktrees a live claim holds and what
    could not be removed."""

    def __init__(self) -> None:
        self.removed: Counter[str] = Counter()
        self.freed = 0
        self.leased = 0
        self.errors: list[str] = []
        #: The gate cache pass's outcome, the whole cache's bytes before and after it, its bound and
        #: the uv commands it ran (`gate_cache`).
        self.gate_cache: dict[str, Any] = {}

    def take(self, kind: str, path: Path) -> None:
        try:
            self.freed += remove(path)
            self.removed[kind] += 1
        except OSError as exc:
            self.errors.append(f"{kind}: {type(exc).__name__}")

    def report(self, state_root: Path, measured: Sequence[Path] = ()) -> dict[str, Any]:
        """The pass's report, with the state root and each other `measured` root sized (`measure`)."""
        roots = measure(self, [state_root, *(root for root in measured if root != state_root)])
        kinds = ", ".join(f"{n} {kind}" for kind, n in sorted(self.removed.items())) or "nothing"
        status = f"freed {self.freed} bytes: {kinds}; {self.leased} leased kept" + (
            f"; {len(self.errors)} failed" if self.errors else "")
        state = roots[0]["bytes"] if roots and roots[0]["root"] == str(state_root) else None
        try:
            used: float | None = disk_used_percent(state_root)
        except OSError as exc:
            used = None
            self.errors.append(f"disk usage unreadable: {state_root}: {type(exc).__name__}")
        return {"status": status, "removed": dict(self.removed), "freed_bytes": self.freed,
                "leased_kept": self.leased, "errors": self.errors, "gate_cache": self.gate_cache,
                "state_bytes": state, "disk_used_percent": used, "roots": roots}


def measure(sweep: Sweep, roots: Sequence[Path]) -> list[dict[str, Any]]:
    """Each root's bytes on disk (`disk_bytes`) and its `LARGEST` top-level entries by name and
    bytes, largest first, in the order given. A root that is a symlink, or not a directory, is
    skipped and named in the pass's errors: its size is unknown, never 0. A top-level symlink is
    skipped and nothing on another filesystem is counted (`device`). One walk per root: a top-level
    entry that is an earlier root of this pass (the state root under the worker's home) reuses that
    root's total. Only measured: nothing is removed."""
    sized: dict[Path, int] = {}
    out: list[dict[str, Any]] = []
    for root in roots:
        try:
            info = root.lstat()
        except OSError:
            info = None
        if info is None or not stat.S_ISDIR(info.st_mode):  # `lstat`: a symlink is not a directory
            sweep.errors.append(f"measured root skipped: a symlink or not a directory: {root}")
            continue
        seen = {(info.st_dev, info.st_ino)}
        entries: list[tuple[str, int]] = []
        try:
            listed = sorted(os.scandir(root), key=lambda entry: entry.name)
        except OSError as exc:
            sweep.errors.append(f"measured root unreadable: {root}: {type(exc).__name__}")
            continue
        for entry in listed:
            if entry.is_symlink():
                continue
            path = Path(entry.path)
            entries.append((entry.name, sized[path] if path in sized
                            else disk_bytes(path, seen, info.st_dev)))
        total = info.st_blocks * 512 + sum(size for _name, size in entries)
        sized[root] = total
        largest = sorted(entries, key=lambda named: (-named[1], named[0]))[:LARGEST]
        out.append({"root": str(root), "bytes": total,
                    "largest": [{"name": name, "bytes": size} for name, size in largest]})
    return out


def worktrees(sweep: Sweep, root: Path, leased: Callable[[], Collection[str]], lease_seconds: float,
              now: float, release: Callable[[str], None]) -> None:
    """Release every claim worktree under `root` that no live claim holds and that is older than the
    lease. The trees are listed before the ledger is read, so a tree a claim made after the listing is
    never judged, and a claim's token is leased before its tree exists. `release` is the finished
    claim's own release step for that token (the worktree, its metadata and its local branch)."""
    if not root.is_dir():
        return
    listed = sorted(entry for entry in root.iterdir() if TOKEN.fullmatch(entry.name))
    held = leased()
    for tree in listed:
        if tree.name in held:
            sweep.leased += 1
        elif older(tree, now, lease_seconds):
            freed = disk_bytes(tree)
            try:
                release(tree.name)
            except Exception as exc:  # noqa: BLE001 - one tree's failure never stops the pass.
                sweep.errors.append(f"worktree: {failure_summary(exc)}")
                continue
            if tree.exists() or tree.is_symlink():
                sweep.errors.append("worktree: still present after release")
                continue
            sweep.freed += freed
            sweep.removed["worktrees"] += 1


def bounded(argv: list[str], *, cwd: Path | None, env: dict[str, str],
            timeout: float) -> subprocess.CompletedProcess[str]:
    """Run `argv` in its own session with its output captured, killing its whole process group
    (`kill_group`) however the call ends, so no child it spawned outlives `timeout`. A timeout is
    re-raised as `subprocess.TimeoutExpired` once the group is killed."""
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    finally:
        kill_group(proc)
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def uv(sweep: Sweep, binary: Path, cache: Path, command: str) -> bool:
    """Run `uv cache <command>` on `cache`; whether it succeeded. A failure is the pass's error."""
    try:
        done = bounded([str(binary), "cache", command, "--quiet"], cwd=None, timeout=UV_PRUNE_SECONDS,
                       env={**child_environment(), "UV_CACHE_DIR": str(cache)})
    except (OSError, subprocess.TimeoutExpired) as exc:
        sweep.errors.append(f"uv cache {command}: {type(exc).__name__}")
        return False
    if done.returncode:
        sweep.errors.append(f"uv cache {command}: exit {done.returncode}")
    return not done.returncode


def oldest(entries: Iterable[Path]) -> list[Path]:
    """`entries` oldest first by their own modification time (never a symlink's target), then name;
    an entry gone since it was listed is left out."""
    dated: list[tuple[float, str, Path]] = []
    for entry in entries:
        with suppress(OSError):
            dated.append((entry.lstat().st_mtime, entry.name, entry))
    return [entry for _mtime, _name, entry in sorted(dated)]


def discard(sweep: Sweep, kind: str, path: Path) -> None:
    """Delete `path` (a tree, a file or a symlink, never its target) without sizing it."""
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
        sweep.removed[kind] += 1
    except OSError as exc:
        sweep.errors.append(f"{kind}: {type(exc).__name__}")


def gate_cache(sweep: Sweep, cache: Path, permits: Path, slots: int, *, day: str, now: float,
               max_age: float, max_bytes: int, binary: Path, drain_seconds: float = 0.0) -> bool:
    """Bound the landing gate's whole cache (`gate.UV_CACHE`, `gate.PYTHON_INSTALLS`, the
    `gate.RUN_PREFIX` run directories and anything else in it) to `max_bytes`, removing only while
    no gate runs (`gate.idle`), when nothing in it is in use. Each pass runs uv's own
    `uv cache prune` on the first pass of a sweep `day` and removes the fetched Pythons and leftover
    run directories older than `max_age`. While the whole cache is over `max_bytes` it then frees,
    in this fixed order and only until it is under: the leftover run directories, oldest first,
    whatever their age; uv's full reset, `uv cache clean` (`uv cache prune` keeps every entry a lock
    references, so distinct versions accumulate; the next gate refetches what it needs, a download,
    never a failure); then the fetched Pythons, oldest first. Every entry is sized before the hold,
    each inode once in that order, so an entry's size is what removing it frees beyond the ones
    before it.

    Over its bound, the pass drains the gates for up to `drain_seconds` (`gate.idle`: each permit
    is held as soon as it frees, so no new gate starts) rather than leaving the bound to a pass that
    finds every permit free at once, which steady load may never give; under it, a running gate
    leaves the pass to the next one. The permits are held only while uv runs and each chosen entry
    is renamed into the cache's trash (`TRASH`, one atomic `rename(2)` on the same filesystem);
    every size reading, age check and deletion is made outside the hold, and a trash a crashed pass
    left is emptied first. The whole cache's bytes before and after are the pass's `gate_cache`
    report, and a cache still over its bound after the pass is the pass's error. Returns whether
    the permits were held."""
    if not cache.is_dir():
        sweep.gate_cache = {"outcome": "absent", "bytes_before": 0, "bytes_after": 0,
                            "max_bytes": max_bytes, "over_bytes": 0, "uv": []}
        return True
    trash = cache / TRASH
    for entry in sorted(trash.iterdir()) if trash.is_dir() else ():
        sweep.take("trash", entry)
    with suppress(OSError):
        trash.rmdir()
    stamp, uv_cache, pythons = cache / PRUNED_DAY, cache / UV_CACHE, cache / PYTHON_INSTALLS
    pruned = (stamp.read_text().strip() if stamp.is_file() else "") == day
    seen: set[tuple[int, int]] = set()
    uv_bytes = disk_bytes(uv_cache, seen)
    runs = oldest(cache.glob(RUN_PREFIX + "*"))
    installs = oldest(entry for entry in (pythons.iterdir() if pythons.is_dir() else ())
                      if not entry.name.startswith("."))
    sizes = {entry: disk_bytes(entry, seen) for entry in [*runs, *installs]}
    before = uv_bytes + sum(sizes.values()) + disk_bytes(cache, seen)
    aged = [(kind, entry) for kind, group in (("pythons", installs), ("gate_runs", runs))
            for entry in group if older(entry, now, max_age)]
    over = before > max_bytes
    commands: list[str] = []
    moved: list[tuple[str, Path]] = []
    with idle(permits, slots, drain_seconds if over else 0.0) as free:
        if free:
            def trashed(kind: str, entry: Path) -> bool:
                target = trash / f"{kind}-{entry.name}-{time.time_ns()}"
                try:
                    trash.mkdir(exist_ok=True)
                    entry.rename(target)
                except OSError as exc:
                    sweep.errors.append(f"{kind}: {type(exc).__name__}")
                    return False
                moved.append((kind, target))
                return True

            if uv_cache.is_dir() and not pruned and uv(sweep, binary, uv_cache, "prune"):
                commands.append("prune")
                stamp.write_text(day)
            left = before
            for kind, entry in aged:
                if trashed(kind, entry):
                    left -= sizes[entry]
            gone = {entry for _kind, entry in aged}
            for entry in runs:
                if left > max_bytes and entry not in gone and trashed("gate_runs", entry):
                    left -= sizes[entry]
            if left > max_bytes and uv_cache.is_dir() and uv(sweep, binary, uv_cache, "clean"):
                commands.append("clean")
                stamp.write_text(day)
                left -= uv_bytes
            for entry in installs:
                if left > max_bytes and entry not in gone and trashed("pythons", entry):
                    left -= sizes[entry]
    for kind, target in moved:
        discard(sweep, kind, target)
    with suppress(OSError):  # emptied; one left by a failed deletion stays for the next pass
        trash.rmdir()
    for command in commands:
        sweep.removed[f"uv_cache_{command}s"] += 1
    after = disk_bytes(cache) if free else before
    sweep.freed += max(0, before - after)
    sweep.gate_cache = {"outcome": "bounded" if free else "gates busy", "bytes_before": before,
                        "bytes_after": after, "max_bytes": max_bytes,
                        "over_bytes": max(0, after - max_bytes), "uv": commands}
    if after > max_bytes:
        sweep.errors.append(f"gate_cache_over_bound: {after} bytes after the pass, bound {max_bytes}"
                            + ("" if free else f"; the gates stayed busy for the {drain_seconds:.0f}s drain"))
    return free


def cli_logs(sweep: Sweep, homes: Iterable[Path], *, now: float, max_age: float) -> None:
    """Remove the files older than `max_age` in each CLI home's session and log directories
    (`CLI_LOGS`), then the directories they leave empty. A home, or one of its directories, reached
    through a symlink anywhere on its path is skipped and named in the pass's errors: its target is
    not the directory configured. Inside, no symlink is followed (`os.walk` with `followlinks`
    off, each file judged by `lstat`, a symlinked file unlinked, never its target), and nothing
    else in a home is read."""
    for home in homes:
        if home.resolve() != home:
            sweep.errors.append(f"cli home skipped: behind a symlink: {home}")
            continue
        for name in CLI_LOGS:
            top = home / name
            if not top.is_dir() or top.resolve() != top:
                continue
            for folder, directories, files in os.walk(top, topdown=False, followlinks=False):
                at = Path(folder)
                for file in files:
                    path = at / file
                    if older(path, now, max_age):
                        sweep.take("cli_logs", path)
                for directory in directories:
                    path = at / directory
                    if not path.is_symlink():
                        with suppress(OSError):  # not empty: a newer file is still kept
                            path.rmdir()


def compact(sweep: Sweep, checkouts: Iterable[Path], *, day: str, max_age_days: int,
            timeout: float = GIT_GC_SECONDS) -> None:
    """Once a sweep `day`, compact each checkout's Git objects with Git's own `git gc`, pruning the
    unreachable objects older than `max_age_days` (a released claim's branch, a fetched pull request
    head, a merge-tree result). Git keeps everything a ref, a reflog, a live worktree's HEAD or index
    reaches, and every younger loose object, so a leased claim's tree and an in-flight draft lose
    nothing. The checkout's lock (`CHECKOUT_LOCK`) is held while it runs, so no worker fetch writes
    under the repack, and Git's whole process group is killed when the call ends (`bounded`), so no
    `git repack` it spawned outlives `timeout` or the lock. The day is stamped once Git was attempted,
    whether it succeeded, exited non-zero, timed out or could not start, so a failed compaction is
    the pass's error and is retried the next sweep day, never on every tick. A checkout or Git
    directory that is a symlink is skipped and named in the pass's errors: its target is not the
    checkout Praxis made."""
    for root in checkouts:
        metadata = root / ".git"
        if root.is_symlink() or metadata.is_symlink() or not metadata.is_dir():
            sweep.errors.append(f"checkout skipped: a symlink or no Git directory: {root.name}")
            continue
        stamp = metadata / COMPACTED_DAY
        if (stamp.read_text().strip() if stamp.is_file() else "") == day:
            continue
        before = disk_bytes(metadata)
        try:
            with locked(metadata / CHECKOUT_LOCK):
                done = bounded(["git", "gc", "--quiet", f"--prune={max_age_days}.days.ago"],
                               cwd=root, timeout=timeout, env=child_environment())
        except (OSError, subprocess.TimeoutExpired) as exc:
            stamp.write_text(day)
            sweep.errors.append(f"git gc {root.name}: {type(exc).__name__}")
            continue
        stamp.write_text(day)
        if done.returncode:
            sweep.errors.append(f"git gc {root.name}: exit {done.returncode}")
            continue
        sweep.freed += max(0, before - disk_bytes(metadata))
        sweep.removed["checkout_gcs"] += 1


def stale(sweep: Sweep, kind: str, folder: Path, name: re.Pattern[str], *, now: float,
          max_age: float, keep: Collection[str] = ()) -> None:
    """Remove each entry of `folder` whose name matches `name`, is not in `keep` and that is older
    than `max_age`. A folder that is a symlink is never read; an entry that is a symlink is
    unlinked, never its target."""
    if folder.is_symlink() or not folder.is_dir():
        return
    for entry in sorted(folder.iterdir()):
        if name.fullmatch(entry.name) and entry.name not in keep and older(entry, now, max_age):
            sweep.take(kind, entry)
