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
  sweep day, `uv cache clean` when the cache is still over its ceiling, and fetched Pythons and run
  directories older than the configured age;
- each configured CLI home's session and log files (`CLI_LOGS`) older than that age;
- once a sweep day, each routed checkout's unreachable Git objects older than that age, by Git's own
  `git gc --prune`, holding the checkout's lock the worker slots take for its Git commands;
- clone staging directories (`CLONE_STAGING`) and cycle reports (`CYCLE_REPORT`) older than that age.

What it removed, the bytes freed, the trees kept because a claim holds them, and each measured
root's size with its largest top-level entries (`measure`; the state root first) are the pass's
report, which the tick logs and the measurement pass records. A measured root is only measured:
nothing outside the directories named above is ever removed.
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
from praxis.process import child_environment, failure_summary, locked

#: The default `retention.max_age_days`: a fetched Python, a leftover gate run directory and a CLI
#: session file older than this are removed.
MAX_AGE_DAYS = 7
#: The default `retention.gate_cache_max_bytes`: past it, after a day's `uv cache prune`, the gate's
#: uv cache is reset (`uv cache clean`).
GATE_CACHE_MAX_BYTES = 4 * 1024**3
#: The directories of an agent CLI home that hold its per-call session and log files. Nothing else in
#: a home is read, so its credentials and configuration are never removed.
CLI_LOGS = ("sessions", "log")
#: A claim worktree is named by its claim token (`adapters.GitAdapters.context`); any other entry is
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
#: A killed clone's staging directory beside the checkouts (`adapters.checkout`: `tempfile`'s
#: `.<name>-<8 random characters>`). A routed checkout's own name is never one (`stale`'s `keep`).
CLONE_STAGING = re.compile(r"\.[^/]+-[a-z0-9_]{8}")
#: A worker process's cycle report (`host.cycle`: `<lane>-<pid>.json`), read once right after the
#: pass that wrote it; a restarted worker writes a new one.
CYCLE_REPORT = re.compile(r".+-[0-9]+\.json")


def disk_bytes(path: Path, seen: set[tuple[int, int]] | None = None, device: int | None = None) -> int:
    """The bytes `path` holds on disk: every file's allocated blocks under it, each inode once (uv
    hard-links its cache into environments; `seen` carries the inodes already counted across
    calls), never following a symlink. With `device`, nothing on another filesystem is counted or
    entered (`du -x`). Missing is 0."""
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
        if (info.st_dev, info.st_ino) not in seen:
            seen.add((info.st_dev, info.st_ino))
            total += info.st_blocks * 512
        if stat.S_ISDIR(info.st_mode):
            try:
                stack.extend(Path(entry.path) for entry in os.scandir(at))
            except OSError:
                continue
    return total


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
        #: The uv command the gate cache pass ran, with the cache's bytes before and after it.
        self.uv_cache: dict[str, Any] = {}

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
        return {"status": status, "removed": dict(self.removed), "freed_bytes": self.freed,
                "leased_kept": self.leased, "errors": self.errors, "uv_cache": self.uv_cache,
                "state_bytes": state, "roots": roots}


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


def uv(sweep: Sweep, binary: Path, cache: Path, command: str) -> bool:
    """Run `uv cache <command>` on `cache`; whether it succeeded. A failure is the pass's error."""
    try:
        done = subprocess.run([str(binary), "cache", command, "--quiet"], capture_output=True, text=True,
                              timeout=UV_PRUNE_SECONDS, check=False,
                              env={**child_environment(), "UV_CACHE_DIR": str(cache)})
    except (OSError, subprocess.TimeoutExpired) as exc:
        sweep.errors.append(f"uv cache {command}: {type(exc).__name__}")
        return False
    if done.returncode:
        sweep.errors.append(f"uv cache {command}: exit {done.returncode}")
    return not done.returncode


def gate_cache(sweep: Sweep, cache: Path, permits: Path, slots: int, *, day: str, now: float,
               max_age: float, max_bytes: int, binary: Path) -> bool:
    """Bound the landing gate's cache while no gate runs (`gate.idle`): uv's own `uv cache prune` on
    the first pass of each sweep `day`; uv's full reset, `uv cache clean`, when the cache is still
    over `max_bytes` on a later pass of a day it was pruned (`uv cache prune` keeps every entry a
    lock references, so distinct versions accumulate; the next gate refetches what it needs, a
    download, never a failure); and fetched Pythons and leftover run directories older than
    `max_age`. The permits are held only while uv runs and each chosen entry is renamed into the
    cache's trash (`TRASH`, one atomic `rename(2)` on the same filesystem); every size reading, age
    check and deletion is made outside the hold, and a trash a crashed pass left is emptied first.
    Returns whether it ran; a running gate leaves it for the next pass."""
    if not cache.is_dir():
        return True
    trash = cache / TRASH
    for entry in sorted(trash.iterdir()) if trash.is_dir() else ():
        sweep.take("trash", entry)
    stamp, uv_cache, pythons = cache / PRUNED_DAY, cache / UV_CACHE, cache / PYTHON_INSTALLS
    pruned = (stamp.read_text().strip() if stamp.is_file() else "") == day
    before = disk_bytes(uv_cache) if uv_cache.is_dir() else 0
    command = "" if not uv_cache.is_dir() else "clean" if pruned and before > max_bytes else (
        "" if pruned else "prune")
    old = [("pythons", entry) for entry in (sorted(pythons.iterdir()) if pythons.is_dir() else ())
           if not entry.name.startswith(".") and older(entry, now, max_age)]
    old += [("gate_runs", entry) for entry in sorted(cache.glob(RUN_PREFIX + "*"))
            if older(entry, now, max_age)]
    with idle(permits, slots) as free:
        if not free:
            return False
        if command and uv(sweep, binary, uv_cache, command):
            sweep.removed[f"uv_cache_{command}s"] += 1
            stamp.write_text(day)
        moved = list[tuple[str, Path]]()
        for kind, entry in old:
            trashed = trash / f"{kind}-{entry.name}-{time.time_ns()}"
            try:
                trash.mkdir(exist_ok=True)
                entry.rename(trashed)
            except OSError as exc:
                sweep.errors.append(f"{kind}: {type(exc).__name__}")
                continue
            moved.append((kind, trashed))
    for kind, trashed in moved:
        sweep.take(kind, trashed)
    if command:
        after = disk_bytes(uv_cache)
        sweep.freed += max(0, before - after)
        sweep.uv_cache = {"command": command, "bytes_before": before, "bytes_after": after}
    return True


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
    under the repack. A checkout or Git directory that is a symlink is skipped and named in the
    pass's errors: its target is not the checkout Praxis made."""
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
                done = subprocess.run(["git", "gc", "--quiet", f"--prune={max_age_days}.days.ago"],
                                      cwd=root, capture_output=True, text=True, timeout=timeout,
                                      check=False, env=child_environment())
        except (OSError, subprocess.TimeoutExpired) as exc:
            sweep.errors.append(f"git gc {root.name}: {type(exc).__name__}")
            continue
        if done.returncode:
            sweep.errors.append(f"git gc {root.name}: exit {done.returncode}")
            continue
        stamp.write_text(day)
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
