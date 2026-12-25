"""`praxis deploy`: a release reaches `current` only qualified, from a verified lock; any activation
failure restores the previous release (or removes a first install) and holds the commit; and no run
reports success without observing the worker live."""
import contextlib
import hashlib
import io
import itertools
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import pytest
import yaml
from test_host import CONFIG

import praxis
from praxis import deploy, host
from praxis.process import CommandFailed, failure_summary, failure_tail
from praxis.records import (
    CAP_CEILING,
    CAP_FLOORS,
    HOST_CONFIG,
    SERVE_ALLOWANCE,
    SIZE_REFUSAL,
    HostConfigSpec,
    validated,
)

#: Running processes the fake serve and its worker are, and one that has exited.
MAIN, OTHER = str(os.getpid()), str(os.getppid())
_exited = subprocess.Popen(["true"])
_ = _exited.wait()
EXITED = _exited.pid
#: Memory caps for the three units a release renders, and a head that raises every one of them.
Caps = dict[str, dict[str, str]]
CAPS: Caps = {"worker": {"high": "3G", "max": "4G"}, "deploy": {"high": "1G", "max": "2G"},
              "beat": {"high": "128M", "max": "256M"}}
RAISED: Caps = {"worker": {"high": "5G", "max": "6G"}, "deploy": {"high": "2G", "max": "3G"},
                "beat": {"high": "192M", "max": "384M"}}
CAPPED = {"worker": deploy.WORKER, "deploy": deploy.DEPLOY, "beat": deploy.BEAT}
#: The origin's and the candidate's caps: none, changed, or added by the candidate.
CAP_CHANGES: dict[str, tuple[Caps | None, Caps | None]] = {
    "uncapped": (None, None), "caps changed": (CAPS, RAISED), "caps added": (None, CAPS)}


class Host:
    """A fake host: the configuration repository's head, the release lock, and every command."""

    def __init__(self, tmp_path: Path) -> None:
        self.root, self.units_dir = tmp_path / "praxis", tmp_path / "units"
        self.state, self.checkout = tmp_path / "state", tmp_path / "source"
        self.units_dir.mkdir()
        self.state.mkdir()
        self.commit, self.lock = "a" * 40, b"lock-1"
        #: The head's Praxis configuration directory's own content; None is one that each commit
        #: changes, a string one that commits elsewhere in the repository leave as it is.
        self.revision: str | None = None
        self.served = b""  # the lock bytes the release URL serves; empty serves `lock`
        self.fail: set[str] = set()
        self.fail_once: set[str] = set()
        self.stopped = False
        #: The worker unit's `ActiveState` until something starts it; None is active.
        self.down: str | None = None
        self.unhealthy = False  # the slot's worker is not running
        self.passed_at: float | None = None  # the slot's last completed pass; None is a fresh host
        self.pids = iter([MAIN] * 100)
        self.stale = 0  # how many next serve records an earlier serve wrote
        self.running: str | None = None  # the configuration file the worker last (re)started from
        self.reloaded: dict[str, Any] | None = None  # serve's last reload decision
        self.main = MAIN  # the worker's main process now
        self.refuse_reload = False  # serve refuses the next reload whatever it judges
        #: Overrides of the head's host configuration document, applied last.
        self.overrides: dict[str, Any] = {}
        self.calls: list[str] = []
        #: Each capped unit's memory directives at every daemon-reload that succeeded, in order.
        self.loads: list[dict[str, list[str]]] = []
        self.spec: dict[str, Any] = {
            "user": "worker", "group": "worker", "home": str(tmp_path / "home"), "root": str(self.root),
            "python": "/usr/bin/python3", "health_seconds": 0,
            "release": {"version": "1.0", "lock_sha256": ""},
            "source": {"repository": "example/host-config", "checkout": str(self.checkout),
                       "config": "praxis/config.yaml"},
            "service": {"Slice": "batch.slice", "TimeoutStopSec": "70min"},
        }

    @property
    def document(self) -> dict[str, object]:
        release = {"version": "1.0", "lock_sha256": hashlib.sha256(self.lock).hexdigest()}
        return {**CONFIG, "state_root": str(self.state), "deploy": {**self.spec, "release": release},
                **self.overrides}

    @property
    def config(self) -> HostConfigSpec:
        return HOST_CONFIG.validate_python(self.document)

    def run(self, argv: Sequence[str]) -> str:
        line = " ".join(argv)
        self.calls.append(line)
        if once := {word for word in self.fail_once if word in line}:
            self.fail_once -= once
            raise CommandFailed(Path(argv[0]).name, 1, "refused")
        if any(word in line for word in self.fail) or (self.stopped and "is-active" in line):
            raise CommandFailed(Path(argv[0]).name, 1, "refused")
        if argv[:2] == ["git", "init"]:
            (Path(argv[3]) / ".git").mkdir(parents=True)
        elif "checkout" in argv and "FETCH_HEAD" in argv:
            (self.checkout / "praxis").mkdir(parents=True, exist_ok=True)
            _ = (self.checkout / "praxis/config.yaml").write_text(yaml.safe_dump(self.document))
            _ = (self.checkout / "praxis/revision").write_text(self.revision or self.commit)
            _ = (self.checkout / "other-product.yaml").write_text(self.commit)  # never read by Praxis
        elif "rev-parse" in argv:
            return self.commit
        elif argv[1:3] == ["-m", "venv"]:
            (Path(argv[3]) / "bin").mkdir(parents=True)
        elif "--render" in argv:  # the real render, from the staged release's own configuration
            assert deploy.main(host.load(Path(argv[2])), render=Path(argv[-1])) == 0
        elif line == "systemctl daemon-reload":  # systemd loads what the links name now
            self.loads.append(self.linked_caps())
        elif line in {f"systemctl restart {deploy.WORKER}", f"systemctl start {deploy.WORKER}"}:
            self.down = None  # serve resolves its file once, at start
            self.running = os.path.realpath(self.root / "current/config/config.yaml")
        elif line == f"systemctl reload {deploy.WORKER}":  # serve's own judgement of the link
            running, self.reloaded = host.reloaded(self.root / "current/config/config.yaml",
                                                   Path(cast(str, self.running)))
            if self.refuse_reload:
                running, self.reloaded = Path(cast(str, self.running)), {
                    **self.reloaded, "outcome": "refused", "reason": "invalid: refused"}
            self.running = str(running)
            self.serve(self.main)
        elif "ActiveState" in argv:
            return self.down or "active"
        elif "MainPID" in argv:
            main = self.main = next(self.pids)
            self.serve(OTHER if self.stale else main)
            self.stale = max(self.stale - 1, 0)
            return main
        elif "health" in argv:  # the real readiness judgement, over the records serve wrote
            state = host.health(self.config, ready="--ready" in argv)
            if not state["healthy"]:
                raise CommandFailed("praxis", 1, json.dumps(state))
            return json.dumps(state)
        return ""

    def serve(self, pid: str) -> None:
        """The records a serve generation `pid` and its one slot's worker write."""
        record = {"at": time.time(), "pid": int(pid), "progress_at": time.time(),
                  "release": self.running, "workers": [{"slot": 0, "lane": "m"}], "reload": self.reloaded,
                  "credential_helpers": dict[str, str]()}
        _ = (self.state / "serve.json").write_text(json.dumps(record))
        (self.state / "workers").mkdir(exist_ok=True)
        _ = (self.state / "workers/0.json").write_text(json.dumps(
            {"slot": 0, "lane": "m", "serve": int(pid), "pid": EXITED if self.unhealthy else int(pid),
             "passed_at": self.passed_at}))

    def linked_caps(self) -> dict[str, list[str]]:
        """Each capped unit's memory directives, read through its installed link; none when unlinked."""
        return {unit: [line for line in path.read_text().splitlines() if line.startswith("Memory")]
                if (path := self.units_dir / unit).exists() else [] for unit in CAPPED.values()}

    @property
    def loaded(self) -> dict[str, list[str]]:
        """What systemd holds now: the caps at the last daemon-reload that succeeded."""
        return self.loads[-1] if self.loads else {}

    @staticmethod
    def built_from(release: Path) -> str | None:
        """The configuration revision a release (or a link to one) was built from; None for none."""
        return (release / "config/revision").read_text() if release.exists() else None

    def release(self, revision: str) -> Path:
        """The release directory built from `revision`'s configuration."""
        return next(path for path in (self.root / "releases").iterdir() if self.built_from(path) == revision)

    def deployer(self) -> deploy.Deployer:
        return deploy.Deployer(self.config, run=self.run, units_dir=self.units_dir, sleep=lambda _: None,
                               fetch_url=lambda _: self.served or self.lock)

    def deploy(self) -> tuple[str, str, str | None]:
        """The envelope status, the worker restarts of this run, and the release `current` names."""
        self.calls.clear()
        status, _ = self.deployer().deploy()
        current = self.root / "current"
        restarts = sum(line == f"systemctl restart {deploy.WORKER}" for line in self.calls)
        return status, str(restarts), self.built_from(current)

    def published(self) -> list[str]:
        """Run `praxis deploy` once; the statuses it published."""
        return [status for status, _ in self.signals()]

    def signals(self) -> list[tuple[str, str | None]]:
        """Run `praxis deploy` once; each status it published with the reason it started the worker."""
        self.calls.clear()
        sent: list[tuple[str, str | None]] = []
        _ = deploy.main(self.config, render=None, deployer=self.deployer(),
                        publish=lambda status, _, started: sent.append((status, started)))
        return sent


def test_first_install_then_an_unchanged_head_restarts_nothing(tmp_path: Path) -> None:
    host = Host(tmp_path)
    assert host.deploy() == ("ok", "1", host.commit)
    release = host.release(host.commit)
    assert (host.units_dir / deploy.WORKER).resolve() == release / "systemd" / deploy.WORKER
    assert any(line.startswith("setpriv --reuid=worker") and line.endswith(" qualify") for line in host.calls)
    assert host.deploy() == ("ok", "0", host.commit)


def test_a_config_repo_commit_that_changes_nothing_praxis_reads_does_not_restart_the_worker(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The release is named by what it is built from, not by the configuration repository's commit:
    a merge elsewhere in that repository builds, qualifies and restarts nothing, and the run still
    reports the head's release live, its log naming both the commit and the release."""
    host = Host(tmp_path)
    host.revision = "a" * 40
    assert host.deploy() == ("ok", "1", "a" * 40)
    release = (host.root / "current").resolve()
    host.commit = "b" * 40
    host.calls.clear()
    _ = capsys.readouterr()
    status, summary = host.deployer().deploy()
    assert (status, (host.root / "current").resolve()) == ("ok", release)
    assert summary.startswith(host.commit[:12]) and release.name[:12] in summary
    assert not any("restart" in line or "qualify" in line or "--render" in line for line in host.calls)
    running = [json.loads(line) for line in capsys.readouterr().out.splitlines() if '"running"' in line]
    assert [(entry["commit"], entry["release"]) for entry in running] == [(host.commit, release.name)]
    assert host.published() == ["ok"]


@pytest.mark.parametrize(("reported", "named"), [("9.9.9", "9.9.9"), (None, "unknown")])
def test_the_status_record_names_the_running_release(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
        reported: str | None, named: str) -> None:
    """The deploy's published run record and its `running` log line name the `praxis-sweep`
    version the live release's own health reports, so an operator confirms which release is live
    without reading the host; a report that names none (a release from before this field) records
    `unknown`, never the deployer's own version."""
    monkeypatch.setattr(praxis, "__version__", reported or "1.2.3")
    fake = Host(tmp_path)
    if reported is None:
        run = fake.run

        def unversioned(argv: Sequence[str]) -> str:
            report = run(argv)
            if "health" not in argv:
                return report
            state = json.loads(report)
            del state["version"]
            return json.dumps(state)
        fake.run = unversioned
    summaries: list[str] = []
    assert deploy.main(fake.config, render=None, publish=lambda _, summary, __: summaries.append(summary),
                       deployer=fake.deployer()) == 0
    assert summaries == [f"{fake.commit[:12]} (release {fake.release(fake.commit).name[:12]}) "
                         f"running praxis-sweep {named}; activated by restart, worker not claiming 0s"]
    running = [json.loads(line) for line in capsys.readouterr().out.splitlines() if '"running"' in line]
    assert [entry["version"] for entry in running] == [named]


@pytest.mark.parametrize("change", ["configuration", "pin"])
def test_a_change_to_the_praxis_config_folder_or_the_pin_activates_it(tmp_path: Path, change: str) -> None:
    host = Host(tmp_path)
    host.revision = "a" * 40
    _ = host.deploy()
    first = (host.root / "current").resolve()
    host.commit = "b" * 40
    if change == "configuration":
        host.revision = "b" * 40
    else:
        host.lock = b"lock-2"
    status, restarts, _ = host.deploy()
    assert (status, restarts, (host.root / "previous").resolve()) == ("ok", "1", first)
    assert (host.root / "current").resolve() != first


#: A head that changes only reloadable keys of the host configuration (`records.APPLY`).
RELOADABLE: dict[str, Any] = {"cadence": {"in_flight_seconds": 120},
                              "intake": {**cast(dict[str, Any], CONFIG["intake"]), "stale_after_hours": 24}}


def test_a_config_only_deploy_reloads_without_draining(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """2026-12-24: three deploys that changed only configuration each restarted the worker, and a
    restart drains every slot (a step in hand runs to its timeout), so Praxis spent 72 of 84 minutes
    in activation. A release that changes only reloadable keys, on the same Praxis and the same
    rendered units, is taken by the running worker (`systemctl reload`, serve's SIGHUP) with no
    restart, confirmed from serve's own record, and the run's record says the worker never stopped
    claiming."""
    fake = Host(tmp_path)
    fake.revision = "a" * 40
    assert fake.deploy() == ("ok", "1", "a" * 40)
    first = (fake.root / "current").resolve()
    fake.commit, fake.overrides = "b" * 40, RELOADABLE
    fake.calls.clear()
    _ = capsys.readouterr()
    summaries: list[str] = []
    assert deploy.main(fake.config, render=None, deployer=fake.deployer(),
                       publish=lambda _, summary, __: summaries.append(summary)) == 0
    assert not any("systemctl restart" in line for line in fake.calls)
    assert fake.calls.count(f"systemctl reload {deploy.WORKER}") == 1
    current = (fake.root / "current").resolve()
    assert current != first and (fake.root / "previous").resolve() == first
    assert fake.running == str(current / "config/config.yaml")
    assert fake.reloaded is not None and fake.reloaded["outcome"] == "reloaded"
    assert fake.reloaded["keys"] == ["cadence", "intake"]
    assert summaries[0].endswith("; activated by reload, worker not claiming 0s")
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    activated = [line for line in lines if line["step"] == "activate"]
    assert [(line["outcome"], line["mode"], line["paused_seconds"]) for line in activated] == [
        ("ok", "reload", 0.0)]


@pytest.mark.parametrize("change", ["pin", "route", "file beside", "worker down"])
def test_a_release_or_route_change_still_restarts(tmp_path: Path, change: str) -> None:
    """Only a change the running worker can take between claims is a reload: another Praxis pin,
    a restart-only key (a route), any other file of the configuration directory, or a worker that
    is not running restarts exactly as before."""
    fake = Host(tmp_path)
    fake.revision = "a" * 40
    _ = fake.deploy()
    fake.commit, fake.overrides = "b" * 40, dict(RELOADABLE)
    if change == "pin":
        fake.lock = b"lock-2"
    elif change == "route":
        fake.overrides["routes"] = {"example/app": {"public": True, "gate": {"steps": ["publication"]}}}
    elif change == "file beside":
        fake.revision = "b" * 40
    else:
        fake.down = "failed"
    assert fake.deploy() == ("ok", "1", fake.revision)
    assert f"systemctl reload {deploy.WORKER}" not in fake.calls


def test_a_reload_the_worker_refuses_is_a_failed_activation_rolled_back(tmp_path: Path) -> None:
    """Serve keeps its configuration when it refuses a reload, and records why; the deploy reads
    that refusal, never waits it out, and rolls back and holds the release as for any failed
    activation."""
    fake = Host(tmp_path)
    fake.revision = "a" * 40
    _ = fake.deploy()
    first = (fake.root / "current").resolve()
    fake.commit, fake.overrides, fake.refuse_reload = "b" * 40, RELOADABLE, True
    assert fake.deploy() == ("error", "1", "a" * 40)
    assert (fake.root / "current").resolve() == first
    assert fake.reloaded is not None and fake.reloaded["outcome"] == "refused"
    assert any((release / ".held").exists() for release in (fake.root / "releases").iterdir())


def test_a_deploy_never_prunes_the_release_a_slot_still_runs_from(tmp_path: Path) -> None:
    """After a reload a slot finishes its item in hand from the file it started with; a second
    reload soon after must not prune that release from under the item's hooks."""
    fake = Host(tmp_path)
    fake.revision = "a" * 40
    _ = fake.deploy()
    first = (fake.root / "current").resolve()
    (fake.state / "workers").mkdir(exist_ok=True)
    fake.commit, fake.overrides = "b" * 40, RELOADABLE
    assert fake.deploy()[:2] == ("ok", "0")
    _ = (fake.state / "workers/7.json").write_text(json.dumps(
        {"slot": 7, "lane": "m", "serve": int(MAIN), "pid": int(MAIN),
         "release": str(first / "config/config.yaml")}))
    fake.commit, fake.overrides = "c" * 40, {**RELOADABLE, "cadence": {"in_flight_seconds": 180}}
    assert fake.deploy()[:2] == ("ok", "0")
    assert first.exists() and first not in {(fake.root / name).resolve() for name in ("current", "previous")}


def test_a_fetch_that_only_moves_git_metadata_names_the_same_release(tmp_path: Path) -> None:
    """A configuration directory at the checkout's root holds `.git`, which every fetch rewrites."""
    host, folder = Host(tmp_path), tmp_path / "checkout"
    (folder / ".git").mkdir(parents=True)
    _ = (folder / "config.yaml").write_text("x")
    pin = deploy.section(host.config)["release"]
    before = deploy.digest(folder, pin)
    _ = (folder / ".git/FETCH_HEAD").write_text("b" * 40)
    assert deploy.digest(folder, pin) == before


def test_a_host_on_a_commit_named_release_activates_its_digest_once_then_prunes_the_old_name(
        tmp_path: Path) -> None:
    """Migration: a release named by commit, as hosts ran before content addressing, is the origin
    of one activation to its digest, kept as `previous`, then pruned like any other release."""
    host = Host(tmp_path)
    _ = host.deploy()
    named = host.root / "releases" / host.commit
    _ = (host.root / "current").resolve().rename(named)
    deploy.swap(host.root / "current", named)
    for unit in (named / "systemd").iterdir():
        deploy.swap(host.units_dir / unit.name, host.root / "current/systemd" / unit.name)
    # The same configuration on the same Praxis and units: the running worker takes it by reload.
    assert host.deploy() == ("ok", "0", host.commit)
    assert f"systemctl reload {deploy.WORKER}" in host.calls
    assert (host.root / "previous").resolve() == named
    assert host.deploy() == ("ok", "0", host.commit)
    host.commit = "b" * 40
    assert host.deploy() == ("ok", "1", host.commit)
    assert not named.exists()


def test_a_held_release_stays_held_when_its_configuration_returns(tmp_path: Path) -> None:
    """Pruning keeps a held digest's mark: the same content after a revert is still refused."""
    host = Host(tmp_path)
    _ = host.deploy()
    host.commit, host.fail_once = "b" * 40, {" health"}
    assert host.deploy()[0] == "error"
    held = host.release("b" * 40)
    host.commit = "a" * 40
    assert host.deploy() == ("ok", "0", "a" * 40)
    host.commit = "b" * 40
    assert host.deploy() == ("error", "0", "a" * 40)
    assert (held / ".held").exists()


def test_a_held_release_whose_hold_is_cleared_after_its_venv_was_pruned_is_built_again(
        tmp_path: Path) -> None:
    """A held release with its own host lock keeps only its mark once pruned; clearing the hold
    rebuilds it, never qualifies through a dangling virtualenv link."""
    host = Host(tmp_path)
    _ = host.deploy()
    host.commit, host.lock, host.fail_once = "b" * 40, b"lock-2", {" health"}
    assert host.deploy()[0] == "error"
    held = host.release("b" * 40)
    host.commit, host.lock = "a" * 40, b"lock-1"
    assert host.deploy() == ("ok", "0", "a" * 40)
    assert [entry.name for entry in held.iterdir()] == [".held"]
    (held / ".held").unlink()
    host.commit, host.lock = "b" * 40, b"lock-2"
    assert host.deploy() == ("ok", "1", "b" * 40)
    assert deploy.complete(host.release("b" * 40))


def test_an_unchanged_head_with_a_stopped_or_stalled_worker_reports_failure_not_ok(
        tmp_path: Path) -> None:
    host = Host(tmp_path)
    _ = host.deploy()
    assert any(line.endswith("/current/config/config.yaml health --ready") for line in host.calls)
    host.stopped = True
    assert host.published() == ["error"]
    host.stopped, host.unhealthy = False, True  # active and live, but its slot's worker is gone
    assert host.published() == ["error"]


@pytest.mark.parametrize("state", sorted(deploy.STOPPED))
def test_a_steady_deploy_starts_a_worker_a_dependency_stop_left_inactive(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], state: str) -> None:
    """A `Requires=` dependency's restart stops the worker and `Restart=` never undoes a stop job:
    the run with nothing to activate starts it, proves it healthy, and publishes that it did."""
    host = Host(tmp_path)
    _ = host.deploy()
    host.down = state
    _ = capsys.readouterr()
    assert host.signals() == [("ok", state)]
    assert host.calls.count(f"systemctl start {deploy.WORKER}") == 1
    assert f"systemctl restart {deploy.WORKER}" not in host.calls
    logged = map(json.loads, capsys.readouterr().out.splitlines())
    started = [line for line in logged if line["step"] == "worker"]
    assert [(line["outcome"], line["reason"]) for line in started] == [("started", state)]
    assert host.signals() == [("ok", None)]  # running again: the next run starts nothing


def test_a_steady_deploy_that_starts_the_worker_still_fails_when_it_does_not_come_up_healthy(
        tmp_path: Path) -> None:
    host = Host(tmp_path)
    _ = host.deploy()
    host.down, host.unhealthy = "inactive", True
    assert host.signals() == [("error", "inactive")]
    assert host.calls.count(f"systemctl start {deploy.WORKER}") == 1


def test_a_steady_deploy_with_an_active_worker_starts_nothing(tmp_path: Path) -> None:
    host = Host(tmp_path)
    _ = host.deploy()
    for state in ("active", "activating", "deactivating"):
        host.down = None if state == "active" else state
        _ = host.signals()
        assert f"systemctl start {deploy.WORKER}" not in host.calls


def test_an_activation_of_a_new_release_is_unchanged_by_the_revive(tmp_path: Path) -> None:
    """An activation restarts the worker whatever its state; the steady path's start never runs."""
    host = Host(tmp_path)
    _ = host.deploy()
    host.commit, host.down = "b" * 40, "inactive"
    assert host.signals() == [("ok", None)]
    assert host.calls.count(f"systemctl restart {deploy.WORKER}") == 1
    assert not any("ActiveState" in line or line == f"systemctl start {deploy.WORKER}" for line in host.calls)


def test_a_fresh_host_with_no_completed_pass_deploys_while_progress_health_still_fails(
        tmp_path: Path) -> None:
    """Deploy waits for readiness, not progress: a first install has no completed pass, and gating it
    on one would roll back every first install; the heartbeat alarm owns progress."""
    fresh = Host(tmp_path)
    assert fresh.deploy() == ("ok", "1", fresh.commit)
    assert host.health(fresh.config, ready=True)["healthy"]
    progress = host.health(fresh.config)
    assert (progress["healthy"], progress["passed"]) == (False, False)


def test_of_two_concurrent_deploys_exactly_one_activates_and_the_other_exits_busy(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Two runs that both swapped `current` and restarted the worker could each roll back the
    other's release; the host lock lets one through and turns the other away with `BUSY`."""
    fake = Host(tmp_path)
    inside, release = threading.Event(), threading.Event()
    first = fake.deployer()

    def window(_: float) -> None:  # the first run waits in its health window, holding the lock
        inside.set()
        _ = release.wait(10)
    first.sleep = window
    published: list[str] = []
    results: list[int] = []
    runner = threading.Thread(target=lambda: results.append(deploy.main(
        fake.config, render=None, publish=lambda status, _, __: published.append(status), deployer=first)))
    runner.start()
    assert inside.wait(10)
    calls = len(fake.calls)
    second = deploy.main(fake.config, render=None, publish=lambda status, _, __: published.append(status),
                         deployer=fake.deployer(), lock_wait=0)
    assert len(fake.calls) == calls  # the second run touched nothing
    release.set()
    runner.join(10)
    assert (second, results, published) == (deploy.BUSY, [0], ["ok"])
    assert sum(line == f"systemctl restart {deploy.WORKER}" for line in fake.calls) == 1
    busy = [json.loads(line) for line in capsys.readouterr().out.splitlines() if '"busy"' in line]
    assert [(entry["step"], entry["exit"]) for entry in busy] == [("lock", deploy.BUSY)]


#: Every durable write of an activation, in order; a stop just after each must not lose the
#: predecessor (the review finding: `current` moved before `previous` recorded the release it left).
BOUNDARIES = ("record written", "previous swapped", "current swapped", "restart", "record cleared")


@pytest.mark.parametrize("first_install", [False, True], ids=["upgrade", "first install"])
@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_an_activation_stopped_at_any_write_never_loses_its_predecessor(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str, first_install: bool) -> None:
    """A stop after any write (nothing in the run catches `SystemExit`: no restart, no rollback)
    is resolved by the next run from the activation record: `current` the new release, running
    and proven, `previous` the release it replaced, and that release never pruned; a third run
    changes nothing."""
    fake = Host(tmp_path)
    origin = None if first_install else fake.commit
    if not first_install:
        _ = fake.deploy()
        fake.commit = "b" * 40
    record, close, point = deploy.Activation.write, deploy.Activation.close, deploy.point

    def stop(hit: bool) -> None:
        if hit:
            raise SystemExit(boundary)

    def write(self: deploy.Activation, root: Path) -> None:
        record(self, root)
        stop(boundary == "record written")

    def closed(root: Path) -> None:
        close(root)
        stop(boundary == "record cleared")

    def link(path: Path, target: Path | None) -> None:
        point(path, target)
        stop(f"{path.name} swapped" == boundary)

    def run(argv: Sequence[str]) -> str:
        out = Host.run(fake, argv)
        stop(boundary == "restart" and " ".join(argv) == f"systemctl restart {deploy.WORKER}")
        return out
    monkeypatch.setattr(deploy.Activation, "write", write)
    monkeypatch.setattr(deploy.Activation, "close", staticmethod(closed))
    monkeypatch.setattr(deploy, "point", link)
    monkeypatch.setattr(fake, "run", run)
    with pytest.raises(SystemExit):
        _ = fake.deploy()
    monkeypatch.undo()
    status, _, current = fake.deploy()
    assert (status, current) == ("ok", fake.commit)
    assert fake.running == os.path.realpath(fake.release(fake.commit) / "config/config.yaml")
    previous = fake.root / "previous"
    assert (Host.built_from(previous) if previous.is_symlink() else None) == origin
    if origin:
        assert (fake.release(origin) / "systemd").is_dir()
    assert not deploy.Activation.path(fake.root).exists()
    assert fake.deploy() == ("ok", "0", fake.commit)


def directives(caps: dict[str, dict[str, str]] | None) -> dict[str, list[str]]:
    """The memory directives each capped unit renders from `caps`."""
    return {unit: [f"MemoryHigh={caps[key]['high']}", f"MemoryMax={caps[key]['max']}"]
            if caps and key in caps else [] for key, unit in CAPPED.items()}


@pytest.mark.parametrize("caps", CAP_CHANGES)
@pytest.mark.parametrize("healthy", [True, False], ids=["newer head healthy", "newer head unhealthy"])
def test_a_run_that_recovers_an_open_activation_still_deploys_the_newer_desired_head(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, healthy: bool, caps: str) -> None:
    """The review finding: a run that found an open record for release A after the source moved to
    B reported A's recovery as the run's success. Recovery only settles A; the run then activates B
    and reports success only for B live, or an error with A restored when B fails its health. With
    caps, the units systemd loads carry the caps of the release that ends up running: a failed
    candidate's caps are loaded, then replaced by the origin's, and a cap only the candidate set
    is gone again."""
    origin, candidate = CAP_CHANGES[caps]
    fake = Host(tmp_path)
    first = fake.commit
    if origin:
        fake.spec["caps"] = origin

    def run(argv: Sequence[str]) -> str:
        out = Host.run(fake, argv)
        if " ".join(argv) == f"systemctl restart {deploy.WORKER}":
            raise SystemExit("stopped with the activation record open")
        return out
    monkeypatch.setattr(fake, "run", run)
    with pytest.raises(SystemExit):
        _ = fake.deploy()
    monkeypatch.undo()
    assert deploy.Activation.read(fake.root) is not None
    fake.commit = "b" * 40
    _ = fake.spec.pop("caps", None)
    if candidate:
        fake.spec["caps"] = candidate
    if not healthy:  # A's recovery and its restore prove healthy; B restarts inside its window
        fake.pids = iter([MAIN, MAIN, MAIN, OTHER, *[MAIN] * 100])
    status, summary = fake.deployer().deploy()
    current = Host.built_from(fake.root / "current")
    assert not deploy.Activation.path(fake.root).exists()
    if healthy:
        assert (status, current) == ("ok", fake.commit) and summary.startswith(fake.commit[:12])
        assert fake.running == os.path.realpath(fake.release(fake.commit) / "config/config.yaml")
        assert Host.built_from(fake.root / "previous") == first
        assert fake.loaded == directives(candidate)
    else:
        assert (status, current) == ("error", first) and first[:12] not in summary
        assert (fake.release(fake.commit) / ".held").exists()
        assert fake.loads[-2:] == [directives(candidate), directives(origin)]
        fake.pids = iter([MAIN] * 100)
        assert fake.published() == ["error"]


def test_a_rollback_stopped_midway_is_finished_by_the_next_run_from_the_record(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The record stays open through a rollback, so a stop inside it restores the true origin and
    its `previous`, not whatever the half-restored links name."""
    fake = Host(tmp_path)
    for commit in ("a" * 40, "b" * 40):
        fake.commit = commit
        _ = fake.deploy()
    fake.commit, fake.fail_once = "c" * 40, {" health"}
    swap = deploy.swap

    def link(path: Path, target: Path) -> None:
        swap(path, target)
        if path.name == "current" and Host.built_from(target) == "b" * 40:
            raise SystemExit("stopped in the rollback")
    monkeypatch.setattr(deploy, "swap", link)
    with pytest.raises(SystemExit):
        _ = fake.deploy()
    monkeypatch.undo()
    assert fake.deploy() == ("error", "1", "b" * 40)
    assert Host.built_from(fake.root / "previous") == "a" * 40
    assert (fake.release("c" * 40) / ".held").exists()
    assert not deploy.Activation.path(fake.root).exists()
    assert fake.deploy() == ("error", "0", "b" * 40)


def attempt(fake: Host, *, now: float, retry: bool = False) -> tuple[int, list[str]]:
    """One `praxis deploy` at `now`: its exit status and the statuses it published."""
    fake.calls.clear()
    sent: list[str] = []
    deployer = fake.deployer()
    deployer.clock, deployer.retry = lambda: now, retry
    status = deploy.main(fake.config, render=None, deployer=deployer,
                         publish=lambda status, _, __: sent.append(status))
    return status, sent


def test_a_failed_deploy_is_not_retried_with_the_same_input(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The timer once re-ran a refused input every five minutes, each run building and qualifying
    the same release again and counting one more failure (6 in 26 minutes). An input fault on the
    same pin and configuration digest now repeats nothing: no build, no write, no published status,
    and the exit stays failed so the recorded failure stays red. A new input or `--retry` runs."""
    fake = Host(tmp_path)
    assert attempt(fake, now=0.0) == (0, ["ok"])
    running = (fake.root / "current").resolve()
    fake.commit, fake.fail = "b" * 40, {" config check"}
    assert attempt(fake, now=100.0) == (1, ["error"])
    recorded = deploy.Attempt.read(fake.root)
    assert recorded is not None and (recorded.fault, recorded.failures) == ("input", 1)
    body = deploy.Attempt.path(fake.root).read_bytes()
    _ = capsys.readouterr()
    fake.fail = set()  # whatever the host does now, the same input is not tried again
    for later in (500.0, 100_000.0):
        assert attempt(fake, now=later) == (1, [])
        repeated = (" qualify", "config check", "restart")
        assert not any(word in line for word in repeated for line in fake.calls)
    assert deploy.Attempt.path(fake.root).read_bytes() == body  # the earlier failure is kept
    assert (fake.root / "current").resolve() == running
    logged = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    unchanged = [line["reason"] for line in logged if line["outcome"] == "unchanged"]
    assert len(unchanged) == 2 and all(
        line.startswith("unchanged since failed attempt at 1970-01-01T00:01:40Z: ") for line in unchanged)
    assert attempt(fake, now=600.0, retry=True) == (0, ["ok"])  # the operator's explicit retry
    assert not deploy.Attempt.path(fake.root).exists()
    fake.commit, fake.revision, fake.fail = "c" * 40, "c" * 40, {" config check"}
    assert attempt(fake, now=700.0) == (1, ["error"])
    fake.commit, fake.revision, fake.fail = "d" * 40, "d" * 40, set()
    assert attempt(fake, now=701.0) == (0, ["ok"])  # a configuration change is a new input


def test_a_transient_deploy_failure_retries_with_a_growing_wait(tmp_path: Path) -> None:
    """A failure the same input need not repeat (here the virtualenv install) still retries, but
    each consecutive failure on that input doubles the wait from the timer's period, up to an hour,
    so a lasting outage costs a few runs an hour rather than twelve."""
    fake = Host(tmp_path)
    fake.commit, fake.fail = "b" * 40, {"/pip "}
    period, cap = deploy.PERIOD_SECONDS, deploy.BACKOFF_CAP_SECONDS
    now, ran = 0.0, list[float]()
    while now <= 6 * cap:
        status, sent = attempt(fake, now=now)
        assert status == 1
        if sent:
            assert sent == ["error"]
            ran.append(now)
        now += period
    waits = [after - before for before, after in itertools.pairwise(ran)]
    assert waits[:5] == [period, 2 * period, 4 * period, 8 * period, 12 * period]  # 1h is 12 periods
    assert set(waits[4:]) == {cap}
    recorded = deploy.Attempt.read(fake.root)
    assert recorded is not None and recorded.fault == "transient" and recorded.failures == len(ran)
    fake.fail = set()
    assert attempt(fake, now=now) == (1, [])  # still inside the wait
    assert attempt(fake, now=now, retry=True) == (0, ["ok"])
    assert not deploy.Attempt.path(fake.root).exists()


def as_worker(machine: Host, monkeypatch: pytest.MonkeyPatch, missing: Callable[[HostConfigSpec], list[str]],
              clone: Callable[[Path], None]) -> None:
    """The candidate's real `praxis checkout` and `qualify` commands, run as `run_command` runs a
    child (its stdout returned, a non-zero exit raised with its masked stderr tail), over a clone
    that `clone` makes and a qualification that finds `missing`."""
    def checkout(_url: str, root: Path, **_kwargs: object) -> Path:
        clone(root)
        return root

    def qualify(config: HostConfigSpec, _path: Path) -> dict[str, Any]:
        found = missing(config)
        return {"qualified": not found, "missing": found}

    monkeypatch.setattr(host.adapters, "checkout", checkout)
    monkeypatch.setattr(host, "qualify", qualify)
    monkeypatch.setattr(host, "dsn", lambda _config: "unused")  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host.Ledger, "install", lambda _ledger, **_: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    run = machine.run

    def worker(argv: Sequence[str]) -> str:
        if argv[-1] not in {"checkout", "qualify"} or argv[0] != "setpriv":
            return run(argv)
        machine.calls.append(argv[-1])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = host.main(list(argv[-3:]))
        if status:
            raise CommandFailed(Path(argv[0]).name, status, failure_tail(err.getvalue()))
        return out.getvalue().strip()
    machine.run = worker


def unprovisioned(config: HostConfigSpec) -> list[str]:
    return [f"checkout {repo}: not a Git work tree" for repo in config["routes"]
            if not host.checkout_path(config, repo).is_dir()]


def test_a_new_route_gets_its_checkout_before_qualify(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A route with no checkout on the host failed every deploy: only the operator's `praxis
    checkout` provisions one and `qualify` requires it. The deploy runs the candidate's own
    `checkout` as the worker first, so the new route is provisioned and the release activates."""
    machine = Host(tmp_path)
    as_worker(machine, monkeypatch, unprovisioned, lambda root: root.mkdir(parents=True))
    assert not host.checkout_path(machine.config, "example/app").exists()
    assert machine.published() == ["ok"]
    assert host.checkout_path(machine.config, "example/app").is_dir()
    assert machine.calls.index("checkout") < machine.calls.index("qualify")
    worker = next(line for line in machine.calls if line.startswith("setpriv") and "config check" in line)
    assert f"PATH={machine.root}/releases/" in worker  # the candidate's helper is found by its Git name


def test_a_qualify_refusal_names_the_route_and_reason(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A deploy refused by `qualify` once published only `CommandFailed: setpriv exited 1`. A route
    whose checkout cannot be provisioned, or whose protection is missing, is still a refusal (fail
    closed), and the published record names each route and why, in `qualify`'s own words."""
    machine = Host(tmp_path)

    def refuse(root: Path) -> None:
        raise host.Refusal(f"{root.name} has another origin")

    def missing(config: HostConfigSpec) -> list[str]:
        return [*unprovisioned(config), "protection: example/app: main requires no review"]

    as_worker(machine, monkeypatch, missing, refuse)
    summaries: list[str] = []
    assert deploy.main(machine.config, render=None, deployer=machine.deployer(),
                       publish=lambda _, summary, __: summaries.append(summary)) == 1
    assert summaries == ["deploy failed: CommandFailed: praxis-qualify exited 1: qualify refused: "
                         "checkout example/app: not a Git work tree; "
                         "checkout example/ops: not a Git work tree; "
                         "protection: example/app: main requires no review"]
    assert not (machine.root / "current").exists()
    logged = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["reason"] for line in logged if line["step"] == "checkout"] == [
        'CommandFailed: praxis-checkout exited 1: {"step": "checkout", "error": "Refusal: no routed '
        'repository could be provisioned"}']


@pytest.mark.parametrize(("failing", "named"), [
    (" config check", "deploy failed: InputFault: praxis-config-check exited 1: refused"),
    ("rev-parse", "deploy failed: CommandFailed: git exited 1: refused"),
])
def test_a_failed_deploy_record_names_the_failing_command(tmp_path: Path, failing: str, named: str) -> None:
    """The published record once said only `deploy failed: CommandFailed`, so monitoring and every
    reader of it could not tell which command failed without the host's journal. It carries the
    journal line's masked, bounded failure summary, the same failure the retry rule classifies."""
    fake = Host(tmp_path)
    fake.fail = {failing}
    summaries: list[str] = []
    assert deploy.main(fake.config, render=None, deployer=fake.deployer(),
                       publish=lambda _, summary, __: summaries.append(summary)) == 1
    assert summaries == [named]


def test_a_new_lock_builds_its_own_venv_and_prunes_to_current_and_previous(tmp_path: Path) -> None:
    host = Host(tmp_path)
    first = host.commit
    for number, commit in enumerate(("b" * 40, "c" * 40), start=2):
        host.commit, host.lock = commit, f"lock-{number}".encode()
        assert host.deploy() == ("ok", "1", commit)
    assert {Host.built_from(p) for p in (host.root / "releases").iterdir()} == {"b" * 40, "c" * 40}
    assert len(list((host.root / "venvs").iterdir())) == 2
    assert Host.built_from(host.root / "previous") == "b" * 40 and first not in str(host.calls)


def test_a_lock_that_does_not_match_its_pinned_digest_is_never_installed(tmp_path: Path) -> None:
    host = Host(tmp_path)
    host.served = b"tampered"
    assert host.published() == ["error"]
    assert not any(line.split()[0].endswith("/pip") for line in host.calls if line)
    assert not (host.root / "current").exists()


def test_a_release_that_fails_qualification_never_replaces_the_running_one(tmp_path: Path) -> None:
    host = Host(tmp_path)
    _ = host.deploy()
    first, host.commit = host.commit, "b" * 40
    host.fail = {" qualify"}
    with pytest.raises(CommandFailed):
        _ = host.deploy()
    assert Host.built_from(host.root / "current") == first
    assert not any("restart" in line for line in host.calls)


def test_deploy_installs_ledger_schema_before_swap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    machine = Host(tmp_path)
    current = machine.root / "current"
    installs: list[str | None] = []
    fail = False
    dsn = "test-worker-dsn"

    def install(ledger: host.Ledger, *, console_views_schema: str | None = None) -> None:
        assert ledger.dsn == dsn
        installs.append(Host.built_from(current))
        if fail:
            raise RuntimeError("schema install failed")

    def qualify(_config: HostConfigSpec, _path: Path) -> dict[str, Any]:
        return {"qualified": True, "missing": []}

    def worker_dsn(config: HostConfigSpec) -> str:
        assert config == machine.config
        return dsn

    monkeypatch.setattr(host, "qualify", qualify)
    monkeypatch.setattr(host, "dsn", worker_dsn)
    monkeypatch.setattr(host.Ledger, "install", install)

    def run(argv: Sequence[str]) -> str:
        result = machine.run(argv)
        if argv[-1] == "qualify":
            assert argv[:4] == ["setpriv", "--reuid=worker", "--regid=worker", "--init-groups"]
            status = host.main(argv[-3:])
            if status:
                raise CommandFailed("praxis", status, "qualification failed")
        return result

    deployer = machine.deployer()
    deployer.run = run
    statuses: list[str] = []
    assert deploy.main(machine.config, render=None, publish=lambda status, _, __: statuses.append(status),
                       deployer=deployer) == 0
    first = machine.commit
    assert installs == [None] and Host.built_from(current) == first

    machine.commit, fail = "b" * 40, True
    machine.calls.clear()
    assert deploy.main(machine.config, render=None, publish=lambda status, _, __: statuses.append(status),
                       deployer=deployer) == 1
    assert installs == [None, first]
    assert statuses == ["ok", "error"]
    assert Host.built_from(current) == first
    assert not any("systemctl restart" in command for command in machine.calls)


@pytest.mark.parametrize("failure", ["restarted", "no progress", "earlier generation", "unit link",
                                     "systemctl restart", "is-active", "daemon-reload"])
def test_any_failure_after_the_swap_restores_the_previous_release_and_holds_the_commit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    host = Host(tmp_path)
    first = host.commit
    _ = host.deploy()
    host.commit = "b" * 40
    if failure == "restarted":  # a new main PID within the window; the restored one stays put
        host.pids = iter([MAIN, OTHER, *[MAIN] * 100])
    elif failure == "no progress":
        host.fail_once = {" health"}
    elif failure == "earlier generation":  # healthy records, but not written by this activation
        host.stale = 1
    elif failure == "unit link":  # a filesystem error while linking the units, raised once
        swap, failed = deploy.swap, list[Path]()

        def link(path: Path, target: Path) -> None:
            if path.parent == host.units_dir and not failed:
                failed.append(path)
                raise PermissionError(path)
            swap(path, target)
        monkeypatch.setattr(deploy, "swap", link)
    else:
        host.fail_once = {failure}  # the rollback's own activation succeeds
    status, summary = host.deployer().deploy()
    assert (status, Host.built_from(host.root / "current")) == ("error", first)
    assert "rollback incomplete" not in summary  # the restored release proved healthy
    assert (host.release(host.commit) / ".held").exists()
    host.pids = iter([MAIN] * 100)
    assert host.deploy() == ("error", "0", first)


@pytest.mark.parametrize("caps", CAP_CHANGES)
@pytest.mark.parametrize("failure", ["daemon-reload", " health"])
def test_a_rollback_whose_restore_fails_still_holds_the_commit_and_reports_it(
        tmp_path: Path, failure: str, caps: str) -> None:
    """A restore step that fails, or a restored release that is not proven healthy. A candidate
    whose daemon-reload fails never has its caps loaded, and leaves the record open with the
    origin's units linked; the next run, once reloads work, loads the origin's caps, a cap only the
    candidate set included, and still holds the head. A candidate that fails its health had its
    caps loaded, then the origin's."""
    origin, candidate = CAP_CHANGES[caps]
    host = Host(tmp_path)
    if origin:
        host.spec["caps"] = origin
    _ = host.deploy()
    host.commit, host.fail = "b" * 40, {failure}
    _ = host.spec.pop("caps", None)
    if candidate:
        host.spec["caps"] = candidate
    status, summary = host.deployer().deploy()
    assert status == "error" and "rollback incomplete" in summary
    assert (host.release(host.commit) / ".held").exists()
    assert deploy.Activation.read(host.root) is not None
    if failure == "daemon-reload":
        assert host.loads == [directives(origin)]  # the first install's reload only
    else:
        assert host.loads[-2:] == [directives(candidate), directives(origin)]
    assert host.linked_caps() == directives(origin)
    host.fail = set()
    assert host.deploy() == ("error", "1", "a" * 40)
    assert "systemctl daemon-reload" in host.calls
    assert not deploy.Activation.path(host.root).exists()
    assert host.loaded == directives(origin)


def test_a_failed_first_install_leaves_no_release_running(tmp_path: Path) -> None:
    host = Host(tmp_path)
    host.pids = iter([MAIN, OTHER] * 50)
    status, _, current = host.deploy()
    assert (status, current) == ("error", None)
    assert f"systemctl disable --now {deploy.WORKER} {deploy.BEAT_TIMER}" in host.calls
    assert not (host.units_dir / deploy.WORKER).exists()


def test_the_worker_unit_takes_its_identity_from_config_and_keeps_its_sandbox(tmp_path: Path) -> None:
    host = Host(tmp_path)
    worker = deploy.units(host.config)[deploy.WORKER]
    assert "User=worker\nGroup=worker\n" in worker and "Slice=batch.slice\n" in worker
    assert "ProtectSystem=strict\n" in worker and "NoNewPrivileges=yes\n" in worker
    host.spec["service"] = {"ProtectSystem": "no"}
    with pytest.raises(ValueError, match="ProtectSystem"):
        _ = deploy.units(host.config)


def test_the_deploy_credential_can_only_read_its_source_repository(tmp_path: Path) -> None:
    host = Host(tmp_path)
    _ = host.deploy()
    grants = yaml.safe_load((host.root / "github-app.yaml").read_text())["github_app"]["modes"]
    assert grants["deploy"] == {"permissions": {"contents": "read"}, "repositories": ["host-config"]}
    fetch = next(line for line in host.calls if "--mode deploy" in line)
    # The helper by its Git name, as checkouts store it, found first in the running release's
    # scripts: never a release's path, which `prune` removes (2026-12-22).
    bin_dir = deploy.Deployer(host.config).bin
    assert fetch.startswith(f"env PATH={bin_dir}{os.pathsep}") and "credential.helper=github-app " in fetch
    host.spec["source"]["repository"] = "elsewhere/host-config"
    with pytest.raises(ValueError, match="deploy source"):
        _ = host.config


def test_the_contract_names_exactly_what_a_run_publishes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A registry row or alarm checked against `--contract` watches what the run really sends."""
    from nousergon_lib import fleet_check_result

    host, sent = Host(tmp_path), list[dict[str, Any]]()

    class CloudWatch:
        def put_metric_data(self, **request: Any) -> None:
            sent.append(request)

    class Boto3:
        def client(self, *_: object, **__: object) -> CloudWatch:
            return CloudWatch()

    def emit(envelope: dict[str, Any], **_: object) -> None:
        sent.append(envelope)

    def import_module(name: str) -> Boto3:
        assert name == "boto3"
        return Boto3()
    monkeypatch.setattr(deploy.importlib, "import_module", import_module)
    monkeypatch.setattr(fleet_check_result, "emit", emit)
    deploy.publisher(host.config)("ok", "deployed", "inactive")
    envelope, metric = sent
    declared = deploy.contract(host.config["heartbeat_metric"]["namespace"])
    bucket, key = fleet_check_result.RESEARCH_BUCKET, fleet_check_result.key_for(envelope["check_id"])
    assert declared["envelope"] == f"s3://{bucket}/{key}"
    assert envelope["check_id"] == declared["component_id"]
    assert envelope["cadence_minutes"] == declared["interval_minutes"]
    data = metric["MetricData"]
    named = [{"namespace": metric["Namespace"], "name": datum["MetricName"]} for datum in data]
    assert named == [declared["metric"]]
    assert [datum["Value"] for datum in metric["MetricData"]] == [1]
    assert envelope["findings"] == [{"key": "worker_started", "detail": "inactive"}]


#: A missing-data alarm on the deploy metric, as an operator's alarm definition states it.
ALARM = {"MetricName": deploy.METRIC, "Namespace": "Example/Infra", "Period": 3600, "EvaluationPeriods": 2,
         "TreatMissingData": "breaching", "Statistic": "Sum", "Threshold": 1, "ActionsEnabled": True,
         "AlarmActions": ["example-alerts-topic"], "OKActions": []}


@pytest.mark.parametrize(("change", "mismatch"), [
    ({}, None),
    ({"Namespace": "Other/Infra"}, "Namespace"),
    ({"TreatMissingData": "notBreaching"}, "TreatMissingData"),
    ({"Period": 60, "EvaluationPeriods": 1}, "window"),
    ({"Period": None}, "Period x EvaluationPeriods"),
    ({"ActionsEnabled": False}, "ActionsEnabled"),
    ({"AlarmActions": []}, "AlarmActions"),
])
def test_an_alarm_that_does_not_page_on_the_contract_metric_going_missing_is_refused(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], change: dict[str, Any],
        mismatch: str | None) -> None:
    """An alarm that watches another metric, treats missing data as fine, or fires inside one healthy
    interval never pages for a stopped deploy, or pages for a healthy one."""
    from praxis import host

    alarm = tmp_path / "alarm.json"
    stated = {key: value for key, value in {**ALARM, **change}.items() if value is not None}
    _ = alarm.write_text(json.dumps(stated))
    code = host.main(["deploy", "--contract", "--namespace", "Example/Infra", "--alarm", str(alarm)])
    report = json.loads(capsys.readouterr().out)
    assert (code, report["ok"]) == ((0, True) if mismatch is None else (1, False))
    assert [line.split(":")[0] for line in report["mismatches"]] == ([mismatch] if mismatch else [])


@pytest.mark.parametrize("caps", [CAPS, {"worker": CAPS["worker"]}, None], ids=["all", "worker only", "none"])
def test_each_unit_renders_its_own_cap_and_a_unit_without_one_renders_none(
        tmp_path: Path, caps: dict[str, dict[str, str]] | None) -> None:
    host = Host(tmp_path)
    if caps is not None:
        host.spec["caps"] = caps
    rendered = deploy.units(host.config)
    assert {unit: [line for line in rendered[unit].splitlines() if line.startswith("Memory")]
            for unit in CAPPED.values()} == directives(caps)
    for unit in CAPPED.values():  # a cap bounds the [Service] section, where systemd reads it
        assert all(rendered[unit].index(line) > rendered[unit].index("[Service]")
                   for line in rendered[unit].splitlines() if line.startswith("Memory"))


SYNTAX = f"deploy.caps.deploy.high: {SIZE_REFUSAL}"
CEILING = f"deploy.caps.deploy: a unit's memory cap is above the {CAP_CEILING} ceiling"


@pytest.mark.parametrize(("cap", "refusal"), [
    *[({"high": value, "max": "4G"}, SYNTAX)
      for value in ("infinity", "50%", "1.5G", "2P", "0", "2 G", "2g", str(2**64 - 2), "1" * 14, "9" * 4301)],
    ({"high": 2048, "max": "4G"}, "deploy.caps.deploy.high: Input should be a valid string"),
    ({"high": "1G"}, "deploy.caps.deploy.max: Field required"),
    ({"high": "1G", "max": "4G", "hostile-key-text": "1G"},
     "deploy.caps.deploy: unknown key in deploy.caps.deploy"),
    ({"high": "1G", "max": str(2**40 + 1)}, CEILING),
    ({"high": "1G", "max": "1025G"}, CEILING),
], ids=["infinity", "percentage", "fraction", "unsupported suffix", "zero", "inner blank",
        "lower-case suffix", "page-counter maximum", "fourteen digits", "4301 digits", "bare number",
        "partial cap", "unknown key", "one byte past the ceiling", "ceiling by suffix"])
def test_a_cap_the_kernel_would_not_enforce_as_written_is_refused(
        tmp_path: Path, cap: dict[str, object], refusal: str) -> None:
    """A cap of `infinity`, a percentage, a size the kernel reads as no limit, a digit string too
    long to convert, a missing bound or an unknown key. The refusal names the field and the rule,
    never the rejected value or key."""
    host = Host(tmp_path)
    host.spec["caps"] = {"deploy": cap}
    with pytest.raises(ValueError) as refused:
        _ = validated(HOST_CONFIG, host.document)
    assert str(refused.value) == refusal


@pytest.mark.parametrize("hostile", ["duplicate key", "4301 unquoted digits"])
def test_a_config_that_does_not_parse_is_refused_without_its_key_or_value(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], hostile: str) -> None:
    """The real file through the real loader: `config check` and the candidate build both read it
    with `host.load`. A repeated key's name or an over-long integer's conversion error would reach
    stderr and the deploy log; only the failure's type and position do."""
    fake = Host(tmp_path)
    secret, digits = "hostile-key-text", "9" * 4301
    fake.spec["caps"] = {"worker": {"high": "3G", "max": "PLACEHOLDER", secret: "1"}}
    text = yaml.safe_dump(fake.document)
    if hostile == "duplicate key":
        line = next(line for line in text.splitlines(keepends=True) if secret in line)
        text = text.replace(line, line * 2)
    else:
        text = text.replace("PLACEHOLDER", digits)
    path = tmp_path / "config.yaml"
    _ = path.write_text(text)
    assert host.main(["--config", str(path), "config", "check"]) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    kind = "DuplicateKeyError" if hostile == "duplicate key" else "ValueError"
    assert error.startswith(f"host configuration unreadable: {kind}")
    with pytest.raises(ValueError) as refused:
        _ = host.load(path)
    logged = failure_summary(refused.value)  # what `deploy` logs for a candidate build it refuses
    for text_out in (error, str(refused.value), logged):
        assert secret not in text_out and "9999" not in text_out and "4301" not in text_out
    assert logged == f"ValueError: {error}"


def test_an_unknown_unit_in_caps_is_refused_without_its_name(tmp_path: Path) -> None:
    host = Host(tmp_path)
    host.spec["caps"] = {"hostile-unit-text": CAPS["worker"]}
    with pytest.raises(ValueError) as refused:
        _ = validated(HOST_CONFIG, host.document)
    assert str(refused.value) == "deploy.caps: unknown key in deploy.caps"


def test_a_cap_at_the_ceiling_is_rendered(tmp_path: Path) -> None:
    host = Host(tmp_path)
    host.spec["caps"] = {"deploy": {"high": "1G", "max": CAP_CEILING}}
    assert f"MemoryMax={CAP_CEILING}\n" in deploy.units(host.config)[deploy.DEPLOY]


def test_the_floors_themselves_load(tmp_path: Path) -> None:
    host = Host(tmp_path)
    host.spec["caps"] = {unit: dict(floors) for unit, floors in CAP_FLOORS.items()}
    for unit, floors in CAP_FLOORS.items():
        rendered = deploy.units(host.config)[CAPPED[unit]]
        assert f"MemoryHigh={floors['high']}\nMemoryMax={floors['max']}\n" in rendered


@pytest.mark.parametrize(("unit", "cap", "key"), [
    ("deploy", {"high": "1", "max": "1"}, "high"),
    ("deploy", {"high": str(1024 * 1048576 - 1), "max": "1536M"}, "high"),
    ("deploy", {"high": "1G", "max": str(1536 * 1048576 - 1)}, "max"),
    ("beat", {"high": "1", "max": "1"}, "high"),
    ("beat", {"high": str(64 * 1048576 - 1), "max": "64M"}, "high"),
], ids=["deploy one byte", "deploy high below", "deploy max below", "beat one byte", "beat high below"])
def test_a_deploy_or_beat_cap_below_its_floor_is_refused(
        tmp_path: Path, unit: str, cap: dict[str, str], key: Literal["high", "max"]) -> None:
    """A one-byte cap rounds to zero pages and kills the unit on every start; a deploy cap under the
    measured build peak would throttle or kill the unit that recovers an activation."""
    host = Host(tmp_path)
    host.spec["caps"] = {unit: cap}
    with pytest.raises(ValueError) as refused:
        _ = validated(HOST_CONFIG, host.document)
    floor = CAP_FLOORS[unit][key]
    expected = f"the {unit} unit's memory cap has {key} below its {floor} floor"
    assert str(refused.value) == f"deploy.caps.{unit}: {expected}"


ROOM = f"deploy.caps.worker: high is below runner.slot_memory_mib plus the {SERVE_ALLOWANCE} serve allowance"


@pytest.mark.parametrize(("slot_mib", "cap", "accepted"), [
    (128, {"high": "256M", "max": "256M"}, True),
    (1024, {"high": "1152M", "max": "2G"}, True),
    (128, {"high": str(256 * 1048576 - 1), "max": "4G"}, False),
    (128, {"high": "1", "max": "4G"}, False),
    (1024, {"high": "1G", "max": "4G"}, False),
    (129, {"high": "256M", "max": "256M"}, False),
], ids=["at the room", "above the room", "one byte short", "one byte", "one slot short",
        "room grows past the cap"])
def test_a_worker_cap_below_slot_memory_mib_plus_the_serve_allowance_is_refused(
        tmp_path: Path, slot_mib: int, cap: dict[str, str], accepted: bool) -> None:
    """A worker capped below one slot and serve is throttled (`high`) or killed (`max`) as its first
    slot starts, on every restart; a `high` of one byte rounds to zero pages and throttles every
    charge. `max` is never below `high`, so holding `high` to the room holds both."""
    host = Host(tmp_path)
    host.spec["caps"] = {"worker": cap}
    document = {**host.document, "runner": {**cast(dict[str, object], host.document["runner"]),
                                            "slot_memory_mib": slot_mib}}
    if accepted:
        rendered = deploy.units(validated(HOST_CONFIG, document))[deploy.WORKER]
        assert f"MemoryHigh={cap['high']}\nMemoryMax={cap['max']}\n" in rendered
    else:
        with pytest.raises(ValueError) as refused:
            _ = validated(HOST_CONFIG, document)
        assert str(refused.value) == ROOM


@pytest.mark.parametrize(("high", "accepted"), [("3G", False), ("2049M", False), ("2147483649", False),
                                                ("2G", True), ("2048M", True), ("2097152K", True)])
def test_a_cap_with_high_above_max_is_refused_across_suffixes(
        tmp_path: Path, high: str, accepted: bool) -> None:
    """Compared as bytes, so a mix of suffixes is neither refused nor passed by its spelling."""
    host = Host(tmp_path)
    host.spec["caps"] = {"beat": {"high": high, "max": "2G"}}
    if accepted:
        assert f"MemoryHigh={high}\nMemoryMax=2G\n" in deploy.units(host.config)[deploy.BEAT]
    else:
        with pytest.raises(ValueError, match=r"^deploy\.caps\.beat: a unit's memory cap has high above max$"):
            _ = validated(HOST_CONFIG, host.document)


@pytest.mark.parametrize("directive", ["MemoryHigh", "MemoryMax"])
def test_a_worker_cap_also_set_in_the_service_map_is_refused(tmp_path: Path, directive: str) -> None:
    """Two homes for the worker's cap: the unit would load whichever line systemd reads last."""
    host = Host(tmp_path)
    host.spec["service"] = {**host.spec["service"], directive: "4G"}
    # Release A: the map alone still loads, so a configuration not yet moved to caps renders.
    assert f"{directive}=4G" in deploy.units(host.config)[deploy.WORKER]
    host.spec["caps"] = {"worker": CAPS["worker"]}
    with pytest.raises(ValueError, match=rf"^deploy: caps\.worker and service both set {directive}$"):
        _ = validated(HOST_CONFIG, host.document)
    host.spec["caps"] = {"deploy": CAPS["deploy"]}  # only the worker has a service map
    assert f"{directive}=4G" in deploy.units(host.config)[deploy.WORKER]


def fetched(fake: Host, document: dict[str, Any]) -> deploy.Deployer:
    """A deployer of the running configuration whose fetched checkout holds `document`."""
    path = fake.checkout / "praxis/config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(yaml.safe_dump(document))
    return fake.deployer()


def test_an_older_deployer_reads_the_pin_of_a_config_with_keys_it_does_not_know(tmp_path: Path) -> None:
    """The deployer is the running release; the configuration it fetches may be written for a newer
    one. A key this release does not know, at the top level, nested in another section or beside the
    pin in `deploy`, never blocks the deploy that would install the release that knows it."""
    fake = Host(tmp_path)
    document = fake.document
    deploy_section = cast(dict[str, Any], document["deploy"])
    newer = {**document, "a_section_from_a_newer_release": {"required": True},
             "interfaces": {**cast(dict[str, Any], document["interfaces"]),
                            "a_nested_key_from_a_newer_release": "x"},
             "deploy": {**deploy_section, "a_deploy_key_from_a_newer_release": 1}}
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        _ = HOST_CONFIG.validate_python(newer)  # this release's full schema refuses the file
    config, pin = fetched(fake, newer).source()
    assert config == fake.checkout / "praxis/config.yaml"
    assert pin == deploy_section["release"]
    # A revert is the mirror: a newer deployer fetching a configuration that lacks a key it requires.
    older = {key: value for key, value in document.items() if key != "interfaces"}
    with pytest.raises(ValueError, match="Field required"):
        _ = HOST_CONFIG.validate_python(older)
    assert fetched(fake, older).source()[1] == deploy_section["release"]


@pytest.mark.parametrize("malformed", ["lock not hex", "version not a version", "unknown pin key",
                                       "pin missing", "no deploy section"])
def test_a_malformed_pin_is_still_refused(tmp_path: Path, malformed: str) -> None:
    """Only keys outside the pin are ignored: the pin itself keeps its closed, strict shape."""
    fake = Host(tmp_path)
    document = fake.document
    section = cast(dict[str, Any], document["deploy"])
    release = cast(dict[str, Any], section["release"])
    match malformed:
        case "lock not hex":
            section["release"] = {**release, "lock_sha256": "z" * 64}
        case "version not a version":
            section["release"] = {**release, "version": 1.0}
        case "unknown pin key":
            section["release"] = {**release, "channel": "beta"}
        case "pin missing":
            del section["release"]
        case _:
            del document["deploy"]
    with pytest.raises(ValueError, match="deploy"):
        _ = fetched(fake, document).source()
