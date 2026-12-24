"""`praxis deploy`: reconcile this host with the operator's configuration repository (GitOps pull).

A release is `<root>/releases/<digest>`, content-addressed as Nix store paths and container image
digests are: `digest` is the SHA-256 of exactly what the release is built from, the configuration
directory and the Praxis pin in it, so a commit to the configuration repository that changes
neither names the running release and changes nothing on the host. A release holds that directory,
the systemd units its Praxis renders, and `venv`, a link to the virtualenv built once per Praxis
host lock. The lock is a Praxis release asset (`LOCK`: every transitive pin with its hash, the
wheel's own included); the configuration pins only its version and SHA-256. A new release is qualified as
the worker, then activated under a write-ahead activation record (`<root>/activation.json`, written
atomically before either pointer moves): it names the release being left (`from`), the one being
started (`to`) and the `previous` link it replaces. Then `previous` and `current` are swapped
(each a rename over a link), the units reloaded, the worker restarted and proven healthy, and the
record closed last. A release that changes only keys a running worker takes between claims
(`records.APPLY`, judged by `host.reload_plan`), on the same Praxis and the same rendered units, is
activated by `systemctl reload` instead (the worker unit's `ExecReload`, SIGHUP to serve, as nginx
and PostgreSQL reload): no slot drains, and serve's own record confirms the new file is in force.
While a record is open it is the only home of the predecessor: any run that finds one first
settles it, finishing that activation from it or, once `to` is held, rolling back to `from`
(or removing a first install), attempting every restore step even when one fails; nothing
is pruned until it is closed. Settling only restores a consistent host and never ends the run: the
run then reconciles to the head it fetched, and reports success in one place only, for a worker
observed live on exactly that head's release. A run with nothing to activate whose worker is
inactive or failed (a stop job, such as one a `Requires=` dependency's restart propagates, is never
undone by `Restart=`) starts it once and proves it healthy as an activation does. Each step writes
one JSON line naming the commit fetched and the release digest; each run publishes the signals
`contract` names, a started worker included.

A run that fails to reach an input the host does not run records it (`<root>/attempt.json`,
`Attempt`). The next run with the same input repeats nothing, writes nothing and publishes nothing,
and exits failed, so the recorded failure stays red without being counted again: never for an input
fault (`InputFault`, a refused pin or configuration: the same input fails the same way), and for a
transient one until the timer's period, doubled for each consecutive failure, has passed (at most
an hour). A new pin, a configuration change or `--retry` runs at once.

The deployer is the running release, and the configuration it fetches may be written for a newer
or older one. So it reads one thing from that file, the pin (`deploy.release`, `host.pin`), and
ignores every other key: a field outside the pin never blocks a deploy. The candidate release
validates the whole file as the worker (`config check`, `qualify`) before it can activate, where an
unknown key is still a refusal.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, TypedDict, cast

import yaml
from nousergon_lib.host_release import deploy_lock, linked

from praxis.process import (
    CHECKOUT,
    CONFIG_CHECK,
    QUALIFY,
    CommandFailed,
    credential_helper,
    failure_summary,
    failure_tail,
)
from praxis.records import CAP_DIRECTIVES, DEPLOY_MODE, Deploy, HostConfigSpec, UnitCap, app_grants
from praxis.records import DeployRelease as Release
from praxis.release_channel import HOST_LOCK as LOCK
from praxis.release_channel import installed_releases

WORKER = "praxis.service"
DEPLOY = "praxis-deploy.service"
TIMER = "praxis-deploy.timer"
BEAT = "praxis-beat.service"
BEAT_TIMER = "praxis-beat.timer"
TIMERS = (TIMER, BEAT_TIMER)
#: The worker's PATH after its release's scripts, in its unit and wherever a deploy runs as it.
SYSTEM_PATH: Final = "/usr/local/bin:/usr/bin:/bin"
#: The signals each run publishes, owned here; an operator's registry row and alarm are checked
#: against `contract` (`praxis deploy --contract`). A restart waits for the worker to drain, so a
#: healthy deploy can run past the timer's five minutes; the envelope is stale only past
#: `INTERVAL_MINUTES`. `METRIC` is sent only for a run that ends with the head observed live. A run
#: that had to start a worker it found inactive says so once, as the envelope's `worker_started`
#: finding.
CHECK_ID: Final = "praxis_deploy"
INTERVAL_MINUTES: Final = 90
METRIC: Final = "praxis_deploy_ok"
#: The deploy timer's period (`OnUnitInactiveSec`), its `RandomizedDelaySec` with slack, and the
#: longest a transient failure on one input defers the next attempt of it (`Attempt.due`).
PERIOD_SECONDS: Final = 300
JITTER_SECONDS: Final = 60
BACKOFF_CAP_SECONDS: Final = 3600
#: The worker's `ActiveState` values a steady run starts it from: stopped, or stopped by a failure.
STOPPED: Final = frozenset({"inactive", "failed"})
#: How long a reload may take to be confirmed (serve takes it at the top of its next loop, after any
#: tick in hand) and how often it is looked for. The bound is a tick's own deadline
#: (`host.TICK_DEADLINE_SECONDS`): a tick running past it is stuck, and the reload is then a failed
#: activation, rolled back as any other.
RELOAD_CONFIRM_SECONDS: Final = 1800.0
RELOAD_POLL_SECONDS: Final = 5.0


class ContractMetric(TypedDict):
    namespace: str
    name: str


class Contract(TypedDict):
    component_id: str
    envelope: str
    interval_minutes: int
    metric: ContractMetric


def contract(namespace: str) -> Contract:
    """The identifiers each run publishes under, as an operator's registry row and alarm name them;
    `namespace` is the host's `heartbeat_metric.namespace`."""
    from nousergon_lib.fleet_check_result import RESEARCH_BUCKET, key_for
    return {"component_id": CHECK_ID, "envelope": f"s3://{RESEARCH_BUCKET}/{key_for(CHECK_ID)}",
            "interval_minutes": INTERVAL_MINUTES, "metric": {"namespace": namespace, "name": METRIC}}


def alarm_mismatches(alarm: dict[str, Any], declared: Contract) -> list[str]:
    """Each way a CloudWatch alarm definition (`describe-alarms` / `put-metric-alarm` JSON) fails to
    page on the contract's metric going missing, one line each; empty when it does. It must watch
    the metric, treat missing data as breaching, span more than one run interval, and have actions
    enabled with a target. The contract declares no recovery notice, so `OKActions` is free. A key
    the definition lacks is a mismatch, never a pass."""
    expected = {"MetricName": declared["metric"]["name"], "Namespace": declared["metric"]["namespace"],
                "TreatMissingData": "breaching"}
    problems = [f"{key}: alarm {alarm.get(key)!r}, contract {value!r}"
                for key, value in expected.items() if alarm.get(key) != value]
    if alarm.get("ActionsEnabled") is not True:  # a disabled alarm changes state and pages nobody
        problems.append(f"ActionsEnabled: alarm {alarm.get('ActionsEnabled')!r}, required True")
    actions = alarm.get("AlarmActions")
    if not (isinstance(actions, list) and actions):
        problems.append(f"AlarmActions: alarm {actions!r}, required at least one target")
    period, periods = alarm.get("Period"), alarm.get("EvaluationPeriods")
    if not (isinstance(period, int) and isinstance(periods, int)):
        problems.append(f"Period x EvaluationPeriods: alarm {period!r} x {periods!r} is not a window")
    elif period * periods <= declared["interval_minutes"] * 60:
        problems.append(f"window: alarm {period * periods}s, contract interval "
                        f"{declared['interval_minutes'] * 60}s; a healthy run would page")
    return problems


def describe(namespace: str, alarm: Path | None) -> int:
    """`praxis deploy --contract [--alarm FILE]`: print the contract, or, with an alarm definition,
    `{ok, mismatches, contract}`; non-zero when the alarm does not watch the contract's metric."""
    declared = contract(namespace)
    if alarm is None:
        print(json.dumps(declared, sort_keys=True))
        return 0
    problems = alarm_mismatches(json.loads(alarm.read_text()), declared)
    print(json.dumps({"ok": not problems, "mismatches": problems, "contract": declared}, sort_keys=True))
    return 1 if problems else 0


#: Directives the rendered worker unit sets itself, so an operator's `unit`/`service` cannot
#: replace its identity, command or sandbox. Ordering and dependencies (`After`, `Requires`) add.
SET = frozenset({"Description", "Type", "User", "Group", "WorkingDirectory", "Environment",
                 "ExecStart", "ExecReload", "Restart", "RestartSec", "KillMode", "LimitCORE",
                 "NoNewPrivileges", "PrivateTmp", "ProtectSystem", "ProtectHome", "ReadWritePaths",
                 "ProtectKernelModules", "LockPersonality", "RestrictRealtime"})

#: The release layout `build` makes, hashed into every digest: a change to what a release holds for
#: the same inputs bumps it, so no release built under the old layout is reused.
LAYOUT: Final = b"praxis-release/1"
#: A release name's length: a SHA-256 hex digest, never a 40-character commit.
DIGEST_LENGTH: Final = hashlib.sha256().digest_size * 2
#: Not part of a release: a configuration directory at the checkout's root never carries the
#: repository's own metadata, which changes on every fetch.
EXCLUDED: Final = frozenset({".git"})


def ignored(_directory: str, names: list[str]) -> set[str]:
    """`shutil.copytree`'s ignore callback: the names `EXCLUDED` keeps out of a release."""
    return {name for name in names if name in EXCLUDED}


def digest(folder: Path, pin: Release) -> str:
    """Pure. The release's content address: the SHA-256 over `LAYOUT`, the Praxis pin (version and
    lock SHA-256: the virtualenv and the Praxis that renders the units) and every entry `build`
    copies from `folder` (relative path, kind, executable bit, file bytes), in sorted order and
    length-prefixed so no two trees share an encoding. Symlinks are followed, as the copy follows
    them."""
    hasher = hashlib.sha256()

    def frame(value: bytes) -> None:
        hasher.update(len(value).to_bytes(8, "big") + value)
    for value in (LAYOUT, pin["version"].encode(), pin["lock_sha256"].encode()):
        frame(value)

    def walk(directory: Path, relative: str) -> None:
        names = sorted(name for name in os.listdir(directory) if name not in EXCLUDED)
        for name in names:
            path, entry = directory / name, f"{relative}{name}"
            if path.is_dir():
                frame(b"d" + entry.encode())
                walk(path, entry + "/")
            else:
                executable = b"x" if path.stat().st_mode & stat.S_IXUSR else b"-"
                frame(b"f" + executable + entry.encode())
                frame(path.read_bytes())
    walk(folder, "")
    return hasher.hexdigest()


#: One reconciliation at a time per host: a run holds `<root>/.deploy.lock` from the fetch through
#: rollback and pruning. Another run waits this long (a healthy deploy can drain the worker for most
#: of an hour), then exits `BUSY` (sysexits EX_TEMPFAIL) without publishing: the holder publishes.
LOCK_WAIT_SECONDS: Final = 3600.0
BUSY: Final = 75

Run = Callable[[Sequence[str]], str]
#: Publish a run's status, summary and the reason it started an inactive worker (None: it did not).
Publish = Callable[[str, str, str | None], None]


def run_command(argv: Sequence[str]) -> str:
    """A command's stdout; a non-zero exit raises `CommandFailed` with its masked stderr tail."""
    done = subprocess.run(list(argv), capture_output=True, text=True, check=False)
    if done.returncode:
        raise CommandFailed(Path(argv[0]).name, done.returncode, failure_tail(done.stderr))
    return done.stdout.strip()


def publisher(config: HostConfigSpec) -> Publish:
    """The run's signals, as `contract` names them: the check envelope the console renders (a
    started worker is its `worker_started` finding), and, for a run that ends with main running, one
    `METRIC` datapoint in the heartbeat namespace. An off-host alarm on that metric's absence pages
    for a deploy that fails or stops running, even with the host down."""
    def publish(status: str, summary: str, started: str | None) -> None:
        from nousergon_lib.fleet_check_result import emit_result  # pyright: ignore[reportUnknownVariableType]
        findings = [] if started is None else [{"key": "worker_started", "detail": started}]
        _ = emit_result(check_id=CHECK_ID, label="Praxis deploy", status=status, summary=summary,
                        cadence_minutes=INTERVAL_MINUTES, findings=findings)
        if status == "ok":
            boto3: Any = importlib.import_module("boto3")
            boto3.client("cloudwatch", region_name=config["region"]).put_metric_data(
                Namespace=config["heartbeat_metric"]["namespace"],
                MetricData=[{"MetricName": METRIC, "Value": 1, "Unit": "Count"}])
    return publish


def section(config: HostConfigSpec) -> Deploy:
    if "deploy" not in config:
        raise ValueError("the host configuration has no deploy section")
    return config["deploy"]


def memory(cap: UnitCap | None) -> str:
    """A unit's configured memory cap as its [Service] directives; none when it has no cap."""
    if cap is None:
        return ""
    return "".join(f"{directive}={cap[key]}\n" for key, directive in CAP_DIRECTIVES.items())


def units(config: HostConfigSpec) -> dict[str, str]:
    """Pure. The worker, deploy and beat units, each running the configuration file in `current`
    and bounded by its `caps` entry."""
    spec = section(config)
    name = Path(spec["source"]["config"]).name
    if clash := sorted((spec.get("unit", {}).keys() | spec.get("service", {}).keys()) & SET):
        raise ValueError("deploy directives Praxis sets may not be configured: " + ", ".join(clash))
    root, home = spec["root"], spec["home"]
    praxis = f"{root}/current/venv/bin/praxis --config {root}/current/config/{name}"
    sandbox = ("NoNewPrivileges=yes\nPrivateTmp=yes\nProtectSystem=strict\nProtectHome=yes\n"
               "ProtectKernelModules=yes\nLockPersonality=yes\nRestrictRealtime=yes\n")
    extra_unit = "".join(f"{k}={v}\n" for k, v in spec.get("unit", {}).items())
    extra_service = "".join(f"{k}={v}\n" for k, v in spec.get("service", {}).items())
    caps = spec.get("caps", {})
    return {
        WORKER: (
            "[Unit]\nDescription=Praxis worker: claims ready items and runs them in its slots\n"
            f"After=network-online.target\nWants=network-online.target\n{extra_unit}\n"
            f"[Service]\nType=simple\nUser={spec['user']}\nGroup={spec['group']}\nWorkingDirectory={home}\n"
            f"Environment=HOME={home} PATH={root}/current/venv/bin:{SYSTEM_PATH}\n"
            f"ExecStart={praxis} serve\nRestart=always\nRestartSec=60\n"
            # Reload signals serve only; it takes a reloadable change between claims (`host.reloaded`).
            "ExecReload=/bin/kill -HUP $MAINPID\n"
            # Stop signals serve only; it asks each slot to finish its item, then exit.
            f"KillMode=mixed\nLimitCORE=0\n{sandbox}ReadWritePaths={home} {config['state_root']}\n"
            f"{memory(caps.get('worker'))}{extra_service}\n[Install]\nWantedBy=multi-user.target\n"),
        DEPLOY: (
            "[Unit]\nDescription=Reconcile Praxis with the operator's configuration repository\n"
            "After=network-online.target\nWants=network-online.target\n\n"
            f"[Service]\nType=oneshot\nExecStart={praxis} deploy\nTimeoutStartSec=2h\n"
            "CacheDirectory=praxis-deploy\nEnvironment=HOME=/var/cache/praxis-deploy\n"
            f"{sandbox}ReadWritePaths={root} {spec['source']['checkout']} /etc/systemd/system {home} "
            f"{config['state_root']}\n{memory(caps.get('deploy'))}"),
        BEAT: (
            "[Unit]\nDescription=Praxis liveness: the heartbeat metric while serve's record is fresh\n\n"
            f"[Service]\nType=oneshot\nUser={spec['user']}\nGroup={spec['group']}\nWorkingDirectory={home}\n"
            f"Environment=HOME={home}\nExecStart={praxis} beat\nTimeoutStartSec=50\n{sandbox}"
            f"{memory(caps.get('beat'))}"),
        BEAT_TIMER: ("[Unit]\nDescription=Praxis liveness every minute\n\n"
                     "[Timer]\nOnActiveSec=60\nOnUnitActiveSec=60\nAccuracySec=5\n\n"
                     "[Install]\nWantedBy=timers.target\n"),
        TIMER: ("[Unit]\nDescription=Reconcile Praxis every five minutes\n\n"
                f"[Timer]\nOnBootSec=2min\nOnUnitInactiveSec={PERIOD_SECONDS}s\nRandomizedDelaySec=30\n\n"
                "[Install]\nWantedBy=timers.target\n"),
    }


def complete(release: Path) -> bool:
    """Whether `release` holds everything `build` stages: its configuration, its rendered units and
    a virtualenv link that still resolves (prune removes the venv of a release it keeps only as a
    held mark)."""
    return ((release / "config").is_dir() and (release / "systemd").is_dir()
            and (release / "venv" / "bin").is_dir())


def swap(link: Path, target: Path) -> None:
    """Point `link` at `target` atomically and durably: a rename over the old link, then the
    directory synced so the rename survives a power loss."""
    staged = link.with_name(link.name + ".new")
    staged.unlink(missing_ok=True)
    staged.symlink_to(target)
    _ = staged.replace(link)
    sync(link.parent)


def point(link: Path, target: Path | None) -> None:
    """`swap`, or remove `link` when there is no target."""
    if target is None:
        link.unlink(missing_ok=True)
        sync(link.parent)
    else:
        swap(link, target)


def sync(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable(path: Path, body: dict[str, Any]) -> None:
    """Persist a record atomically: a synced temporary file renamed over it, its directory synced."""
    staged = path.with_name(path.name + ".new")
    with staged.open("w") as handle:
        _ = handle.write(json.dumps(body, sort_keys=True))
        handle.flush()
        os.fsync(handle.fileno())
    _ = staged.replace(path)
    sync(path.parent)


class InputFault(CommandFailed):
    """A failure the same input repeats: a lock that does not match its pinned SHA-256, or a
    configuration its own release's `config check` refuses. A `ValueError` (a pin or configuration
    refused) is one too; a held release is one by its mark."""


Fault = Literal["input", "transient"]


def fault(failure: BaseException) -> Fault:
    """Pure. Whether the same input would fail again: only the known deterministic failures are
    input faults; anything else (a download, systemctl, the health window, an unknown exception) is
    transient, retried with a growing wait (`Attempt.due`)."""
    return "input" if isinstance(failure, (InputFault, ValueError)) else "transient"


@dataclass(frozen=True)
class Attempt:
    """The last failed attempt to reach an input this host does not run (`<root>/attempt.json`):
    the input (a release digest, which is the configuration directory and Praxis pin it is built
    from, or `commit <sha>` for a head whose pin could not be read), when it failed, why, whether
    the same input repeats it (`fault`) and how many attempts in a row failed on it. A run that
    reaches `ok` removes it."""
    input: str
    at: float
    reason: str
    fault: Fault
    failures: int

    @staticmethod
    def path(root: Path) -> Path:
        return root / "attempt.json"

    @classmethod
    def read(cls, root: Path) -> Attempt | None:
        """The recorded failure, or None. An unreadable record is none: the next run deploys and
        writes a readable one, so a damaged file costs at most one repeat, never a deploy."""
        try:
            data = json.loads(cls.path(root).read_text())
            kind = data["fault"]
            if kind not in ("input", "transient"):
                return None
            return cls(str(data["input"]), float(data["at"]), str(data["reason"]), kind,
                       int(data["failures"]))
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def write(self, root: Path) -> None:
        durable(self.path(root), {"input": self.input, "at": self.at, "reason": self.reason,
                                  "fault": self.fault, "failures": self.failures})

    def due(self) -> float | None:
        """When this input may be attempted again: never (None) for an input fault; for transient
        ones the timer's period doubled for each consecutive failure after the first, at most
        `BACKOFF_CAP_SECONDS`, less the timer's jitter so a due run is not skipped by seconds."""
        if self.fault == "input":
            return None
        wait = min(PERIOD_SECONDS * 2 ** (self.failures - 1), BACKOFF_CAP_SECONDS)
        return self.at + wait - JITTER_SECONDS

    @classmethod
    def forget(cls, root: Path) -> None:
        cls.path(root).unlink(missing_ok=True)

    def stamp(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.at))


class Unchanged(Exception):
    """This run's input is the last failed attempt's and not yet due: nothing is repeated, written,
    published or counted, and the run exits with that attempt's outcome, failed."""

    def __init__(self, attempt: Attempt, due: float | None) -> None:
        wait = "" if due is None else time.strftime("; next attempt after %Y-%m-%dT%H:%M:%SZ",
                                                     time.gmtime(due))
        super().__init__(f"unchanged since failed attempt at {attempt.stamp()}: {attempt.reason}{wait}")
        self.attempt = attempt


@dataclass(frozen=True)
class Activation:
    """The write-ahead record of one activation: the release `current` named before it (`origin`,
    None for a first install), the `previous` link it replaces (`prior`) and the release it starts
    (`target`). It is the undo and redo image together: a run that finds it open finishes the
    activation forward or restores both links from it, never from what the links say now."""
    target: Path
    origin: Path | None
    prior: Path | None
    started_at: str

    @staticmethod
    def path(root: Path) -> Path:
        return root / "activation.json"

    @classmethod
    def read(cls, root: Path) -> Activation | None:
        """The open record, or None. An unreadable record raises: never guessed around."""
        try:
            data = json.loads(cls.path(root).read_text())
        except FileNotFoundError:
            return None

        def release(key: str) -> Path | None:
            return None if data[key] is None else Path(data[key])
        try:
            return cls(Path(data["to"]), release("from"), release("previous"), str(data["started_at"]))
        except (KeyError, TypeError) as malformed:
            raise ValueError(f"{cls.path(root)} is not an activation record: {malformed!r}") from malformed

    def write(self, root: Path) -> None:
        durable(self.path(root), {"from": self.origin and str(self.origin), "to": str(self.target),
                                  "previous": self.prior and str(self.prior), "started_at": self.started_at})

    @classmethod
    def close(cls, root: Path) -> None:
        cls.path(root).unlink()
        sync(root)


def download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return bytes(response.read())


class StaleRelease(CommandFailed):
    """The worker is healthy but runs another release than `current` links."""


@dataclass
class Deployer:
    config: HostConfigSpec
    run: Run = run_command
    units_dir: Path = Path("/etc/systemd/system")
    sleep: Callable[[float], None] = time.sleep
    fetch_url: Callable[[str], bytes] = download
    #: The directory of the running Praxis's scripts: the credential helper that fetches comes from it.
    bin: Path = field(default_factory=lambda: Path(sys.executable).parent)
    run_id: str = field(default_factory=lambda: "praxis-deploy:" + time.strftime("%Y-%m-%dT%H:%M:%SZ"))
    #: Why this run started the worker (its `ActiveState`), or None when it started none.
    started: str | None = field(default=None, init=False)
    #: The operator's explicit retry (`praxis deploy --retry`): a failed input runs again now.
    retry: bool = False
    clock: Callable[[], float] = time.time
    #: The input this run tries to reach that the host does not run, or None (a steady run, or one
    #: that failed before its input was known): what a failure is recorded against.
    attempt: str | None = field(default=None, init=False)
    #: Set when the run returns an error the same input repeats (a held release).
    refused: bool = field(default=False, init=False)
    #: How this run activated a release, `restart` or `reload`, and how long the worker took no new
    #: claim for it (`paused_seconds`: a restart's drain and start; a reload never stops claiming);
    #: None when it activated none. The envelope's summary and the `activate` log line carry it.
    activation: dict[str, Any] | None = field(default=None, init=False)
    #: The worker a reload was confirmed on (main PID, version): observed live on the release.
    confirmed: tuple[str, str] | None = field(default=None, init=False)

    @property
    def spec(self) -> Deploy:
        return section(self.config)

    def locked(self, wait: float = LOCK_WAIT_SECONDS) -> AbstractContextManager[bool]:
        """Hold the host's deploy lock (`flock`, released when the process ends however it ends);
        yields False when another run kept it for `wait` seconds."""
        root = Path(self.spec["root"])
        root.mkdir(parents=True, exist_ok=True)
        return deploy_lock(root, shared=False, wait=wait)

    def log(self, step: str, outcome: str, **fields: object) -> None:
        print(json.dumps({"component": "praxis_deploy", "run_id": self.run_id, "step": step,
                          "outcome": outcome, **fields}, sort_keys=True), flush=True)

    def venv(self, release: Release) -> Path:
        """The virtualenv for the pinned Praxis release, built in place once from its verified lock
        (each script's shebang names its directory)."""
        target = Path(self.spec["root"]) / "venvs" / release["lock_sha256"][:16]
        if not (target / ".complete").exists():
            lock = self.fetch_url(f"{installed_releases()}/v{release['version']}/{LOCK}")
            if hashlib.sha256(lock).hexdigest() != release["lock_sha256"]:
                raise InputFault(LOCK, 1, f"v{release['version']} lock does not match the pinned SHA-256")
            shutil.rmtree(target, ignore_errors=True)
            _ = self.run([self.spec["python"], "-m", "venv", str(target)])
            _ = (target / LOCK).write_bytes(lock)
            _ = self.run([str(target / "bin/pip"), "install", "--no-deps", "--require-hashes",
                          "-r", str(target / LOCK)])
            (target / ".complete").touch()
            self.log("venv", "built", venv=target.name, version=release["version"])
        return target

    def fetch(self) -> str:
        """Check out the source branch's head; the checkout is created on first use."""
        from praxis import host
        source = self.spec["source"]
        repo = source["checkout"]
        grants = Path(self.spec["root"]) / "github-app.yaml"  # the derived grants, deploy mode included
        derived = app_grants(self.config).model_dump(exclude_none=True)
        host.write(grants, yaml.safe_dump({"github_app": derived}))
        # The helper by its Git name, as every checkout stores it; this unit's PATH does not lead
        # with a release, so the fetch puts the running one's scripts first.
        path = os.pathsep.join([str(self.bin), os.environ.get("PATH", os.defpath)])
        if not Path(repo, ".git").exists():
            _ = self.run(["git", "init", "--quiet", repo])
        _ = self.run(["env", f"PATH={path}", "git", "-C", repo, "-c", "credential.helper=",
                      "-c", f"credential.helper={credential_helper(grants, DEPLOY_MODE)}",
                      "-c", "credential.useHttpPath=true", "fetch", "--quiet",
                      f"https://github.com/{source['repository']}.git", source.get("branch", "main")])
        _ = self.run(["git", "-C", repo, "checkout", "--quiet", "--force", "--detach", "FETCH_HEAD"])
        return self.run(["git", "-C", repo, "rev-parse", "HEAD"])

    def source(self) -> tuple[Path, Release]:
        """The fetched configuration file and the Praxis pin it declares: what a release is built from.
        Only the pin is read from it (`host.pin`); where it is, and every other fact this run uses,
        comes from the running configuration."""
        from praxis import host
        source = self.spec["source"]
        config = Path(source["checkout"]) / source["config"]
        return config, host.pin(config)

    def build(self, release: Path, config: Path, pin: Release) -> None:
        """Stage the release from the checkout and render its units with its own Praxis."""
        staged = release.with_name(release.name + ".new")
        shutil.rmtree(staged, ignore_errors=True)
        _ = shutil.copytree(config.parent, staged / "config", ignore=ignored)
        (staged / "venv").symlink_to(self.venv(pin))
        _ = self.run([*self.praxis(staged), "deploy", "--render", str(staged / "systemd")])
        _ = staged.rename(release)

    def praxis(self, release: Path) -> list[str]:
        return [str(release / "venv/bin/praxis"), "--config",
                str(release / "config" / Path(self.spec["source"]["config"]).name)]

    def qualify(self, release: Path) -> None:
        """Check the candidate, provision its routed checkouts and install its ledger schema, as
        the worker, before activation. The candidate's own `praxis checkout` runs first, so a route
        the candidate adds has its checkout before `qualify` requires one; a route it cannot
        provision is left for `qualify` to refuse by name. Each refusal is published as the
        candidate's own words (its stderr), never as the wrapper's exit status alone."""
        # The worker unit's PATH, led by the candidate's scripts: its clone finds the credential
        # helper by its Git name there, as the activated worker will.
        worker = ["setpriv", f"--reuid={self.spec['user']}", f"--regid={self.spec['group']}", "--init-groups",
                  "env", f"HOME={self.spec['home']}", f"PATH={release}/venv/bin:{SYSTEM_PATH}"]
        try:
            _ = self.run([*worker, *self.praxis(release), "config", "check"])
        except CommandFailed as refused:  # the candidate's own schema refused its configuration
            raise InputFault(CONFIG_CHECK, refused.returncode, refused.detail) from refused
        try:
            provisioned = json.loads(self.run([*worker, *self.praxis(release), "checkout"]) or "{}")
            self.log("checkout", "ok", failed=provisioned.get("failed", {}))
        except CommandFailed as refused:  # `qualify` refuses each route by name
            self.log("checkout", "failed", reason=failure_summary(
                CommandFailed(CHECKOUT, refused.returncode, refused.detail)))
        except (ValueError, AttributeError) as unreadable:
            self.log("checkout", "unreadable", reason=failure_summary(unreadable))
        try:
            _ = self.run([*worker, *self.praxis(release), "qualify"])
        except CommandFailed as refused:  # its stderr names each missing check, route and protection
            raise CommandFailed(QUALIFY, refused.returncode, refused.detail) from refused

    def link_units(self, release: Path) -> None:
        current = Path(self.spec["root"]) / "current"
        for unit in sorted(p.name for p in (release / "systemd").iterdir()):
            swap(self.units_dir / unit, current / "systemd" / unit)
        _ = self.run(["systemctl", "daemon-reload"])

    def activate(self, release: Path) -> None:
        """Link the release's units through `current`, reload, and restart the worker. The restart
        returns once the old worker drained and the new one started: that is how long no slot
        claimed (`activation`)."""
        self.link_units(release)
        _ = self.run(["systemctl", "enable", WORKER, *TIMERS])
        began = self.clock()
        _ = self.run(["systemctl", "restart", WORKER])
        self.activation = {"mode": "restart", "paused_seconds": round(self.clock() - began, 1)}
        _ = self.run(["systemctl", "start", *TIMERS])

    def reloadable(self, origin: Path | None, release: Path) -> tuple[str, ...] | None:
        """The reloadable keys `release` changes from the running `origin`, or None when it needs a
        restart: no origin, another virtualenv (the Praxis pin), other rendered units, or what
        `host.reload_plan` refuses (an invalid configuration, a restart-only key, another file
        beside it). The release is built from the same Praxis as this deployer, so its judgement is
        the worker's own."""
        from praxis import host
        if origin is None or not complete(origin):
            return None
        if (origin / "venv").resolve() != (release / "venv").resolve():
            return None
        rendered = [{unit.name: unit.read_bytes() for unit in (side / "systemd").iterdir()}
                    for side in (origin, release)]
        if rendered[0] != rendered[1]:
            return None
        name = Path(self.spec["source"]["config"]).name
        plan = host.reload_plan(origin / "config" / name, release / "config" / name)
        if plan.refusal is not None:
            self.log("reload", "restart", release=release.name, reason=plan.refusal)
            return None
        if self.run(["systemctl", "show", WORKER, "-p", "ActiveState", "--value"]) != "active":
            return None  # nothing running to take it: started as an activation is
        return plan.changed

    def reload(self, release: Path) -> None:
        """Ask the running worker to take `release`'s configuration (`systemctl reload`: SIGHUP to
        serve), then confirm it from serve's own record: the same main process, live, running
        `release`'s file. A refusal serve recorded for it, a new main process, or no confirmation
        within `RELOAD_CONFIRM_SECONDS` fails the activation."""
        from praxis import host
        self.link_units(release)
        pid = self.run(["systemctl", "show", WORKER, "-p", "MainPID", "--value"])
        expected = str(release.resolve() / "config" / Path(self.spec["source"]["config"]).name)
        began = self.clock()
        _ = self.run(["systemctl", "reload", WORKER])
        self.activation = {"mode": "reload", "paused_seconds": 0.0}
        while True:
            state = host.health(self.config, ready=True)
            decided = cast(dict[str, Any], state.get("reload") or {})
            if str(state.get("pid")) != pid:
                raise CommandFailed(WORKER, 1, f"reload: main PID {pid} became {state.get('pid')}")
            if state.get("live") and state.get("release") == expected:
                version = state.get("version")
                self.confirmed = pid, version if isinstance(version, str) and version else "unknown"
                self.activation["confirm_seconds"] = round(self.clock() - began, 1)
                return
            if decided.get("release") == expected and decided.get("outcome") == "refused":
                self.log("reload", "refused", release=release.name, reason=decided.get("reason"))
                raise CommandFailed(WORKER, 1, f"reload refused: {decided.get('reason')}")
            if self.clock() - began > RELOAD_CONFIRM_SECONDS:
                self.log("reload", "unconfirmed", release=release.name, waited_seconds=RELOAD_CONFIRM_SECONDS)
                raise CommandFailed(WORKER, 1, f"reload not confirmed in {RELOAD_CONFIRM_SECONDS:.0f}s")
            self.sleep(RELOAD_POLL_SECONDS)

    def live(self, release: Path) -> tuple[str, str]:
        """The worker's main process and the `praxis-sweep` version its health names (`unknown`
        when the report names none), observed now on `release`: systemd reports the unit active,
        and the running release's `praxis health --ready` exits 0 for that process's generation: its
        `pid` is the unit's MainPID, so the liveness and the started slots it found were written by
        this activation's serve and its workers, never by an earlier one. Readiness, not progress: a
        fresh host has no completed pass yet, and progress is the heartbeat alarm's job. Anything
        else fails, and a worker started from another release than `release` (`StaleRelease`) is
        never success."""
        current = Path(self.spec["root"]) / "current"
        _ = self.run(["systemctl", "is-active", "--quiet", WORKER])
        pid = self.run(["systemctl", "show", WORKER, "-p", "MainPID", "--value"])
        report = self.run([*self.praxis(current), "health", "--ready"])
        try:
            state = json.loads(report)
            generation, running = str(state["pid"]), state["release"]
            version = state.get("version")
        except (ValueError, KeyError, TypeError, AttributeError):
            generation = running = version = None
        if generation != pid:
            raise CommandFailed(WORKER, 1, f"health is for generation {generation}, not main PID {pid}")
        expected = str(release.resolve() / "config" / Path(self.spec["source"]["config"]).name)
        if running != expected:
            raise StaleRelease(WORKER, 1, f"the worker runs {running}, not {expected}")
        return pid, version if isinstance(version, str) and version else "unknown"

    def health(self, release: Path) -> None:
        """The restarted worker is live on `release`, and still on the same main process after the
        window."""
        window = self.spec.get("health_seconds", 120)
        self.sleep(window)
        first, _ = self.live(release)
        self.sleep(window)
        if self.live(release)[0] != first:
            raise CommandFailed(WORKER, 1, "the worker restarted during the health window")

    def restore(self, record: Activation) -> list[str]:
        """Hold `record.target`, then put both links back as the record found them, the restored
        release proven healthy as an activation is, or remove a first install. Every step is
        attempted even when an earlier one fails; the failures are returned, and any failure is an
        incomplete rollback."""
        root = Path(self.spec["root"])
        current, origin = root / "current", record.origin
        steps: list[Callable[[], object]] = [(record.target / ".held").touch,
                                             lambda: point(root / "previous", record.prior)]
        if origin is not None:  # restored only when the same health proof holds for it
            steps += [lambda: swap(current, origin), lambda: self.activate(origin),
                      lambda: self.health(origin)]
        else:
            steps.append(lambda: self.run(["systemctl", "disable", "--now", WORKER, BEAT_TIMER]))
            units = (self.units_dir / name for name in (WORKER, DEPLOY, TIMER, BEAT, BEAT_TIMER))
            steps += [unit.unlink for unit in units if unit.is_symlink()]
            steps += [lambda: point(current, None), lambda: self.run(["systemctl", "daemon-reload"])]
        errors: list[str] = []
        for step in steps:
            try:
                _ = step()
            except (CommandFailed, OSError) as failure:
                errors.append(failure_summary(failure))
        self.log("rollback", "incomplete" if errors else "ok",
                 restored=origin.name if origin else None, errors=errors)
        return errors

    def prune(self) -> None:
        """Remove every release and virtualenv the links no longer name, whatever the release's name
        (one named by commit before releases were content-addressed included), except a held
        release's digest: the same content can return, and its mark keeps it from activating
        again. Called only with no activation record open, so neither side of an activation is ever
        removed."""
        from praxis import host
        root = Path(self.spec["root"])
        keep = {release for release in (linked(root / "current"), linked(root / "previous")) if release}
        # A slot runs its item in hand from the file it started with until its claim boundary.
        running = {release.resolve() for release in host.in_use(self.config)}
        keep |= {release for release in (root / "releases").iterdir() if release.resolve() in running}
        for old in (root / "releases").iterdir():
            if old in keep:
                continue
            if len(old.name) == DIGEST_LENGTH and (old / ".held").exists():
                # Only the mark is kept: its venv is pruned below, so a release whose hold is
                # cleared is incomplete and `deploy` builds it again (`complete`).
                for entry in old.iterdir():
                    if entry.name == ".held":
                        continue
                    if entry.is_symlink() or not entry.is_dir():
                        entry.unlink()
                    else:
                        shutil.rmtree(entry)
                continue
            shutil.rmtree(old)
        venvs = {(release / "venv").resolve() for release in keep}
        for old in (root / "venvs").iterdir():
            if old not in venvs:
                shutil.rmtree(old)

    def attempting(self, key: str) -> None:
        """Mark `key` as this run's input; raise `Unchanged` when the last failed attempt was on the
        same input and is not due again (an input fault never is, a transient one after its
        backoff), unless the operator asked to retry."""
        self.attempt = key
        last = Attempt.read(Path(self.spec["root"]))
        if last is None or last.input != key or self.retry:
            return
        due = last.due()
        if due is None or self.clock() < due:
            raise Unchanged(last, due)

    def failed(self, reason: str, kind: Fault) -> None:
        """Record this run's failure against its input, counting consecutive transient failures on
        it; a run with no input known records nothing."""
        if self.attempt is None:
            return
        root = Path(self.spec["root"])
        last = Attempt.read(root)
        again = last is not None and last.input == self.attempt and last.fault == kind == "transient"
        Attempt(self.attempt, self.clock(), reason, kind,
                last.failures + 1 if again and last else 1).write(root)

    def deploy(self) -> tuple[str, str]:
        """One reconciliation to the fetched head: the envelope status and summary. An open
        activation record is settled first; it never ends the run, which then reconciles to the
        head. An input the host does not run that matches the last failed attempt, not yet due,
        raises `Unchanged` before anything is built. With nothing to activate, an inactive or
        failed worker is started (`started`) and proven healthy. The one `ok` is returned only for
        the worker observed live on the head's release."""
        commit = self.fetch()
        root = Path(self.spec["root"])
        if (open_record := Activation.read(root)) is not None:
            self.log("activation", "recover", commit=commit, release=open_record.target.name,
                     started_at=open_record.started_at,
                     origin=open_record.origin.name if open_record.origin else None)
            _ = self.settle(open_record)
            if Activation.read(root) is not None:
                return "error", (f"activation of {open_record.target.name[:12]} still open: "
                                 f"rollback incomplete")
        self.attempting(f"commit {commit}")  # until its pin is read, the head is the input
        config, pin = self.source()
        release = root / "releases" / digest(config.parent, pin)
        head = f"{commit[:12]} (release {release.name[:12]})"
        self.attempt = None
        if linked(root / "current") != release:
            self.attempting(release.name)
        if (release / ".held").exists():
            self.log("release", "held", commit=commit, release=release.name)
            self.refused = True
            return "error", f"{head} held after a failed activation"
        if (current := linked(root / "current")) != release:
            if not complete(release):
                shutil.rmtree(release, ignore_errors=True)
                self.build(release, config, pin)
            self.qualify(release)
            changed = self.reloadable(current, release)
            record = Activation(release, current, linked(root / "previous"),
                                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            record.write(root)
            self.log("activation", "begin", commit=commit, release=release.name,
                     origin=current.name if current else None,
                     mode="restart" if changed is None else "reload", keys=list(changed or ()))
            if not self.settle(record, reload=changed is not None):
                return "error", f"{head} failed activation and is held" + (
                    "; rollback incomplete" if Activation.read(root) is not None else "")
        elif (state := self.run(["systemctl", "show", WORKER, "-p", "ActiveState", "--value"])) in STOPPED:
            # Nothing to activate, yet the worker is down: a stop job (a `Requires=` dependency
            # restarted, an operator's stop) that `Restart=` never undoes. Started once, then held
            # to the activation's health proof; a failed unit's cause stays in its journal.
            _ = self.run(["systemctl", "start", WORKER])
            self.started = state
            self.log("worker", "started", commit=commit, release=release.name, reason=state)
            self.health(release)
        # The head's release, its worker live: the only success. The envelope names the version
        # that release's own Praxis reports, so the console shows which release is live. A reload
        # was observed live on it by its confirmation: a slot whose lane it changed may still be
        # finishing its item in hand, which `health --ready` would read as not started.
        _, version = self.confirmed or self.live(release)
        self.prune()
        self.log("release", "running", commit=commit, release=release.name, version=version)
        summary = f"{head} running praxis-sweep {version}"
        if self.activation is not None:
            summary += (f"; activated by {self.activation['mode']}, worker not claiming "
                        f"{self.activation['paused_seconds']:.0f}s")
        return "ok", summary

    def settle(self, record: Activation, *, reload: bool = False) -> bool:
        """Carry an open record to a consistent host and report whether its target is active: link
        `previous` to its origin and `current` to its target, restart onto it and prove it healthy
        (or, for `reload`, have the running worker take it and confirm that), then close it. A
        recovered record always restarts. A failure, or a target already held, is one rollback; the
        record closes only once that rollback is complete, so an incomplete one is retried by the
        next run. Never the run's result: that is `deploy`'s, against the head it fetched."""
        root, release = Path(self.spec["root"]), record.target
        name = release.name
        if not (release / ".held").exists():
            try:
                point(root / "previous", record.origin)
                point(root / "current", release)
                self.log("swap", "ok", release=name, previous=record.origin.name if record.origin else None)
                if reload:
                    self.reload(release)
                else:
                    self.activate(release)
                    self.health(release)
            except (CommandFailed, OSError) as failure:
                self.log("activate", "failed", release=name, reason=failure_summary(failure),
                         **(self.activation or {}))
            else:
                Activation.close(root)
                self.log("activate", "ok", release=name, **(self.activation or {}))
                return True
        if not self.restore(record):
            Activation.close(root)
        return False


def main(config: HostConfigSpec, *, render: Path | None, publish: Publish | None = None,
         deployer: Deployer | None = None, lock_wait: float = LOCK_WAIT_SECONDS, retry: bool = False) -> int:
    """`praxis deploy`: reconcile once under the host's deploy lock; `--render DIR` writes this
    release's units. A failure is recorded against the input it tried (`Attempt`); `--retry` runs
    an input that failed again at once."""
    _ = section(config)
    if render is not None:
        render.mkdir(parents=True, exist_ok=True)
        for unit, text in units(config).items():
            _ = (render / unit).write_text(text)
        return 0
    deployer = deployer or Deployer(config, retry=retry)
    with deployer.locked(lock_wait) as held:
        if not held:
            deployer.log("lock", "busy", waited_seconds=lock_wait, exit=BUSY)
            return BUSY
        status, summary = "error", "deploy failed"
        unknown: Exception | None = None
        try:
            status, summary = deployer.deploy()
            reason = summary
            kind: Fault = "input" if deployer.refused else "transient"
        except Unchanged as unchanged:
            # The recorded outcome stands: still failed, so the envelope and the missing metric
            # stay red, and nothing is written, published or counted again.
            deployer.log("deploy", "unchanged", input=unchanged.attempt.input, reason=str(unchanged))
            return 1
        except Exception as failure:  # noqa: BLE001 - recorded and published; an unknown one is raised after
            reason, kind = failure_summary(failure), fault(failure)
            deployer.log("deploy", "failed", reason=reason, fault=kind)
            summary = f"deploy failed: {reason}"  # the journal's masked, bounded text: which command
            unknown = None if isinstance(failure, (CommandFailed, OSError, ValueError)) else failure
        (publish or publisher(config))(status, summary, deployer.started)
        if status == "ok":
            Attempt.forget(Path(deployer.spec["root"]))
        else:
            deployer.failed(reason, kind)
        if unknown is not None:
            raise unknown
    return 0 if status == "ok" else 1
