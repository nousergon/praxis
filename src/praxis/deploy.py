"""`praxis deploy`: reconcile this host with the operator's configuration repository (GitOps pull).

A release is `<root>/releases/<commit>`: the configuration directory from that commit, the systemd
units that commit's Praxis renders, and `venv`, a link to the virtualenv built once per Praxis host
lock. The lock is a Praxis release asset (`LOCK`: every transitive pin with its hash, the wheel's
own included); the configuration pins only its version and SHA-256. A new release is qualified as
the worker, then `current` is swapped atomically (a rename over a link). Everything from the swap
on (links, reloads, restarts, the health window) is one activation: any failure in it holds the
commit and restores the previous release, or removes a first install, attempting every restore
step even when one fails. Success is only ever reported for a worker observed live. Each step
writes one JSON line; each run publishes the signals `contract` names.
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib
import json
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, TypedDict

import yaml

from praxis.process import CommandFailed, failure_summary, failure_tail
from praxis.records import DEPLOY_MODE, Deploy, HostConfigSpec, app_grants
from praxis.records import DeployRelease as Release
from praxis.release_channel import HOST_LOCK as LOCK
from praxis.release_channel import RELEASES

WORKER = "praxis.service"
DEPLOY = "praxis-deploy.service"
TIMER = "praxis-deploy.timer"
BEAT = "praxis-beat.service"
BEAT_TIMER = "praxis-beat.timer"
TIMERS = (TIMER, BEAT_TIMER)
#: The signals each run publishes, owned here; an operator's registry row and alarm are checked
#: against `contract` (`praxis deploy --contract`). A restart waits for the worker to drain, so a
#: healthy deploy can run past the timer's five minutes; the envelope is stale only past
#: `INTERVAL_MINUTES`. `METRIC` is sent only for a run that ends with the head observed live.
CHECK_ID: Final = "praxis_deploy"
INTERVAL_MINUTES: Final = 90
METRIC: Final = "praxis_deploy_ok"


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
                 "ExecStart", "Restart", "RestartSec", "KillMode", "LimitCORE", "NoNewPrivileges",
                 "PrivateTmp", "ProtectSystem", "ProtectHome", "ReadWritePaths", "ProtectKernelModules",
                 "LockPersonality", "RestrictRealtime"})

#: One reconciliation at a time per host: a run holds `<root>/.deploy.lock` from the fetch through
#: rollback and pruning. Another run waits this long (a healthy deploy can drain the worker for most
#: of an hour), then exits `BUSY` (sysexits EX_TEMPFAIL) without publishing: the holder publishes.
LOCK_WAIT_SECONDS: Final = 3600.0
BUSY: Final = 75

Run = Callable[[Sequence[str]], str]
Publish = Callable[[str, str], None]


def run_command(argv: Sequence[str]) -> str:
    """A command's stdout; a non-zero exit raises `CommandFailed` with its masked stderr tail."""
    done = subprocess.run(list(argv), capture_output=True, text=True, check=False)
    if done.returncode:
        raise CommandFailed(Path(argv[0]).name, done.returncode, failure_tail(done.stderr))
    return done.stdout.strip()


def publisher(config: HostConfigSpec) -> Publish:
    """The run's two signals, as `contract` names them: the check envelope the console renders, and,
    for a run that ends with main running, one `METRIC` datapoint in the heartbeat namespace. An
    off-host alarm on that metric's absence pages for a deploy that fails or stops running, even
    with the host down."""
    def publish(status: str, summary: str) -> None:
        from nousergon_lib.fleet_check_result import emit_result  # pyright: ignore[reportUnknownVariableType]
        _ = emit_result(check_id=CHECK_ID, label="Praxis deploy", status=status, summary=summary,
                        cadence_minutes=INTERVAL_MINUTES)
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


def units(config: HostConfigSpec) -> dict[str, str]:
    """Pure. The worker and deploy units, each running the configuration file in `current`."""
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
    return {
        WORKER: (
            "[Unit]\nDescription=Praxis worker: claims ready items and runs them in its slots\n"
            f"After=network-online.target\nWants=network-online.target\n{extra_unit}\n"
            f"[Service]\nType=simple\nUser={spec['user']}\nGroup={spec['group']}\nWorkingDirectory={home}\n"
            f"Environment=HOME={home} PATH={root}/current/venv/bin:/usr/local/bin:/usr/bin:/bin\n"
            f"ExecStart={praxis} serve\nRestart=always\nRestartSec=60\n"
            # Stop signals serve only; it asks each slot to finish its item, then exit.
            f"KillMode=mixed\nLimitCORE=0\n{sandbox}ReadWritePaths={home} {config['state_root']}\n"
            f"{extra_service}\n[Install]\nWantedBy=multi-user.target\n"),
        DEPLOY: (
            "[Unit]\nDescription=Reconcile Praxis with the operator's configuration repository\n"
            "After=network-online.target\nWants=network-online.target\n\n"
            f"[Service]\nType=oneshot\nExecStart={praxis} deploy\nTimeoutStartSec=2h\n"
            "CacheDirectory=praxis-deploy\nEnvironment=HOME=/var/cache/praxis-deploy\n"
            f"{sandbox}ReadWritePaths={root} {spec['source']['checkout']} /etc/systemd/system {home} "
            f"{config['state_root']}\n"),
        BEAT: (
            "[Unit]\nDescription=Praxis liveness: the heartbeat metric while serve's record is fresh\n\n"
            f"[Service]\nType=oneshot\nUser={spec['user']}\nGroup={spec['group']}\nWorkingDirectory={home}\n"
            f"Environment=HOME={home}\nExecStart={praxis} beat\nTimeoutStartSec=50\n{sandbox}"),
        BEAT_TIMER: ("[Unit]\nDescription=Praxis liveness every minute\n\n"
                     "[Timer]\nOnActiveSec=60\nOnUnitActiveSec=60\nAccuracySec=5\n\n"
                     "[Install]\nWantedBy=timers.target\n"),
        TIMER: ("[Unit]\nDescription=Reconcile Praxis every five minutes\n\n"
                "[Timer]\nOnBootSec=2min\nOnUnitInactiveSec=5min\nRandomizedDelaySec=30\n\n"
                "[Install]\nWantedBy=timers.target\n"),
    }


def swap(link: Path, target: Path) -> None:
    """Point `link` at `target` atomically: a rename over the old link."""
    staged = link.with_name(link.name + ".new")
    staged.unlink(missing_ok=True)
    staged.symlink_to(target)
    _ = staged.replace(link)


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

    @property
    def spec(self) -> Deploy:
        return section(self.config)

    @contextmanager
    def locked(self, wait: float = LOCK_WAIT_SECONDS) -> Generator[bool]:
        """Hold the host's deploy lock (`flock`, released when the process ends however it ends);
        yields False when another run kept it for `wait` seconds."""
        root = Path(self.spec["root"])
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".deploy.lock").open("a") as handle:
            deadline = time.monotonic() + wait
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if time.monotonic() < deadline:
                        time.sleep(1)
                        continue
                    yield False
                    return
                yield True
                return

    def log(self, step: str, outcome: str, **fields: object) -> None:
        print(json.dumps({"component": "praxis_deploy", "run_id": self.run_id, "step": step,
                          "outcome": outcome, **fields}, sort_keys=True), flush=True)

    def venv(self, release: Release) -> Path:
        """The virtualenv for the pinned Praxis release, built in place once from its verified lock
        (each script's shebang names its directory)."""
        target = Path(self.spec["root"]) / "venvs" / release["lock_sha256"][:16]
        if not (target / ".complete").exists():
            lock = self.fetch_url(f"{RELEASES}/v{release['version']}/{LOCK}")
            if hashlib.sha256(lock).hexdigest() != release["lock_sha256"]:
                raise CommandFailed(LOCK, 1, f"v{release['version']} lock does not match the pinned SHA-256")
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
        helper = shlex.join([str(self.bin / "git-credential-github-app"), "--config", str(grants),
                             "--mode", DEPLOY_MODE])
        if not Path(repo, ".git").exists():
            _ = self.run(["git", "init", "--quiet", repo])
        _ = self.run(["git", "-C", repo, "-c", "credential.helper=", "-c", f"credential.helper=!{helper}",
                      "-c", "credential.useHttpPath=true", "fetch", "--quiet",
                      f"https://github.com/{source['repository']}.git", source.get("branch", "main")])
        _ = self.run(["git", "-C", repo, "checkout", "--quiet", "--force", "--detach", "FETCH_HEAD"])
        return self.run(["git", "-C", repo, "rev-parse", "HEAD"])

    def build(self, release: Path) -> None:
        """Stage the release from the checkout and render its units with its own Praxis."""
        from praxis import host
        source = self.spec["source"]
        config = Path(source["checkout"]) / source["config"]
        staged = release.with_name(release.name + ".new")
        shutil.rmtree(staged, ignore_errors=True)
        _ = shutil.copytree(config.parent, staged / "config")
        (staged / "venv").symlink_to(self.venv(section(host.load(config))["release"]))
        _ = self.run([*self.praxis(staged), "deploy", "--render", str(staged / "systemd")])
        _ = staged.rename(release)

    def praxis(self, release: Path) -> list[str]:
        return [str(release / "venv/bin/praxis"), "--config",
                str(release / "config" / Path(self.spec["source"]["config"]).name)]

    def qualify(self, release: Path) -> None:
        """Qualify the release as the worker, who will run it."""
        worker = ["setpriv", f"--reuid={self.spec['user']}", f"--regid={self.spec['group']}", "--init-groups",
                  "env", f"HOME={self.spec['home']}"]
        _ = self.run([*worker, *self.praxis(release), "config", "check"])
        _ = self.run([*worker, *self.praxis(release), "qualify"])

    def activate(self, release: Path) -> None:
        """Link the release's units through `current`, reload, and restart the worker."""
        current = Path(self.spec["root"]) / "current"
        for unit in sorted(p.name for p in (release / "systemd").iterdir()):
            swap(self.units_dir / unit, current / "systemd" / unit)
        _ = self.run(["systemctl", "daemon-reload"])
        _ = self.run(["systemctl", "enable", WORKER, *TIMERS])
        _ = self.run(["systemctl", "restart", WORKER])
        _ = self.run(["systemctl", "start", *TIMERS])

    def live(self) -> str:
        """The worker's main process, observed now: systemd reports the unit active, and the running
        release's `praxis health --ready` exits 0 for that process's generation: its `pid` is the
        unit's MainPID, so the liveness and the started slots it found were written by this
        activation's serve and its workers, never by an earlier one. Readiness, not progress: a
        fresh host has no completed pass yet, and progress is the heartbeat alarm's job. Anything
        else fails, and a worker started from another release than `current` links (`StaleRelease`:
        a run interrupted between the swap and the restart) is never success."""
        current = Path(self.spec["root"]) / "current"
        _ = self.run(["systemctl", "is-active", "--quiet", WORKER])
        pid = self.run(["systemctl", "show", WORKER, "-p", "MainPID", "--value"])
        report = self.run([*self.praxis(current), "health", "--ready"])
        try:
            state = json.loads(report)
            generation, running = str(state["pid"]), state["release"]
        except (ValueError, KeyError, TypeError):
            generation = running = None
        if generation != pid:
            raise CommandFailed(WORKER, 1, f"health is for generation {generation}, not main PID {pid}")
        linked = str(current.resolve() / "config" / Path(self.spec["source"]["config"]).name)
        if running != linked:
            raise StaleRelease(WORKER, 1, f"the worker runs {running}, not the linked {linked}")
        return pid

    def health(self) -> None:
        """The restarted worker is live, and still on the same main process after the window."""
        window = self.spec.get("health_seconds", 120)
        self.sleep(window)
        first = self.live()
        self.sleep(window)
        if self.live() != first:
            raise CommandFailed(WORKER, 1, "the worker restarted during the health window")

    def restore(self, release: Path, previous: Path | None) -> list[str]:
        """Hold `release`, then put the previous release back, proven healthy as an activation is, or
        remove a first install. Every step is attempted even when an earlier one fails; the failures
        are returned, and any failure is an incomplete rollback."""
        current = Path(self.spec["root"]) / "current"
        steps: list[Callable[[], object]] = [(release / ".held").touch]
        if previous is not None:  # restored only when the same health proof holds for it
            steps += [lambda: swap(current, previous), lambda: self.activate(previous), self.health]
        else:
            steps.append(lambda: self.run(["systemctl", "disable", "--now", WORKER, BEAT_TIMER]))
            linked = (self.units_dir / name for name in (WORKER, DEPLOY, TIMER, BEAT, BEAT_TIMER))
            steps += [unit.unlink for unit in linked if unit.is_symlink()]
            steps += [current.unlink, lambda: self.run(["systemctl", "daemon-reload"])]
        errors: list[str] = []
        for step in steps:
            try:
                _ = step()
            except (CommandFailed, OSError) as failure:
                errors.append(failure_summary(failure))
        self.log("rollback", "incomplete" if errors else "ok",
                 restored=previous.name if previous else None, errors=errors)
        return errors

    def prune(self, keep: set[Path]) -> None:
        root = Path(self.spec["root"])
        for old in (root / "releases").iterdir():
            if old not in keep:
                shutil.rmtree(old)
        venvs = {(release / "venv").resolve() for release in keep}
        for old in (root / "venvs").iterdir():
            if old not in venvs:
                shutil.rmtree(old)

    def deploy(self) -> tuple[str, str]:
        """One reconciliation: the envelope status and summary."""
        commit = self.fetch()
        root = Path(self.spec["root"])
        release, current = root / "releases" / commit, root / "current"
        previous = current.resolve() if current.is_symlink() else None
        if (release / ".held").exists():
            self.log("release", "held", commit=commit)
            return "error", f"{commit[:12]} held after a failed activation"
        if previous == release:
            try:
                _ = self.live()
            except StaleRelease as stale:  # linked but never restarted: finish that activation
                self.log("release", "stale", commit=commit, reason=failure_summary(stale))
                prior = root / "previous"
                return self.activation(commit, release, prior.resolve() if prior.is_symlink() else None,
                                       linked=True)
            self.log("release", "unchanged", commit=commit)
            return "ok", f"{commit[:12]} running"
        if not release.exists():
            self.build(release)
        self.qualify(release)
        return self.activation(commit, release, previous, linked=False)

    def activation(self, commit: str, release: Path, previous: Path | None, *,
                   linked: bool) -> tuple[str, str]:
        """Link `release` as `current` (unless it already is), restart onto it and prove it healthy;
        any failure from the swap on is one rollback to `previous`."""
        root = Path(self.spec["root"])
        try:
            if not linked:
                swap(root / "current", release)
                if previous is not None:
                    swap(root / "previous", previous)
                self.log("swap", "ok", commit=commit, previous=previous.name if previous else None)
            self.activate(release)
            self.health()
        except (CommandFailed, OSError) as failure:
            self.log("activate", "failed", commit=commit, reason=failure_summary(failure))
            errors = self.restore(release, previous)
            return "error", f"{commit[:12]} failed activation and is held" + (
                f"; rollback incomplete ({len(errors)} steps failed)" if errors else "")
        self.log("activate", "ok", commit=commit)
        self.prune({release} | ({previous} if previous else set()))
        return "ok", f"{commit[:12]} deployed"


def main(config: HostConfigSpec, *, render: Path | None, publish: Publish | None = None,
         deployer: Deployer | None = None, lock_wait: float = LOCK_WAIT_SECONDS) -> int:
    """`praxis deploy`: reconcile once under the host's deploy lock; `--render DIR` writes this
    release's units."""
    _ = section(config)
    if render is not None:
        render.mkdir(parents=True, exist_ok=True)
        for unit, text in units(config).items():
            _ = (render / unit).write_text(text)
        return 0
    deployer = deployer or Deployer(config)
    with deployer.locked(lock_wait) as held:
        if not held:
            deployer.log("lock", "busy", waited_seconds=lock_wait, exit=BUSY)
            return BUSY
        status, summary = "error", "deploy failed"
        try:
            status, summary = deployer.deploy()
        except (CommandFailed, OSError, ValueError) as failure:
            deployer.log("deploy", "failed", reason=failure_summary(failure))
            summary = f"deploy failed: {type(failure).__name__}"
        finally:
            (publish or publisher(config))(status, summary)
    return 0 if status == "ok" else 1
