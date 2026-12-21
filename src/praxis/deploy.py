"""`praxis deploy`: reconcile this host with the operator's configuration repository (GitOps pull).

A release is `<root>/releases/<commit>`: the configuration directory from that commit, the systemd
units that commit's Praxis renders, and `venv`, a link to the virtualenv built once per lock
(`pip --require-hashes`). A new release is qualified as the worker, then `current` is swapped
atomically (a rename over a link). Every step after the swap (unit links, reload, restart, the
health window) is one activation: any failure in it restores the previous release, or stops and
removes a first install, and holds the commit so the next run does not retry it. Each step writes
one JSON line; each run publishes one check envelope (`nousergon_lib.fleet_check_result`).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from praxis.process import CommandFailed, failure_tail
from praxis.records import Deploy, HostConfigSpec

WORKER = "praxis.service"
DEPLOY = "praxis-deploy.service"
TIMER = "praxis-deploy.timer"
BEAT = "praxis-beat.service"
BEAT_TIMER = "praxis-beat.timer"
TIMERS = (TIMER, BEAT_TIMER)
#: The envelope's declared cadence: a restart waits for the worker to drain, so a healthy deploy can
#: run past the timer's five minutes; the console marks the envelope stale only past this.
CADENCE_MINUTES = 90
#: The liveness metric of a run that ends with the configuration repository's head running.
METRIC = "praxis_deploy_ok"
#: Directives the rendered worker unit sets itself, so an operator's `unit`/`service` cannot
#: replace its identity, command or sandbox. Ordering and dependencies (`After`, `Requires`) add.
SET = frozenset({"Description", "Type", "User", "Group", "WorkingDirectory", "Environment",
                 "ExecStart", "Restart", "RestartSec", "KillMode", "LimitCORE", "NoNewPrivileges",
                 "PrivateTmp", "ProtectSystem", "ProtectHome", "ReadWritePaths", "ProtectKernelModules",
                 "LockPersonality", "RestrictRealtime"})

Run = Callable[[Sequence[str]], str]
Publish = Callable[[str, str], None]


def run_command(argv: Sequence[str]) -> str:
    """A command's stdout; a non-zero exit raises `CommandFailed` with its masked stderr tail."""
    done = subprocess.run(list(argv), capture_output=True, text=True, check=False)
    if done.returncode:
        raise CommandFailed(Path(argv[0]).name, done.returncode, failure_tail(done.stderr))
    return done.stdout.strip()


def publisher(config: HostConfigSpec) -> Publish:
    """The run's two signals: the check envelope the console renders, and, for a run that ends with
    main running, one `METRIC` datapoint in the heartbeat namespace. An off-host alarm on that
    metric's absence pages for a deploy that fails or stops running, even with the host down."""
    def publish(status: str, summary: str) -> None:
        from nousergon_lib.fleet_check_result import emit_result  # pyright: ignore[reportUnknownVariableType]
        _ = emit_result(check_id="praxis_deploy", label="Praxis deploy", status=status, summary=summary,
                        cadence_minutes=CADENCE_MINUTES)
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


@dataclass
class Deployer:
    config: HostConfigSpec
    run: Run = run_command
    units_dir: Path = Path("/etc/systemd/system")
    sleep: Callable[[float], None] = time.sleep
    #: The directory of the running Praxis's scripts: the credential helper that fetches comes from it.
    bin: Path = field(default_factory=lambda: Path(sys.executable).parent)
    run_id: str = field(default_factory=lambda: "praxis-deploy:" + time.strftime("%Y-%m-%dT%H:%M:%SZ"))

    @property
    def spec(self) -> Deploy:
        return section(self.config)

    def log(self, step: str, outcome: str, **fields: object) -> None:
        print(json.dumps({"component": "praxis_deploy", "run_id": self.run_id, "step": step,
                          "outcome": outcome, **fields}, sort_keys=True), flush=True)

    def venv(self, lock: Path) -> Path:
        """The virtualenv for `lock`, built in place once (each script's shebang names its directory)."""
        target = Path(self.spec["root"]) / "venvs" / hashlib.sha256(lock.read_bytes()).hexdigest()[:16]
        if not (target / ".complete").exists():
            shutil.rmtree(target, ignore_errors=True)
            _ = self.run([self.spec["python"], "-m", "venv", str(target)])
            _ = self.run([str(target / "bin/pip"), "install", "--no-deps", "--require-hashes",
                          "-r", str(lock)])
            (target / ".complete").touch()
            self.log("venv", "built", venv=target.name)
        return target

    def fetch(self) -> str:
        """Check out the source branch's head; the checkout is created on first use."""
        source = self.spec["source"]
        repo = source["checkout"]
        helper = shlex.join([str(self.bin / "git-credential-github-app"), "--config",
                             str(Path(repo) / source["config"]), "--mode", source["credential_mode"]])
        if not Path(repo, ".git").exists():
            _ = self.run(["git", "init", "--quiet", repo])
        _ = self.run(["git", "-C", repo, "-c", "credential.helper=", "-c", f"credential.helper=!{helper}",
                      "-c", "credential.useHttpPath=true", "fetch", "--quiet",
                      f"https://github.com/{source['repository']}.git", source.get("branch", "main")])
        _ = self.run(["git", "-C", repo, "checkout", "--quiet", "--force", "--detach", "FETCH_HEAD"])
        return self.run(["git", "-C", repo, "rev-parse", "HEAD"])

    def build(self, release: Path) -> None:
        """Stage the release from the checkout and render its units with its own Praxis."""
        source = self.spec["source"]
        checkout = Path(source["checkout"])
        staged = release.with_name(release.name + ".new")
        shutil.rmtree(staged, ignore_errors=True)
        _ = shutil.copytree((checkout / source["config"]).parent, staged / "config")
        (staged / "venv").symlink_to(self.venv(checkout / source["lock"]))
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

    def health(self) -> None:
        """The worker is active and kept one main process through the health window, or a failure."""
        show = ["systemctl", "show", WORKER, "-p", "ActiveState", "-p", "ExecMainPID"]
        first = self.run(show)
        self.sleep(self.spec.get("health_seconds", 120))
        if "ActiveState=active" not in first or self.run(show) != first:
            raise CommandFailed(WORKER, 1, "not active on one main process through the health window")

    def restore(self, previous: Path | None) -> None:
        """Put the previous release back, or remove a first install entirely."""
        current = Path(self.spec["root"]) / "current"
        if previous is not None:
            swap(current, previous)
            self.activate(previous)
            self.log("rollback", "ok", commit=previous.name)
            return
        _ = self.run(["systemctl", "disable", "--now", WORKER, BEAT_TIMER])
        for unit in (self.units_dir / name for name in (WORKER, DEPLOY, TIMER, BEAT, BEAT_TIMER)):
            unit.unlink(missing_ok=True)
        current.unlink(missing_ok=True)
        _ = self.run(["systemctl", "daemon-reload"])
        self.log("rollback", "removed")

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
        previous = current.resolve() if current.exists() else None
        if (release / ".held").exists():
            self.log("release", "held", commit=commit)
            return "error", f"{commit[:12]} held after a failed activation"
        if previous == release:
            self.log("release", "unchanged", commit=commit)
            return "ok", f"{commit[:12]} running"
        if not release.exists():
            self.build(release)
        self.qualify(release)
        swap(current, release)
        if previous is not None:
            swap(root / "previous", previous)
        self.log("swap", "ok", commit=commit, previous=previous.name if previous else None)
        try:
            self.activate(release)
            self.health()
        except CommandFailed as failure:
            (release / ".held").touch()
            self.log("activate", "failed", commit=commit, reason=str(failure))
            self.restore(previous)
            return "error", f"{commit[:12]} failed activation and is held"
        self.log("activate", "ok", commit=commit)
        self.prune({release} | ({previous} if previous else set()))
        return "ok", f"{commit[:12]} deployed"


def main(config: HostConfigSpec, *, render: Path | None, publish: Publish | None = None,
         deployer: Deployer | None = None) -> int:
    """`praxis deploy`: reconcile once, or with `--render DIR` write this release's units there."""
    _ = section(config)
    if render is not None:
        render.mkdir(parents=True, exist_ok=True)
        for unit, text in units(config).items():
            _ = (render / unit).write_text(text)
        return 0
    deployer = deployer or Deployer(config)
    status, summary = "error", "deploy failed"
    try:
        status, summary = deployer.deploy()
    except (CommandFailed, OSError) as failure:
        deployer.log("deploy", "failed", reason=str(failure))
        summary = f"deploy failed: {type(failure).__name__}"
    finally:
        (publish or publisher(config))(status, summary)
    return 0 if status == "ok" else 1
