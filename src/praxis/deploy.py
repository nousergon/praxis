"""`praxis deploy --render DIR`: write this release's systemd units (`praxis deploy` deploys).

A host installs Praxis with `nousergon_lib.host_deploy`, the deployer every product shares: it reads
the configuration's `deploy` section (the worker's identity, the release root, the pin, the
qualification commands and the health report), builds the release, runs this command in it, and
links, enables, restarts and proves the units it writes. That section's schema is the deployer's
own (`host_deploy.Deploy`); Praxis reads from it only what the units name, through the same
loader. What Praxis adds is in its own `systemd` section: directives for the worker unit and each
unit's memory cap (`records.Systemd`).

The units: `praxis.service`, the worker, whose stop asks each slot to finish its item in hand (so a
restart drains it within `TimeoutStopSec`) and whose `ExecReload` sends serve SIGHUP, so a release
that changes only reloadable keys (`records.APPLY`, judged by `host.reload_plan`) is taken between
claims, never drained: the operator's `deploy.reload` points the shared deployer at `praxis
reload-check` and `praxis in-use`; `praxis-deploy.service` and its timer, which run
`praxis deploy` (the shared deployer) from the `current` release every five minutes, the command
Praxis's own deployer's unit ran, so either unit, loaded, starts the deployer of the release
`current` names; `praxis-beat.service` and its
timer, the liveness heartbeat.
"""
from __future__ import annotations

from pathlib import Path
from typing import Final

from nousergon_lib.host_deploy import load

from praxis.records import CAP_DIRECTIVES, HostConfigSpec, UnitCap

WORKER = "praxis.service"
DEPLOY = "praxis-deploy.service"
TIMER = "praxis-deploy.timer"
BEAT = "praxis-beat.service"
BEAT_TIMER = "praxis-beat.timer"
#: The worker's PATH after its release's scripts: Git finds the credential helper there by name.
SYSTEM_PATH: Final = "/usr/local/bin:/usr/bin:/bin"
#: The deploy timer's period (`OnUnitInactiveSec`).
PERIOD_SECONDS: Final = 300

#: Directives the rendered worker unit sets itself, so an operator's `systemd.unit`/`service` cannot
#: replace its identity, command or sandbox. Ordering and dependencies (`After`, `Requires`) add.
SET = frozenset({"Description", "Type", "User", "Group", "WorkingDirectory", "Environment",
                 "ExecStart", "ExecReload", "Restart", "RestartSec", "KillMode", "LimitCORE",
                 "NoNewPrivileges", "PrivateTmp", "ProtectSystem", "ProtectHome", "ReadWritePaths",
                 "ProtectKernelModules", "LockPersonality", "RestrictRealtime"})


def memory(cap: UnitCap | None) -> str:
    """A unit's configured memory cap as its [Service] directives; none when it has no cap."""
    if cap is None:
        return ""
    return "".join(f"{directive}={cap[key]}\n" for key, directive in CAP_DIRECTIVES.items())


def units(config: HostConfigSpec, path: Path) -> dict[str, str]:
    """The worker, deploy and beat units of the configuration at `path` (`config` is it, loaded),
    each running the configuration file in `current` and bounded by its `systemd.caps` entry."""
    spec, extra = load(path), config.get("systemd", {})
    if clash := sorted((extra.get("unit", {}).keys() | extra.get("service", {}).keys()) & SET):
        raise ValueError("systemd directives Praxis sets may not be configured: " + ", ".join(clash))
    root, home, name = spec.root, spec.home, spec.source.config.name
    current = f"{root}/current/config/{name}"
    praxis = f"{root}/current/venv/bin/praxis --config {current}"
    sandbox = ("NoNewPrivileges=yes\nPrivateTmp=yes\nProtectSystem=strict\nProtectHome=yes\n"
               "ProtectKernelModules=yes\nLockPersonality=yes\nRestrictRealtime=yes\n")
    extra_unit = "".join(f"{k}={v}\n" for k, v in extra.get("unit", {}).items())
    extra_service = "".join(f"{k}={v}\n" for k, v in extra.get("service", {}).items())
    caps = extra.get("caps", {})
    return {
        WORKER: (
            "[Unit]\nDescription=Praxis worker: claims ready items and runs them in its slots\n"
            f"After=network-online.target\nWants=network-online.target\n{extra_unit}\n"
            f"[Service]\nType=simple\nUser={spec.user}\nGroup={spec.group}\nWorkingDirectory={home}\n"
            f"Environment=HOME={home} PATH={root}/current/venv/bin:{SYSTEM_PATH}\n"
            f"ExecStart={praxis} serve\nRestart=always\nRestartSec=60\n"
            # Reload signals serve only; it takes a reloadable change between claims (`host.reloaded`).
            "ExecReload=/bin/kill -HUP $MAINPID\n"
            # Stop signals serve only; it asks each slot to finish its item, then exit.
            f"KillMode=mixed\nLimitCORE=0\n{sandbox}ReadWritePaths={home} {config['state_root']}\n"
            f"{memory(caps.get('worker'))}{extra_service}\n[Install]\nWantedBy=multi-user.target\n"),
        DEPLOY: (
            "[Unit]\nDescription=Bring Praxis to the state of its configuration repository\n"
            "After=network-online.target\nWants=network-online.target\n\n"
            # The command Praxis's own deployer's unit ran, byte for byte: whichever of the two units
            # systemd has loaded, it starts the deployer of the release `current` names (`host.main`).
            f"[Service]\nType=oneshot\nExecStart={praxis} deploy\n"
            # Whatever the run's end, systemd then loads the deploy unit `current` leads to, so a
            # handover back to Praxis's own deployer never runs it in this unit's definition.
            "ExecStopPost=-/usr/bin/systemctl daemon-reload\n"
            # A restart waits for the worker to drain its slots.
            "TimeoutStartSec=2h\nCacheDirectory=praxis-deploy\nEnvironment=HOME=/var/cache/praxis-deploy\n"
            # Qualification runs as the worker: its checkouts are in the home and the state root.
            f"{sandbox}ReadWritePaths={root} /etc/systemd/system {home} {config['state_root']}"
            f"{''.join(f' -{path}' for path in extra.get('deploy_paths', []))}\n"
            f"{memory(caps.get('deploy'))}"),
        BEAT: (
            "[Unit]\nDescription=Praxis liveness: the heartbeat metric while serve's record is fresh\n\n"
            f"[Service]\nType=oneshot\nUser={spec.user}\nGroup={spec.group}\nWorkingDirectory={home}\n"
            f"Environment=HOME={home}\nExecStart={praxis} beat\nTimeoutStartSec=50\n{sandbox}"
            f"{memory(caps.get('beat'))}"),
        BEAT_TIMER: ("[Unit]\nDescription=Praxis liveness every minute\n\n"
                     "[Timer]\nOnActiveSec=60\nOnUnitActiveSec=60\nAccuracySec=5\n\n"
                     "[Install]\nWantedBy=timers.target\n"),
        TIMER: ("[Unit]\nDescription=Bring Praxis to its configuration every five minutes\n\n"
                f"[Timer]\nOnBootSec=2min\nOnUnitInactiveSec={PERIOD_SECONDS}s\nRandomizedDelaySec=30\n\n"
                "[Install]\nWantedBy=timers.target\n"),
    }


def render(config: HostConfigSpec, path: Path, directory: Path) -> int:
    """Write the units of the configuration at `path` into `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    for unit, text in units(config, path).items():
        _ = (directory / unit).write_text(text)
    return 0
