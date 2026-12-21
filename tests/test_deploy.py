"""`praxis deploy`: a release reaches `current` only qualified, and any activation failure restores
the previous release (or removes a first install) and holds the commit."""
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from test_host import CONFIG

from praxis import deploy
from praxis.process import CommandFailed
from praxis.records import HOST_CONFIG, HostConfigSpec


class Host:
    """A fake host: the configuration repository's head, and every command the deployer runs."""

    def __init__(self, tmp_path: Path) -> None:
        self.root, self.units_dir = tmp_path / "praxis", tmp_path / "units"
        self.units_dir.mkdir()
        self.checkout = tmp_path / "source"
        self.commit, self.lock = "a" * 40, "lock-1"
        self.fail: set[str] = set()
        self.fail_once: set[str] = set()
        self.pids = iter(["7"] * 100)
        self.calls: list[str] = []
        spec: dict[str, Any] = {
            "user": "worker", "group": "worker", "home": str(tmp_path / "home"), "root": str(self.root),
            "python": "/usr/bin/python3", "health_seconds": 0,
            "source": {"repository": "example/host-config", "checkout": str(self.checkout),
                       "config": "praxis/config.yaml", "lock": "praxis/requirements.lock",
                       "credential_mode": "deploy"},
            "service": {"Slice": "batch.slice", "TimeoutStopSec": "70min"},
        }
        self.config: HostConfigSpec = HOST_CONFIG.validate_python({**CONFIG, "deploy": spec})

    def run(self, argv: Sequence[str]) -> str:
        line = " ".join(argv)
        self.calls.append(line)
        if once := {word for word in self.fail_once if word in line}:
            self.fail_once -= once
            raise CommandFailed(Path(argv[0]).name, 1, "refused")
        if any(word in line for word in self.fail):
            raise CommandFailed(Path(argv[0]).name, 1, "refused")
        if argv[:2] == ["git", "init"]:
            (Path(argv[3]) / ".git").mkdir(parents=True)
        elif "checkout" in argv and "FETCH_HEAD" in argv:
            (self.checkout / "praxis").mkdir(parents=True, exist_ok=True)
            (self.checkout / "praxis/config.yaml").write_text("{}")
            (self.checkout / "praxis/requirements.lock").write_text(self.lock)
        elif "rev-parse" in argv:
            return self.commit
        elif argv[1:3] == ["-m", "venv"]:
            (Path(argv[3]) / "bin").mkdir(parents=True)
        elif "--render" in argv:
            out = Path(argv[-1])
            out.mkdir()
            for unit in (deploy.WORKER, deploy.TIMER):
                (out / unit).write_text("")
        elif argv[:2] == ["systemctl", "show"]:
            return f"ActiveState=active\nExecMainPID={next(self.pids)}"
        return ""

    def deployer(self) -> deploy.Deployer:
        return deploy.Deployer(self.config, run=self.run, units_dir=self.units_dir, sleep=lambda _: None)

    def deploy(self) -> tuple[str, str, str | None]:
        """The envelope status, the worker restarts of this run, and the release `current` names."""
        self.calls.clear()
        status, _ = self.deployer().deploy()
        current = self.root / "current"
        restarts = sum(line == f"systemctl restart {deploy.WORKER}" for line in self.calls)
        return status, str(restarts), current.resolve().name if current.exists() else None


def test_first_install_then_an_unchanged_head_restarts_nothing(tmp_path: Path) -> None:
    host = Host(tmp_path)
    assert host.deploy() == ("ok", "1", host.commit)
    release = host.root / "releases" / host.commit
    assert (host.units_dir / deploy.WORKER).resolve() == release / "systemd" / deploy.WORKER
    assert any(line.startswith("setpriv --reuid=worker") and line.endswith(" qualify") for line in host.calls)
    assert host.deploy() == ("ok", "0", host.commit)


def test_a_new_lock_builds_its_own_venv_and_prunes_to_current_and_previous(tmp_path: Path) -> None:
    host = Host(tmp_path)
    first = host.commit
    for number, commit in enumerate(("b" * 40, "c" * 40), start=2):
        host.commit, host.lock = commit, f"lock-{number}"
        assert host.deploy() == ("ok", "1", commit)
    assert {p.name for p in (host.root / "releases").iterdir()} == {"b" * 40, "c" * 40}
    assert len(list((host.root / "venvs").iterdir())) == 2
    assert (host.root / "previous").resolve().name == "b" * 40 and first not in str(host.calls)


def test_a_release_that_fails_qualification_never_replaces_the_running_one(tmp_path: Path) -> None:
    host = Host(tmp_path)
    _ = host.deploy()
    first, host.commit = host.commit, "b" * 40
    host.fail = {" qualify"}
    with pytest.raises(CommandFailed):
        _ = host.deploy()
    assert (host.root / "current").resolve().name == first
    assert not any("restart" in line for line in host.calls)


@pytest.mark.parametrize("failure", ["unhealthy", "systemctl restart", "systemctl show", "daemon-reload"])
def test_any_failure_after_the_swap_restores_the_previous_release_and_holds_the_commit(
        tmp_path: Path, failure: str) -> None:
    host = Host(tmp_path)
    first = host.commit
    _ = host.deploy()
    host.commit = "b" * 40
    if failure == "unhealthy":
        host.pids = iter(str(pid) for pid in range(100))
    else:
        host.fail_once = {failure}  # the rollback's own activation succeeds
    status, _, current = host.deploy()
    assert (status, current) == ("error", first)
    assert (host.root / "releases" / host.commit / ".held").exists()
    host.pids = iter(["7"] * 100)
    assert host.deploy() == ("error", "0", first)


def test_a_failed_first_install_leaves_no_release_running(tmp_path: Path) -> None:
    host = Host(tmp_path)
    host.pids = iter(str(pid) for pid in range(100))
    status, _, current = host.deploy()
    assert (status, current) == ("error", None)
    assert f"systemctl disable --now {deploy.WORKER} {deploy.BEAT_TIMER}" in host.calls
    assert not (host.units_dir / deploy.WORKER).exists()


def test_the_worker_unit_takes_its_identity_from_config_and_keeps_its_sandbox(tmp_path: Path) -> None:
    host = Host(tmp_path)
    worker = deploy.units(host.config)[deploy.WORKER]
    assert "User=worker\nGroup=worker\n" in worker and "Slice=batch.slice\n" in worker
    assert "ProtectSystem=strict\n" in worker and "NoNewPrivileges=yes\n" in worker
    spec = host.config.get("deploy")
    assert spec is not None
    weakened: Any = {**host.config, "deploy": {**spec, "service": {"ProtectSystem": "no"}}}
    with pytest.raises(ValueError, match="ProtectSystem"):
        _ = deploy.units(weakened)


def test_a_run_that_cannot_fetch_still_publishes_an_error_envelope(tmp_path: Path) -> None:
    host = Host(tmp_path)
    host.fail = {"fetch"}
    published: list[tuple[str, str]] = []

    def publish(status: str, summary: str) -> None:
        published.append((status, summary))
    assert deploy.main(host.config, render=None, publish=publish, deployer=host.deployer()) == 1
    assert published == [("error", "deploy failed: CommandFailed")]
