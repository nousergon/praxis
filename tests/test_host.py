"""The operator's host configuration: one file, every host path and hook derived from it."""
import json
from pathlib import Path

import pytest
import yaml

from praxis import host

CONFIG: dict[str, object] = {
    "state_root": "/srv/praxis",
    "region": "test-region-1",
    "tracker": "example/tracker",
    "dsn_parameter": "/example/praxis/dsn",
    "credential_helper": ["git-credential-github-app"],
    "heartbeat_destination": "s3://example-bucket/heartbeat/",
    "interfaces": {"gate_toolchain": "/srv/toolchain/bin",
                   "measure_tools": {"ruff": "/srv/tools/ruff", "basedpyright": "/srv/tools/basedpyright",
                                     "python": "/srv/tools/python"},
                   "router_command": ["python", "-m", "router"]},
    "routes": {"example/app": {"gate": ["publication"], "public": True},
               "example/ops": {"gate": ["credentials", "box"], "queue": True, "box": ["make", "check"]}},
    "excluded": {"example/trading": "propose-only"},
    "runner": {"command_timeout_seconds": 900, "lease_seconds": 3900,
               "models": {"m": {"family": "f", "transport": "cli", "meter": "pace", "draft": ["low"],
                                "visibility": ["public"], "draft_argv": ["m"], "review_argv": ["m"]}}},
    "adapters": {"timeout_seconds": 840},
}


def write(tmp_path: Path, config: dict[str, object]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_config_check_accepts_a_host_file_and_every_hook_runs_this_command(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write(tmp_path, CONFIG)
    assert host.main(["--config", str(path), "config", "check"]) == 0
    assert json.loads(capsys.readouterr().out) == {"valid": True, "routes": 2}
    document = host.runtime(host.load(path), ["praxis"])
    native = document["native"]
    assert native["repositories"]["example/ops"] == "/srv/praxis/repos/ops"
    assert native["routes"]["example/app"]["check"] == ["praxis", "gate", "--repo", "example/app",
                                                        "--base", "{base}"]
    assert native["routes"]["example/ops"]["landing_command"] == ["praxis", "landing"]
    assert "landing_command" not in native["routes"]["example/app"]
    assert native["public_repos"] == ["example/app"]
    assert document["dsn_env"] == host.DSN_ENV and native["timeout_seconds"] == 840


def test_a_derived_setting_configured_by_hand_is_refused(tmp_path: Path) -> None:
    """One home: a hand-written repository path or hook would shadow the derived one."""
    path = write(tmp_path, {**CONFIG, "adapters": {"repositories": {}}})
    with pytest.raises(ValueError, match="derived settings may not be configured: repositories"):
        host.runtime(host.load(path), ["praxis"])


@pytest.mark.parametrize(("change", "reason"), [
    ({"routes": {"example/app": {"gate": ["tests"], "public": True}}}, "public route must run"),
    ({"routes": {"example/app": {"gate": ["box"]}}}, "box gate step exactly when"),
    ({"routes": {"example/app": {"gate": ["tests"]}, "other/app": {"gate": ["tests"]}}}, "share a checkout"),
    ({"excluded": {"example/app": "no"}}, "excluded repository has a route"),
    ({"dsn_parameter": "postgresql://user:secret@host/db"}, "dsn_parameter"),
    ({"state_root": "relative/root"}, "paths must be absolute"),
    ({"extra": 1}, "extra"),
])
def test_a_host_file_that_could_misroute_or_hold_a_secret_is_refused(
        tmp_path: Path, change: dict[str, object], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        host.load(write(tmp_path, {**CONFIG, **change}))
