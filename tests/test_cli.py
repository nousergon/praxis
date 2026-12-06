import json
import sys

import pytest
from test_runner_ledger import DSN, ledger  # noqa: F401

from praxis.run import main


def test_schema_install_never_starts_a_cycle(ledger, tmp_path, monkeypatch):  # noqa: F811
    marker = tmp_path / "model-called"
    command = [sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"]
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1, "lease_seconds": 64,
        "sweep_day": {"timezone_name": "UTC", "start_hour": 0},
        "commands": {step: command for step in ("budget", "draft", "review", "check", "land")},
    }))
    monkeypatch.setenv("PRAXIS_TEST_DSN", DSN)
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--install-schema"])
    assert main() == 0
    assert not marker.exists()


def test_old_native_config_can_preview_without_new_runtime_fields(ledger, tmp_path, monkeypatch):  # noqa: F811
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1,
        "lease_seconds": 64, "sweep_day": {"timezone_name": "UTC", "start_hour": 0}, "native": {}}))
    monkeypatch.setenv("PRAXIS_TEST_DSN", DSN)
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--dry-run"])
    assert main() == 0


def test_cli_cannot_enable_disabled_credit_lane(ledger, tmp_path, monkeypatch):  # noqa: F811
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1,
        "lease_seconds": 64, "sweep_day": {"timezone_name": "UTC", "start_hour": 0}, "native": {},
        "draft_lanes": ["codex"]}))
    monkeypatch.setenv("PRAXIS_TEST_DSN", DSN)
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config),
                                    "--lane", "claude-api", "--dry-run"])
    with pytest.raises(ValueError, match="enabled"):
        main()
