import json
import sys

import pytest
from test_runner import MODELS
from test_runner_ledger import DSN, ledger  # noqa: F401

from praxis.run import main

#: The model table and orders a config must carry; with no table, no model runs.
ORDERS = {"models": MODELS, "draft": ["codex"], "review": ["claude-api"]}


def test_schema_install_never_starts_a_cycle(ledger, tmp_path, monkeypatch):  # noqa: F811
    marker = tmp_path / "model-called"
    command = [sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"]
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1, "lease_seconds": 64,
        "sweep_day": {"timezone_name": "UTC", "start_hour": 0},
        "commands": {step: command for step in ("budget", "draft", "review", "check", "land")}, **ORDERS,
    }))
    monkeypatch.setenv("PRAXIS_TEST_DSN", DSN)
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--install-schema"])
    assert main() == 0
    assert not marker.exists()


def test_native_config_can_preview_without_runtime_fields(ledger, tmp_path, monkeypatch):  # noqa: F811
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1,
        "lease_seconds": 64, "sweep_day": {"timezone_name": "UTC", "start_hour": 0}, "native": {},
        **ORDERS}))
    monkeypatch.setenv("PRAXIS_TEST_DSN", DSN)
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--dry-run"])
    assert main() == 0


def test_cli_cannot_enable_disabled_credit_lane(ledger, tmp_path, monkeypatch):  # noqa: F811
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1,
        "lease_seconds": 64, "sweep_day": {"timezone_name": "UTC", "start_hour": 0}, "native": {},
        **ORDERS}))
    monkeypatch.setenv("PRAXIS_TEST_DSN", DSN)
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config),
                                    "--lane", "claude-api", "--dry-run"])
    with pytest.raises(ValueError, match="enabled"):
        main()


@pytest.mark.parametrize(("native", "agents", "error"), [
    ({}, ["codex"], "agent lanes need the native close_command and file_command"),
    ({"close_command": ["c"], "file_command": ["f"]}, ["nobody"], "invalid agent order"),
])
def test_agent_lanes_are_listed_models_with_both_commands(ledger, tmp_path, monkeypatch, native, agents,  # noqa: F811
                                                          error):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1,
        "lease_seconds": 64, "sweep_day": {"timezone_name": "UTC", "start_hour": 0}, "native": native,
        "agent_lanes": agents, **ORDERS}))
    monkeypatch.setenv("PRAXIS_TEST_DSN", DSN)
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--dry-run"])
    with pytest.raises(ValueError, match=error):
        main()
