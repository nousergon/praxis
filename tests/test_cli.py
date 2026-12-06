import json
import sys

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
