import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pytest
from test_runner import MODELS
from test_runner_ledger import ledger as ledger

from praxis.ledger import Ledger
from praxis.run import main

#: The model table and orders a config must carry; with no table, no model runs.
ORDERS: dict[str, object] = {"models": MODELS, "draft": ["codex"], "review": ["claude-api"]}


def test_schema_install_never_starts_a_cycle(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = tmp_path / "model-called"
    command = [sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"]
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1, "lease_seconds": 64,
        "sweep_day": {"timezone_name": "UTC", "start_hour": 0},
        "commands": {step: command for step in ("budget", "draft", "review", "check", "land", "state")},
        **ORDERS,
    }))
    monkeypatch.setenv("PRAXIS_TEST_DSN", ledger.dsn)
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--install-schema"])
    assert main() == 0
    assert not marker.exists()


def test_a_claimless_pass_publishes_the_daily_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """praxis PR 93 review: with only stranded agent jobs queued every pass idles, and a pass
    that claimed nothing published no metrics, so the stranded count went unreported exactly
    when it mattered. Every pass publishes; an idle pass already writes its selection to the
    same daily row, so publishing wakes no database."""
    from praxis import run as run_mod

    published: list[object] = []

    class Claimless:
        lane = "codex"
        reason = ""
        trace_spool = None
        ledger = Ledger("postgres://unused-lazy")
        def once(self) -> str:
            return "idle"

        def agent_lanes(self) -> tuple[dict[str, list[str]], ...]:
            return ()

    def bare_runner(config: dict[str, object], args: argparse.Namespace) -> Claimless:
        """`runner`'s signature; this pass never reaches the adapters it would build."""
        return Claimless()

    def record_day(self: Ledger, day: date, *, old_engine_lines: int, package_lines: int,
                   agent_lanes: tuple[dict[str, list[str]], ...]) -> dict[str, object]:
        """`publish_daily`'s signature, recording the day it would have written."""
        published.append(day)
        return {"unclaimable_agent_jobs": 1}

    monkeypatch.setattr(run_mod, "runner", bare_runner)
    monkeypatch.setattr(Ledger, "publish_daily", record_day)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1, "lease_seconds": 64,
        "sweep_day": {"timezone_name": "UTC", "start_hour": 0},
        "commands": {}, "old_engine_files": [], **ORDERS}))
    monkeypatch.setenv("PRAXIS_TEST_DSN", "postgres://unused-lazy")
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--lane", "codex"])
    assert main() == 0
    assert len(published) == 1
    assert json.loads(capsys.readouterr().out)["metrics"] == {"unclaimable_agent_jobs": 1}


def test_native_config_can_preview_without_runtime_fields(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1,
        "lease_seconds": 64, "sweep_day": {"timezone_name": "UTC", "start_hour": 0}, "native": {},
        **ORDERS}))
    monkeypatch.setenv("PRAXIS_TEST_DSN", ledger.dsn)
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--dry-run"])
    assert main() == 0


def test_cli_cannot_enable_disabled_credit_lane(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1,
        "lease_seconds": 64, "sweep_day": {"timezone_name": "UTC", "start_hour": 0}, "native": {},
        **ORDERS}))
    monkeypatch.setenv("PRAXIS_TEST_DSN", ledger.dsn)
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config),
                                    "--lane", "claude-api", "--dry-run"])
    with pytest.raises(ValueError, match="enabled"):
        main()


@pytest.mark.parametrize(("native", "agents", "error"), [
    ({}, ["codex"], "agent lanes need the native close_command and file_command"),
    ({"close_command": ["c"], "file_command": ["f"]}, ["nobody"], "invalid agent order"),
])
def test_agent_lanes_are_listed_models_with_both_commands(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    native: dict[str, list[str]], agents: list[str], error: str,
) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1,
        "lease_seconds": 64, "sweep_day": {"timezone_name": "UTC", "start_hour": 0}, "native": native,
        "agent_lanes": agents, **ORDERS}))
    monkeypatch.setenv("PRAXIS_TEST_DSN", ledger.dsn)
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--dry-run"])
    with pytest.raises(ValueError, match=error):
        main()
