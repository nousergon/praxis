import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from test_runner import MODELS
from test_runner_ledger import ledger as ledger

from praxis.ledger import Ledger
from praxis.run import main

#: The model table and orders a config must carry; with no table, no model runs.
ORDERS: dict[str, object] = {"models": MODELS, "draft": ["codex"], "review": ["claude-api"]}


def test_admission_never_starts_a_cycle(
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
    admit = tmp_path / "admit.json"
    admit.write_text("[]")
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--admit", str(admit)])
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
        gate_backlog = None
        ledger = Ledger("postgres://unused-lazy")
        def once(self) -> str:
            return "idle"

        tracker_key = None

        def agent_lanes(self) -> tuple[dict[str, list[str]], ...]:
            return ()

    def bare_runner(config: dict[str, object], args: argparse.Namespace) -> Claimless:
        """`runner`'s signature; this pass never reaches the adapters it would build."""
        return Claimless()

    def record_day(self: Ledger, day: date, *, package_lines: int,
                   agent_lanes: tuple[dict[str, list[str]], ...],
                   tracker_key: str | None) -> dict[str, object]:
        """`publish_daily`'s signature, recording the day it would have written."""
        published.append(day)
        return {"unclaimable_agent_jobs": 1}

    monkeypatch.setattr(run_mod, "runner", bare_runner)
    monkeypatch.setattr(Ledger, "publish_daily", record_day)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1, "lease_seconds": 64,
        "sweep_day": {"timezone_name": "UTC", "start_hour": 0},
        "commands": {}, **ORDERS}))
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
    ({}, ["codex"], "agent lanes need native close_command and github.tracker_repo"),
    ({"close_command": ["c"], "github": {"tracker_repo": "example/tracker"}},
     ["nobody"], "invalid agent order"),
])
def test_agent_lanes_require_listed_models_and_native_tracker_settings(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    native: dict[str, Any], agents: list[str], error: str,
) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1,
        "lease_seconds": 64, "sweep_day": {"timezone_name": "UTC", "start_hour": 0}, "native": native,
        "agent_lanes": agents, **ORDERS}))
    monkeypatch.setenv("PRAXIS_TEST_DSN", ledger.dsn)
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--dry-run"])
    with pytest.raises(ValueError, match=error):
        main()


@pytest.mark.parametrize("before_claim", [False, True])
def test_a_worker_pass_writes_its_report_as_one_typed_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    before_claim: bool,
) -> None:
    """The ops host reads a pass's outcome from `--result-file` (`records.RunReport`), never from
    stdout's last line; a stale file from an earlier pass is removed first, so a pass that dies
    before its report leaves no file to misread."""
    from praxis import run as run_mod
    from praxis.process import CommandFailed
    from praxis.records import RUN_REPORT, CycleReport

    command = [sys.executable, "-c", "raise SystemExit(1)"]

    class Pass:
        lane = "codex"
        reason = "review did not pass"
        trace_spool = None
        retry_at = None
        gate_backlog = None
        ledger = Ledger("postgres://unused-lazy")
        adapters = run_mod.CommandAdapters(
            {step: command for step in ("budget", "draft", "review", "check", "land")}, 5)

        def once(self) -> str:
            try:
                self.adapters.command("budget" if before_claim else "review", {})
            except CommandFailed:
                if before_claim:
                    raise
            return "needs_fix"

        tracker_key = None

        def agent_lanes(self) -> tuple[dict[str, list[str]], ...]:
            return ()

    def bare_runner(config: dict[str, object], args: argparse.Namespace) -> Pass:
        return Pass()

    def no_day(self: Ledger, day: date, *, package_lines: int,
               agent_lanes: tuple[dict[str, list[str]], ...], tracker_key: str | None) -> dict[str, object]:
        return {}

    monkeypatch.setattr(run_mod, "runner", bare_runner)
    monkeypatch.setattr(Ledger, "publish_daily", no_day)
    config, result = tmp_path / "config.json", tmp_path / "result.json"
    config.write_text(json.dumps({"dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 1,
                                  "lease_seconds": 64, "sweep_day": {"timezone_name": "UTC", "start_hour": 0},
                                  "commands": {}, **ORDERS}))
    monkeypatch.setenv("PRAXIS_TEST_DSN", "postgres://unused-lazy")
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--result-file", str(result)])
    if before_claim:
        with pytest.raises(CommandFailed) as failed:
            main()
        outcome, reason = "error", str(failed.value)
    else:
        assert main() == 1
        outcome, reason = "needs_fix", "review did not pass"
        assert json.loads(capsys.readouterr().out)["result"] == outcome
    assert RUN_REPORT.validate_json(result.read_bytes()) == CycleReport(
        kind="cycle", lane="codex", result=outcome, reason=reason, unclassified_child_failures=1)
    result.write_text("stale")

    def broken(config: dict[str, object], args: argparse.Namespace) -> Pass:
        raise ValueError("no database")

    monkeypatch.setattr(run_mod, "runner", broken)
    with pytest.raises(ValueError, match="no database"):
        main()
    assert not result.exists()
    monkeypatch.setattr(sys, "argv", ["praxis-run", "--config", str(config), "--dry-run",
                                      "--result-file", str(result)])
    with pytest.raises(ValueError, match="--result-file reports a probe, a canary or a worker pass"):
        main()


def test_a_probe_report_is_typed_from_the_probe() -> None:
    """The probe and canary reports carry exactly what the ops host reads (model, family, route,
    stop, sent, ok), typed; a refused route has no family."""
    from praxis.records import RUN_REPORT, ProbeReport
    from praxis.run import probe_report
    refused = probe_report({"model": "m", "route": "refused: Refusal: agent command not installed",
                            "stop": "allowed", "ok": False})
    assert refused == ProbeReport(kind="probe", model="m", family=None, route=refused.route,
                                  stop="allowed", sent=False, ok=False)
    sent = probe_report({"model": "m", "family": "f", "route": "resolved", "sent": True, "usage": {},
                         "stop": "allowed", "ok": True})
    assert RUN_REPORT.validate_json(RUN_REPORT.dump_json(sent)) == sent
