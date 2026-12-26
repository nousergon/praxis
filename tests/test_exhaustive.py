"""Closed-set exhaustiveness: unknown members raise AssertionError and fail static type checks."""
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import pytest
from test_runner_ledger import READY

from praxis.adapters import GitAdapters
from praxis.ledger import Ledger
from praxis.ledger_base import Claim
from praxis.reasons import previous_stages, requeue_bucket
from praxis.run import Runner
from praxis.verdict import cli_text


def _claim() -> Claim:
    return Claim(
        repo="example/project",
        issue=1,
        token="tok",
        specification={"repo": "example/project", "issue": 1, "complexity": "low"},
        visibility="public",
    )


def test_cli_text_rejects_unknown_output_form() -> None:
    bad: Any = "yaml"
    with pytest.raises(AssertionError):
        cli_text("{}", bad)


def test_previous_stages_rejects_unknown_stage() -> None:
    bad: Any = "archived"
    with pytest.raises(AssertionError):
        previous_stages(bad)


def test_requeue_bucket_rejects_unknown_action() -> None:
    bad: Any = "defer"
    with pytest.raises(AssertionError):
        requeue_bucket(bad)


def test_runner_refusals_rejects_unknown_meter() -> None:
    class StubAdapters:
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            return {}

    models: dict[str, dict[str, Any]] = {
        "m": {
            "family": "a", "transport": "cli", "meter": "unknown_meter",
            "meter_key": "m", "draft": ["low"], "visibility": ["public"], "decline": [],
        },
    }
    class NoClosedCredit(Ledger):
        def payment_refused(self, sources: list[str], since: datetime) -> dict[str, str]:
            return {}

    runner = Runner(NoClosedCredit("postgresql://invalid"), StubAdapters(), lease_seconds=60, models=models,
                    admission=READY)
    with pytest.raises(AssertionError):
        runner.refusals({}, datetime.now(UTC), ["m"])


def test_runner_refused_rejects_unknown_step() -> None:
    class StubAdapters:
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            return {}

    models: dict[str, dict[str, Any]] = {
        "m": {
            "family": "a", "transport": "cli", "meter": "pace",
            "meter_key": "m", "draft": ["low"], "visibility": ["public"], "decline": [],
        },
    }
    runner = Runner(Ledger("postgresql://invalid"), StubAdapters(), lease_seconds=60, models=models,
                    admission=READY)
    bad_step: Any = "review"
    with pytest.raises(AssertionError):
        runner.refused(_claim(), bad_step, {"pushed": False, "reason": "nope"})


def test_runner_settle_rejects_unknown_settled_kind() -> None:
    class StubAdapters:
        commands: ClassVar[dict[str, list[str]]] = {"close": ["close"]}

        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            return {}

    models: dict[str, dict[str, Any]] = {
        "m": {
            "family": "a", "transport": "cli", "meter": "pace",
            "meter_key": "m", "draft": ["low"], "visibility": ["public"], "decline": [],
        },
    }
    runner = Runner(Ledger("postgresql://invalid"), StubAdapters(), lease_seconds=60, models=models,
                    admission=READY)
    bad_kind: Any = "duplicate"
    with pytest.raises(KeyError):
        runner.settle(bad_kind, _claim(), {}, {}, [])


def _adapter(tmp_path: Path, **extra: object) -> GitAdapters:
    valid_models: dict[str, dict[str, Any]] = {
        "m": {
            "family": "a", "transport": "cli", "meter": "pace",
            "draft": ["low"], "visibility": ["public"],
            "draft_argv": ["true"], "review_argv": ["true"],
        },
    }
    return GitAdapters({"worktrees": str(tmp_path), "timeout_seconds": 5, "models": valid_models, **extra})


def test_git_adapters_ask_rejects_unknown_transport(tmp_path: Path) -> None:
    adapters = _adapter(tmp_path)
    adapters.models["m"]["transport"] = "grpc"
    with pytest.raises(AssertionError):
        adapters.ask("m", tmp_path, "prompt", {"claim": "c1"}, "0" * 40)


def test_git_adapters_budget_rejects_unknown_meter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapters = _adapter(tmp_path, budget_command=["true"])
    adapters.models["m"]["meter"] = "unknown_meter"

    def _empty_budget(*_args: object, **_kwargs: object) -> str:
        return "{}"

    monkeypatch.setattr(adapters, "command", _empty_budget)
    with pytest.raises(AssertionError):
        adapters.budget(["m"])


def test_git_adapters_invoke_rejects_unknown_step(tmp_path: Path) -> None:
    adapters = _adapter(tmp_path)
    with pytest.raises(ValueError, match="unknown step"):
        adapters.invoke("archive", {})

