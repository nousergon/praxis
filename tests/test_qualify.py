import ast
import json
import re
import sys
import tomllib
from datetime import UTC, datetime, timedelta
from importlib.metadata import packages_distributions
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Never, cast

import pytest

from praxis import qualify as q
from praxis.process import CommandFailed
from praxis.records import ProbeReport
from praxis.run import ReportRefused

NOW = datetime(2026, 1, 1, tzinfo=UTC)
TARGET = "example/repo"
MODEL_ROWS = {"agent": {"meter": "pace"}, "credit-agent": {"meter": "credit"}}


def test_qualification_imports_only_the_stdlib_praxis_and_declared_dependencies() -> None:
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    def normalize(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower()

    declared = {normalize(re.split(r"[^A-Za-z0-9_.-]", entry, maxsplit=1)[0])
                for entry in cast(list[str], project["dependencies"])}
    allowed = sys.stdlib_module_names | {"praxis"} | {
        module for module, distributions in packages_distributions().items()
        if any(normalize(name) in declared for name in distributions)
    }
    imports: set[str] = set()
    for node in ast.walk(ast.parse((root / "src/praxis/qualify.py").read_text())):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level <= 1
            imports.add("praxis" if node.level else (node.module or "").split(".")[0])
        elif isinstance(node, ast.Name):
            assert node.id != "__import__"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "__import__"
    assert "importlib" not in imports
    assert imports <= allowed, sorted(imports - allowed)


def findings(envelope: q.Json) -> list[q.Json]:
    return [json.loads(row["detail"]) for row in envelope["findings"]]


def test_probe_envelope_counts_only_routes_that_may_run() -> None:
    reports = [{"model": "agent", "ok": True}, {"model": "observer", "ok": False}]
    envelope = q.probe_envelope(reports, NOW)
    assert (envelope["check_id"], envelope["status"]) == ("praxis_probe", "attention")
    assert envelope["summary"] == "1 of 2 models resolve a route and may run now"
    assert envelope["ran_at"] == NOW.isoformat()
    assert findings(envelope) == reports
    assert q.probe_envelope(reports[:1], NOW)["status"] == "ok"
    assert q.probe_envelope([], NOW)["status"] == "attention"


def test_probe_routes_counts_run_verdict_missing_refusal() -> None:
    def probe(_name: str) -> ProbeReport:
        raise ReportRefused("verdict_missing", "exit 0 with no report")

    envelope = q.probe_routes({"agent": {}}, await_figure=lambda: True, probe=probe, publish=lambda _: None)

    assert findings(envelope)[0]["refusal"] == "verdict_missing"
    assert envelope["refusals"]["verdict_missing"] == 1


def test_probe_routes_records_timeouts_and_missing_reports() -> None:
    calls: list[str] = []
    published: list[q.Json] = []

    def wait() -> bool:
        calls.append("wait")
        return False

    def probe(name: str) -> ProbeReport:
        calls.append(name)
        if name == "slow":
            raise TimeoutExpired("probe", 1)
        if name == "missing":
            raise ReportRefused("verdict_missing", "exit 0 with no report")
        return ProbeReport(kind="probe", model=name, family=None, route="resolved", stop="allowed",
                           sent=False, ok=True)

    envelope = q.probe_routes({name: {} for name in ("agent", "slow", "missing")},
                              await_figure=wait, probe=probe, publish=published.append)
    assert calls == ["wait", "agent", "slow", "missing"]
    assert findings(envelope) == [
        {"model": "agent", "family": None, "route": "resolved", "stop": "allowed", "sent": False, "ok": True},
        {"model": "slow", "ok": False, "error": "TimeoutExpired"},
        {"model": "missing", "ok": False, "refusal": "verdict_missing",
         "detail": "verdict_missing: exit 0 with no report"},
    ]
    assert envelope["refusals"] == {"verdict_missing": 1, "verdict_invalid": 0, "verdict_exit_mismatch": 0}
    assert published == [envelope]


@pytest.mark.parametrize(("observed", "fresh"), [
    (NOW.isoformat(), True), ((NOW - timedelta(seconds=900)).isoformat(), True),
    ((NOW - timedelta(seconds=901)).isoformat(), False), ((NOW + timedelta(seconds=1)).isoformat(), False),
    (NOW.replace(tzinfo=None).isoformat(), False), ("malformed", False), (None, False),
])
def test_spend_figure_must_have_a_recent_aware_timestamp(observed: str | None, fresh: bool) -> None:
    assert q.figure_fresh({"observed_at": observed}, NOW, max_age_seconds=900) is fresh
    assert q.figure_fresh([], NOW, max_age_seconds=900) is False


def test_probe_waits_for_the_first_fresh_figure_after_install() -> None:
    now = datetime.now(UTC)
    figures = iter(["broken", json.dumps({"observed_at": (now - timedelta(hours=2)).isoformat()}),
                    json.dumps({"observed_at": now.isoformat()})])
    ticks = iter([0.0, 15.0, 30.0])
    paused: list[float] = []
    assert q.await_spend_figure(
        {"agent": {"meter": "spend", "provider": "example-provider"}}, lambda: next(figures),
        provider="example-provider", max_age_seconds=900, clock=lambda: next(ticks), pause=paused.append,
    )
    assert paused == [q.PROBE_FIGURE_POLL_SECONDS] * 2


def test_probe_wait_is_bounded_and_unused_without_matching_meter() -> None:
    def unavailable() -> bytes:
        raise OSError("meter unavailable")

    ticks = iter(range(0, 10_000, q.PROBE_FIGURE_POLL_SECONDS))
    paused: list[float] = []
    assert not q.await_spend_figure(
        {"agent": {"meter": "spend", "provider": "example-provider"}}, unavailable,
        provider="example-provider", max_age_seconds=900,
        clock=lambda: float(next(ticks)), pause=paused.append,
    )
    assert sum(paused) == q.PROBE_FIGURE_WAIT_SECONDS - q.PROBE_FIGURE_POLL_SECONDS
    assert q.await_spend_figure(MODEL_ROWS, unexpected, provider="example-provider", max_age_seconds=900)


def test_setup_check_records_failing_step_and_masked_git_detail(tmp_path: Path) -> None:
    class Git:
        def fetched(self, repo: Path, branch: str) -> str:
            assert branch == "main"
            if repo.name == "bad":
                raise CommandFailed("git", 128, "fatal: could not read Username | token mint failed")
            return "a" * 40

        def git(self, repo: Path, *args: str) -> str:
            commands.append((repo, args))
            return ""

    commands: list[tuple[Path, tuple[str, ...]]] = []
    published: list[q.Json] = []
    repositories = {"example/good": tmp_path / "good", "example/bad": tmp_path / "bad"}
    envelope = q.setup_check(repositories, tmp_path / "worktrees", base_for=lambda _: "main",
                             git=Git(), publish=published.append)
    assert published == [envelope]
    assert (envelope["check_id"], envelope["status"]) == ("praxis_setup", "attention")
    assert envelope["summary"] == "1 of 2 repositories set up a draft worktree"
    bad, good = findings(envelope)
    assert bad == {"repo": "example/bad", "ok": False, "step": "fetch", "error": "CommandFailed",
                   "program": "git", "returncode": 128,
                   "detail": "fatal: could not read Username | token mint failed"}
    assert good == {"repo": "example/good", "ok": True}
    (repo, add), (remove_repo, remove) = commands
    assert repo == remove_repo == repositories["example/good"].resolve()
    assert add[:3] == ("worktree", "add", "--detach") and add[-1] == "a" * 40
    assert remove == ("worktree", "remove", "--force", add[3])


def test_registry_validation_accepts_new_rows_and_refuses_an_invalid_replacement() -> None:
    registry = "models:\n  - id: chat-model\n    native_egress: true\n"
    assert q.registry_text(registry) == registry
    updated = registry + "  - id: another\n"
    assert q.registry_text(updated) == updated
    for invalid in ("models: []\n", "models: [missing-id]\n", "models: [{id: 42}]\n"):
        with pytest.raises(ValueError, match="not a model registry"):
            q.registry_text(invalid)


def unexpected(*_args: object) -> Never:
    raise AssertionError("unexpected qualification operation")
