import ast
import json
import re
import sys
import tomllib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from importlib.metadata import packages_distributions
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Never, cast

import pytest

from praxis import qualify as q
from praxis.issue_spec import specification
from praxis.process import CommandFailed
from praxis.records import Complexity, Issue, ProbeReport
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


def test_authority_names_missing_import_without_exposing_the_import_error() -> None:
    def broken_import() -> None:
        raise ImportError("private detail", name="example_library")

    with pytest.raises(q.SafeReason, match=r"^authority import failed: example_library$") as exc:
        q.validate_authority(check_imports=broken_import, hold_reason=unexpected,
                             check_red_lines=unexpected, load_holds=unexpected)
    assert exc.value.__suppress_context__


def test_authority_distinguishes_a_hold_from_loading_hold_data() -> None:
    calls: list[str] = []
    q.validate_authority(check_imports=lambda: calls.append("imports"), hold_reason=lambda: None,
                         check_red_lines=lambda: calls.append("red_lines"),
                         load_holds=lambda: calls.append("holds"))
    assert calls == ["imports", "red_lines", "holds"]
    with pytest.raises(q.SafeReason, match="authority runtime unavailable or held: paused"):
        q.validate_authority(check_imports=lambda: None, hold_reason=lambda: "paused",
                             check_red_lines=unexpected, load_holds=unexpected)


@pytest.mark.parametrize("failure", [
    RuntimeError("sensitive provider output"),
    CommandFailed("git", 128, "fatal: could not read Username " + "x" * 900),
    type("CommandFailed", (RuntimeError,), {"__module__": "elsewhere"})("sensitive provider output"),
])
def test_failed_qualification_step_logs_only_safe_context(
    failure: RuntimeError, capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(type(failure)), q.qualification_step("fetch", "fixture-run", target=TARGET):
        raise failure
    output = capsys.readouterr().out
    row = json.loads(output)
    assert row["step"] == "fetch" and row["run_id"] == "fixture-run" and row["target"] == TARGET
    assert row["outcome"] == "error" and row["seconds"] >= 0
    assert row["error"] == type(failure).__name__ and "sensitive" not in output
    if isinstance(failure, CommandFailed):
        assert row["program"] == "git" and row["returncode"] == 128
        assert row["detail"].startswith("fatal: could not read Username") and len(row["detail"]) == 600
    else:
        assert {"program", "returncode", "detail"}.isdisjoint(row)


@pytest.fixture
def config(tmp_path: Path) -> q.QualificationConfig:
    pin = tmp_path / "pin"
    install_id = tmp_path / "identity"
    pin.write_text("a" * 40)
    install_id.write_text("b" * 64)
    return q.QualificationConfig(
        TARGET, pin, install_id, tmp_path / "receipt.json", (1, 2, 3), "ready:example",
        MODEL_ROWS, ("agent",), ("credit-agent",), ("agent",),
    )


def issue_spec(body: str, number: int, complexity: str) -> Issue:
    return specification(body, number, tracker_key="example", target=TARGET,
                         complexity=cast(Complexity, complexity))


class Ledger:
    def __init__(self, *, stage: str = "ready") -> None:
        self.stage = stage
        self.admitted: list[int] = []
        self.history: list[tuple[str, int, q.Json]] = []

    def admit(self, issue: Issue, *, adopt_ready: bool) -> None:
        assert issue.repo == "example" and adopt_ready
        self.admitted.append(issue.issue)

    def get(self, repo: str, issue: int) -> q.Json:
        assert repo == "example" and issue in self.admitted
        return {"stage": self.stage, "engine": "praxis-run" if self.stage == "ready" else ""}

    def preview(self, limit: int) -> list[int]:
        return self.admitted[:limit]

    def record_evidence(self, repo: str, issue: int, report: q.Json) -> None:
        self.history.append((repo, issue, report))


@pytest.fixture
def bindings() -> q.QualificationIO:
    return q.QualificationIO(
        check_authority=lambda: None, read_issue=unexpected, issue_spec=issue_spec,
        open_ledger=unexpected, dry_run=unexpected, preflight=unexpected, budget=unexpected,
        base=unexpected, git=unexpected,
    )


def test_a_legacy_review_cannot_be_readmitted_as_a_ready_issue(
    config: q.QualificationConfig, bindings: q.QualificationIO,
) -> None:
    ledger = Ledger(stage="reviewing")

    def read_issue(_number: int) -> q.Json:
        return {"state": "OPEN", "labels": [{"name": "ready:example"}, {"name": "complexity:low"}],
                "body": "## Files\n`example.py`\n## Checks\n`pytest`\n## Acceptance\nWorks"}

    with pytest.raises(ValueError, match="bootstrap issue is held or terminal"):
        q.qualify(config, replace(bindings, open_ledger=lambda: ledger, read_issue=read_issue))
    assert ledger.admitted == [1]
    assert not config.receipt_file.exists()


def test_authority_failure_prevents_qualification_even_with_receipt(
    config: q.QualificationConfig, bindings: q.QualificationIO,
) -> None:
    config.receipt_file.write_text("unreadable receipt")

    def unavailable() -> None:
        raise RuntimeError("authority runtime unavailable")

    with pytest.raises(RuntimeError, match="authority runtime unavailable"):
        q.qualify(config, replace(bindings, check_authority=unavailable))


@pytest.mark.parametrize("credit_ready", [True, False, None])
def test_upgrade_revalidates_runtime_without_readmitting_consumed_issues(
    config: q.QualificationConfig, bindings: q.QualificationIO, credit_ready: bool | None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evidence = [{"repo": "example", "issue": number, "stage": "ready"} for number in (1, 2, 3)]
    previous = {"pin": "d" * 40, "install_id": "e" * 64,
                "issues": evidence, "credential_push": {"head": "c" * 40}}
    config.receipt_file.write_text(json.dumps(previous))
    ledger = Ledger()
    commands: list[tuple[str, ...]] = []
    branch = "praxis/credential-proof-" + "a" * 12

    def dry_run(limit: int) -> int:
        assert limit == 3
        return 0

    def budget(names: list[str]) -> q.Json:
        assert names == ["agent", "credit-agent"]
        return {"models": {"draft": {}, "review": {}}, "credit": {"credit-agent": {"allowed": credit_ready}}}

    def git(*args: str) -> str:
        commands.append(args)
        if args[0] == "rev-parse":
            return "c" * 40
        if args[0] == "ls-remote":
            return "c" * 40 + f"\trefs/heads/{branch}"
        return ""

    io = replace(bindings, open_ledger=lambda: ledger, dry_run=dry_run, preflight=lambda: '{"checked": true}',
                 budget=budget, git=git, base=lambda: "main")
    if credit_ready is not True:
        with pytest.raises(ValueError, match="credit review route unavailable"):
            q.qualify(config, io)
        assert not commands and not ledger.history
        assert json.loads(config.receipt_file.read_text()) == previous
        return

    report = q.qualify(config, io)
    assert report["issues"] == evidence and report["initial_pin"] == "d" * 40 and report["pin"] == "a" * 40
    assert not ledger.admitted and ledger.history == [("example", number, report) for number in (1, 2, 3)]
    assert commands == [("fetch", "origin", "main"), ("rev-parse", "origin/main"),
                        ("push", "origin", "c" * 40 + f":refs/heads/{branch}"),
                        ("ls-remote", "origin", f"refs/heads/{branch}")]
    assert json.loads(config.receipt_file.read_text()) == report
    logs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {row["run_id"] for row in logs} == {report["run_id"]}
    assert all(row["outcome"] == "ok" and row["seconds"] >= 0 for row in logs)
    assert [row["step"] for row in logs] == [
        "authority", "issues", "dry_run", "runtime_preflight", "budget",
        "fetch", "head", "credential_push", "verify_push", "receipt",
    ]
