import ast
import json
import re
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from subprocess import TimeoutExpired
from typing import cast

import pytest

from praxis import canary
from praxis.ledger import ENGINE, VISIBILITY, Ledger, RequeueOutcome
from praxis.records import CanaryReport, GateRefusal, ProbeReport
from praxis.run import ReportRefused

ITEM = "example/repo#1"
NOW = datetime(2025, 1, 1, tzinfo=UTC)


def test_canary_imports_only_stdlib_praxis_and_declared_dependencies() -> None:
    source = Path(canary.__file__)
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as project:
        dependencies = tomllib.load(project)["project"]["dependencies"]
    # The distribution and import names differ for the psycopg2 wheel.
    aliases = {"psycopg2-binary": "psycopg2"}
    declared = {
        aliases.get(name, name.replace("-", "_"))
        for entry in dependencies if (name := re.split(r"[^a-zA-Z0-9_-]", str(entry), maxsplit=1)[0])
    }
    allowed = sys.stdlib_module_names | declared | {"praxis"}
    imports: set[str] = set()
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            imports.add(node.module.split(".")[0])
    assert imports <= allowed, f"Undeclared imports: {sorted(imports - allowed)}"


def config(item: str = ITEM) -> canary.Json:
    return {"canary": {"model": "a", "item": item}}


def failure_fields(exc: Exception) -> canary.Json:
    return {"error": type(exc).__name__}


def result(outcome: str) -> CanaryReport:
    probe = ProbeReport(kind="probe", model="child-model", family="example", route="resolved",
                        stop="", sent=True, ok=True)
    return CanaryReport(kind="canary", probe=probe, canary=outcome, ok=outcome == "landed")


def read(path: Path) -> canary.Json:
    return cast(canary.Json, json.loads(path.read_text()))


def write(path: Path, report: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report))


@pytest.fixture
def run(tmp_path: Path) -> canary.CanaryRun:
    def unexpected_child(_: list[str], _timeout: float) -> CanaryReport:
        pytest.fail("unexpected child execution")

    return canary.CanaryRun(
        receipt_path=lambda model: tmp_path / "receipts" / f"{model}.json",
        installed_version=lambda: "pin+config",
        choose_item=lambda _: None,
        requeue=lambda _: 0,
        execute=unexpected_child,
        ledger_reason=lambda _: None,
        failure_fields=failure_fields,
    )


def test_no_configured_canary_runs_or_publishes_nothing(run: canary.CanaryRun) -> None:
    def publish(_: canary.Json) -> None:
        pytest.fail("unexpected publication")

    assert canary.run_canary({}, run, publish) == {"canary": "none configured"}
    assert canary.run_canary({"canary": {"model": "a"}}, run, publish) == {"canary": "none configured"}


def test_canary_writes_started_before_running_and_republishes_finished_receipt(run: canary.CanaryRun) -> None:
    calls: list[list[str]] = []
    published: list[canary.Json] = []

    def execute(args: list[str], timeout: float) -> CanaryReport:
        assert timeout == 4200
        assert read(run.receipt_path("a"))["canary"] == "started"
        calls.append(args)
        return result("landed")

    run = replace(run, execute=execute)
    envelope = canary.run_canary(config(), run, published.append)
    receipt = read(run.receipt_path("a"))
    assert envelope == canary.canary_envelope(receipt)
    assert receipt["model"] == "a" and receipt["item"] == ITEM and receipt["sent"] is True
    assert "kind" not in receipt and "finished_at" in receipt
    assert envelope["status"] == "ok"
    assert envelope["findings"] == [{"key": "report", "detail": json.dumps(receipt, sort_keys=True)}]
    assert canary.run_canary(config(), run, published.append) == envelope
    assert calls == [["--canary", "a", "--item", ITEM]] and published == [envelope, envelope]


def test_named_canary_requeues_a_failed_item_before_running(run: canary.CanaryRun) -> None:
    def requeue(keys: list[tuple[str, int]], *, reason: str, now: datetime, environment: str,
                before: datetime) -> RequeueOutcome:
        assert keys == [("repo", 1)] and reason == "requeued for the configured canary"
        assert before == now and now.tzinfo is UTC and environment == "example-environment"
        return RequeueOutcome(ready=1)

    def requeue_item(item: str) -> int | None:
        return canary.canary_requeue(item, requeue_outcomes=requeue,
                                    environment=lambda: "example-environment", failure_fields=failure_fields)

    def execute(_: list[str], _timeout: float) -> CanaryReport:
        return result("landed")

    run = replace(run, requeue=requeue_item, execute=execute)
    assert canary.run_one_canary(canary.canary_specs(config())[0], run)["requeued_for_canary"] == 1


def test_cut_off_canary_runs_again(run: canary.CanaryRun) -> None:
    path = run.receipt_path("a")
    write(path, {"model": "a", "item": ITEM, "canary": "started"})
    def execute(_: list[str], _timeout: float) -> CanaryReport:
        return result("needs fix")

    run = replace(run, execute=execute)
    envelope = canary.run_canary(config(), run, lambda _: None)
    assert envelope["status"] == "attention" and "needs fix" in str(envelope["summary"])
    assert read(path)["canary"] == "needs fix"


def test_child_timeout_is_recorded_and_the_receipt_is_reused(run: canary.CanaryRun) -> None:
    def execute(*_: object) -> CanaryReport:
        raise TimeoutExpired("run", 1)

    seen = canary.run_canary(config(), replace(run, execute=execute), lambda _: None)
    assert seen["status"] == "attention" and "no outcome" in str(seen["summary"])
    assert read(run.receipt_path("a"))["error"] == "TimeoutExpired"
    assert canary.run_canary(config(), run, lambda _: None) == seen


@pytest.mark.parametrize(("reason", "detail"), [
    ("verdict_missing", "exit 0 with no report"),
    ("verdict_invalid", "1 validation error(s)"),
    ("verdict_invalid", "a probe report, not a CanaryReport"),
    ("verdict_exit_mismatch", "exit 1 with ok=True"),
])
def test_run_report_refusal_is_recorded_on_canary_receipt(
    run: canary.CanaryRun, reason: GateRefusal, detail: str,
) -> None:
    def execute(*_: object) -> CanaryReport:
        raise ReportRefused(reason, detail)

    envelope = canary.run_canary(config(), replace(run, execute=execute), lambda _: None)
    receipt = read(run.receipt_path("a"))
    assert (receipt["canary"], receipt["ok"], receipt["refusal"]) == ("no outcome", False, reason)
    assert receipt["detail"] == f"{reason}: {detail}"
    assert envelope["status"] == "attention"
    assert envelope["refusals"] == {
        code: int(code == reason) for code in ("verdict_missing", "verdict_invalid", "verdict_exit_mismatch")
    }


@pytest.mark.parametrize("text", ["", "not json", "[]", '{"item": "example/repo#1"}',
                                  '{"item": "example/repo#9", "canary": "landed"}', *[
    json.dumps({"item": ITEM, "canary": outcome})
    for outcome in ("budget_stop", "idle", "started", "setup_hold", "not run: probe --send failed")
]])
def test_receipt_without_an_outcome_for_this_item_is_unspent(tmp_path: Path, text: str) -> None:
    path = tmp_path / "receipt.json"
    path.write_text(text)
    assert canary.canary_receipt(path, ITEM) is None
    assert canary.canary_receipt(tmp_path / "absent.json", ITEM) is None


@pytest.mark.parametrize("outcome", ["landed", "needs_fix", "no outcome"])
def test_finished_named_item_receipt_is_its_outcome(tmp_path: Path, outcome: str) -> None:
    path = tmp_path / "receipt.json"
    report = {"item": ITEM, "canary": outcome}
    write(path, report)
    assert canary.canary_receipt(path, ITEM, "other+config") == report


def test_failed_auto_receipt_is_spent_only_on_its_full_version(tmp_path: Path) -> None:
    path = tmp_path / "receipt.json"
    report = {"item": ITEM, "canary": "needs_fix", "version": "pin1+config1"}
    write(path, report)
    assert canary.canary_receipt(path, "auto", "pin1+config1") == report
    assert canary.canary_receipt(path, "auto", "pin1+config2") is None
    assert canary.canary_receipt(path, "auto", "pin2+config1") is None
    assert canary.canary_receipt(path, ITEM, "pin2+config1") == report
    write(path, {"item": ITEM, "canary": "needs_fix"})
    assert canary.canary_receipt(path, "auto", "pin2+config1") is None


def test_landed_auto_receipt_is_spent_only_on_its_pin(tmp_path: Path) -> None:
    path = tmp_path / "receipt.json"
    report = {"item": ITEM, "canary": "landed", "version": "pin1+config1"}
    write(path, report)
    assert canary.canary_receipt(path, "auto", "pin1+config2") == report
    assert canary.canary_receipt(path, "auto", "pin2+config1") is None
    assert canary.canary_receipt(path, ITEM, "pin2+config1") == report
    write(path, {**report, "version": None})
    assert canary.canary_receipt(path, "auto", "pin2+config1") is None


def test_auto_canary_chooses_first_ready_candidate_with_repo_line(
    run: canary.CanaryRun, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_config = {"models": {"a": {"draft": ["low", "mid"], "visibility": ["private"]}}}
    bodies = {7: "## Files\n`a.py`\n", 9: "Repo: target\n\n## Files\n`a.py`\n"}
    calls: list[list[str]] = []

    def query(sql: str, params: tuple[object, ...]) -> list[canary.Json]:
        assert params[:4] == (ENGINE, "repo", ["low", "mid"], ["private"])
        assert "jsonb_array_length" in sql and "ORDER BY priority,since,repo,issue" in sql
        return [{"repo": "repo", "issue": n} for n in bodies]

    ledger = Ledger("")
    monkeypatch.setattr(ledger, "_execute", query)

    def choose(model: str) -> str | None:
        return canary.canary_item(model_config, model, tracker_key="repo", tracker_org="example",
                                  ledger=ledger, read_issue=lambda number: {"body": bodies[number]})

    def execute(args: list[str], _: float) -> CanaryReport:
        calls.append(args)
        return result("landed")

    run = replace(run, choose_item=choose, execute=execute)
    first = canary.run_canary(config("auto"), run, lambda _: None)
    assert first["status"] == "ok" and calls == [["--canary", "a", "--item", "repo#9"]]
    assert canary.run_canary(config("auto"), run, lambda _: None) == first and len(calls) == 1


def test_auto_candidate_query_uses_claim_visibility_and_declined_marks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def query(sql: str, params: tuple[object, ...]) -> list[canary.Json]:
        assert f"{VISIBILITY}=ANY(%s)" in sql
        assert "specification->>'visibility'=ANY(%s)" not in sql
        assert "?| %s::text[]" in sql
        assert params == (ENGINE, "repo", ["low"], ["public"], ["red_line"], ["red_line"], 20)
        return []

    ledger = Ledger("")
    monkeypatch.setattr(ledger, "_execute", query)
    models = {"models": {"a": {"draft": ["low"], "visibility": ["public"], "decline": ["red_line"]}}}
    assert canary.canary_item(models, "a", tracker_key="repo", tracker_org="example",
                              ledger=ledger, read_issue=lambda _: pytest.fail("no candidate")) is None


def test_auto_canary_without_candidate_idles_and_runs_nothing(run: canary.CanaryRun) -> None:
    envelope = canary.run_canary(config("auto"), run, lambda _: None)
    path = run.receipt_path("a")
    assert envelope["status"] == "attention" and "idle" in str(envelope["summary"])
    assert read(path)["stop"] == "no ready item has a Repo line and a Files list"
    assert canary.canary_receipt(path, "auto") is None


def test_canaries_keep_one_receipt_per_model_and_publish_all_models(run: canary.CanaryRun) -> None:
    calls: list[str] = []

    def execute(args: list[str], _: float) -> CanaryReport:
        calls.append(args[1])
        return result("landed")

    run = replace(run, execute=execute)
    specs = [{"model": "a", "item": ITEM}, {"model": "b", "item": "example/repo#2"}]
    published: list[canary.Json] = []
    envelope = canary.run_canary({"canary": specs}, run, published.append, model="b")
    assert calls == ["b"] and envelope["status"] == "attention"
    assert envelope["findings"] == [
        {"key": "a", "detail": json.dumps({**specs[0], "canary": "no outcome", "ok": False}, sort_keys=True)},
        {"key": "b", "detail": json.dumps(read(run.receipt_path("b")), sort_keys=True)},
    ]
    envelope = canary.run_canary({"canary": specs}, run, published.append)
    assert calls == ["b", "a"] and envelope["status"] == "ok" and published[-1] == envelope
    assert canary.canary_specs(config()) == [specs[0]]
    with pytest.raises(ValueError, match="one canary per model"):
        canary.canary_specs({"canary": [specs[0], {**specs[1], "model": "a"}]})


def test_missing_route_retries_without_an_install(run: canary.CanaryRun) -> None:
    path = run.receipt_path("a")
    report = {"canary": "not run: probe --send failed", "model": "a", "item": "auto",
              "route": "refused: adapter unavailable", "ran_at": NOW.isoformat()}
    write(path, report)
    assert not canary.canary_due(config("auto"), NOW + timedelta(seconds=60), run.receipt_path)
    due = NOW + timedelta(seconds=canary.ROUTE_RETRY_SECONDS)
    assert canary.due_canaries(config("auto"), due, run.receipt_path) == ["a"]
    write(path, {**report, "route": "resolved", "stop": "daily line reached"})
    assert not canary.canary_due(config("auto"), due, run.receipt_path)


def test_idle_auto_canary_looks_again_after_retry_delay(run: canary.CanaryRun) -> None:
    path = run.receipt_path("a")
    report = {"model": "a", "item": "auto", "ran_at": NOW.isoformat(), "canary": "idle", "ok": False}
    write(path, report)
    assert not canary.canary_due(config("auto"), NOW + timedelta(seconds=60), run.receipt_path)
    due = NOW + timedelta(seconds=canary.ROUTE_RETRY_SECONDS)
    assert canary.due_canaries(config("auto"), due, run.receipt_path) == ["a"]
    write(path, {**report, "item": ITEM})
    assert not canary.canary_due(config("auto"), due, run.receipt_path)
    write(path, {**report, "canary": "landed", "ok": True})
    assert not canary.canary_due(config("auto"), due, run.receipt_path)


def test_found_done_auto_canary_looks_again_on_same_pin(
    run: canary.CanaryRun, monkeypatch: pytest.MonkeyPatch,
) -> None:
    done = canary.NO_CHANGE_REASON + ": report.py already implements it"
    failed = "draft refused before push: draft checks red: tests red"
    reasons = {1: done, 2: failed}
    picks = iter([ITEM, "example/repo#2"])

    def query(sql: str, params: tuple[object, ...]) -> list[canary.Json]:
        assert sql == "SELECT reason FROM praxis.issue_ledger WHERE repo=%s AND issue=%s"
        assert params[0] == "repo" and isinstance(params[1], int)
        return [{"reason": reasons[params[1]]}]

    ledger = Ledger("")
    monkeypatch.setattr(ledger, "_execute", query)

    def reason(item: str) -> str | None:
        return canary.ledger_reason(item, ledger=ledger, failure_fields=failure_fields)

    def choose(_: str) -> str:
        return next(picks)

    def execute(_: list[str], _timeout: float) -> CanaryReport:
        return result("needs_fix")

    run = replace(run, choose_item=choose, execute=execute, ledger_reason=reason)
    spec = canary.canary_specs(config("auto"))[0]
    first = canary.run_one_canary(spec, run)
    assert first["item"] == ITEM and first["reason"] == done
    ran = datetime.fromisoformat(str(first["ran_at"]))
    assert not canary.canary_due(config("auto"), ran + timedelta(seconds=60), run.receipt_path)
    due = ran + timedelta(seconds=canary.ROUTE_RETRY_SECONDS)
    assert canary.due_canaries(config("auto"), due, run.receipt_path) == ["a"]
    second = canary.run_one_canary(spec, run)
    assert second["item"] == "example/repo#2" and second["reason"] == failed
    assert not canary.canary_due(config("auto"), due, run.receipt_path)
    assert canary.run_one_canary(spec, run) == second
    silent = "draft refused before push: draft made no changes: the drafter gave no reason"
    write(run.receipt_path("a"), {**first, "reason": silent})
    assert not canary.canary_due(config("auto"), due, run.receipt_path)
    write(run.receipt_path("a"), first)
    assert not canary.canary_due(config(), due, run.receipt_path)


def test_failed_reason_lookup_returns_unknown(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    def query(*_: object) -> list[canary.Json]:
        raise RuntimeError("detail from backend")

    ledger = Ledger("")
    monkeypatch.setattr(ledger, "_execute", query)
    assert canary.ledger_reason(ITEM, ledger=ledger, failure_fields=failure_fields) is None
    assert json.loads(capsys.readouterr().out) == {
        "component": "praxis_canary", "step": "reason", "outcome": "error", "error": "RuntimeError",
    }


def test_rearm_launches_first_due_model_only_after_child_exits(run: canary.CanaryRun) -> None:
    class Child:
        def __init__(self, status: int | None = None) -> None:
            self.status = status

        def poll(self) -> int | None:
            return self.status

    report = {"item": "auto", "canary": "idle", "ran_at": "invalid"}
    for model in ("a", "b"):
        write(run.receipt_path(model), report)
    configs = {"canary": [{"model": model, "item": "auto"} for model in ("a", "b")]}
    prior, started = Child(), Child()
    launches: list[str] = []

    def launch(model: str) -> Child:
        launches.append(model)
        return started

    for status, expected in ((None, prior), (0, started)):
        prior.status = status
        assert canary.rearm_canary(configs, prior, receipt_path=run.receipt_path,
                                  launch=launch, failure_fields=failure_fields, now=NOW) is expected
    assert launches == ["a"]
