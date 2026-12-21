"""The landing gate on its host: one document, its exit status, the host permits and the run record."""
import json
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from test_host import CONFIG, FakeMetrics, run_slot, served, write
from test_runner_ledger import DSN
from test_runner_ledger import ledger as ledger
from test_spend_hold import MODELS

from praxis import gate, host, sandbox
from praxis.ledger import Ledger
from praxis.process import GATE_NOT_STARTED, GATE_STARTED
from praxis.records import HOST_CONFIG
from praxis.run import Runner

#: The operator's run record columns (`test_gate_runs`).
COLUMNS = ("run_id", "observed_at", "repo", "commit_sha", "base_sha", "environment", "image_input_digest",
           "image_id", "engine", "verdict", "seconds", "failing", "harness", "queue_seconds", "placement",
           "tests_collected", "tests_passed", "covered_statements", "statements", "covered_branches",
           "branches")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *args], cwd=repo, check=True,
                          capture_output=True, text=True).stdout.strip()


def fixture_repo(tmp_path: Path, base: dict[str, str], head: dict[str, str]) -> tuple[Path, str]:
    """A repository whose HEAD is a draft over `base`; returns it and the base commit."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    for name, text in base.items():
        (repo / name).write_text(text)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    commit = git(repo, "rev-parse", "HEAD")
    for name, text in head.items():
        (repo / name).write_text(text)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "draft")
    return repo, commit


def run_gate(tmp_path: Path, repo: str, route_gate: dict[str, Any], base: str, **adapters: object) -> int:
    """The `praxis gate` command, as the runner's rendered hook calls it, in the draft's worktree."""
    config = json.loads(json.dumps(CONFIG))
    config.update(state_root=str(tmp_path / "state"), publication_patterns={"bucket name": "private-bucket"})
    config["routes"][repo]["gate"] = route_gate
    config["adapters"].update(adapters)
    config["interfaces"]["gate_toolchain"] = str(tmp_path / "tools")
    path = write(tmp_path, config)
    hook = host.hooks(host.load(path), host.hook(path))[f"{repo} check"]
    return host.main([a.replace("{base}", base) for a in hook[3:]])


def toolchain(tmp_path: Path, python_exit: int) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "python").write_text(f"#!{sys.executable}\nimport sys; print('ran'); sys.exit({python_exit})\n")
    (tools / "python").chmod(0o755)


def emitted(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    out = capsys.readouterr().out
    assert len(out.splitlines()) == 1, out
    return cast(dict[str, Any], json.loads(out))


def spooled(tmp_path: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((tmp_path / "state" / host.GATE_RUNS).glob("*.json"))]


def test_a_gate_that_cannot_run_is_never_red_and_every_run_spools_its_test_gate_runs_row(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A red test is exit 1 with a red document; a test step that crashes is exit 2 with a
    could_not_run document naming the step, never red. Each run spools the operator's row."""
    repo, base = fixture_repo(tmp_path, {"test_a.py": "def test_a():\n    assert False\n"},
                              {"test_a.py": "def test_a():\n    assert 1 == 2\n"})
    toolchain(tmp_path, 1)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/ops", {"steps": ["tests"]}, base) == 1
    assert emitted(capsys)["failed_step"] == "tests"
    (tmp_path / "tools" / "python").write_text(f"#!{sys.executable}\nimport sys; sys.exit(4)\n")
    assert run_gate(tmp_path, "example/ops", {"steps": ["tests"]}, base) == 2
    document = emitted(capsys)
    assert document["could_not_run"] == "tests" and document["reason_code"] == "gate_step_failed"
    red, unjudged = sorted(spooled(tmp_path), key=lambda row: row["verdict"])[::-1]
    assert set(red) == set(COLUMNS) and red["environment"] == "praxis" and red["placement"] == "box"
    assert (red["repo"], red["commit_sha"], red["base_sha"]) == ("ops", git(repo, "rev-parse", "HEAD"), base)
    assert red["verdict"] == "red" and red["failing"] == ["tests"] and red["queue_seconds"] == 0.0
    assert unjudged["verdict"] == "no-verdict" and unjudged["harness"].startswith("gate_step_failed: tests:")


def test_permit_wait_expired_gate_never_starts_and_spools_no_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """2026-12-11: twelve gates ran at once in one memory budget and timed out. With every host
    permit held a gate waits, then exits GATE_NOT_STARTED (PermitWaitExpired) without its start line,
    so the runner never charges the queue to the gate's own limit."""
    repo, base = fixture_repo(tmp_path, {"a.txt": "a\n"}, {"a.txt": "b\n"})
    monkeypatch.chdir(repo)
    settings: dict[str, Any] = {"gate_concurrency": 1, "gate_permit_wait_seconds": 1}
    with gate.permit(tmp_path / "state" / host.GATE_PERMITS, 1, 1):
        code = run_gate(tmp_path, "example/ops", {"steps": ["credentials"]}, base, **settings)
    assert code == GATE_NOT_STARTED
    captured = capsys.readouterr()
    assert GATE_STARTED not in captured.err
    assert json.loads(captured.out)["reason_code"] == "gate_permit_wait_expired" and not spooled(tmp_path)
    assert run_gate(tmp_path, "example/ops", {"steps": ["credentials"]}, base, **settings) == 0
    assert capsys.readouterr().err.splitlines()[-1] == GATE_STARTED
    clock = [0.0]
    with (gate.permit(tmp_path / "p", 1, 60), pytest.raises(gate.PermitWaitExpired, match="waited 60s"),
          gate.permit(tmp_path / "p", 1, 60, clock=lambda: clock[0],
                      pause=lambda s: clock.__setitem__(0, clock[0] + s))):
        pass


def test_a_private_routes_credentials_gate_checks_only_credentials_and_never_echoes_a_fact(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A private repository holds deployment facts; only a credential is red there. A public
    repository's publication step adds the operator's patterns to the generic ones."""
    repo, base = fixture_repo(tmp_path, {"README.md": "x\n"}, {"README.md": "x\nreads s3://private-bucket/y\n"})
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/ops", {"steps": ["credentials"]}, base) == 0
    capsys.readouterr()
    assert run_gate(tmp_path, "example/app", {"steps": ["publication"]}, base) == 1
    out = capsys.readouterr().out
    assert json.loads(out)["failing"] == ["README.md: bucket name"] and "s3://private-bucket" not in out
    (repo / "README.md").write_text("key AKIA" + "A" * 16 + "\n")
    git(repo, "commit", "-qam", "key")
    assert run_gate(tmp_path, "example/ops", {"steps": ["credentials"]}, base) == 1
    assert emitted(capsys)["failing"] == ["README.md: access key id"]


def test_a_box_precheck_exit_1_without_its_whole_verdict_could_not_run_never_red(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """2026-12-11: a precheck's harness failure (`SystemExit("...")`, exit 1) read as a red draft.
    Red needs the precheck's whole stdout to be its verdict with no harness reason."""
    repo, base = fixture_repo(tmp_path, {"a.txt": "a\n"}, {"a.txt": "b\n"})
    monkeypatch.chdir(repo)
    script = tmp_path / "precheck.py"
    route = {"steps": ["box"], "box": [sys.executable, str(script), "{base}"]}
    script.write_text("import json, sys\nprint(json.dumps({'ok': False, 'base': sys.argv[1]}))\n"
                      "sys.exit(1)\n")
    assert run_gate(tmp_path, "example/ops", route, base) == 1
    assert base in emitted(capsys)["detail"]
    for stdout in ("'progress\\n{\"ok\": false}'", "'{\"ok\": false, \"harness\": \"no engine\"}'"):
        script.write_text(f"import sys; print({stdout}); sys.exit(1)\n")
        assert run_gate(tmp_path, "example/ops", route, base) == 2
        assert emitted(capsys)["could_not_run"] == "box"


def test_changed_paths_are_the_three_dot_set_not_what_the_base_changed_since_the_fork(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ops#3093: a two-dot diff graded six files the base had deleted after the head forked."""
    repo, fork = fixture_repo(tmp_path, {"kept.py": "", "gone.py": ""}, {"kept.py": "x = 1\n"})
    head = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "--detach", fork)
    git(repo, "rm", "-q", "gone.py")
    git(repo, "commit", "-qm", "base moves on")
    monkeypatch.chdir(repo)
    assert gate.changed_paths(git(repo, "rev-parse", "HEAD"), head) == ["kept.py"]


def test_runtime_download_in_gate_output_is_found_but_quoted_test_source_is_not() -> None:
    url = "https://example.invalid/tool"
    assert gate.runtime_download_url("  curl -fsSL https://u:p@example.invalid/tool?sig=s \\\n  -o x") == url
    for quoted in (f'>       command = "curl {url}"', f'E       assert "curl {url}" == ""',
                   f'    command = "curl {url}"', f"FAILED test_x.py - curl {url}"):
        assert gate.runtime_download_url(quoted) == ""


def test_a_held_gate_is_released_when_the_installed_gate_code_or_a_route_changes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """2026-12-14: a gate-code fix changed no digest input, so the items it was for stayed held."""
    (tmp_path / "gate.py").write_text("old")
    monkeypatch.setattr(host, "PACKAGE_DIR", tmp_path)
    config = HOST_CONFIG.validate_python(json.loads(json.dumps(CONFIG)))
    first = host.environment(config)
    (tmp_path / "gate.py").write_text("new")
    assert host.environment(config) != first
    config["routes"]["example/app"]["gate"] = {"steps": ["publication", "tests"]}
    second = host.environment(config)
    assert second != first and second != host.environment(HOST_CONFIG.validate_python(CONFIG))


def test_a_spooled_gate_run_is_stored_once_and_a_store_failure_never_stops_the_runner(
        ledger: Ledger, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The gate has no database credential: the runner stores its spooled rows before each claim.
    A store that fails (here, no table) is logged and leaves the file for the next claim."""
    runner = Runner(ledger, cast(Any, object()), lease_seconds=60, models=MODELS, drafters=["codex"],
                    reviewers=["gemini"], gate_runs=tmp_path)
    record = gate.run_record({"outcome": "red", "failed_step": "lint", "failing": ["Lint"], "detail": ""},
                             repo="example/app", head="1" * 40, base="0" * 40, seconds=3.04,
                             queue_seconds=None, placement="box")
    path = sandbox.spool(record, tmp_path)
    ledger.execute("DROP TABLE IF EXISTS test_gate_runs")
    runner.store_gate_runs()
    assert path.exists() and '"step": "store", "outcome": "UndefinedTable"' in capsys.readouterr().err
    types = dict.fromkeys(COLUMNS[15:], "integer") | {
        "observed_at": "timestamptz", "failing": "jsonb", "seconds": "double precision",
        "queue_seconds": "double precision"}
    ledger.execute("CREATE TABLE test_gate_runs (run_id text PRIMARY KEY, "
                   + ", ".join(f"{c} {types.get(c, 'text')}" for c in COLUMNS[1:]) + ")")
    runner.store_gate_runs()
    assert not path.exists()
    sandbox.spool(record, tmp_path)
    assert sandbox.store(ledger, tmp_path, source="test").rows == 0  # the same run is not a second row
    rows = ledger.execute("SELECT repo, verdict, failing, seconds FROM test_gate_runs")
    assert rows == [{"repo": "app", "verdict": "red", "failing": ["Lint"], "seconds": 3.0}]


def test_an_invalid_run_record_is_quarantined_and_never_hides_the_records_after_it(
        ledger: Ledger, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """praxis#136 review: one unreadable spool file aborted every drain, so no later run was ever
    stored. It is moved aside with its reason and logged; the healthy files around it are stored."""
    ledger.execute("DROP TABLE IF EXISTS test_gate_runs")
    ledger.execute("CREATE TABLE test_gate_runs (run_id text PRIMARY KEY, " + ", ".join(
        f"{c} {'jsonb' if c == 'failing' else 'text'}" for c in COLUMNS[1:]) + ")")
    spool = tmp_path / host.GATE_RUNS
    for head in ("1", "3"):
        sandbox.spool(gate.run_record({"outcome": "green", "steps": ["tests"], "properties": {}},
                                      repo="example/app", head=head * 40, base="0" * 40, seconds=1.0,
                                      queue_seconds=0.0, placement="box"), spool)
    for name, text in (("2-truncated.json", '{"run_id": "x"'), ("2-wrong-shape.json", '{"run_id": "y"}')):
        (spool / name).write_text(text)
    runner = Runner(ledger, cast(Any, object()), lease_seconds=60, models=MODELS, drafters=["codex"],
                    reviewers=["gemini"], gate_runs=spool)
    runner.store_gate_runs()
    stored = ledger.execute("SELECT commit_sha FROM test_gate_runs ORDER BY commit_sha")
    assert [row["commit_sha"] for row in stored] == ["1" * 40, "3" * 40]
    assert not list(spool.glob("*.json"))
    assert sorted(p.name for p in (spool / sandbox.QUARANTINE).iterdir()) == [
        "2-truncated.json", "2-wrong-shape.json"]
    err = capsys.readouterr().err
    assert err.count('"step": "gate_runs_quarantine", "outcome": "invalid_run_record"') == 2


def drain(dsn: str, spool: Path, start: Any, results: Any) -> None:
    """One drainer process (a worker slot) over the shared spool."""
    start.wait(timeout=30)
    stored = sandbox.store(Ledger(dsn), spool, source="test")
    results.put((stored.rows, sorted(stored.quarantined)))


def test_competing_drainers_store_each_record_once_and_record_every_quarantine(
        ledger: Ledger, tmp_path: Path) -> None:
    """praxis#136 review: every worker slot drains the one spool. A file a peer removed between
    listing and reading aborted the scan and lost the quarantines found so far, and a claim keyed on
    a pid could be stranded by pid reuse. The drain now runs under one flock on the spool."""
    ledger.execute("DROP TABLE IF EXISTS test_gate_runs")
    ledger.execute("CREATE TABLE test_gate_runs (run_id text PRIMARY KEY, " + ", ".join(
        f"{c} {'jsonb' if c == 'failing' else 'text'}" for c in COLUMNS[1:]) + ")")
    spool = tmp_path / host.GATE_RUNS
    for index in range(40):
        sandbox.spool(gate.run_record({"outcome": "green", "steps": ["tests"], "properties": {}},
                                      repo="example/app", head=f"{index:040x}", base="0" * 40, seconds=1.0,
                                      queue_seconds=0.0, placement="box"), spool)
    bad = sorted(f"bad-{index}.json" for index in range(6))
    for name in bad:
        (spool / name).write_text('{"run_id": ')
    context = multiprocessing.get_context("fork")
    start, results = context.Barrier(2), context.Queue()
    workers = [context.Process(target=drain, args=(DSN, spool, start, results)) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=60)
    outcomes = [results.get(timeout=5) for _ in workers]
    assert sum(rows for rows, _ in outcomes) == 40
    assert sorted(name for _, names in outcomes for name in names) == bad
    assert ledger.execute("SELECT count(*) AS n FROM test_gate_runs") == [{"n": 40}]
    assert sorted(p.name for p in (spool / sandbox.QUARANTINE).iterdir()) == bad
    assert not list(spool.glob("*.json"))


def test_a_stranded_spool_file_makes_the_host_unhealthy_and_stops_the_heartbeat(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """praxis#136 review: telemetry no drain stores (a lock never released, a storage error on every
    pass) was silent. Every passing slot drains within the pass window, so a spool file older than
    it fails health, and the missing heartbeat pages."""
    _path, config, written = served(tmp_path, monkeypatch, 1)
    now = written["at"]
    run_slot(config, 0, passed=True, now=now)
    assert host.health(config, now=now)["healthy"]
    window = host.TICK_SECONDS + config["runner"]["lease_seconds"] + host.FRESH_SECONDS
    path = sandbox.spool(gate.run_record({"outcome": "green", "steps": ["tests"], "properties": {}},
                                         repo="example/app", head="1" * 40, base="0" * 40, seconds=1.0,
                                         queue_seconds=0.0, placement="box"),
                         Path(config["state_root"]) / host.GATE_RUNS)
    os.utime(path, (now - window + 1, now - window + 1))
    assert host.health(config, now=now)["drained"]  # inside the window, a pass may still drain it
    os.utime(path, (now - window - 1, now - window - 1))
    metrics = FakeMetrics()
    state = host.beat(config, metrics, now=now)
    assert not state["healthy"] and not state["drained"] and not metrics.sent
    assert state["spool_files"] == 1 and state["oldest_spool_age_seconds"] > window
