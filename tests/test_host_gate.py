"""The landing gate on its host: one document, its exit status, the host permits and the run record."""
import hashlib
import json
import multiprocessing
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import urllib.error
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path
from typing import Any, cast

import pytest
from adapter_support import GREEN_DOCUMENT, Repository, drafting, payload
from adapter_support import repository as repository
from test_host import CONFIG, FakeMetrics, run_slot, served, write
from test_runner_ledger import DSN, READY
from test_runner_ledger import ledger as ledger
from test_spend_hold import MODELS

from praxis import adapters, gate, host, sandbox
from praxis import ledger as ledger_module
from praxis.ledger import Ledger
from praxis.process import (
    GATE_NOT_STARTED,
    GATE_STARTED,
    REGENERATED,
    CommandFailed,
    GateCouldNotRun,
    failure_summary,
    runner_fault,
)
from praxis.records import HOST_CONFIG, GateVerdict
from praxis.run import Runner

#: The operator's run record columns (`test_gate_runs`).
COLUMNS = ("run_id", "observed_at", "repo", "commit_sha", "base_sha", "environment", "image_input_digest",
           "image_id", "engine", "verdict", "seconds", "failing", "harness", "queue_seconds", "placement",
           "tests_collected", "tests_passed", "covered_statements", "statements", "covered_branches",
           "branches", "install_seconds", "ruff_seconds", "basedpyright_seconds", "pytest_seconds",
           "environment_reused")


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
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    commit = git(repo, "rev-parse", "HEAD")
    for name, text in head.items():
        (repo / name).write_text(text)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "draft")
    return repo, commit


def run_gate(tmp_path: Path, repo: str, route_gate: dict[str, Any], base: str, *,
             reproduce: tuple[str, ...] = (), **adapters: object) -> int:
    """The `praxis gate` command, as the runner's rendered hook calls it, in the draft's worktree,
    and as a review's reproduction does (`--reproduce` each node)."""
    config = json.loads(json.dumps(CONFIG))
    config.update(state_root=str(tmp_path / "state"), publication_patterns={"bucket name": "private-bucket"})
    config["routes"][repo]["gate"] = route_gate
    config["adapters"].update(adapters)
    path = write(tmp_path, config)
    hook = host.hooks(host.load(path), host.hook(path))[f"{repo} check"]
    return host.main([*(a.replace("{base}", base) for a in hook[3:]),
                      *(argument for node in reproduce for argument in ("--reproduce", node))])


#: A repository's own declarations: a dev extra, ruff configured, and the Python it type-checks for.
PYPROJECT = ('[project]\nname = "calc"\nversion = "0"\n[project.optional-dependencies]\ndev = ["pytest"]\n'
             '[tool.ruff]\nline-length = 300\n[tool.basedpyright]\npythonVersion = "3.12"\n'
             'typeCheckingMode = "standard"\n')
#: Each test that runs the `tests` step runs draft code under the host's bubblewrap.
needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap is not installed")
CALC = "def add(a, b):\n    return a + b\n"
TEST_CALC = "from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
CALC_REPO = {"pyproject.toml": PYPROJECT, "calc.py": CALC, "test_calc.py": TEST_CALC}


def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, install: int = 0,
            python: str = f'exec {sys.executable} "$@"',
            stderr: str = "error: Failed to fetch: https://pypi.example.invalid/simple/calc/") -> Path:
    """The release's uv, ruff and basedpyright (`process.release_tools`): a uv whose `venv` makes
    an environment running `python`, whose online `pip install` exits `install` writing `stderr`,
    and which logs each call made outside the sandbox (inside, the log is not mounted); the real
    ruff and basedpyright. Returns the log."""
    bin_dir = tmp_path / "release"
    bin_dir.mkdir()
    log = tmp_path / "uv.log"
    (bin_dir / "uv").write_text(
        f"#!{sys.executable}\nimport json, sys\nfrom pathlib import Path\n"
        "try:\n"
        f"    Path({str(log)!r}).open('a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "except OSError:\n"
        "    pass\n"
        "if '--offline' in sys.argv:\n"
        "    sys.exit(0)\n"
        "if sys.argv[1] == 'venv':\n"
        "    python = Path(sys.argv[-1]) / 'bin' / 'python'\n"
        "    python.parent.mkdir(parents=True)\n"
        f"    python.write_text('#!/bin/sh\\n' + {python!r} + '\\n')\n"
        "    python.chmod(0o755)\n"
        "    (python.parent.parent / 'lib' / 'python3.12' / 'site-packages').mkdir(parents=True)\n"
        "    sys.exit(0)\n"
        f"if {install}:\n"
        f"    print({stderr!r}, file=sys.stderr)\n"
        f"sys.exit({install})\n")
    (bin_dir / "uv").chmod(0o755)
    for tool in ("ruff", "basedpyright"):
        (bin_dir / tool).symlink_to(Path(sys.executable).parent / tool)
    tools = {"uv": bin_dir / "uv", "ruff": bin_dir / "ruff", "basedpyright": bin_dir / "basedpyright"}
    monkeypatch.delenv("UV_DEFAULT_INDEX", raising=False)
    monkeypatch.delenv("UV_INDEX_URL", raising=False)
    command: list[str] = []
    monkeypatch.setattr(gate, "release_tools", lambda: (tools, command))
    return log


def calls(log: Path) -> list[list[str]]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def emitted(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    out = capsys.readouterr().out
    assert len(out.splitlines()) == 1, out
    return cast(dict[str, Any], json.loads(out))


def spooled(tmp_path: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((tmp_path / "state" / host.GATE_RUNS).glob("*.json"))]


@needs_bwrap
def test_a_draft_that_fails_the_repos_own_tests_is_repaired_before_its_pull_request(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Drafts landed as pull requests whose CI then failed on pytest or ruff: the host gate ran no
    route's `tests`. It now runs the repository's own fast checks on the draft, installed from the
    draft's own pyproject, so a red check is a red gate whose finding carries the failing output, and
    the drafter gets it back to repair (`draft checks red` is `checks_red`, another draft)."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"calc.py": "def add(a, b):\n    return a - b\n"})
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["publication", "tests"]}, base) == 1
    out = capsys.readouterr().out
    document = json.loads(out)
    assert (document["failed_step"], document["failing"]) == ("tests", ["pytest"])
    assert "assert -1 == 3" in document["detail"] and "FAILED test_calc.py::test_add" in document["detail"]
    verdict = adapters.gate_document(out, 1)
    assert isinstance(verdict, GateVerdict)
    told = adapters.red_detail(CommandFailed("praxis", 1, ""), verdict)
    assert told.startswith("tests red | failing: pytest") and "assert -1 == 3" in told
    assert ledger_module.action("draft checks red: " + told, 1) == (ledger_module.RETRY, "checks_red")
    (repo / "calc.py").write_text("import os\n\n\n" + CALC)
    git(repo, "commit", "-qam", "lint")
    assert run_gate(tmp_path, "example/app", {"steps": ["publication", "tests"]}, base) == 1
    document = emitted(capsys)
    assert document["failing"] == ["ruff check"] and "F401" in document["detail"]


@needs_bwrap
def test_a_gate_environment_failure_holds_the_item_uncounted(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        repository: Repository) -> None:
    """An environment the gate cannot install (or a check that overruns) says nothing about the draft:
    the gate could not run, never red, so the item is held and backs off uncounted, and no finding
    reaches the drafter."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"calc.py": "def add(a, b):\n    return a - b\n"})
    release(tmp_path, monkeypatch, install=1)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["publication", "tests"]}, base) == 2
    out = capsys.readouterr().out
    document = json.loads(out)
    assert (document["could_not_run"], document["reason_code"]) == ("tests", "gate_step_failed")
    assert "environment could not be installed" in document["reason"]
    assert "Failed to fetch" in document["reason"]
    adapter, checkout, _ = repository
    route = {"check": [sys.executable, "-c", f"import sys; print({out.strip()!r}); sys.exit(2)"]}
    with pytest.raises(GateCouldNotRun) as held:
        adapter.gate(route, base, "0" * 40, checkout)
    reason = f"check: {failure_summary(held.value)}"
    assert ledger_module.action(reason, 1) == (ledger_module.UNCOUNTED, "gate_could_not_run")
    assert not ledger_module.retry_spent([{"stage": "needs_fix", "reason": reason}] * 3)
    assert [row["verdict"] for row in spooled(tmp_path)] == ["no-verdict"]


#: uv 0.11's own output for each failure class, as probed against a local index (a server that never
#: answers, one answering 503 or 429, a closed port; a missing version, a missing package).
UV_TIMEOUT = ("error: Request failed after 3 retries in 30.2s\n"
              "  Caused by: Failed to fetch: `https://pypi.example.invalid/simple/calc/`\n"
              "  Caused by: error sending request for url (https://pypi.example.invalid/simple/calc/)\n"
              "  Caused by: operation timed out")
UV_UNREACHABLE = (
    UV_TIMEOUT,
    "error: Failed to fetch: `https://pypi.example.invalid/simple/calc/`\n"
    "  Caused by: HTTP status server error (503 Service Unavailable) for url (https://pypi.example.invalid/)",
    "error: Failed to fetch: `https://pypi.example.invalid/simple/calc/`\n"
    "  Caused by: HTTP status client error (429 Too Many Requests) for url (https://pypi.example.invalid/)",
    "error: Failed to fetch: `https://pypi.example.invalid/simple/calc/`\n"
    "  Caused by: error sending request for url (https://pypi.example.invalid/simple/calc/)\n"
    "  Caused by: client error (Connect)\n  Caused by: tcp connect error\n"
    "  Caused by: Connection refused (os error 111)",
)
UV_UNRESOLVABLE = (
    "  x No solution found when resolving dependencies:\n"
    "  `-> Because there is no version of calc-dep==999.0 and you require calc-dep==999.0,\n"
    "      we can conclude that your requirements are unsatisfiable.",
    "  x No solution found when resolving dependencies:\n"
    "  `-> Because calc-dep was not found in the package registry and you require calc-dep,\n"
    "      we can conclude that your requirements are unsatisfiable.",
)


@needs_bwrap
def test_a_package_index_timeout_is_a_runner_fault_never_a_stop(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        repository: Repository) -> None:
    """2026-12-24: an item was parked only because the gate's networked install timed out fetching from
    the package index. An index that times out, refuses or drops the connection, or answers 5xx or 429
    is the host's or the network's (`gate.install_failure`, `gate_index_unreachable`): the gate could
    not run, a runner fault (`process.runner_fault`), uncounted however often it recurs, backed off,
    and never a finding for the drafter."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"calc.py": "def add(a, b):\n    return a - b\n"})
    release(tmp_path, monkeypatch, install=2, stderr=UV_TIMEOUT)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["publication", "tests"]}, base) == 2
    out = capsys.readouterr().out
    document = json.loads(out)
    assert (document["could_not_run"], document["reason_code"]) == ("tests", "gate_index_unreachable")
    assert "package index could not be reached" in document["reason"] and "timed out" in document["reason"]
    adapter, checkout, _ = repository
    route = {"check": [sys.executable, "-c", f"import sys; print({out.strip()!r}); sys.exit(2)"]}
    with pytest.raises(GateCouldNotRun) as held:
        adapter.gate(route, base, "0" * 40, checkout)
    assert held.value.reason_code == "gate_index_unreachable" and runner_fault(held.value)
    reason = f"check: {failure_summary(held.value)}"
    assert ledger_module.action(reason, 1) == (ledger_module.UNCOUNTED, "gate_could_not_run")
    history = [{"stage": "needs_fix", "reason": reason, "at": "2026-12-24T00:00:00+00:00"}] * 3
    assert not ledger_module.retry_spent(history)
    hold = ledger_module.backoff(history, datetime(2026, 12, 24, tzinfo=UTC), "", {})
    assert hold is not None and hold["streak"] == 3
    for output in UV_UNREACHABLE:
        found = gate.install_failure(output)
        assert isinstance(found, gate.GateCouldNotRun) and found.reason_code == "gate_index_unreachable"
    timed_out = gate.install_failure("", timed_out=True)
    assert isinstance(timed_out, gate.GateCouldNotRun) and timed_out.reason_code == "gate_index_unreachable"
    assert all(gate.unreachable(exc) for exc in (
        TimeoutError(), ConnectionResetError(), urllib.error.URLError(TimeoutError()),
        urllib.error.HTTPError("https://example.invalid/a.tar.gz", 503, "", Message(), None),
        urllib.error.HTTPError("https://example.invalid/a.tar.gz", 429, "", Message(), None)))
    assert not any(gate.unreachable(exc) for exc in (
        urllib.error.HTTPError("https://example.invalid/a.tar.gz", 404, "", Message(), None),
        urllib.error.URLError("redirect to a non-https URL refused: 302"), ValueError()))


@needs_bwrap
def test_a_missing_package_version_stays_the_drafts_fault(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A package or version the reachable index does not have, or requirements that conflict, is the
    draft's (`gate.UNRESOLVABLE`): red, with uv's account for the writer to repair, counted like any
    red check; never a runner fault the item could retry forever uncounted."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"calc.py": "def add(a, b):\n    return a - b\n"})
    release(tmp_path, monkeypatch, install=1, stderr=UV_UNRESOLVABLE[0])
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["publication", "tests"]}, base) == 1
    document = emitted(capsys)
    assert (document["failed_step"], document["failing"]) == ("tests", ["dependency data"])
    assert "do not resolve" in document["detail"] and "calc-dep==999.0" in document["detail"]
    for output in UV_UNRESOLVABLE:
        assert isinstance(gate.install_failure(output), gate.DependencyRefused)
    other = gate.install_failure("error: uv crashed")
    assert isinstance(other, gate.GateCouldNotRun) and other.reason_code == "gate_step_failed"


#: A pinned source archive dependency at a URL; its pin is never reached when the fetch fails.
SOURCE_URL = "https://archives.example.invalid/srcdep-0.tar.gz#sha256=" + "0" * 64
#: How urllib reports a host name that does not resolve: a URLError wrapping the resolver's error.
UNRESOLVED_HOST = urllib.error.URLError(socket.gaierror(-2, "Name or service not known"))


def with_source(url: str) -> str:
    return PYPROJECT.replace('version = "0"\n', f'version = "0"\ndependencies = ["srcdep @ {url}"]\n')


def no_host(address: str) -> bytes:
    raise UNRESOLVED_HOST


def test_a_draft_declared_source_that_does_not_resolve_is_the_drafters_red_finding(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """2026-12-24 review: a draft that added a pinned source archive on a mistyped host failed its
    fetch with a URLError, which was read as the host's `gate_index_unreachable`, so the unchanged
    draft was retried uncounted as a host fault no rerun could fix. A URL the base does not declare
    is the draft's choice (`gate.fetch_plan`): any failure to fetch it is red for the drafter,
    counted, with the URL and the error; the error's text decides nothing."""
    typo = SOURCE_URL.replace("archives.", "archvies.")
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"pyproject.toml": with_source(typo),
                                                   "calc.py": "def add(a, b):\n    return b + a\n"})
    release(tmp_path, monkeypatch)
    monkeypatch.setattr(gate, "fetch", no_host)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["publication", "tests"]}, base) == 1
    document = emitted(capsys)
    assert (document["failed_step"], document["failing"]) == ("tests", ["dependency data"])
    assert gate.bare_url(typo) + " " in document["detail"] and "URLError (gaierror)" in document["detail"]
    # The base's own URL at a changed pin is a URL the draft chose, as is any an archive it chose declares.
    with pytest.raises(gate.DependencyRefused, match="the draft declares"):
        gate.fetch_plan({"project": {"name": "calc", "dependencies": [f"srcdep @ {SOURCE_URL[:-1]}1"]}},
                        tmp_path / "sources", no_host, trusted=frozenset({SOURCE_URL}))


def test_an_index_outage_for_a_source_the_base_declares_stays_a_host_fault(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The other half of the rule: a source archive the base itself declares lives on a host the
    repository chose before the draft, so an outage there, like the operator's package index
    timing out (`test_a_package_index_timeout_is_a_runner_fault_never_a_stop`), is the host's
    (`gate_index_unreachable`), a runner fault, never a finding for the drafter."""
    repo, base = fixture_repo(tmp_path, {**CALC_REPO, "pyproject.toml": with_source(SOURCE_URL)},
                              {"calc.py": "def add(a, b):\n    return b + a\n"})
    release(tmp_path, monkeypatch)
    monkeypatch.setattr(gate, "fetch", no_host)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["publication", "tests"]}, base) == 2
    document = emitted(capsys)
    assert (document["could_not_run"], document["reason_code"]) == ("tests", "gate_index_unreachable")
    assert gate.declared(base).sources == frozenset({SOURCE_URL})


@needs_bwrap
def test_a_draft_that_passes_the_repos_own_checks_proceeds(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A draft its repository's checks pass is green: installed editable with its `dev` extra on the
    Python the repository declares, linted and tested, and nothing more. A draft that changes no
    Python installs nothing."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"calc.py": "def add(a, b):\n    return b + a\n"})
    log = release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["publication", "tests"]}, base) == 0
    document = emitted(capsys)
    # The record a review reads: every test in these modules passed at this head.
    assert (document["steps"], document["tests"]) == (["publication", "tests"], ["test_calc.py"])
    venv, environment, install = calls(log)
    assert venv[:5] == ["venv", "--quiet", "--no-config", "--python", "3.12"]
    assert environment[:4] == ["venv", "--quiet", "--no-config", "--relocatable"]
    assert install[:5] == ["pip", "install", "--quiet", "--no-config", "--no-build"]
    assert install[5:7] == ["--default-index", gate.PYPI]
    assert install[-2:] == ["pytest", "setuptools>=40.8.0"]
    log.unlink()
    git(repo, "checkout", "-q", "--detach", base)
    (repo / "README.md").write_text("calc\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "docs")
    assert run_gate(tmp_path, "example/app", {"steps": ["publication", "tests"]}, base) == 0
    assert not calls(log)


@needs_bwrap
def test_a_gate_that_cannot_run_is_never_red_and_every_run_spools_its_test_gate_runs_row(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A red test is exit 1 with a red document; a test step that crashes is exit 2 with a
    could_not_run document naming the step, never red. Each run spools the operator's row."""
    repo, base = fixture_repo(tmp_path, {"pyproject.toml": PYPROJECT,
                                         "test_a.py": "def test_a():\n    assert sum([1]) == 1\n"},
                              {"test_a.py": "def test_a():\n    assert sum([1]) == 2\n"})
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/ops", {"steps": ["tests"]}, base) == 1
    assert emitted(capsys)["failed_step"] == "tests"
    (tmp_path / "release").rename(tmp_path / "old-release")
    release(tmp_path, monkeypatch, python="exit 4")
    assert run_gate(tmp_path, "example/ops", {"steps": ["tests"]}, base) == 2
    document = emitted(capsys)
    assert document["could_not_run"] == "tests" and document["reason_code"] == "gate_step_failed"
    red, unjudged = sorted(spooled(tmp_path), key=lambda row: row["verdict"])[::-1]
    assert set(red) == set(COLUMNS) and red["environment"] == "praxis" and red["placement"] == "box"
    assert (red["repo"], red["commit_sha"], red["base_sha"]) == ("ops", git(repo, "rev-parse", "HEAD"), base)
    assert red["verdict"] == "red" and red["failing"] == ["pytest"] and red["queue_seconds"] == 0.0
    assert unjudged["verdict"] == "no-verdict" and unjudged["harness"].startswith("gate_step_failed: tests:")


@needs_bwrap
def test_a_review_findings_named_tests_run_in_the_gate_sandbox_and_only_a_failing_one_stands(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """2026-12-23: a finding said a test failed that passed at the head. Each node a review names
    (`--reproduce`) runs alone in the `tests` step's sandbox and environment: red names only the nodes
    that fail, a module that cannot be collected included; a passing node, or one naming no test (an
    unknown function, parameter or module), fails nothing. No landing-gate row is spooled."""
    tests = ("from calc import add\nimport pytest\n\n\ndef test_add():\n    assert add(1, 2) == 3\n\n\n"
             "def test_broken():\n    assert add(1, 2) == 4\n\n\n@pytest.mark.parametrize('x', [1])\n"
             "def test_p(x):\n    assert x\n")
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"test_calc.py": tests, "calc.py": CALC + "\n"})
    (repo / "test_bad.py").write_text("import absent_module\n\n\ndef test_c():\n    pass\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "draft")
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    nodes = ("test_calc.py::test_add", "test_calc.py::test_broken", "test_calc.py::test_absent",
             "test_calc.py::test_p[2]", "test_none.py::test_a", "test_bad.py::test_c")
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base, reproduce=nodes) == 1
    assert emitted(capsys)["failing"] == ["test_calc.py::test_broken", "test_bad.py::test_c"]
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base, reproduce=nodes[:1]) == 0
    assert emitted(capsys)["outcome"] == "green" and not spooled(tmp_path)


def planted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
            body: str) -> dict[str, Any]:
    """The red document of a draft whose touched test is `body`, a model-written probe of the host
    that always ends in an AssertionError naming what it could reach."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"test_calc.py": body})
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
    document = emitted(capsys)
    assert document["failing"] == ["pytest"], document
    return document


@needs_bwrap
def test_a_drafted_test_cannot_reach_the_instance_metadata_address(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Draft code ran as the worker with its network: a test could connect to the instance metadata
    address and take the host role's credentials. The checks run with no network namespace."""
    document = planted(tmp_path, monkeypatch, capsys, (
        "import socket\n\n\ndef test_metadata():\n    reached = []\n"
        "    for host in ('169.254.169.254', 'fd00:ec2::254'):\n        try:\n"
        "            socket.create_connection((host, 80), timeout=3).close()\n"
        "            reached.append(host)\n        except OSError as exc:\n"
        "            print('blocked', host, type(exc).__name__)\n"
        "    raise AssertionError(f'metadata reached={reached}')\n"))
    assert "metadata reached=[]" in document["detail"]


@needs_bwrap
def test_a_drafted_test_cannot_read_a_file_in_the_workers_home(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The worker's home and state directories are not mounted in the sandbox: only the draft's
    checkout and its own virtualenv (whose parent directories exist, empty, as mount points)."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "secret.txt").write_text("home-secret-value")
    monkeypatch.setenv("HOME", str(home))
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "secret.txt").write_text("state-secret-value")
    paths = [str(home / "secret.txt"), "~/secret.txt", str(tmp_path / "state" / "secret.txt")]
    document = planted(tmp_path, monkeypatch, capsys, (
        "import os\nimport pathlib\n\n\ndef test_home():\n    read = []\n"
        f"    for path in map(os.path.expanduser, {paths!r}):\n"
        "        try:\n"
        "            p = pathlib.Path(path)\n"
        "            read.append(p.read_text() if p.is_file() else os.listdir(p))\n"
        "        except OSError as exc:\n            print('unreadable', type(exc).__name__)\n"
        "    raise AssertionError(f'read {len(read)} of 3')\n"))
    assert "read 0 of 3" in document["detail"] and "home-secret-value" not in json.dumps(document)


@needs_bwrap
def test_a_drafted_test_cannot_read_the_workers_environment_through_proc(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The sandbox has its own PID namespace and a cleared environment: no process it can see, PID 1
    included, carries a variable of the worker's."""
    monkeypatch.setenv("PRAXIS_HOST_SECRET", "host-secret-value")
    document = planted(tmp_path, monkeypatch, capsys, (
        "import pathlib\n\n\ndef test_environ():\n    seen = b''\n"
        "    for path in pathlib.Path('/proc').glob('[0-9]*/environ'):\n        try:\n"
        "            seen += path.read_bytes()\n        except OSError:\n            pass\n"
        "    leaked = b'PRAXIS_HOST_SECRET' in seen or b'host-secret-' + b'value' in seen\n"
        "    raise AssertionError(f'leaked={leaked} read={b\"PATH=\" in seen}')\n"))
    assert "leaked=False read=True" in document["detail"]


def test_a_missing_sandbox_is_an_uncounted_runner_fault_and_never_runs_unsandboxed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Without bubblewrap, or without user namespaces, the tests step could not run: held
    uncounted, never run as the worker. Qualification names the cause plainly."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"calc.py": "def add(a, b):\n    return a - b\n"})
    release(tmp_path, monkeypatch)
    monkeypatch.setattr(gate, "BWRAP", "bwrap-not-installed")
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 2
    document = emitted(capsys)
    assert (document["could_not_run"], document["reason_code"]) == ("tests", "gate_step_failed")
    assert "never runs unsandboxed" in document["reason"]
    reason = f"check: GateCouldNotRun: praxis exited 2: tests could not run: {document['reason']}"
    assert ledger_module.action(reason, 1) == (ledger_module.UNCOUNTED, "gate_could_not_run")
    assert gate.sandbox_refusal("bwrap-not-installed") == "bwrap-not-installed (bubblewrap) is not installed"
    denied = tmp_path / "denied"
    denied.mkdir()
    (denied / "bwrap").write_text(
        "#!/bin/sh\necho 'bwrap: No permissions to create new namespace' >&2\nexit 1\n")
    (denied / "bwrap").chmod(0o755)
    monkeypatch.setenv("PATH", str(denied), prepend=os.pathsep)
    assert gate.sandbox_refusal().startswith("user namespaces are unavailable: bwrap --unshare-all failed: "
                                             "bwrap: No permissions to create new namespace")


def test_a_draft_cannot_loosen_the_ruff_configuration_that_judges_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The base decided that ruff runs, but the draft's own configuration chose its files and rules:
    a draft could exclude or ignore its own lint error. A changed ruff configuration is red."""
    loosened = PYPROJECT.replace("line-length = 300", 'line-length = 300\nextend-exclude = ["calc.py"]')
    repo, base = fixture_repo(tmp_path, CALC_REPO,
                              {"pyproject.toml": loosened, "calc.py": "import os\n" + CALC})
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
    document = emitted(capsys)
    assert document["failing"] == ["judging configuration"] and "pyproject.toml" in document["detail"]
    git(repo, "checkout", "-q", "--detach", base)
    (repo / "sub").mkdir()
    (repo / "sub" / "ruff.toml").write_text('[lint]\nignore = ["F401"]\n')
    (repo / "sub" / "calc2.py").write_text("import os\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "nested")
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
    assert "sub/ruff.toml" in emitted(capsys)["detail"]


@needs_bwrap
def test_a_drafted_test_cannot_connect_to_a_listener_on_the_host(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A service on the host's loopback (the router, a proxy) is reachable from the host; from the
    sandbox, which has no network namespace of the host's, it is not."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        socket.create_connection(("127.0.0.1", port), timeout=3).close()  # reachable without isolation
        document = planted(tmp_path, monkeypatch, capsys, (
            "import socket\n\n\ndef test_listener():\n    try:\n"
            f"        socket.create_connection(('127.0.0.1', {port}), timeout=3).close()\n"
            "    except OSError as exc:\n"
            "        raise AssertionError(f'listener unreachable {exc}') from exc\n"
            "    raise AssertionError('listener reached')\n"))
    assert "listener unreachable" in document["detail"] and "listener reached" not in document["detail"]


def test_a_config_only_or_deleting_draft_cannot_loosen_the_ruff_configuration(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A draft that changed only ruff's configuration, or deleted it, was green: deleted files were
    left out and the configuration was compared only when a Python file changed."""
    loosened = PYPROJECT.replace("line-length = 300", 'line-length = 300\nextend-exclude = ["calc.py"]')
    repo, base = fixture_repo(tmp_path, {**CALC_REPO, "ruff.toml": "line-length = 300\n"},
                              {"pyproject.toml": loosened})
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
    document = emitted(capsys)
    assert document["failing"] == ["judging configuration"] and "pyproject.toml" in document["detail"]
    git(repo, "checkout", "-q", "--detach", base)
    git(repo, "rm", "-q", "ruff.toml")
    git(repo, "commit", "-qm", "delete")
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
    assert "ruff.toml" in emitted(capsys)["detail"]


@needs_bwrap
def test_a_draft_that_deletes_a_module_its_tests_still_import_is_red(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """2026-12-24: drafters gained delete_file. A deleted module was left out of the changed Python,
    so a draft that deleted code a remaining test imports ran no check and was green."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"README.md": "calc\n"})
    git(repo, "rm", "-q", "calc.py")
    git(repo, "commit", "-qm", "delete")
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
    document = emitted(capsys)
    # basedpyright over the whole project, as the repository's CI runs it, sees the broken import too.
    assert document["failing"] == ["basedpyright", "pytest"] and "calc" in document["detail"]


def test_a_deleted_module_whose_tests_have_another_name_is_still_red(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """PR #206 review: the test of a deleted module named otherwise (`test_arith.py` for `calc.py`)
    was not selected by name, so the gate ran no test and was green."""
    files = {**{k: v for k, v in CALC_REPO.items() if k != "test_calc.py"}, "test_arith.py": TEST_CALC}
    repo, base = fixture_repo(tmp_path, files, {"README.md": "calc\n"})
    git(repo, "rm", "-q", "calc.py")
    git(repo, "commit", "-qm", "delete")
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
    assert emitted(capsys)["failing"] == ["basedpyright", "pytest"]


@needs_bwrap
def test_a_changed_module_whose_importing_test_has_another_name_is_red(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """2026-12-24: a draft changed a module's signature; the test importing it, named otherwise, was
    not selected by name, so the gate ran no test and was green where the repository's CI was red."""
    files = {**{k: v for k, v in CALC_REPO.items() if k != "test_calc.py"}, "test_arith.py": TEST_CALC}
    repo, base = fixture_repo(tmp_path, files, {"calc.py": "def add(a, *, b):\n    return a + b\n"})
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
    document = emitted(capsys)
    assert "pytest" in document["failing"] and "test_arith" in document["detail"]


#: A module with a type error basedpyright reports (`reportAssignmentType`) and ruff and pytest pass.
MISTYPED = 'TOTAL: int = "three"\n'


def baselined(tmp_path: Path, files: dict[str, str]) -> str:
    """The baseline basedpyright writes for a repository of `files` (`--writebaseline`), as the
    repository's own CI records the errors it accepts."""
    where = tmp_path / "baselined"
    where.mkdir()
    for name, text in files.items():
        (where / name).write_text(text)
    subprocess.run([str(Path(sys.executable).parent / "basedpyright"), "--writebaseline"], cwd=where,
                   capture_output=True, text=True, timeout=300)
    return (where / gate.DEFAULT_BASELINE).read_text()


@needs_bwrap
def test_a_draft_with_a_new_type_error_is_sent_back_to_its_writer_before_review(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        repository: Repository) -> None:
    """Drafts reached pull requests that failed the repository's required basedpyright job, and each
    spent a review round before any check ran. The gate now runs the repository's own type checker
    with its fast checks, every red check in one document, and the draft step gives that document to
    the same writer to repair before the draft is pushed or reviewed."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"total.py": MISTYPED,
                                                    "calc.py": "def add(a, b):\n    return a - b\n"})
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["publication", "tests"]}, base) == 1
    out = capsys.readouterr().out
    document = json.loads(out)
    assert (document["failed_step"], document["failing"]) == ("tests", ["basedpyright", "pytest"])
    assert "reportAssignmentType" in document["detail"] and "assert -1 == 3" in document["detail"]

    adapter, _, remote = repository
    prompts = tmp_path / "prompts"
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        "import sys; from pathlib import Path; fixed = Path('example.txt').read_text() == 'fixed'; "
        f"print({GREEN_DOCUMENT!r} if fixed else {out.strip()!r}); sys.exit(not fixed)"]
    adapter.models["codex"]["draft_argv"] = drafting(
        "import sys; from pathlib import Path; prompt = sys.stdin.read(); "
        f"Path({str(prompts)!r}).open('a').write(prompt + '\\0'); "
        "Path('example.txt').write_text('fixed' if 'gate is red on them' in prompt else 'after\\n')")

    def reviewed(_payload: dict[str, Any]) -> dict[str, Any]:
        pytest.fail("a draft reached review from the draft step")
    monkeypatch.setattr(adapter, "review", reviewed)
    p = payload()
    result = adapter.invoke("draft", p)
    first, second = prompts.read_text().split("\0")[:2]
    told = second.split(adapters.SEND_BACK)
    assert adapters.SEND_BACK not in first and told[1].startswith("tests red | failing: basedpyright")
    assert "reportAssignmentType" in told[1]
    assert "reason" not in result and git(remote, "show", result["head"] + ":example.txt") == "fixed"


@needs_bwrap
def test_a_type_error_already_in_the_repositorys_baseline_is_not_a_finding(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The repository's CI accepts the errors its basedpyright baseline records and fails only on new
    ones: a draft touching a file with a recorded error is green, and one adding another is red."""
    files = {**CALC_REPO, "total.py": MISTYPED}
    repo, base = fixture_repo(tmp_path, {**files, gate.DEFAULT_BASELINE: baselined(tmp_path, files)},
                              {"total.py": MISTYPED + "\n\ndef double(n: int) -> int:\n    return 2 * n\n"})
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 0, capsys.readouterr().out
    assert emitted(capsys)["outcome"] == "green"
    assert not git(repo, "status", "--porcelain")
    (repo / "total.py").write_text(MISTYPED + 'OTHER: int = "four"\n')
    git(repo, "commit", "-qam", "another")
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
    document = emitted(capsys)
    assert document["failing"] == ["basedpyright"] and "Literal['four']" in document["detail"]


@needs_bwrap
def test_a_draft_that_fixes_or_deletes_a_recorded_error_regenerates_a_smaller_baseline(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The repository's CI never rewrites its baseline and fails on an entry the code no longer
    produces, so a draft that fixed a recorded error failed CI with none. The draft step's gate run
    (`process.REGENERATED`) writes the baseline basedpyright shrank to the errors the draft still
    has, leaving the checkout as it was; a deleted module is checked by the whole-project run, which
    drops its entries too."""
    files = {**CALC_REPO, "total.py": MISTYPED, "other.py": MISTYPED}
    repo, base = fixture_repo(tmp_path, {**files, gate.DEFAULT_BASELINE: baselined(tmp_path, files)},
                              {"total.py": "TOTAL: int = 3\n"})
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    for name, out in (("fixed", tmp_path / "fixed"), ("deleted", tmp_path / "deleted")):
        if name == "deleted":
            git(repo, "checkout", "-q", "--detach", base)
            git(repo, "rm", "-q", "total.py")
            git(repo, "commit", "-qm", "delete")
        monkeypatch.setenv(REGENERATED, str(out))
        assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 0, name
        assert emitted(capsys)["outcome"] == "green"
        assert not git(repo, "status", "--porcelain")
        recorded = json.loads((out / gate.DEFAULT_BASELINE).read_text())["files"]
        assert "./total.py" not in recorded and "./other.py" in recorded, name


def test_a_draft_that_edits_the_type_checker_configuration_or_grows_its_baseline_is_red(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A draft could switch off or baseline the type error it adds: the base's basedpyright
    configuration and baseline judge it. A changed `[tool.basedpyright]`, a `pyrightconfig.json`, or
    a baseline that records more errors is red; a baseline that only shrinks records fixed errors."""
    files = {**CALC_REPO, "total.py": MISTYPED}
    baseline = baselined(tmp_path, files)
    repo, base = fixture_repo(tmp_path, {**files, gate.DEFAULT_BASELINE: baseline},
                              {"pyproject.toml": PYPROJECT.replace('"standard"', '"off"')})
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
    document = emitted(capsys)
    assert document["failing"] == ["judging configuration"] and "pyproject.toml" in document["detail"]
    grown = json.loads(baseline)
    grown["files"]["./calc.py"] = grown["files"]["./total.py"]
    for name, text in (("pyrightconfig.json", "{}\n"), (gate.DEFAULT_BASELINE, json.dumps(grown))):
        git(repo, "checkout", "-q", "--detach", base)
        (repo / name).write_text(text)
        git(repo, "add", ".")
        git(repo, "commit", "-qm", name)
        assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
        document = emitted(capsys)
        assert document["failing"] == ["judging configuration"] and name in document["detail"]
    assert not gate.baseline_grew(baseline, json.dumps({"files": {}}))
    assert gate.baseline_grew(baseline, "not json")


@needs_bwrap
def test_a_routes_extras_are_installed_with_the_draft(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The draft was installed with its `dev` extra only, so a check needing another extra the
    repository's CI installs (a stub package, an optional backend) failed in the gate and not in
    CI. The route names the extras its CI installs."""
    project = PYPROJECT.replace('dev = ["pytest"]\n', 'dev = ["pytest"]\ntyping = ["types-pyyaml"]\n')
    repo, base = fixture_repo(tmp_path, {**CALC_REPO, "pyproject.toml": project},
                              {"calc.py": "def add(a, b):\n    return b + a\n"})
    log = release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"], "extras": ["dev", "typing"]}, base) == 0
    capsys.readouterr()
    assert {"pytest", "types-pyyaml"} <= set(calls(log)[2])
    log.unlink()
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"], "extras": ["typing"]}, base) == 0
    install = calls(log)[2]
    assert "types-pyyaml" in install and "pytest" not in install


def test_dependency_data_is_fetched_only_when_it_is_requirement_data_pinned_over_https(
        tmp_path: Path) -> None:
    """The networked phase runs on draft-written dependency data: only PEP 508 specifiers are
    accepted, a URL only over https with a `#sha256=` pin its bytes must match, and nothing fetched
    is executed there."""
    archive = source_archive(tmp_path, "srcdep", 'dependencies = ["idna>=3"]\n')
    pin = hashlib.sha256(archive.read_bytes()).hexdigest()
    url = "https://archives.example.invalid/srcdep-0.tar.gz"
    fetched: list[str] = []

    def get(address: str) -> bytes:
        fetched.append(address)
        return archive.read_bytes()

    project: dict[str, object] = {
        "project": {"name": "calc", "dependencies": [f"srcdep[x] @ {url}#sha256={pin}", "six"],
                    "optional-dependencies": {"dev": ["calc[more]"], "more": ["pytest"]}},
        "build-system": {"requires": ["hatchling"]}}
    index, archives = gate.fetch_plan(project, tmp_path / "sources", get)
    assert sorted(index) == ["hatchling", "idna>=3", "pytest", "setuptools>=61", "six"]
    assert [a.name for a in archives] == ["srcdep-0.tar.gz"] and fetched == [url]
    for bad in ("evil @ http://archives.example.invalid/e.tar.gz#sha256=" + pin,
                f"evil @ {url}", "not a requirement !!"):
        with pytest.raises(gate.DependencyRefused):
            gate.fetch_plan({"project": {"name": "calc"}, "build-system": {"requires": [bad]}}, tmp_path, get)
    with pytest.raises(gate.DependencyRefused, match="does not match"):
        gate.fetch_plan({"project": {"name": "calc", "dependencies": [f"srcdep @ {url}#sha256={'0' * 64}"]}},
                        tmp_path, get)


def source_archive(tmp_path: Path, name: str, extra: str = "") -> Path:
    """A source-only distribution: an sdist laid out as `name-0/` with static metadata."""
    root = tmp_path / "archive" / f"{name}-0"
    (root / name).mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "0"\n{extra}'
        '[build-system]\nrequires = ["setuptools>=61"]\nbuild-backend = "setuptools.build_meta"\n')
    (root / name / "__init__.py").write_text("VALUE = 3\n")
    path = tmp_path / f"{name}-0.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        archive.add(root, arcname=root.name)
    return path


@needs_bwrap
def test_a_draft_whose_dependency_is_only_a_source_archive_installs_and_its_tests_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Praxis's own route pins a source archive: with wheels only, uv refused it and every Python
    draft there was held. The archive is fetched and checked outside, then built offline inside the
    sandbox. Real uv against the package index for the wheels (the build backend and pytest)."""
    archive = source_archive(tmp_path, "srcdep")
    pin = hashlib.sha256(archive.read_bytes()).hexdigest()
    url = "https://archives.example.invalid/srcdep-0.tar.gz"
    pyproject = (f'[project]\nname = "calc"\nversion = "0"\ndependencies = ["srcdep @ {url}#sha256={pin}"]\n'
                 '[project.optional-dependencies]\ndev = ["pytest"]\n'
                 '[build-system]\nrequires = ["setuptools>=61"]\nbuild-backend = "setuptools.build_meta"\n'
                 '[tool.setuptools]\npy-modules = ["calc"]\n[tool.ruff]\nline-length = 300\n')
    repo, base = fixture_repo(tmp_path, {**CALC_REPO, "pyproject.toml": pyproject},
                              {"test_calc.py": TEST_CALC + "\n\ndef test_srcdep():\n"
                               "    from srcdep import VALUE\n\n    assert VALUE == 3\n"})
    monkeypatch.delenv("UV_DEFAULT_INDEX", raising=False)
    monkeypatch.delenv("UV_INDEX_URL", raising=False)
    tools = {"uv": Path(sys.executable).parent / "uv", "ruff": Path(sys.executable).parent / "ruff"}
    command: list[str] = []
    monkeypatch.setattr(gate, "release_tools", lambda: (tools, command))

    def fetch(address: str) -> bytes:
        return archive.read_bytes() if address == url else b""

    monkeypatch.setattr(gate, "fetch", fetch)
    monkeypatch.chdir(repo)
    status = run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base)
    document = emitted(capsys)
    assert (status, document.get("steps")) == (0, ["tests"]), document


def test_permit_wait_expired_gate_never_starts_and_spools_its_wait_as_a_could_not_run_row(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """2026-12-11: twelve gates ran at once in one memory budget and timed out. With every host
    permit held a gate waits, then exits GATE_NOT_STARTED (PermitWaitExpired) without its start line,
    so the runner never charges the queue to the gate's own limit. 2026-12-24: such a wait (600 s)
    left no `test_gate_runs` row, so gate starvation never showed; it spools one, could_not_run
    with the permit reason, its queue the wait."""
    repo, base = fixture_repo(tmp_path, {"a.txt": "a\n"}, {"a.txt": "b\n"})
    monkeypatch.chdir(repo)
    settings: dict[str, Any] = {"gate_concurrency": 1, "gate_permit_wait_seconds": 1}
    with gate.permit(tmp_path / "state" / host.GATE_PERMITS, 1, 1):
        code = run_gate(tmp_path, "example/ops", {"steps": ["credentials"]}, base, **settings)
    assert code == GATE_NOT_STARTED
    captured = capsys.readouterr()
    assert GATE_STARTED not in captured.err
    assert json.loads(captured.out)["reason_code"] == "gate_permit_wait_expired"
    [row] = spooled(tmp_path)
    assert (row["verdict"], row["harness"].split(":")[0]) == ("no-verdict", "gate_permit_wait_expired")
    assert row["queue_seconds"] >= 1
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
                    reviewers=["gemini"], gate_runs=tmp_path, admission=READY)
    record = gate.run_record({"outcome": "red", "failed_step": "lint", "failing": ["Lint"], "detail": ""},
                             repo="example/app", head="1" * 40, base="0" * 40, seconds=3.04,
                             queue_seconds=None, placement="box")
    path = sandbox.spool(record, tmp_path)
    ledger.execute("DROP TABLE IF EXISTS test_gate_runs")
    runner.store_gate_runs()
    assert path.exists() and '"step": "store", "outcome": "UndefinedTable"' in capsys.readouterr().err
    types = dict.fromkeys(COLUMNS[15:21], "integer") | dict.fromkeys(COLUMNS[21:25], "double precision") | {
        "observed_at": "timestamptz", "failing": "jsonb", "seconds": "double precision",
        "queue_seconds": "double precision", "environment_reused": "boolean"}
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
                    reviewers=["gemini"], gate_runs=spool, admission=READY)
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


def test_a_signed_source_url_never_reaches_a_finding_with_its_signature() -> None:
    """2026-12-24 review: a draft may pin a private archive by a short-lived signed HTTPS address; a
    transient HTTP error put the whole address, query string included, into the recorded red
    finding, and a path-based entitlement token sits in the path. A finding shows a URL by scheme
    and host only, and a failure by type and status, never the exception's text."""
    signed = "https://user:pw@files.example.org/TOKEN42/pkg/srcdep-1.0.tar.gz?X-Signature=secret&exp=9"
    pin = "#sha256=" + "0" * 64

    def refuse(_address: str) -> bytes:
        raise urllib.error.HTTPError(_address, 503, f"unavailable: {_address}", Message(), None)

    with pytest.raises(gate.DependencyRefused) as raised:
        gate.fetch_plan({"project": {"name": "calc", "dependencies": [f"srcdep @ {signed}{pin}"]}},
                        Path("/nonexistent"), get=refuse)
    text = str(raised.value)
    assert "srcdep" in text and "https://files.example.org " in text and "HTTPError 503" in text
    assert not any(part in text for part in ("secret", "X-Signature", "user:pw", "exp=9", "TOKEN42"))
    with pytest.raises(gate.DependencyRefused) as malformed:
        gate.requirement(f"srcdep @@ {signed}")
    assert not any(part in str(malformed.value) for part in ("secret", "TOKEN42"))


def environments(tmp_path: Path) -> list[Path]:
    """The gate cache's published dependency environments (`gate.ENVIRONMENTS`)."""
    root = tmp_path / "state" / host.GATE_CACHE / gate.ENVIRONMENTS
    listed = root.iterdir() if root.is_dir() else iter(())
    return sorted(p for p in listed if not p.name.startswith(gate.BUILD_PREFIX))


def relocatable(log: Path) -> list[list[str]]:
    """The dependency environment builds a run made: its `uv venv --relocatable` calls."""
    return [call for call in calls(log) if "--relocatable" in call]


@needs_bwrap
def test_a_gate_runs_phases_sum_to_at_most_its_seconds(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """2026-12-24: gate runs doubled from a 17 s to a 35 s median under load, and no record said
    whether install, ruff, basedpyright or pytest took it. Each run's document and its
    `test_gate_runs` row carry its phases, which are parts of the run: never more than its seconds
    less its permit wait."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"calc.py": "def add(a, b):\n    return a - b\n"})
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
    phases = emitted(capsys)["phases"]
    assert phases["environment_reused"] is False
    spent = [phases[f"{name}_s"] for name in ("install", "ruff", "basedpyright", "pytest")]
    assert all(isinstance(seconds, float) and seconds > 0 for seconds in spent), phases
    [row] = spooled(tmp_path)
    assert [row[f"{name}_seconds"] for name in ("install", "ruff", "basedpyright", "pytest")] == [
        round(seconds, 1) for seconds in spent]
    assert row["environment_reused"] is False
    assert sum(spent) <= row["seconds"] - row["queue_seconds"] + 0.1


@needs_bwrap
def test_a_changed_pyproject_misses_the_reused_environment(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A second run on the same dependency declarations reuses the environment the first built and
    reinstalls only the draft; a draft that changes `pyproject.toml` gets a new one, built as fresh."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"calc.py": "def add(a, b):\n    return b + a\n"})
    log = release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 0
    assert emitted(capsys)["phases"]["environment_reused"] is False and len(relocatable(log)) == 1
    (repo / "calc.py").write_text("def add(a, b):\n    return a + b + 0\n")
    git(repo, "commit", "-qam", "again")
    log.unlink()
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 0
    assert emitted(capsys)["phases"]["environment_reused"] is True
    assert not relocatable(log) and not any("--no-build" in call for call in calls(log))
    (repo / "pyproject.toml").write_text(PYPROJECT.replace('dev = ["pytest"]', 'dev = ["pytest", "six"]'))
    git(repo, "commit", "-qam", "dependency")
    log.unlink()
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 0
    assert emitted(capsys)["phases"]["environment_reused"] is False
    [build] = relocatable(log)
    assert "six" in calls(log)[calls(log).index(build) + 1] and len(environments(tmp_path)) == 2


@needs_bwrap
def test_a_changed_python_version_misses_the_reused_environment(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """An environment is the exact Python it was built on: the same declarations on another Python
    version (a host upgrade in place, a newer fetched patch) build a new one."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"calc.py": "def add(a, b):\n    return b + a\n"})
    release(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 0
    assert emitted(capsys)["phases"]["environment_reused"] is False
    (tmp_path / "release").rename(tmp_path / "old-release")
    (tmp_path / "uv.log").unlink()
    upgraded = (f'if [ "$1" = -I ]; then echo {sys.executable}; echo "3.99.1 (upgraded)"; exit 0; fi\n'
                f'exec {sys.executable} "$@"')
    log = release(tmp_path, monkeypatch, python=upgraded)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 0
    assert emitted(capsys)["phases"]["environment_reused"] is False
    assert len(relocatable(log)) == 1 and len(environments(tmp_path)) == 2


@needs_bwrap
def test_a_partial_environment_build_is_never_reused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A build that fails leaves nothing behind, and a directory at an environment's key without its
    completion marker (a build killed between its install and its marker, an older layout) is
    rebuilt, never used."""
    repo, base = fixture_repo(tmp_path, CALC_REPO, {"calc.py": "def add(a, b):\n    return b + a\n"})
    release(tmp_path, monkeypatch, install=1)
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 2
    assert emitted(capsys)["phases"]["environment_reused"] is None
    root = tmp_path / "state" / host.GATE_CACHE / gate.ENVIRONMENTS
    assert not list(root.iterdir())
    (tmp_path / "release").rename(tmp_path / "old-release")
    log = release(tmp_path, monkeypatch)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 0
    capsys.readouterr()
    [built] = environments(tmp_path)
    (built / gate.COMPLETE).unlink()
    log.unlink()
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 0
    assert emitted(capsys)["phases"]["environment_reused"] is False and len(relocatable(log)) == 1
    assert environments(tmp_path) == [built] and gate.reusable(built, built.name)
    assert [p.name.startswith(gate.BUILD_PREFIX + "stale-") for p in root.iterdir()].count(True) == 1


@needs_bwrap
def test_reuse_installs_the_drafts_own_changed_code(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A reused environment holds the dependencies only: each run builds the draft itself into its
    own virtualenv, so a run never tests an earlier draft's code. The package is importable only as
    installed (a `src` layout), so a stale install fails the second run; a dependency's script on
    PATH runs the run's own interpreter, as in a fresh install. Real uv against the index."""
    pyproject = ('[project]\nname = "calc"\nversion = "0"\n'
                 '[project.optional-dependencies]\ndev = ["pytest"]\n'
                 '[build-system]\nrequires = ["setuptools>=61"]\nbuild-backend = "setuptools.build_meta"\n'
                 '[tool.setuptools.packages.find]\nwhere = ["src"]\n')
    test = ("import os\nimport shutil\nimport sys\n\nfrom calc import VALUE\n\n\ndef test_value():\n"
            "    assert VALUE == {}\n\n\ndef test_a_dependencys_script_runs_this_interpreter():\n"
            "    script = shutil.which('pytest')\n"
            "    assert script\n"
            "    assert os.path.dirname(os.path.realpath(script)) == os.path.dirname(sys.executable)\n")
    repo, base = fixture_repo(tmp_path, {"pyproject.toml": pyproject, "src/calc/__init__.py": "VALUE = 0\n",
                                         "tests/test_calc.py": test.format(0)},
                              {"src/calc/__init__.py": "VALUE = 1\n", "tests/test_calc.py": test.format(1)})
    monkeypatch.delenv("UV_DEFAULT_INDEX", raising=False)
    monkeypatch.delenv("UV_INDEX_URL", raising=False)
    tools = {"uv": Path(sys.executable).parent / "uv"}
    command: list[str] = []
    monkeypatch.setattr(gate, "release_tools", lambda: (tools, command))
    monkeypatch.chdir(repo)
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 0
    assert emitted(capsys)["phases"]["environment_reused"] is False
    for name, text in (("src/calc/__init__.py", "VALUE = 2\n"), ("tests/test_calc.py", test.format(2))):
        (repo / name).write_text(text)
    git(repo, "commit", "-qam", "two")
    status = run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base)
    document = emitted(capsys)
    assert (status, document["phases"]["environment_reused"]) == (0, True), document
    (repo / "tests/test_calc.py").write_text(test.format(1))
    git(repo, "commit", "-qam", "stale")
    assert run_gate(tmp_path, "example/app", {"steps": ["tests"]}, base) == 1
    assert emitted(capsys)["failing"] == ["pytest"]
