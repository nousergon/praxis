import subprocess
import sys
from pathlib import Path

import pytest

from praxis import gate


def draft_and_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, breaks: bool, base_exit: int | None = None,
) -> gate.GateRunner:
    """A repository whose base has one test that fails without the draft; `breaks` makes the draft
    fail a second. Git and pytest are real; the install and bubblewrap are not: each command runs in
    its working directory. `base_exit` ends the base's pytest with that status and no report."""
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "pytest.ini").write_text("[pytest]\n")
    (repo / "subject.py").write_text("VALUE = 1\n")
    (repo / "tests" / "test_subject.py").write_text(
        "import subject\n\n\n"
        "def test_needs_network():\n    raise ConnectionError\n\n\n"
        "def test_value():\n    assert subject.VALUE == 1\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "base"]):
        subprocess.run([*git, *args], check=True, capture_output=True, timeout=60)
    base = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                          timeout=60).stdout.strip()
    if breaks:
        (repo / "subject.py").write_text("VALUE = 2\n")

    def install(self: gate.GateRunner, venv: Path, *args: object) -> Path:
        venv.mkdir(parents=True, exist_ok=True)
        return Path(sys.executable)

    def inside(self: gate.GateRunner, venv: Path, interpreter: Path, argv: list[str], **options: object,
               ) -> tuple[subprocess.CompletedProcess[str], None, None]:
        if base_exit is not None and Path.cwd() != repo:
            return subprocess.CompletedProcess(argv, base_exit, "", ""), None, None
        ran = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False)
        return ran, None, None

    monkeypatch.setattr(gate.GateRunner, "install", install)
    monkeypatch.setattr(gate.GateRunner, "inside", inside)
    monkeypatch.chdir(repo)
    return gate.GateRunner(tmp_path / "cache", {}, base=base)


def judged(runner: gate.GateRunner) -> dict[str, object] | None:
    return runner.checks(gate.Declared(ruff=False, python=""), [], [], ["tests/test_subject.py"], ())


def test_a_failure_the_base_also_has_does_not_send_the_draft_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = draft_and_base(tmp_path, monkeypatch, breaks=False)
    assert judged(runner) is None
    assert list(runner.set_aside) == ["tests/test_subject.py::test_needs_network"]
    assert "tests/test_subject.py::test_needs_network" in runner.set_aside_note()


def test_a_failure_only_the_draft_has_is_still_red_beside_one_the_base_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = draft_and_base(tmp_path, monkeypatch, breaks=True)
    document = judged(runner)
    assert document is not None and document["failing"] == ["pytest"]
    assert "test_value" in str(document["detail"])
    assert str(document["detail"]).endswith(
        "failing at the base, set aside: tests/test_subject.py::test_needs_network")


@pytest.mark.parametrize("base_exit", [1, 137])
def test_a_base_run_that_gives_no_report_leaves_the_step_red(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, base_exit: int,
) -> None:
    runner = draft_and_base(tmp_path, monkeypatch, breaks=False, base_exit=base_exit)
    document = judged(runner)
    assert document is not None and document["outcome"] == "red"
    assert runner.set_aside == {}


def test_a_declared_pytest_check_is_not_set_aside_by_the_repository_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review finding: the base-comparison guard also fired for an issue-declared `pytest` check,
    re-reading the repository's report and dropping the failing declared check from the red result."""
    runner = draft_and_base(tmp_path, monkeypatch, breaks=False)

    def inside(self: gate.GateRunner, venv: Path, interpreter: Path, argv: list[str], **options: object,
               ) -> tuple[subprocess.CompletedProcess[str], None, None]:
        if "--baselinemode" in argv:
            return subprocess.CompletedProcess(argv, 1, "declared check failed", ""), None, None
        ran = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False)
        return ran, None, None

    monkeypatch.setattr(gate.GateRunner, "inside", inside)
    runner.tools = {"pytest": Path(sys.executable)}
    runner.declared = (["pytest", "tests/test_subject.py"],)
    document = judged(runner)
    assert document is not None and document["outcome"] == "red"
    assert document["failing"] == ["pytest tests/test_subject.py"]


def test_touched_file_gate_runs_changed_and_sibling_tests() -> None:
    present = {"scripts/test_first.py", "tests/test_second.py"}
    changed = ["scripts/first.py", "scripts/second.py", "scripts/test_new.py", "README.md"]
    assert gate.touched_tests(changed, present.__contains__, {}) == [
        "scripts/test_first.py", "scripts/test_new.py", "tests/test_second.py"]
    assert gate.touched_tests(["docs/a.md"], present.__contains__, {"tests/test_y.py": "def (:\n"}) == []


def test_gate_step_could_not_run_on_a_test_outside_the_repos_merge_gate_roots_is_not_selected() -> None:
    changed = ["cross-repo-checks/test_contract.py", "scripts/test_x.py", "strategy/arm.yaml"]
    roots = ("scripts/", "tests/")
    assert gate.touched_tests(changed, lambda path: False, {}, roots) == ["scripts/test_x.py"]
    assert gate.touched_tests(changed[:1], lambda path: False, {}, roots) == []
    assert gate.touched_tests(changed[:1], lambda path: False, {}) == ["cross-repo-checks/test_contract.py"]


def test_a_deleted_module_selects_every_test_that_imports_it_whatever_its_name() -> None:
    """PR #206 review: deleting `src/pkg/run.py`, whose tests live in `tests/test_runner.py`, selected
    no test by file name, so the gate ran nothing and was green on a draft whose tests no longer import."""
    sources = {
        "tests/test_runner.py": "from pkg.run import Runner\n",
        "tests/test_cli.py": "from pkg import run, other\n",
        "tests/test_alias.py": "import pkg.run.sub as s\n",
        "tests/test_relative.py": "from . import run\n",
        "tests/test_other.py": "import pkg.runner\nfrom pkg import other\n",
        "tests/test_broken.py": "def (:\n",
    }
    assert gate.touched_tests(["src/pkg/run.py"], lambda path: False, sources) == [
        "tests/test_alias.py", "tests/test_broken.py", "tests/test_cli.py", "tests/test_runner.py"]
    package = {"tests/test_x.py": "import pkg\n"}
    assert gate.touched_tests(["src/pkg/__init__.py"], lambda path: False, package) == ["tests/test_x.py"]
    assert gate.touched_tests([], lambda path: False, sources) == []


def test_a_test_that_imports_a_changed_module_is_run_by_the_gate() -> None:
    """2026-12-24: a draft changed `src/pkg/model_probe.py`'s keyword-only signature and its own
    `tests/test_model_probe.py`; `tests/test_usage_unreported.py`, which imports model_probe, was not
    selected by name, so the gate was green and the repository's CI pytest job failed."""
    sources = {
        "tests/test_model_probe.py": "from pkg.model_probe import probe\n",
        "tests/test_usage_unreported.py": "from pkg import model_probe\n",
        "tests/test_unrelated.py": "import pkg.other\n",
        "tests/test_transitive.py": "from pkg.uses_probe import thing\n",
        "scripts/test_outside.py": "import pkg.model_probe\n",
    }
    changed = ["src/pkg/model_probe.py", "tests/test_model_probe.py"]
    assert gate.touched_tests(changed, sources.__contains__, sources, ("tests/",)) == [
        "tests/test_model_probe.py", "tests/test_usage_unreported.py"]
    # A changed test module selects only itself: other tests do not import tests.
    assert gate.touched_tests(["tests/test_model_probe.py"], sources.__contains__, sources) == [
        "tests/test_model_probe.py"]


def test_publication_names_the_file_and_pattern_of_an_added_private_fact_never_the_fact() -> None:
    diff = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1,2 @@\n-BUCKET = 'old-private-marker'\n"
        "+BUCKET = 'private-marker'\n+x = 1\n+++ b/b.md\n+plain text\n"
    )
    patterns = {"credential marker": "private-marker", "instance id": r"\bi-[0-9a-f]{8,17}\b"}
    assert gate.publication_findings(diff, patterns) == ["a.py: credential marker"]
    assert gate.publication_findings("+++ b/a.py\n-removed private-marker\n", patterns) == []


def test_gate_step_could_not_run_names_its_step_status_and_cause_within_the_runners_tail() -> None:

    trace = "\n".join(f" {n}: 0xee18b5 [/toolchain/nodejs_wheel/bin/node]" for n in range(40))
    result = subprocess.CompletedProcess(
        ["basedpyright"],
        -6,
        "",
        "<--- Last few GCs --->\n"
        "FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory\n" + trace,
    )
    message = str(gate.could_not_run("typing", result))
    kept = message[-600:]
    assert kept.endswith(
        "gate step typing could not run (signal SIGABRT): FATAL ERROR: Reached heap limit "
        "Allocation failed - JavaScript heap out of memory"
    )
    assert "gate_out_of_memory" not in kept
    assert "\n" not in message and len(message) < 1100
    plain = gate.could_not_run("tests", subprocess.CompletedProcess(["pytest"], 4, "no tests ran", ""))
    assert str(plain) == "no tests ran | gate step tests could not run (exit 4)"
    killed = gate.could_not_run("typing", subprocess.CompletedProcess(["basedpyright"], -9, "", ""))
    assert killed.reason_code == "gate_out_of_memory"
    heap_abort = gate.could_not_run("typing", subprocess.CompletedProcess(["basedpyright"], 250, "", ""))
    assert heap_abort.reason_code == "gate_out_of_memory"


def test_memory_killed_classifies_only_by_exit_status_signal_and_cgroup_oom_counter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:

    assert not hasattr(gate, "MEMORY_CAUSE")
    for code in sorted(gate.MEMORY_EXIT_CODES):
        assert gate.memory_killed(subprocess.CompletedProcess(["step"], code, "", ""))
    text_only = subprocess.CompletedProcess(
        ["step"], 2, "JavaScript heap out of memory", "FATAL ERROR: Reached heap limit MemoryError Killed"
    )
    assert not gate.memory_killed(text_only, 0, 0)
    assert not gate.memory_killed(text_only, 3, 3)
    assert gate.memory_killed(subprocess.CompletedProcess(["step"], 2, "", ""), 3, 4)
    assert not gate.memory_killed(subprocess.CompletedProcess(["step"], 4, "", "Killed"), None, None)

    proc = tmp_path / "cgroup"
    proc.write_text("0::/system.slice/praxis-run.service\n")
    root = tmp_path / "cgroupfs"
    events = root / "system.slice/praxis-run.service/memory.events"
    events.parent.mkdir(parents=True)
    events.write_text("low 0\nhigh 0\nmax 0\noom 0\noom_kill 2\n")
    assert gate.oom_kill_count(proc, root) == 2
    monkeypatch.setattr(gate, "PROC_SELF_CGROUP", proc)
    monkeypatch.setattr(gate, "CGROUP_ROOT", root)
    assert gate.oom_kill_count() == 2
    script = tmp_path / "step.py"
    script.write_text(
        "import pathlib, sys\n"
        f"p = pathlib.Path({str(events)!r})\n"
        "p.write_text(p.read_text().replace('oom_kill 2', 'oom_kill 3'))\n"
        "print('out of memory')\n"
        "sys.exit(4)\n"
    )
    before = gate.oom_kill_count()
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60,
                            check=False)
    refusal = gate.could_not_run("tests", result, before, gate.oom_kill_count())
    assert refusal.reason_code == "gate_out_of_memory"
    assert gate.oom_kill_count() == 3

    monkeypatch.setattr(gate, "PROC_SELF_CGROUP", tmp_path / "missing-cgroup")
    unknown_before, unknown_after = gate.oom_kill_count(), gate.oom_kill_count()
    assert unknown_before is None and unknown_after is None
    message = str(
        gate.could_not_run(
            "tests",
            subprocess.CompletedProcess(["pytest"], 4, "no tests ran", ""),
            unknown_before,
            unknown_after,
        )
    )
    assert str(message) == "no tests ran | gate step tests could not run (exit 4)"
    assert "oom_kill counter unknown for gate step tests" in capsys.readouterr().err
