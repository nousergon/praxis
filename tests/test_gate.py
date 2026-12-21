import subprocess
import sys
from pathlib import Path

import pytest

from praxis import gate
from praxis.records import GATE_DOCUMENT, GateNoVerdict


def test_touched_file_gate_runs_changed_and_sibling_tests() -> None:
    tools = Path("/toolchain/bin")
    present = {"scripts/test_first.py", "tests/test_second.py"}
    steps = gate.gate_steps(
        ["scripts/first.py", "scripts/second.py", "scripts/test_new.py", "README.md"],
        present.__contains__,
        tools,
    )
    assert steps == [
        (
            "tests",
            [
                "/toolchain/bin/python",
                "-m",
                "pytest",
                "-q",
                "-x",
                "-p",
                "no:cacheprovider",
                "scripts/test_first.py",
                "scripts/test_new.py",
                "tests/test_second.py",
            ],
        )
    ]
    assert gate.gate_steps(["docs/a.md"], present.__contains__, tools) == []


def test_gate_step_could_not_run_on_a_test_outside_the_repos_merge_gate_roots_is_not_selected() -> None:
    tools = Path("/toolchain/bin")
    changed = ["cross-repo-checks/test_contract.py", "scripts/test_x.py", "strategy/arm.yaml"]
    steps = gate.gate_steps(changed, lambda path: False, tools, ("scripts/", "tests/"))
    assert steps == [
        (
            "tests",
            [
                "/toolchain/bin/python",
                "-m",
                "pytest",
                "-q",
                "-x",
                "-p",
                "no:cacheprovider",
                "scripts/test_x.py",
            ],
        )
    ]
    assert gate.gate_steps(changed[:1], lambda path: False, tools, ("scripts/", "tests/")) == []
    assert (
        gate.gate_steps(changed[:1], lambda path: False, tools)[0][1][-1]
        == "cross-repo-checks/test_contract.py"
    )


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
    result, before, after = gate.run_gate_step([sys.executable, str(script)], timeout=60, cwd=None, env={})
    assert gate.could_not_run("tests", result, before, after).reason_code == "gate_out_of_memory"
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


def check_refusal(error: gate.GateCouldNotRun, code: str) -> None:
    result = GATE_DOCUMENT.validate_python(gate.no_verdict(error.step, str(error), error.reason_code))
    assert isinstance(result, GateNoVerdict)
    assert result.reason_code == code


def test_gate_python_version_mismatch_uses_the_repository_declaration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[tool.basedpyright]\npythonVersion = "3.12"\n')

    def read(argv: list[str]) -> str:
        return (tmp_path / "pyproject.toml").read_text() if argv[0] == "git" else "3.11"

    monkeypatch.setattr(gate, "command", read)
    with pytest.raises(gate.GateCouldNotRun, match=r"expected Python 3\.12.*3\.11") as caught:
        gate.require_gate_python(tmp_path / "bin" / "python", "base")
    check_refusal(caught.value, "gate_python_version_mismatch")
