"""The check step: landing-gate verdicts, deadlines, child processes and host permits."""
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from adapter_support import (
    FINISH,
    GREEN_DOCUMENT,
    RED_GATE,
    UNTIL_KILLED,
    WRITE,
    Repository,
    StepClock,
    credit_model,
    drafting,
    git,
    passes,
    past_deadline,
    payload,
    red_document,
    stub_client,
)
from adapter_support import repository as repository
from test_runner import MODELS

from praxis.adapter_process import GateWatch
from praxis.adapters import GitAdapters
from praxis.credit_tools import DEADLINE
from praxis.process import CommandFailed, GateCouldNotRun, GateNotStarted
from praxis.run import CommandAdapters


def test_red_gate_is_a_verdict_and_a_broken_gate_is_an_error(repository: Repository) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        f"import sys; print({red_document('FAILED tests/test_x.py::test_y')!r}); sys.exit(1)"]
    result = adapter.invoke("check", p)
    assert result["passed"] is False and result["head"] == p["head"]
    assert result["detail"].startswith("tests red | FAILED tests/test_x.py::test_y")
    could_not_run = json.dumps({"outcome": "could_not_run", "could_not_run": "tests", "reason": "exit 4",
                                "reason_code": "gate_step_failed"})
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        f"import sys; sys.stderr.write('image build failed'); print({could_not_run!r}); sys.exit(2)"]
    with pytest.raises(GateCouldNotRun) as broken:
        adapter.invoke("check", p)
    assert isinstance(broken.value, CommandFailed) and broken.value.returncode == 2
    assert broken.value.detail == "tests could not run: exit 4: image build failed"
    assert broken.value.reason_code == "gate_step_failed"


def gate_says(adapter: GitAdapters, stdout: str, status: int) -> list[str]:
    """`adapter`'s route gate made to print `stdout` and exit `status`, on stderr a banner."""
    argv = [sys.executable, "-c", f"import sys; sys.stderr.write('banner'); "
            f"sys.stdout.write({stdout!r}); sys.exit({status})"]
    adapter.config["routes"]["example/project"]["check"] = argv
    return argv


def test_exit_0_with_a_valid_green_document_is_the_only_green(repository: Repository) -> None:
    """Fail closed: green needs exit 0 AND a green document. Every other pairing of an exit status
    and a document is red (exit 1) or a gate that could not run, never green."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    red = red_document("FAILED t")
    could_not_run = json.dumps({"outcome": "could_not_run", "could_not_run": "tests", "reason": "r"})
    gate_says(adapter, GREEN_DOCUMENT, 0)
    assert adapter.invoke("check", p)["passed"] is True
    for stdout, status in [(GREEN_DOCUMENT, 1), (GREEN_DOCUMENT, 2), ("", 0), ("passed", 0), (red, 0),
                           (could_not_run, 0), (json.dumps({"outcome": "green", "steps": []}), 0)]:
        gate_says(adapter, stdout, status)
        try:
            result = adapter.invoke("check", p)
        except GateCouldNotRun:
            continue
        assert result["passed"] is False and status == 1, (stdout, status)


def test_verdict_missing_exit_0_with_no_document_could_not_run(repository: Repository) -> None:
    """A gate that exits 0 after a broken run wrote no document: it proved nothing, so it is not
    green but a gate that could not run, its reason code first (2026-12-17: exit status alone was
    trusted for green, and only red was ever read)."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    gate_says(adapter, "\n", 0)
    with pytest.raises(GateCouldNotRun) as broken:
        adapter.invoke("check", p)
    assert broken.value.returncode == 0 and broken.value.gate_refusal == "verdict_missing"
    assert broken.value.detail == "verdict_missing: exit 0 with no document on stdout"
    gate_says(adapter, "", 1)  # A red gate with no document stays red, its refusal recorded.
    result = adapter.invoke("check", p)
    assert result["passed"] is False and result["dropped"] == {"invalid_verdict": 1}
    assert result["gate_refusal"] == "verdict_missing"
    assert "gate verdict refused: verdict_missing: exit 1 with no document on stdout" in result["detail"]


def test_verdict_invalid_exit_0_with_a_broken_document_could_not_run(repository: Repository) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    gate_says(adapter, json.dumps({"outcome": "green", "steps": ["lint"], "ok": True}), 0)
    with pytest.raises(GateCouldNotRun) as broken:
        adapter.invoke("check", p)
    assert broken.value.detail == "verdict_invalid: green.ok: Extra inputs are not permitted"
    assert broken.value.gate_refusal == "verdict_invalid"
    gate_says(adapter, "FAILED t", 1)  # Prose is no document: red, its refusal recorded.
    result = adapter.invoke("check", p)
    assert result["passed"] is False and result["gate_refusal"] == "verdict_invalid"
    assert "gate verdict refused: verdict_invalid: Invalid JSON" in result["detail"]


def test_verdict_exit_mismatch_exit_0_with_a_red_document_could_not_run(repository: Repository) -> None:
    """The exit status and the document's `outcome` must agree: 0 green, 1 red, else could_not_run."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    gate_says(adapter, red_document("FAILED t"), 0)
    with pytest.raises(GateCouldNotRun) as broken:
        adapter.invoke("check", p)
    assert broken.value.detail == "verdict_exit_mismatch: exit 0 with a red document"
    gate_says(adapter, GREEN_DOCUMENT, 3)
    with pytest.raises(GateCouldNotRun) as broken:
        adapter.invoke("check", p)
    assert broken.value.detail == "verdict_exit_mismatch: exit 3 with a green document: banner"
    assert broken.value.gate_refusal == "verdict_exit_mismatch"
    gate_says(adapter, GREEN_DOCUMENT, 1)
    result = adapter.invoke("check", p)
    assert result["passed"] is False and result["gate_refusal"] == "verdict_exit_mismatch"
    gate_says(adapter, red_document("FAILED t"), 1)  # A proven red carries no refusal code.
    assert "gate_refusal" not in adapter.invoke("check", p)
    assert "gate verdict refused: verdict_exit_mismatch: exit 1 with a green document" in result["detail"]


def test_a_red_draft_gate_whose_document_was_refused_carries_its_code_as_a_field(
    repository: Repository,
) -> None:
    """The drafter's own gate run, red at exit 1 with no document: the draft is refused before push
    and its result carries the refusal as `gate_refusal`, the typed field its needs_fix entry
    records; a proven red document carries none."""
    adapter, _, _ = repository
    gate_says(adapter, "", 1)
    result = adapter.invoke("draft", payload())
    assert result["pushed"] is False and result["reason"].startswith("draft checks red: ")
    assert result["gate_refusal"] == "verdict_missing"
    adapter.config["routes"]["example/project"]["check"] = RED_GATE
    adapter.verdicts.clear()  # The same tree's run is reused within one adapter process.
    p = {**payload(), "claim": "test-claim-2"}
    result = adapter.invoke("draft", p)
    assert result["reason"].startswith("draft checks red: ") and "gate_refusal" not in result


def test_a_gate_refusal_code_survives_the_chain_error_summary() -> None:
    """The reason code leads the detail and a failure summary keeps a detail's tail, so the lead is
    bounded to fit: a long stderr is cut in the middle, never the code."""
    from praxis.brief import led
    from praxis.process import failure_summary
    summary = failure_summary(GateCouldNotRun("gate", 0, led("verdict_missing: exit 0", "x" * 5000)))
    assert summary.startswith("GateCouldNotRun: gate exited 0: verdict_missing: exit 0: ...xxx")


def test_a_gate_that_could_not_run_names_its_reason_in_the_chain_error() -> None:
    """2026-12-09: a chain error read only "CommandFailed: python exited 2", the gate's own reason
    cut off. A gate that could not run is the operator's command, not a model
    CLI: its stderr tail reaches the record through the adapter's failure summary, masked and bounded.
    Only Praxis's own GateCouldNotRun is forwarded; another module's class of that name is not."""
    from praxis.process import TAIL_CHARS, failure_summary
    summary = failure_summary(GateCouldNotRun(
        "python", 2, "x" * 2000 + " | token=abc123 | gate step tests could not run (exit 4)"))
    assert summary.startswith("GateCouldNotRun: python exited 2: ...")
    assert summary.endswith("token=[REDACTED] | gate step tests could not run (exit 4)")
    assert "abc123" not in summary and len(summary) <= len("GateCouldNotRun: python exited 2: ") + TAIL_CHARS

    impostor = type("GateCouldNotRun", (RuntimeError,), {})  # Another module's class of that name.
    assert failure_summary(impostor("adapter command failed: codex exited 2: provider text")) == (
        "unclassified child failure")


def test_check_carries_the_report_only_measures_and_a_broken_measure_is_never_a_verdict(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    assert adapter.invoke("check", p)["measures"] == {}
    script = "import json, sys; print(json.dumps({'lint': 2, 'base': sys.argv[1], 'repo': sys.argv[2]}))"
    adapter.config["measure_command"] = [sys.executable, "-c", script, "{base}", "{repo}"]
    assert adapter.invoke("check", p)["measures"] == {"lint": 2, "base": p["base"], "repo": p["repo"]}
    adapter.config["measure_command"] = [sys.executable, "-c", "import sys; sys.exit(3)"]
    result = adapter.invoke("check", p)
    assert result["passed"] is True and result["measures"] == {"error": "CommandFailed"}
    bin_dir = tmp_path / "release-bin"
    bin_dir.mkdir()
    ruff = bin_dir / "ruff"
    ruff.write_text("#!/bin/sh\nprintf '%s\\n' '{\"lint\": 2}'\n")
    ruff.chmod(0o755)
    with monkeypatch.context() as staged:
        staged.setattr(sys, "executable", str(bin_dir / "python"))
        adapter.config["measure_command"] = ["ruff"]
        assert adapter.measure(p, tmp_path) == {"lint": 2}
        ruff.unlink()
        assert adapter.measure(p, tmp_path) == {"error": "FileNotFoundError"}


@pytest.mark.parametrize("lane", ["codex", "claude-api", "chat"])
def test_draft_checks_red_never_push_whatever_the_drafter(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, lane: str
) -> None:
    """2026-12-08: four API drafts spent their credit and every one failed at the landing gate,
    because the drafter's checks were not the gate and its finish was taken on its word. The
    runner now runs the route's gate after every drafter, before any push; no family is exempt."""
    adapter, _, remote = repository
    adapter.config["routes"]["example/project"]["check"] = RED_GATE
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat", "family": "another"}
    p = payload()
    p.update(lane=lane, run_id="test-run")
    p["specification"]["complexity"] = "mid"
    # A tool-loop drafter that keeps finishing on red runs out of step time, red checks named.
    credit_model(adapter, monkeypatch, [WRITE] + [FINISH] * 5)
    calls = iter(range(100))

    class _Clock:
        @staticmethod
        def monotonic() -> float:
            return 0.0 if next(calls) < 6 else float("inf")

    monkeypatch.setattr("praxis.credit_tools.time", _Clock)
    pushed: list[tuple[str, ...]] = []
    original = adapter.git

    def fake_git(tree: Path, *args: str, raw: bool = False) -> str:
        if args[:1] == ("push",):
            pushed.append(args)
            return ""
        return original(tree, *args, raw=raw)

    monkeypatch.setattr(adapter, "git", fake_git)
    result = adapter.invoke("draft", p)
    assert pushed == [] and result["pushed"] is False and result["drafted"] is False
    named = "FAILED tests/test_x.py::test_y"
    if lane == "codex":
        assert result["reason"].startswith("draft checks red: ")
        assert named in result["reason"]
    else:
        assert re.match(re.escape(DEADLINE) + r" \(setup_s=\d+ .* backstop=\w+\) "
                        "with the landing gate red: ", result["reason"])
        assert named in result["reason"]
    assert git(remote, "branch", "--list", "praxis/*") == ""


def test_the_drafter_gets_the_red_gate_back_and_lands_its_fix(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, repo, _ = repository
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        "import sys; from pathlib import Path; text = Path('example.txt').read_text(); "
        f"print({red_document('FAILED tests/test_x.py::test_y')!r} if text != 'fixed' "
        f"else {GREEN_DOCUMENT!r}); sys.exit(text != 'fixed')"]
    fix: dict[str, Any] = {
        "stop_reason": "tool_use",
        "content": [{"type": "tool_use", "id": "f", "name": "write_file",
                     "input": {"path": "example.txt", "content": "fixed"}}],
    }
    seen: list[list[dict[str, Any]]] = []
    credit_model(adapter, monkeypatch, [WRITE, FINISH, fix, FINISH], seen)
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    p.update(adapter.invoke("draft", p))
    assert "FAILED tests/test_x.py::test_y" in seen[2][-1]["content"]
    assert git(repo, "show", p["head"] + ":example.txt") == "fixed"
    # One draft commit on its base, whatever the gate runs before it.
    assert git(repo, "rev-list", "--count", f"{p['base']}..{p['head']}") == "1"
    assert adapter.invoke("check", p)["passed"] is True


def test_the_drafter_check_and_the_landing_gate_run_one_command(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    adapter.config["routes"]["example/project"]["check"] = ["gate-tool", "--base", "{base}",
                                                            "--head", "{head}"]
    ran: list[list[str]] = []
    original = adapter.command

    def command(
        argv: list[str],
        cwd: Path,
        text: str = "",
        *,
        environment: dict[str, str] | None = None,
        timeout: float | None = None,
        deadline: float | None = None,
        raw: bool = False,
        watch: GateWatch | None = None,
    ) -> str:
        if argv[0] == "gate-tool":
            ran.append(argv)
            return GREEN_DOCUMENT
        return original(argv, cwd, text, environment=environment, timeout=timeout, deadline=deadline,
                        raw=raw, watch=watch)

    monkeypatch.setattr(adapter, "command", command)
    credit_model(adapter, monkeypatch, [WRITE, {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}, FINISH])
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    p.update(adapter.invoke("draft", p))
    adapter.invoke("check", p)
    # The tool's run and the runner's finish share one verdict for one draft commit; the check
    # step runs the same command on it again.
    assert ran == [["gate-tool", "--base", p["base"], "--head", p["head"]]] * 2


def test_the_landing_gate_did_not_finish_before_the_draft_step_deadline(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    original = adapter.command

    def command(
        argv: list[str],
        cwd: Path,
        text: str = "",
        *,
        environment: dict[str, str] | None = None,
        timeout: float | None = None,
        deadline: float | None = None,
        raw: bool = False,
        watch: GateWatch | None = None,
    ) -> str:
        if argv[0] == "gate-tool":
            raise subprocess.TimeoutExpired(argv, timeout if timeout is not None else adapter.timeout)
        return original(argv, cwd, text, environment=environment, timeout=timeout, deadline=deadline,
                        raw=raw, watch=watch)

    monkeypatch.setattr(adapter, "command", command)
    adapter.config["routes"]["example/project"]["check"] = ["gate-tool"]
    result = adapter.invoke("draft", payload())
    assert result["reason"] == ("draft checks red: the landing gate did not finish before the draft "
                                "step deadline") and result["pushed"] is False


def _gone(pid: int) -> bool:
    """The process has exited: no longer listed, or a zombie waiting for a reaper."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except (FileNotFoundError, ProcessLookupError):
        return True


def test_a_check_run_cannot_outlive_the_draft_deadline(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """2026-12-21: drafts ran 847 to 934 s against an 840 s deadline. Killing only the gate at the
    deadline left its test run, a captured grandchild, running on the host with no limit at all.
    The gate's whole process group now dies at the deadline."""
    from praxis.process import GATE_STARTED
    adapter, _, _ = repository
    StepClock(monkeypatch)
    marker = tmp_path / "grandchild.pid"
    # The gate's test run starts, then the draft deadline passes while it runs.
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c",
        f"import subprocess, sys; sys.stderr.write({GATE_STARTED!r} + '\\n'); sys.stderr.flush(); "
        "p = subprocess.Popen(['sleep', '60'], stdout=subprocess.PIPE, stderr=subprocess.PIPE); "
        f"open({str(marker)!r}, 'w').write(str(p.pid)); {passes(past_deadline(adapter.step_seconds))}"
        "p.communicate(timeout=600)"]
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    adapter.timeout = adapter.step_seconds  # Only the deadline cuts the gate, never its own limit.
    credit_model(adapter, monkeypatch, [WRITE, {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}, FINISH])
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    result = adapter.invoke("draft", p)
    assert result["reason"].startswith(DEADLINE + " (") and result["pushed"] is False
    pid = int(marker.read_text())
    settle = time.monotonic() + 5
    while not _gone(pid) and time.monotonic() < settle:
        time.sleep(0.05)
    alive = not _gone(pid)
    if alive:
        os.kill(pid, 9)
    assert not alive


def test_a_git_child_cannot_outlive_the_draft_deadline(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Git child (here a commit hook) had only its fixed `timeout_seconds`, never the time left to
    the draft deadline, so a draft could run past its step. It is now cut at the deadline, which
    ends the draft with the deadline reason, and the cut is logged with its seconds."""
    adapter, repo, _ = repository
    clock = StepClock(monkeypatch, running=True)
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nsleep 30\n")
    hook.chmod(0o755)
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    replies: list[dict[str, Any]] = [WRITE, {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}, FINISH]

    def model(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        if len(replies) == 2:  # The draft has 2.4 s left when it runs its checks, which commit first.
            clock.skip(adapter.deadline - clock.monotonic() - 2.4)
        return replies.pop(0)

    stub_client(adapter, monkeypatch, model)
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    started = time.monotonic()
    result = adapter.invoke("draft", p)
    assert time.monotonic() - started < 10
    assert result["reason"].startswith(DEADLINE + " (") and result["pushed"] is False
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    cut = [line for line in lines if line["step"] == "draft child git commit"]
    assert len(cut) == 1 and cut[0]["run_id"] == "test-run" and cut[0]["source"] == "praxis-draft"
    assert re.fullmatch(r"timeout [12]\.[0-9]s", cut[0]["outcome"])


def test_each_check_run_of_a_draft_is_logged_with_its_seconds_and_outcome(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run record could not say which step spent a draft's time. Every landing gate run of a
    draft is one structured line; a millisecond Git read is none."""
    adapter, _, _ = repository
    credit_model(adapter, monkeypatch, [WRITE, {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}, FINISH])
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    assert "head" in adapter.invoke("draft", p)
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    children = [line for line in lines if line["step"].startswith("draft child ")]
    assert [line["step"] for line in children] == ["draft child landing gate"]
    assert re.fullmatch(r"ok [0-9]+\.[0-9]s", children[0]["outcome"])


def test_a_grandchild_does_not_outlive_a_clean_return(repository: Repository, tmp_path: Path) -> None:
    """Each child leads its own process group, out of reach of the runner's kill of the adapter's
    group. A background process a child leaves behind is killed when the call returns."""
    adapter, _, _ = repository
    marker = tmp_path / "background.pid"
    adapter.command([sys.executable, "-c",
                     "import subprocess; p = subprocess.Popen(['sleep', '60'], stdout=subprocess.DEVNULL, "
                     f"stderr=subprocess.DEVNULL); open({str(marker)!r}, 'w').write(str(p.pid))"], tmp_path)
    pid = int(marker.read_text())
    settle = time.monotonic() + 5
    while not _gone(pid) and time.monotonic() < settle:
        time.sleep(0.05)
    alive = not _gone(pid)
    if alive:
        os.kill(pid, 9)
    assert not alive


def test_check_children_are_cut_at_the_step_end(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check step set no cutoff, so its children (here the authority check) kept their own
    fixed limit past the runner's kill. Every step's children are now cut before its end."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    adapter.config["policy_command"] = [sys.executable, "-c", "import time; time.sleep(30)"]
    adapter.step_end = time.time() + 2
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        adapter.invoke("check", p)
    assert time.monotonic() - started < 5


def test_the_adapter_cuts_its_children_before_the_runner_kills_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The adapter's cutoff came from its own step start plus `step_seconds`, which always fell after
    the runner's kill at its launch plus `command_timeout_seconds`, so a push, commit or gate still
    running was orphaned by that kill. The runner now hands the adapter its end."""
    from praxis.process import STEP_END
    seen = tmp_path / "end"
    probe = [sys.executable, "-c",
             f"import os; open({str(seen)!r}, 'w').write(os.environ[{STEP_END!r}]); print('{{}}')"]
    runner_side = CommandAdapters({step: probe for step in ("budget", "draft", "review", "check", "land")},
                                  timeout_seconds=900)
    launched = time.time()
    runner_side.command("draft", {})
    end = float(seen.read_text())
    assert launched < end <= time.time() + 900  # No later than the runner's own kill.
    adapter = GitAdapters({"timeout_seconds": 900, "step_seconds": 3600, "models": MODELS})
    adapter.step_end = end
    def budget(_models: list[str]) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(adapter, "budget", budget)
    adapter.invoke("budget", {"lane": "codex"})
    assert adapter.cutoff < time.monotonic() + (end - time.time())


def test_a_logged_git_child_names_only_its_subcommand() -> None:
    """The log line's Git parser skipped only --git-dir and --work-tree, so a `-c` value or a `-C`
    path could be logged as the command's name. Only a subcommand-shaped word is ever logged."""
    from praxis.adapter_process import child_name
    assert child_name(["git", "-C", "/srv/x", "-c", "a.b=c", "--git-dir", "/g", "commit", "-m", "m"],
                      gate=False) == "git commit"
    assert child_name(["git", "-c", "core.hooksPath=/srv/hooks"], gate=False) == "git"
    assert child_name(["git", "/srv/not-a-subcommand"], gate=False) == "git"
    assert child_name(["/usr/bin/python3", "/srv/tool"], gate=True) == "landing gate"


def test_a_gate_permit_wait_is_logged_and_bounded_by_the_cutoff(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A gate's wait for a host permit was invisible: a doc-only draft could spend its step queued
    and the run record could not say so. The wait is its own line, and it ends at the cutoff."""
    adapter, _, _ = repository
    clock = StepClock(monkeypatch)
    adapter.config["routes"]["example/project"]["check"] = gate_script(1.2)
    credit_model(adapter, monkeypatch, [WRITE, FINISH])
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    assert "head" in adapter.invoke("draft", p)
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    waits = [line["outcome"] for line in lines if line["step"] == "draft child landing gate permit wait"]
    assert waits == ["ok 1.2s"]
    adapter.cutoff = clock.monotonic() + 0.5
    adapter.deadline = float("inf")
    with pytest.raises(GateNotStarted):
        adapter.command(gate_script(30.0, start=False), Path.cwd(), timeout=60, deadline=float("inf"))


def test_a_step_end_in_the_environment_reaches_only_the_adapter_its_runner_started(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A PRAXIS_STEP_END inherited from a parent process must not cut an unrelated adapter's
    children: only the adapter entry point reads it, and it takes it out of its environment."""
    from praxis.process import STEP_END
    adapter, _, _ = repository
    monkeypatch.setenv(STEP_END, str(time.time() - 3600))
    p = payload()
    assert "head" in adapter.invoke("draft", p)
    seen = tmp_path / "env"
    adapter.command([sys.executable, "-c",
                     f"import os; open({str(seen)!r}, 'w').write(repr(os.environ.get({STEP_END!r})))"],
                    tmp_path)
    assert seen.read_text() == "None"


def test_a_short_step_keeps_usable_time_for_its_children(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A 5-second step (a supported configuration) equalled the 5-second teardown reserve, so its
    cutoff was its start and every child timed out unstarted after 0 seconds. A reserve is now at
    most its share of the step, so a short step's children keep most of its time."""
    adapter, _, _ = repository
    clock = StepClock(monkeypatch)
    adapter.step_seconds = 5

    def budget(_models: list[str]) -> dict[str, Any]:
        return {"left": adapter.cutoff - clock.monotonic(), "draft": adapter.deadline - clock.monotonic(),
                "ran": adapter.command([sys.executable, "-c", "import time; time.sleep(1); print('ok')"],
                                       tmp_path)}

    monkeypatch.setattr(adapter, "budget", budget)
    answer = adapter.invoke("budget", {"lane": "codex"})
    assert answer["ran"] == "ok" and answer["left"] > 4.5 and answer["draft"] > 3.5


def gate_script(queue: float, run: float = 0.0, *, start: bool = True, ends: bool = True,
                linger: float = 0.0, document: str = GREEN_DOCUMENT, code: int = 0) -> list[str]:
    """A route check that queues `queue` seconds for its host permit, says it started, runs `run`
    seconds, then prints `document` and exits `code`, its seconds passing on the test's `StepClock`.
    One that never starts queues, and one that never `ends` runs, until it is killed. It stays
    `linger` real seconds before it answers, so a step that would cut it by then sees its clock."""
    from praxis.process import GATE_STARTED
    script = "import sys, time; " + passes(queue)
    if not start:
        return [sys.executable, "-c", script + UNTIL_KILLED]
    script += f"sys.stderr.write({GATE_STARTED!r} + '\\n'); sys.stderr.flush(); " + passes(run)
    return [sys.executable, "-c", script + (f"time.sleep({linger}); print({document!r}); sys.exit({code})"
                                            if ends else UNTIL_KILLED)]


def test_a_gate_queued_for_a_host_permit_is_not_charged_its_own_limit_for_the_wait(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2026-12-11: with host-wide gate permits live, a gate queued for a permit was charged the
    wait against its own limit, so gates timed out on time they never ran. The limit now runs
    from the gate's start line: 15 s queued plus 10 s running passes its 20 s limit."""
    adapter, _, _ = repository
    StepClock(monkeypatch)
    p = payload()
    p.update(adapter.invoke("draft", p))
    adapter.config["routes"]["example/project"]["check"] = gate_script(15.0, 10.0, linger=1.0)
    assert adapter.timeout == 20
    assert adapter.invoke("check", p)["passed"] is True


def test_a_started_gate_still_times_out_on_its_own_limit(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    StepClock(monkeypatch)
    p = payload()
    p.update(adapter.invoke("draft", p))
    gate = gate_script(0.0, 30.0, ends=False)
    adapter.config["routes"]["example/project"]["check"] = gate
    assert adapter.timeout == 20
    with pytest.raises(subprocess.TimeoutExpired) as cut:
        adapter.invoke("check", p)
    assert cut.value.cmd == gate  # The gate's own limit, not one of the step's other children.


def test_a_gate_that_never_started_by_the_step_deadline_is_not_a_gate_timeout(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Queued past the step's deadline, the gate judged nothing: GateNotStarted, never the gate's
    own timeout and never a chain error. The step's deadline still bounds the whole run: the gate
    queues on until it is killed."""
    adapter, _, _ = repository
    StepClock(monkeypatch)
    p = payload()
    p.update(adapter.invoke("draft", p))
    adapter.config["routes"]["example/project"]["check"] = gate_script(
        past_deadline(adapter.step_seconds), start=False)
    result = adapter.invoke("check", p)
    assert result["passed"] is False
    assert result["detail"] == "the landing gate did not start before the step deadline"
    fresh = GitAdapters(adapter.config)  # One process per step: no verdict carried from the draft above.
    result = fresh.invoke("draft", {**payload(), "claim": "queued-claim"})
    # A draft whose gate never started stops gate busy, uncounted (`credit_tools.GateBusy`).
    assert result["unclaim"] is True and result["gate_busy"] is True
    assert result["reason"].startswith("gate busy: permit wait expired after ")


def test_a_host_that_gave_up_queueing_is_a_gate_not_started_not_a_chain_error(
    repository: Repository,
) -> None:
    """The host's own permit wait ran out (exit 75, GATE_NOT_STARTED): the gate never started, so
    the check is not passed and names why, never a GateCouldNotRun chain error."""
    from praxis.process import GATE_NOT_STARTED
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    body = json.dumps({"outcome": "could_not_run", "could_not_run": "gate permit",
                       "reason": "waited 420s", "reason_code": "gate_permit_wait_expired"})
    gate_says(adapter, body, GATE_NOT_STARTED)
    result = adapter.invoke("check", p)
    assert result["passed"] is False
    assert result["detail"] == "the landing gate did not start: waited 420s: banner"
    assert result["gate_reason_code"] == "gate_permit_wait_expired"
    fresh = GitAdapters(adapter.config)
    draft = fresh.invoke("draft", {**payload(), "claim": "queued-claim"})
    assert draft["drafted"] is False and draft["gate_busy"] is True and draft["unclaim"] is True


def test_a_draft_deadline_reason_names_model_gate_wait_and_gate_run_seconds(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """2026-12-24: four chat drafts ran the whole 2100 s step and ended "draft step deadline
    reached", the red gate cut from the stored reason and no inner times in the journal; the model's
    recorded time was a fraction of the step, so nobody could say where the rest went. The reason and
    the step's one `draft_step` line now account for the whole step (setup, model and its calls, the
    gate's count, permit wait and run, other tools, compaction, closing), the parts summing to the
    wall time within 1 s, the reason keeps its red/green suffix, and the ledger still counts it a
    draft failure. The gate's run is split by the phases its document reports (`records.GatePhases`)."""
    from praxis.reasons import code
    adapter, _, _ = repository
    clock = StepClock(monkeypatch)
    document = {**json.loads(red_document("FAILED tests/test_x.py::test_y")),
                "phases": {"install_s": 6.4, "ruff_s": 1.2, "pytest_s": 3.0}}
    adapter.config["routes"]["example/project"]["check"] = gate_script(
        10.0, document=json.dumps(document), code=1)
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    # A 39.2-second draft after its closing reserve: write (10 s), finish (10 s), the gate (10 s
    # queued, then red), and a last finish whose answer comes back past the deadline.
    adapter.step_seconds = 49
    turns = iter([WRITE])

    def model(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        clock.skip(10.0)
        return next(turns, FINISH)

    stub_client(adapter, monkeypatch, model)
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    result = adapter.invoke("draft", p)
    found = re.fullmatch(re.escape(DEADLINE) + r" \((.*)\) with the landing gate red: tests red \| "
                         r"FAILED tests/test_x\.py::test_y.*", result["reason"])
    assert found is not None and result["pushed"] is False, result["reason"]
    figures = {k: int(v) for k, v in (pair.split("=") for pair in found[1].split()) if k != "backstop"}
    assert {k: figures[k] for k in ("model_s", "n_calls", "checks_n", "checks_wait_s")} == {
        "model_s": 30, "n_calls": 3, "checks_n": 1, "checks_wait_s": 10}
    # The unaccounted remainder is the wall time less every part, before whole-second rounding.
    assert abs(figures["unaccounted_s"]) <= 1 and figures["wall_s"] >= 40
    assert code("draft refused before push: " + result["reason"]) == "draft_failed"
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    [step] = [line for line in lines if line["step"] == "draft_step"]
    assert step["run_id"] == "test-run" and step["source"] == "praxis-draft"
    logged = dict(pair.split("=", 1) for pair in shlex.split(step["outcome"]))
    assert logged["checks_n"] == "1" and abs(float(logged["unaccounted_s"])) <= 1
    assert {k: logged[k] for k in logged if k.startswith("checks_") and k[7:-2] in (
        "install", "ruff", "basedpyright", "pytest")} == {
        "checks_install_s": "6", "checks_ruff_s": "1", "checks_basedpyright_s": "0", "checks_pytest_s": "3"}


def test_time_waiting_for_the_gate_permit_does_not_count_against_the_draft_deadline(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gate queued for its host's permit spent the drafter's clock: a draft whose gate waited past
    the step's deadline ended there, never judged. The runner's kill waits the step's grace
    (`process.STEP_GRACE`), and the wait is granted back, so the same draft lands green."""
    adapter, _, _ = repository
    StepClock(monkeypatch)
    adapter.config["routes"]["example/project"]["check"] = gate_script(26.0)
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    adapter.step_seconds, adapter.step_grace = 30, 50  # A 24-second draft; the gate queues 26 s.
    credit_model(adapter, monkeypatch, [WRITE, {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}, FINISH])
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    result = adapter.invoke("draft", p)
    assert "reason" not in result and result["head"], result


def test_the_draft_grace_never_outlives_the_lease_or_the_longest_step() -> None:
    """The grace the runner gives a draft step is the gate's permit wait, cut to what the fixed lease
    holds over its four command timeouts and to the longest step: a claim never outlives its lease."""
    from praxis.run import draft_grace
    native = {"native": {"gate_permit_wait_seconds": 600}}
    assert draft_grace(native, 2100, 4 * 2100 + 60 + 100) == 100
    assert draft_grace(native, 900, 4 * 3600) == 600
    assert draft_grace(native, 3300, 4 * 3600) == 300
    assert draft_grace(native, 2100, 4 * 2100 + 60) == 0
    assert draft_grace({}, 900, 4 * 3600) == 0


def test_a_draft_whose_gate_permit_wait_expired_stops_gate_busy_and_its_next_claim_resumes_the_work(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2026-12-24: a draft's run_checks waited out the host's 600 s permit wait, and the model then
    asked again, burning another wait. A gate that never started now ends the step at once, gate
    busy and uncounted, the work kept under the item's local ref (never pushed); the next claim of
    the item resumes it, told so, instead of starting over."""
    from praxis.process import GATE_NOT_STARTED
    adapter, repo, _ = repository
    body = json.dumps({"outcome": "could_not_run", "could_not_run": "gate permit",
                       "reason": "waited 600s", "reason_code": "gate_permit_wait_expired"})
    gate_says(adapter, body, GATE_NOT_STARTED)
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    check: dict[str, Any] = {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}
    credit_model(adapter, monkeypatch, [WRITE, check, check])
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    result = adapter.invoke("draft", p)
    assert result["unclaim"] is True and result["gate_busy"] is True and result["pushed"] is False
    assert re.match(r"gate busy: permit wait expired after \d+s \(setup_s=.* checks_n=1 ", result["reason"])
    kept = git(repo, "rev-parse", "refs/praxis/kept/example/project/1")
    assert git(repo, "show", kept + ":example.txt") == "credit change"
    adapter.invoke("release", p)
    gate_says(adapter, GREEN_DOCUMENT, 0)
    fresh = GitAdapters(adapter.config)  # One process per step: no verdict carried over.
    fresh.models = adapter.models
    seen: list[list[dict[str, Any]]] = []
    credit_model(fresh, monkeypatch, [FINISH], seen)
    resumed = fresh.invoke("draft", {**p, "claim": "next-claim", "run_id": "next-run"})
    assert "reason" not in resumed and git(repo, "show", resumed["head"] + ":example.txt") == "credit change"
    assert "kept because the landing gate was busy" in seen[0][0]["content"]
    with pytest.raises(subprocess.CalledProcessError):
        git(repo, "rev-parse", "--verify", "refs/praxis/kept/example/project/1")


def test_a_runaway_draft_stops_at_the_call_backstop_and_says_so(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """2026-12-24: one chat draft made 572 calls in 34 minutes, about 25 output tokens each, and never
    finished; landed drafts used at most 103. The step stops at its configured call backstop with a
    reason that names it, and its timing line records the hit."""
    adapter, _, _ = repository
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    adapter.config["draft_call_backstop"] = 3
    reads = iter(range(10))

    def model(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        n = next(reads)
        return {"stop_reason": "tool_use", "content": [{
            "type": "tool_use", "id": f"r{n}", "name": "edit_file",
            "input": {"path": "example.txt", "old": "x" * (n + 1), "new": "y"}}]}

    stub_client(adapter, monkeypatch, model)
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    result = adapter.invoke("draft", p)
    assert result["reason"] == "draft call backstop reached: 3 model calls without a finish"
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    [step] = [line for line in lines if line["step"] == "draft_step"]
    assert "n_calls=3 " in step["outcome"] and " backstop=calls " in step["outcome"]


def test_a_draft_repeating_itself_is_refused_at_the_fifth_identical_call(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same tool call with the same arguments five times in a row, none with any effect, never
    converges: the step ends with "draft repeating itself", naming the tool, at the fifth."""
    adapter, _, _ = repository
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    read = {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "r", "name": "read_file",
                                                     "input": {"path": "example.txt"}}]}
    credit_model(adapter, monkeypatch, [read] * 6)
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    result = adapter.invoke("draft", p)
    assert result["reason"] == ("draft repeating itself: read_file called 5 times in a row with the "
                                "same arguments and no effect")


def test_five_identical_mutations_that_each_changed_their_file_are_progress_not_repetition(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex on PR 234: identical arguments prove no lack of progress. An edit that inserts text
    changes its file every time; only a call with no effect (its file's bytes unchanged) repeats."""
    adapter, _, remote = repository
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    grow = {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "e", "name": "edit_file",
                                                     "input": {"path": "example.txt", "old": "before",
                                                               "new": "+before"}}]}
    credit_model(adapter, monkeypatch, [grow] * 5 + [FINISH])
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    result = adapter.invoke("draft", p)
    assert "reason" not in result, result
    assert git(remote, "show", result["head"] + ":example.txt") == "+++++before"


def test_a_cli_draft_whose_final_landing_check_found_every_permit_busy_stops_gate_busy(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex on PR 234: a CLI session that left less time than it took reaches the final landing
    check without a send back; a gate that never started there escaped the gate-busy handler as a
    chain error and lost the worktree. Every path that runs the gate stops gate busy, work kept."""
    from praxis.process import GATE_NOT_STARTED
    adapter, repo, _ = repository
    clock = StepClock(monkeypatch)
    adapter.models["codex"] = {**adapter.models["codex"], "draft_argv": drafting(
        "from pathlib import Path; Path('example.txt').write_text('after\\n')")}
    adapter.step_seconds = 30  # A 24-second draft: the 14-second session leaves less than it took.
    session = adapter.native_call

    def native_call(name: str, tree: Path, prompt: str, call: dict[str, Any], step: str,
                    timeout: float | None = None) -> tuple[str, dict[str, Any]]:
        answered = session(name, tree, prompt, call, step, timeout)
        clock.skip(14.0)
        return answered

    monkeypatch.setattr(adapter, "native_call", native_call)
    gate_says(adapter, json.dumps({"outcome": "could_not_run", "could_not_run": "gate permit",
                                   "reason": "waited 420s", "reason_code": "gate_permit_wait_expired"}),
              GATE_NOT_STARTED)
    result = adapter.invoke("draft", payload())
    assert result["unclaim"] is True and result["gate_busy"] is True and result["pushed"] is False, result
    assert "checks_n=1 " in result["reason"]
    kept = git(repo, "rev-parse", "refs/praxis/kept/example/project/1")
    assert git(repo, "show", kept + ":example.txt") == "after"


def test_a_kept_draft_survives_a_resumed_claim_refused_for_credit(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex on PR 234: resuming took the only kept ref before its successor was safe, so a resumed
    claim whose first request was refused for credit unclaimed, its release deleted the new branch,
    and the draft was lost. The ref stays until the resumed draft is pushed."""
    from praxis.credit import CreditClosed
    from praxis.process import GATE_NOT_STARTED
    adapter, repo, _ = repository
    gate_says(adapter, json.dumps({"outcome": "could_not_run", "could_not_run": "gate permit",
                                   "reason": "waited 600s", "reason_code": "gate_permit_wait_expired"}),
              GATE_NOT_STARTED)
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    credit_model(adapter, monkeypatch, [WRITE, {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}])
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    assert adapter.invoke("draft", p)["gate_busy"] is True
    adapter.invoke("release", p)
    kept = git(repo, "rev-parse", "refs/praxis/kept/example/project/1")

    def closed(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        raise CreditClosed("HTTP 502: credit proxy refused admission; no upstream request sent")

    refused = GitAdapters(adapter.config)
    refused.models = adapter.models
    stub_client(refused, monkeypatch, closed)
    second = {**p, "claim": "second-claim", "run_id": "second-run"}
    assert refused.invoke("draft", second)["unclaim"] is True
    refused.invoke("release", second)
    assert git(repo, "rev-parse", "refs/praxis/kept/example/project/1") == kept
    gate_says(adapter, GREEN_DOCUMENT, 0)
    landed = GitAdapters(adapter.config)
    landed.models = adapter.models
    credit_model(landed, monkeypatch, [FINISH])
    third = landed.invoke("draft", {**p, "claim": "third-claim", "run_id": "third-run"})
    assert "reason" not in third and git(repo, "show", third["head"] + ":example.txt") == "credit change"
    with pytest.raises(subprocess.CalledProcessError):
        git(repo, "rev-parse", "--verify", "refs/praxis/kept/example/project/1")


def test_a_kept_draft_is_carried_onto_a_base_that_moved_while_the_gate_was_busy(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex on PR 234: an unrelated commit on the target branch during the pause after a busy gate
    made the next claim drop the only kept draft, and a credit refusal then lost the work. The kept
    draft survives the refusal and is carried onto the moved base when the item resumes."""
    from praxis.credit import CreditClosed
    from praxis.process import GATE_NOT_STARTED
    adapter, repo, remote = repository
    gate_says(adapter, json.dumps({"outcome": "could_not_run", "could_not_run": "gate permit",
                                   "reason": "waited 600s", "reason_code": "gate_permit_wait_expired"}),
              GATE_NOT_STARTED)
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    credit_model(adapter, monkeypatch, [WRITE, {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}])
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    assert adapter.invoke("draft", p)["gate_busy"] is True
    adapter.invoke("release", p)
    kept = git(repo, "rev-parse", "refs/praxis/kept/example/project/1")
    git(repo, "checkout", "-q", "-b", "elsewhere", "origin/stage")
    (repo / "other.txt").write_text("unrelated\n")
    git(repo, "add", "other.txt")
    git(repo, "commit", "-q", "-m", "unrelated")
    git(repo, "push", "-q", "origin", "HEAD:stage")
    moved = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "--detach")

    def closed(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        raise CreditClosed("HTTP 502: credit proxy refused admission; no upstream request sent")

    refused = GitAdapters(adapter.config)
    refused.models = adapter.models
    stub_client(refused, monkeypatch, closed)
    second = {**p, "claim": "second-claim", "run_id": "second-run"}
    assert refused.invoke("draft", second)["unclaim"] is True
    refused.invoke("release", second)
    assert git(repo, "rev-parse", "refs/praxis/kept/example/project/1") == kept
    gate_says(adapter, GREEN_DOCUMENT, 0)
    landed = GitAdapters(adapter.config)
    landed.models = adapter.models
    seen: list[list[dict[str, Any]]] = []
    credit_model(landed, monkeypatch, [FINISH], seen)
    third = landed.invoke("draft", {**p, "claim": "third-claim", "run_id": "third-run"})
    assert "reason" not in third, third
    assert "kept because the landing gate was busy" in seen[0][0]["content"]
    assert git(remote, "rev-parse", third["head"] + "^") == moved
    assert git(remote, "show", third["head"] + ":example.txt") == "credit change"
    assert git(remote, "show", third["head"] + ":other.txt") == "unrelated"
    with pytest.raises(subprocess.CalledProcessError):
        git(repo, "rev-parse", "--verify", "refs/praxis/kept/example/project/1")


def _phased_gate(document: str | None, *, ended: tuple[tuple[str, float], ...], running: str = "",
                 runs: float = 0.0, said: str = "", given: Path | None = None) -> list[str]:
    """A landing gate that starts, says each of its `ended` phases started and ended after its
    seconds (`process.GATE_PHASE`), then `said`, and answers `document` green; or, given a phase
    `running`, starts it, runs `runs` seconds on the test's `StepClock`, then on until it is
    killed. With `given`, it first appends the run id it was given (`process.GATE_RUN_ID`) to that
    file, one per line."""
    from praxis.process import GATE_RUN_ID, GATE_STARTED, phase_line
    lines = [GATE_STARTED, *(line for name, seconds in ended
                             for line in (phase_line(name), phase_line(name, seconds)))]
    lines += [phase_line(running)] if running else []
    tail = passes(runs) + UNTIL_KILLED if running else f"print({document!r})"
    record = (f"open({str(given)!r}, 'a').write(os.environ[{GATE_RUN_ID!r}] + chr(10)); "
              if given else "")
    return [sys.executable, "-c",
            f"import os, sys, time; {record}sys.stderr.write({chr(10).join(lines) + chr(10) + said!r}); "
            f"sys.stderr.flush(); {tail}"]


def test_a_draft_gate_run_line_reaches_the_host_log(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """2026-12-24: a green draft gate wrote its `gate_run` line to the adapter's stderr pipe, and the
    adapter kept only its stdout, so the line never reached the host's journal. The adapter passes
    the gate's own line on, once, to its stderr, where the runner forwards a structured line
    (`run.forward_lines`); the gate's progress lines stay out of it."""
    from praxis.run import LOG_KEYS
    adapter, _, _ = repository
    ran = json.dumps({"run_id": "gate-run-1", "step": "gate_run", "source": "praxis-gate",
                      "outcome": "outcome=green install_s=2.0 ruff_s=- basedpyright_s=- pytest_s=1.0"})
    document = json.dumps({**json.loads(GREEN_DOCUMENT), "phases": {"install_s": 2.0, "pytest_s": 1.0}})
    adapter.config["routes"]["example/project"]["check"] = _phased_gate(
        document, ended=(("install", 2.0), ("pytest", 1.0)), said=ran + "\n")
    credit_model(adapter, monkeypatch, [WRITE, FINISH])
    p = payload()
    p.update(lane="claude-api", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    assert "head" in adapter.invoke("draft", p)
    err = capsys.readouterr().err
    lines = [json.loads(line) for line in err.splitlines() if line.startswith("{")]
    [line] = [line for line in lines if line["step"] == "gate_run"]
    assert line == json.loads(ran) and frozenset(line) == LOG_KEYS
    assert "praxis-gate: phase" not in err


def test_a_gate_killed_at_the_deadline_keeps_its_finished_phases(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """2026-12-24: a gate still in a check at the draft deadline was killed before it wrote its
    document or its `gate_run` line, so the draft reported gate time with zero phase seconds. The
    phases it ended still count, the one it was in counts for the seconds it ran, and one `gate_run`
    line (outcome `timeout`) names that phase, under the gate run's own id, never the draft's."""
    adapter, _, _ = repository
    StepClock(monkeypatch)
    given = Path(adapter.config["gate_runs_spool"]).parent / "given-ids"
    # The draft deadline passes in the gate's pytest phase, which kills it there.
    adapter.config["routes"]["example/project"]["check"] = _phased_gate(
        None, ended=(("install", 2.4),), running="pytest", runs=past_deadline(adapter.step_seconds),
        given=given)
    adapter.models["chat"] = {**adapter.models["claude-api"], "transport": "chat"}
    adapter.timeout = adapter.step_seconds  # Only the deadline cuts the gate, never its own limit.
    credit_model(adapter, monkeypatch, [WRITE, {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}, FINISH])
    p = payload()
    p.update(lane="chat", run_id="test-run")
    p["specification"]["complexity"] = "mid"
    result = adapter.invoke("draft", p)
    assert result["pushed"] is False, result
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    [ran] = [line for line in lines if line["step"] == "gate_run"]
    [gate_run_id] = given.read_text().split()
    assert (ran["run_id"], ran["source"]) == (gate_run_id, "praxis-gate")
    row = json.loads((Path(adapter.config["gate_runs_spool"]) / f"{gate_run_id}.json").read_text())
    assert (row["run_id"], row["verdict"]) == (gate_run_id, "no-verdict")
    gate = dict(pair.split("=") for pair in ran["outcome"].split())
    assert (gate["outcome"], gate["timed_out"], gate["install_s"], gate["ruff_s"]) == (
        "timeout", "pytest", "2.4", "-")
    assert float(gate["pytest_s"]) > 0.5
    [step] = [line for line in lines if line["step"] == "draft_step"]
    logged = dict(pair.split("=", 1) for pair in shlex.split(step["outcome"]))
    assert logged["checks_install_s"] == "2" and int(logged["checks_pytest_s"]) >= 1


def test_a_draft_step_sums_each_phase_over_its_gate_runs() -> None:
    """Two gate runs in one draft step (two distinct trees): its `draft_step` line shows each
    phase's seconds summed over both, never only the last run's."""
    from praxis.credit_tools import StepTimes
    from praxis.records import GatePhases
    times = StepTimes()
    times.phased(GatePhases(install_s=1.4, pytest_s=2.0))
    times.phased(GatePhases(install_s=1.4, ruff_s=0.6))
    logged = dict(pair.split("=") for pair in times.fields().split())
    assert {k: logged[f"checks_{k}_s"] for k in ("install", "ruff", "basedpyright", "pytest")} == {
        "install": "3", "ruff": "1", "basedpyright": "0", "pytest": "2"}


def test_a_gate_killed_at_the_deadline_leaves_its_own_gate_run_record(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """2026-12-24: a gate killed mid-pytest was logged under the draft step's id, before it had a
    gate-run id or a `test_gate_runs` row, so its line joined no record, and two such gates in one
    step shared one id. Each gate run gets its own id before it starts (`process.GATE_RUN_ID`); a
    killed one leaves its `gate_run` line and its row (no-verdict, its phases so far) under that id;
    a review's reproduction, which spools no row (`gate.judge`), leaves only its line."""
    from praxis import sandbox
    adapter, checkout, _ = repository
    StepClock(monkeypatch)
    spool = Path(adapter.config["gate_runs_spool"])
    given = spool.parent / "given-ids"
    # Each gate runs 1.5 s into its pytest phase, past its 1 s limit, which kills it there.
    route = {"check": _phased_gate(None, ended=(("install", 2.4),), running="pytest", runs=1.5,
                                   given=given)}
    adapter.timeout = 1
    base = "1" * 40
    for reproduce in ((), (), ("tests/test_x.py::test_y",)):
        with pytest.raises(subprocess.TimeoutExpired):
            adapter.gate("example/project", route, base, "0" * 40, checkout, reproduce=reproduce)
    ids = given.read_text().split()
    assert len(set(ids)) == 3
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    assert [line["run_id"] for line in lines if line["step"] == "gate_run"] == ids
    rows = {path.stem: sandbox.RunRecord.model_validate_json(path.read_text())
            for path in spool.glob("*.json")}
    assert sorted(rows) == sorted(ids[:2])
    for run_id in ids[:2]:
        row = rows[run_id]
        assert (row.verdict, row.commit_sha, row.base_sha, row.repo) == (
            "no-verdict", "0" * 40, base, "project")
        assert row.queue_seconds is not None and row.seconds >= row.queue_seconds + 0.9
        fields = dict(pair.split("=") for pair in row.harness.split(": ", 1)[1].split())
        assert (fields["outcome"], fields["timed_out"], fields["install_s"]) == ("timeout", "pytest", "2.4")
        assert float(fields["pytest_s"]) > 0.5


def test_a_killed_gates_row_never_replaces_the_row_the_gate_wrote_first(tmp_path: Path) -> None:
    """A gate killed just after it spooled its own row: the step's stand-in row for the same run id
    is refused, so the gate's own outcome stands, as the store keeps the first row of a run id."""
    from praxis import gate, sandbox
    def row(outcome: str) -> sandbox.RunRecord:
        return gate.run_record({"outcome": outcome, "steps": ["tests"], "properties": {},
                                "could_not_run": "deadline", "reason": "outcome=timeout"},
                               repo="example/app", head="0" * 40, base="1" * 40, seconds=3.0,
                               queue_seconds=0.0, placement="box", run_id="the-run")
    path = sandbox.spool(row("green"), tmp_path)
    with pytest.raises(FileExistsError):
        sandbox.spool(row("could_not_run"), tmp_path)
    assert json.loads(path.read_text())["verdict"] == "green"
    assert [p.name for p in tmp_path.iterdir()] == ["the-run.json"]


def test_a_gate_killed_after_its_own_gate_run_line_gets_no_second_outcome(
    repository: Repository, capsys: pytest.CaptureFixture[str]
) -> None:
    """A gate writes its row, then its `gate_run` line, then exits: a deadline in that gap left the
    run with its own outcome and a stand-in `timeout` line under the same id. Once the gate's line is
    passed on, the kill adds its phases to the step and nothing else: one run, one outcome."""
    adapter, _, _ = repository
    spool = Path(adapter.config["gate_runs_spool"])
    watch = GateWatch()
    own = json.dumps({"run_id": watch.run_id, "step": "gate_run", "source": "praxis-gate",
                      "outcome": "outcome=green run_s=2.0"})
    assert watch.seen(b"praxis-gate: phase pytest started")
    other = json.dumps({"run_id": "another-run", "step": "gate_run", "source": "praxis-gate",
                        "outcome": "outcome=red"})
    assert watch.seen(other.encode()) and not watch.reported  # Only its own run's line counts.
    assert watch.seen(own.encode())
    adapter.killed_gate(watch, "example/project", "0" * 40, "1" * 40, spooled=True)
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    assert [line["outcome"] for line in lines if line["step"] == "gate_run"] == [
        "outcome=red", "outcome=green run_s=2.0"]
    assert not list(spool.glob("*.json"))
    assert adapter.times.fields()  # The phases still count in the step's times.
