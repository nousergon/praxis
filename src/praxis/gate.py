"""Read and execute the landing gate using a repository's trusted base."""

from __future__ import annotations

import ast
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import tomllib
import urllib.parse
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic, sleep
from typing import TYPE_CHECKING, Protocol, cast

from pydantic import ValidationError

from praxis import publication, sandbox
from praxis.process import (
    GATE_NOT_STARTED,
    GATE_STARTED,
    child_environment,
    failure_summary,
    failure_tail,
    masked,
    release_tools,
)
from praxis.records import GATE_DOCUMENT, GateHost

if TYPE_CHECKING:
    from praxis.records import GateReasonCode

Json = dict[str, object]


class GateCouldNotRun(RuntimeError):
    """A refusal with a machine-readable cause and human-readable detail."""

    def __init__(self, message: str, reason_code: GateReasonCode, *, step: str = "gate") -> None:
        super().__init__(message)
        self.reason_code: GateReasonCode = reason_code
        self.step = step


def command(argv: list[str]) -> str:
    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=60).stdout.strip()


def touched_tests(
    changed: list[str], exists: Callable[[str], bool], roots: tuple[str, ...] = ()
) -> list[str]:
    """Pure. The tests a draft touches: every changed test module and the existing `test_<module>.py`
    beside, or under tests/ for, each changed module.

    `roots` restricts discovery to the directories collected by the repository's CI."""
    tests: set[str] = set()
    for path in (p for p in changed if p.endswith(".py")):
        name = Path(path)
        if name.name.startswith("test_"):
            tests.add(path)
        else:
            tests.update(
                t for t in (str(name.with_name("test_" + name.name)), f"tests/test_{name.name}") if exists(t)
            )
    return sorted(t for t in tests if not roots or t.startswith(roots))


@dataclass(frozen=True)
class Declared:
    """What a repository declares at its trusted base that the `tests` step reads (`declared`): whether
    it configures ruff (`[tool.ruff]`, `ruff.toml` or `.ruff.toml`), and the Python it type-checks for
    (`[tool.basedpyright] pythonVersion`, "" for uv's own choice from `requires-python`)."""

    ruff: bool
    python: str


def declared(base: str) -> Declared:
    """The repository's own declarations at `base` (`Declared`). A repository with no
    `pyproject.toml` declares nothing to install from, so its tests cannot run: a refusal."""
    try:
        text = command(["git", "show", f"{base}:pyproject.toml"])
        project = tomllib.loads(text)
    except (OSError, subprocess.SubprocessError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise GateCouldNotRun(
            "the repository declares no readable pyproject.toml to install its tests from",
            "gate_step_failed", step="tests") from exc
    tool = cast(Json, project.get("tool") or {})
    files = subprocess.run(["git", "ls-tree", "--name-only", base, "--", "ruff.toml", ".ruff.toml"],
                           capture_output=True, text=True, check=True, timeout=60).stdout.split()
    python = cast(Json, tool.get("basedpyright") or {}).get("pythonVersion")
    return Declared(ruff="ruff" in tool or bool(files), python=python if isinstance(python, str) else "")


def publication_findings(diff: str, patterns: dict[str, str]) -> list[str]:
    """Pure. `file: pattern name` for each line a diff adds that carries a configured private fact.

    Only added lines count, so what a public repository already holds is never re-litigated; the
    match itself is never echoed, since it is the private fact."""
    found: list[str] = []
    path = ""
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line.removeprefix("+++ ").removeprefix("b/")
        elif line.startswith("+"):
            found.extend(
                f"{path}: {name}" for name, pattern in patterns.items() if re.search(pattern, line[1:])
            )
    return sorted(set(found))


#: A crashed gate tool's line that names the cause to display: a V8 or Python memory abort, or a
#: kill. Display only: classification reads structured exit status and kernel counters, never prose.
CAUSE_LINE = re.compile(r"FATAL ERROR|out of memory|MemoryError|Killed")


MEMORY_EXIT_CODES = frozenset({-signal.SIGKILL, 137, 250})
PROC_SELF_CGROUP = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")


OUTPUT_CHARS = 600


def own_cgroup_memory_events(proc_cgroup: Path | None = None, cgroup_root: Path | None = None) -> Path | None:
    """This process's cgroup v2 memory.events path, or None when /proc/self/cgroup cannot be read."""
    source = proc_cgroup if proc_cgroup is not None else PROC_SELF_CGROUP
    root = cgroup_root if cgroup_root is not None else CGROUP_ROOT
    try:
        text = source.read_text()
    except (OSError, UnicodeDecodeError):
        return None
    for line in text.splitlines():
        if line.startswith("0::/"):
            return root / line[3:].lstrip("/") / "memory.events"
    return None


def oom_kill_count(proc_cgroup: Path | None = None, cgroup_root: Path | None = None) -> int | None:
    """The kernel memory.events oom_kill counter for this process's cgroup, or None (unknown) when
    the file or counter cannot be read."""
    path = own_cgroup_memory_events(proc_cgroup, cgroup_root)
    if path is None:
        return None
    try:
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == "oom_kill":
                return int(parts[1])
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return None


def memory_killed(
    result: subprocess.CompletedProcess[str], oom_before: int | None = None, oom_after: int | None = None
) -> bool:
    """Pure. Whether a gate step was killed for memory from structured signals only: its exit
    status/signal in MEMORY_EXIT_CODES, or the kernel cgroup oom_kill counter rising across the
    step. An unreadable counter (None) is unknown and contributes no signal."""
    return result.returncode in MEMORY_EXIT_CODES or (
        oom_before is not None and oom_after is not None and oom_after > oom_before
    )


def could_not_run(
    name: str,
    result: subprocess.CompletedProcess[str],
    oom_before: int | None = None,
    oom_after: int | None = None,
) -> GateCouldNotRun:
    """A gate step that exited neither 0 nor 1: its output tail, then the step, its exit status
    (a signal by name) and the first line naming a cause, which survive any tail of the message. A
    memory kill also carries its own reason code, gate_out_of_memory. When the kernel OOM counter
    could not be read, classification falls back to the exit status alone and the log line says so."""
    output = masked(result.stdout + result.stderr)
    lines = [" ".join(line.split()) for line in output.splitlines() if line.strip()]
    code = result.returncode
    status = (
        f"signal {signal.Signals(-code).name}"
        if code < 0 and -code in signal.valid_signals()
        else f"exit {code}"
    )
    cause = next((line for line in lines if CAUSE_LINE.search(line)), "")
    if oom_before is None or oom_after is None:
        print(
            f"praxis gate: oom_kill counter unknown for gate step {name}; classified by exit status only",
            file=sys.stderr,
        )
    reason = "gate_out_of_memory" if memory_killed(result, oom_before, oom_after) else "gate_step_failed"
    return GateCouldNotRun(
        " | ".join(lines)[-OUTPUT_CHARS:]
        + f" | gate step {name} could not run ({status})"
        + (f": {cause[:200]}" if cause else ""),
        reason,
        step=name,
    )


def run_gate_step(
    argv: list[str], *, timeout: int, cwd: str | None, env: dict[str, str]
) -> tuple[subprocess.CompletedProcess[str], int | None, int | None]:
    """Run one gate step between reads of the current cgroup's oom_kill counter."""
    before = oom_kill_count()
    result = subprocess.run(
        argv, capture_output=True, text=True, timeout=timeout, check=False, cwd=cwd, env=env
    )
    return result, before, oom_kill_count()


def passed(steps: list[str], properties: Json | None = None) -> Json:
    """Pure. A green gate document (praxis `records.GatePassed`)."""
    return {"outcome": "green", "steps": steps, "properties": properties or {}}


def red(
    step: str, detail: str = "", failing: list[str] | None = None, properties: Json | None = None
) -> Json:
    """Pure. A red gate document (praxis `records.GateVerdict`)."""
    return {
        "outcome": "red",
        "failed_step": step,
        "failing": failing or [],
        "detail": detail,
        "properties": properties or {},
    }


def no_verdict(step: str, reason: str, reason_code: GateReasonCode) -> Json:
    """Pure. A gate document for a gate that could not judge the draft (praxis `records.GateNoVerdict`)."""
    return {
        "outcome": "could_not_run",
        "could_not_run": step or "gate",
        "reason": reason,
        "reason_code": reason_code,
    }


def diff(base: str, head: str, *options: str, pathspecs: Sequence[str] = ()) -> str:
    """`git diff base...head`: what `head` carries since its merge base with `base`, the change
    set GitHub's pull request shows. A two-dot diff also reports what the base changed while the
    head was behind it, so a check graded files the change never touched. No merge base raises."""
    argv = ["git", "diff", *options, f"{base}...{head}", *(["--", *pathspecs] if pathspecs else [])]
    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=120).stdout


def changed_paths(
    base: str,
    head: str,
    *,
    pathspecs: Sequence[str] = (),
    diff_filter: str | None = None,
    no_renames: bool = False,
) -> list[str]:
    """The paths `head` changed since its merge base with `base` (`diff`)."""
    options = ["--name-only", "-z", *([f"--diff-filter={diff_filter}"] if diff_filter else [])]
    out = diff(base, head, *options, *(["--no-renames"] if no_renames else []), pathspecs=pathspecs)
    return [path for path in out.split("\0") if path]


class ChangedPaths(Protocol):
    """The changed-file reader (`changed_paths`)."""

    def __call__(
        self,
        base: str,
        head: str,
        *,
        pathspecs: Sequence[str] = (),
        diff_filter: str | None = None,
        no_renames: bool = False,
    ) -> list[str]: ...


#: A download in a tool's output: the verb, then the URL on the same line.
DOWNLOAD = re.compile(r"\b(?:curl|wget|downloading|fetching)\b[^\n]*?(https?://[^\s\\\"'<>]+)", re.I)
#: The lines pytest quotes from source, assertion values and failure summaries: they describe the
#: test, not a download.
QUOTED = re.compile(r"^\s*(?:>\s|E\s|FAILED\s)")


def runtime_download_url(text: str) -> str:
    """Pure. The first URL an offline gate step's output shows it downloading, its user info and
    query removed (a signed query is a credential), or "". Indented Python source in a traceback
    is quoted code, not a download."""
    for line in re.sub(r"\\\r?\n\s*", " ", text).splitlines():
        match = DOWNLOAD.search(line)
        if not match or QUOTED.match(line):
            continue
        if line[:1].isspace():
            try:
                ast.parse(line.strip())
            except SyntaxError:
                pass
            else:
                continue
        parsed = urllib.parse.urlsplit(match[1].rstrip(";,)"))
        return urllib.parse.urlunsplit((parsed.scheme, parsed.hostname or "", parsed.path, "", ""))
    return ""


#: The `tests` step's bounds, in seconds: each command creating the draft's environment, and each
#: check run in it. One that overruns, like an environment that cannot be created, is the runner's
#: fault: the gate could not run, never a finding against the draft.
INSTALL_SECONDS, CHECK_SECONDS = 600, 600
#: What uv reads to reach the package index the host allows (its proxy, CA bundle and index); the
#: checks themselves get none of it and run offline.
INDEX_ENVIRONMENT = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy",
                     "SSL_CERT_FILE", "SSL_CERT_DIR", "UV_DEFAULT_INDEX", "UV_INDEX", "UV_INDEX_URL",
                     "UV_NATIVE_TLS")
#: The tail of a red check's output the writer gets back to repair, masked (`process.masked`).
RED_OUTPUT_CHARS = 4000


@dataclass
class GateRunner:
    """Execute a repository's gate. Its `tests` step runs the repository's own checks on the draft
    (`checks`), in a virtualenv of its own that `uv` installs the draft into, from the draft's own
    `pyproject.toml` and its `dev` extra, with uv's cache and any Python it fetches under `cache`."""

    cache: Path
    uv: Path
    ruff: Path
    changed_paths: ChangedPaths = field(default=changed_paths)

    def refuse_runtime_download(self, name: str, text: str) -> None:
        if url := runtime_download_url(text):
            raise GateCouldNotRun(
                f"runtime download forbidden in offline gate step {name}: {url}",
                "gate_runtime_download",
                step=name,
            )

    def run(
        self,
        base: str,
        *,
        wanted: Sequence[str],
        roots: tuple[str, ...],
        patterns: dict[str, str],
    ) -> Json:
        """Run the selected checks in gate order and report the first finding. `tests` runs, over
        the draft's changed Python files, ruff where the repository configures it at its trusted base
        and pytest on the tests they touch (`touched_tests`); a draft that changes neither runs
        nothing."""
        if patterns and (found := publication_findings(diff(base, "HEAD", "--no-ext-diff", "-U0"), patterns)):
            return red("publication", "an added line carries a private deployment fact", found[:5])
        changed = [path for path in self.changed_paths(base, "HEAD", diff_filter="d")
                   if path.endswith(".py")] if "tests" in wanted else []
        if changed:
            repository = declared(base)
            lint = changed if repository.ruff else []
            tests = touched_tests(changed, lambda path: Path(path).is_file(), roots)
            if (lint or tests) and (found := self.checks(repository.python, lint, tests)):
                return found
        return passed([s for s in ("publication", "credentials", "tests") if s in wanted])

    def install(self, venv: Path, python: str) -> Path:
        """The draft installed, editable with its `dev` extra, into a new virtualenv at `venv` on the
        declared `python` ("" for uv's choice); returns its interpreter. Fails closed as the
        runner's: an environment that cannot be made is a gate that could not run."""
        env = {**child_environment(INDEX_ENVIRONMENT), "UV_CACHE_DIR": str(self.cache / "uv"),
               "UV_PYTHON_INSTALL_DIR": str(self.cache / "python")}
        interpreter = venv / "bin" / "python"
        for argv in ([str(self.uv), "venv", "--quiet", *(["--python", python] if python else []), str(venv)],
                     [str(self.uv), "pip", "install", "--quiet", "--python", str(interpreter),
                      "--editable", ".[dev]"]):
            try:
                made = subprocess.run(argv, capture_output=True, text=True, timeout=INSTALL_SECONDS,
                                      check=False, env=env)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise GateCouldNotRun(f"the draft's environment could not be installed: {type(exc).__name__}",
                                      "gate_step_failed", step="tests") from exc
            if made.returncode:
                why = failure_tail(made.stderr + made.stdout)
                raise GateCouldNotRun(f"the draft's environment could not be installed: {why}",
                                      "gate_step_failed", step="tests")
        return interpreter

    def checks(self, python: str, lint: list[str], tests: list[str]) -> Json | None:
        """The repository's own checks on the draft in its own environment (`install`): `ruff check`
        on `lint` (the environment's ruff when the `dev` extra installs one, else the release's),
        then pytest on `tests`, collection errors included. The first red one is the step's red
        document, its masked output tail for the writer to repair; None when every one passes."""
        self.cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="venv-", dir=self.cache) as directory:
            interpreter = self.install(Path(directory), python)
            ruff = interpreter.parent / "ruff"
            env = {**child_environment(), "VIRTUAL_ENV": directory, "PIP_NO_INDEX": "1", "UV_OFFLINE": "1",
                   "PATH": os.pathsep.join((str(interpreter.parent), os.environ.get("PATH", os.defpath)))}
            runs = ([("ruff check", [str(ruff if ruff.is_file() else self.ruff), "check", "--no-cache",
                                     "--force-exclude", *lint])] if lint else []) + (
                [("pytest", [str(interpreter), "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                             "--continue-on-collection-errors", *tests])] if tests else [])
            for check, argv in runs:
                try:
                    result, oom_before, oom_after = run_gate_step(
                        argv, timeout=CHECK_SECONDS, cwd=None, env=env)
                except subprocess.TimeoutExpired as exc:
                    raise GateCouldNotRun(f"{check} did not finish in {CHECK_SECONDS}s", "gate_step_failed",
                                          step="tests") from exc
                output = result.stdout + result.stderr
                if result.returncode:
                    self.refuse_runtime_download("tests", output)
                if result.returncode == 1:
                    return red("tests", masked(output)[-RED_OUTPUT_CHARS:], [check])
                if result.returncode:
                    raise could_not_run("tests", result, oom_before, oom_after)
        return None


class PermitWaitExpired(RuntimeError):
    """No host permit came free within the wait: the gate never started, so it is neither red nor
    a gate that ran out of its own time."""


#: How often a waiting gate retries the permit slots.
PERMIT_POLL_SECONDS = 2.0


@contextmanager
def permit(
    directory: Path,
    slots: int,
    wait_seconds: float,
    *,
    clock: Callable[[], float] = monotonic,
    pause: Callable[[float], None] = sleep,
) -> Generator[float, None, None]:
    """Hold one of `slots` host-wide permits, a counting semaphore of `flock(2)` locks on slot files
    that the kernel releases when the holder dies; yields the seconds spent waiting. Every gate on a
    host shares one memory budget (2026-12-11: of 22 runs that started beside another, 13 timed out
    and none landed), so a gate's steps and their timeouts start only once it holds a permit."""
    directory.mkdir(parents=True, exist_ok=True)
    started = clock()
    while True:
        for slot in range(slots):
            fd = os.open(directory / f"slot-{slot}", os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            try:
                yield clock() - started
            finally:
                os.close(fd)
            return
        waited = clock() - started
        if waited >= wait_seconds:
            raise PermitWaitExpired(
                f"gate_permit_wait_expired: waited {waited:.0f}s for one of {slots} host permits; "
                "the gate did not start"
            )
        pause(min(PERMIT_POLL_SECONDS, max(0.0, wait_seconds - waited)))


#: The exit status each gate document's `outcome` carries (`records.GATE_OUTCOMES`).
OUTCOME_EXIT = {"green": 0, "red": 1, "could_not_run": 2}


def finalized(document: Json) -> Json:
    """The document as `records.GATE_DOCUMENT` validates it, or a could_not_run document: a gate
    never emits an answer the runner would refuse."""
    try:
        return cast(Json, GATE_DOCUMENT.dump_python(GATE_DOCUMENT.validate_python(document), mode="json"))
    except ValidationError as exc:
        return no_verdict(
            "gate",
            f"gate document invalid: {exc.error_count()} error(s): "
            + "; ".join(str(e["msg"]) for e in exc.errors()[:3]),
            "verdict_invalid",
        )


def unjudged(exc: Exception) -> Json:
    """The could_not_run document for an exception, its reason also on stderr. Only the gate's own
    refusal keeps its text; any other is summarised from the exception object (`failure_summary`),
    since its text may carry credentials."""
    if isinstance(exc, GateCouldNotRun):
        step, reason, code = exc.step, str(exc), exc.reason_code
    else:
        step, reason, code = "gate", failure_summary(exc), "gate_execution_failed"
    print(json.dumps({"error": reason, "reason_code": code}), file=sys.stderr)
    return no_verdict(step, reason, code)


def run_record(
    document: Json, *, repo: str, head: str, base: str, seconds: float, queue_seconds: float | None,
    placement: str,
) -> sandbox.RunRecord:
    """Pure but for the run id and clock. One gate run's `test_gate_runs` row (environment
    `praxis`): the whole gate is one run, so its image columns are empty."""
    outcome = str(document["outcome"])
    if outcome == "green":
        result: Json = {"failing": []}
    elif outcome == "red":
        failing = [str(f) for f in cast(list[object], document.get("failing") or [])][:20]
        result = {"failing": failing or [str(document.get("failed_step"))]}
    else:
        detail = " ".join(f"{document.get('could_not_run')}: {document.get('reason')}".split())
        code = document.get("reason_code")
        result = {"harness": (f"{code}: " if code else "") + detail[-OUTPUT_CHARS:]}
    run = sandbox.Outcome(code=OUTCOME_EXIT[outcome], result=result, input_digest="", image_id="",
                          seconds=round(seconds, 1), engine="")
    return sandbox.row(run, repo=repo.split("/")[-1], sha=head, base=base, environment="praxis",
                       queue_seconds=None if queue_seconds is None else round(queue_seconds, 1),
                       placement=placement)


def judge(settings: GateHost, base: str) -> Json:
    """A routed repository's landing gate on this host, run in the draft's worktree: its one gate
    document (`exit_status` gives the command's status). Its steps are the route gate's `steps`
    (`GateRunner.run`), after one of the host's permits, and it writes GATE_STARTED once it holds a
    permit. Each started run
    spools one `test_gate_runs` row for the runner to store (`sandbox.store`); a row that cannot be
    written never changes the verdict. Anything any step prints goes to stderr."""
    started = monotonic()
    if not re.fullmatch("[0-9a-f]{40}", base):
        return no_verdict("gate", "the gate needs the exact base commit", "gate_execution_failed")
    try:
        head = command(["git", "rev-parse", "HEAD"])
        with permit(Path(settings.permits), settings.concurrency, settings.permit_wait_seconds) as waited:
            if waited >= 1:
                print(f"praxis gate: waited {waited:.0f}s for a landing-gate permit", file=sys.stderr)
            print(GATE_STARTED, file=sys.stderr, flush=True)
            try:
                with redirect_stdout(sys.stderr):
                    document = finalized(steps(settings, base))
            except Exception as exc:  # noqa: BLE001 - a gate that cannot run is a document, never red
                document = unjudged(exc)
            spool(document, settings, head=head, base=base, seconds=monotonic() - started, waited=waited)
    except PermitWaitExpired as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return no_verdict("gate permit", str(exc), "gate_permit_wait_expired")
    except Exception as exc:  # noqa: BLE001 - see above
        document = unjudged(exc)
    return document


def exit_status(document: Json) -> int:
    """Pure. The gate command's exit status for its document: green 0, red 1, could not run 2, and
    GATE_NOT_STARTED for a gate that never held a host permit (`process.GATE_NOT_STARTED`)."""
    if document.get("reason_code") == "gate_permit_wait_expired":
        return GATE_NOT_STARTED
    return OUTCOME_EXIT[str(document["outcome"])]


def spool(document: Json, settings: GateHost, *, head: str, base: str, seconds: float, waited: float) -> None:
    """Spool the run's row. Telemetry: a failure says so on stderr and never changes the verdict."""
    try:
        sandbox.spool(run_record(document, repo=settings.repo, head=head, base=base, seconds=seconds,
                                 queue_seconds=waited, placement="box"), Path(settings.spool))
    except (OSError, ValueError) as exc:
        print(f"praxis gate: test_gate_runs row not spooled ({type(exc).__name__})", file=sys.stderr)


def steps(settings: GateHost, base: str) -> Json:
    """The route gate's steps, with the release's own uv and ruff. `publication` checks every added
    line against the generic and the operator's patterns; a private repository's `credentials` only
    against the generic credential patterns (`publication.CREDENTIALS`), since deployment facts
    belong there."""
    gate = settings.gate
    wanted = gate["steps"]
    patterns = publication.operator_patterns(settings.patterns) if "publication" in wanted else (
        {name: publication.PATTERNS[name] for name in publication.CREDENTIALS} if "credentials" in wanted
        else {})
    tools, _ = release_tools()
    return GateRunner(Path(settings.cache), tools["uv"], tools["ruff"]).run(
        base, wanted=wanted, roots=tuple(gate.get("test_roots", [])), patterns=patterns)

