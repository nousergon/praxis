"""Child process boundaries and worker-slot scheduling. Credentials never pass through by default."""
import fcntl
import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import traceback
import urllib.error
from collections.abc import Callable, Collection, Generator, Mapping, MutableMapping
from contextlib import contextmanager, suppress
from pathlib import Path
from time import monotonic, time
from typing import Any, Protocol, TypeVar, cast

from nousergon_lib.github_app import CredentialError
from pydantic import ValidationError

import praxis
from praxis.github import GitHubError
from praxis.records import (
    GATE_PHASES,
    HOST_FAULT_GATE_CODES,
    CredentialFailure,
    GateReasonCode,
    GateRefusal,
    GitHubOutage,
    StepFailure,
)

TAIL_LINES = 8
TAIL_CHARS = 600
#: The installed package directory: a traceback frame is Praxis's own only when it is inside this,
#: never because a host path happens to have a segment named "praxis".
PACKAGE_DIR = Path(praxis.__file__ or __file__).resolve().parent
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_SECRETS = (
    # Credentials embedded in a URL: https://user:token@host/...
    (re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s@]+@"), r"\1[REDACTED]@"),
    (re.compile(r"(?i)\b(authorization|proxy-authorization)\s*:\s*\S+(\s+\S+)?"), r"\1: [REDACTED]"),
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{16,}"), r"\1 [REDACTED]"),
    (re.compile(r"(?i)\b([a-z0-9_.-]*(?:password|passwd|secret|token|api[_-]?key|access[_-]?key|credential)s?)"
                r"(\s*[:=]\s*)[\"']?[^\s\"',;]+"), r"\1\2[REDACTED]"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,})"), "[REDACTED]"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), "[REDACTED]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"), "[REDACTED]"),
)
_OPAQUE = re.compile(r"[A-Za-z0-9+/_=-]{32,}")


def _opaque(match: re.Match[str]) -> str:
    # A long run mixing upper case, lower case and digits is treated as a key; a
    # hex object name, a path segment or a word keeps its diagnostic value.
    word = match.group(0)
    mixed = (any(c.islower() for c in word) and any(c.isupper() for c in word)
             and any(c.isdigit() for c in word))
    return "[REDACTED]" if mixed else word


def masked(text: str) -> str:
    """A child's output with terminal codes stripped and credentials masked. Callers mask the
    whole stream before they cut it, so a secret is never split into an unmasked fragment."""
    text = _ANSI.sub("", text)
    for pattern, replacement in _SECRETS:
        text = pattern.sub(replacement, text)
    return _OPAQUE.sub(_opaque, text)


#: The longest reason Praxis quotes outside the ledger: a stop notice, a step's log line.
REASON_CHARS = 1500


def quoted_reason(reason: str) -> str:
    """A reason as Praxis quotes it outside the ledger: masked whole, then cut to `REASON_CHARS`."""
    reason = masked(reason)
    return reason if len(reason) <= REASON_CHARS else reason[:REASON_CHARS - 3] + "..."


def failure_tail(text: str) -> str:
    """The last lines of a failed child's stderr, credentials masked, bounded for one log line."""
    text = masked(text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    tail = " | ".join([line for line in lines if line][-TAIL_LINES:])
    return tail if len(tail) <= TAIL_CHARS else "..." + tail[-(TAIL_CHARS - 3):]


class Refusal(ValueError):
    """A refusal raised by Praxis's own code with a fixed operator-written message.

    Its message carries no provider, prompt or issue text, so a child adapter's failure
    summary may forward it: a needs_fix then names the rule that refused, not just a class.
    """


class RunnerUnavailable(Refusal):
    """Something the runner itself needs could not run. It is the runner's, never the draft's
    (`runner_fault`): the item goes back to ready uncounted and the lane holds."""


class RouteUnavailable(RunnerUnavailable):
    """The router could not give a model a route Praxis may call: its resolver failed (the router
    down, its credential unreadable) or resolved a route Praxis refuses."""


def provider_unavailable(status: int) -> bool:
    """Deterministic: whether a model route's HTTP answer is the provider's (or router's) own
    failure to serve the call, a server error (5xx), a rate limit (429) or a refusal of Praxis's own
    key (401, 403; it was rotated or lost its access), so it says nothing about the draft. Spent
    credit, which a caller names first (`CreditClosed`), is not one; any other 4xx is the request's.
    The one decision every chat and credit transport raises `RouteUnavailable` by
    (2026-12-24: a provider 503 mid-draft parked the item as needs_fix)."""
    return status in (401, 403, 429) or 500 <= status <= 599


#: The longest refusal message a failure summary forwards.
REFUSAL_CHARS = 200


def refusal_name(exc: BaseException) -> str:
    """What a recorded refusal names: a `Refusal`'s own fixed message, else only the error's class."""
    return str(exc)[:REFUSAL_CHARS] if isinstance(exc, Refusal) and str(exc) else type(exc).__name__
#: The largest stdout any child may write: a larger one is refused by its size, never cut.
STDOUT_BYTES = 1024 * 1024
#: Programs whose failed stderr tail a failure summary forwards: Praxis's own tools, never a model CLI.
#: A candidate release's `config check`, `checkout` and `qualify` as a deploy runs them: their
#: stderr is Praxis's own refusal (each failed field, each missing check by name, a masked failure
#: summary), never a model's text.
CONFIG_CHECK, CHECKOUT, QUALIFY = "praxis-config-check", "praxis-checkout", "praxis-qualify"
FORWARDED_STDERR = frozenset({"git", CONFIG_CHECK, CHECKOUT, QUALIFY})
#: A program name a summary may carry.
_PROGRAM = re.compile(r"[A-Za-z0-9_.+-]{1,64}")
#: Exception classes a summary names; any other is an unclassified child failure.
_KNOWN = frozenset({"JSONDecodeError", "HTTPError", "URLError", "GitHubError", "ValueError", "TypeError",
                    "KeyError", "RuntimeError", "CommandFailed", "GateCouldNotRun", "TimeoutError",
                    "TimeoutExpired", "PermissionError", "FileNotFoundError", "OSError", "Unavailable",
                    "InputFault", "StaleRelease"})
#: Praxis's own classes among them: a class of the same name from another module is not one.
_OWN = frozenset({"CommandFailed", "GateCouldNotRun", "GitHubError", "Unavailable", "InputFault",
                  "StaleRelease"})
UNCLASSIFIED_CHILD_FAILURE = "unclassified child failure"


def exception_name(exc: BaseException) -> str:
    """Pure. An exception's class by its module and qualified name (`krepis.alerts.AlertDeliveryError`;
    a builtin by its bare name): code-defined, so it carries no provider text, and it names what an
    in-process step raised where `failure_summary` could only say `UNCLASSIFIED_CHILD_FAILURE`."""
    kind = type(exc)
    return kind.__qualname__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__qualname__}"


def _raised_in_praxis(exc: BaseException) -> bool:
    """True when the exception's deepest traceback frame is a file in the installed praxis package.

    A builtin exception such as ValueError says nothing about where it was raised. The frame does:
    Praxis's own code raises a fixed operator-written message, while a provider or child frame
    (stdlib json, a `-c` script, an agent CLI) may carry their text. The installed package
    directory decides ownership, never a path segment: a host user or venv named praxis puts
    third-party frames under a path that merely contains "praxis"."""
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return False
    try:
        return Path(frames[-1].filename).resolve().is_relative_to(PACKAGE_DIR)
    except (OSError, RuntimeError, ValueError):
        return False


def failure_summary(exc: BaseException) -> str:
    """Classify a step's failure from the exception object itself, without forwarding provider
    text, prompts or traceback source: its class, and only the structured facts each class carries
    (a JSON position, an HTTP status, a program and its exit status). An exception raised in
    praxis keeps its own fixed message, masked and bounded like a Refusal's."""
    kind = type(exc).__name__
    if isinstance(exc, Refusal):
        # Praxis's own fixed message; still masked and bounded like any child text.
        message = failure_tail(str(exc))[:REFUSAL_CHARS]
        return f"Refusal: {message}" if message else kind
    if kind not in _KNOWN or (kind in _OWN and not type(exc).__module__.startswith("praxis.")):
        return UNCLASSIFIED_CHILD_FAILURE
    if isinstance(exc, json.JSONDecodeError):
        return f"{kind} line={exc.lineno} column={exc.colno}"
    if isinstance(exc, CommandFailed) and _PROGRAM.fullmatch(exc.program):
        # Praxis's own fields name the program and its exit status. The stderr tail is a child's
        # output: forwarded only for a program in FORWARDED_STDERR, or for the operator's landing
        # gate, whose report is why it could not judge the draft.
        forwarded = isinstance(exc, GateCouldNotRun) or exc.program in FORWARDED_STDERR
        return f"{kind}: {exc.program} exited {exc.returncode}" + (
            f": {failure_tail(exc.detail)}" if forwarded and exc.detail else "")
    if isinstance(exc, urllib.error.HTTPError):
        return f"{kind} status={exc.code}"
    if kind == "GitHubError":
        status = getattr(exc, "status", None)
        limited = " rate_limited" if getattr(exc, "throttled", False) is True else ""
        return f"{kind} status={status}{limited}" if type(status) is int else kind
    if _raised_in_praxis(exc):
        # Praxis's own fixed message (e.g. "stdout over limit: 1048577 bytes"); masked and bounded.
        message = failure_tail(str(exc))[:REFUSAL_CHARS]
        return f"{kind}: {message}" if message else kind
    return kind


def run_step(step: Callable[[], object]) -> int:
    """A child adapter's boundary: the step's result as one JSON document on stdout (exit 0), or its
    failure as one `records.StepFailure` document (exit 1). The parent reads either whole
    (`run.CommandAdapters`). When no valid failure record arrives, the parent retains a bounded,
    credential-masked stderr tail as diagnostic evidence."""
    try:
        result = step()
    except Exception as exc:  # noqa: BLE001 - the step boundary: every failure becomes its record.
        refused = exc.gate_refusal if isinstance(exc, CommandFailed) else None
        reason = exc.reason_code if isinstance(exc, (CommandFailed, GateNotStarted)) else None
        sys.stdout.write(StepFailure(failure=failure_summary(exc), gate_refusal=refused, reason_code=reason,
                                     credential=credential_failure(exc),
                                     github=github_outage(exc)).model_dump_json(exclude_none=True)
                         + "\n")
        return 1
    sys.stdout.write(json.dumps(result) + "\n")
    return 0


class CommandFailed(RuntimeError):
    """A child command exited non-zero; the message says which program, its status and why.

    The detail is the failure summary. Unclassified adapter stderr rides separately as
    `stderr_tail` for logging. `gate_refusal` is
    the landing gate's refusal code (`records.GateRefusal`) when its document proved no outcome: a
    typed field the needs_fix entry records, never read back out of the message.
    """

    def __init__(self, program: str, returncode: int, detail: str, *,
                 gate_refusal: GateRefusal | None = None, reason_code: GateReasonCode | None = None,
                 credential: CredentialFailure | None = None, stderr_tail: str = "",
                 github: GitHubOutage | None = None) -> None:
        self.program, self.returncode, self.detail = program, returncode, detail
        #: GitHub's own failure, when the child's GitHub call was rate-limited or failed on GitHub's side.
        self.github: GitHubOutage | None = github
        self.gate_refusal: GateRefusal | None = gate_refusal
        self.reason_code: GateReasonCode | None = reason_code
        #: The credential helper's refusal or failed mint, when a Git command's token was the cause.
        self.credential: CredentialFailure | None = credential
        #: The child's stdout tail, for a caller that reads a verdict there; never in the message.
        self.output = ""
        self.stderr_tail = stderr_tail
        super().__init__(f"adapter command failed: {program} exited {returncode}"
                         + (f": {detail}" if detail else ""))


class GateCouldNotRun(CommandFailed):
    """The route's landing gate proved neither green (exit 0 with a green document) nor red (exit 1):
    it could not judge the draft, a chain error (`adapters.gate_document`). Its detail leads with why
    (a reason code, or its could_not_run document), then the gate's own stderr report; a failure
    summary forwards it, masked and bounded, so the chain-error record names the cause, never only
    the class, program and exit status. A refusal code rides as `gate_refusal`, not in the text."""


#: The landing gate's start contract. A route's `check` command may queue for its host first (a
#: host-wide permit); it writes this line on stderr once it starts judging. The gate's own time
#: limit is charged from that line, the wait only against the step's deadline (2026-12-11: gates
#: queued for one of the host's permits timed out on time they spent waiting, never running).
GATE_STARTED = "praxis-gate: started"
#: The gate's exit status when its host gave up queueing (EX_TEMPFAIL): it never started.
GATE_NOT_STARTED = 75
#: A started gate's progress on stderr, beside GATE_STARTED: `praxis-gate: phase <name> started` as a
#: phase (`records.GATE_PHASES`) starts and `praxis-gate: phase <name> <seconds>` as it ends, written
#: as each happens. The gate's document and its `gate_run` line come only once its checks return, so
#: a gate killed at the step's deadline left no phase at all; its watcher (`adapters.GateWatch`)
#: reads these instead (2026-12-24: a draft reported gate time with zero phase seconds).
GATE_PHASE = re.compile(
    r"praxis-gate: phase ({}) (started|[0-9]+(?:\.[0-9]+)?)".format("|".join(GATE_PHASES)))

#: The environment variable that carries a step's end to its adapter: the wall-clock epoch at which
#: the runner kills it, set once by the runner (`run.CommandAdapters.command`), since monotonic time
#: does not cross processes. The adapter cuts every child before it (TEARDOWN_SECONDS).
STEP_END = "PRAXIS_STEP_END"
#: The environment variable that carries a draft step's grace to its adapter: seconds past STEP_END
#: at which the runner's kill falls, granted back to the draft only for time its landing gate spent
#: waiting for a host permit (`adapters.GitAdapters.extend`). A queued gate is not the drafter's
#: time (2026-12-24: four drafts ran the whole step and the journal could not say how much of it
#: went to the model, the permit queue or the gate). Absent, there is none.
STEP_GRACE = "PRAXIS_STEP_GRACE"
#: The longest any adapter step runs, its grace included: the runner kills it by then, so no call
#: made inside one outlives it. A receipt that never recorded its end is settled after this
#: (`ledger.OWN_CALLS`).
STEP_SECONDS_MAX = 3600
#: The environment variable through which the draft step asks its landing gate for the generated
#: files its run regenerates (`gate.GateRunner.regenerated`): the directory to write them under. An
#: environment variable, not an argument, so an operator's own gate command and a drafter running
#: the gate line it was told never see it.
REGENERATED = "PRAXIS_REGENERATED"
#: The environment variable that carries a landing gate run's id from the step that starts it to
#: the gate: its `test_gate_runs` row and its one `gate_run` line both carry it, so a gate killed
#: at the step's deadline, which writes neither, leaves the step to write both under the same id
#: (`adapters.GitAdapters.killed_gate`), and two gates in one step never share one. 2026-12-24: a
#: killed gate's line carried the draft step's id and joined no gate-run record.
GATE_RUN_ID = "PRAXIS_GATE_RUN_ID"
#: Seconds of a draft step kept for the adapter's closing work (commit, gate, push) after the
#: draft deadline, and before the runner's kill (STEP_END) at which every child is cut so the
#: adapter still writes its answer and exits. Each is at most its share of a short step
#: (`reserve`), so a step of any length leaves its children most of its time.
CLOSING_SECONDS, CLOSING_SHARE = 60, 0.2
TEARDOWN_SECONDS, TEARDOWN_SHARE = 5, 0.05


def reserve(seconds: float, share: float, length: float) -> float:
    """Pure. A margin of `seconds`, cut to its `share` of a step `length` seconds long."""
    return min(seconds, share * length)


class GateNotStarted(RuntimeError):
    """The landing gate never started: still queued for its host at the step's deadline, or its
    host gave up queueing (GATE_NOT_STARTED). It judged nothing, so it is neither a red verdict,
    a gate that ran out of its own time, nor a gate that could not run."""

    def __init__(self, message: str, reason_code: GateReasonCode | None = None) -> None:
        super().__init__(message)
        self.reason_code: GateReasonCode | None = reason_code


#: The steps whose native adapter calls the GitHub API (`adapters.GitAdapters.github_transport`),
#: and so the only steps the runner hands the configured GitHub token: a model step never gets it.
#: tests/test_runner.py checks this set against the adapter's own source.
GITHUB_STEPS = frozenset({"land", "state", "file"})


def release_tools() -> tuple[dict[str, Path], list[str]]:
    """The release's own executables (the measures' tools, and the landing gate's uv, ruff and
    basedpyright) and router argv, from the running interpreter's venv.

    Keep the interpreter path as invoked: resolving its symlink can leave the venv.
    """
    bin_dir = Path(sys.executable).parent
    return {name: bin_dir / name for name in ("ruff", "basedpyright", "python", "uv")}, [
        sys.executable, "-m", "krepis.router",
    ]


#: The GitHub App credential helper the release installs. Git runs a `credential.helper` value that
#: is neither absolute nor `!`-led as `git credential-<value>`, found on PATH (gitcredentials(7)),
#: so a stored value names no release's directory and no pruned release can leave it dangling.
CREDENTIAL_PROGRAM = "git-credential-github-app"


def credential_helper(grants: Path, mode: str) -> str:
    """The one `credential.helper` value Praxis gives Git: the App helper by its Git name, reading
    `grants` in `mode`, resolved on the PATH of the process that runs Git."""
    return shlex.join([CREDENTIAL_PROGRAM.removeprefix("git-credential-"), "--config", str(grants),
                       "--mode", mode])


def helper_program(value: str, path: str | None = None) -> Path | None:
    """Pure but for the file system. The executable Git runs for a `credential.helper` value, found
    as Git finds it (a `!` shell snippet's first word, an absolute path, else `git-credential-<name>`
    on `path`, default this process's PATH), or None when there is none to run."""
    try:
        words = shlex.split(value.removeprefix("!"))
    except ValueError:
        return None
    if not words:
        return None
    program = words[0]
    if value.startswith("!") and "/" not in program:
        found = shutil.which(program, path=path)
    elif value.startswith("!") or Path(program).is_absolute():
        found = program if os.path.isfile(program) and os.access(program, os.X_OK) else None
    else:
        found = shutil.which("git-credential-" + program, path=path)
    return Path(found) if found else None


def kill_group(proc: subprocess.Popen[Any]) -> None:
    """SIGKILL the process group `proc` leads (`command` starts each child in its own session)."""
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)


def child_environment(extra: tuple[str, ...] = ()) -> dict[str, str]:
    """The allow-listed parent environment plus the named extra variables, for a step's child process.
    Git never prompts: a credential it cannot get fails the command instead of waiting on a terminal."""
    names = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP")
    return {**{name: os.environ[name] for name in (*names, *extra) if name in os.environ},
            "GIT_TERMINAL_PROMPT": "0"}


def credential_event(stderr: str) -> CredentialFailure | None:
    """Read the last valid failure from the credential helper's structured stderr events."""
    for line in reversed(stderr.splitlines()):
        prefix, separator, body = line.partition(": ")
        if not separator or prefix != "git-credential-github-app":
            continue
        parts = body.split()
        fields = dict(part.split("=", 1) for part in parts if "=" in part)
        if len(fields) != len(parts):
            continue
        with suppress(ValidationError):
            return CredentialFailure.model_validate(
                {"outcome": fields.get("outcome"), "reason": fields.get("reason")})
    return None


def credential_failure(exc: BaseException) -> CredentialFailure | None:
    """The credential refusal or failed mint behind a step's failure, whether a Git command's helper
    reported it (`CommandFailed.credential`) or this process minted the token itself
    (`nousergon_lib.github_app.mode_token`); None for any other failure."""
    if isinstance(exc, CommandFailed):
        return exc.credential
    if isinstance(exc, CredentialError):  # the helper's own sanitized pair; never the message
        return CredentialFailure(outcome=exc.outcome, reason=exc.reason)
    return None


#: How Git reports a push the remote refused for what was pushed (a protected-branch rule, a ruleset
#: or a pre-receive policy on the diff): the one mark that a failed push is the draft's, not the runner's.
REMOTE_REJECTED = "[remote rejected]"


def github_outage(exc: BaseException) -> GitHubOutage | None:
    """GitHub's own failure behind a step's failure (`GitHubError.outage`), raised here or reported
    by a child step (`CommandFailed.github`); None for any other failure."""
    if isinstance(exc, CommandFailed):
        return exc.github
    return exc.outage if isinstance(exc, GitHubError) else None


def runner_fault(exc: BaseException) -> bool:
    """Deterministic: whether a failure raised in Praxis's own step code is the runner's, so it says
    nothing about the draft. That is Praxis's own Git process failing (a fetch, a commit, or a push
    that never reached or never authenticated to the remote), the OS (a missing tool, a full disk),
    or GitHub's API refusing a call for its rate limit or failing on its side (`github_outage`).
    A push the remote refused for its content (`REMOTE_REJECTED`) is the draft's; a credential the
    helper refused or could not mint keeps its own codes (`credential_failure`); a provider's
    URLError is the model call's, never the runner's; a GitHub validation or permission refusal is
    the request's. A model route the router could not resolve, that could not be reached at all
    (`RouteUnavailable`, raised at the transport, `credit.read`), or whose provider answered with a
    server error, a rate limit or a refusal of the key (`provider_unavailable`), is the runner's, as
    is any other `RunnerUnavailable`. So is a landing gate that could not run for a host or network
    fault (`records.HOST_FAULT_GATE_CODES`: the package index unreachable), by the gate's typed reason
    code. Decided by where it failed, never by model text."""
    if github_outage(exc) is not None or isinstance(exc, RunnerUnavailable):
        return True
    if isinstance(exc, CommandFailed):
        return exc.reason_code in HOST_FAULT_GATE_CODES or (
            exc.program == "git" and exc.credential is None and REMOTE_REJECTED not in exc.detail)
    return isinstance(exc, OSError) and not isinstance(exc, urllib.error.URLError)


@contextmanager
def locked(path: Path) -> Generator[None, None, None]:
    # Parallel worker slots share one repository checkout; two concurrent fetches of one ref
    # fail on Git's own ref lock, so parent-repository Git commands take this lock in turn.
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


class WorkerProcess(Protocol):
    def poll(self) -> int | None: ...

    def send_signal(self, sig: int, /) -> None: ...


Worker = TypeVar("Worker", bound=WorkerProcess)


def configured_slots(counts: object, *, max_per_lane: int) -> list[str]:
    """Expand each configured lane into its worker slots in declaration order."""
    if not isinstance(counts, dict) or any(
        type(count) is not int or not 0 <= count <= max_per_lane
        for count in cast(dict[str, object], counts).values()
    ):
        raise ValueError(f"slots must map each lane to a count from 0 to {max_per_lane}")
    return [lane for lane, count in cast(dict[str, int], counts).items() for _ in range(count)]


def wake_workers(
    processes: Mapping[int, WorkerProcess], lanes: Mapping[int, str], *,
    ready: bool, agent_jobs: bool, awaiting_github: bool, agent_lanes: Collection[str],
    drafts: Callable[[str], bool], every: bool = False,
) -> int:
    """Signal the running slots intake left work for: every eligible slot when an item is claimable
    (`ready`) or an agent job is queued, and every slot on an idle tick that reached the ledger
    (`every`: an idle slot rests until woken, so this is its one fallback pass). A pull request
    awaiting GitHub needs one pass only, since any slot's pass settles every one of them
    (`Runner.reconcile`): when no slot was woken for work, it wakes the lowest-numbered running
    slot, never every slot."""
    woken = 0
    for slot, process in processes.items():
        lane = lanes.get(slot, "")
        if process.poll() is not None:
            continue
        if every:
            woken += signalled(process)
            continue
        if not (ready or (agent_jobs and lane in agent_lanes)):
            continue
        try:
            eligible = drafts(lane)
        except Exception:  # noqa: BLE001 - The worker will resolve its order before claiming.
            eligible = True
        if eligible:
            woken += signalled(process)
    if awaiting_github and not woken:
        woken = next((1 for _, process in sorted(processes.items())
                      if process.poll() is None and signalled(process)), 0)
    return woken


def signalled(process: WorkerProcess) -> bool:
    """Wake one slot (SIGUSR1); False when it exited between poll and signal (it is restarted)."""
    try:
        process.send_signal(signal.SIGUSR1)
    except (OSError, ValueError):
        return False
    return True


def start_workers(
    lanes: Mapping[int, str], processes: MutableMapping[int, Worker], started: MutableMapping[int, float], *,
    size_mib: object, room_bytes: int, restart_after_seconds: float, spawn: Callable[[int, str], Worker],
    clock: Callable[[], float] = monotonic,
) -> int:
    """Start eligible slots within the sampled memory allowance and count those held."""
    size_bytes = size_mib * 1024 * 1024 if type(size_mib) is int and size_mib > 0 else 0
    held = 0
    for slot, lane in lanes.items():
        process = processes.get(slot)
        if process is not None and process.poll() is None:
            continue
        if slot in started and clock() - started[slot] < restart_after_seconds:
            continue
        if not size_bytes or room_bytes < size_bytes:
            held += 1
            continue
        processes[slot] = spawn(slot, lane)
        started[slot] = clock()
        room_bytes -= size_bytes
    return held


def _counter(path: Path) -> int:
    """A cgroup v2 counter file: one whole line of decimal digits. Anything else, a truncated or
    signed value included, is unknown."""
    text = path.read_text()
    if re.fullmatch(r"[0-9]+\n", text) is None:
        raise ValueError(f"{path.name} is not a cgroup counter")
    return int(text)


def working_set(group: Path) -> int:
    """A cgroup's working set as kubelet and cAdvisor compute it for eviction: `memory.current`
    less the reclaimable `inactive_file` page cache in `memory.stat`. The stat is read before
    `memory.current`, so cache charged between the reads is counted, never credited. Unless the
    stat holds exactly one whole `inactive_file <digits>` line, all of `memory.current` counts."""
    try:
        stat = (group / "memory.stat").read_text()
    except OSError:
        stat = ""
    current = _counter(group / "memory.current")
    terminated, _, tail = stat.rpartition("\n")
    named = [row for row in terminated.split("\n") if row.split(" ", 1)[0] == "inactive_file"]
    whole = len(named) == 1 and tail.split(" ", 1)[0] != "inactive_file"
    found = re.fullmatch(r"inactive_file ([0-9]+)", named[0]) if whole else None
    return current if found is None else max(0, current - int(found[1]))


def own_cgroup(cgroup_root: Path, proc: Path) -> Path:
    """This process's cgroup v2 directory: the `0::` row of its `/proc/self/cgroup` under the
    mount. Raises OSError or StopIteration when either is unreadable or the row is missing."""
    rows = (proc / "self" / "cgroup").read_text().splitlines()
    line = next(row for row in rows if row.startswith("0::"))
    return cgroup_root / line.removeprefix("0::").strip("/")


def cpu_throttled_usec(cgroup_root: Path = Path("/sys/fs/cgroup"), proc: Path = Path("/proc")) -> int | None:
    """Microseconds the kernel has throttled this process's cgroup v2 under its `cpu.max`
    (systemd's `CPUQuota=`): the `throttled_usec` row of its `cpu.stat`. A missing file, row or
    field, or a malformed one, is unknown: None, never 0."""
    try:
        stat = (own_cgroup(cgroup_root, proc) / "cpu.stat").read_text()
    except (OSError, ValueError, StopIteration):
        return None
    found = re.search(r"(?m)^throttled_usec ([0-9]+)$", stat)
    return None if found is None else int(found[1])


def memory_room(cgroup_root: Path = Path("/sys/fs/cgroup"), proc: Path = Path("/proc")) -> int:
    """Bytes a new slot may use: the least headroom of this process's cgroup v2 and each ancestor
    that sets `memory.max` (systemd's `MemoryMax=` on the service or its `Slice=`), less its
    `working_set`, bounded by the kernel's `MemAvailable`. Unknown is no room."""
    try:
        group = own_cgroup(cgroup_root, proc)
        found = re.search(r"(?m)^MemAvailable:[ \t]+([0-9]+) kB$", (proc / "meminfo").read_text())
        if found is None:
            return 0
        room = int(found[1]) * 1024
        while group.is_relative_to(cgroup_root) and group != cgroup_root:
            if not group.is_dir():
                return 0  # A mapped group that is not mounted is unknown, never unlimited.
            path = group / "memory.max"
            if path.exists() and path.read_text() != "max\n":
                room = min(room, _counter(path) - working_set(group))
            group = group.parent
        return max(0, room)
    except (OSError, ValueError, StopIteration):
        return 0


#: How long a slot rests after each pass outcome: None waits for serve's wake, so an idle slot never
#: contacts the ledger on a rhythm of its own; a number is a fixed pause (a setup hold, a cooldown
#: after an error, or a rest while the host's gate permits stay taken, so a slot does not claim
#: straight into the same queue).
PAUSES: dict[str, float | None] = {"idle": None, "disabled": None, "budget_stop": None,
                                   "setup_hold": 900.0, "error": 60.0, "gate_busy": 300.0}


#: A pass's outcome and when GitHub said to call again (epoch seconds), after a pass it rate-limited.
Rested = tuple[str, float]


def work(cycle: Callable[[], str | Rested], *, lane: str, stop: Callable[[], bool],
         wait: Callable[[float | None], object], clear: Callable[[], None],
         log: Callable[[str, dict[str, object]], None], clock: Callable[[], float] = time) -> None:
    """One worker slot: run a claim pass, then the next at once when it carried work, or rest per
    `PAUSES`. `clear` runs before each pass, so a wake sent during a pass ends the rest after it; `stop` is
    read again after each clear.
    A pass that names GitHub's retry time sets a deadline no wake ends: until it, the slot only waits
    (a wake re-arms the wait), so no pass calls GitHub before GitHub said to; only `stop` ends it
    sooner. A failed pass records a summary and logs a masked traceback."""
    deadline: float | None = None
    while not stop():
        # Shutdown sets STOP then WAKE; a clear can discard that wake, so STOP is read again after
        # every clear, before any wait or pass, and a shutdown never waits out a rest.
        clear()
        if stop():
            break
        if deadline is not None and (left := deadline - clock()) > 0:
            wait(left)
            continue
        deadline = None
        fields: dict[str, object] = {}
        until: float | None = None
        try:
            answer = cycle()
            outcome, until = (answer, None) if isinstance(answer, str) else answer
        except Exception as exc:
            trace = masked("".join(traceback.format_exception(exc)))
            logging.getLogger(__name__).exception(
                "Claim pass failed in lane %s\n%s", lane, trace, exc_info=False,
            )
            outcome, fields["error"] = "error", failure_summary(exc)
        log(outcome, fields)
        rest = PAUSES.get(outcome)
        if until is not None:
            deadline = until
            rest = max(rest or 0.0, until - clock())
        if outcome in PAUSES or until is not None:
            wait(rest)


#: Where Linux names this machine and this boot, and each process's start time (`proc(5)`).
MACHINE_ID, BOOT_ID, PROC = Path("/etc/machine-id"), Path("/proc/sys/kernel/random/boot_id"), Path("/proc")


def _started(pid: int, proc: Path = PROC) -> str | None:
    """A process's start time in clock ticks since boot (`/proc/<pid>/stat` field 22), or None when no
    such process runs or its stat is unreadable. With the boot, it tells a pid's process from any
    later one that reuses the number."""
    try:
        stat = (proc / str(pid) / "stat").read_text()
    except OSError:
        return None
    fields = stat[stat.rfind(")") + 2:].split()
    return fields[19] if len(fields) > 19 and fields[19].isdigit() else None


def process_identity(pid: int | None = None, *, machine: Path = MACHINE_ID, boot: Path = BOOT_ID,
                     proc: Path = PROC) -> str:
    """`<machine id>:<boot id>:<pid>:<start time>` of process `pid` (this one by default), the
    holder a claim records (`Ledger.claim`), or "" where any part is unreadable: such a claim is
    never judged gone (`identity_alive`) and waits for its lease, as every claim did before."""
    pid = os.getpid() if pid is None else pid
    try:
        parts = [machine.read_text().strip(), boot.read_text().strip(), str(pid), _started(pid, proc)]
    except OSError:
        return ""
    return ":".join(cast(list[str], parts)) if all(parts) else ""


def identity_alive(identity: str, *, machine: Path = MACHINE_ID, boot: Path = BOOT_ID,
                   proc: Path = PROC) -> bool | None:
    """Whether the process `identity` (`process_identity`) still runs: False only when provably
    gone, on this machine (another boot, or no process with that pid and start time now); None when
    it cannot be known here (another machine, an unreadable or empty identity), never gone."""
    held = identity.split(":")
    if len(held) != 4 or not held[2].isdigit():
        return None
    try:
        here, now = machine.read_text().strip(), boot.read_text().strip()
    except OSError:
        return None
    if not here or held[0] != here:
        return None
    return held[1] == now and _started(int(held[2]), proc) == held[3]


def phase_line(name: str, seconds: float | None = None) -> str:
    """Pure. A GATE_PHASE line: `name` started, or ended after `seconds`."""
    return f"praxis-gate: phase {name} {'started' if seconds is None else f'{seconds:.3f}'}"


def gate_run_fields(outcome: str, phases: Mapping[str, object], *, run_s: float, wait_s: float,
                    timed_out: str = "") -> str:
    """Pure. A gate run's one `gate_run` line: its outcome, each phase's seconds (`<name>_s` in
    `phases`, `-` for one that did not run), its run's seconds and its permit wait, in the
    `key=value` form of the draft step's line (`credit_tools.StepTimes.fields`). A run killed at
    the deadline names the phase it was in (`timed_out`), whose seconds are those it had run."""

    def shown(value: object) -> str:
        return f"{value:.1f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "-"
    return " ".join([f"outcome={outcome}",
                     *(f"{name}_s={shown(phases.get(f'{name}_s'))}" for name in GATE_PHASES),
                     f"run_s={run_s:.1f}", f"wait_s={wait_s:.1f}",
                     *([f"timed_out={timed_out}"] if timed_out else [])])
