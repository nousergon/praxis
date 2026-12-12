"""Minimal child environments; runner credentials never pass through by default."""
import fcntl
import os
import re
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import praxis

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


#: The longest refusal message a failure summary forwards.
REFUSAL_CHARS = 200
#: Programs whose failed stderr tail a failure summary forwards: Praxis's own tools, never a model CLI.
FORWARDED_STDERR = frozenset({"git"})
#: A traceback frame: Python writes the raising file and line before the exception's own line.
_FRAME = re.compile(r'^\s*File "(?P<path>[^"]+)", line [0-9]{1,9}(?:, in .*)?$')
_TRACEBACK = "Traceback (most recent call last):"


def _raised_in_praxis(lines: list[str]) -> bool:
    """True when the final traceback's deepest frame is a file in the installed praxis package.

    A builtin exception such as ValueError prints only its class, so the text does not say where
    it was raised. The frame does: Praxis's own code raises a fixed operator-written message, while
    a provider or child frame (stdlib json, a `-c` script, an agent CLI) may carry their text. The
    installed package directory decides ownership, never a path segment: a host user or venv named
    praxis puts third-party frames under a path that merely contains "praxis".
    """
    start = max((n for n, line in enumerate(lines) if line.startswith(_TRACEBACK)), default=0)
    for line in reversed(lines[start:]):
        frame = _FRAME.match(line)
        if frame:
            raw = frame["path"]
            if raw.startswith("<") and raw.endswith(">"):  # <string>, <stdin>: never a package file.
                return False
            try:
                path = Path(raw).resolve()
            except (OSError, RuntimeError, ValueError):
                return False
            return path.is_relative_to(PACKAGE_DIR)
    return False


def failure_summary(text: str) -> str:
    """Classify child stderr without forwarding provider text, prompts or traceback source; an
    exception the traceback shows was raised in praxis keeps its own fixed message, masked and
    bounded like a Refusal's."""
    lines = text.rstrip().splitlines()
    name, _, detail = (lines[-1] if lines else "").partition(":")
    kind = name.rsplit(".", 1)[-1]
    if kind == "Refusal" and name in ("Refusal", "praxis.process.Refusal"):
        # Praxis's own fixed message; still masked and bounded like any child text.
        message = failure_tail(detail.strip())[:REFUSAL_CHARS]
        return f"Refusal: {message}" if message else kind
    if kind == "GateCouldNotRun" and name not in ("GateCouldNotRun", "praxis.process.GateCouldNotRun"):
        return "unclassified child failure"
    if kind not in {"JSONDecodeError", "HTTPError", "URLError", "GitHubError", "ValueError", "TypeError",
                    "KeyError", "RuntimeError", "CommandFailed", "GateCouldNotRun", "TimeoutError",
                    "TimeoutExpired", "PermissionError", "FileNotFoundError", "OSError"}:
        return "unclassified child failure"
    if kind == "JSONDecodeError":
        position = re.search(r": line ([0-9]{1,9}) column ([0-9]{1,9}) \(char [0-9]{1,9}\)$", detail)
        if position:
            return f"{kind} line={position[1]} column={position[2]}"
    if kind in ("CommandFailed", "GateCouldNotRun"):
        # Praxis's own message names the program and its exit status. The stderr tail after them
        # is a child's output: forwarded only for a program in FORWARDED_STDERR, or for the
        # operator's landing gate, whose report is why it could not judge the draft.
        failed = re.match(r" adapter command failed: ([A-Za-z0-9_.+-]{1,64}) exited (-?[0-9]{1,4})\b", detail)
        if failed:
            tail = detail[failed.end():].removeprefix(":").strip()
            forwarded = kind == "GateCouldNotRun" or failed[1] in FORWARDED_STDERR
            return f"{kind}: {failed[1]} exited {failed[2]}" + (
                f": {failure_tail(tail)}" if forwarded and tail else "")
    if kind == "HTTPError":
        status = re.match(r" HTTP Error ([1-5][0-9]{2}):", detail)
        if status:
            return f"{kind} status={status[1]}"
    if kind == "GitHubError":
        status = re.match(r" HTTP ([1-5][0-9]{2})$", detail)
        return f"{kind} status={status[1]}" if status else kind
    if _raised_in_praxis(lines):
        # Praxis's own fixed message (e.g. "stdout over limit: 1048577 bytes"); masked and bounded.
        message = failure_tail(detail.strip())[:REFUSAL_CHARS]
        return f"{kind}: {message}" if message else kind
    return kind


class CommandFailed(RuntimeError):
    """A child command exited non-zero; the message says which program, its status and why.

    The detail is the child's stderr tail with credentials masked (`failure_tail`), so a
    journal line built from it names the cause instead of a bare exception type.
    """

    def __init__(self, program: str, returncode: int, detail: str) -> None:
        self.program, self.returncode, self.detail = program, returncode, detail
        #: The child's stdout tail, for a caller that reads a verdict there; never in the message.
        self.output = ""
        super().__init__(f"adapter command failed: {program} exited {returncode}"
                         + (f": {detail}" if detail else ""))


class GateCouldNotRun(CommandFailed):
    """The route's landing gate exited with neither green (0) nor red (1): it could not judge the
    draft, a chain error. Its stderr tail is the operator's gate's own report of why, so a failure
    summary forwards it, masked and bounded, and the chain-error record names the cause
    (2026-12-09: alpha-engine-config#14276 recorded only "CommandFailed: python exited 2")."""


#: The landing gate's start contract. A route's `check` command may queue for its host first (a
#: host-wide permit); it writes this line on stderr once it starts judging. The gate's own time
#: limit is charged from that line, the wait only against the step's deadline (2026-12-11: gates
#: queued for one of the host's permits timed out on time they spent waiting, never running).
GATE_STARTED = "praxis-gate: started"
#: The gate's exit status when its host gave up queueing (EX_TEMPFAIL): it never started.
GATE_NOT_STARTED = 75


class GateNotStarted(RuntimeError):
    """The landing gate never started: still queued for its host at the step's deadline, or its
    host gave up queueing (GATE_NOT_STARTED). It judged nothing, so it is neither a red verdict,
    a gate that ran out of its own time, nor a gate that could not run."""


def child_environment(extra: tuple[str, ...] = ()) -> dict[str, str]:
    names = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP")
    return {name: os.environ[name] for name in (*names, *extra) if name in os.environ}


@contextmanager
def locked(path: Path) -> Generator[None, None, None]:
    # Parallel worker slots share one repository checkout; two concurrent fetches of one ref
    # fail on Git's own ref lock, so parent-repository Git commands take this lock in turn.
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
