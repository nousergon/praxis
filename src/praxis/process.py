"""Minimal child environments; runner credentials never pass through by default."""
import fcntl
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

TAIL_LINES = 8
TAIL_CHARS = 600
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


def failure_tail(text: str) -> str:
    """The last lines of a failed child's stderr, credentials masked, bounded for one log line.

    Masking runs over the whole stream before it is cut, so a secret is never split
    by the bound into an unmasked fragment.
    """
    text = _ANSI.sub("", text)
    for pattern, replacement in _SECRETS:
        text = pattern.sub(replacement, text)
    text = _OPAQUE.sub(_opaque, text)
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


def failure_summary(text: str) -> str:
    """Classify child stderr without forwarding provider text, prompts or traceback source."""
    lines = text.rstrip().splitlines()
    name, _, detail = (lines[-1] if lines else "").partition(":")
    kind = name.rsplit(".", 1)[-1]
    if kind == "Refusal" and name in ("Refusal", "praxis.process.Refusal"):
        # Praxis's own fixed message; still masked and bounded like any child text.
        message = failure_tail(detail.strip())[:REFUSAL_CHARS]
        return f"Refusal: {message}" if message else kind
    if kind not in {"JSONDecodeError", "HTTPError", "URLError", "ValueError", "TypeError",
                    "KeyError", "RuntimeError", "CommandFailed", "TimeoutError",
                    "TimeoutExpired", "PermissionError", "FileNotFoundError", "OSError"}:
        return "unclassified child failure"
    if kind == "JSONDecodeError":
        position = re.search(r": line ([0-9]{1,9}) column ([0-9]{1,9}) \(char [0-9]{1,9}\)$", detail)
        if position:
            return f"{kind} line={position[1]} column={position[2]}"
    if kind == "CommandFailed":
        # Praxis's own message names the program and its exit status; the stderr tail after
        # them is a child's output and is not forwarded.
        failed = re.match(r" adapter command failed: ([A-Za-z0-9_.+-]{1,64}) exited (-?[0-9]{1,4})\b", detail)
        if failed:
            return f"{kind}: {failed[1]} exited {failed[2]}"
    if kind == "HTTPError":
        status = re.match(r" HTTP Error ([1-5][0-9]{2}):", detail)
        if status:
            return f"{kind} status={status[1]}"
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


def child_environment(extra: tuple[str, ...] = ()) -> dict[str, str]:
    names = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP")
    return {name: os.environ[name] for name in (*names, *extra) if name in os.environ}


def sandbox_command(argv: list[str], tree: Path, runtime_paths: list[Path]) -> list[str]:
    """Linux check executor: no network/host home, read-only runtimes, writable worktree.

    Runtime paths are operator-supplied dependency installations, never model tool arguments.
    A missing/unusable bwrap is a refusal before drafting, not an unsandboxed fallback.
    """
    pointer = tree / ".git"
    if tree.is_symlink() or pointer.is_symlink() or not pointer.is_file():
        raise ValueError("invalid worktree metadata")
    roots = [Path(p) for p in ("/usr", "/bin", "/lib", "/lib64") if Path(p).exists()]
    for path in runtime_paths:
        path = path.resolve()
        if (not path.is_dir() or path == Path("/opt").resolve()
                or path.is_relative_to(Path.home()) or Path.home().is_relative_to(path)
                or path.is_relative_to(Path("/etc").resolve())):
            raise ValueError("unsafe check runtime mount")
        roots.append(path)
    command = ["bwrap", "--unshare-all", "--die-with-parent", "--clearenv"]
    for path in roots:
        command += ["--ro-bind", str(path), str(path)]
    return [*command, "--bind", str(tree.resolve()), "/workspace",
            "--ro-bind", str(pointer), "/workspace/.git", "--chdir", "/workspace",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--", *argv]


@contextmanager
def locked(path: Path) -> Iterator[None]:
    # Parallel worker slots share one repository checkout; two concurrent fetches of one ref
    # fail on Git's own ref lock, so parent-repository Git commands take this lock in turn.
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
