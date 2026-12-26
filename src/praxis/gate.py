"""Read and execute the landing gate using a repository's trusted base."""

from __future__ import annotations

import ast
import fcntl
import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import chdir, contextmanager, redirect_stdout
from dataclasses import dataclass, field
from fnmatch import fnmatch
from itertools import chain
from pathlib import Path
from time import monotonic, sleep
from typing import IO, TYPE_CHECKING, Protocol, cast
from xml.etree import ElementTree

from nousergon_lib.agent_heartbeat import log
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from pydantic import TypeAdapter, ValidationError

from praxis import publication, sandbox
from praxis.process import (
    GATE_NOT_STARTED,
    GATE_STARTED,
    child_environment,
    failure_summary,
    failure_tail,
    gate_run_fields,
    masked,
    phase_line,
    release_tools,
)
from praxis.records import GATE_DOCUMENT, GateHost, json_sequence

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


def module_name(path: str) -> str:
    """Pure. The dotted import name of a Python file: `src/pkg/mod.py` is `pkg.mod`, a package's
    `__init__.py` is the package."""
    parts = list(Path(path).with_suffix("").parts)
    if parts[:1] == ["src"]:
        parts = parts[1:]
    if parts[-1:] == ["__init__"]:
        parts = parts[:-1]
    return ".".join(parts)


def touched_tests(
    changed: list[str], exists: Callable[[str], bool], sources: Mapping[str, str],
    roots: tuple[str, ...] = (),
) -> list[str]:
    """Pure and static: the tests a draft touches. Every changed test module, the existing
    `test_<module>.py` beside, or under tests/ for, each changed module, and each test module in
    `sources` (path to text) that imports a changed module (added, modified or deleted) or anything
    under it, by any spelling `import a.b`, `from a.b import c` or `from a import b` resolves to; a
    test whose text does not parse is kept (unknown is never green). Only direct imports count: a
    test that imports a module that imports the changed one is selected by neither rule.

    `roots` restricts discovery to the directories collected by the repository's CI. 2026-12-24 (PR
    #206 review): deleting `run.py`, whose tests live in `test_runner.py`, selected no test by file
    name; 2026-12-24: a draft changed a module's signature and its own test, and another test that
    imports the module, never run, failed in the repository's CI after a green gate."""
    python = [path for path in changed if path.endswith(".py")]
    tests: set[str] = set()
    for path in python:
        name = Path(path)
        if name.name.startswith("test_"):
            tests.add(path)
        else:
            tests.update(
                t for t in (str(name.with_name("test_" + name.name)), f"tests/test_{name.name}") if exists(t)
            )
    modules = (module_name(p) for p in python if not Path(p).name.startswith("test_"))
    touched = {name for name in modules if name}

    def hits(name: str) -> bool:
        return any(name == t or name.startswith(t + ".") for t in touched)

    for path, text in sorted(sources.items()) if touched else ():
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tests.add(path)
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            else:
                continue
            if any(map(hits, names)):
                tests.add(path)
                break
    return sorted(t for t in tests if not roots or t.startswith(roots))


#: Where basedpyright keeps the errors a repository has accepted, unless its configuration says.
DEFAULT_BASELINE = ".basedpyright/baseline.json"


@dataclass(frozen=True)
class Declared:
    """What a repository declares at its trusted base that the `tests` step reads (`declared`): whether
    it configures ruff (`[tool.ruff]`, `ruff.toml` or `.ruff.toml`), the Python it type-checks for
    (`[tool.basedpyright] pythonVersion`, "" for uv's own choice from `requires-python`), and its
    basedpyright configuration (`[tool.basedpyright]`, None when it type-checks with none) with the
    baseline file that configuration names, and the pinned source archive URLs it declares itself
    (`sources`, `declared_sources`): the hosts the base chose, so only their outage is the host's."""

    ruff: bool
    python: str
    types: Json | None = None
    baseline: str = DEFAULT_BASELINE
    sources: frozenset[str] = frozenset()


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
    files = subprocess.run(["git", "ls-tree", "--name-only", base, "--", *RUFF_CONFIG_FILES],
                           capture_output=True, text=True, check=True, timeout=60).stdout.split()
    types = cast(Json, tool["basedpyright"]) if isinstance(tool.get("basedpyright"), dict) else None
    python = (types or {}).get("pythonVersion")
    baseline = (types or {}).get("baselineFile")
    return Declared(ruff="ruff" in tool or bool(files), python=python if isinstance(python, str) else "",
                    types=types, baseline=baseline if isinstance(baseline, str) else DEFAULT_BASELINE,
                    sources=declared_sources(project))


def declared_sources(project: Json) -> frozenset[str]:
    """Pure. Each direct-reference URL, pin included, a `pyproject.toml` declares anywhere a draft's
    install reads one (its dependencies, every extra, its build requirements); an entry that is no
    requirement declares none."""
    table = cast(Json, project.get("project") or {})
    extras = cast(Json, table.get("optional-dependencies") or {})
    texts = [*cast(list[object], table.get("dependencies") or []),
             *(text for group in extras.values() for text in cast(list[object], group or [])),
             *cast(list[object], cast(Json, project.get("build-system") or {}).get("requires") or [])]
    found: set[str] = set()
    for text in texts:
        try:
            url = Requirement(str(text)).url
        except InvalidRequirement:
            continue
        if url:
            found.add(url)
    return frozenset(found)


def type_checked(paths: Sequence[str], config: Json) -> list[str]:
    """Pure. The paths a basedpyright configuration checks: under one of its `include` entries
    (default the whole repository) and matching none of its `exclude` patterns (a `**/` prefix
    matches at any depth), as its own run over the project would."""
    include = [str(i).rstrip("/") for i in cast(list[object], config.get("include") or ["."])]
    exclude = [str(e).rstrip("/") for e in cast(list[object], config.get("exclude") or [])]

    def under(path: str, entry: str) -> bool:
        return entry in (".", "") or path == entry or path.startswith(entry + "/") or fnmatch(path, entry)

    def excluded(path: str, pattern: str) -> bool:
        tail = pattern.removeprefix("**/")
        parts = Path(path).parts
        spans = ("/".join(parts[i:j]) for i in range(len(parts)) for j in range(i + 1, len(parts) + 1))
        return under(path, pattern) or (tail != pattern and any(fnmatch(span, tail) for span in spans))
    return [p for p in paths
            if any(under(p, i) for i in include) and not any(excluded(p, e) for e in exclude)]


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


def junit_failed(report: Path) -> bool:
    """Whether pytest's JUnit report counts a failure or an error (a module it could not collect
    is an error). A report that is missing or unreadable is a step that could not run, never a pass."""
    try:
        suites = ElementTree.parse(report).getroot().iter("testsuite")
        return any(int(suite.get("failures", "0")) + int(suite.get("errors", "0")) for suite in suites)
    except (OSError, ElementTree.ParseError, ValueError) as exc:
        raise GateCouldNotRun(f"pytest wrote no readable JUnit report: {type(exc).__name__}",
                              "gate_step_failed", step="tests") from exc


def failing_tests(report: Path) -> dict[str, str]:
    """Each failed or errored test in pytest's JUnit report (`junit_family=xunit1`, which names each
    test's file): its id, to its dotted address. A module that could not be collected is its file.
    Empty when the report cannot be read or a failure in it cannot be identified: nothing is known."""
    found: dict[str, str] = {}
    try:
        cases = list(ElementTree.parse(report).getroot().iter("testcase"))
    except (OSError, ElementTree.ParseError, ValueError):
        return {}
    for case in cases:
        if case.find("failure") is None and case.find("error") is None:
            continue
        file, name, owner = case.get("file"), case.get("name"), case.get("classname", "")
        if not file or not name:
            return {}
        classes = owner.removeprefix(file.removesuffix(".py").replace("/", ".")).strip(".")
        parts = [file, *(classes.split(".") if classes else []), name] if owner else [file]
        found["::".join(parts)] = owner or name
    return found


@contextmanager
def checkout(rev: str, parent: Path) -> Generator[Path, None, None]:
    """`rev`'s tracked files in a new directory under `parent`, removed afterwards, through an index
    of its own: the draft's checkout, index and worktree list are untouched."""
    with tempfile.TemporaryDirectory(prefix="base-", dir=parent) as directory:
        root = Path(directory) / "tree"
        env = {**child_environment(()), "GIT_INDEX_FILE": str(Path(directory) / "index")}
        for argv in (["git", "read-tree", rev], ["git", "checkout-index", "-a", f"--prefix={root}/"]):
            subprocess.run(argv, capture_output=True, check=True, timeout=120, env=env)
        yield root


def passed(steps: list[str], properties: Json | None = None, tests: Sequence[str] = (),
           checks: Sequence[str] = ()) -> Json:
    """Pure. A green gate document (praxis `records.GatePassed`), with the test modules it ran green and
    the static checks it ran."""
    return {"outcome": "green", "steps": steps, "tests": list(tests), "checks": list(checks),
            "properties": properties or {}}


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
#: What uv reads to reach the package index the host allows (its proxy, CA bundle and index), in the
#: one step that runs no code from the draft or its dependencies (`GateRunner.install`).
INDEX_ENVIRONMENT = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy",
                     "SSL_CERT_FILE", "SSL_CERT_DIR", "UV_DEFAULT_INDEX", "UV_INDEX", "UV_INDEX_URL",
                     "UV_NATIVE_TLS")
#: The tail of a red check's output the writer gets back to repair, masked (`process.masked`).
RED_OUTPUT_CHARS = 4000
#: The sandbox every draft-written line runs in: bubblewrap, the host's system package (every flag
#: used here exists in 0.10), never a guard of our own. Missing, or unable to make its namespaces,
#: the step could not run; it never runs unsandboxed.
BWRAP = "bwrap"
#: The host directories a sandboxed command sees, read only (a merged-/usr host links /bin and /lib
#: into /usr); home, the state root and every other draft are absent.
SYSTEM_DIRS = ("/usr", "/etc", "/bin", "/sbin", "/lib", "/lib64", "/lib32")
#: The whole environment of a sandboxed command, beside its virtualenv's: no variable of the worker's
#: reaches it, and uv inside is offline with a cache of its own on the sandbox's tmpfs. The checkout's
#: Git metadata is not mounted, so a version read from Git (setuptools-scm, hatch-vcs) takes the
#: standard override.
SANDBOX_ENVIRONMENT = {"HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8", "GIT_TERMINAL_PROMPT": "0",
                       "PIP_NO_INDEX": "1", "UV_OFFLINE": "1", "UV_NO_CONFIG": "1",
                       "UV_CACHE_DIR": "/tmp/uv-cache", "UV_LINK_MODE": "copy",
                       "SETUPTOOLS_SCM_PRETEND_VERSION": "0.0.0"}
#: Bubblewrap's `--json-status-fd` stream: one JSON object per event, the last naming the command's
#: `exit-code` once the command it started has exited (none when bubblewrap itself failed).
BWRAP_STATUS: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])
#: A draft may not change the configuration that judges it: the files that carry ruff's.
RUFF_CONFIG_FILES = frozenset({"ruff.toml", ".ruff.toml"})
#: ... and the type checker's: its own file, its `pyproject.toml` tables, and its baseline by default.
TYPE_CONFIG_FILES = frozenset({"pyrightconfig.json"})
TYPE_TABLES = ("basedpyright", "pyright")


def sandboxed(argv: Sequence[str], *, cwd: Path, writable: Sequence[Path], readable: Sequence[Path],
              env: dict[str, str], status_fd: int, bwrap: str = BWRAP) -> list[str]:
    """Pure. `argv` under bubblewrap: every namespace unshared (no network, its own PID, IPC and UTS
    namespaces), killed with its parent, in a new session, with a cleared environment set to `env`;
    the system directories, `readable` and a fresh /proc and /dev read only beside a tmpfs /tmp,
    and only `writable` writable. Bubblewrap writes the command's exit status to `status_fd`."""
    args = [bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--json-status-fd", str(status_fd)]
    for directory in SYSTEM_DIRS:
        args += ["--ro-bind-try", directory, directory]
    args += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for path in readable:
        args += ["--ro-bind", str(path), str(path)]
    for path in writable:
        args += ["--bind", str(path), str(path)]
    for key, value in sorted(env.items()):
        args += ["--setenv", key, value]
    return [*args, "--chdir", str(cwd), "--", *argv]


def sandbox_refusal(bwrap: str = BWRAP) -> str:
    """Why this host cannot sandbox the `tests` step, or "": bubblewrap is not installed, or cannot
    create user namespaces for this identity (as under a hardened unit). `praxis qualify` reads it."""
    if shutil.which(bwrap) is None:
        return f"{bwrap} (bubblewrap) is not installed"
    try:
        probe = subprocess.run([bwrap, "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/", "true"],
                               capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{bwrap} could not run: {type(exc).__name__}"
    return ("" if probe.returncode == 0 else
            f"user namespaces are unavailable: {bwrap} --unshare-all failed: {failure_tail(probe.stderr)}")


def run_sandboxed(argv: list[str], *, timeout: int, cwd: Path, writable: Sequence[Path],
                  readable: Sequence[Path], env: dict[str, str],
                  ) -> tuple[subprocess.CompletedProcess[str], int | None, int | None]:
    """`argv` in the sandbox (`sandboxed`), between reads of the oom_kill counter, as
    `run_gate_step`. Only a status bubblewrap reports for the command it started is the command's:
    bubblewrap's own failure (it exits 1 too) is the runner's, raised, never red."""
    bwrap = shutil.which(BWRAP)
    if bwrap is None:
        raise GateCouldNotRun(f"{BWRAP} (bubblewrap) is not installed; the tests step never runs unsandboxed",
                              "gate_step_failed", step="tests")
    read, write = os.pipe()
    try:
        command = sandboxed(argv, cwd=cwd, writable=writable, readable=readable, env=env,
                            status_fd=write, bwrap=bwrap)
        before = oom_kill_count()
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False,
                                    env={"PATH": os.environ.get("PATH", os.defpath)}, pass_fds=(write,))
        finally:
            os.close(write)
        after = oom_kill_count()
        status = os.read(read, 65536).decode(errors="replace")
    finally:
        os.close(read)
    codes = [event["exit-code"] for event in json_sequence(status, BWRAP_STATUS)[0] if "exit-code" in event]
    if not codes or not isinstance(codes[-1], int):
        raise GateCouldNotRun("the sandbox could not start the step: " + failure_tail(result.stderr),
                              "gate_step_failed", step="tests")
    return subprocess.CompletedProcess(argv, codes[-1], result.stdout, result.stderr), before, after


def judging_config_changed(base: str, changed: Sequence[str], repository: Declared) -> list[str]:
    """The changed files (deleted ones included) that alter the configuration judging the draft:
    for ruff, any `ruff.toml` or `.ruff.toml` and a `pyproject.toml` whose `[tool.ruff]` differs from
    the base's; for basedpyright, a `pyrightconfig.json`, a `pyproject.toml` whose `[tool.basedpyright]`
    or `[tool.pyright]` differs, and a baseline that grew for any (file, rule) (one that only shrinks
    records errors the draft fixed, as the repository's CI asks). The trusted base's configuration
    judges, so a draft cannot loosen what judges it."""
    typed = repository.types is not None
    tables = (["ruff"] if repository.ruff else []) + (list(TYPE_TABLES) if typed else [])
    files = (RUFF_CONFIG_FILES if repository.ruff else frozenset[str]()) | (
        TYPE_CONFIG_FILES if typed else frozenset[str]())

    def table(rev: str, path: str, name: str) -> object:
        try:
            return cast(Json, tomllib.loads(shown(rev, path)).get("tool") or {}).get(name)
        except tomllib.TOMLDecodeError:
            return "invalid"
    return [path for path in changed if Path(path).name in files
            or (Path(path).name == "pyproject.toml" and any(table(base, path, t) != table("HEAD", path, t)
                                                         for t in tables))
            or (typed and path == repository.baseline
                and baseline_grew(shown(base, path), shown("HEAD", path)))]


def shown(rev: str, path: str) -> str:
    """A file's text at `rev`, "" where it does not exist."""
    try:
        return command(["git", "show", f"{rev}:{path}"])
    except subprocess.CalledProcessError:
        return ""


def baseline_grew(before: str, after: str) -> bool:
    """Pure. Whether a basedpyright baseline (`{"files": {path: [{"code": ...}]}}`) records more of
    any (file, rule) after than before. An unreadable baseline counts as grown: it judges nothing."""
    def counts(text: str) -> Counter[tuple[str, str]] | None:
        if not text.strip():
            return Counter()
        try:
            files = cast(Json, json.loads(text)).get("files")
        except (ValueError, AttributeError):
            return None
        if not isinstance(files, dict):
            return None
        return Counter((str(path), str(cast(Json, e).get("code")))
                       for path, errors in cast(Json, files).items()
                       for e in cast(list[object], errors if isinstance(errors, list) else [])
                       if isinstance(e, dict))
    old, new = counts(before), counts(after)
    return new is None or old is None or any(n > old[k] for k, n in new.items())


def shrunk(before: str, after: str, root: Path, path: str) -> None:
    """Write `after`, the baseline basedpyright rewrote outside CI (its default `--baselinemode=auto`
    drops the entries a run no longer produces, and never adds one), at its repository `path` under
    `root` when it records fewer errors than `before` and more of none (`baseline_grew`), and only
    inside `root`."""
    to = root / path
    if after != before and not baseline_grew(before, after) and to.resolve().is_relative_to(root.resolve()):
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_text(after)


#: How many links `GateRunner.readable` follows from a virtualenv's interpreter to its installation.
MAX_LINKS = 8
#: The extras the draft is installed with when its route names none.
DEFAULT_EXTRAS = ("dev",)
#: The index the networked install uses when the operator's environment names none.
PYPI = "https://pypi.org/simple"
#: A backstop on one downloaded source archive (the largest routed dependency is under 1 MiB).
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
#: A source archive's pin: PEP 508 direct references carry it as the URL's fragment.
PIN = re.compile(r"sha256=([0-9a-f]{64})")


#: uv's own signals that the package index could not be reached, each a `Caused by:` line under its
#: `error: Failed to fetch` (probed on uv 0.11, which exits 2 for them): a transport failure (a
#: timeout, a refused, reset or closed connection, a DNS or proxy tunnel failure, retries spent) or
#: the index answering 5xx or 429. Any of them is the host's or the network's (`gate_index_unreachable`),
#: whatever else the output says: a resolution reached over a failed fetch proves nothing.
INDEX_UNREACHABLE = re.compile(
    r"error sending request|timed out|tcp connect error|connection (refused|reset|closed)|dns error"
    r"|tunnel error|request failed after \d+ retr|HTTP status server error \(5\d\d|\(429 Too Many Requests\)",
    re.IGNORECASE)
#: uv's own signal that the requirements do not resolve on a reachable index (a package or version
#: that does not exist, no wheel, a conflict; uv exits 1): the draft's, never the runner's.
UNRESOLVABLE = re.compile(r"No solution found when resolving dependencies")


#: A URL in text, shown in a finding by scheme and host only (`bare_url`).
URL_IN_TEXT = re.compile(r"[a-z][a-z0-9+.-]*://[^\s'\"<>]+", re.IGNORECASE)


def bare_url(url: str) -> str:
    """Pure. `url` as scheme and host only: userinfo, path, query and fragment may each carry a
    credential (a signed query, a path-based entitlement token), so none reaches a recorded finding."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = (parts.hostname or "") + (f":{parts.port}" if parts.port else "")
    except ValueError:
        return "<unparsable URL>"
    return urllib.parse.urlunsplit((parts.scheme, host, "", "", ""))


def fetch_failure(exc: BaseException) -> str:
    """Pure. Why a fetch failed, by type and status only, never the exception's own text (which can
    echo the address it was asked for): `HTTPError 503`, `URLError (gaierror)`, `TimeoutError`."""
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTPError {exc.code}"
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, BaseException):
        return f"URLError ({type(exc.reason).__name__})"
    return type(exc).__name__


class DependencyRefused(ValueError):
    """Dependency data in the draft the gate will not fetch: not a PEP 508 requirement, or a URL
    that is not https and pinned by `#sha256=`; or requirements that do not resolve on a reachable
    index (`UNRESOLVABLE`). A finding for the writer, never the runner's."""


def install_failure(text: str, *, timed_out: bool = False) -> Exception:
    """Pure. What a networked install command's failure means, from uv's own signals in its output
    `text` (deterministic, first match; uv writes no typed error document, so like
    `runtime_download_url` this reads its cause lines): it timed out (`INSTALL_SECONDS`; the command
    builds nothing, `--no-build`, so only fetching takes time) or names an unreachable index
    (`INDEX_UNREACHABLE`): the host's, `gate_index_unreachable`; the requirements do not resolve
    (`UNRESOLVABLE`): the draft's, `DependencyRefused`; anything else: the runner's, `gate_step_failed`."""
    tail = f"the install did not finish in {INSTALL_SECONDS}s" if timed_out else failure_tail(text)
    if timed_out or INDEX_UNREACHABLE.search(text):
        return GateCouldNotRun(f"the package index could not be reached: {tail}", "gate_index_unreachable",
                               step="tests")
    if UNRESOLVABLE.search(text):
        return DependencyRefused(f"the draft's dependencies do not resolve: {tail}")
    return GateCouldNotRun(f"the draft's environment could not be installed: {tail}", "gate_step_failed",
                           step="tests")


def unreachable(exc: BaseException) -> bool:
    """Pure. Whether a fetch failed for the network or the server, never the request, from urllib's
    own exception types: a timeout, a connection or protocol failure, a URLError wrapping a socket
    error, or an HTTP 5xx or 429. A 4xx or a refused redirect is not."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500 or exc.code == 429
    if isinstance(exc, urllib.error.URLError):
        return isinstance(exc.reason, OSError)
    return isinstance(exc, (TimeoutError, ConnectionError, http.client.HTTPException))


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: urllib.request.Request, fp: IO[bytes], code: int, msg: str,
                         headers: http.client.HTTPMessage, newurl: str) -> urllib.request.Request | None:
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise urllib.error.URLError(f"redirect to a non-https URL refused: {code}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url: str) -> bytes:
    """A pinned source archive's bytes over https, following only https redirects, through the
    host's proxy. Nothing it fetches is executed here; the caller checks its pin."""
    opener = urllib.request.build_opener(_HttpsOnly())
    with opener.open(url, timeout=INSTALL_SECONDS) as response:
        return cast(bytes, response.read(MAX_ARCHIVE_BYTES + 1))


def requirement(text: object) -> Requirement:
    """Pure. One dependency as PEP 508 data: a requirement specifier, a URL only https and pinned."""
    try:
        req = Requirement(str(text))
    except InvalidRequirement as exc:
        raise DependencyRefused("not a requirement specifier: "
                                f"{URL_IN_TEXT.sub(lambda m: bare_url(m[0]), str(text))[:200]!r}") from exc
    if req.url is not None:
        parts = urllib.parse.urlsplit(req.url)
        if parts.scheme != "https" or not PIN.fullmatch(parts.fragment):
            raise DependencyRefused(f"{req.name}: a URL dependency must be https and pinned by #sha256=")
    return req


def static_requirements(project: Json, extras: Iterable[str], where: str) -> list[Requirement]:
    """Pure. A `[project]` table's dependencies and the named extras', a self-reference's extras
    expanded, as requirements. Dependencies declared dynamically cannot be read without running the
    project's code: the runner's refusal."""
    dynamic = [str(d) for d in cast(list[object], project.get("dynamic") or [])]
    if "dependencies" in dynamic or "optional-dependencies" in dynamic:
        raise GateCouldNotRun(f"{where} declares its dependencies dynamically; they cannot be read without "
                              "running its code", "gate_step_failed", step="tests")
    name = canonicalize_name(str(project.get("name", "")))
    optional = {canonicalize_name(key): cast(list[object], value) for key, value in
                cast(Json, project.get("optional-dependencies") or {}).items()}
    texts = list(cast(list[object], project.get("dependencies") or []))
    wanted, seen, found, i = [canonicalize_name(e) for e in extras], set[str](), list[Requirement](), 0
    while wanted or i < len(texts):
        if wanted:
            if (extra := wanted.pop()) not in seen:
                seen.add(extra)
                texts += optional.get(extra, [])
            continue
        req = requirement(texts[i])
        i += 1
        if canonicalize_name(req.name) == name and req.url is None:
            wanted += [canonicalize_name(e) for e in req.extras]
        else:
            found.append(req)
    return found


def archive_metadata(path: Path) -> Json:
    """The `pyproject.toml` at the top of a source archive (a tar or zip, as an sdist or a forge's
    archive lays it out), read as data. An archive without one has no static metadata to read."""
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                names = [n for n in archive.namelist() if n.count("/") == 1 and n.endswith("/pyproject.toml")]
                text = archive.read(names[0]) if names else b""
        else:
            with tarfile.open(path) as archive:
                members = [m for m in archive.getmembers()
                           if m.isfile() and m.name.count("/") == 1 and m.name.endswith("/pyproject.toml")]
                handle = archive.extractfile(members[0]) if members else None
                text = handle.read() if handle else b""
        return tomllib.loads(text.decode())
    except (OSError, tarfile.TarError, zipfile.BadZipFile, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise GateCouldNotRun(f"source archive {path.name} could not be read: {type(exc).__name__}",
                              "gate_step_failed", step="tests") from exc


def fetch_plan(project: Json, sources: Path, get: Callable[[str], bytes],
               extras: Sequence[str] = ("dev",), trusted: frozenset[str] = frozenset(),
               ) -> tuple[list[str], list[Path]]:
    """What the draft's environment needs, fetched without executing anything: the index
    requirements uv installs as wheels (the draft's dependencies, its `dev` extra, its build
    backend, and each archive's own), and each pinned source archive downloaded into `sources` and
    checked against its pin, read for its static metadata and walked in turn.

    Whose a failed fetch is follows where its URL came from, never the error's text: a URL the base
    declares (`trusted`, `Declared.sources`), pin and all, or one an archive so declared declares in
    turn, is the base's choice, so its host's outage is the host's (`gate_index_unreachable`). Any
    other URL the draft added or changed, so whatever stops its fetch (a mistyped host, a 404, a
    timeout) is the draft's `DependencyRefused`, with the URL and the error, which rerunning the
    unchanged draft cannot fix (2026-12-24 review: a mistyped host was retried as a host fault)."""
    build = cast(Json, project.get("build-system") or {}).get("requires", ["setuptools>=40.8.0"])
    pending = [(req, req.url in trusted) for req in [
        *static_requirements(cast(Json, project.get("project") or {}), extras, "the draft"),
        *map(requirement, cast(list[object], build))]]
    index: dict[str, str] = {}
    archives: dict[str, Path] = {}
    while pending:
        req, base = pending.pop(0)
        key = canonicalize_name(req.name)
        if req.url is None:
            index.setdefault(str(req), key)
            continue
        if key in archives or (req.marker is not None and not req.marker.evaluate({"extra": ""})):
            continue
        parts = urllib.parse.urlsplit(req.url)
        pin = cast(re.Match[str], PIN.fullmatch(parts.fragment))[1]
        address = urllib.parse.urlunsplit(parts._replace(fragment=""))
        try:
            body = get(address)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            if not base:
                raise DependencyRefused(
                    f"{req.name}: the source archive the draft declares at {bare_url(address)} could not "
                    f"be fetched: {fetch_failure(exc)}") from exc
            raise GateCouldNotRun(f"source archive for {req.name} could not be fetched: {type(exc).__name__}",
                                  "gate_index_unreachable" if unreachable(exc) else "gate_step_failed",
                                  step="tests") from exc
        if len(body) > MAX_ARCHIVE_BYTES or hashlib.sha256(body).hexdigest() != pin:
            raise DependencyRefused(f"{req.name}: the source archive does not match its #sha256= pin")
        sources.mkdir(parents=True, exist_ok=True)
        archives[key] = sources / (Path(parts.path).name or f"{key}.tar.gz")
        archives[key].write_bytes(body)
        metadata = archive_metadata(archives[key])
        pending += [(child, base) for child in [
            *static_requirements(cast(Json, metadata.get("project") or {}), req.extras, req.name),
            *map(requirement, cast(list[object], cast(Json, metadata.get("build-system") or {})
                                   .get("requires", ["setuptools>=40.8.0"])))]]
    return [text for text, key in index.items() if key not in archives], list(archives.values())


#: The JUnit report pytest writes in a run's virtualenv.
PYTEST_REPORT = "tests.xml"
#: pytest's exit status when the modules it was given hold no test.
NO_TESTS_COLLECTED = 5
#: The issue checks the gate runs itself besides the repository's own, by program and subcommand: they
#: read the draft and prove one fact about it by their exit status. pytest is left out, since the
#: gate already runs every test the draft touches.
STATIC_CHECKS = {"ruff": ["check"], "basedpyright": list[str]()}
#: The options such a check may carry: they choose what is checked, never what is written, how long it
#: runs or how it exits. An issue's text is untrusted, so any other option leaves the check unrun.
CHECK_OPTIONS = {"--isolated", "--select", "--config", "--baselinefile", "--level"}
#: What only a shell reads.
SHELL_SYNTAX = re.compile(r"[|&;<>$`\n]")


def declared_checks(checks: Sequence[str]) -> list[list[str]]:
    """Pure. The argv of each check the issue declares that the gate runs (`STATIC_CHECKS`), in
    order. Any other check is the drafter's and the reviewer's to read."""
    found: list[list[str]] = []
    for check in checks:
        try:
            argv = [] if SHELL_SYNTAX.search(check) else shlex.split(check)
        except ValueError:  # An unclosed quote: no command.
            continue
        head = STATIC_CHECKS.get(argv[0]) if argv else None
        if head is None or argv[1:1 + len(head)] != head:
            continue
        if {argument.split("=", 1)[0] for argument in argv if argument.startswith("-")} <= CHECK_OPTIONS:
            found.append(argv)
    return found


def pytest_argv(venv: Path, interpreter: Path, tests: Sequence[str]) -> list[str]:
    """Pure. The `tests` step's pytest run: every failure, not only the first (`--maxfail=0` also
    overrides a repository's `-x`), with its JUnit report in the run's virtualenv."""
    return [str(interpreter), "-m", "pytest", "-q", "--maxfail=0", "-p", "no:cacheprovider",
            "--continue-on-collection-errors", "-o", "junit_family=xunit1",
            f"--junitxml={venv / PYTEST_REPORT}", *tests]


@dataclass
class GateRunner:
    """Execute a repository's gate. Its `tests` step runs the repository's own checks on the draft
    (`checks`) in a bubblewrap sandbox, in a virtualenv of its own (`install`), with uv's cache and
    any Python it fetches under `cache`. With `regenerated`, the type checker's baseline the draft's
    run shrank to the errors the draft still has is written there at its repository path, for the
    runner to commit onto the draft (`adapters.GitAdapters.regenerate`): the repository's CI never
    rewrites its baseline and fails on an entry the code no longer produces."""

    cache: Path
    tools: dict[str, Path]
    regenerated: Path | None = None
    changed_paths: ChangedPaths = field(default=changed_paths)
    fetch: Callable[[str], bytes] = field(default=lambda url: fetch(url))
    #: The run's seconds by phase (`records.GatePhases`), each written as its phase ends.
    phases: Json = field(default_factory=dict[str, object])
    #: The issue's own checks the `tests` step runs after the repository's (`declared_checks`).
    declared: Sequence[Sequence[str]] = ()
    #: The trusted base a red pytest run is repeated on (`failing_at_base`); "" repeats nothing.
    base: str = ""
    #: The extras of the environment `checks` installed, which the base's run installs too.
    extras: Sequence[str] = DEFAULT_EXTRAS
    #: The tests `checks` set aside as failing at the base too: id to dotted address.
    set_aside: dict[str, str] = field(default_factory=dict[str, str])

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
        extras: Sequence[str] = (),
    ) -> Json:
        """Run the selected checks in gate order and report the first red step. `tests` runs, over
        the draft's changed Python files, each check the repository configures at its trusted base:
        ruff, basedpyright on the files its configuration includes, and pytest on the tests they
        touch (`touched_tests`: by name, and every test under `roots` that imports a changed or
        deleted module), in an environment with the route's `extras` (default `dev`); a draft that
        changes no Python runs none, a deleted module runs basedpyright over the whole project, as
        the repository's CI runs it (the only run that sees the importers a deletion breaks and drops
        the module's baseline entries),
        and one that changes or deletes the configuration that judges it is red, whatever else it
        changes. A test that also fails at the base does not make the step red (`failing_at_base`):
        the document names it, and its module is not among the tests run green."""
        self.base = base
        if patterns and (found := publication_findings(diff(base, "HEAD", "--no-ext-diff", "-U0"), patterns)):
            return red("publication", "an added line carries a private deployment fact", found[:5])
        changed = self.changed_paths(base, "HEAD") if "tests" in wanted else []
        python = [path for path in changed if path.endswith(".py") and Path(path).is_file()]
        # A deleted module is linted and typed by no one, but every test that imports it still runs
        # (`touched_tests`): that is what fails when a draft deletes code something still imports.
        deleted = [path for path in changed if path.endswith(".py") and not Path(path).is_file()
                   and not Path(path).name.startswith("test_")]
        config = [path for path in changed if Path(path).name in {*RUFF_CONFIG_FILES, *TYPE_CONFIG_FILES,
                                                                  "pyproject.toml", "baseline.json"}]
        if python or deleted or config:
            repository = declared(base)
            if loosened := judging_config_changed(base, changed, repository):
                return red("tests", "the draft changes the configuration that judges it (ruff, "
                           "basedpyright or its baseline); the base's configuration judges, so revert: "
                           + ", ".join(loosened), ["judging configuration"])
            lint = python if repository.ruff else []
            typed = type_checked(python, repository.types) if repository.types is not None else []
            whole = repository.types is not None and bool(type_checked(deleted, repository.types))
            candidates = [path for path in command(["git", "ls-files", "--", "*test_*.py"]).splitlines()
                          if not roots or path.startswith(roots)]
            tests = touched_tests(python + deleted, lambda path: Path(path).is_file(), {
                path: Path(path).read_text(encoding="utf-8", errors="replace") for path in candidates}, roots)
            if (lint or typed or whole or tests or self.declared) and (found := self.checks(
                    repository, lint, typed, tests, extras or DEFAULT_EXTRAS, whole=whole)):
                return found
            version = f" for Python {repository.python}" if repository.python else ""
            ran = [*(["the repository's ruff check on the changed files"] if lint else []),
                   *([f"the repository's basedpyright on the {'project' if whole else 'changed files'}"
                      + version] if typed or whole else []), *map(shlex.join, self.declared),
                   *([self.set_aside_note()] if self.set_aside else [])]
            tests = [test for test in tests if not any(
                f"{address}.".startswith(test.removesuffix(".py").replace("/", ".") + ".")
                for address in self.set_aside.values())]
            return passed([s for s in ("publication", "credentials", "tests") if s in wanted], tests=tests,
                          checks=ran)
        return passed([s for s in ("publication", "credentials", "tests") if s in wanted])

    def reproduce(self, base: str, nodes: Sequence[str], extras: Sequence[str] = ()) -> Json:
        """Each pytest node a review finding names (`records.Finding.reproduce`), run alone on the
        draft in the `tests` step's sandbox and environment, each under the step's time limit: red
        with the nodes that fail (a failed test, or an error collecting its module), else green. A
        node that passes, is skipped or names no test fails nothing. pytest exits 4 both for a node
        that matched no test and for a module it could not collect, so its built-in JUnit report's
        failure and error counts tell them apart; any other exit could not run."""
        failing: list[str] = []
        with self.environment(declared(base), extras or DEFAULT_EXTRAS) as (venv, interpreter):
            for index, node in enumerate(nodes):
                report = venv / f"reproduce-{index}.xml"
                argv = [str(interpreter), "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        f"--junitxml={report}", "--", node]
                with self.phase("pytest"):
                    result, oom_before, oom_after = self.inside(
                        venv, interpreter, argv, timeout=CHECK_SECONDS, name="pytest")
                if result.returncode not in (0, 1, 4, 5):
                    raise could_not_run("tests", result, oom_before, oom_after)
                if result.returncode == 1 or (result.returncode and junit_failed(report)):
                    failing.append(node)
        return red("tests", "the named tests fail at this head", failing) if failing else passed(["tests"])

    def readable(self, interpreter: Path) -> list[Path]:
        """What a sandboxed command reads beyond the system directories: the release (its tools)
        and each installation on the virtualenv interpreter's chain of links."""
        paths = {Path(sys.prefix).resolve(), *(tool.resolve() for tool in self.tools.values())}
        link = interpreter
        for _ in range(MAX_LINKS):
            if not link.is_symlink():
                break
            link = link.parent / os.readlink(link)
            paths.add(link.parent.parent)
        paths.add(interpreter.resolve().parent.parent)
        return sorted(p for p in paths if not any(p.is_relative_to(d) for d in SYSTEM_DIRS))

    def install(self, venv: Path, repository: Declared, extras: Sequence[str] = DEFAULT_EXTRAS) -> Path:
        """The draft installed into a new virtualenv at `venv` on the base's declared Python ("" for
        uv's choice); returns its interpreter. Outside the sandbox, with the index and a fixed resolver
        configuration (`--no-config`, the operator's index), only what executes nothing: wheels for
        every index requirement (`--no-build`), and each pinned source archive downloaded and
        hash-checked (`fetch_plan`, which judges a failed fetch by whether the base declares
        its URL). Inside it, offline, the archives and the draft are built and
        installed. Dependency data the gate will not fetch, or that does not resolve, raises
        `DependencyRefused`; an unreachable index is the host's (`install_failure`); anything else
        that fails is the runner's."""
        try:
            project = tomllib.loads((Path.cwd() / "pyproject.toml").read_text())
        except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
            raise GateCouldNotRun("the draft has no readable pyproject.toml to install", "gate_step_failed",
                                  step="tests") from exc
        index, archives = fetch_plan(project, venv.parent / "sources", self.fetch, extras, repository.sources)
        env = {**child_environment(INDEX_ENVIRONMENT), "UV_CACHE_DIR": str(self.cache / UV_CACHE),
               "UV_PYTHON_INSTALL_DIR": str(self.cache / PYTHON_INSTALLS)}
        default_index = os.environ.get("UV_DEFAULT_INDEX") or os.environ.get("UV_INDEX_URL") or PYPI
        interpreter = venv / "bin" / "python"
        uv = self.tools["uv"]
        python = repository.python
        outside = [[str(uv), "venv", "--quiet", "--no-config", *(["--python", python] if python else []),
                    str(venv)]]
        if index:
            outside.append([str(uv), "pip", "install", "--quiet", "--no-config", "--no-build",
                            "--default-index", default_index, "--python", str(interpreter), *index])
        for argv in outside:
            try:
                made = subprocess.run(argv, capture_output=True, text=True, timeout=INSTALL_SECONDS,
                                      check=False, env=env, cwd=self.cache)
            except subprocess.TimeoutExpired as exc:
                raise install_failure("", timed_out=True) from exc
            except OSError as exc:
                raise GateCouldNotRun(f"the draft's environment could not be installed: {type(exc).__name__}",
                                      "gate_step_failed", step="tests") from exc
            if made.returncode:
                raise install_failure(made.stderr + made.stdout)
        build_offline = [str(uv.resolve()), "pip", "install", "--quiet", "--offline", "--no-deps",
                         "--no-build-isolation", "--python", str(interpreter), *map(str, archives), "."]
        self.inside(venv, interpreter, build_offline, timeout=INSTALL_SECONDS,
                    name="the draft could not be built offline", environment_only=True)
        return interpreter

    def inside(self, venv: Path, interpreter: Path, argv: list[str], *, timeout: int, name: str,
               environment_only: bool = False, read_only: bool = False,
               ) -> tuple[subprocess.CompletedProcess[str], int | None, int | None]:
        """`argv` in the sandbox with only the draft's checkout and its virtualenv writable, the
        checkout read only too when `read_only`. When `environment_only`, any failure is an environment
        failure; else the caller judges it."""
        env = {**SANDBOX_ENVIRONMENT, "VIRTUAL_ENV": str(venv),
               "PATH": f"{interpreter.parent}:/usr/local/bin:/usr/bin:/bin"}
        try:
            sources = venv.parent / "sources"  # the fetched source archives (`fetch_plan`)
            readable = [*self.readable(interpreter), *([sources] if sources.is_dir() else []),
                        *([Path.cwd()] if read_only else [])]
            ran = run_sandboxed(argv, timeout=timeout, cwd=Path.cwd(), readable=readable, env=env,
                                writable=[venv] if read_only else [Path.cwd(), venv])
        except subprocess.TimeoutExpired as exc:
            raise GateCouldNotRun(f"{name} did not finish in {timeout}s", "gate_step_failed",
                                  step="tests") from exc
        if environment_only and ran[0].returncode:
            raise GateCouldNotRun(f"{name}: " + failure_tail(ran[0].stderr + ran[0].stdout),
                                  "gate_step_failed", step="tests")
        return ran

    def checks(self, repository: Declared, lint: list[str], typed: list[str], tests: list[str],
               extras: Sequence[str], *, whole: bool = False) -> Json | None:
        """The repository's own checks on the draft, sandboxed in its own environment (`install`,
        with `extras`): `ruff check` on `lint`, basedpyright on `typed` (the whole project when
        `whole`) under the repository's configuration and the draft's baseline (copied out of the
        checkout, so a run never rewrites it; the copy it shrinks goes to `regenerated`), then pytest
        on `tests`, collection errors included, then the issue's own checks (`declared`), red on any exit
        status the tool itself gives: a check the issue misdeclared is the item's, not the host's.
        Each tool is the environment's when its extras install one, else the release's pin. Every
        red check is in the step's one red document, each with its masked output tail, so the writer
        repairs them in one turn; None when every one passes. A pytest run whose every failure the
        base has too is not red (`fails_only_at_base`)."""
        self.extras, self.set_aside = extras, {}
        try:
            with self.environment(repository, extras) as (venv, interpreter):
                return self.run_checks(venv, interpreter, repository, lint, typed, tests, whole=whole)
        except DependencyRefused as exc:
            return red("tests", str(exc), ["dependency data"])

    @contextmanager
    def environment(self, repository: Declared, extras: Sequence[str],
                    ) -> Generator[tuple[Path, Path], None, None]:
        """The draft installed into a virtualenv of its own under the cache (`install`): (its
        directory, its interpreter), removed afterwards. Its seconds are the run's `install_s`."""
        self.cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=RUN_PREFIX, dir=self.cache) as directory:
            venv = Path(directory) / "venv"
            with self.phase("install"):
                interpreter = self.install(venv, repository, extras)
            yield venv, interpreter

    @contextmanager
    def phase(self, name: str) -> Generator[None, None, None]:
        """Add the block's seconds to the run's `<name>_s` (`records.GatePhases`), however it ends,
        and say on stderr as it starts and ends (`process.GATE_PHASE`), so a run killed inside it
        still leaves its watcher the phases before it and this one's start."""
        print(phase_line(name), file=sys.stderr, flush=True)
        started = monotonic()
        try:
            yield
        finally:
            key, seconds = f"{name}_s", monotonic() - started
            self.phases[key] = round(cast(float, self.phases.get(key, 0.0)) + seconds, 3)
            print(phase_line(name, seconds), file=sys.stderr, flush=True)

    def set_aside_note(self) -> str:
        return masked("failing at the base, set aside: " + ", ".join(sorted(self.set_aside)))

    def fails_only_at_base(self, venv: Path, repository: Declared, tests: Sequence[str]) -> bool:
        """Whether every test the draft's red pytest run names as failed fails at the base too; those
        that do are `set_aside`. False when either run's failures are unknown."""
        failed = failing_tests(venv / PYTEST_REPORT)
        if not failed or not self.base:
            return False
        at_base = self.failing_at_base(venv.parent, repository, tests)
        self.set_aside = {node: address for node, address in failed.items() if node in at_base}
        return len(self.set_aside) == len(failed)

    def failing_at_base(self, parent: Path, repository: Declared, tests: Sequence[str]) -> dict[str, str]:
        """The tests that fail when those of `tests` that exist at the base run on the base's files,
        installed and sandboxed as the draft's were, in a virtualenv of their own (the draft's holds
        the draft's code). Empty when that run cannot run or be read: the draft's result stands."""
        try:
            with checkout(self.base, parent) as root, chdir(root):
                present = [test for test in tests if Path(test).is_file()]
                if not present:
                    return {}
                with self.environment(repository, self.extras) as (venv, interpreter):
                    with self.phase("pytest"):
                        result, _, _ = self.inside(venv, interpreter, pytest_argv(venv, interpreter, present),
                                                   timeout=CHECK_SECONDS, name="pytest at the base")
                    if result.returncode != 1:
                        return {}
                    return failing_tests(venv / PYTEST_REPORT)
        except (GateCouldNotRun, DependencyRefused, OSError, UnicodeError, subprocess.SubprocessError) as exc:
            print(f"praxis gate: the base's tests could not run ({type(exc).__name__}); "
                  "the draft's result stands", file=sys.stderr)
            return {}

    def run_checks(self, venv: Path, interpreter: Path, repository: Declared, lint: list[str],
                   typed: list[str], tests: list[str], *, whole: bool = False) -> Json | None:
        """`checks` in the installed environment."""
        def tool(name: str) -> str:
            own = interpreter.parent / name
            return str(own if own.is_file() else self.tools[name].resolve())
        baseline, copy = Path.cwd() / repository.baseline, venv / "baseline.json"
        if (typed or whole) and baseline.is_file():
            shutil.copyfile(baseline, copy)
        runs = ([("ruff check", "ruff", [tool("ruff"), "check", "--no-cache", "--force-exclude", *lint])]
                if lint else []) + (
            [("basedpyright", "basedpyright",
              [tool("basedpyright"), "--pythonpath", str(interpreter),
               *(["--baselinefile", str(copy)] if baseline.is_file() else []),
               *([] if whole else typed)])] if typed or whole else []) + (
            [("pytest", "pytest", pytest_argv(venv, interpreter, tests))] if tests else [])
        # The issue's text is untrusted, so its checks see the checkout read only, and what a `--config`
        # asks to fix is reported, not hidden by the attempt.
        issue_runs = [(shlex.join(argv), argv[0], [tool(argv[0]), *argv[1:], *(
            ["--no-cache", "--no-fix", "--no-fix-only"] if argv[0] == "ruff" else
            ["--pythonpath", str(interpreter), "--baselinemode", "discard"])]) for argv in self.declared]
        found: list[tuple[str, str]] = []
        for (check, phase, argv), issues in chain(((run, False) for run in runs),
                                                  ((run, True) for run in issue_runs)):
            with self.phase(phase):
                result, oom_before, oom_after = self.inside(venv, interpreter, argv, timeout=CHECK_SECONDS,
                                                            name=check, read_only=issues)
            output = result.stdout + result.stderr
            if result.returncode:
                self.refuse_runtime_download("tests", output)
            if (phase == "pytest" and not issues and result.returncode == 1
                    and self.fails_only_at_base(venv, repository, tests)):
                continue
            if result.returncode == 1 or (issues and 1 < result.returncode < 5):
                found.append((check, masked(output)))
            elif phase == "pytest" and result.returncode == NO_TESTS_COLLECTED:
                found.append((check, "pytest found no test in what the draft touches: " + ", ".join(tests)))
            elif result.returncode:
                raise could_not_run("tests", result, oom_before, oom_after)
            if phase == "basedpyright" and not issues and self.regenerated is not None and copy.is_file():
                shrunk(baseline.read_text(), copy.read_text(), self.regenerated, repository.baseline)
        if not found:
            return None
        share = RED_OUTPUT_CHARS // len(found)
        sections = [f"== {check} ==\n{output[-share:]}" for check, output in found]
        if self.set_aside:
            sections.append(self.set_aside_note())
        return red("tests", "\n".join(sections), [check for check, _ in found])


#: The `tests` step's cache layout under the gate's cache directory (`GateHost.cache`): uv's package
#: cache, the Pythons uv fetches, and each run's directory (its virtualenv and fetched sources),
#: which a gate killed mid-run leaves behind. `retention.gate_cache` bounds each.
UV_CACHE, PYTHON_INSTALLS, RUN_PREFIX = "uv", "python", "venv-"


#: How often `idle` retries the slots it does not hold yet while it drains: far under a waiting
#: gate's poll (`PERMIT_POLL_SECONDS`), so a slot a finishing gate frees is taken before a waiting
#: gate starts on it.
DRAIN_POLL_SECONDS = 0.05


@contextmanager
def idle(
    directory: Path,
    slots: int,
    wait_seconds: float = 0.0,
    *,
    clock: Callable[[], float] = monotonic,
    pause: Callable[[float], None] = sleep,
) -> Generator[bool, None, None]:
    """Hold every host permit at once: True when every slot is held, so no gate runs and none can
    start until the block ends (a waiting gate polls, `permit`); else False, holding none. Each slot
    is held as soon as it is free and kept while the others are retried for up to `wait_seconds` (a
    drain: a running gate finishes and no new gate takes its place), so gates that overlap on every
    pass cannot keep the holder out past that wait; with 0, the default, it never waits. Every slot
    file in `directory` is taken, beyond `slots` too, so a gate started under a wider configuration
    still counts as running."""
    directory.mkdir(parents=True, exist_ok=True)
    names = sorted({directory / f"slot-{slot}" for slot in range(slots)} | set(directory.glob("slot-*")))
    held: dict[Path, int] = {}
    started = clock()
    try:
        while True:
            for name in names:
                if name in held:
                    continue
                fd = os.open(name, os.O_RDWR | os.O_CREAT, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(fd)
                    continue
                held[name] = fd
            waited = clock() - started
            if len(held) == len(names) or waited >= wait_seconds:
                break
            pause(min(DRAIN_POLL_SECONDS, wait_seconds - waited))
        free = len(held) == len(names)
        if not free:
            for fd in held.values():
                os.close(fd)
            held.clear()
        yield free
    finally:
        for fd in held.values():
            os.close(fd)


class PermitWaitExpired(RuntimeError):
    """No host permit came free within the wait: the gate never started, so it is neither red nor
    a gate that ran out of its own time. `waited` is the seconds it queued."""

    def __init__(self, message: str, waited: float) -> None:
        super().__init__(message)
        self.waited = waited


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
                "the gate did not start",
                waited,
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
    placement: str, run_id: str | None = None,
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
                       placement=placement, run_id=run_id)


def judge(settings: GateHost, base: str, reproduce: Sequence[str] = (), regenerated: Path | None = None,
          run_id: str | None = None, declared: Sequence[str] = ()) -> Json:
    """A routed repository's landing gate on this host, run in the draft's worktree: its one gate
    document (`exit_status` gives the command's status). Its steps are the route gate's `steps`
    (`GateRunner.run`), after one of the host's permits, and it writes GATE_STARTED once it holds a
    permit. Each started run
    spools one `test_gate_runs` row for the runner to store (`sandbox.store`); a row that cannot be
    written never changes the verdict. Anything any step prints goes to stderr. With `reproduce`,
    it runs only those pytest nodes (`GateRunner.reproduce`) for a review step, which records the
    outcome itself, so no landing-gate row is spooled. `declared` are the issue's own checks: the
    `tests` step runs the static ones (`declared_checks`). With `regenerated`, the files the run
    regenerates are written there (`GateRunner.regenerated`). Every document a started gate emits
    carries the run's `phases` (`records.GatePhases`), whatever its outcome, and the run writes one
    `gate_run` line on stderr with them (`process.gate_run_fields`), keyed by its row's run id, which
    its watcher passes to the host's journal (`adapter_process.GateWatch`), so the journal shows where a
    run's time went, a review's reproduction included. Each phase also says on stderr as it starts
    and ends (`process.GATE_PHASE`), for a run killed before its document. The run's id is
    `run_id`, the one its caller allocated (`process.GATE_RUN_ID`), or a new one, fixed before the
    permit wait and any phase, so a run killed before its row is written by its caller under the
    same id."""
    started = monotonic()
    run_id = run_id or uuid.uuid4().hex
    if not re.fullmatch("[0-9a-f]{40}", base):
        return no_verdict("gate", "the gate needs the exact base commit", "gate_execution_failed")
    head = ""
    try:
        head = command(["git", "rev-parse", "HEAD"])
        with permit(Path(settings.permits), settings.concurrency, settings.permit_wait_seconds) as waited:
            if waited >= 1:
                print(f"praxis gate: waited {waited:.0f}s for a landing-gate permit", file=sys.stderr)
            print(GATE_STARTED, file=sys.stderr, flush=True)
            phases: Json = {}
            try:
                with redirect_stdout(sys.stderr):
                    found = steps(settings, base, reproduce, regenerated, phases, declared)
            except Exception as exc:  # noqa: BLE001 - a gate that cannot run is a document, never red
                found = unjudged(exc)
            document = finalized({**found, "phases": phases})
            if not reproduce:
                spool(document, settings, head=head, base=base, seconds=monotonic() - started, waited=waited,
                      run_id=run_id)
            phased = cast(Json, document.get("phases") or {})
            log(run_id, "gate_run", gate_run_fields(str(document["outcome"]), phased,
                                                    run_s=monotonic() - started - waited, wait_s=waited),
                "praxis-gate")
    except PermitWaitExpired as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        document = no_verdict("gate permit", str(exc), "gate_permit_wait_expired")
        if not reproduce:
            # Its row too, its queue the whole wait: starvation shows in `test_gate_runs`, never only
            # as time missing from a draft (2026-12-24: a 600 s expiry lost 625 s with no row).
            spool(document, settings, head=head, base=base, seconds=monotonic() - started, waited=exc.waited,
                  run_id=run_id)
        return document
    except Exception as exc:  # noqa: BLE001 - see above
        document = unjudged(exc)
    return document


def exit_status(document: Json) -> int:
    """Pure. The gate command's exit status for its document: green 0, red 1, could not run 2, and
    GATE_NOT_STARTED for a gate that never held a host permit (`process.GATE_NOT_STARTED`)."""
    if document.get("reason_code") == "gate_permit_wait_expired":
        return GATE_NOT_STARTED
    return OUTCOME_EXIT[str(document["outcome"])]


def spool(document: Json, settings: GateHost, *, head: str, base: str, seconds: float, waited: float,
          run_id: str) -> None:
    """Spool the run's row. Telemetry: a failure says so on stderr and never changes the verdict."""
    try:
        sandbox.spool(run_record(document, repo=settings.repo, head=head, base=base, seconds=seconds,
                                 queue_seconds=waited, placement="box", run_id=run_id), Path(settings.spool))
    except (OSError, ValueError) as exc:
        print(f"praxis gate: test_gate_runs row not spooled ({type(exc).__name__})", file=sys.stderr)


def steps(settings: GateHost, base: str, reproduce: Sequence[str] = (), regenerated: Path | None = None,
          phases: Json | None = None, declared: Sequence[str] = ()) -> Json:
    """The route gate's steps, with the release's own uv and ruff. `publication` checks every added
    line against the generic and the operator's patterns; a private repository's `credentials` only
    against the generic credential patterns (`publication.CREDENTIALS`), since deployment facts
    belong there. The run's phases are written into `phases` as each one ends (`GateRunner.phases`),
    so a step that raises still leaves the ones before it."""
    gate = settings.gate
    wanted = gate["steps"]
    patterns = publication.operator_patterns(settings.patterns) if "publication" in wanted else (
        {name: publication.PATTERNS[name] for name in publication.CREDENTIALS} if "credentials" in wanted
        else {})
    tools, _ = release_tools()
    runner = GateRunner(Path(settings.cache), tools, regenerated=regenerated,
                        phases=phases if phases is not None else {}, declared=declared_checks(declared))
    if reproduce:
        return runner.reproduce(base, reproduce, gate.get("extras", DEFAULT_EXTRAS))
    return runner.run(
        base, wanted=wanted, roots=tuple(gate.get("test_roots", [])), patterns=patterns,
        extras=gate.get("extras", DEFAULT_EXTRAS))

