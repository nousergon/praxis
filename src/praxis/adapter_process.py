"""A native adapter step's process plumbing: its settings and clocks, the one bounded child command
(a landing gate's watch and each child's log line), model clients and agent-command calls, and Git
in a checkout or claim worktree."""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, TypeGuard, cast

from nousergon_lib.agent_heartbeat import log

from praxis.brief import REVIEW_SCHEMA, cli_result
from praxis.chat import ChatClient, Router, router_key
from praxis.credit import CreditClient
from praxis.credit_tools import StepTimes
from praxis.github import (
    API,
    http_transport,
)
from praxis.github import Transport as GitHubTransport
from praxis.issue_spec import landing_route
from praxis.ledger import SHA
from praxis.models import table
from praxis.process import (
    GATE_NOT_STARTED,
    GATE_PHASE,
    GATE_RUN_ID,
    GATE_STARTED,
    STDOUT_BYTES,
    CommandFailed,
    GateNotStarted,
    Refusal,
    RouteUnavailable,
    child_environment,
    credential_event,
    failure_summary,
    failure_tail,
    kill_group,
    locked,
    release_tools,
)
from praxis.records import (
    GateReasonCode,
    GateRefusal,
)
from praxis.run import LOG_KEYS
from praxis.telemetry import Spool, receipt
from praxis.verdict import cli_rows


def _is_dict(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


#: The router resolver's own variables for its router address and the name of the credential it
#: admits the router's route with (`krepis.router`); set from `RouterSettings`, never a second setting.
RESOLVER_URL_ENV, RESOLVER_CREDENTIAL_ENV = "KREPIS_LITELLM_PROXY_URL", "KREPIS_ROUTER_CREDENTIAL_SECRET"
#: Seconds between a running gate's checks of its start line and its two clocks.
GATE_POLL_SECONDS = 0.2


@dataclasses.dataclass
class GateWatch:
    """What a running landing gate says on stderr besides its diagnostics: its start (GATE_STARTED),
    each phase as it starts and ends (`process.GATE_PHASE`), and its one `gate_run` line, which is
    passed on to this process's stderr as it arrives, so the runner forwards it to the host's
    journal on every outcome (`run.forward_lines`). These lines never join the failure tail.
    2026-12-24: the adapter kept a green gate's stderr nowhere, so its `gate_run` line was lost."""
    #: The run's id (`process.GATE_RUN_ID`), allocated before the gate starts and given to it, so
    #: its row and `gate_run` line carry it, and a run killed before writing them leaves the step
    #: to write both under it (`GitAdapters.killed_gate`).
    run_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)
    #: Read through the module's clock at each watch's creation, never bound at import, so one
    #: clock times the whole step (a test's `StepClock` included).
    submitted: float = dataclasses.field(default_factory=lambda: time.monotonic())
    started: float | None = None
    #: Each ended phase's seconds, summed over the run (`records.GatePhases`, keyed `<name>_s`).
    ended: dict[str, float] = dataclasses.field(default_factory=dict[str, float])
    #: The phase that started and has not ended: (its name, when its start was seen).
    running: tuple[str, float] | None = None
    #: Whether the gate's own `gate_run` line was passed on: it writes its row first and that line
    #: last, so a run killed after it has its outcome on record and needs no stand-in.
    reported: bool = False

    def seen(self, line: bytes) -> bool:
        """Whether `line` is one of the gate's progress lines, taken in."""
        text = line.decode(errors="replace").strip()
        if said := GATE_PHASE.fullmatch(text):
            name, value = said.groups()
            if value == "started":
                self.running = (name, time.monotonic())
            else:
                self.ended[f"{name}_s"] = self.ended.get(f"{name}_s", 0.0) + float(value)
                self.running = None
            return True
        try:
            record: object = json.loads(text)
        except ValueError:
            return False
        if (isinstance(record, dict) and frozenset(cast(dict[str, object], record)) == LOG_KEYS
                and cast(dict[str, object], record)["step"] == "gate_run"):
            print(text, file=sys.stderr, flush=True)
            self.reported = self.reported or cast(dict[str, object], record)["run_id"] == self.run_id
            return True
        return False

    def killed(self, at: float) -> tuple[dict[str, float], str]:
        """Pure. At a kill at `at`: the phases the run ended, with the one it was in counted for the
        seconds it had run, and that phase's name ("" when it was between phases)."""
        if self.running is None:
            return dict(self.ended), ""
        name, since = self.running
        key = f"{name}_s"
        return {**self.ended, key: self.ended.get(key, 0.0) + max(0.0, at - since)}, name


def started_run(proc: subprocess.Popen[bytes], text: bytes, limit: float,
                deadline: Callable[[float], float], queued: Callable[[str, float], None],
                watch: GateWatch,
                ) -> tuple[bytes, bytes]:
    """A gate's (stdout, stderr) bytes, its own `limit` charged from its GATE_STARTED line and the
    step's deadline over the whole run. Queued time counts only against the deadline: at the
    deadline a gate that has not started raises GateNotStarted, one that has raises TimeoutExpired.
    `deadline` answers the step's deadline given the seconds the gate has queued so far and not yet
    reported, since the step may grant permit wait back (`GitAdapters.extend`). `queued` gets the
    host permit wait once, as (outcome, seconds), before the start is seen. `watch` takes the
    gate's progress lines (`GateWatch`). The gate's process group is killed before its output is
    collected, however it ends, so a descendant holding a pipe cannot stall the read, and `watch`
    holds all the gate said by then."""
    out: list[bytes] = []
    err: list[bytes] = []

    def read(stream: Iterable[bytes], into: list[bytes], watched: bool) -> None:
        for line in stream:
            if watched and watch.started is None and line.strip() == GATE_STARTED.encode():
                at = time.monotonic()
                queued("ok", at - watch.submitted)
                watch.started = at
            elif not (watched and watch.seen(line)):
                into.append(line)
    readers = [threading.Thread(target=read, args=(proc.stdout, out, False), daemon=True),
               threading.Thread(target=read, args=(proc.stderr, err, True), daemon=True)]
    for reader in readers:
        reader.start()
    if proc.stdin is not None:
        with suppress(BrokenPipeError):
            proc.stdin.write(text)
        proc.stdin.close()
    timed_out: subprocess.TimeoutExpired | None = None
    while True:
        end = (min(deadline(0.0), watch.started + limit) if watch.started is not None
               else deadline(time.monotonic() - watch.submitted))
        try:
            proc.wait(timeout=max(0.0, min(end - time.monotonic(), GATE_POLL_SECONDS)))
            break
        except subprocess.TimeoutExpired as exc:
            if time.monotonic() < end:
                continue
            if watch.started is None:
                queued("timeout", time.monotonic() - watch.submitted)
                raise GateNotStarted("the landing gate did not start before the step deadline") from None
            timed_out = exc
            break
    kill_group(proc)
    for reader in readers:
        reader.join()
    if timed_out is not None:
        raise timed_out
    if watch.started is None and proc.returncode == GATE_NOT_STARTED:
        queued("host gave up", time.monotonic() - watch.submitted)
    return b"".join(out), b"".join(err)


#: A child that ends well inside this many seconds is not logged: a draft runs dozens of
#: millisecond Git reads, and none of them can explain where a step's time went.
QUIET_SECONDS = 1.0
#: Git's global options that take their value as the next argument, so it is never read as the
#: subcommand. Only a subcommand-shaped word (GIT_SUBCOMMAND) is ever logged.
GIT_VALUE_OPTIONS = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env",
                               "--super-prefix", "--exec-path"})
GIT_SUBCOMMAND = re.compile(r"[a-z][a-z-]{0,39}")


def child_name(argv: list[str], *, gate: bool) -> str:
    """The name a child's log line gives it: the landing gate, the program, or `git <subcommand>`.
    Never an argument: no path, `-c` value or `-C` directory, whatever the caller passes."""
    if gate:
        return "landing gate"
    name = Path(argv[0]).name
    if name != "git":
        return name
    words = iter(argv[1:])
    for word in words:
        if word in GIT_VALUE_OPTIONS:
            next(words, None)
        elif not word.startswith("-"):
            return "git " + word if GIT_SUBCOMMAND.fullmatch(word) else "git"
    return "git"


def child_line(run_id: str, step: str, name: str, outcome: str, seconds: float) -> None:
    """One structured line (`agent_heartbeat.log`) for a child of a step: what ran, its outcome and
    its seconds, so a run's time can be traced to the child that spent it."""
    log(run_id, f"{step} child {name}", f"{outcome} {seconds:.1f}s", "praxis-" + step)


@contextmanager
def step_log(run_id: str, step: str, name: str, *, always: bool) -> Generator[None]:
    """`child_line` for one child, when it is `always` logged (a landing gate run), fails, times out
    or takes QUIET_SECONDS. Nothing without a `run_id`."""
    started, outcome = time.monotonic(), "ok"
    try:
        yield
    except CommandFailed as exc:
        outcome = f"exit {exc.returncode}"
        raise
    except subprocess.TimeoutExpired:
        outcome = "timeout"
        raise
    except BaseException as exc:
        outcome = type(exc).__name__
        raise
    finally:
        seconds = time.monotonic() - started
        if run_id and (always or outcome != "ok" or seconds >= QUIET_SECONDS):
            child_line(run_id, step, name, outcome, seconds)


#: An agent command's per-turn usage field -> the receipt's usage field.
CLI_USAGE = (("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"),
             ("cached_input_tokens", "cache_read_input_tokens"))


class AdapterProcess:
    """The settings, clocks and child processes `GitAdapters`' steps run on: the one bounded child
    command, model clients and agent-command calls, and Git in a checkout or claim worktree."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.models = table(config.get("models"))
        self.worktree_repos: dict[Path, Path] = {}
        self.worktree_gitdirs: dict[Path, Path] = {}
        self.timeout = int(config["timeout_seconds"])
        if not 1 <= self.timeout <= 3600:
            raise ValueError("invalid timeout")
        #: The step's end as the runner set it (`process.STEP_END`, an epoch), read by `main` alone;
        #: None in a direct invocation, which ends `step_seconds` after it starts.
        self.step_end: float | None = None
        self.step_seconds = int(config.get("step_seconds", self.timeout))
        #: Set by `invoke` from the step's end, each less its reserve (`process.reserve`): the deadline
        #: a draft or gate stops itself at (CLOSING_SECONDS), and the time no child process runs past
        #: (`command`; TEARDOWN_SECONDS). A draft lowers `cutoff` to its deadline while it drafts.
        self.deadline = self.cutoff = self.closing_cutoff = float("inf")
        #: The grace the runner gave this step's kill (`process.STEP_GRACE`), read by `main` alone,
        #: and what of it `extend` has not yet granted; the step's times (`credit_tools.StepTimes`);
        #: the draft's chat client, whose per-request deadline `extend` moves too.
        self.step_grace = self.grace = 0.0
        self.times = StepTimes()
        self.chat: ChatClient | None = None
        #: When the step began, its drafter started and its closing work started (`timed`).
        self.begun = time.monotonic()
        self.drafter_at: float | None = None
        self.closing_at: float | None = None
        #: This process's cgroup CPU-throttled microseconds when the draft step began
        #: (`process.cpu_throttled_usec`; None unknown), read again at its deadline (`throttled`).
        self.throttled_from: int | None = None
        #: The throttled and wall seconds of a step that reached its deadline throttled
        #: (`throttled`), for the draft_step line; "" otherwise.
        self.throttle = ""
        #: The step and run its children's log lines name (`child_line`).
        self.step, self.run_id = "", ""
        #: Where the draft stands (fetch, draft, commit, push): a runner failure's stage (`draft`).
        self.at = ""
        #: Each drafted tree's gate run: what is red ("" when green), and its document's refusal code.
        self.verdicts: dict[str, tuple[str, GateRefusal | None, GateReasonCode | None, list[str]]] = {}
        #: The trees whose gate never started (`process.GateNotStarted`), and whether the last
        #: `draft_checks` answered for one: a draft stops there (`credit_tools.GateBusy`).
        self.unstarted: set[str] = set()
        self.gate_unstarted = False
        #: The last landing gate's permit wait, in seconds (`queued`).
        self.last_wait = 0.0
        #: Each green tree's generated files its gate run regenerated (`regenerate`), by path.
        self.regenerated: dict[str, dict[str, bytes]] = {}
        #: The test modules the draft's last green gate ran green (`draft_checks`), for its review.
        self.gated_tests: list[str] = []
        #: The static checks it ran green (`records.GatePassed.checks`), and those of each green tree.
        self.gated_checks: list[str] = []
        self.proved: dict[str, list[str]] = {}
        #: The refusal code of the gate run `draft_checks` last returned, if its document proved none.
        self.gate_refusal: GateRefusal | None = None
        self.gate_reason_code: GateReasonCode | None = None
        #: The GitHub transport, built from the operator's config on first use; a test replaces it.
        self.github: GitHubTransport | None = None

    def command(self, argv: list[str], cwd: Path, text: str = "", *,
                environment: dict[str, str] | None = None, timeout: float | None = None,
                deadline: float | None = None, raw: bool = False, watch: GateWatch | None = None) -> str:
        """`argv`'s stdout. With a `deadline` it is a landing gate: `timeout` runs from its start
        line (`started_run`), never past the deadline, `watch` takes its progress, and the gate is
        given `watch`'s run id (`process.GATE_RUN_ID`). A gate and a
        `raw` command keep the child's bytes, decoded with `os.fsdecode` and never newline-translated,
        so a path the output names keeps a `\r` and a `-z` listing splits on NUL exactly as the
        child wrote it; `raw` also leaves it unstripped."""
        binary = raw or deadline is not None
        if deadline is not None:
            watch = watch or GateWatch()
            environment = {**(environment or {}), GATE_RUN_ID: watch.run_id}
        # Its own limit, cut to the time left before `cutoff`, which falls before the runner kills
        # the step. The child leads its own process group, killed however the call ends, so no
        # descendant (a gate's test run, a background process) outlives it.
        own = timeout or self.timeout
        limit = min(own, self.cutoff - time.monotonic())
        name = child_name(argv, gate=deadline is not None)
        with step_log(self.run_id, self.step, name, always=deadline is not None):
            if limit <= 0:
                raise subprocess.TimeoutExpired(argv, 0)
            with subprocess.Popen(argv, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=not binary, start_new_session=True,
                                  env={**child_environment(), **(environment or {})}) as proc:
                try:
                    got: tuple[str | bytes, str | bytes] = (
                        proc.communicate(os.fsencode(text) if binary else text, timeout=limit)
                        if deadline is None else started_run(
                            proc, os.fsencode(text), own,
                            lambda pending: min(deadline, self.cutoff) + self.granted(pending),
                            self.queued, watch or GateWatch()))  # `watch` is set for every gate.
                finally:
                    kill_group(proc)
                output, errors = (os.fsdecode(part) if isinstance(part, bytes) else part for part in got)
                if proc.returncode:
                    failed = CommandFailed(Path(argv[0]).name, proc.returncode, failure_tail(errors),
                                           credential=credential_event(errors))
                    # Kept whole for the caller only: a gate's stdout is its verdict document.
                    failed.output = output
                    raise failed
        size = len(os.fsencode(output))
        if size > STDOUT_BYTES and deadline is None:  # A gate's document reader refuses it by size.
            raise ValueError(f"stdout over limit: {size} bytes")
        return output if raw else output.strip()

    def queued(self, outcome: str, seconds: float) -> None:
        """A landing gate's wait for a host permit, as its own `child_line`, counted in the step's
        times and granted back to the step (`extend`)."""
        if self.run_id:
            child_line(self.run_id, self.step, "landing gate permit wait", outcome, seconds)
        self.times.gate_wait += seconds
        self.last_wait = seconds
        self.extend(seconds)

    def timed(self) -> None:
        """Close the step's figures (`StepTimes`) at this moment: setup up to the drafter's start
        (the whole step, if it never started), closing work since the drafter stopped, the wall."""
        now = time.monotonic()
        self.times.wall = now - self.begun
        self.times.setup = (self.drafter_at if self.drafter_at is not None else now) - self.begun
        self.times.close = now - self.closing_at if self.closing_at is not None else 0.0

    def granted(self, seconds: float) -> float:
        """Of `seconds` of permit wait, what the step's grace left (STEP_GRACE) gives back."""
        return min(max(seconds, 0.0), self.grace)

    def extend(self, seconds: float) -> None:
        """Move the step's deadline, cutoffs and chat client's deadline later by the part of a
        permit wait the grace still covers: a gate queued for its host spent none of the drafter's
        time. The runner's kill waits that grace past the step's end, so the closing reserve holds."""
        add = self.granted(seconds)
        self.grace -= add
        self.deadline += add
        self.cutoff += add
        self.closing_cutoff += add
        if self.chat is not None:
            self.chat.deadline += add

    def client(self, name: str, payload: dict[str, Any] | None = None, *,
               deadline: float = float("inf")) -> CreditClient | ChatClient:
        """The router-resolved client for a `credit` or `chat` row; chat sends within `payload`'s headroom."""
        spec = self.models[name]

        settings = self.config.get("router")

        def router(args: list[str], text: str = "", resolving: bool = False) -> str:
            _, command = release_tools()
            argv = [*command, *args, "--exec-context", self.config["router_context"]]
            environment = {"LLM_MODEL_REGISTRY_PATH": self.config["router_registry"]}
            if resolving and _is_dict(settings):
                # The resolver admits the router's own route only at this address with this
                # credential; without them it answers with an address that refuses Praxis's key.
                environment |= {RESOLVER_URL_ENV: settings["base_url"],
                                RESOLVER_CREDENTIAL_ENV: settings["credential_secret"]}
            return self.command(argv, Path.cwd(), text, environment=environment)
        source, family = "praxis-" + name, str(spec["family"])
        emit = Spool(Path(self.config["trace_spool"])).emit
        if spec["transport"] == "credit":
            return CreditClient(router, self.config["credit"], plan=spec["target"], source=source,
                                family=family, timeout=self.timeout, emit=emit)
        level = spec.get("thinking")
        try:
            route = json.loads(router(["resolve-target", spec["target"], "--wire", "openai",
                                       *(["--thinking", level] if level else [])], resolving=True))
        except (CommandFailed, ValueError) as exc:
            # The router down, its credential unreadable, or no answer it can be read from: the
            # runner's, never the item's (`process.runner_fault`).
            raise RouteUnavailable("router could not resolve the chat target: "
                                   + failure_summary(exc)) from exc
        if not _is_dict(route):
            raise RouteUnavailable("router could not resolve the chat target: not an object")
        raw_left = (payload or {}).get("spend_left_usd")
        left = (math.inf if spec["meter"] == "prepaid"
                else raw_left.get(name) if _is_dict(raw_left) else None)
        at = None if not _is_dict(settings) else Router(
            settings["base_url"],
            lambda: router_key(settings["credential_secret"], settings["base_url"]))
        return ChatClient(route, provider=spec["provider"], source=source, family=family,
                          max_tokens=spec["max_tokens"], timeout=self.timeout, emit=emit,
                          left_usd=left, thinking=level, deadline=deadline, router=at)

    def native_call(self, name: str, tree: Path, prompt: str, payload: dict[str, Any],
                    step: str, timeout: float | None = None) -> tuple[str, dict[str, Any]]:
        """One configured agent command: its prompt on stdin or as the last argument."""
        spec = self.models[name]
        argv = list(spec[step + "_argv"])
        if step == "review" and spec["output"] == "events":
            # Before a final `-` (the prompt on stdin), as codex exec's own usage places its options.
            at = len(argv) - (argv[-1:] == ["-"])
            argv[at:at] = ["--output-schema", REVIEW_SCHEMA]
        argv += [prompt] if spec["prompt"] == "arg" else []
        # `records._router_keys` refuses the field without a configured router.
        environment = {variable: router_key(credential, self.config["router"]["base_url"])
                       for variable, credential in spec.get("router_key_env", {}).items()}
        emit = Spool(Path(self.config["trace_spool"])).emit
        with receipt(emit, run_id=payload.get("run_id", payload["claim"]), source="praxis-" + name,
                     family=spec["family"], step=step, granularity="cli-session", model=None) as event:
            output = self.command(argv, tree, "" if spec["prompt"] == "arg" else prompt,
                                  environment=environment, timeout=timeout)
            try:
                rows = cli_rows(output, spec["output"])
            except ValueError:
                rows = []  # Malformed: its usage is unknown, and its answer is refused where read.
            turns = [row.usage or {} for row in rows if row.type in ("turn.completed", "result")]
            event["cli"] = cli_result(output, spec["output"])
            if turns:
                values: dict[str, list[object]] = {
                    target: [turn.get(source, turn.get(target)) for turn in turns]
                    for source, target in CLI_USAGE
                }
                event["usage"] = {
                    k: sum(x for x in v if type(x) is int)
                    if all(type(x) is int and x >= 0 for x in v) else None
                    for k, v in values.items()
                }
                outputs = values["output_tokens"]
                event.update(turns=len(turns), max_turn_output_tokens=(
                    max(x for x in outputs if type(x) is int)
                    if all(type(x) is int for x in outputs) else None))
            event["status"] = "success"
            return output, event.get("usage", {})

    def names(self, repo: Path, *args: str) -> list[str]:
        """The paths a Git listing command names, verbatim: `-z` output read as bytes, never quoted,
        translated or stripped, so any valid path (spaces, non-ASCII, quotes, `\r`, `\n`) keeps its
        identity (2026-12-15: a non-ASCII path came back quoted and a draft that changed only
        declared files read as out of scope; a text pipe read `x\rname` as `x\nname`)."""
        return [name for name in self.git(repo, *args, "-z", raw=True).split("\0") if name]

    def git(self, repo: Path, *args: str, raw: bool = False) -> str:
        if repo in self.worktree_repos:
            # Discover metadata through the trusted parent repository, never by
            # asking Git to follow a model-writable .git pointer. Keep hooks intact.
            if repo not in self.worktree_gitdirs:
                parent = self.worktree_repos[repo]
                common = Path(self.command(
                    ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], parent))
                matches = [entry.parent for entry in (common / "worktrees").glob("*/gitdir")
                           if entry.read_text().strip() == str(repo / ".git")]
                if len(matches) != 1:
                    raise Refusal("unregistered worktree metadata")
                self.worktree_gitdirs[repo] = matches[0]
            metadata = self.worktree_gitdirs[repo]
            pointer = repo / ".git"
            if (repo.is_symlink() or pointer.is_symlink() or not pointer.is_file()
                    or pointer.read_text().strip() != f"gitdir: {metadata}"):
                raise Refusal("worktree metadata changed")
            return self.command(["git", "--git-dir", str(metadata), "--work-tree", str(repo),
                                 *args], repo, raw=raw)
        with locked(repo / ".git" / "praxis.lock"):
            return self.command(["git", *args], repo, raw=raw)

    def context(self, payload: dict[str, Any]) -> tuple[Path, Path]:
        repo = Path(self.config["repositories"][payload["repo"]]).resolve()
        token = payload["claim"]
        if not isinstance(token, str) or not re.fullmatch(r"[a-zA-Z0-9-]{1,64}", token):
            raise Refusal("invalid claim token")
        tree = Path(self.config["worktrees"]).resolve() / token
        self.worktree_repos[tree] = repo
        return repo, tree

    def route(self, payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """The repository's landing route and the branch its pull request is opened against. A route
        is data: the branch a draft is cut from (`base`), the branch whose native merge queue lands
        it (`target`; `{claim}` names a per-claim branch) and the gate argv."""
        route = self.config.get("routes", {}).get(payload["repo"])
        if not landing_route(route):
            raise Refusal("no landing route configured for the repository")
        return route, route["target"].replace("{claim}", payload["claim"])

    def fetched(self, repo: Path, branch: str) -> str:
        self.git(repo, "fetch", "origin", branch)
        return self.git(repo, "rev-parse", "origin/" + branch)

    def pinned(self, payload: dict[str, Any]) -> tuple[Path, Path]:
        repo, tree = self.context(payload)
        head = payload.get("head", "")
        if not isinstance(head, str) or not SHA.fullmatch(head):
            raise Refusal("missing exact head")
        if self.git(tree, "rev-parse", "HEAD") != head or self.git(tree, "status", "--porcelain"):
            raise Refusal("worktree changed after drafting")
        return repo, tree

    def remaining(self) -> float:
        return max(1.0, self.deadline - time.monotonic())

    def github_transport(self) -> GitHubTransport:
        """The operator's GitHub client: a token from the configured environment variable, sent to
        the configured API. A missing client or token is a refusal before any pull request exists."""
        if self.github is not None:
            return self.github
        github = self.config.get("github")
        token_env = github.get("token_env") if _is_dict(github) else None
        if not isinstance(token_env, str) or not token_env:
            raise Refusal("no GitHub client configured")
        token = os.environ.get(token_env, "")
        if not token:
            raise Refusal("no GitHub token in the configured environment")
        api = github.get("api") if _is_dict(github) else None
        return http_transport(token, api=api if isinstance(api, str) and api else API)
