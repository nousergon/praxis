"""Read and execute the landing gate using a repository's trusted base."""

from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.parse
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from time import monotonic, sleep
from typing import TYPE_CHECKING, Protocol, cast

import yaml
from pydantic import ValidationError

from praxis import publication, sandbox
from praxis.process import GATE_NOT_STARTED, GATE_STARTED, failure_summary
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


def gate_steps(
    changed: list[str], exists: Callable[[str], bool], tools: Path, roots: tuple[str, ...] = ()
) -> list[tuple[str, list[str]]]:
    """Pure. The touched-file gate: every changed test module and the existing `test_<module>.py`
    beside, or under tests/ for, each changed module. Lint and typing are the route's `ci_checks`
    (`ci_commands`), read from the repository's own workflow, not this step.

    `roots` restricts discovery to the directories collected by the repository's CI."""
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
    if roots:
        tests = {t for t in tests if t.startswith(roots)}
    return (
        [
            (
                "tests",
                [str(tools / "python"), "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *sorted(tests)],
            )
        ]
        if tests
        else []
    )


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


#: A workflow line's launcher that the gate's toolchain stands in for: `uv run --frozen ruff` is
#: the repository's locked ruff, which the shared toolchain pins to the same version.
LAUNCHER = ("uv", "run", "--frozen")


#: The changed-file list a CI step builds with `mapfile -t changed < <(... -- <pathspecs>)`.
CHANGED = "${changed[@]}"
#: Every form a workflow builds that list with: a changed-files helper, the older inline
#: `git diff ... -- <pathspecs>`, or a NUL-separated diff redirected to a file a loop fills from.
CHANGED_LINES = (
    re.compile(
        r"git diff --name-only (?:-z )?--diff-filter=AMR "
        r'(?:FETCH_HEAD|"\$(?:BASE_SHA|PR_BASE|BASE)") HEAD -- '
        r"(.+?)(?:\)|\s>\s*\S+)\s*$",
        re.M,
    ),
    re.compile(
        r"python3? scripts/changed_files\.py "
        r'(?:"\$(?:BASE_SHA|PR_BASE|BASE)"|\$(?:BASE_SHA|PR_BASE|BASE)) HEAD'
        r"(?: --diff-filter=AMR)? -- (.+?)(?:\)|\s>\s*\S+)\s*$",
        re.M,
    ),
)
RUFF_LINE = re.compile(r"^\s*((?:uv run --frozen )?ruff (?:check|format)\b.*)$", re.M)
# Supported fetch of the event base before a legacy changed-file list reads FETCH_HEAD.
FETCH_COMMAND = re.compile(r"\bgit\s+fetch\b")
FETCH_VARIABLE = r"(?:BASE_REF|BASE_SHA|PR_BASE|BASE)"
FETCH_BASE = re.compile(
    r"^\s*(?:if )?git fetch (?:(?:--quiet|--depth=1) )*origin "
    rf'"\$(?:\{{(?P<braced>{FETCH_VARIABLE})\}}|(?P<bare>{FETCH_VARIABLE}))"(?:\s*;\s*then\b.*)?\s*$',
    re.M,
)
TYPING_LINE = re.compile(r"^\s*(?:uv run --frozen )?basedpyright\b", re.M)


EXPRESSION_OPEN = "${{"
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
TOKEN = re.compile(
    r"\s+|'(?:[^']|'')*'|[A-Za-z_][A-Za-z0-9_-]*|"
    r"-?(?:0[xX][0-9a-fA-F]+|[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)|"
    r"\|\||&&|==|!=|<=|>=|[.\[\](),*!<>]"
)
EXPRESSION_END = re.compile(r"'(?:[^']|'')*'|}}|[^'}]+|}")
Context = tuple[str, ...]
Bindings = dict[str, tuple[Context, ...] | None]


def unreadable(message: str) -> GateCouldNotRun:
    return GateCouldNotRun(message, "ci_workflow_unreadable", step="ci")


def interpolations(value: str, where: str) -> list[tuple[int, int, tuple[str, ...]]]:
    """Split as TemplateReader does, outside single quotes, and lex the expression bodies."""
    found: list[tuple[int, int, tuple[str, ...]]] = []
    offset = 0
    while (start := value.find(EXPRESSION_OPEN, offset)) != -1:
        cursor = offset = start + len(EXPRESSION_OPEN)
        while (match := EXPRESSION_END.match(value, offset)) is not None and match[0] != "}}":
            offset = match.end()
        if match is None:
            raise unreadable(f"{where}: has an unclosed Actions expression")
        tokens: list[str] = []
        while cursor < offset:
            token = TOKEN.match(value, cursor, offset)
            if token is None:
                raise unreadable(f"{where}: has an unreadable Actions expression")
            if not token[0].isspace():
                tokens.append(token[0] if token[0].startswith("'") else token[0].lower())
            cursor = token.end()
        if not tokens:
            raise unreadable(f"{where}: has an empty Actions expression")
        offset = match.end()
        found.append((start, offset, tuple(tokens)))
    return found


def property_at(tokens: tuple[str, ...], index: int) -> tuple[str, int] | None:
    if index + 1 < len(tokens) and tokens[index] == "." and IDENTIFIER.fullmatch(tokens[index + 1]):
        return tokens[index + 1], index + 2
    if (
        index + 2 < len(tokens)
        and tokens[index] == "["
        and tokens[index + 1].startswith("'")
        and tokens[index + 2] == "]"
    ):
        return tokens[index + 1][1:-1].replace("''", "'").lower(), index + 3
    return None


def static_paths(value: object, where: str) -> tuple[Context, ...]:
    """Resolve a whole expression of named paths joined by fallback operators."""
    if isinstance(value, str):
        value = value.strip()
        found = interpolations(value, where)
        if len(found) == 1 and found[0][:2] == (0, len(value)):
            tokens = found[0][2]
            paths: list[Context] = []
            index = 0
            while index < len(tokens) and IDENTIFIER.fullmatch(tokens[index]):
                path = [tokens[index]]
                index += 1
                while (item := property_at(tokens, index)) is not None:
                    name, index = item
                    path.append(name)
                paths.append(tuple(path))
                if index == len(tokens):
                    return tuple(paths)
                if tokens[index] != "||":
                    break
                index += 1
    raise unreadable(f"{where}: {value!r} is not one whole expression the gate can substitute")


def input_reads(value: object, unresolved: set[str], where: str) -> set[str]:
    """Read unresolved references including function arguments and dynamic subscripts."""
    if not isinstance(value, str):
        return set()
    found: set[str] = set()
    for _, _, tokens in interpolations(value, where):
        for index, token in enumerate(tokens):
            if token == "inputs" and not (index and tokens[index - 1] == "."):
                item = property_at(tokens, index + 1)
                found.update(unresolved if item is None else unresolved & {item[0]})
    return found


def reject_input_reads(value: object, unresolved: set[str], where: str) -> None:
    if unresolved and (used := input_reads(value, unresolved, where)):
        raise unreadable(f"{where}: unresolved inputs {', '.join(sorted(used))} leave the supplied binding")


class ActionsLoader(yaml.SafeLoader):
    """Use the runner's true/false boolean vocabulary."""


ActionsLoader.yaml_implicit_resolvers = {
    prefix: [(tag, regex) for tag, regex in rules if tag != "tag:yaml.org,2002:bool"]
    for prefix, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
ActionsLoader.add_implicit_resolver(  # pyright: ignore[reportUnknownMemberType]
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$", re.I), list("tTfF")
)


def mapping(value: object, where: str) -> Json:
    if not isinstance(value, dict) or not all(
        isinstance(key, str) for key in cast(dict[object, object], value)
    ):
        raise unreadable(f"{where} is not a mapping with string keys")
    return cast(Json, value)


def read_yaml(text: str, where: str) -> Json:
    try:
        return mapping(cast(object, yaml.load(text, Loader=ActionsLoader)), where)
    except yaml.MarkedYAMLError as exc:
        mark = exc.problem_mark
        line = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        raise unreadable(f"{where}: malformed YAML{line}") from exc
    except yaml.YAMLError as exc:
        raise unreadable(f"{where}: malformed YAML") from exc


def input_keys(items: Json, where: str) -> Json:
    folded = {key.lower(): value for key, value in items.items()}
    if len(folded) != len(items):
        raise unreadable(f"{where}: duplicate case-insensitive input names")
    return folded


def ci_step(workflow: str, text: str, name: str, read: Callable[[str], str | None] = lambda _: None) -> str:
    """Read one exactly identified workflow step at the trusted base."""
    document = read_yaml(text, workflow)
    found: list[tuple[Json, Json]] = []
    for key, value in mapping(document.get("jobs"), f"{workflow} jobs").items():
        job = mapping(value, f"{workflow} job {key}")
        steps = job.get("steps", [])
        if not isinstance(steps, list):
            raise unreadable(f"{workflow} job {key}: steps must be a list")
        for raw in cast(list[object], steps):
            step = mapping(raw, f"{workflow} job {key} step")
            if step.get("name", step.get("run")) == name:
                found.append((job, step))
    where = f"ci step {name!r} in {workflow}"
    if len(found) != 1:
        raise unreadable(f"ci step {name!r} is not exactly one scripted step in {workflow} at base")
    job, step = found[0]
    if any(scope.get("defaults") for scope in (job, document)) or job.get("container"):
        raise unreadable(f"{where}: job or workflow execution defaults cannot be read exactly")
    scopes = [mapping(scope.get("env", {}), f"{where} job or workflow env") for scope in (job, document)]
    graded = graded_events(document, workflow)
    run = step.get("run")
    if not isinstance(run, str) and isinstance(step.get("uses"), str):
        return composite_script(step, read, {}, where, 0, graded, scopes)
    if not isinstance(run, str):
        raise unreadable(f"{where} is not exactly one scripted step at base")
    if extra := sorted(set(step) - SCRIPT_STEP_KEYS):
        raise unreadable(f"{where}: carries {', '.join(extra)}, which the gate cannot read exactly")
    if step.get("shell", "bash") != "bash":
        raise unreadable(f"{where}: runs under shell {step['shell']!r}, not bash")
    env = mapping(step.get("env", {}), f"{where} env")
    gate_reads(run, [(scope, {}) for scope in (env, *scopes)], graded, where)
    return run


OPTIONAL_BASE_REF = re.compile(r'^if \[ -n "\$\{BASE_REF\}" \]; then[ \t]*$', re.M)
SHELL_BRANCH = re.compile(r"^[ \t]*(?P<kind>if|elif|else|fi)\b(?P<tail>.*)$", re.M)


def optional_fetch(script: str, fetch: re.Match[str], reads: list[int]) -> bool:
    """Recognize the legacy nonempty-base-ref branch that encloses the fetch and reads."""
    for guard in OPTIONAL_BASE_REF.finditer(script, 0, fetch.start()):
        depth = 1
        for branch in SHELL_BRANCH.finditer(script, guard.end()):
            kind, tail = branch.group("kind", "tail")
            if kind == "if" and "; then" in tail and not tail.rstrip().endswith("; fi"):
                depth += 1
            elif kind == "fi":
                depth -= 1
            if depth == 0 or (depth == 1 and kind in ("elif", "else")):
                if guard.end() < fetch.start() < reads[0] <= reads[-1] < branch.start():
                    return True
                break
    return False


def gate_reads(script: str, scopes: list[tuple[Json, Bindings]], graded: frozenset[str], where: str) -> None:
    """Resolve the nearest Actions binding for each value the gate substitutes."""
    if EXPRESSION_OPEN in script:
        raise unreadable(f"{where}: script holds an expression the gate does not substitute")
    for key in GATE_SUPPLIED:
        if any(key in env for env, _ in scopes) and not supplied_interpreter(script, key):
            raise unreadable(f"{where} env {key!r}: binding can affect another command")
    keys = {key for key in ("BASE_SHA", "EVENT_NAME") if re.search(rf"\$\{{?{key}\b", script)}
    for key in ("BASE", "PR_BASE"):
        # These aliases are also used as local shell values. Only bind one from Actions
        # when the recognized changed-file reader takes it directly.
        if re.search(rf'(?:git diff --name-only[^\n]*?|scripts/changed_files\.py) ["\']?\${key}\b', script):
            keys.add(key)
    optional = False
    if reads := [match.start() for match in re.finditer(r"\bFETCH_HEAD\b", script)]:
        fetch = FETCH_BASE.search(script)
        if fetch is None or fetch.end() > reads[0] or len(FETCH_COMMAND.findall(script)) != 1:
            raise unreadable(f"{where}: FETCH_HEAD is not fetched from a supported event base")
        key = fetch.group("braced") or fetch.group("bare")
        keys.add(key)
        optional = key == "BASE_REF" and optional_fetch(script, fetch, reads)
    for key in sorted(keys):
        unset: tuple[Json, Bindings] = ({}, {})
        env, inputs = next(((env, inputs) for env, inputs in scopes if key in env), unset)
        label = f"{where} env {key!r}"
        gate_binding(
            key,
            exact_value(env.get(key), inputs, label),
            graded,
            label,
            optional=optional and key == "BASE_REF",
        )


#: The events on which CI grades a proposed diff, the run the gate stands in for when it grades a
#: draft. Push, schedule and dispatch runs grade no proposed diff, so a binding is not held to them.
PROPOSED_DIFF_EVENTS = frozenset({"pull_request", "pull_request_target", "merge_group"})


def graded_events(document: Json, workflow: str) -> frozenset[str]:
    """Read the workflow events that grade a proposed diff."""
    trigger = document.get("on")
    names = (
        [trigger]
        if isinstance(trigger, str)
        else cast(list[object], trigger)
        if isinstance(trigger, list)
        else list(cast(dict[object, object], trigger))
        if isinstance(trigger, dict)
        else None
    )
    if names is None or not all(isinstance(event, str) for event in names):
        raise unreadable(f"{workflow}: its `on:` is not a set of event names the gate can read")
    graded = frozenset(cast(list[str], names)) & PROPOSED_DIFF_EVENTS
    if not graded:
        raise unreadable(
            f"{workflow}: no proposed-diff event ({', '.join(sorted(PROPOSED_DIFF_EVENTS))}) "
            "triggers it, so it never grades a draft"
        )
    return graded


def gate_binding(
    name: str, contexts: tuple[Context, ...], graded: frozenset[str], where: str, *, optional: bool = False
) -> None:
    """Require every alternative to mean the supplied value, with coverage on all events."""
    shown = " || ".join(".".join(path) for path in contexts)
    defined: frozenset[str] = frozenset()
    for context in contexts:
        events = GATE_ENV.get(name, {}).get(context)
        if events is None:
            raise unreadable(
                f"{where}: binds {'.'.join(context)}, which is not what the gate supplies as ${name}"
            )
        defined |= events
    if optional and graded & defined:
        return
    if missing := sorted(graded - defined):
        raise unreadable(
            f"{where}: binds {shown}, which Actions leaves empty on {', '.join(missing)}, "
            "an event that triggers the workflow"
        )


#: The keys a composite child step may carry and still be read exactly: anything else (`if`,
#: `working-directory`, `continue-on-error`, `timeout-minutes`, ...) changes what runs, so it refuses.
COMPOSITE_STEP_KEYS = frozenset({"name", "id", "shell", "run", "env", "uses", "with"})


#: The keys of the workflow step that calls the action. Its `if` only narrows when CI runs the
#: step; the gate always runs it, as for a `run` step.
CALLER_STEP_KEYS = frozenset({"name", "id", "if", "uses", "with"})
SCRIPT_STEP_KEYS = frozenset({"name", "id", "if", "run", "env", "shell"})
BASE_EVENT_CONTEXTS = {
    ("github", "event", "pull_request", "base", "sha"): frozenset({"pull_request", "pull_request_target"}),
    ("github", "event", "merge_group", "base_sha"): frozenset({"merge_group"}),
}
GATE_ENV: dict[str, dict[Context, frozenset[str]]] = {
    "BASE_SHA": BASE_EVENT_CONTEXTS,
    "PR_BASE": BASE_EVENT_CONTEXTS,
    "BASE": BASE_EVENT_CONTEXTS,
    "BASE_REF": {
        ("github", "base_ref"): frozenset({"pull_request", "pull_request_target"}),
        ("github", "event", "merge_group", "base_ref"): frozenset({"merge_group"}),
    },
    "EVENT_NAME": {("github", "event_name"): PROPOSED_DIFF_EVENTS},
}
# The gate supplies this value directly in basedpyright's command line.
GATE_SUPPLIED = frozenset({"SUITE_PYTHON"})


COMPOSITE_DEPTH = 4


def supplied_interpreter(script: str, key: str) -> bool:
    """Recognize the literal interpreter argument forms in the supported bash step."""
    reference = re.compile(rf"\b{key}\b")
    arguments = r"[ \t\w./=:-]*"
    interpreter = rf'"\$(?:{key}|\{{{key}(?::\?[^"$`{{}}\\]*)?\}})"'
    command_line = re.compile(
        rf"^[ \t]*(?:uv run --frozen )?basedpyright {arguments}"
        rf"(?<!\S)--pythonpath[ \t]+{interpreter}(?:[ \t]{arguments})?$"
    )
    lines = [line for line in script.splitlines() if reference.search(line)]
    return bool(lines) and all(
        command_line.fullmatch(line) and len(reference.findall(line)) == 1 for line in lines
    )


def composite_script(
    step: Json,
    read: Callable[[str], str | None],
    inputs: Bindings,
    where: str,
    depth: int,
    graded: frozenset[str],
    outer: list[Json],
) -> str:
    """Read exact composite runs and reject observable uses of unresolved inputs."""
    uses = cast(str, step["uses"])
    if extra := sorted(set(step) - (CALLER_STEP_KEYS if depth == 0 else COMPOSITE_STEP_KEYS)):
        raise unreadable(f"{where}: uses {uses} with {', '.join(extra)}, which the gate cannot read exactly")
    path = PurePosixPath(uses.removeprefix("./"))
    if not uses.startswith("./") or path.is_absolute() or ".." in path.parts or EXPRESSION_OPEN in uses:
        raise unreadable(f"{where}: uses {uses}, which is not a local composite action")
    if depth >= COMPOSITE_DEPTH:
        raise unreadable(f"{where}: nests local actions deeper than {COMPOSITE_DEPTH}")
    directory = str(path)
    found = read(f"{directory}/action.yml") or read(f"{directory}/action.yaml")
    if not found:
        raise unreadable(f"{where}: {directory} has no action.yml at base")
    action = read_yaml(found, directory)
    spec = mapping(action.get("runs"), f"{directory} runs")
    children = spec.get("steps")
    if spec.get("using") != "composite" or not isinstance(children, list) or not children:
        raise unreadable(f"{where}: {directory} is not a composite action with steps")
    declared = input_keys(mapping(action.get("inputs", {}), f"{directory} inputs"), directory)
    given = input_keys(mapping(step.get("with", {}), f"{where} with"), where)
    if unknown := sorted(given.keys() - declared.keys()):
        raise unreadable(f"{where}: passes undeclared inputs {', '.join(unknown)}")
    bound: Bindings = {}
    for key, value in given.items():
        label = f"{where} input {key!r}"
        paths = exact_value(value, inputs, label)
        if all(any(path in names for names in GATE_ENV.values()) for path in paths):
            bound[key] = paths
        elif depth == 0 and all(
            len(path) == 4 and path[0] == "steps" and path[2] == "outputs" for path in paths
        ):
            bound[key] = None
        else:
            raise unreadable(f"{label}: is not a context the gate stands in for")
    for key, raw in declared.items():
        if key in bound:
            continue
        meta = mapping(raw, f"{directory} input {key!r}")
        if meta.get("required") is True and "default" not in meta:
            raise unreadable(f"{where}: does not bind required input {key!r} of {directory}")
        default = meta.get("default", "")
        if not isinstance(default, str) or EXPRESSION_OPEN in default:
            raise unreadable(f"{where}: input {key!r} of {directory} has an unreadable default")
    unresolved = {key for key, paths in bound.items() if paths is None}
    if unresolved:
        # A composite output can be read by a step or job outside this action.
        for key, raw in mapping(action.get("outputs", {}), f"{directory} outputs").items():
            label = f"{directory} output {key!r}"
            reject_input_reads(mapping(raw, label).get("value"), unresolved, label)
    supplied: set[str] = set()
    scripts: list[str] = []
    for index, child in enumerate(cast(list[object], children)):
        if not isinstance(child, dict):
            raise unreadable(f"{where}: step {index} of {directory} is not a mapping")
        child = cast(Json, child)
        label = f"{where} -> {directory} step {child.get('name', index)!r}"
        if extra := sorted(set(child) - COMPOSITE_STEP_KEYS):
            raise unreadable(f"{label}: carries {', '.join(extra)}, which the gate cannot read exactly")
        reject_input_reads(child.get("name"), unresolved, label)
        env = mapping(child.get("env", {}), f"{label} env")
        run, nested = child.get("run"), child.get("uses")
        for key, value in env.items():
            env_label = f"{label} env {key!r}"
            if key in GATE_SUPPLIED:
                supplied.update(input_reads(value, unresolved, env_label))
            else:
                gate_binding(key, exact_value(value, bound, env_label), graded, env_label)
        if isinstance(run, str) and nested is None and "with" not in child:
            if child.get("shell") != "bash":
                raise unreadable(f"{label}: runs under shell {child.get('shell')!r}, not bash")
            gate_reads(run, [(env, bound), *((scope, {}) for scope in outer)], graded, label)
            scripts.append(run)
        elif isinstance(nested, str) and run is None and "shell" not in child and not env:
            scripts.append(composite_script(child, read, bound, label, depth + 1, graded, outer))
        else:
            raise unreadable(f"{label}: is neither a bash `run` nor a local `uses` the gate can read")
    if unused := sorted(unresolved - supplied):
        raise unreadable(f"{where}: unresolved inputs {', '.join(unused)} have no gate-supplied binding")
    return "\n".join(scripts)


def exact_value(value: object, inputs: Bindings, where: str) -> tuple[Context, ...]:
    found: list[Context] = []
    for path in static_paths(value, where):
        if len(path) == 2 and path[0] == "inputs":
            if not (bound := inputs.get(path[1])):
                raise unreadable(f"{where}: {'.'.join(path)} is not an input the caller binds exactly")
            found.extend(bound)
        else:
            found.append(path)
    return tuple(found)


def shell_words(text: str, where: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError as exc:
        raise unreadable(f"{where}: could not parse shell arguments ({exc})") from exc


def ci_commands(run: str, name: str) -> tuple[list[list[str]], list[str], bool]:
    """Pure. What one CI step checks, read from its script: each ruff line as argv after its
    launcher, the pathspecs its changed-file list uses (or none) and whether it runs basedpyright.
    Any other shell in a ruff line, or a step with neither tool, cannot be read, so it refuses."""
    lint = [shell_words(line, name) for line in RUFF_LINE.findall(run)]
    lint = [argv[len(LAUNCHER) :] if tuple(argv[: len(LAUNCHER)]) == LAUNCHER else argv for argv in lint]
    if any(arg != CHANGED and re.search(r"[$`|;&<>]", arg) for argv in lint for arg in argv):
        raise unreadable(f"ci step {name!r} has a ruff line the gate cannot read")
    pathspecs: list[str] = []
    if any(CHANGED in argv for argv in lint):
        found = [match for pattern in CHANGED_LINES for match in pattern.findall(run)]
        if len(found) != 1:
            raise unreadable(f"ci step {name!r} lints changed files but names no one changed-file list")
        pathspecs = shell_words(found[0], name)
    typing = bool(TYPING_LINE.search(run))
    if not lint and not typing:
        raise unreadable(f"ci step {name!r} runs neither ruff nor basedpyright")
    return lint, pathspecs, typing


def baseline_growth(base: str, head: str) -> list[str]:
    """Pure. The repository's shrink-only typing baseline: each (file, rule) whose count grew from
    the base's `.basedpyright/baseline.json` to the head's, as the CI step reports it."""

    def counts(text: str) -> dict[tuple[str, str], int]:
        found: dict[tuple[str, str], int] = {}
        files = cast(dict[str, list[Json]], cast(Json, json.loads(text)).get("files", {}) if text else {})
        for path, entries in files.items():
            for entry in entries:
                key = (path, str(entry["code"]))
                found[key] = found.get(key, 0) + 1
        return found

    before, after = counts(base), counts(head)
    return [
        f"type baseline grew for {code} in {path}: {before.get((path, code), 0)} -> {n}"
        for (path, code), n in sorted(after.items())
        if n > before.get((path, code), 0)
    ]


#: A crashed gate tool's line that names the cause to display: a V8 or Python memory abort, or a
#: kill. Display only: classification reads structured exit status and kernel counters, never prose.
CAUSE_LINE = re.compile(r"FATAL ERROR|out of memory|MemoryError|Killed")


MEMORY_EXIT_CODES = frozenset({-signal.SIGKILL, 137, 250})
PROC_SELF_CGROUP = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")


OUTPUT_CHARS = 600
TYPING_HEAP_MIB = 1536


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
    lines = [" ".join(line.split()) for line in (result.stdout + result.stderr).splitlines() if line.strip()]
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


def extract(commit: str, into: Path) -> Path:
    """The commit's tree as plain files under `into`: a base to compare against, with no Git
    worktree to register in the shared checkout. The archive is streamed to disk."""
    into.mkdir(parents=True, exist_ok=True)
    archive = into.with_name(into.name + ".tar")
    subprocess.run(
        ["git", "archive", "--format=tar", "-o", str(archive), commit],
        capture_output=True,
        check=True,
        timeout=300,
    )
    with tarfile.open(archive) as tar:
        tar.extractall(into, filter="data")
    archive.unlink()
    return into


#: A changed file that alters basedpyright's report on files that do not import it: its
#: configuration, a builtins stub or a package's typed marker. The whole project is checked.
TYPING_WIDE = re.compile(r"(?:^|/)(?:pyproject\.toml|pyrightconfig\.json|__builtins__\.pyi|py\.typed)$")


def import_names(path: str, text: str) -> frozenset[str] | None:
    """Pure. Every name an import in `text` mentions: each dotted segment and each imported name,
    plus, for a relative import, every directory above `path` (its package `__init__`s). None when
    the file does not parse, which `typing_files` reads as importing everything."""
    try:
        tree = ast.parse(text, path)
    except (SyntaxError, ValueError):
        return None
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(part for alias in node.names for part in alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            names.update((node.module or "").split("."))
            names.update(alias.name for alias in node.names)
            if node.level:
                names.update(PurePosixPath(path).parent.parts)
    return frozenset(names - {"", "*"})


def module_name(path: str) -> str:
    """Pure. The name an import uses for the module at `path`: a package's for its `__init__`."""
    name = PurePosixPath(path)
    return name.parent.name if name.stem == "__init__" else name.stem


def typing_files(
    changed: list[str], imports: dict[str, frozenset[str] | None], include: tuple[str, ...]
) -> list[str] | None:
    """Pure. The head files whose basedpyright report a change can alter: each changed module and
    every module that imports one, transitively, matched by name so the set is never smaller than
    the true one. A file's report depends only on the file and what it imports, so every other
    file's report is the base's, which the base baseline already discards. None means check the
    whole project (`TYPING_WIDE`). `imports` maps each head .py/.pyi file to `import_names`;
    `include` is the configuration's include list (empty: the whole project), since a file named on
    the command line is checked even outside it (measured 2026-12-11, basedpyright 1.40.2)."""
    if any(TYPING_WIDE.search(path) for path in changed):
        return None
    touched = {path for path in changed if path.endswith((".py", ".pyi"))}
    if not touched:
        return []
    names = {module_name(path) for path in touched}
    selected = touched & imports.keys()
    while grown := {
        path
        for path, mentions in imports.items()
        if path not in selected and (mentions is None or not mentions.isdisjoint(names))
    }:
        selected |= grown
        names |= {module_name(path) for path in grown}
    return sorted(
        path
        for path in selected
        if not include or any(path == root or path.startswith(root.rstrip("/") + "/") for root in include)
    )


def typing_include() -> tuple[str, ...] | None:
    """The head's basedpyright `include` from pyproject.toml, () for none; None when it cannot be
    read as plain paths (a pyrightconfig.json, a glob), which checks the whole project."""
    if Path("pyrightconfig.json").exists():
        return None
    try:
        tool = cast(Json, tomllib.loads(Path("pyproject.toml").read_text()).get("tool") or {})
    except FileNotFoundError:
        return ()  # No configuration: basedpyright's default include is the whole project.
    except (OSError, tomllib.TOMLDecodeError):
        return None
    settings = cast(Json, tool.get("basedpyright") or tool.get("pyright") or {})
    include = settings.get("include", [])
    if not isinstance(include, list) or not all(
        isinstance(i, str) and i and not re.search(r"[*?\[]", i) for i in cast(list[object], include)
    ):
        return None
    return tuple(cast(list[str], include))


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


def require_gate_python(python: Path, base: str) -> None:
    """Check the test interpreter against the Python minor declared at the gate's trusted base."""
    try:
        text = command(["git", "show", f"{base}:pyproject.toml"])
    except subprocess.CalledProcessError:
        return
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise GateCouldNotRun(
            "could not read the declared test interpreter", "gate_step_failed", step="tests"
        ) from exc
    try:
        tool = cast(Json, tomllib.loads(text).get("tool") or {})
    except tomllib.TOMLDecodeError as exc:
        raise GateCouldNotRun("invalid base Python configuration", "gate_step_failed", step="tests") from exc
    declared = cast(Json, tool.get("basedpyright") or {}).get("pythonVersion")
    if not isinstance(declared, str):
        return
    try:
        actual = command([str(python), "-c", 'import sys; print("%d.%d" % sys.version_info[:2])'])
    except (OSError, subprocess.SubprocessError) as exc:
        raise GateCouldNotRun(
            f"expected Python {declared}; interpreter unavailable",
            "gate_python_version_mismatch",
            step="tests",
        ) from exc
    if actual != declared:
        raise GateCouldNotRun(
            f"expected Python {declared}; toolchain has {actual}",
            "gate_python_version_mismatch",
            step="tests",
        )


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


@dataclass
class GateRunner:
    """Execute a repository's gate with the host's toolchain, cache and typing permit."""

    tools: Path
    cache: Path
    typing_permit: Callable[[], AbstractContextManager[float]]
    changed_paths: ChangedPaths = field(default=changed_paths)

    def refuse_runtime_download(self, name: str, text: str) -> None:
        if url := runtime_download_url(text):
            raise GateCouldNotRun(
                f"runtime download forbidden in offline gate step {name}: {url}",
                "gate_runtime_download",
                step=name,
            )

    def checked(self, argv: list[str], name: str, cwd: str | None = None) -> subprocess.CompletedProcess[str]:
        """A tool verdict under an offline environment and, for typing, a permit."""
        env = {
            **os.environ,
            "RUFF_NO_CACHE": "true",
            "PIP_NO_INDEX": "1",
            "UV_OFFLINE": "1",
        }  # A cache would dirty the pinned worktree.
        if name == "typing":
            env["NODE_OPTIONS"] = f"--max-old-space-size={TYPING_HEAP_MIB}"
            with self.typing_permit() as waited:
                if waited >= 1:
                    print(f"praxis gate: waited {waited:.0f}s for the host typing permit", file=sys.stderr)
                result, oom_before, oom_after = run_gate_step(argv, timeout=600, cwd=cwd, env=env)
        else:
            result, oom_before, oom_after = run_gate_step(argv, timeout=600, cwd=cwd, env=env)
        if result.returncode:
            self.refuse_runtime_download(name, result.stdout + result.stderr)
        if result.returncode not in (0, 1):
            raise could_not_run(name, result, oom_before, oom_after)
        return result

    def ruff_findings(self, argv: list[str], cwd: str | None = None) -> list[str]:
        """One workflow ruff line's findings under the gate toolchain, each as `path: code message`
        (or `path: would reformat`), so a head's findings can be compared with its base's."""
        sub = argv[1] if len(argv) > 1 else ""
        extra = ["--output-format=json"] if sub == "check" else []
        result = self.checked([str(self.tools / "ruff"), sub, *extra, *argv[2:]], "lint", cwd=cwd)
        root = cwd or os.getcwd()
        if sub == "check":
            found = cast(list[Json], json.loads(result.stdout or "[]"))
            return sorted(
                f"{os.path.relpath(str(f['filename']), root)}: {f['code']} {f['message']}" for f in found
            )
        return sorted(
            f"{line.split(':', 1)[1].strip()}: would reformat"
            for line in result.stdout.splitlines()
            if line.startswith("Would reformat:")
        )

    def base_lint(self, argv: list[str], base: str, tree: Callable[[], Path]) -> list[str]:
        """Cache base lint findings by commit, command and toolchain version."""
        version = self.checked([str(self.tools / "ruff"), "--version"], "lint").stdout
        key = hashlib.sha256(json.dumps([base, str(self.tools), version, argv]).encode()).hexdigest()[:24]
        path = self.cache / f"lint-{key}.json"
        if path.is_file():
            return cast(list[str], json.loads(path.read_text()))
        found = self.ruff_findings(argv, str(tree()))
        written = path.with_name(f"{path.name}.{os.getpid()}")
        written.write_text(json.dumps(found))
        os.replace(written, path)
        return found

    def typing_scope(self, base: str) -> list[str] | None:
        """The files `typing_files` selects for this head against `base`, read from the worktree; None
        checks the whole project."""
        include = typing_include()
        if include is None:
            return None
        changed = self.changed_paths(base, "HEAD", no_renames=True)
        files = command(["git", "ls-files", "--", "*.py", "*.pyi"]).splitlines()
        imports = {
            path: import_names(path, Path(path).read_text(errors="replace"))
            for path in files
            if Path(path).is_file()
        }
        return typing_files(changed, imports, include)

    def base_typing(self, base: str, files: list[str] | None = None) -> Path:
        """Cache a baseline by base commit, toolchain version and selected files."""
        version = self.checked([str(self.tools / "basedpyright"), "--version"], "typing").stdout
        scope = "" if files is None else "\n" + "\n".join(files)
        key = hashlib.sha256(f"{base}\n{self.tools}\n{version}{scope}".encode()).hexdigest()[:24]
        path = self.cache / f"{key}.json"
        if path.is_file():
            return path
        self.cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.cache) as scratch:
            tree, written = extract(base, Path(scratch) / "tree"), Path(scratch) / "baseline.json"
            named = [f for f in files if (tree / f).is_file()] if files is not None else []
            if files is not None and not named:
                written.write_text(json.dumps({"files": {}}))  # Every selected file is new: no base errors.
            else:
                run = self.checked(
                    [
                        str(self.tools / "basedpyright"),
                        "--pythonpath",
                        str(self.tools / "python"),
                        "--writebaseline",
                        "--baselinefile",
                        str(written),
                        *named,
                    ],
                    "typing",
                    cwd=str(tree),
                )
                if run.returncode == 0 and not written.is_file():
                    # A clean basedpyright run may omit the baseline.
                    written.write_text(json.dumps({"files": {}}))
            if not written.is_file():
                raise GateCouldNotRun(
                    "basedpyright wrote no base baseline", "gate_step_failed", step="typing"
                )
            os.replace(written, path)
        return path

    def ci_red(self, declared: object, base: str) -> Json | None:
        """Run CI's base-defined lint and typing checks and return the first new finding."""
        if not isinstance(declared, list) or not all(
            isinstance(c, dict)
            and set(cast(Json, c)) == {"workflow", "step"}
            and all(isinstance(v, str) and v for v in cast(Json, c).values())
            for c in cast(list[object], declared)
        ):
            raise unreadable("ci_checks must be a list of {workflow, step}")
        checks = cast(list[dict[str, str]], declared)
        if not checks:
            return None
        typing = False
        self.cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.cache) as scratch:
            base_tree: list[Path] = []
            for check in checks:
                try:
                    text = command(["git", "show", f"{base}:{check['workflow']}"])
                except subprocess.CalledProcessError as exc:
                    raise unreadable(f"ci workflow {check['workflow']} is not in the base commit") from exc
                except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
                    raise unreadable(f"ci workflow {check['workflow']} could not be read at base") from exc

                def at_base(path: str) -> str | None:
                    try:
                        return subprocess.run(
                            ["git", "show", f"{base}:{path}"],
                            capture_output=True,
                            text=True,
                            check=True,
                            timeout=60,
                        ).stdout
                    except subprocess.CalledProcessError:
                        return None
                    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
                        raise unreadable(f"local action {path} could not be read at base") from exc

                script = ci_step(check["workflow"], text, check["step"], at_base)
                self.refuse_runtime_download(check["step"], script)
                lint, pathspecs, types = ci_commands(script, check["step"])
                typing = typing or types
                changed = (
                    self.changed_paths(base, "HEAD", pathspecs=pathspecs, diff_filter="AMR")
                    if pathspecs
                    else []
                )
                for argv in lint:
                    if CHANGED in argv and not changed:
                        continue
                    head = self.ruff_findings([f for a in argv for f in (changed if a == CHANGED else [a])])
                    if not head:
                        continue
                    before: list[str] = []
                    if (
                        CHANGED not in argv
                    ):  # A touched file must be clean, as CI asks: nothing in it is the base's.

                        def tree() -> Path:
                            if not base_tree:
                                base_tree.append(extract(base, Path(scratch) / "base"))
                            return base_tree[0]

                        before = self.base_lint(argv, base, tree)
                    if added := sorted((Counter(head) - Counter(before)).elements()):
                        return red(
                            "lint",
                            f"{shlex.join(argv)}: {len(added)} finding(s) the gate holds against the draft\n"
                            + "\n".join(added[:40]),
                            [str(check["step"])],
                        )
        if not typing:
            return None

        def baseline(commit: str) -> str:
            found = subprocess.run(
                ["git", "show", f"{commit}:.basedpyright/baseline.json"],
                capture_output=True,
                text=True,
                check=False,
            )
            return found.stdout if found.returncode == 0 else ""

        if grown := baseline_growth(baseline(base), baseline("HEAD")):
            return red(
                "typing",
                "the typing baseline may only shrink: fix the new errors instead of re-baselining",
                grown[:5],
            )
        scope = self.typing_scope(base)
        if scope == []:
            return None  # Nothing the change touches can alter a report: the head's is the base's.
        reference = self.base_typing(base, scope)
        result = self.checked(
            [
                str(self.tools / "basedpyright"),
                "--pythonpath",
                str(self.tools / "python"),
                "--baselinemode=discard",
                "--baselinefile",
                str(reference),
                *(scope or []),
            ],
            "typing",
        )
        if result.returncode:
            return red("typing", (result.stdout + result.stderr)[-4000:], [str(c["step"]) for c in checks])
        return None

    def run(
        self,
        base: str,
        *,
        wanted: Sequence[str],
        roots: tuple[str, ...],
        patterns: dict[str, str],
        checks: object,
        box: object,
    ) -> Json:
        """Run the selected checks in gate order and report the first finding."""
        if patterns and (found := publication_findings(diff(base, "HEAD", "--no-ext-diff", "-U0"), patterns)):
            return red("publication", "an added line carries a private deployment fact", found[:5])
        if found_red := self.ci_red(checks, base):
            return found_red
        if "box" in wanted:
            if (
                not isinstance(box, list)
                or not box
                or not all(isinstance(a, str) and a for a in cast(list[object], box))
            ):
                raise ValueError("a route that gates on `box` names its precheck argv")
            result, oom_before, oom_after = run_gate_step(
                [a.replace("{base}", base) for a in cast(list[str], box)],
                timeout=1800,
                cwd=None,
                env={**os.environ, "PIP_NO_INDEX": "1", "UV_OFFLINE": "1"},
            )
            if result.returncode:
                self.refuse_runtime_download("box", result.stdout + result.stderr)
            # Exit 1 can indicate a precheck finding or a setup failure: red only when the
            # precheck's own verdict says it judged the draft.
            if result.returncode == 1 and box_judged(result.stdout):
                return red("box", (result.stdout + result.stderr)[-4000:])
            if result.returncode:
                raise could_not_run("box", result, oom_before, oom_after)
        changed = self.changed_paths(base, "HEAD", diff_filter="d") if "tests" in wanted else []
        steps = [
            step
            for step in gate_steps(changed, lambda path: Path(path).is_file(), self.tools, roots)
            if step[0] in wanted
        ]
        for name, argv in steps:
            require_gate_python(Path(argv[0]), base)
            result, oom_before, oom_after = run_gate_step(
                argv, timeout=600, cwd=None, env={**os.environ, "PIP_NO_INDEX": "1", "UV_OFFLINE": "1"}
            )
            if result.returncode:
                self.refuse_runtime_download(name, result.stdout + result.stderr)
            if result.returncode == 1:
                return red(name, (result.stdout + result.stderr)[-4000:])
            if result.returncode:
                raise could_not_run(name, result, oom_before, oom_after)
        ran = [s for s in ("publication", "credentials", "box", "tests") if s in wanted] + (
            ["ci"] if checks else []
        )
        return passed(ran)


def box_judged(stdout: str) -> bool:
    """Pure. Whether a box precheck's whole stdout is its red verdict: one JSON object with `"ok":
    false` and no `harness` reason. A precheck's harness failure also exits 1 and judged nothing
    (2026-12-11: a missing container engine read as a red draft and spent its retry), so any other
    stdout on exit 1 could not run, never red."""
    try:
        document: object = json.loads(stdout)
    except ValueError:
        return False
    return isinstance(document, dict) and cast(Json, document).get("ok") is False \
        and not cast(Json, document).get("harness")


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


def host(settings: GateHost, base: str) -> int:
    """A routed repository's landing gate on this host, run in the draft's worktree: it prints
    exactly one gate document and exits with its status (green 0, red 1, could not run 2), or
    GATE_NOT_STARTED when no host permit came free. Its steps are the route's `gate` list and
    `ci_checks` (`GateRunner.run`), after one of the host's permits; its typing step also holds the
    host's one typing permit. Each started run spools one `test_gate_runs` row for the runner to
    store (`sandbox.store`); a row that cannot be written never changes the verdict."""
    started = monotonic()
    if not re.fullmatch("[0-9a-f]{40}", base):
        return emit(no_verdict("gate", "the gate needs the exact base commit", "gate_execution_failed"))
    if settings.route.get("gate_runner", "box") != "box":
        return emit(no_verdict("off-box gate", "this host runs no off-box gate worker",
                               "spot_worker_unavailable"))
    try:
        head = command(["git", "rev-parse", "HEAD"])
        with permit(Path(settings.permits), settings.concurrency, settings.permit_wait_seconds) as waited:
            if waited >= 1:
                print(f"praxis gate: waited {waited:.0f}s for a landing-gate permit", file=sys.stderr)
            print(GATE_STARTED, file=sys.stderr, flush=True)
            try:
                with redirect_stdout(sys.stderr):  # The document is stdout's one line.
                    document = finalized(steps(settings, base))
            except Exception as exc:  # noqa: BLE001 - a gate that cannot run is a document, never red
                document = unjudged(exc)
            spool(document, settings, head=head, base=base, seconds=monotonic() - started, waited=waited)
    except PermitWaitExpired as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        emit(no_verdict("gate permit", str(exc), "gate_permit_wait_expired"))
        return GATE_NOT_STARTED
    except Exception as exc:  # noqa: BLE001 - see above
        document = unjudged(exc)
    return emit(document)


def emit(document: Json) -> int:
    """Print the one gate document; its exit status."""
    sys.stdout.write(json.dumps(document) + "\n")
    sys.stdout.flush()
    return OUTCOME_EXIT[str(document["outcome"])]


def spool(document: Json, settings: GateHost, *, head: str, base: str, seconds: float, waited: float) -> None:
    """Spool the run's row. Telemetry: a failure says so on stderr and never changes the verdict."""
    try:
        sandbox.spool(run_record(document, repo=settings.repo, head=head, base=base, seconds=seconds,
                                 queue_seconds=waited, placement="box"), Path(settings.spool))
    except (OSError, ValueError) as exc:
        print(f"praxis gate: test_gate_runs row not spooled ({type(exc).__name__})", file=sys.stderr)


def steps(settings: GateHost, base: str) -> Json:
    """The route's steps under the host's toolchain. `publication` checks every added line against
    the generic and the operator's patterns; a private repository's `credentials` only against the
    generic credential patterns (`publication.CREDENTIALS`), since deployment facts belong there."""
    route = settings.route
    wanted = route["gate"]
    patterns = publication.operator_patterns(settings.patterns) if "publication" in wanted else (
        {name: publication.PATTERNS[name] for name in publication.CREDENTIALS} if "credentials" in wanted
        else {})
    typing = Path(settings.permits) / "typing"

    @contextmanager
    def typing_permit() -> Generator[float, None, None]:
        try:
            with permit(typing, 1, settings.permit_wait_seconds) as waited:
                yield waited
        except PermitWaitExpired as exc:
            raise GateCouldNotRun(str(exc), "gate_typing_permit_wait_expired", step="typing") from exc

    runner = GateRunner(Path(settings.toolchain), Path(settings.cache), typing_permit)
    return runner.run(base, wanted=wanted, roots=tuple(route.get("test_roots", [])), patterns=patterns,
                      checks=route.get("ci_checks", []), box=route.get("box"))


def environment(routes: dict[str, object]) -> str:
    """What a landing gate's ability to run depends on, as a digest: this installed package's code
    and every route's settings. A held gate_could_not_run item is released when it changes, not
    only on its backoff clock (2026-12-14: a gate-code fix left the items it was for held)."""
    package = Path(__file__).parent
    code = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(package.glob("*.py"))}
    return hashlib.sha256(json.dumps([code, routes], sort_keys=True).encode()).hexdigest()[:16]
